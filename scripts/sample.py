"""Muestreo según contrato (docs/INTERFACES.md §3).

  python scripts/sample.py --model flow --ckpt C:/Users/niaib/luad_work/ckpt/flow \
      --n-per-class 200 --steps 20 --solver heun --cfg 1.5 --out gallery/flow

Escribe DIR/{class_name}/{i:04d}.png y DIR/sampling_profile.json con img/s (incluye la
decodificación VAE; la escritura de PNG va en hilos aparte y se mide por separado),
VRAM pico, steps, solver, NFE, batch, cfg, dtype.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from luadgen.models import available, get_generator_class, kind_from_checkpoint  # noqa: E402
from luadgen.utils.common import CLASSES, gpu_lock, seed_everything  # noqa: E402


def save_png(img, path):
    from PIL import Image

    Image.fromarray(img).save(path, compress_level=1)


def main(argv=None, lock: bool = True):
    if not lock:
        return _main(argv)
    with gpu_lock("sample"):
        return _main(argv)


def _main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help=f"uno de {available()} (si no, de config.json)")
    ap.add_argument("--ckpt", required=True, help="dir {ckpt}/{name} o fichero .safetensors")
    ap.add_argument("--n-per-class", type=int, default=200)
    ap.add_argument("--classes", nargs="+", default=None, help="nombres o índices (def. todas)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--solver", default=None)
    ap.add_argument("--cfg", type=float, default=None, help="escala CFG (def. la del config)")
    ap.add_argument("--truncation", type=float, default=None,
                    help="solo GAN: |z|<=tau (0 = sin truncar; def. la del config)")
    ap.add_argument("--cfg-interval", type=float, nargs=2, default=None, metavar=("SIGMA_LO", "SIGMA_HI"),
                    help="latentes: CFG solo si sigma in (lo, hi] (Kynkaanniemi et al. 2024)")
    ap.add_argument("--cads", type=float, nargs="+", default=None, metavar="S [TAU1 TAU2]",
                    help="latentes: CADS sobre el embedding de clase (Sadat et al. 2024); def. tau 0.6 0.9")
    ap.add_argument("--weights", default="ema",
                    help="latentes: fichero de pesos del ckpt (ema | ema_0.999 | ...; v2 con EMAs extra)")
    ap.add_argument("--guide", default=None,
                    help="latentes: autoguidance con {ckpt}/{GUIDE}.safetensors (p.ej. guide_f0.125); "
                         "--cfg pasa a ser la escala de autoguidance")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--decode-batch", type=int, default=None)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start-index", type=int, default=0, help="offset del nombre de fichero")
    a = ap.parse_args(argv)

    seed_everything(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    kind = a.model or kind_from_checkpoint(a.ckpt)
    G = get_generator_class(kind)
    if (a.weights != "ema" or a.guide) and kind == "gan":
        raise SystemExit("--weights/--guide solo aplican a modelos latentes")
    gen = G.from_checkpoint(a.ckpt, dev) if a.weights == "ema" else G.from_checkpoint(a.ckpt, dev, weights=a.weights)
    gen.eval()
    if hasattr(gen, "amp_dtype"):
        gen.amp_dtype = torch.bfloat16 if a.dtype == "bf16" else None
    if a.batch and hasattr(gen, "max_batch"):
        gen.max_batch = a.batch
    if a.decode_batch and hasattr(gen, "decode_batch"):
        gen.decode_batch = a.decode_batch
    kw = {}
    if a.solver:
        kw["solver"] = a.solver
    if a.truncation is not None:  # GANGenerator.sample: 0 → sin truncar; los latentes lo ignoran
        kw["truncation"] = a.truncation
    if (a.cfg_interval or a.cads) and kind == "gan":
        raise SystemExit("--cfg-interval/--cads solo aplican a modelos latentes")
    if a.cfg_interval:
        kw["interval"] = tuple(a.cfg_interval)
    if a.cads:
        kw["cads"] = tuple(a.cads)
    if a.guide:
        kw["guide"] = a.guide
    cfg_scale = a.cfg if a.cfg is not None else getattr(gen, "cfg_scale", 1.0)
    batch = a.batch or getattr(gen, "max_batch", 64)
    class_names = getattr(gen, "classes", CLASSES)
    if a.classes:
        sel = [int(c) if c.isdigit() else class_names.index(c) for c in a.classes]
    else:
        sel = list(range(len(class_names)))

    out = Path(a.out)
    pool = ThreadPoolExecutor(max_workers=8)
    futs = []
    g = torch.Generator(device=dev).manual_seed(a.seed)
    # warm-up (cudnn autotune, carga del VAE) fuera del cronómetro
    gen.sample(torch.zeros(2, dtype=torch.long), steps=2, cfg=cfg_scale, generator=None, **kw)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t_gen, n_tot = 0.0, 0
    for c in sel:
        (out / class_names[c]).mkdir(parents=True, exist_ok=True)
        for i in range(0, a.n_per_class, batch):
            nb = min(batch, a.n_per_class - i)
            labels = torch.full((nb,), c, dtype=torch.long)
            t0 = time.perf_counter()
            imgs = gen.sample(labels, steps=a.steps, cfg=cfg_scale, generator=g, **kw)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_gen += time.perf_counter() - t0
            n_tot += nb
            arr = imgs.permute(0, 2, 3, 1).numpy()
            for j in range(nb):
                futs.append(pool.submit(save_png, arr[j],
                                        out / class_names[c] / f"{a.start_index + i + j:04d}.png"))
        print(f"[sample] {class_names[c]}: {a.n_per_class} imgs  ({n_tot / t_gen:.2f} img/s)")
    t_w = time.perf_counter()
    for f in futs:
        f.result()
    pool.shutdown()
    t_write = time.perf_counter() - t_w
    steps = a.steps or getattr(gen, "steps", None)
    solver = kw.get("solver", getattr(gen, "solver", None))
    try:
        from luadgen.models.flow_matching import nfe

        n_fe = nfe(solver, steps) if kind in ("flow", "dit") else steps
    except Exception:
        n_fe = steps
    lg = getattr(gen, "last_guidance", None)
    prof = {"model": kind, "name": getattr(gen, "name", kind), "ckpt": str(a.ckpt),
            "n_images": n_tot, "classes": [class_names[c] for c in sel],
            "steps": steps, "solver": solver, "nfe_per_image": n_fe,
            "net_evals_per_image": lg.net_evals if lg is not None else None,  # con CFG/intervalo reales
            "cfg": cfg_scale, "cfg_interval": a.cfg_interval, "cads": a.cads,
            "weights": a.weights, "autoguide": a.guide,
            "truncation": a.truncation, "batch": batch, "dtype": a.dtype,
            "img_per_s": n_tot / t_gen, "seconds_generate_incl_vae_decode": t_gen,
            "seconds_png_write_tail": t_write,
            "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0,
            "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
            "seed": a.seed, "torch": torch.__version__}
    (out / "sampling_profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
    print(json.dumps(prof, indent=2))
    return prof


if __name__ == "__main__":
    main()
