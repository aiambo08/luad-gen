"""Techo del enfoque latente: reconstrucciones del VAE de SD (encode→decode) de parches REALES.

    python scripts/vae_recon_ceiling.py [--out-root C:/Users/niaib/luad_work/samples] [--device cuda]

Escribe (formato de sintéticos, contrato §3) y luego se evalúan con scripts/evaluate.py:
* ``{out-root}/vae_recon_test/{clase}/*.png``: reconstrucción de TODO test → evaluar contra test
  ("rFID"): pérdida atribuible solo al VAE (mismas imágenes, emparejadas).
* ``{out-root}/vae_recon_val/{clase}/*.png``: reconstrucción de min(200, n_c) parches de val por
  clase → evaluar contra test: comparable con el suelo real "@200/clase" de results/real_floor.json
  (val vs test) y con los generadores (200/clase vs test). Es el mejor resultado posible para un
  generador latente perfecto que reprodujera la distribución real tras pasar por el VAE.
Además guarda results/vae_recon_stats.json con PSNR/MSE por clase (en píxeles) e img/s.

Mismo VAE y misma codificación que el entrenamiento (media del posterior × 0.18215, bf16 en GPU).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval.runner import save_json  # noqa: E402
from luadgen.utils.common import CLASSES, get_logger, gpu_lock, load_config, seed_everything  # noqa: E402

log = get_logger("vae_recon_ceiling")


def save_png(img, path):
    from PIL import Image

    Image.fromarray(img).save(path, compress_level=1)


def psnr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).reshape(len(a), -1).mean(1)
    return 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10)), mse


def reconstruct(vae, imgs: np.ndarray, batch: int, enc_batch: int) -> tuple[np.ndarray, float]:
    out = np.empty_like(imgs)
    dev = vae.device
    t = 0.0
    for s in range(0, len(imgs), batch):
        x = torch.from_numpy(np.ascontiguousarray(imgs[s:s + batch]))  # uint8 NHWC
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        z = vae.encode(x, batch=enc_batch)
        r = vae.decode(z, batch=enc_batch)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t += time.perf_counter() - t0
        out[s:s + len(x)] = r.permute(0, 2, 3, 1).cpu().numpy()
    return out, t


def run_split(cfg, vae, split: str, n_per_class: int | None, out_dir: Path, args, rng) -> dict:
    imgs, y = Fe.load_real_split(cfg, split)
    if n_per_class is not None:
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), min(n_per_class, int((y == c).sum())),
                                                 replace=False) for c in np.unique(y)]))
    else:
        idx = np.arange(len(y))
    if args.limit:  # solo smoke tests
        idx = np.sort(np.concatenate([np.flatnonzero(y == c)[:args.limit] for c in np.unique(y)]))
    src = np.asarray(imgs[idx])
    rec, t = reconstruct(vae, src, args.batch, args.enc_batch)
    ps, mse = psnr(src, rec)
    ys = y[idx]
    pool = ThreadPoolExecutor(8)
    futs = []
    for c in np.unique(ys):
        (out_dir / CLASSES[c]).mkdir(parents=True, exist_ok=True)
    counters = {}
    for j, (im, c) in enumerate(zip(rec, ys)):
        i = counters.get(c, 0)
        counters[c] = i + 1
        futs.append(pool.submit(save_png, im, out_dir / CLASSES[c] / f"{i:04d}.png"))
    for f in futs:
        f.result()
    pool.shutdown()
    st = {"split": split, "n": int(len(idx)), "n_per_class_cap": n_per_class, "out_dir": str(out_dir),
          "seconds_encode_decode": t, "img_per_s": len(idx) / max(t, 1e-9),
          "psnr_mean": float(ps.mean()), "mse_mean": float(mse.mean()),
          "per_class": {CLASSES[c]: {"n": int((ys == c).sum()), "psnr_mean": float(ps[ys == c].mean())}
                        for c in np.unique(ys)},
          "source_indices_sha": __import__("hashlib").sha256(idx.astype(np.int64).tobytes()).hexdigest()[:16]}
    (out_dir / "sampling_profile.json").write_text(json.dumps(
        {"model": "vae_recon", "name": f"vae_recon_{split}", "n_images": int(len(idx)),
         "img_per_s": st["img_per_s"], "steps": 0,
         "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if vae.device.type == "cuda" else 0.0},
        indent=2), encoding="utf-8")
    log.info(f"{split}: {len(idx)} reconstrucciones, PSNR {ps.mean():.2f} dB, {st['img_per_s']:.1f} img/s → {out_dir}")
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default="C:/Users/niaib/luad_work/samples")
    ap.add_argument("--val-per-class", type=int, default=200)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--enc-batch", type=int, default=16)
    ap.add_argument("--vae", default="stabilityai/sd-vae-ft-ema")
    ap.add_argument("--limit", type=int, default=0, help="(smoke) máx. imágenes por clase")
    ap.add_argument("--stats-out", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    seed_everything(cfg["seed"])
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    from luadgen.models.vae import VAE

    vae = VAE(a.vae, scale=0.18215, device=dev)
    rng = np.random.default_rng(0)
    root = Path(a.out_root)
    stats = {"type": "vae_recon", "vae": a.vae, "device": str(dev),
             "splits": {"test": run_split(cfg, vae, "test", None, root / "vae_recon_test", a, rng),
                        "val": run_split(cfg, vae, "val", a.val_per_class, root / "vae_recon_val", a, rng)}}
    out = Path(a.stats_out) if a.stats_out else Path(cfg["paths"]["results"]) / "vae_recon_stats.json"
    save_json(stats, out)
    log.info(f"guardado {out}")


if __name__ == "__main__":
    import contextlib

    _cpu = any(x == "--device=cpu" for x in sys.argv) or (
        "--device" in sys.argv and sys.argv.index("--device") + 1 < len(sys.argv)
        and sys.argv[sys.argv.index("--device") + 1] == "cpu")
    with (contextlib.nullcontext() if _cpu else gpu_lock("vae_recon_ceiling")):
        main()
