"""Verifica que la ruta en memoria (luadgen.eval.features + metrics) reproduce clean-fid.

1. Genera (o toma de los parches reales si existen) dos conjuntos de imágenes 256×256, los
   guarda como PNG en {work}/tmp/verify_cleanfid/{a,b}.
2. FID con ``cleanfid.fid.compute_fid(a, b, mode="clean")`` (ruta de carpetas de clean-fid).
3. FID con nuestra ruta: features desde arrays uint8 en memoria + frechet_distance float64.
4. Compara features (max |Δ|) y FID (|Δ| < tol); mide img/s de extracción.

    python scripts/verify_cleanfid.py [--n 300] [--bench 1000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # consola cp1252 en Windows

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval import metrics as M  # noqa: E402
from luadgen.utils.common import get_logger, load_config  # noqa: E402

log = get_logger("verify_cleanfid")


def synthetic_he_like(n, seed):
    """Imágenes aleatorias suaves con paleta rosa/morada (no triviales para Inception)."""
    import torch
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(seed)
    z = torch.rand(n, 3, 16, 16, generator=g)
    x = F.interpolate(z, size=256, mode="bicubic", align_corners=False)
    x = x + 0.15 * torch.rand(n, 3, 256, 256, generator=g)
    base = torch.tensor([0.85, 0.55, 0.75]).view(1, 3, 1, 1)
    x = (base * (0.4 + 0.6 * x)).clamp(0, 1)
    return (x.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--bench", type=int, default=1000, help="nº imágenes para medir img/s (0 = no)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tol", type=float, default=1e-2)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    work = Path(cfg["paths"]["work"])
    root = work / "tmp" / "verify_cleanfid"
    real_ok = (Fe.patches_dir(cfg) / "test_images.npy").exists()
    if real_ok:
        imgs, _ = Fe.load_real_split(cfg, "test")
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(imgs), min(2 * args.n, len(imgs)), replace=False))
        arr = np.asarray(imgs[idx])
        a, b = arr[: len(arr) // 2], arr[len(arr) // 2:]
        src = "real test patches"
    else:
        a, b = synthetic_he_like(args.n, 0), synthetic_he_like(args.n, 1)
        b[:, :, :, 1] = (b[:, :, :, 1] * 0.85).astype(np.uint8)  # desplaza la distribución
        src = "synthetic random H&E-like arrays"
    for name, arr in (("a", a), ("b", b)):
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.png"):
            f.unlink()
        for i, im in enumerate(arr):
            Image.fromarray(im).save(d / f"{i:05d}.png")

    # --- ruta clean-fid (carpetas). clean-fid descarga el TorchScript en el cwd en Windows:
    import torch
    from cleanfid import fid as cfid

    wdir = work / "weights" / "cleanfid"
    wdir.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(wdir)
    try:
        t0 = time.perf_counter()
        fid_ref = cfid.compute_fid(str(root / "a"), str(root / "b"), mode="clean", num_workers=0, batch_size=50,
                                   device=torch.device(args.device), use_dataparallel=False, verbose=False)
        t_ref = time.perf_counter() - t0
        model = cfid.build_feature_extractor("clean", torch.device(args.device), use_dataparallel=False)
        # En Windows, get_folder_features lista cada PNG dos veces (glob insensible a mayúsculas con
        # 'png' y 'PNG' en EXTENSIONS) -> se usa la lista de ficheros explícita (misma ruta interna).
        n_listed = len(sorted([f for e in cfid.EXTENSIONS for f in cfid.glob(os.path.join(str(root / "a"), f"**/*.{e}"), recursive=True)]))
        files_a, files_b = sorted(map(str, (root / "a").glob("*.png"))), sorted(map(str, (root / "b").glob("*.png")))
        fa_ref = cfid.get_files_features(files_a, model, num_workers=0, batch_size=50, device=torch.device(args.device),
                                         mode="clean", verbose=False)
        fb_ref = cfid.get_files_features(files_b, model, num_workers=0, batch_size=50, device=torch.device(args.device),
                                         mode="clean", verbose=False)
        fid_ref_files = cfid.fid_from_feats(fa_ref, fb_ref)
    finally:
        os.chdir(cwd)

    # --- nuestra ruta (arrays en memoria + PNG)
    ext = Fe.get_extractor("inception", args.device, cfg)
    t0 = time.perf_counter()
    fa = Fe.features_from_array(ext, a)
    fb = Fe.features_from_array(ext, b)
    t_ours = time.perf_counter() - t0
    fa_png = Fe.features_from_files(ext, sorted((root / "a").glob("*.png")))
    fid_ours = M.fid_from_feats(fa, fb)
    rep = {
        "source": src, "n_per_set": int(len(a)),
        "fid_cleanfid_compute_fid_folder_raw": float(fid_ref),
        "cleanfid_folder_listed_files_for_n": [n_listed, int(len(a))],
        "fid_cleanfid_files": float(fid_ref_files), "fid_ours_in_memory": float(fid_ours),
        "abs_diff": float(abs(fid_ref_files - fid_ours)),
        "feat_maxabs_diff_array_vs_cleanfid": float(np.abs(fa - fa_ref).max()),
        "feat_maxabs_diff_png_vs_cleanfid": float(np.abs(fa_png - fa_ref).max()),
        "feat_scale_mean_abs": float(np.abs(fa_ref).mean()),
        "seconds_cleanfid": t_ref, "seconds_ours": t_ours,
        "passed": bool(abs(fid_ref_files - fid_ours) < args.tol),
    }
    if args.bench:
        x = np.concatenate([a, b] * int(np.ceil(args.bench / (len(a) + len(b)))))[: args.bench]
        import torch

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        Fe.features_from_array(ext, x, batch_size=100)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rep["bench_inception_img_per_s"] = args.bench / dt
        rep["bench_n"] = args.bench
        t0 = time.perf_counter()
        pre = ext.preprocess(x[:200])
        rep["cpu_resize_single_thread_img_per_s"] = 200 / (time.perf_counter() - t0)
        xt = pre.to(args.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            ext.forward(xt[:100])
        torch.cuda.synchronize()
        rep["gpu_forward_only_img_per_s"] = 300 / (time.perf_counter() - t0)
        rep["vram_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(json.dumps(rep, indent=1))
    out = Path(cfg["paths"]["results"]) / "verify_cleanfid.json"
    out.write_text(json.dumps(rep, indent=1))
    if not rep["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    from luadgen.utils.common import gpu_lock

    with gpu_lock("eval_verify_cleanfid"):  # serializa la GPU entre agentes (OOM en vez de spill a RAM compartida)
        main()
