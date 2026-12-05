"""Codifica los parches curados al latente del VAE SD (congelado) con aumento diedral D4.

Entrada : {cache}/patches/{split}_images.npy  uint8 (N,256,256,3) (memmap) + {split}_meta.csv
Salida  : {cache}/latents/{split}_latents.npy  float16 (N*T,4,32,32)   (T=8 si dihedral)
          {cache}/latents/{split}_latent_labels.npy int64 (N*T,)
          {cache}/latents/{split}_latents_meta.json (orden, stats por canal, img/s, ...)

Orden de filas: MUESTRA-MAYOR → fila = i*T + k, con k = rot*2 + flip (rot∈0..3, flip∈{0,1};
ver `luadgen.models.vae.dihedral`). Las etiquetas son `np.repeat(labels, T)`.

Se codifican las imágenes TRANSFORMADAS (correcto por construcción) usando la MEDIA del
posterior. `--check-equivariance N` mide el error relativo de aplicar la transformación en
el latente en vez de en la imagen (para justificar/descartar el atajo, 8× más rápido).
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from luadgen.models.vae import VAE, dihedral  # noqa: E402
from luadgen.utils.common import get_logger, gpu_lock, load_config  # noqa: E402

log = get_logger("encode_latents")


def read_labels(meta_csv: Path, n: int) -> np.ndarray:
    with open(meta_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if "idx" in rows[0]:
        rows.sort(key=lambda r: int(r["idx"]))
    lab = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    assert lab.shape[0] == n, f"meta ({lab.shape[0]}) y imágenes ({n}) no coinciden"
    return lab


def prefetch(arr, bs: int, limit: int, pin: bool):
    """Hilo lector: memmap → tensores (pinned) mientras la GPU codifica el lote anterior."""
    q: queue.Queue = queue.Queue(maxsize=4)

    def work():
        for i in range(0, limit, bs):
            t = torch.from_numpy(np.ascontiguousarray(arr[i:min(i + bs, limit)]))
            q.put((i, t.pin_memory() if pin else t))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


@torch.no_grad()
def check_equivariance(vae: VAE, imgs: np.ndarray, n: int, batch: int) -> dict:
    x = torch.from_numpy(np.ascontiguousarray(imgs[:n])).to(vae.device).permute(0, 3, 1, 2)
    z = vae.encode(x, batch=batch)
    res = {}
    for k in range(1, 8):
        zt_img = vae.encode(dihedral(x, k), batch=batch)
        zt_lat = dihedral(z, k)
        rel = ((zt_img - zt_lat).norm() / zt_img.norm()).item()
        res[str(k)] = {"rel_l2": rel,
                       "mse_vs_latent_var": ((zt_img - zt_lat).pow(2).mean() / zt_img.var()).item()}
    return res


def encode_split(cfg: dict, split: str, a, vae: VAE) -> dict:
    cache = Path(cfg["paths"]["cache"])
    img_path = cache / "patches" / f"{split}_images.npy"
    if not img_path.exists():
        log.warning(f"no existe {img_path}; se omite {split}")
        return {}
    imgs = np.load(img_path, mmap_mode="r")
    N = imgs.shape[0] if not a.limit else min(a.limit, imgs.shape[0])
    labels = read_labels(cache / "patches" / f"{split}_meta.csv", imgs.shape[0])[:N]
    T = 8 if (cfg["latent"].get("dihedral_aug", True) and not a.no_dihedral) else 1
    out_dir = Path(a.out_dir) if a.out_dir else cache / "latents"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(out_dir / f"{split}_latents.npy.tmp.npy", mode="w+",
                                    dtype=np.float16, shape=(N * T, 4, 32, 32))
    s1 = torch.zeros(4, dtype=torch.float64, device=vae.device)
    s2 = torch.zeros(4, dtype=torch.float64, device=vae.device)
    g = torch.Generator(device=vae.device).manual_seed(int(cfg.get("seed", 1234)))
    torch.cuda.synchronize() if vae.device.type == "cuda" else None
    t0 = time.perf_counter()
    for i, xb in prefetch(imgs, a.read_batch, N, vae.device.type == "cuda"):
        x = xb.to(vae.device, non_blocking=True).permute(0, 3, 1, 2)  # uint8 NCHW
        zs = torch.stack([vae.encode(dihedral(x, k), batch=a.batch, sample=a.sample, generator=g)
                          for k in range(T)], 1)  # (b,T,4,32,32) muestra-mayor
        zf = zs.reshape(-1, 4, 32, 32)
        s1 += zf.double().sum((0, 2, 3))
        s2 += zf.double().pow(2).sum((0, 2, 3))
        out[i * T:(i + xb.shape[0]) * T] = zf.half().cpu().numpy()
        done = i + xb.shape[0]
        if (i // a.read_batch) % 20 == 0:
            el = time.perf_counter() - t0
            log.info(f"{split}: {done}/{N} parches  {done * T / el:.1f} img/s (VAE enc)")
    if vae.device.type == "cuda":
        torch.cuda.synchronize()
    el = time.perf_counter() - t0
    out.flush()
    del out
    final = out_dir / f"{split}_latents.npy"
    (out_dir / f"{split}_latents.npy.tmp.npy").replace(final)
    np.save(out_dir / f"{split}_latent_labels.npy", np.repeat(labels, T))
    cnt = float(N * T * 32 * 32)
    mean = (s1 / cnt)
    std = (s2 / cnt - mean ** 2).sqrt()
    meta = {"split": split, "n_patches": int(N), "T": T, "rows": int(N * T),
            "order": "row = i*T + k; k = rot*2 + flip (rot90 x rot, then horizontal flip)",
            "posterior": "sample" if a.sample else "mean", "vae": cfg["latent"]["vae"],
            "scale": cfg["latent"]["scale"], "dtype": "float16",
            "channel_mean": mean.tolist(), "channel_std": std.tolist(),
            "seconds": el, "img_per_s": N * T / el,
            "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30
            if vae.device.type == "cuda" else 0.0,
            "class_counts_patches": np.bincount(labels, minlength=len(cfg["classes"])).tolist()}
    (out_dir / f"{split}_latents_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info(f"{split}: {N}×{T} latentes en {el:.1f}s → {N * T / el:.1f} img/s; "
             f"std canal={[round(v, 3) for v in meta['channel_std']]}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/default.yaml"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--batch", type=int, default=32, help="imágenes por forward del encoder")
    ap.add_argument("--read-batch", type=int, default=64, help="parches por lectura de disco")
    ap.add_argument("--no-dihedral", action="store_true")
    ap.add_argument("--sample", action="store_true", help="muestrea el posterior en vez de la media")
    ap.add_argument("--limit", type=int, default=0, help="solo los primeros N parches (pruebas)")
    ap.add_argument("--check-equivariance", type=int, default=0, metavar="N")
    ap.add_argument("--out-dir", default=None, help="def. {cache}/latents (usar otro para pruebas)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    vae = VAE(cfg["latent"]["vae"], cfg["latent"]["scale"], dev,
              cache_dir=str(Path(cfg["paths"]["cache"]) / "hf"))
    report = {}
    if a.check_equivariance:
        imgs = np.load(Path(cfg["paths"]["cache"]) / "patches" / f"{a.splits[0]}_images.npy",
                       mmap_mode="r")
        report["equivariance"] = check_equivariance(vae, imgs, a.check_equivariance, a.batch)
        log.info(f"equivarianza (rel L2 latente-transf vs imagen-transf): "
                 f"{ {k: round(v['rel_l2'], 4) for k, v in report['equivariance'].items()} }")
        (Path(cfg["paths"]["cache"]) / "latents").mkdir(parents=True, exist_ok=True)
        (Path(cfg["paths"]["cache"]) / "latents" / "equivariance_check.json").write_text(
            json.dumps(report["equivariance"], indent=2), encoding="utf-8")
    for s in a.splits:
        report[s] = encode_split(cfg, s, a, vae)


if __name__ == "__main__":
    with gpu_lock("encode_latents"):
        main()
