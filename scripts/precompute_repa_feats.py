"""Precalcula los objetivos REPA del DiT v2: tokens de parche de un codificador congelado sobre TRAIN.

    python scripts/precompute_repa_feats.py                  # Kaiko ViT-B/16 (por defecto)
    python scripts/precompute_repa_feats.py --limit 64 --out <scratch>/smoke.npy   # smoke

Codificador (decisión del usuario, 23/11/2026): Kaiko "towards large pathology FMs" ViT-B/16 (DINO sobre
TCGA; timm `hf-hub:1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms`). NO se usa en
ninguna métrica (evaluamos con Inception, DINOv2-L y Phikon) → no contamina la evaluación; posible
afinidad con Phikon (también ViT-B SSL sobre TCGA) declarada en el paper.

* Entrada 256×256 nativa (patch 16 → rejilla 16×16 = la de DiT-S/2 sobre el latente 32×32), pos-embed
  interpolado por timm (`dynamic_img_size`); normalización del pretrained_cfg del modelo.
* Salida: tokens de parche tras la norma final (sin CLS/registros) → (N, 256, 768) float16 en
  `{cache}/repa/kaiko_vitb16_train.npy` (~5.3 GB) + `_meta.json`.
* Orden = el de `{cache}/patches/train_images.npy` = parche i de las filas de latentes i·8+k (se comprueba
  con las etiquetas). La D4 nº k se aplica después, en entrenamiento, sobre la rejilla (train_utils.RepaTargets).
* Diagnóstico de esa aproximación (meta["d4_check"]): coseno medio por token entre feats(D_k x) y
  D_k(feats(x)) en `--check-n` parches, para cada k.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from luadgen.eval.features import set_hf_home  # noqa: E402
from luadgen.models.vae import dihedral  # noqa: E402
from luadgen.utils.common import gpu_lock, load_config  # noqa: E402

KAIKO = "hf-hub:1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms"


class TokenEncoder:
    def __init__(self, name: str, device):
        import timm
        from timm.data import resolve_data_config

        self.device = torch.device(device)
        self.model = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True)
        self.model = self.model.to(self.device).eval().requires_grad_(False)
        dc = resolve_data_config({}, model=self.model)
        self.mean = torch.tensor(dc["mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(dc["std"], device=self.device).view(1, 3, 1, 1)
        self.n_prefix = int(getattr(self.model, "num_prefix_tokens", 1))
        self.data_config = {k: (list(v) if isinstance(v, tuple) else v) for k, v in dc.items()}

    @torch.no_grad()
    def __call__(self, x_u8_nchw: torch.Tensor) -> torch.Tensor:
        x = x_u8_nchw.to(self.device, non_blocking=True).float().div_(255.0)
        x = (x - self.mean) / self.std
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            tok = self.model.forward_features(x)
        return tok[:, self.n_prefix:].float()  # (B, G², D)


def d4_check(enc: TokenEncoder, imgs: np.ndarray, batch: int) -> dict:
    x = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2)
    base = torch.cat([enc(x[i:i + batch]) for i in range(0, len(x), batch)])
    g = int(round(base.shape[1] ** 0.5))
    grid = base.transpose(1, 2).reshape(len(x), -1, g, g)
    out = {}
    for k in range(8):
        fk = torch.cat([enc(dihedral(x[i:i + batch], k)) for i in range(0, len(x), batch)])
        approx = dihedral(grid, k).flatten(2).transpose(1, 2)
        out[str(k)] = float(F.cosine_similarity(fk, approx, dim=-1).mean())
    # referencia: coseno medio entre tokens de parches DISTINTOS (misma posición)
    perm = torch.roll(torch.arange(len(x)), 1)
    out["unrelated_patches_same_position"] = float(F.cosine_similarity(base, base[perm], dim=-1).mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default=KAIKO)
    ap.add_argument("--split", default="train")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="solo los N primeros parches (smoke)")
    ap.add_argument("--check-n", type=int, default=256)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    set_hf_home(cfg)
    cache = Path(cfg["paths"]["cache"])
    out = Path(a.out) if a.out else cache / "repa" / f"kaiko_vitb16_{a.split}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs = np.load(cache / "patches" / f"{a.split}_images.npy", mmap_mode="r")
    n = min(a.limit, len(imgs)) if a.limit else len(imgs)
    # coherencia de orden con los latentes: etiquetas de parche repetidas ×T == etiquetas de latentes
    import pandas as pd

    meta_csv = pd.read_csv(cache / "patches" / f"{a.split}_meta.csv")
    lat_y = np.load(cache / "latents" / f"{a.split}_latent_labels.npy")
    T = len(lat_y) // len(meta_csv)
    if not np.array_equal(np.repeat(meta_csv["label"].to_numpy(), T), lat_y):
        raise SystemExit("ERROR: el orden de parches no coincide con el de los latentes")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    enc = TokenEncoder(a.encoder, dev)
    probe = enc(torch.from_numpy(np.ascontiguousarray(imgs[:2])).permute(0, 3, 1, 2))
    ntok, dim = probe.shape[1:]
    print(f"[repa] {a.encoder}: {ntok} tokens × {dim} (prefijo {enc.n_prefix}), {n} parches → {out}", flush=True)
    mm = np.lib.format.open_memmap(out.with_suffix(".npy.tmp") if out.suffix == ".npy" else out,
                                   mode="w+", dtype=np.float16, shape=(n, ntok, dim))
    t1 = time.perf_counter()
    for i in range(0, n, a.batch):
        xb = torch.from_numpy(np.ascontiguousarray(imgs[i:min(i + a.batch, n)])).permute(0, 3, 1, 2)
        mm[i:i + xb.shape[0]] = enc(xb).half().cpu().numpy()
        if (i // a.batch) % 40 == 0:
            print(f"[repa] {i + xb.shape[0]}/{n} ({(i + xb.shape[0]) / (time.perf_counter() - t1):.0f} img/s)",
                  flush=True)
    mm.flush()
    del mm
    t_enc = time.perf_counter() - t1
    tmp = out.with_suffix(".npy.tmp")
    if tmp.exists():
        tmp.replace(out)
    chk = d4_check(enc, imgs[:min(a.check_n, n)], a.batch) if a.check_n else None
    meta = {"encoder": a.encoder, "split": a.split, "n_patches": n, "tokens": int(ntok), "dim": int(dim),
            "input_px": int(imgs.shape[1]), "num_prefix_tokens_dropped": enc.n_prefix,
            "data_config": enc.data_config, "dtype": "float16", "latent_T": int(T),
            "order": "patch i == latent rows i*T+k; D4 k applied on the token grid at train time",
            "d4_check_token_cosine": chk, "seconds_encode": t_enc, "img_per_s": n / t_enc,
            "seconds_total": time.perf_counter() - t0,
            "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0}
    Path(str(out).replace(".npy", "_meta.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    with gpu_lock("precompute_repa"):
        main()
