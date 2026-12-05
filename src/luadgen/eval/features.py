"""Extracción de features por lotes en GPU para evaluación de generadores.

Extractores
-----------
* ``inception`` (por defecto): InceptionV3 TorchScript de clean-fid (pool3, 2048-d) con el
  protocolo de redimensionado **clean** de clean-fid (PIL bicúbico en float32 por canal a
  299×299, sin cuantizar). El FID calculado con estas features coincide con
  ``cleanfid.fid.compute_fid(..., mode="clean")`` (verificado numéricamente, ver
  ``scripts/verify_cleanfid.py``).
* ``dinov2`` (opcional): ViT-L/14 DINOv2 (timm, pesos safetensors), CLS 1024-d, entrada 224 —
  el mismo codificador que FD_DINOv2 de Stein et al. (NeurIPS 2023, arXiv 2306.04675). Espacio
  genérico NO-ImageNet-supervisado (complementa a Inception, cuyo FID puede "engañarse" igualando
  clases de ImageNet, Kynkäänniemi et al. 2023). No se usa en ningún entrenamiento → juez limpio.
* ``phikon`` (opcional): ViT-B/16 de Owkin entrenado con iBOT en histología (transformers,
  safetensors), CLS 768-d, entrada 224. Extractor de dominio para PRDC/DCR.

Fuentes de imágenes
-------------------
* Arrays uint8 ``(N,H,W,3)`` (memmap de ``{cache}/patches/{split}_images.npy``).
* Carpetas de PNG ``DIR/{class_name}/*.png`` (sintéticos, contrato §3).

Caché de features reales: ``{cache}/feats/{extractor}_{split}[_d8].npy`` + ``..._labels.npy``
+ ``..._info.json`` (invalidada si cambia el tamaño/mtime de las imágenes del split).
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from luadgen.utils.common import CLASSES, get_logger

log = get_logger("luadgen.eval.features")

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_WORK = "C:/Users/niaib/luad_work"


def _work_dir(cfg: dict | None) -> Path:
    if cfg is not None and "paths" in cfg and "work" in cfg["paths"]:
        return Path(cfg["paths"]["work"])
    return Path(os.environ.get("LUADGEN_WORK", DEFAULT_WORK))


def set_hf_home(cfg: dict | None = None) -> None:
    """Pesos descargados (HF hub / timm) fuera de OneDrive."""
    os.environ.setdefault("HF_HOME", str(_work_dir(cfg) / "hf_cache"))


# --------------------------------------------------------------------------------------
# Extractores
# --------------------------------------------------------------------------------------
class FeatureExtractor:
    name: str = "base"
    dim: int = 0

    def preprocess(self, batch_u8: np.ndarray) -> torch.Tensor:  # CPU (hilos)
        raise NotImplementedError

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # GPU
        raise NotImplementedError


class InceptionCleanFID(FeatureExtractor):
    """InceptionV3 de clean-fid en modo ``clean`` (resize PIL bicúbico float, 299×299)."""

    name = "inception"
    dim = 2048

    def __init__(self, device: str | torch.device = "cuda", weights_dir: str | os.PathLike | None = None,
                 cfg: dict | None = None):
        from cleanfid.inception_torchscript import InceptionV3W
        from cleanfid.resize import build_resizer

        weights_dir = Path(weights_dir) if weights_dir else _work_dir(cfg) / "weights" / "cleanfid"
        weights_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        # InceptionV3W descarga inception-2015-12-05.pt (TorchScript de NVlabs) si no existe.
        self.model = InceptionV3W(str(weights_dir), download=True, resize_inside=False).to(self.device).eval()
        self.fn_resize = build_resizer("clean")  # idéntico a clean-fid mode="clean"

    def _one(self, img: np.ndarray) -> np.ndarray:
        # cleanfid.ResizeDataset: fn_resize(uint8 HWC) -> float32 HWC en [0,255]
        return self.fn_resize(img)

    def preprocess(self, batch_u8: np.ndarray) -> torch.Tensor:
        out = np.stack([self._one(im) for im in batch_u8], 0)  # (B,299,299,3) float32
        return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.to(self.device, non_blocking=True)).float()


class _ViTDomain(FeatureExtractor):
    """Base para extractores ViT de dominio: resize GPU a 224 (bilinear+antialias), norm, CLS."""

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    size = 224
    interp = "bilinear"

    def preprocess(self, batch_u8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(batch_u8)).permute(0, 3, 1, 2)  # uint8 BCHW

    def _prep_gpu(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device, non_blocking=True).float() / 255.0
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode=self.interp, antialias=True,
                              align_corners=False)
            if self.interp == "bicubic":
                x = x.clamp(0, 1)
        m = torch.tensor(self.mean, device=self.device).view(1, 3, 1, 1)
        s = torch.tensor(self.std, device=self.device).view(1, 3, 1, 1)
        return (x - m) / s


class DinoV2(_ViTDomain):
    name = "dinov2"
    dim = 384

    def __init__(self, device="cuda", cfg: dict | None = None, model_name="vit_large_patch14_dinov2.lvd142m"):
        set_hf_home(cfg)
        import timm

        self.device = torch.device(device)
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=self.size)
        self.model = self.model.to(self.device).eval()
        self.dim = self.model.num_features

    @torch.no_grad()
    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            f = self.model(self._prep_gpu(x))
        return f.float()


class Phikon(_ViTDomain):
    name = "phikon"
    dim = 768

    def __init__(self, device="cuda", cfg: dict | None = None, repo="owkin/phikon"):
        set_hf_home(cfg)
        from transformers import ViTModel

        self.device = torch.device(device)
        # use_safetensors=True: nunca se deserializa pickle
        self.model = ViTModel.from_pretrained(repo, add_pooling_layer=False, use_safetensors=True)
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.model(pixel_values=self._prep_gpu(x)).last_hidden_state[:, 0]
        return out.float()


class _TimmDomain(_ViTDomain):
    """Extractor timm genérico (salida = ``model(x)`` con ``num_classes`` por defecto del repo)."""

    repo = ""
    kwargs: dict = {}
    weights_bf16 = False

    def __init__(self, device="cuda", cfg: dict | None = None):
        set_hf_home(cfg)
        import timm

        self.device = torch.device(device)
        self.model = timm.create_model(self.repo, pretrained=True, **self.kwargs).to(self.device).eval()
        if self.weights_bf16 and self.device.type == "cuda":
            self.model = self.model.to(torch.bfloat16)  # ViT-g: 4.5 GB en fp32 no deja sitio en 8 GB

    @torch.no_grad()
    def forward(self, x):
        x = self._prep_gpu(x)
        if self.weights_bf16 and self.device.type == "cuda":
            x = x.to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            f = self.model(x)
        return f.float()


class ClipL14(_TimmDomain):
    """CLIP ViT-L/14@336 (OpenAI) para CMMD (Jayasumana et al., CVPR 2024): embedding de imagen proyectado
    (768-d; la cabeza de timm es la proyección de CLIP). Sin normalizar: ``metrics.cmmd`` normaliza L2."""

    name = "clip"
    dim = 768
    repo = "hf-hub:timm/vit_large_patch14_clip_336.openai"  # model.safetensors
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    size = 336
    interp = "bicubic"


class HOptimus0(_TimmDomain):
    """H-optimus-0 (Bioptimus, ViT-g/14, Apache-2.0; repo *gated*: requiere sesión de HF y aceptar condiciones).
    CLS 1536-d; normalización de la ficha del modelo."""

    name = "hoptimus0"
    dim = 1536
    repo = "hf-hub:bioptimus/H-optimus-0"
    kwargs = {"init_values": 1e-5, "dynamic_img_size": False}
    weights_bf16 = True
    mean = (0.707223, 0.578729, 0.703617)
    std = (0.211883, 0.230117, 0.177517)


class PhikonV2(Phikon):
    """Phikon-v2 (Owkin, ViT-L, sin gating; licencia propia de Owkin). Alternativa a H-optimus-0 sin sesión de HF,
    aunque de la misma familia que Phikon."""

    name = "phikon2"
    dim = 1024

    def __init__(self, device="cuda", cfg: dict | None = None, repo="owkin/phikon-v2"):
        set_hf_home(cfg)
        from transformers import AutoModel

        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(repo, use_safetensors=True).to(self.device).eval()


_EXTRACTORS: dict[str, Callable[..., FeatureExtractor]] = {
    "inception": InceptionCleanFID,
    "dinov2": DinoV2,
    "phikon": Phikon,
    "clip": ClipL14,
    "hoptimus0": HOptimus0,
    "phikon2": PhikonV2,
}
_EXTRACTOR_CACHE: dict[tuple, FeatureExtractor] = {}


def get_extractor(name: str = "inception", device: str | torch.device = "cuda", cfg: dict | None = None) -> FeatureExtractor:
    key = (name, str(device))
    if key not in _EXTRACTOR_CACHE:
        if name not in _EXTRACTORS:
            raise ValueError(f"extractor desconocido: {name} ({list(_EXTRACTORS)})")
        _EXTRACTOR_CACHE[key] = _EXTRACTORS[name](device=device, cfg=cfg)
    return _EXTRACTOR_CACHE[key]


# --------------------------------------------------------------------------------------
# Bucle de extracción (CPU preprocess en hilos, solapado con la GPU)
# --------------------------------------------------------------------------------------
def _load_png(path: str | os.PathLike) -> np.ndarray:
    # igual que cleanfid.ResizeDataset: PIL -> RGB -> np.uint8
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def dihedral_np(batch: np.ndarray, t: int) -> np.ndarray:
    """Transformación diedral t∈0..7 sobre (B,H,W,C): k=t//2 rot90 (antihorario) + flip horizontal si t%2."""
    k, flip = t // 2, t % 2
    out = np.rot90(batch, k=k, axes=(1, 2))
    if flip:
        out = out[:, :, ::-1]
    return np.ascontiguousarray(out)


def extract_features(extractor: FeatureExtractor, n: int, get_batch: Callable[[np.ndarray], np.ndarray],
                     batch_size: int = 100, num_threads: int = 12, desc: str = "") -> np.ndarray:
    """Extrae features de ``n`` imágenes; ``get_batch(idx)`` devuelve uint8 (B,H,W,3).

    El preprocesado de CPU (lectura + resize) se reparte en ``num_threads`` hilos (PIL libera
    el GIL) y se solapa con el forward en GPU del lote anterior.
    """
    feats = np.empty((n, extractor.dim), dtype=np.float32)
    if n == 0:
        return feats
    batches = [np.arange(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]
    pool = ThreadPoolExecutor(max_workers=num_threads)

    def prep(idx: np.ndarray) -> torch.Tensor:
        # parte el lote en trozos para los hilos
        chunks = np.array_split(idx, min(num_threads, len(idx)))
        parts = list(pool.map(lambda c: extractor.preprocess(get_batch(c)), chunks))
        t = torch.cat(parts, 0)
        return t.pin_memory() if torch.cuda.is_available() else t

    prefetch = ThreadPoolExecutor(max_workers=1)
    try:
        fut = prefetch.submit(prep, batches[0])
        for i, idx in enumerate(batches):
            x = fut.result()
            if i + 1 < len(batches):
                fut = prefetch.submit(prep, batches[i + 1])
            feats[idx[0]: idx[-1] + 1] = extractor.forward(x).cpu().numpy()
            if desc and (i % 50 == 0 or i == len(batches) - 1):
                log.info(f"{desc}: {idx[-1] + 1}/{n}")
    finally:
        prefetch.shutdown()
        pool.shutdown()
    return feats


def features_from_array(extractor: FeatureExtractor, arr: np.ndarray, indices: Sequence[int] | None = None,
                        batch_size: int = 100, num_threads: int = 12, dihedral: int = 0, desc: str = "") -> np.ndarray:
    """Features de un array uint8 (N,H,W,3) (memmap admitido). ``dihedral`` = transformación 0..7."""
    indices = np.arange(len(arr)) if indices is None else np.asarray(indices)

    def get_batch(ii):
        b = np.asarray(arr[indices[ii]])
        return dihedral_np(b, dihedral) if dihedral else b

    return extract_features(extractor, len(indices), get_batch, batch_size, num_threads, desc)


def features_from_files(extractor: FeatureExtractor, paths: Sequence[str | os.PathLike], batch_size: int = 100,
                        num_threads: int = 12, desc: str = "") -> np.ndarray:
    paths = list(paths)

    def get_batch(ii):
        return np.stack([_load_png(paths[i]) for i in ii], 0)

    return extract_features(extractor, len(paths), get_batch, batch_size, num_threads, desc)


# --------------------------------------------------------------------------------------
# Datos reales y sintéticos
# --------------------------------------------------------------------------------------
def patches_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["cache"]) / "patches"


def feats_dir(cfg: dict) -> Path:
    d = Path(cfg["paths"]["cache"]) / "feats"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_real_split(cfg: dict, split: str, mmap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (imágenes uint8 (N,256,256,3) memmap, labels int64 índice de modelo)."""
    import pandas as pd

    pdir = patches_dir(cfg)
    imgs = np.load(pdir / f"{split}_images.npy", mmap_mode="r" if mmap else None)
    meta = pd.read_csv(pdir / f"{split}_meta.csv")
    labels = labels_from_meta(meta)
    if len(labels) != len(imgs):
        raise ValueError(f"{split}: meta ({len(labels)}) y imágenes ({len(imgs)}) no coinciden")
    return imgs, labels


def labels_from_meta(meta) -> np.ndarray:
    """``label_name`` es la fuente de verdad (robusto a cambios de orden); se valida contra ``label``."""
    if "label_name" in meta.columns:
        lab = np.array([CLASSES.index(str(n)) for n in meta["label_name"]], dtype=np.int64)
        if "label" in meta.columns and not np.array_equal(lab, meta["label"].to_numpy().astype(np.int64)):
            log.warning("columna 'label' no coincide con CLASSES.index(label_name); se usa label_name")
        return lab
    return meta["label"].to_numpy().astype(np.int64)


def _file_sig(p: Path) -> dict:
    st = p.stat()
    return {"size": st.st_size, "mtime": int(st.st_mtime)}


def real_features(cfg: dict, split: str, extractor: str = "inception", device="cuda", dihedral8: bool = False,
                  batch_size: int = 100, num_threads: int = 12, force: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Features (cacheadas) de un split real. Con ``dihedral8`` devuelve 8N filas
    (orden: transformación-mayor, t=0..7) y labels repetidos."""
    fd = feats_dir(cfg)
    tag = f"{extractor}_{split}{'_d8' if dihedral8 else ''}"
    f_feat, f_lab, f_info = fd / f"{tag}.npy", fd / f"{tag}_labels.npy", fd / f"{tag}_info.json"
    img_path = patches_dir(cfg) / f"{split}_images.npy"
    sig = {"images": _file_sig(img_path), "meta": _file_sig(patches_dir(cfg) / f"{split}_meta.csv"),
           "extractor": extractor, "dihedral8": dihedral8}
    if not force and f_feat.exists() and f_info.exists():
        info = json.loads(f_info.read_text())
        if info.get("sig") == sig:
            return np.load(f_feat), np.load(f_lab)
        log.info(f"caché {tag} obsoleta; recalculando")
    imgs, labels = load_real_split(cfg, split)
    ext = get_extractor(extractor, device, cfg)
    import time

    t0 = time.perf_counter()
    if dihedral8:
        feats = np.concatenate([features_from_array(ext, imgs, batch_size=batch_size, num_threads=num_threads,
                                                    dihedral=t, desc=f"{tag} t={t}") for t in range(8)], 0)
        labels = np.tile(labels, 8)
    else:
        feats = features_from_array(ext, imgs, batch_size=batch_size, num_threads=num_threads, desc=tag)
    dt = time.perf_counter() - t0
    np.save(f_feat, feats)
    np.save(f_lab, labels)
    f_info.write_text(json.dumps({"sig": sig, "n": int(len(feats)), "seconds": dt,
                                  "img_per_s": len(feats) / max(dt, 1e-9)}, indent=1))
    log.info(f"{tag}: {len(feats)} feats en {dt:.1f}s ({len(feats) / max(dt, 1e-9):.0f} img/s)")
    return feats, labels


def list_synthetic(syn_dir: str | os.PathLike, classes: Sequence[str] = CLASSES) -> tuple[list[Path], np.ndarray]:
    """Lista ``DIR/{class_name}/*.png`` → (rutas ordenadas, labels índice de modelo)."""
    syn_dir = Path(syn_dir)
    paths, labels = [], []
    for ci, c in enumerate(classes):
        d = syn_dir / c
        if not d.is_dir():
            continue
        fs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
        paths += fs
        labels += [ci] * len(fs)
    if not paths:
        raise FileNotFoundError(f"sin imágenes en {syn_dir}/{{clase}}/")
    return paths, np.asarray(labels, dtype=np.int64)


def load_images(paths: Sequence[str | os.PathLike], num_threads: int = 12) -> np.ndarray:
    with ThreadPoolExecutor(num_threads) as pool:
        return np.stack(list(pool.map(_load_png, paths)), 0)


def synthetic_features(cfg: dict, syn_dir: str | os.PathLike, extractor: str = "inception", device="cuda",
                       batch_size: int = 100, num_threads: int = 12, cache: bool = True,
                       cache_only: bool = False) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """``cache_only``: no extrae nunca (FileNotFoundError si la caché no existe; uso en CPU con la GPU ocupada)."""
    paths, labels = list_synthetic(syn_dir)
    h = hashlib.sha1()
    for p in paths:
        st = p.stat()
        h.update(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode())
    key = h.hexdigest()[:16]
    f = feats_dir(cfg) / "syn" / f"{extractor}_{key}.npy"
    if cache and f.exists():
        return np.load(f), labels, paths
    if cache_only:
        raise FileNotFoundError(f"sin caché de features {extractor} para {syn_dir} ({f.name})")
    ext = get_extractor(extractor, device, cfg)
    feats = features_from_files(ext, paths, batch_size, num_threads, desc=f"syn {Path(syn_dir).name}")
    if cache:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, feats)
    return feats, labels, paths
