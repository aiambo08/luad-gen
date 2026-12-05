"""``PatchDataset``: lectura perezosa (memmap) de los parches generados por ``build_dataset``.

Contrato (``docs/INTERFACES.md`` §1)::

    ds = PatchDataset("train", cache_dir)        # cache_dir = {cache} o {cache}/patches
    x, y = ds[i]   # x: float32 (3,256,256) en [-1, 1]; y: int (índice en cfg['classes'])

El fichero ``.npy`` se abre con ``mmap_mode='r'`` la primera vez que se accede en cada
proceso (no se copia a RAM y el objeto es *picklable* para ``DataLoader`` con spawn).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

# Las 8 transformaciones del grupo diédrico D4, en el orden del contrato de latentes:
# t = 2·k + f  con k-rot90 ∈ 0..3 y flip ∈ {0, 1} (flip horizontal tras la rotación).
DIHEDRAL = [(k, f) for k in range(4) for f in range(2)]


def resolve_patch_dir(cache_dir: str | os.PathLike) -> Path:
    """Acepta tanto ``{cache}`` como ``{cache}/patches``."""
    p = Path(cache_dir)
    return p if any(p.glob("*_images.npy")) else p / "patches"


def dihedral_np(img: np.ndarray, t: int) -> np.ndarray:
    """Aplica la transformación ``t`` (0..7) a una imagen HWC."""
    k, f = DIHEDRAL[t]
    out = np.rot90(img, k, axes=(0, 1))
    return out[:, ::-1] if f else out


class _TorchDatasetBase:  # sustituido por torch.utils.data.Dataset si torch está disponible
    pass


try:  # torch es opcional para leer metadatos / usar el dataset desde NumPy
    import torch
    from torch.utils.data import Dataset as _TorchDatasetBase  # type: ignore[no-redef]  # noqa: F811
except ImportError:  # pragma: no cover
    torch = None


class PatchDataset(_TorchDatasetBase):
    """Parches 256×256 de un split.

    Args:
        split: ``train`` | ``val`` | ``test``.
        cache_dir: ``{cache}`` o ``{cache}/patches``.
        transform: callable opcional aplicado al tensor ``float (3,H,W)`` en [-1, 1].
        dihedral_aug: si True aplica una transformación aleatoria de D4 (rot90 × flip).
        return_numpy: si True devuelve ``uint8 HWC`` sin normalizar (útil sin torch).
    """

    def __init__(self, split: str, cache_dir: str | os.PathLike, transform=None,
                 dihedral_aug: bool = False, return_numpy: bool = False):
        self.split = split
        self.root = resolve_patch_dir(cache_dir)
        self.images_path = self.root / f"{split}_images.npy"
        if not self.images_path.exists():
            raise FileNotFoundError(f"No existe {self.images_path}; ejecuta scripts/build_dataset.py")
        self.meta = pd.read_csv(self.root / f"{split}_meta.csv")
        self.labels = self.meta["label"].to_numpy(dtype=np.int64)
        self.transform = transform
        self.dihedral_aug = dihedral_aug
        self.return_numpy = return_numpy or torch is None
        self._images = None  # memmap perezoso (uno por proceso)
        shape = np.load(self.images_path, mmap_mode="r").shape
        if shape[0] != len(self.meta):
            raise ValueError(f"{self.images_path}: {shape[0]} imágenes vs {len(self.meta)} filas de meta")
        self.shape = shape

    # -- memmap perezoso -----------------------------------------------------
    @property
    def images(self) -> np.ndarray:
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        return self._images

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_images"] = None  # no se serializa el memmap (spawn en Windows)
        return state

    # -- API ---------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.labels)

    def class_counts(self, n_classes: int | None = None) -> np.ndarray:
        n = n_classes or int(self.labels.max()) + 1
        return np.bincount(self.labels, minlength=n)

    def __getitem__(self, i: int):
        img = np.array(self.images[i])  # copia (256,256,3) uint8 desde el memmap (escribible)
        if self.dihedral_aug:
            t = int(torch.randint(8, (1,)).item()) if torch is not None else int(np.random.randint(8))
            img = dihedral_np(img, t)
        label = int(self.labels[i])
        if self.return_numpy:
            return np.ascontiguousarray(img), label
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        if self.transform is not None:
            x = self.transform(x)
        return x, label
