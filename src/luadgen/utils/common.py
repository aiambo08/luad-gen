"""Utilidades comunes: configuración, semillas, logging y temporizadores."""
from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CLASSES = ["lepidic", "acinar", "papillary", "micropapillary", "solid", "cribriform"]
OFFICIAL = CLASSES[:5]


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Carga YAML; las rutas relativas se resuelven respecto a la raíz del repo.

    Sin ``path`` se usa ``$LUADGEN_CONFIG`` si está definida (Etapa 4: ``configs/data_slide.yaml`` para el split
    por lámina) y, si no, ``configs/default.yaml``.
    """
    if not path and os.environ.get("LUADGEN_CONFIG"):
        path = os.environ["LUADGEN_CONFIG"]
        path = path if Path(path).is_absolute() else REPO_ROOT / path
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Hereda de default.yaml si el config declara `base:`
    if "base" in cfg:
        base = load_config(REPO_ROOT / cfg.pop("base"))
        cfg = _deep_merge(base, cfg)
    for k, v in cfg.get("paths", {}).items():
        p = Path(v)
        cfg["paths"][k] = str(p if p.is_absolute() else (REPO_ROOT / p).resolve())
    cfg["mask_label_map"] = {int(k): v for k, v in cfg.get("mask_label_map", {}).items()}
    return cfg


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


class Timer:
    """Context manager: `with Timer() as t: ...; t.elapsed`."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


GPU_LOCK_PATH = Path(os.environ.get("LUAD_GPU_LOCK", "C:/Users/niaib/luad_work/gpu.lock"))


class gpu_lock:
    """Cerrojo inter-proceso para serializar el uso de la única GPU (8 GB).

    Uso: `with gpu_lock("ldm_train"): ...`. Bloquea hasta obtenerlo (sondeo cada 5 s) y
    limita el asignador de PyTorch a `mem_fraction` de la VRAM para que un exceso falle con
    OOM en lugar de desbordarse silenciosamente a memoria compartida (WDDM sysmem fallback),
    lo que ralentiza el proceso >50x. Desactivable con LUAD_GPU_LOCK_DISABLE=1.
    """

    def __init__(self, owner: str = "", mem_fraction: float = 0.92, poll_s: float = 5.0):
        self.owner, self.mem_fraction, self.poll_s = owner, mem_fraction, poll_s
        self._fh = None

    def __enter__(self):
        if os.environ.get("LUAD_GPU_LOCK_DISABLE") == "1":
            return self
        GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(GPU_LOCK_PATH, "a+")
        waited = 0.0
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if waited % 60 == 0:
                    print(f"[gpu_lock] '{self.owner}' esperando GPU ({waited:.0f}s)...", flush=True)
                time.sleep(self.poll_s)
                waited += self.poll_s
        with open(GPU_LOCK_PATH.with_suffix(".owner"), "w", encoding="utf-8") as f:
            f.write(f"{self.owner} pid={os.getpid()} t={time.strftime('%H:%M:%S')}\n")
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(self.mem_fraction)
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        if self._fh is not None:
            try:
                if os.name == "nt":
                    import msvcrt

                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


def append_jsonl(path: str | os.PathLike, record: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
