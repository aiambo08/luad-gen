"""Tests de integridad (Security & QA): mapeo de máscara real de la config, herencia de configs,
splits de entrenamiento, cerrojo de GPU y evaluate.py extremo a extremo en CPU (protocolo DCR-D8).

Todo corre en CPU; ningún test toca CUDA ni el cerrojo real ``{work}/gpu.lock``.
"""
from __future__ import annotations

import dataclasses
import functools
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from luadgen.utils import common
from luadgen.utils.common import CLASSES, REPO_ROOT, load_config

# Mapeo verificado en docs/research_notes.md §0.1 (Zenodo 10016027 + repo + inspección visual).
VERIFIED_MAP = {0: "background", 1: "cribriform", 2: "micropapillary", 3: "solid", 4: "papillary",
                5: "acinar", 6: "lepidic"}
TRAIN_CONFIGS = ["ldm.yaml", "flow.yaml", "dit.yaml", "dit_b.yaml", "gan.yaml"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_default_config_mask_label_map_is_verified():
    cfg = load_config()
    assert cfg["mask_label_map"] == VERIFIED_MAP
    assert list(cfg["classes"]) == CLASSES


def test_mask_label_map_on_handcrafted_mask():
    """Máscara a mano con 6 bandas puras (valores 1..6): cada ventana dentro de la banda v debe
    etiquetarse como la clase que la config asigna a v (pipeline real de tiling)."""
    import cv2

    from luadgen.data.tiling import TilingParams, scan_image

    cfg = load_config()
    p = TilingParams.from_config(cfg)
    p = dataclasses.replace(p, patch_size=32, native_window=36, stride=12, per_class_stride={},
                            min_tissue=0.0, per_class_min_tissue={}, min_blur_var=0.0)
    band, h = 60, 60
    mask = np.concatenate([np.full((h, band), v, np.uint8) for v in range(1, 7)], axis=1)
    rng = np.random.default_rng(0)
    img = np.stack([rng.integers(120, 220, mask.shape), rng.integers(40, 140, mask.shape),
                    rng.integers(140, 230, mask.shape)], -1).astype(np.uint8)
    out = scan_image(img, mask, p)
    assert len(out["x"]) > 0
    seen = set()
    for x, y, lab in zip(out["x"].tolist(), out["y"].tolist(), out["label"].tolist()):
        v_left, v_right = x // band + 1, (x + p.native_window - 1) // band + 1
        if v_left == v_right:  # ventana íntegramente dentro de una banda pura
            assert CLASSES[lab] == VERIFIED_MAP[v_left], (x, y, lab)
            seen.add(v_left)
    assert seen == set(range(1, 7))
    assert cv2 is not None


def test_load_config_base_deep_merge(tmp_path):
    child = tmp_path / "child.yaml"
    child.write_text("base: configs/default.yaml\nseed: 7\ndata:\n  stride: 99\npaths:\n  results: results\n",
                     encoding="utf-8")
    base = load_config()
    cfg = load_config(child)
    assert cfg["seed"] == 7 and cfg["data"]["stride"] == 99
    # deep merge: el resto de data se hereda
    assert cfg["data"]["patch_size"] == base["data"]["patch_size"]
    assert cfg["data"]["native_window"] == base["data"]["native_window"]
    # rutas relativas -> absolutas respecto a la raíz del repo; claves de mapa int
    assert Path(cfg["paths"]["results"]).is_absolute()
    assert Path(cfg["paths"]["results"]) == (REPO_ROOT / "results").resolve()
    assert all(isinstance(k, int) for k in cfg["mask_label_map"])


@pytest.mark.parametrize("name", TRAIN_CONFIGS)
def test_train_configs_inherit_and_use_train_split_only(name):
    """Integridad: los generadores solo pueden entrenar sobre el split train (nunca val/test) y
    deben heredar el mapeo verificado y la semilla global."""
    cfg = load_config(REPO_ROOT / "configs" / name)
    assert cfg["train"].get("split", "train") == "train"
    assert cfg["mask_label_map"] == VERIFIED_MAP
    assert isinstance(cfg["seed"], int)
    for k in ("cache", "ckpt", "logs"):  # pesados fuera de OneDrive
        assert "onedrive" not in cfg["paths"][k].lower(), cfg["paths"][k]


# ---------------------------------------------------------------------------
# gpu_lock (con un fichero temporal: nunca el cerrojo real que usa el entrenamiento)
# ---------------------------------------------------------------------------
_PROBE = r"""
import os, sys
f = open(sys.argv[1], "a+")
f.seek(0)
try:
    if os.name == "nt":
        import msvcrt; msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl; fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    print("FREE")
except OSError:
    print("LOCKED")
"""


def _probe(path: Path) -> str:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    r = subprocess.run([sys.executable, "-I", "-c", _PROBE, str(path)], capture_output=True, text=True,
                       timeout=60, env=env)
    return r.stdout.strip()


def test_gpu_lock_is_exclusive_across_processes(tmp_path, monkeypatch):
    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(common, "GPU_LOCK_PATH", lock)
    monkeypatch.delenv("LUAD_GPU_LOCK_DISABLE", raising=False)
    with common.gpu_lock("qa_test", poll_s=0.01):
        assert _probe(lock) == "LOCKED"
        owner = lock.with_suffix(".owner").read_text(encoding="utf-8")
        assert owner.startswith("qa_test pid=")
    assert _probe(lock) == "FREE"
    # reentrada tras liberar
    with common.gpu_lock("qa_test2", poll_s=0.01):
        assert _probe(lock) == "LOCKED"
    assert _probe(lock) == "FREE"


def test_gpu_lock_disable_env(tmp_path, monkeypatch):
    lock = tmp_path / "sub" / "gpu.lock"
    monkeypatch.setattr(common, "GPU_LOCK_PATH", lock)
    monkeypatch.setenv("LUAD_GPU_LOCK_DISABLE", "1")
    with common.gpu_lock("qa_disabled"):
        pass
    assert not lock.exists()


# ---------------------------------------------------------------------------
# evaluate.py extremo a extremo en CPU sobre carpetas diminutas
# ---------------------------------------------------------------------------
INCEPTION = Path(load_config()["paths"]["work"]) / "weights" / "cleanfid" / "inception-2015-12-05.pt"


def _smooth_images(rng, n: int) -> np.ndarray:
    import cv2

    small = rng.random((n, 8, 8, 3)).astype(np.float32)
    return np.stack([np.clip(cv2.resize(s, (256, 256), interpolation=cv2.INTER_CUBIC) * 255, 0, 255)
                     for s in small]).astype(np.uint8)


def _write_split(pdir: Path, split: str, imgs: np.ndarray, labels: np.ndarray):
    import pandas as pd

    np.save(pdir / f"{split}_images.npy", imgs)
    pd.DataFrame({"idx": np.arange(len(labels)), "case_id": [f"Da{split}{i}" for i in range(len(labels))],
                  "label": labels, "label_name": [CLASSES[i] for i in labels]}).to_csv(
        pdir / f"{split}_meta.csv", index=False)


@pytest.mark.skipif(not INCEPTION.exists(), reason="pesos Inception de clean-fid no descargados")
def test_evaluate_cli_cpu_dcr_d8_detects_rotated_copies(tmp_path, monkeypatch):
    """Sintéticos = copias rotadas 90° de train. Con --dcr-d8 la referencia de DCR es train×8, así que
    DCR(sintético→train) = 0 → relative_dcr = 0 y copy_rate = 1. Verifica además el protocolo
    (referencia de calidad = test, referencia DCR = train) y que corre en CPU sin CUDA."""
    from PIL import Image

    per = 6
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(len(CLASSES)), per)
    train, test = _smooth_images(rng, len(y)), _smooth_images(rng, len(y))
    cache = tmp_path / "cache"
    (cache / "patches").mkdir(parents=True)
    _write_split(cache / "patches", "train", train, y)
    _write_split(cache / "patches", "test", test, y)
    syn = tmp_path / "syn"
    for i, (im, lab) in enumerate(zip(train, y)):
        d = syn / CLASSES[lab]
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(np.rot90(im, 1))).save(d / f"{i:04d}.png")
    cfgp = tmp_path / "cfg.yaml"
    cfgp.write_text(f"base: configs/default.yaml\npaths:\n  cache: {cache.as_posix()}\n"
                    f"  results: {(tmp_path / 'results').as_posix()}\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("evaluate_cli", REPO_ROOT / "scripts" / "evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    # bootstrap de FID desactivado: 1200 sqrtm 2048×2048 en CPU no aportan nada a este test
    monkeypatch.setattr(ev, "space_metrics", functools.partial(ev.space_metrics, fid_boot=0, fid_boot_global=0,
                                                               fid_inf=False))
    out = tmp_path / "res.json"
    ev.main(["--syn", str(syn), "--real-split", "test", "--out", str(out), "--config", str(cfgp),
             "--domain", "none", "--no-classifier", "--dcr-d8", "--device", "cpu",
             "--prdc-repeats", "1", "--kid-subsets", "5", "--batch-size", "16"])
    res = json.loads(out.read_text())
    assert res["real_split"] == "test"
    assert res["protocol"]["dcr"]["reference"] == "train x8 dihedral"
    s = res["spaces"]["inception"]["summary"]
    assert s["relative_dcr_global"] < 0.05, s
    assert s["copy_rate_global"] == 1.0
    assert res["protocol"]["n_syn_per_class"] == {c: per for c in CLASSES}
    assert np.isfinite(s["fid_global"])
