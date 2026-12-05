"""Clasificador de patrones LUAD (proxy de experto) y utilidades de la prueba downstream.

* Backbone timm preentrenado en ImageNet (``resnet18.a1_in1k`` por defecto o
  ``convnext_tiny.fb_in1k``), entrada nativa 256×256, bf16 autocast + channels_last.
* Datos en RAM (uint8 NHWC) → GPU por lotes (pinned, prefetch en hilo) → aumentos en GPU:
  diedral aleatorio por muestra (8 transformaciones) + *color jitter* ligero (brillo,
  contraste, saturación, tono vía rotación YIQ).
* Muestreo balanceado por clase (clase uniforme, luego muestra uniforme dentro de la clase)
  + *label smoothing*; *early stopping* con la macro-F1 de validación.
* Pesos en ``safetensors`` + ``.json`` con la configuración (sin pickle).
"""
from __future__ import annotations

import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from luadgen.utils.common import CLASSES, OFFICIAL, get_logger

log = get_logger("luadgen.eval.classifier")

ARCHS = {"resnet18": "resnet18.a1_in1k", "convnext_tiny": "convnext_tiny.fb_in1k"}


# --------------------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------------------
def build_classifier(arch: str = "resnet18", num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    import timm

    name = ARCHS.get(arch, arch)
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    cfg = model.pretrained_cfg
    model.luad_meta = {"arch": arch, "timm_name": name, "num_classes": num_classes,
                       "mean": list(cfg.get("mean", (0.485, 0.456, 0.406))),
                       "std": list(cfg.get("std", (0.229, 0.224, 0.225)))}
    return model


def save_classifier(model: nn.Module, path: str | Path, extra: dict | None = None) -> None:
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(path))
    meta = dict(model.luad_meta)
    meta["classes"] = CLASSES
    if extra:
        meta.update(extra)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float))


def load_classifier(path: str | Path, device: str | torch.device = "cuda") -> nn.Module:
    from safetensors.torch import load_file

    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    model = build_classifier(meta["arch"], meta["num_classes"], pretrained=False)
    model.load_state_dict(load_file(str(path)))
    model.luad_meta = meta
    return model.to(device).eval().to(memory_format=torch.channels_last)


# --------------------------------------------------------------------------------------
# Aumentos en GPU
# --------------------------------------------------------------------------------------
def random_dihedral(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    t = torch.randint(0, 8, (x.shape[0],), generator=gen, device="cpu")
    out = torch.empty_like(x)
    for k in range(8):
        m = (t == k).to(x.device)
        if m.any():
            xi = torch.rot90(x[m], k // 2, dims=(2, 3))
            out[m] = xi.flip(3) if k % 2 else xi
    return out


def color_jitter(x: torch.Tensor, b: float = 0.1, c: float = 0.1, s: float = 0.1, h: float = 0.02,
                 gen: torch.Generator | None = None) -> torch.Tensor:
    """x float [0,1] BCHW. Jitter ligero por muestra (H&E: tono muy acotado)."""
    B = x.shape[0]

    def u(a):
        return (torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1).mul(a).add(1).to(x.device)

    x = x * u(b)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - gray.mean((2, 3), keepdim=True)) * u(c) + gray.mean((2, 3), keepdim=True)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = gray + (x - gray) * u(s)
    if h > 0:  # rotación de tono en YIQ
        theta = (torch.rand(B, generator=gen) * 2 - 1).mul(h * 2 * math.pi).to(x.device)
        T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=x.device)
        Ti = torch.linalg.inv(T)
        cos, sin = theta.cos(), theta.sin()
        R = torch.zeros(B, 3, 3, device=x.device)
        R[:, 0, 0] = 1
        R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = cos, -sin, sin, cos
        M = Ti @ R @ T  # (B,3,3)
        x = torch.einsum("bij,bjhw->bihw", M, x)
    return x.clamp_(0, 1)


def to_input(x_u8: torch.Tensor, mean: Sequence[float], std: Sequence[float], augment: bool = False,
             gen: torch.Generator | None = None) -> torch.Tensor:
    """uint8 BHWC (GPU) → float BCHW normalizado, channels_last."""
    x = x_u8.permute(0, 3, 1, 2).float().div_(255.0)
    if augment:
        x = color_jitter(random_dihedral(x, gen), gen=gen)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return ((x - m) / s).contiguous(memory_format=torch.channels_last)


# --------------------------------------------------------------------------------------
# Métricas de clasificación
# --------------------------------------------------------------------------------------
def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str] = CLASSES) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    present = sorted(set(y_true.tolist()))
    off_present = [i for i in present if classes[i] in OFFICIAL]
    rec = recall_score(y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=np.nan)
    f1c = f1_score(y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else float("nan"),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "macro_f1_official": float(f1_score(y_true, y_pred, labels=off_present, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "recall": {classes[i]: (float(rec[i]) if i in present else None) for i in range(len(classes))},
        "f1": {classes[i]: (float(f1c[i]) if i in present else None) for i in range(len(classes))},
        "n_per_class": {classes[i]: int((y_true == i).sum()) for i in range(len(classes))},
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist(),
    }


# --------------------------------------------------------------------------------------
# Inferencia
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict_logits(model: nn.Module, images: np.ndarray, batch_size: int = 256,
                   device: str | torch.device = "cuda") -> np.ndarray:
    model.eval()
    meta = model.luad_meta
    out = []
    for s in range(0, len(images), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(images[s: s + batch_size])).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            out.append(model(to_input(xb, meta["mean"], meta["std"])).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, meta["num_classes"]), np.float32)


# --------------------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------------------
def train_classifier(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
                     arch: str = "resnet18", batch_size: int = 128, lr: float = 5e-4, weight_decay: float = 0.05,
                     max_epochs: int = 30, steps_per_epoch: int | None = None, patience: int = 5,
                     time_budget_min: float = 20.0, label_smoothing: float = 0.1, seed: int = 0,
                     device: str | torch.device = "cuda", log_fn: Callable[[dict], None] | None = None) -> tuple[nn.Module, dict]:
    """Entrena con muestreo balanceado y early stopping en macro-F1 de validación.

    ``x_*``: uint8 (N,H,W,3) en RAM; ``y_*``: int64 índice de clase. Devuelve el mejor modelo
    (según val macro-F1) y el historial.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    device = torch.device(device)
    model = build_classifier(arch, len(CLASSES), pretrained=True).to(device).to(memory_format=torch.channels_last)
    meta = model.luad_meta

    pools = {c: np.flatnonzero(y_train == c) for c in np.unique(y_train)}
    cls_present = np.array(sorted(pools))
    steps_per_epoch = steps_per_epoch or max(50, min(400, len(y_train) // batch_size))
    total_steps = max_epochs * steps_per_epoch
    warmup = steps_per_epoch

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                            fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def sample_batch():
        cls = rng.choice(cls_present, batch_size)
        idx = np.empty(batch_size, np.int64)
        for c in np.unique(cls):
            m = cls == c
            idx[m] = pools[c][rng.integers(0, len(pools[c]), m.sum())]
        idx.sort()  # localidad de memoria
        xb = torch.from_numpy(x_train[idx])
        yb = torch.from_numpy(y_train[idx].astype(np.int64))
        if device.type == "cuda":
            xb, yb = xb.pin_memory(), yb.pin_memory()
        return xb, yb

    hist = {"epochs": [], "best_epoch": -1, "best_val_macro_f1": -1.0}
    best_state, bad = None, 0
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pre = ThreadPoolExecutor(1)
    fut = pre.submit(sample_batch)
    step = 0
    try:
        for ep in range(max_epochs):
            model.train()
            te, losses = time.perf_counter(), []
            for _ in range(steps_per_epoch):
                xb, yb = fut.result()
                fut = pre.submit(sample_batch)
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(to_input(xb, meta["mean"], meta["std"], augment=True, gen=gen))
                    loss = crit(logits.float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                step += 1
                losses.append(loss.detach())
            train_loss = float(torch.stack(losses).mean())
            ep_time = time.perf_counter() - te
            pred = predict_logits(model, x_val, device=device).argmax(1)
            vm = classification_metrics(y_val, pred)
            rec = {"epoch": ep, "step": step, "train_loss": train_loss, "val_macro_f1": vm["macro_f1"],
                   "val_bal_acc": vm["balanced_accuracy"], "epoch_s": ep_time,
                   "img_per_s": steps_per_epoch * batch_size / ep_time, "lr": sched.get_last_lr()[0]}
            hist["epochs"].append(rec)
            if log_fn:
                log_fn(rec)
            log.info(f"ep {ep}: loss {train_loss:.3f} val macroF1 {vm['macro_f1']:.4f} "
                     f"balAcc {vm['balanced_accuracy']:.4f} ({rec['img_per_s']:.0f} img/s)")
            if vm["macro_f1"] > hist["best_val_macro_f1"]:
                hist.update(best_val_macro_f1=vm["macro_f1"], best_epoch=ep, best_val=vm)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if bad >= patience:
                log.info("early stopping")
                break
            if (time.perf_counter() - t0) / 60 > time_budget_min:
                log.info("presupuesto de tiempo agotado")
                break
    finally:
        pre.shutdown(wait=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["train_seconds"] = time.perf_counter() - t0
    hist["vram_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    hist["config"] = dict(arch=arch, batch_size=batch_size, lr=lr, weight_decay=weight_decay, max_epochs=max_epochs,
                          steps_per_epoch=steps_per_epoch, patience=patience, label_smoothing=label_smoothing,
                          seed=seed, sampling="class-balanced", aug="dihedral8+colorjitter(b.1,c.1,s.1,h.02)")
    model.eval()
    return model, hist
