"""Bucle de entrenamiento de Projected GAN condicional (hinge loss, sin regularización R1).

Basado en el esquema de `ProjectedGANLoss` del repo oficial (MIT): por iteración
  G:  L_G = −E[D(G(z,y), y)]
  D:  L_D = E[relu(1 + D(G(z,y), y))] + E[relu(1 − D(x, y))]   (falsos y reales en lotes BN separados)
con Adam(β=(0, 0.99)), lr 2e-4 en G y D, y EMA de G con semivida `ema_kimg` (= batch·10/32) y
rampa 0.05 (StyleGAN2-ADA).

Aceleración / memoria (RTX 4060 8 GB):
  - parches uint8 en RAM (2.2 GB), muestreo balanceado por clase (p_c ∝ n_c^power) y gather en CPU,
    copia pinned→GPU non_blocking; D4 (rot90×flip) aleatorio por muestra en GPU sobre uint8;
  - autocast bf16 en G, red de features y cabezas de D; pérdidas y spectral norm en fp32;
  - channels_last; cudnn.benchmark; TF32; Adam fused;
  - paso de D: features de reales+falsos en UNA pasada sin grafo (la red de features está congelada
    y no depende del lote), cabezas por separado (BN separadas, como el original);
  - paso de G: D.requires_grad_(False) (sin grad de parámetros de D);
  - micro-lotes (`batch_gpu`) con acumulación si batch > batch_gpu.
Todo el uso de GPU va dentro de `gpu_lock("gan_train")`.

v2 (Etapa 2, opcional):
  - ``train.lecam: {weight λ, ema_decay}`` — regularizador LeCam (Tseng et al., CVPR 2021, arXiv 2104.03310)
    en el paso de D, como en el código oficial:
        R = E[relu(D(x) − α_F)²] + E[relu(α_R − D(G(z)))²],   α_R, α_F = EMA de las medias de D(real)/D(falso)
    L_D += λ·R. Las EMAs se guardan en train_state (reanudable).
  - ``train.init_from: DIR`` — fine-tune: carga G, G-EMA, D y optimizadores de otro checkpoint completo
    (mantiene step/kimg, reinicia el contador de minutos: el presupuesto es el del fine-tune).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import faulthandler
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from luadgen.models.gan.discriminator import ProjectedDiscriminator
from luadgen.models.gan.generator import GANGenerator, sample_z
from luadgen.utils.common import CLASSES, append_jsonl, get_logger, gpu_lock, load_config, seed_everything


# ============================================================================ datos
class ImageStore:
    """Parches uint8 (N,256,256,3) en RAM (o memmap) con muestreo balanceado por clase."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, device, num_classes: int,
                 class_power: float = 0.5, dihedral: bool = True, seed: int = 0):
        self.images, self.labels = images, labels.astype(np.int64)
        self.device = torch.device(device)
        self.dihedral = dihedral
        self.n = len(self.labels)
        counts = np.bincount(self.labels, minlength=num_classes)
        self.counts = counts
        self.by_class = [np.flatnonzero(self.labels == c) for c in range(num_classes)]
        w = np.where(counts > 0, counts.astype(np.float64) ** class_power, 0.0)
        self.class_p = w / w.sum()
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_cache(cls, cache_dir: str, split: str, device, num_classes: int, in_ram: bool = True, **kw):
        import pandas as pd

        root = Path(cache_dir) / "patches"
        meta = pd.read_csv(root / f"{split}_meta.csv")
        imgs = np.load(root / f"{split}_images.npy", mmap_mode="r")
        if in_ram:
            imgs = np.ascontiguousarray(imgs)
        assert imgs.shape[0] == len(meta) and imgs.shape[1:] == (256, 256, 3), imgs.shape
        return cls(imgs, meta["label"].to_numpy(), device, num_classes, **kw), meta

    @classmethod
    def random(cls, n: int, device, num_classes: int, seed: int = 0, **kw):
        g = torch.Generator().manual_seed(seed)
        low = torch.randint(0, 256, (n, 3, 32, 32), generator=g, dtype=torch.uint8)
        imgs = F.interpolate(low.float(), size=256, mode="bilinear").round().to(torch.uint8)
        imgs = imgs.permute(0, 2, 3, 1).contiguous().numpy()
        labels = torch.randint(0, num_classes, (n,), generator=g).numpy()
        return cls(imgs, labels, device, num_classes, seed=seed, **kw)

    def sample_labels(self, b: int) -> np.ndarray:
        return self.rng.choice(len(self.class_p), size=b, p=self.class_p)

    def sample(self, b: int):
        c = self.sample_labels(b)
        idx = np.array([self.by_class[k][self.rng.integers(len(self.by_class[k]))] for k in c])
        order = np.argsort(idx)  # lectura ordenada (amable con memmap)
        idx, c = idx[order], c[order]
        x = torch.from_numpy(self.images[idx])  # (b,H,W,3) uint8
        y = torch.from_numpy(c)
        if self.device.type == "cuda":
            x, y = x.pin_memory().to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
        x = x.permute(0, 3, 1, 2)  # NCHW lógico con memoria channels_last
        if self.dihedral:
            x = dihedral_gpu(x)
        return x.float().div_(127.5).sub_(1.0), y


def dihedral_gpu(x: torch.Tensor) -> torch.Tensor:
    """Transformación aleatoria de D4 por muestra (k·rot90 ∘ flip), vectorizada."""
    b = x.shape[0]
    f = torch.randint(0, 2, (b, 1, 1, 1), device=x.device, dtype=torch.bool)
    k = torch.randint(0, 4, (b, 1, 1, 1), device=x.device)
    x = torch.where(f, x.flip(3), x)
    for j in range(3):
        x = torch.where(k > j, x.transpose(2, 3).flip(2), x)
    return x


def lecam_reg(d_real: torch.Tensor, d_fake: torch.Tensor, ema: torch.Tensor) -> torch.Tensor:
    """LeCam (Tseng et al. 2021, código oficial): ema = (α_R, α_F) medias móviles de D(real)/D(falso)."""
    return F.relu(d_real - ema[1]).pow(2).mean() + F.relu(ema[0] - d_fake).pow(2).mean()


# ============================================================================ checkpoint
def ckpt_config(cfg: dict, step: int, cur_nimg: int, extra: dict | None = None) -> dict:
    m = cfg["model"]
    classes = cfg.get("classes", CLASSES)
    return {"kind": "gan", "name": m["name"], "net": m["net"], "disc": m.get("disc", {}),
            "sampler": m.get("sampler", {}), "num_classes": len(classes), "classes": classes,
            "step": step, "kimg": cur_nimg / 1000, **(extra or {})}


def _save_sd(module: nn.Module, path: Path):
    from safetensors.torch import save_file

    save_file({k: v.detach().contiguous().cpu() for k, v in module.state_dict().items()}, str(path))


def save_checkpoint(d: Path, G, G_ema, D, optG, optD, rng, step, cur_nimg, cfg, train_minutes,
                    extra_state: dict | None = None):
    d.mkdir(parents=True, exist_ok=True)
    _save_sd(G_ema, d / "ema.safetensors.tmp")
    _save_sd(G, d / "G.safetensors.tmp")
    _save_sd(D, d / "D.safetensors.tmp")
    state = {"optG": optG.state_dict(), "optD": optD.state_dict(), "step": step,
             "cur_nimg": cur_nimg, "train_minutes": train_minutes,
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available()
             else torch.zeros(1, dtype=torch.uint8),
             "np_rng": json.dumps(rng.bit_generator.state), **(extra_state or {})}
    torch.save(state, d / "train_state.pt.tmp")
    for f in ("ema.safetensors", "G.safetensors", "D.safetensors", "train_state.pt"):
        (d / f"{f}.tmp").replace(d / f)
    (d / "config.json").write_text(json.dumps(ckpt_config(cfg, step, cur_nimg, {
        "train_minutes": train_minutes}), indent=2), encoding="utf-8")
    # Config completa del entrenamiento junto a los pesos (reproducibilidad sin depender de logs/).
    (d / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")


def save_best_snapshot(d: Path, G_ema, cfg, step, cur_nimg, extra: dict):
    """Snapshot de inferencia (solo G-EMA + config) en ``d`` (= {ckpt}/{name}/best), atómico."""
    d.mkdir(parents=True, exist_ok=True)
    _save_sd(G_ema, d / "ema.safetensors.tmp")
    (d / "ema.safetensors.tmp").replace(d / "ema.safetensors")
    (d / "config.json").write_text(json.dumps(ckpt_config(cfg, step, cur_nimg, extra), indent=2),
                                   encoding="utf-8")
    (d / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")


def load_checkpoint(d: Path, G, G_ema, D, optG, optD, rng, device):
    from safetensors.torch import load_file

    G.load_state_dict(load_file(str(d / "G.safetensors"), device=str(device)))
    G_ema.load_state_dict(load_file(str(d / "ema.safetensors"), device=str(device)))
    D.load_state_dict(load_file(str(d / "D.safetensors"), device=str(device)))
    st = torch.load(d / "train_state.pt", map_location="cpu", weights_only=True)
    optG.load_state_dict(st["optG"])
    optD.load_state_dict(st["optD"])
    torch.set_rng_state(st["torch_rng"])
    if torch.cuda.is_available() and st["cuda_rng"].numel() > 1:
        torch.cuda.set_rng_state(st["cuda_rng"])
    rng.bit_generator.state = json.loads(st["np_rng"])
    return st


# ============================================================================ utilidades
def check_label_map(cfg: dict, cache_dir: str, meta=None) -> str | None:
    """Devuelve un mensaje de error si los parches se generaron con otro mapeo de etiquetas."""
    sp = Path(cache_dir) / "patches" / "stats.json"
    if not sp.exists():
        return f"no existe {sp}"
    st = json.loads(sp.read_text(encoding="utf-8"))
    params = st.get("params", {})
    lm = params.get("mask_label_map", params.get("label_map", st.get("mask_label_map")))
    want = {str(k): v for k, v in cfg["mask_label_map"].items()}
    if lm is None:
        return "stats.json no registra el mapeo de etiquetas (no verificable)"
    if {str(k): v for k, v in lm.items()} != want:
        return f"stats.json usa label_map={lm} != config {want} (parches OBSOLETOS)"
    if meta is not None:
        classes = cfg.get("classes", CLASSES)
        bad = (meta["label_name"] != meta["label"].map(lambda i: classes[i])).sum()
        if bad:
            return f"{bad} filas con label_name incoherente con cfg['classes']"
    return None


def save_grid(imgs: torch.Tensor, nrow: int, path: Path) -> None:
    from PIL import Image

    n, _, h, w = imgs.shape
    rows = math.ceil(n / nrow)
    canvas = np.full((rows * h, nrow * w, 3), 255, np.uint8)
    arr = imgs.permute(0, 2, 3, 1).numpy()
    for i in range(n):
        r, q = divmod(i, nrow)
        canvas[r * h:(r + 1) * h, q * w:(q + 1) * w] = arr[i]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def build_models(cfg: dict, device, pretrained: bool = True):
    m = cfg["model"]
    nc = len(cfg.get("classes", CLASSES))
    net_cfg = dict(m["net"])
    net_cfg.setdefault("num_classes", nc)
    G = GANGenerator.build_net(net_cfg).to(device)
    dk = dict(m.get("disc", {}))
    dk.setdefault("weights_dir", str(Path(cfg["paths"]["work"]) / "weights" / "timm"))
    dk.setdefault("pretrained", pretrained)
    D = ProjectedDiscriminator(num_classes=nc, **dk).to(device)
    return G, D


# ============================================================================ CLI
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Entrena Projected GAN condicional (FastGAN-lite).")
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", default=None, help="sobrescribe model.name (dir de ckpt/logs)")
    ap.add_argument("--max-minutes", type=float, default=None, help="presupuesto de ESTA ejecución")
    ap.add_argument("--total-minutes", type=float, default=None, help="presupuesto acumulado (resume)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-kimg", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--batch-gpu", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--random-data", type=int, default=0, help="smoke: N imágenes aleatorias")
    ap.add_argument("--allow-stale-data", action="store_true",
                    help="no abortar si stats.json usa otro mapeo de etiquetas")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--no-ckpt", action="store_true", help="smoke: no escribir checkpoints")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="desactiva la parada temprana por FID en val (train.early_stop)")
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    return ap


def apply_overrides(cfg: dict, a) -> dict:
    t = cfg.setdefault("train", {})
    if a.name:
        cfg["model"]["name"] = a.name
    for k in ("max_minutes", "total_minutes", "max_steps", "max_kimg", "batch_size", "batch_gpu",
              "log_every"):
        v = getattr(a, k)
        if v is not None:
            t[k] = v
    if a.no_preview:
        t["preview_kimg"] = 0
    if a.no_ckpt:
        t["ckpt_kimg"] = 0
    if a.no_early_stop:
        t["early_stop"] = {**(t.get("early_stop") or {}), "enabled": False}
    if a.seed is not None:
        cfg["seed"] = a.seed
    return cfg


def train_main(default_config: str, argv=None) -> dict:
    a = build_argparser().parse_args(argv)
    cfg = apply_overrides(load_config(a.config or default_config), a)
    return train(cfg, resume=a.resume, random_data=a.random_data,
                 allow_stale=a.allow_stale_data, save_final=not a.no_ckpt)


# ============================================================================ bucle
def train(cfg: dict, resume: bool = False, random_data: int = 0, allow_stale: bool = False,
          save_final: bool = True) -> dict:
    m, t = cfg["model"], cfg["train"]
    name = m["name"]
    log_dir = Path(cfg["paths"]["logs"]) / name
    ckpt_dir = Path(cfg["paths"]["ckpt"]) / name
    log = get_logger(f"train.{name}", str(log_dir / "train.log"))
    metrics_path = log_dir / "metrics.jsonl"
    seed = int(cfg.get("seed", 1234))
    seed_everything(seed)
    classes = cfg.get("classes", CLASSES)
    nc = len(classes)
    device = torch.device(t.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- datos (CPU, antes de pedir la GPU)
    kw = dict(class_power=float(t.get("class_power", 0.5)), dihedral=bool(t.get("dihedral_aug", True)),
              seed=seed)
    if random_data:
        store = ImageStore.random(random_data, device, nc, **kw)
        log.warning(f"SMOKE: {random_data} imágenes aleatorias")
        es = t.get("early_stop") or {}
        if es.get("enabled") and not es.get("allow_random_data"):
            t["early_stop"] = {**es, "enabled": False}  # no evaluar ruido contra val real
    else:
        store, meta = ImageStore.from_cache(cfg["paths"]["cache"], t.get("split", "train"), device,
                                            nc, in_ram=bool(t.get("data_in_ram", True)), **kw)
        err = check_label_map(cfg, cfg["paths"]["cache"], meta)
        if err:
            if not allow_stale:
                raise RuntimeError(f"datos no válidos: {err}. Regenera el dataset o usa --allow-stale-data")
            log.warning(f"datos: {err} (continuando por --allow-stale-data)")
    log.info(f"datos: n={store.n} por clase={store.counts.tolist()} "
             f"p_muestreo={np.round(store.class_p, 3).tolist()} D4={store.dihedral}")

    lock = gpu_lock(f"gan_train_{name}") if device.type == "cuda" else contextlib.nullcontext()
    with lock:
        try:
            return _train_gpu(cfg, store, device, log, log_dir, ckpt_dir, metrics_path, resume,
                              save_final)
        finally:
            faulthandler.cancel_dump_traceback_later()


def _train_gpu(cfg, store, device, log, log_dir, ckpt_dir, metrics_path, resume, save_final):
    m, t = cfg["model"], cfg["train"]
    name = m["name"]
    nc = len(cfg.get("classes", CLASSES))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # cudnn.benchmark: el autotuning del 1er paso cuesta ~90 s (convs depthwise bf16 NHWC de
        # EfficientNet) y en una ejecución se quedó colgado >60 min → desactivado por defecto.
        torch.backends.cudnn.benchmark = bool(t.get("cudnn_benchmark", False))
        torch.cuda.reset_peak_memory_stats()

    G, D = build_models(cfg, device)
    channels_last = bool(t.get("channels_last", True)) and device.type == "cuda"
    if channels_last:
        G = G.to(memory_format=torch.channels_last)
        D = D.to(memory_format=torch.channels_last)
    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    betas = tuple(t.get("betas", (0.0, 0.99)))
    fused = device.type == "cuda"
    optG = torch.optim.Adam(G.parameters(), lr=float(t.get("lr_g", 2e-4)), betas=betas,
                            eps=float(t.get("adam_eps", 1e-8)), fused=fused)
    optD = torch.optim.Adam(D.trainable_parameters(), lr=float(t.get("lr_d", 2e-4)), betas=betas,
                            eps=float(t.get("adam_eps", 1e-8)), fused=fused)

    B = int(t.get("batch_size", 32))
    Bg = int(t.get("batch_gpu", B))
    assert B % Bg == 0, "batch_size debe ser múltiplo de batch_gpu"
    accum = B // Bg
    ema_kimg = float(t.get("ema_kimg") or B * 10 / 32)
    ema_rampup = t.get("ema_rampup", 0.05)
    z_dim = int(m["net"].get("z_dim", 256))

    step, cur_nimg, prev_min = 0, 0, 0.0
    lc = t.get("lecam") or {}
    lecam_w, lecam_decay = float(lc.get("weight", 0.0)), float(lc.get("ema_decay", 0.99))
    lecam_ema = None  # tensor (2,) = (α_R, α_F)
    init_info = None
    if resume and (ckpt_dir / "train_state.pt").exists():
        st = load_checkpoint(ckpt_dir, G, G_ema, D, optG, optD, store.rng, device)
        step, cur_nimg, prev_min = int(st["step"]), int(st["cur_nimg"]), float(st["train_minutes"])
        if "lecam_ema" in st:
            lecam_ema = st["lecam_ema"].to(device)
        log.info(f"reanudado: step {step}, {cur_nimg / 1000:.1f} kimg, {prev_min:.1f} min previos")
    elif t.get("init_from"):
        src = Path(t["init_from"])
        st = load_checkpoint(src, G, G_ema, D, optG, optD, store.rng, device)
        step, cur_nimg = int(st["step"]), int(st["cur_nimg"])
        init_info = {"init_from": str(src), "init_kimg": cur_nimg / 1000,
                     "init_train_minutes": float(st["train_minutes"])}
        log.info(f"fine-tune desde {src}: step {step}, {cur_nimg / 1000:.1f} kimg "
                 f"({init_info['init_train_minutes']:.1f} min previos, NO cuentan en este presupuesto)")
    elif resume:
        log.warning(f"--resume pero no hay checkpoint en {ckpt_dir}; empezando de cero")
    if lecam_w > 0:
        log.info(f"LeCam: λ={lecam_w}, decay EMA {lecam_decay}")

    amp_on = device.type == "cuda" and t.get("amp", "bf16") == "bf16"

    def amp():
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on)

    max_steps = int(t.get("max_steps") or 10**12)
    max_kimg = float(t.get("max_kimg") or 1e12)
    max_min, total_min = t.get("max_minutes"), t.get("total_minutes")
    log_every = int(t.get("log_every", 50))
    preview_kimg, ckpt_kimg = float(t.get("preview_kimg", 20)), float(t.get("ckpt_kimg", 50))
    nper = int(t.get("preview_per_class", 8))
    nG, nDt, nDf = count_params(G), count_params(D.discriminator), count_params(D.feature_network)
    log.info(f"{name}: G {nG / 1e6:.2f}M | D entrenable {nDt / 1e6:.2f}M + features congeladas "
             f"{nDf / 1e6:.2f}M | batch {B} (gpu {Bg}×{accum}) | ema_kimg {ema_kimg:.2f} | "
             f"amp={amp_on} channels_last={channels_last} | max_min={max_min} total_min={total_min}")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    g_prev = torch.Generator(device=device).manual_seed(0)
    prev_labels = torch.arange(nc, device=device).repeat_interleave(nper)
    prev_z = sample_z(prev_labels.shape[0], z_dim, g_prev, device)

    def preview():
        try:
            gen = GANGenerator(G_ema, ckpt_config(cfg, step, cur_nimg))
            imgs = gen.to_uint8(gen.generate(prev_labels, z=prev_z)).cpu()
            p = log_dir / f"samples_kimg{int(round(cur_nimg / 1000)):05d}.png"
            save_grid(imgs, nper, p)
            log.info(f"preview → {p.name}")
        except Exception as e:  # nunca tumbar el entrenamiento por el preview
            log.warning(f"preview falló: {e!r}")

    def checkpoint():
        ex = {"lecam_ema": lecam_ema.cpu()} if lecam_ema is not None else {}
        if init_info:
            ex["init_info"] = json.dumps(init_info)
        save_checkpoint(ckpt_dir, G, G_ema, D, optG, optD, store.rng, step, cur_nimg, cfg,
                        prev_min + (time.perf_counter() - t0) / 60, ex)

    # ---- parada temprana por FID en VAL (ver early_stop.py); requiere checkpoints
    es_cfg = t.get("early_stop") or {}
    stopper = None
    if es_cfg.get("enabled") and save_final and ckpt_kimg:
        from luadgen.models.gan.early_stop import ValEarlyStopper

        stopper = ValEarlyStopper(cfg, es_cfg, device, ckpt_dir, log, tol_kimg=min(1.0, ckpt_kimg / 2))
        if resume:
            stopper.load(cur_nimg / 1000)
        log.info(f"early-stop activo: {stopper.p}")
    eval_seconds = 0.0

    def run_eval() -> bool:
        """Evalúa en val el estado actual (recién guardado). Devuelve True si toca parar."""
        nonlocal t0, eval_seconds
        if wd_step > 0:
            faulthandler.dump_traceback_later(float(stopper.p["watchdog_s"]), exit=True, file=log_hist)
        te = time.perf_counter()
        tm = prev_min + (te - t0) / 60
        try:
            row = stopper.evaluate(G_ema, ckpt_config(cfg, step, cur_nimg), step, cur_nimg / 1000, tm)
            return stopper.update(row, lambda r: save_best_snapshot(
                ckpt_dir / "best", G_ema, cfg, step, cur_nimg,
                {"train_minutes": tm, "selected_by": "early_stop (FID intra 5 oficiales, val)",
                 "val_fid_intra_official": r["fid_intra_official"], "val_recall_global": r["recall_global"]}))
        except Exception as e:  # nunca tumbar el entrenamiento por la evaluación
            log.warning(f"early-stop: evaluación falló: {e!r}")
            return False
        finally:
            dt = time.perf_counter() - te
            eval_seconds += dt
            if stopper.p["exclude_from_budget"]:
                t0 += dt  # el tiempo de evaluación no cuenta en train_minutes ni en el presupuesto

    acc = torch.zeros(6, device=device)  # lossG, lossDreal, lossDfake, logit_real, logit_fake, lecam
    t0 = time.perf_counter()
    t_last, step_last = t0, step
    next_prev = (math.floor(cur_nimg / 1000 / preview_kimg) + 1) * preview_kimg if preview_kimg else None
    next_ckpt = (math.floor(cur_nimg / 1000 / ckpt_kimg) + 1) * ckpt_kimg if ckpt_kimg else None
    G.train()
    D.train()
    stop = "max_steps"
    # watchdog: si UNA iteración (incl. log/ckpt/preview) supera el límite, vuelca la pila y sale
    # (os._exit → el SO libera gpu_lock). `timeout` de Git Bash no mata el python.exe hijo.
    wd_first, wd_step = float(t.get("watchdog_first_s", 900)), float(t.get("watchdog_step_s", 300))
    verbose_steps = int(t.get("verbose_first_steps", 20))
    log_hist = open(log_dir / "watchdog_traceback.txt", "w", encoding="utf-8")
    start_step = step
    if stopper is not None and cur_nimg > 0 and not stopper.has_eval_at(cur_nimg / 1000):
        run_eval()  # línea base del checkpoint reanudado
        t_last = time.perf_counter()
    while True:
        if wd_step > 0:
            faulthandler.dump_traceback_later(wd_first if step == start_step else wd_step,
                                              exit=True, file=log_hist)
        el = (time.perf_counter() - t0) / 60
        if step >= max_steps:
            break
        if cur_nimg / 1000 >= max_kimg:
            stop = "max_kimg"
            break
        if max_min is not None and el >= float(max_min):
            stop = "max_minutes"
            break
        if total_min is not None and prev_min + el >= float(total_min):
            stop = "total_minutes"
            break

        # ---------------------------------------------------------------- G
        G.requires_grad_(True)
        D.requires_grad_(False)
        for _ in range(accum):
            yg = torch.from_numpy(store.sample_labels(Bg)).to(device, non_blocking=True)
            z = torch.randn(Bg, z_dim, device=device)
            with amp():
                fake = G(z, yg)
                logits = D(fake.float(), yg)
            loss_g = (-logits.float()).mean()
            (loss_g / accum).backward()
            acc[0] += loss_g.detach() / accum
        optG.step()
        optG.zero_grad(set_to_none=True)

        # ---------------------------------------------------------------- D
        G.requires_grad_(False)
        D.discriminator.requires_grad_(True)
        for _ in range(accum):
            real, yr = store.sample(Bg)
            yf = torch.from_numpy(store.sample_labels(Bg)).to(device, non_blocking=True)
            z = torch.randn(Bg, z_dim, device=device)
            with torch.no_grad(), amp():
                fake = G(z, yf).float()
                feats = D.features(torch.cat([fake, real], 0))
            with amp():
                lf = D.heads({k: v[:Bg] for k, v in feats.items()}, yf).float()
                lr_ = D.heads({k: v[Bg:] for k, v in feats.items()}, yr).float()
            loss_df = F.relu(1 + lf).mean()
            loss_dr = F.relu(1 - lr_).mean()
            loss_d = loss_df + loss_dr
            reg = torch.zeros((), device=device)
            if lecam_w > 0:
                means = torch.stack([lr_.detach().mean(), lf.detach().mean()])
                lecam_ema = means if lecam_ema is None else torch.lerp(lecam_ema, means, 1 - lecam_decay)
                reg = lecam_reg(lr_, lf, lecam_ema)
                loss_d = loss_d + lecam_w * reg
            (loss_d / accum).backward()
            acc[1:] += torch.stack([loss_dr.detach(), loss_df.detach(), lr_.detach().mean(),
                                    lf.detach().mean(), reg.detach()]) / accum
        optD.step()
        optD.zero_grad(set_to_none=True)

        # ---------------------------------------------------------------- EMA
        cur_nimg += B
        step += 1
        ema_nimg = ema_kimg * 1000
        if ema_rampup:
            ema_nimg = min(ema_nimg, cur_nimg * float(ema_rampup))
        beta = 0.5 ** (B / max(ema_nimg, 1e-8))
        with torch.no_grad():
            torch._foreach_lerp_(list(G_ema.parameters()), [p.detach() for p in G.parameters()],
                                 1.0 - beta)
            for be, b in zip(G_ema.buffers(), G.buffers()):
                be.copy_(b)

        # ---------------------------------------------------------------- log
        if step % log_every == 0 or step - start_step <= verbose_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            k = step - step_last
            its = k / (now - t_last)
            v = (acc / k).tolist()
            rec = {"step": step, "kimg": cur_nimg / 1000, "loss_G": v[0], "loss_D_real": v[1],
                   "loss_D_fake": v[2], "logit_real": v[3], "logit_fake": v[4], "lecam_reg": v[5],
                   "it_s": its, "img_s": its * B,
                   "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
                   "elapsed_min": (now - t0) / 60, "total_min": prev_min + (now - t0) / 60,
                   "ema_beta": beta}
            append_jsonl(metrics_path, rec)
            log.info(" ".join(f"{a}={b:.4g}" if isinstance(b, float) else f"{a}={b}" for a, b in rec.items()))
            acc.zero_()
            t_last, step_last = time.perf_counter(), step
            if not all(math.isfinite(x) for x in v):
                log.error("pérdida no finita; se detiene sin guardar")
                stop = "nan"
                break
        if next_ckpt is not None and cur_nimg / 1000 >= next_ckpt:
            checkpoint()
            next_ckpt += ckpt_kimg
            if stopper is not None and run_eval():
                stop = "early_stop"
                break
            t_last = time.perf_counter()
        if next_prev is not None and cur_nimg / 1000 >= next_prev:
            preview()
            next_prev += preview_kimg
            t_last = time.perf_counter()

    faulthandler.cancel_dump_traceback_later()
    train_minutes = prev_min + (time.perf_counter() - t0) / 60
    if stop != "nan" and save_final:
        checkpoint()
        if preview_kimg:
            preview()
        if stopper is not None and not stopper.has_eval_at(cur_nimg / 1000):
            run_eval()  # el estado final también compite por ser el mejor
    faulthandler.cancel_dump_traceback_later()
    log_hist.close()
    summary = {"name": name, "kind": "gan", "params_G": nG, "params_D_trainable": nDt,
               "params_D_frozen": nDf, "steps": step, "kimg": cur_nimg / 1000, "stop_reason": stop,
               "train_minutes": train_minutes, "batch": B, "batch_gpu": Bg,
               "lecam": {"weight": lecam_w, "ema_decay": lecam_decay} if lecam_w > 0 else None,
               **(init_info or {}),
               "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0}
    if stopper is not None:
        d = stopper.decision()
        summary["early_stop"] = {"evals": len(stopper.history), "eval_minutes_this_run": eval_seconds / 60,
                                 "best_kimg": d["best"]["kimg"] if d["best"] else None,
                                 "best_val_fid_intra_official": d["best"]["fid_intra_official"] if d["best"] else None,
                                 "best_dir": str(ckpt_dir / "best"), "patience_count": d["bad"]}
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(f"fin: {summary}")
    return summary
