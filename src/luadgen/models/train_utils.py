"""Bucle de entrenamiento compartido por LDM-DDPM, FM-UNet y DiT-FM.

Aceleración: AMP bf16, TF32, channels_last (UNet), AdamW fused, EMA con _foreach_lerp_,
latentes residentes en GPU con indexado aleatorio en GPU (sin DataLoader), muestreo
balanceado por clase vectorizado, torch.compile opcional (solo si triton importa),
acumulación de gradiente, clipping, checkpoints safetensors + estado de optimizador
(`torch.save`, cargado con `weights_only=True`), reanudación y presupuesto de reloj.

Añadidos v2 (Etapa 2; todo opcional, los configs v1 se comportan igual):
* ``lr_schedule: wsd`` — warmup–stable–decay (Hägele et al. 2024, arXiv 2405.18392) con el decaimiento
  disparado por TIEMPO: en la última fracción ``wsd_decay_frac`` del presupuesto (total_minutes, o
  max_minutes si no hay total) el lr baja con forma ``1-sqrt`` (o ``linear``) hasta base·``wsd_min_ratio``.
* ``ema_extra_decays: [..]`` — EMAs adicionales en paralelo, guardadas como ``ema_{d}.safetensors`` junto al
  checkpoint → la longitud de EMA se elige después en VAL (sustituye a la EMA post-hoc, que con snapshots
  crudos espaciados no es reconstruible con exactitud).
* ``guide_snapshots: {fractions: [..], ema: d}`` — al cruzar cada fracción del presupuesto se guarda la EMA
  de decay ``d`` como ``guide_f{frac}.safetensors``: guía "menos entrenada" para autoguidance
  (Karras et al. 2024, arXiv 2406.02507), gratis durante el entrenamiento.
* ``repa: {feats, weight}`` — objetivos REPA precalculados (scripts/precompute_repa_feats.py) por parche
  original; para la fila de latente i·T+k se transforma la rejilla de tokens con la misma D4 nº k.
* Con ``compile: true`` las cachés de inductor/triton van a ``{work}/tmp/{ind,trc}`` (rutas cortas).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from luadgen.models.base import LATENT_SHAPE, drop_labels, save_net
from luadgen.utils.common import (CLASSES, append_jsonl, get_logger, gpu_lock, load_config,
                                  seed_everything)


# ============================================================================ EMA
class EMA:
    """EMA de parámetros en fp32. decay efectivo = min(decay, (1+n)/(10+n)) si warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, warmup: bool = True):
        self.decay, self.warmup = decay, warmup
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)
        self.num_updates = 0

    def current_decay(self) -> float:
        n = self.num_updates
        return min(self.decay, (1 + n) / (10 + n)) if self.warmup else self.decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.current_decay()
        self.num_updates += 1
        ep = [p for p in self.shadow.parameters()]
        mp = [p.detach() for p in model.parameters()]
        torch._foreach_lerp_(ep, mp, 1.0 - d)
        for eb, mb in zip(self.shadow.buffers(), model.buffers()):
            eb.copy_(mb)


# ============================================================================ datos
class LatentStore:
    """Latentes (N,4,32,32) fp16 residentes en GPU (o en RAM pinned si no caben).

    Muestreo por clase con p_c ∝ n_c^power (power=1 natural, 0 uniforme): primero la clase
    y luego un índice uniforme dentro de ella, todo vectorizado en GPU.
    """

    def __init__(self, latents: torch.Tensor, labels: torch.Tensor, device, num_classes: int,
                 class_power: float = 1.0, on_gpu: bool | str = "auto", max_gpu_gb: float = 2.0):
        self.device = torch.device(device)
        nbytes = latents.numel() * latents.element_size()
        if on_gpu == "auto":
            on_gpu = self.device.type == "cuda" and nbytes / 2**30 <= max_gpu_gb
        self.on_gpu = bool(on_gpu)
        if self.on_gpu:
            self.x = latents.to(self.device, torch.float16)
        else:
            self.x = latents.to(torch.float16)
            if self.device.type == "cuda":
                self.x = self.x.pin_memory()
        labels = labels.long()
        self.n = labels.shape[0]
        counts = torch.bincount(labels, minlength=num_classes).double()
        self.counts_np = counts.long().tolist()
        order = torch.argsort(labels, stable=True)
        idx_dev = self.device if self.on_gpu else torch.device("cpu")
        self.sorted_idx = order.to(idx_dev)
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long),
                                  torch.cumsum(counts.long(), 0)[:-1]]).to(idx_dev)
        self.counts = counts.long().to(idx_dev)
        w = torch.where(counts > 0, counts.pow(class_power), torch.zeros_like(counts))
        self.class_p = (w / w.sum()).float().to(idx_dev)
        self.labels_sorted = labels[order].to(idx_dev)
        self.gpu_gb = nbytes / 2**30 if self.on_gpu else 0.0

    @classmethod
    def from_files(cls, cache_dir: str, split: str, device, num_classes: int, rows: np.ndarray | None = None,
                   **kw):
        """``rows`` (opcional): filas del fichero de latentes a cargar (subconjunto del train, Etapa 4)."""
        d = Path(cache_dir) / "latents"
        x = np.load(d / f"{split}_latents.npy", mmap_mode="r")
        y = np.load(d / f"{split}_latent_labels.npy")
        if rows is not None:
            rows = np.asarray(rows, dtype=np.int64)
            x, y = x[rows], y[rows]
        return cls(torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y.astype(np.int64)),
                   device, num_classes, **kw)

    @classmethod
    def random(cls, n: int, device, num_classes: int, seed: int = 0, **kw):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(n, *LATENT_SHAPE, generator=g).half()
        y = torch.randint(0, num_classes, (n,), generator=g)
        return cls(x, y, device, num_classes, **kw)

    def sample(self, batch: int, return_idx: bool = False):
        dev = self.sorted_idx.device
        c = torch.multinomial(self.class_p, batch, replacement=True)
        r = (torch.rand(batch, device=dev) * self.counts[c]).long()
        pos = self.offsets[c] + torch.minimum(r, self.counts[c] - 1)
        idx = self.sorted_idx[pos]
        x = self.x[idx]
        y = self.labels_sorted[pos]
        if not self.on_gpu:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
        if return_idx:
            return x.float(), y, idx  # idx = fila del fichero de latentes
        return x.float(), y


def latent_channel_stats(x: torch.Tensor, chunk: int = 4096) -> tuple[list[float], list[float]]:
    """Media y desviación por canal de (N, C, H, W), por trozos en float64 (sin copiar todo a fp32)."""
    C = x.shape[1]
    s1 = torch.zeros(C, dtype=torch.float64)
    s2 = torch.zeros(C, dtype=torch.float64)
    n = 0
    for i in range(0, x.shape[0], chunk):
        b = x[i:i + chunk].double()
        s1 += b.sum((0, 2, 3)).cpu()
        s2 += b.pow(2).sum((0, 2, 3)).cpu()
        n += b.numel() // C
    mean = s1 / n
    std = (s2 / n - mean.pow(2)).clamp_min(0).sqrt()
    return [float(v) for v in mean], [float(v) for v in std]


class RepaTargets:
    """Features de tokens del codificador congelado (N_parches, G², D) fp16 en RAM pinned.

    Fila de latente ``row = i·T + k`` → features del parche original i con la rejilla G×G transformada por
    la D4 nº k (misma convención que ``vae.dihedral``: rot90 ×rot y luego volteo horizontal). Así el token
    en la posición (r, c) del latente transformado recibe la feature de la región de imagen que cae ahí.
    Aproximación declarada: el contenido de cada token es el de la vista original (los ViT no son
    equivariantes a D4), pero la correspondencia espacial es exacta.
    """

    def __init__(self, feats: torch.Tensor, T: int, device):
        from luadgen.models.vae import dihedral

        self.device = torch.device(device)
        n, ntok, self.dim = feats.shape
        self.grid = int(round(math.sqrt(ntok)))
        assert self.grid * self.grid == ntok, feats.shape
        self.T, self.n = int(T), n
        self.feats = feats.to(torch.float16).contiguous()
        if self.device.type == "cuda":
            self.feats = self.feats.pin_memory()
        g = torch.arange(ntok, dtype=torch.float32).view(1, 1, self.grid, self.grid)
        perms = [dihedral(g, k).flatten().long() for k in range(max(self.T, 1))]
        self.perms = torch.stack(perms).to(self.device)  # (T, G²): out[p] = src[perm[p]]
        self._buf = None

    @classmethod
    def from_file(cls, path: str, T: int, device, patch_idx: np.ndarray | None = None):
        """``patch_idx`` (opcional): parches del subconjunto, en el mismo orden que sus filas de latentes."""
        f = np.load(path, mmap_mode="r")
        if patch_idx is not None:
            f = f[np.asarray(patch_idx, dtype=np.int64)]
        return cls(torch.from_numpy(np.ascontiguousarray(f)), T, device)

    @classmethod
    def random(cls, n: int, T: int, device, ntok: int = 256, dim: int = 32, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        return cls(torch.randn(n, ntok, dim, generator=g).half(), T, device)

    def get(self, rows: torch.Tensor) -> torch.Tensor:
        rows = rows.long().cpu()
        patch, k = rows // self.T, (rows % self.T).to(self.device, non_blocking=True)
        b = rows.shape[0]
        if self._buf is None or self._buf.shape[0] != b:
            self._buf = torch.empty((b, *self.feats.shape[1:]), dtype=self.feats.dtype,
                                    pin_memory=self.device.type == "cuda")
        torch.index_select(self.feats, 0, patch, out=self._buf)
        f = self._buf.to(self.device, non_blocking=True)
        return self.align(f, k)

    def align(self, f: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """f (B,G²,D) de la vista original → rejilla transformada por la D4 nº k (por muestra)."""
        idx = self.perms[k].unsqueeze(-1).expand(-1, -1, self.dim)
        return torch.gather(f, 1, idx)


class RepaBatcher:
    """Lotes (latentes, etiquetas, objetivos REPA) sin sincronización GPU→CPU en el bucle.

    `RepaTargets.get` necesita las filas en CPU (`rows.cpu()` = sync por micro-lote) y hace el gather de
    ~50 MB mientras la GPU espera. Aquí las filas se muestrean en CPU (misma distribución que
    `LatentStore.sample`: clase ∝ class_p y luego uniforme dentro de la clase, con su propio
    `torch.Generator`) y un hilo prepara el gather en búferes pinned un lote por delante. Cada búfer se
    reutiliza solo cuando la copia H2D que lo leía ha terminado (evento CUDA).
    """

    def __init__(self, store: LatentStore, repa: RepaTargets, batch: int, seed: int = 0,
                 depth: int = 2, slots: int = 4):
        import queue
        import threading

        self.store, self.repa, self.B = store, repa, int(batch)
        self.class_p, self.counts = store.class_p.cpu(), store.counts.cpu()
        self.offsets, self.sorted_idx = store.offsets.cpu(), store.sorted_idx.cpu()
        self.labels = store.labels_sorted.cpu()
        self.gen = torch.Generator().manual_seed(int(seed))
        pin = repa.device.type == "cuda"
        self.slots = [{"feat": torch.empty((self.B, *repa.feats.shape[1:]), dtype=repa.feats.dtype, pin_memory=pin),
                       "rows": torch.empty(self.B, dtype=torch.long, pin_memory=pin),
                       "y": torch.empty(self.B, dtype=torch.long, pin_memory=pin), "event": None}
                      for _ in range(slots)]
        self.ready, self.free = queue.Queue(maxsize=depth), queue.Queue()
        for i in range(slots):
            self.free.put(i)
        self.err = None
        self.thread = threading.Thread(target=self._run, daemon=True, name="repa-batcher")
        self.thread.start()

    def sample_rows(self):
        c = torch.multinomial(self.class_p, self.B, replacement=True, generator=self.gen)
        r = (torch.rand(self.B, generator=self.gen) * self.counts[c]).long()
        pos = self.offsets[c] + torch.minimum(r, self.counts[c] - 1)
        return self.sorted_idx[pos], self.labels[pos]

    def _run(self):
        try:
            while True:
                i = self.free.get()
                if i is None:
                    return
                s = self.slots[i]
                if s["event"] is not None:
                    s["event"].synchronize()
                rows, y = self.sample_rows()
                s["rows"].copy_(rows)
                s["y"].copy_(y)
                torch.index_select(self.repa.feats, 0, rows // self.repa.T, out=s["feat"])
                self.ready.put(i)
        except BaseException as e:  # noqa: BLE001  (se relanza en el hilo principal)
            self.err = e
            self.ready.put(-1)

    def next(self):
        i = self.ready.get()
        if i == -1:
            raise RuntimeError("RepaBatcher: fallo en el hilo de prefetch") from self.err
        s, dev = self.slots[i], self.repa.device
        rows = s["rows"].to(dev, non_blocking=True)
        y = s["y"].to(dev, non_blocking=True)
        f = s["feat"].to(dev, non_blocking=True)
        if self.store.on_gpu:
            x = self.store.x[rows]
        else:
            x = self.store.x[s["rows"]].to(dev, non_blocking=True)
        if dev.type == "cuda":
            ev = torch.cuda.Event()
            ev.record()
            s["event"] = ev
        else:
            rows, f, y = rows.clone(), f.clone(), y.clone()  # en CPU .to() no copia: no compartir el búfer
        self.free.put(i)
        return x.float(), y, self.repa.align(f, rows % self.repa.T)

    def close(self):
        self.free.put(None)
        self.thread.join(timeout=10)


# ============================================================================ utilidades
def setup_cuda_fast():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def maybe_compile(net: nn.Module, enabled: bool, logger=None, mode: str | None = None):
    if not enabled:
        return net, False
    if not triton_available():
        if logger:
            logger.warning("torch.compile pedido pero triton no está disponible: se omite")
        return net, False
    try:
        return torch.compile(net, mode=mode), True
    except Exception as e:  # pragma: no cover
        if logger:
            logger.warning(f"torch.compile falló ({e}); se continúa en eager")
        return net, False


def lr_at(step: int, base_lr: float, warmup: int, schedule: str, total: int, min_ratio: float = 0.1,
          frac: float | None = None, decay_frac: float = 0.2, shape: str = "1-sqrt"):
    """`frac` = fracción consumida del presupuesto de reloj (solo para ``wsd``)."""
    if warmup and step < warmup:
        return base_lr * (step + 1) / warmup
    if schedule == "cosine" and total > warmup:
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))
    if schedule == "wsd" and frac is not None and frac > 1 - decay_frac:
        p = min(1.0, (frac - (1 - decay_frac)) / decay_frac)
        f = 1 - math.sqrt(p) if shape == "1-sqrt" else 1 - p
        return base_lr * (min_ratio + (1 - min_ratio) * f)
    return base_lr


def ema_tag(decay: float) -> str:
    return f"ema_{decay:g}"


def guide_tag(frac: float) -> str:
    return f"guide_f{frac:g}"


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save_grid(imgs: torch.Tensor, nrow: int, path: str | Path) -> None:
    """imgs uint8 (N,3,H,W) → PNG en rejilla (nrow imágenes por fila)."""
    from PIL import Image

    n, c, h, w = imgs.shape
    rows = math.ceil(n / nrow)
    canvas = np.full((rows * h, nrow * w, 3), 255, np.uint8)
    arr = imgs.permute(0, 2, 3, 1).numpy()
    for i in range(n):
        r, q = divmod(i, nrow)
        canvas[r * h:(r + 1) * h, q * w:(q + 1) * w] = arr[i]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


# ============================================================================ checkpoint
def ckpt_dir_of(cfg: dict) -> Path:
    return Path(cfg["paths"]["ckpt"]) / cfg["model"]["name"]


def gen_config(cfg: dict, step: int, extra: dict | None = None) -> dict:
    m = cfg["model"]
    return {"kind": m["kind"], "name": m["name"], "net": m["net"],
            "objective": m.get("objective", {}), "sampler": m.get("sampler", {}),
            "num_classes": len(cfg.get("classes", CLASSES)), "classes": cfg.get("classes", CLASSES),
            "latent": {k: cfg["latent"][k] for k in ("vae", "scale", "shift", "std")
                       if k in cfg["latent"]},
            "data_subset": (cfg.get("data") or {}).get("subset"),
            "step": step, **(extra or {})}


def save_checkpoint(d: Path, net, ema: EMA, opt, step: int, cfg: dict, extra_state: dict,
                    extra_emas: dict[str, EMA] | None = None):
    d.mkdir(parents=True, exist_ok=True)
    save_net(ema.shadow, d / "ema.safetensors.tmp")
    save_net(net, d / "model.safetensors.tmp")
    files = ["ema.safetensors", "model.safetensors", "train_state.pt"]
    for tag, e in (extra_emas or {}).items():
        save_net(e.shadow, d / f"{tag}.safetensors.tmp")
        files.append(f"{tag}.safetensors")
    state = {"optimizer": opt.state_dict(), "step": step, "ema_updates": ema.num_updates,
             "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()
             if torch.cuda.is_available() else torch.zeros(1, dtype=torch.uint8), **extra_state}
    torch.save(state, d / "train_state.pt.tmp")
    for f in files:
        (d / f"{f}.tmp").replace(d / f)
    (d / "config.json").write_text(json.dumps(gen_config(cfg, step, {
        "train_minutes": extra_state.get("train_minutes")}), indent=2), encoding="utf-8")
    # Config completa del entrenamiento junto a los pesos (reproducibilidad sin depender de logs/).
    (d / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")


def load_checkpoint(d: Path, net, ema: EMA, opt, device, extra_emas: dict[str, EMA] | None = None):
    from safetensors.torch import load_file

    net.load_state_dict(load_file(str(d / "model.safetensors"), device=str(device)))
    ema.shadow.load_state_dict(load_file(str(d / "ema.safetensors"), device=str(device)))
    st = torch.load(d / "train_state.pt", map_location="cpu", weights_only=True)
    opt.load_state_dict(st["optimizer"])
    ema.num_updates = int(st["ema_updates"])
    for tag, e in (extra_emas or {}).items():
        f = d / f"{tag}.safetensors"
        if not f.exists():
            raise FileNotFoundError(f"reanudación: falta {f} (EMA extra declarada en el config)")
        e.shadow.load_state_dict(load_file(str(f), device=str(device)))
        e.num_updates = int(st["ema_updates"])
    torch.set_rng_state(st["torch_rng"])
    if torch.cuda.is_available() and st["cuda_rng"].numel() > 1:
        torch.cuda.set_rng_state(st["cuda_rng"])
    return st


# ============================================================================ CLI
def build_argparser(default_config: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=default_config)
    ap.add_argument("--name", default=None, help="sobrescribe model.name (dir de ckpt/logs)")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="presupuesto de reloj de ESTA ejecución (min)")
    ap.add_argument("--total-minutes", type=float, default=None,
                    help="presupuesto acumulado incl. ejecuciones reanudadas (min)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resume", action="store_true", help="reanuda desde {ckpt}/{name}")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--random-latents", type=int, default=0,
                    help="smoke test: N latentes aleatorios en vez de los reales")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=None)
    ap.add_argument("--preview-every", type=int, default=None)
    ap.add_argument("--grad-checkpointing", action="store_true", help="solo DiT")
    ap.add_argument("--seed", type=int, default=None)
    return ap


def apply_overrides(cfg: dict, a) -> dict:
    t = cfg.setdefault("train", {})
    if a.name:
        cfg["model"]["name"] = a.name
    for k_arg, k_cfg in [("max_minutes", "max_minutes"), ("total_minutes", "total_minutes"),
                         ("max_steps", "max_steps"), ("batch_size", "batch_size"),
                         ("grad_accum", "grad_accum"), ("lr", "lr"), ("log_every", "log_every"),
                         ("ckpt_every", "ckpt_every"), ("preview_every", "preview_every")]:
        v = getattr(a, k_arg)
        if v is not None:
            t[k_cfg] = v
    if a.compile:
        t["compile"] = True
    if a.no_preview:
        t["preview_every"] = 0
    if a.grad_checkpointing:
        cfg["model"]["net"]["grad_checkpointing"] = True
    if a.seed is not None:
        cfg["seed"] = a.seed
    return cfg


def train_main(default_config: str, argv=None) -> dict:
    a = build_argparser(default_config).parse_args(argv)
    cfg = apply_overrides(load_config(a.config), a)
    with gpu_lock(f"train_{cfg['model']['name']}"):
        return train(cfg, resume=a.resume, random_latents=a.random_latents)


# ============================================================================ bucle
def train(cfg: dict, resume: bool = False, random_latents: int = 0) -> dict:
    from luadgen.models import get_generator_class

    m, t = cfg["model"], cfg["train"]
    name = m["name"]
    log_dir = Path(cfg["paths"]["logs"]) / name
    ckpt_dir = ckpt_dir_of(cfg)
    log = get_logger(f"train.{name}", str(log_dir / "train.log"))
    metrics_path = log_dir / "metrics.jsonl"
    seed_everything(int(cfg.get("seed", 1234)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        setup_cuda_fast()
        torch.cuda.reset_peak_memory_stats()

    G = get_generator_class(m["kind"])
    num_classes = len(cfg.get("classes", CLASSES))
    m["net"].setdefault("num_classes", num_classes)
    net = G.build_net(m["net"]).to(device)
    channels_last = bool(G.channels_last and t.get("channels_last", True))
    if channels_last:
        net = net.to(memory_format=torch.channels_last)
    objective = G.build_objective(m.get("objective", {}), device)
    ema_decay = float(t.get("ema_decay", 0.9999))
    ema = EMA(net, ema_decay, bool(t.get("ema_warmup", True)))
    extra_emas = {ema_tag(float(d)): EMA(net, float(d), bool(t.get("ema_warmup", True)))
                  for d in (t.get("ema_extra_decays") or []) if float(d) != ema_decay}
    gs = t.get("guide_snapshots") or {}
    guide_fracs = sorted(float(f) for f in (gs.get("fractions") or []))
    guide_ema = None
    if guide_fracs:
        gd = float(gs.get("ema", ema_decay))
        guide_ema = ema if gd == ema_decay else extra_emas.get(ema_tag(gd))
        if guide_ema is None:
            raise ValueError(f"guide_snapshots.ema={gd} debe ser ema_decay o estar en ema_extra_decays")
    if t.get("compile", False):
        work = Path(cfg["paths"].get("work", Path(cfg["paths"]["ckpt"]).parent))
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(work / "tmp" / "ind"))
        os.environ.setdefault("TRITON_CACHE_DIR", str(work / "tmp" / "trc"))
    lr = float(t.get("lr", 1e-4))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=tuple(t.get("betas", (0.9, 0.999))),
                            weight_decay=float(t.get("weight_decay", 0.0)),
                            eps=float(t.get("adam_eps", 1e-8)), fused=device.type == "cuda")

    # ---- datos
    kw = dict(class_power=float(t.get("class_power", 0.5)), on_gpu=t.get("latents_on_gpu", "auto"),
              max_gpu_gb=float(t.get("max_latent_gpu_gb", 2.0)))
    subset_idx = None
    if random_latents:
        store = LatentStore.random(random_latents, device, num_classes, **kw)
        log.warning(f"SMOKE: {random_latents} latentes aleatorios")
    else:
        subset = (cfg.get("data") or {}).get("subset")
        rows, subset_idx = None, None
        if subset is not None and float(subset) < 1.0:
            # Etapa 4: subconjunto anidado del train por grupos DaNNN (splits_subsets.json)
            from luadgen.data.dataset import resolve_patch_dir
            from luadgen.data.subsets import latent_rows, load_subset_indices

            if t.get("split", "train") != "train":
                raise ValueError("data.subset solo se aplica al split train")
            lmeta = json.loads((Path(cfg["paths"]["cache"]) / "latents" / "train_latents_meta.json").read_text())
            subset_idx = load_subset_indices(resolve_patch_dir(cfg["paths"]["cache"]), subset)
            rows = latent_rows(subset_idx, int(lmeta["T"]))
            log.info(f"SUBCONJUNTO data.subset={float(subset):.2f}: {len(subset_idx)} parches, {len(rows)} latentes")
        store = LatentStore.from_files(cfg["paths"]["cache"], t.get("split", "train"), device,
                                       num_classes, rows=rows, **kw)
        if cfg["latent"].get("normalize", True) and rows is not None:
            # Con subconjunto, la normalización por canal se estima SOLO con sus latentes.
            mu_t, sd_t = latent_channel_stats(store.x)
            cfg["latent"]["shift"], cfg["latent"]["std"] = mu_t, sd_t
            mu = torch.tensor(mu_t).view(1, 4, 1, 1).to(store.x)
            sd = torch.tensor(sd_t).view(1, 4, 1, 1).to(store.x)
            store.x.sub_(mu).div_(sd)
            log.info(f"latentes normalizados por canal (subconjunto): media={mu_t} std={sd_t}")
        elif cfg["latent"].get("normalize", True):
            # Normalización por canal (estilo SD3 shift/scale): los latentes H&E escalados por
            # 0.18215 tienen media −0.83..0.37 y std 0.52..0.79 → se llevan a ~N(0,1); se
            # deshace antes del decode VAE (LatentGenerator.decode) con lo guardado en config.json.
            meta = json.loads((Path(cfg["paths"]["cache"]) / "latents" /
                               f"{t.get('split', 'train')}_latents_meta.json").read_text())
            cfg["latent"]["shift"] = [float(v) for v in meta["channel_mean"]]
            cfg["latent"]["std"] = [float(v) for v in meta["channel_std"]]
            mu = torch.tensor(cfg["latent"]["shift"]).view(1, 4, 1, 1).to(store.x)
            sd = torch.tensor(cfg["latent"]["std"]).view(1, 4, 1, 1).to(store.x)
            store.x.sub_(mu).div_(sd)
            log.info(f"latentes normalizados por canal: media={cfg['latent']['shift']} std={cfg['latent']['std']}")
    log.info(f"latentes: n={store.n} por clase={store.counts_np} p_muestreo="
             f"{[round(float(p), 3) for p in store.class_p.cpu()]} en_gpu={store.on_gpu} "
             f"({store.gpu_gb:.2f} GB)")

    # ---- objetivos REPA (opcional)
    rp = t.get("repa") or {}
    repa = None
    if float(getattr(objective, "repa_weight", 0.0)) > 0:
        if not int(m["net"].get("repa_depth", 0)):
            raise ValueError("objective.repa_weight > 0 pero net.repa_depth = 0 (sin proyector)")
        T = int(rp.get("T", 8))
        if random_latents:
            repa = RepaTargets.random(-(-store.n // T), T, device, dim=int(m["net"].get("repa_dim", 32)))
        else:
            repa = RepaTargets.from_file(rp["feats"], T, device,
                                         patch_idx=subset_idx)
        if repa.n * repa.T != store.n:
            raise ValueError(f"REPA: {repa.n} parches × T={repa.T} != {store.n} filas de latentes")
        if repa.dim != int(m["net"].get("repa_dim", repa.dim)):
            raise ValueError(f"REPA: dim de features {repa.dim} != net.repa_dim {m['net'].get('repa_dim')}")
        log.info(f"REPA: {repa.n}×{repa.grid}²×{repa.dim} features ({rp.get('feats', 'aleatorias')}), "
                 f"λ={objective.repa_weight}, capa {m['net'].get('repa_depth')}")

    # ---- reanudación
    step, prev_minutes = 0, 0.0
    if resume and (ckpt_dir / "train_state.pt").exists():
        st = load_checkpoint(ckpt_dir, net, ema, opt, device, extra_emas)
        step, prev_minutes = int(st["step"]), float(st.get("train_minutes", 0.0))
        log.info(f"reanudado en step {step} ({prev_minutes:.1f} min previos)")

    es = None
    if (t.get("early_stop") or {}).get("enabled") and not random_latents:
        from luadgen.models.val_early_stop import LatentValEarlyStopper

        es = LatentValEarlyStopper(cfg, t["early_stop"], device, ckpt_dir, log, subset_idx=subset_idx)
        es.load(step, prev_minutes)

    fwd, compiled = maybe_compile(net, bool(t.get("compile", False)), log)
    nparams = count_params(net)
    B, accum = int(t.get("batch_size", 128)), int(t.get("grad_accum", 1))
    max_steps = int(t.get("max_steps", 10**9))
    max_min = t.get("max_minutes")
    total_min = t.get("total_minutes")
    log_every, ckpt_every = int(t.get("log_every", 100)), int(t.get("ckpt_every", 5000))
    preview_every = int(t.get("preview_every", 5000))
    clip = float(t.get("grad_clip", 1.0))
    p_drop = float(t.get("label_dropout", 0.1))
    warmup, sched = int(t.get("warmup_steps", 1000)), t.get("lr_schedule", "constant")
    budget_min = float(total_min) if total_min is not None else (
        float(max_min) if max_min is not None else None)
    wsd_kw = dict(min_ratio=float(t.get("wsd_min_ratio", 0.0)), decay_frac=float(t.get("wsd_decay_frac", 0.2)),
                  shape=str(t.get("wsd_shape", "1-sqrt")))
    if sched == "wsd" and budget_min is None:
        log.warning("lr_schedule=wsd sin presupuesto de reloj: no habrá fase de decaimiento")
    if guide_fracs and budget_min is None:
        log.warning("guide_snapshots sin presupuesto de reloj: no se guardará ningún guía")
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                         enabled=device.type == "cuda" and t.get("amp", "bf16") == "bf16")
    log.info(f"{name} ({m['kind']}): {nparams/1e6:.1f}M params, batch {B}×{accum}, lr {lr} ({sched}), "
             f"compile={compiled}, channels_last={channels_last}, max_min={max_min}, "
             f"total_min={total_min}, ema={ema_decay} + {list(extra_emas)}, guías={guide_fracs}")

    def save_guides(frac_now: float, step_now: int):
        """Guarda los guías cuya fracción ya se ha alcanzado (idempotente: no reescribe)."""
        gfile = ckpt_dir / "guides.json"
        rec = json.loads(gfile.read_text(encoding="utf-8")) if gfile.exists() else {}
        new = False
        for f in guide_fracs:
            tag = guide_tag(f)
            if frac_now >= f and not (ckpt_dir / f"{tag}.safetensors").exists():
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                save_net(guide_ema.shadow, ckpt_dir / f"{tag}.safetensors.tmp")
                (ckpt_dir / f"{tag}.safetensors.tmp").replace(ckpt_dir / f"{tag}.safetensors")
                rec[tag] = {"fraction": f, "step": step_now, "train_minutes": frac_now * budget_min,
                            "ema_decay": guide_ema.decay}
                new = True
                log.info(f"guía {tag} guardado (step {step_now}, {frac_now * budget_min:.1f} min, "
                         f"EMA {guide_ema.decay})")
        if new:
            gfile.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    (log_dir).mkdir(parents=True, exist_ok=True)
    (log_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    def preview(tag_step: int):
        if not preview_every:
            return
        try:
            tp = time.perf_counter()
            gen = G(ema.shadow, gen_config(cfg, tag_step))
            if getattr(preview, "vae", None) is not None:
                gen.vae = preview.vae
            nper = int(t.get("preview_per_class", 8))
            labels = torch.arange(num_classes, device=device).repeat_interleave(nper)
            g = torch.Generator(device=device).manual_seed(0)
            imgs = gen.sample(labels, cfg=float(m.get("sampler", {}).get("cfg", 1.0)), generator=g)
            preview.vae = gen.vae
            save_grid(imgs, nper, log_dir / f"samples_step{tag_step}.png")
            log.info(f"preview step {tag_step} ({time.perf_counter() - tp:.1f}s)")
        except Exception as e:  # el preview nunca debe tumbar el entrenamiento
            log.warning(f"preview falló: {e!r}")
        ema.shadow.eval()

    t0 = time.perf_counter()
    paused_s = 0.0  # tiempo de las evaluaciones de early-stop: fuera del presupuesto

    def run_min() -> float:
        return (time.perf_counter() - t0 - paused_s) / 60

    def save_best(row: dict) -> None:
        import shutil

        bd = ckpt_dir / "best"
        if bd.exists():
            shutil.rmtree(bd)
        bd.mkdir(parents=True)
        save_net(ema.shadow, bd / "ema.safetensors")
        for tag_, e_ in extra_emas.items():
            save_net(e_.shadow, bd / f"{tag_}.safetensors")
        (bd / "config.json").write_text(json.dumps(gen_config(cfg, row["step"], {
            "train_minutes": row["train_minutes"], "early_stop_best": True}), indent=2), encoding="utf-8")
        (bd / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    def es_eval(final: bool = False) -> bool:
        nonlocal paused_s
        te = time.perf_counter()
        tot = prev_minutes + run_min()
        try:
            row = es.evaluate(G, ema.shadow, gen_config(cfg, step), step, tot,
                              tot / budget_min if budget_min else 1.0, final=final)
            stop_ = es.update(row, save_best)
        except Exception as e:  # la evaluación nunca debe tumbar el entrenamiento
            log.warning(f"early-stop: evaluación falló: {e!r}")
            stop_ = False
        ema.shadow.eval()
        paused_s += time.perf_counter() - te
        return stop_

    cool = es.cooldown if es is not None else None
    t_last, step_last = t0, step
    loss_acc = torch.zeros((), device=device)
    gn_acc = torch.zeros((), device=device)
    term_acc: dict[str, torch.Tensor] = {}
    # REPA: muestreo CPU + gather en hilo (semilla distinta por reanudación para no repetir lotes)
    batcher = RepaBatcher(store, repa, B, seed=int(cfg.get("seed", 1234)) + step) if repa is not None else None
    net.train()
    stop_reason = "max_steps"
    while step < max_steps:
        elapsed_min = run_min()
        frac = (prev_minutes + elapsed_min) / budget_min if budget_min else None
        if guide_fracs and frac is not None and frac >= guide_fracs[0]:
            save_guides(min(frac, 1.0), step)
            guide_fracs = [f for f in guide_fracs if f > frac]
        if max_min is not None and elapsed_min >= float(max_min):
            stop_reason = "max_minutes"
            break
        if total_min is not None and prev_minutes + elapsed_min >= float(total_min):
            stop_reason = "total_minutes"
            break
        if cool is not None and prev_minutes + elapsed_min >= cool["start_min"] + cool["len_min"]:
            stop_reason = "early_stop"
            break
        cur_lr = lr_at(step, lr, warmup, sched, max_steps, frac=frac, **wsd_kw) if sched == "wsd" \
            else lr_at(step, lr, warmup, sched, max_steps)
        if cool is not None:
            from luadgen.models.val_early_stop import cooldown_lr

            cur_lr = cooldown_lr(lr, prev_minutes + elapsed_min, cool)
        for gparam in opt.param_groups:
            gparam["lr"] = cur_lr
        for _ in range(accum):
            if batcher is not None:
                x0, y, tgt = batcher.next()
                extra = {"repa_target": tgt}
            else:
                x0, y = store.sample(B)
                extra = {}
            y = drop_labels(y, p_drop, num_classes)
            if channels_last:
                x0 = x0.contiguous(memory_format=torch.channels_last)
            with amp:
                loss = objective.loss(fwd, x0, y, **extra)
            (loss / accum).backward()
            loss_acc += loss.detach() / accum
            for k_, v_ in getattr(objective, "terms", {}).items():
                term_acc[k_] = term_acc.get(k_, torch.zeros((), device=device)) + v_ / accum
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), clip, foreach=True)
        gn_acc += gn.detach()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(net)
        for e in extra_emas.values():
            e.update(net)
        step += 1

        if step % log_every == 0 or step == max_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            k = step - step_last
            its = k / (now - t_last)
            rec = {"step": step, "loss": float(loss_acc) / k, "grad_norm": float(gn_acc) / k,
                   "lr": cur_lr, "it_s": its, "img_s": its * B * accum,
                   "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30
                   if device.type == "cuda" else 0.0,
                   "elapsed_min": run_min(), "total_min": prev_minutes + run_min(),
                   "ema_decay": ema.current_decay(),
                   **{f"loss_{k_}": float(v_) / k for k_, v_ in term_acc.items()}}
            if not math.isfinite(rec["loss"]):
                log.error(f"pérdida no finita en step {step}; se detiene")
                stop_reason = "nan"
                append_jsonl(metrics_path, rec)
                break
            append_jsonl(metrics_path, rec)
            log.info(" ".join(f"{k_}={v:.4g}" if isinstance(v, float) else f"{k_}={v}"
                              for k_, v in rec.items()))
            loss_acc.zero_()
            gn_acc.zero_()
            for v_ in term_acc.values():
                v_.zero_()
            t_last, step_last = time.perf_counter(), step
        if ckpt_every and step % ckpt_every == 0:
            save_checkpoint(ckpt_dir, net, ema, opt, step, cfg,
                            {"train_minutes": prev_minutes + run_min()},
                            extra_emas)
        if es is not None and prev_minutes + run_min() >= es.next_eval_min():
            fire = es_eval()
            in_decay = cool is not None or (sched == "wsd" and budget_min and
                                            (prev_minutes + run_min()) / budget_min > 1 - wsd_kw["decay_frac"])
            if fire and not in_decay:
                cool = es.start_cooldown(prev_minutes + run_min())
            net.train()
            t_last = time.perf_counter()
        if preview_every and step % preview_every == 0:
            preview(step)
            net.train()
            t_last = time.perf_counter()  # no contaminar it/s con el preview

    train_minutes = prev_minutes + run_min()
    if batcher is not None:
        batcher.close()
    es_summary = None
    if stop_reason != "nan":
        save_checkpoint(ckpt_dir, net, ema, opt, step, cfg, {"train_minutes": train_minutes}, extra_emas)
        if preview_every and step % preview_every != 0:
            preview(step)
        if es is not None:
            es_eval(final=True)
            es_summary = es.finalize()
    gfile = ckpt_dir / "guides.json"
    summary = {"name": name, "kind": m["kind"], "params": nparams, "steps": step,
               "stop_reason": stop_reason, "train_minutes": train_minutes,
               "ema_weights": ["ema"] + list(extra_emas),
               "guides": json.loads(gfile.read_text(encoding="utf-8")) if gfile.exists() else {},
               "batch": B, "grad_accum": accum, "compiled": compiled,
               "early_stop": es_summary, "early_stop_eval_minutes": paused_s / 60,
               "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30
               if device.type == "cuda" else 0.0}
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(f"fin: {summary}")
    return summary
