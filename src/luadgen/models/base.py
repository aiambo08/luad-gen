"""Contrato común de generadores (docs/INTERFACES.md §2) + base para modelos latentes.

`Generator` es la interfaz mínima que cumplen TODOS los generadores (LDM, Flow, DiT, GAN).
`LatentGenerator` añade la lógica compartida por los modelos que trabajan en el latente
del VAE de SD (CFG con token nulo, decodificación por trozos, checkpoints safetensors).
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn

from luadgen.utils.common import CLASSES

LATENT_SHAPE = (4, 32, 32)


class Generator(nn.Module, ABC):
    """Interfaz común. `sample` devuelve uint8 (N,3,256,256) en CPU."""

    name: str = "generator"

    @abstractmethod
    @torch.no_grad()
    def sample(self, labels: torch.LongTensor, steps: int | None = None, cfg: float = 1.0,
               generator: torch.Generator | None = None) -> torch.Tensor:
        ...

    @classmethod
    @abstractmethod
    def from_checkpoint(cls, path: str, device) -> "Generator":
        ...


# ----------------------------------------------------------------------------- utilidades
def cfg_forward(net: nn.Module, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor,
                cfg: float, null_id: int) -> torch.Tensor:
    """Classifier-free guidance: out = u + cfg·(c − u), con u = net(x,t,∅).

    cfg == 1 → solo pasada condicional (sin coste extra). La pasada incondicional usa el
    token nulo `null_id` (= num_classes), que es el mismo que se usa en el label-dropout.
    """
    if cfg == 1.0:
        return net(x, t, y)
    xx = torch.cat([x, x], 0)
    tt = torch.cat([t, t], 0)
    yy = torch.cat([y, torch.full_like(y, null_id)], 0)
    c, u = net(xx, tt, yy).chunk(2, 0)
    return u + cfg * (c - u)


def drop_labels(y: torch.Tensor, p: float, null_id: int) -> torch.Tensor:
    """Label dropout para CFG: con prob. p sustituye la clase por el token nulo."""
    if p <= 0:
        return y
    mask = torch.rand(y.shape, device=y.device) < p
    return torch.where(mask, torch.full_like(y, null_id), y)


def randn(shape, generator: torch.Generator | None, device) -> torch.Tensor:
    """Ruido reproducible: se genera en el device del generator y luego se mueve."""
    gdev = generator.device if generator is not None else device
    return torch.randn(shape, generator=generator, device=gdev).to(device)


class LatentGenerator(Generator):
    """Base de LDM / Flow-UNet / DiT: red de denoising en latente 4×32×32 + VAE congelado.

    Subclases implementan: `build_net(net_cfg)`, `build_objective(obj_cfg, device)` y
    `sample_latents(labels, steps, cfg, generator, solver)`.
    """

    kind: str = "latent"
    channels_last: bool = False
    solvers: tuple = ()
    default_solver: str = "euler"
    default_steps: int = 20

    def __init__(self, net: nn.Module, config: dict):
        super().__init__()
        self.net = net
        self.config = config
        self.name = config.get("name", self.kind)
        self.num_classes = int(config.get("num_classes", len(CLASSES)))
        self.null_id = self.num_classes
        self.classes = config.get("classes", CLASSES)
        smp = config.get("sampler", {})
        self.solver = smp.get("solver", self.default_solver)
        self.steps = int(smp.get("steps", self.default_steps))
        self.cfg_scale = float(smp.get("cfg", 1.0))
        self.max_batch = int(smp.get("batch", 64))
        self.decode_batch = int(smp.get("decode_batch", 16))
        self.amp_dtype: torch.dtype | None = torch.bfloat16  # None → fp32 (TF32)
        self._vae = None  # se carga perezosamente; no es submódulo (no se guarda)

    # --------------------------------------------------------------- a implementar
    @staticmethod
    @abstractmethod
    def build_net(net_cfg: dict) -> nn.Module: ...

    @staticmethod
    @abstractmethod
    def build_objective(obj_cfg: dict, device): ...

    @abstractmethod
    def sample_latents(self, labels: torch.Tensor, steps: int, cfg,
                       generator: torch.Generator | None, solver: str) -> torch.Tensor:
        """`cfg`: float o `guidance.GuidanceSpec` (escala + intervalo + CADS)."""

    # --------------------------------------------------------------- VAE
    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    @property
    def vae(self):
        if self._vae is None:
            from luadgen.models.vae import VAE

            lat = self.config.get("latent", {})
            self._vae = VAE(lat.get("vae", "stabilityai/sd-vae-ft-ema"),
                            scale=float(lat.get("scale", 0.18215)), device=self.device)
        return self._vae

    @vae.setter
    def vae(self, v):
        self._vae = v

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latente (normalizado si el entrenamiento lo normalizó) → uint8 (N,3,256,256) CPU."""
        lat = self.config.get("latent", {})
        if "shift" in lat and "std" in lat:
            sd = torch.tensor(lat["std"], device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
            mu = torch.tensor(lat["shift"], device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
            z = z * sd + mu
        return self.vae.decode(z, batch=self.decode_batch).cpu()

    def _autocast(self):
        if self.amp_dtype is None or self.device.type != "cuda":
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    # --------------------------------------------------------------- contrato
    # --------------------------------------------------------------- autoguidance
    def get_guide(self, tag: str) -> nn.Module:
        """Red guía `{ckpt_dir}/{tag}.safetensors` (misma arquitectura, menos entrenada), cacheada."""
        cache = self.__dict__.setdefault("_guides", {})  # fuera de los submódulos: no se guarda
        if tag not in cache:
            from safetensors.torch import load_file

            d = getattr(self, "ckpt_dir", None)
            if d is None:
                raise ValueError("autoguidance: el generador no se cargó con from_checkpoint (sin ckpt_dir)")
            f = Path(d) / f"{tag}.safetensors"
            if not f.exists():
                raise FileNotFoundError(f"autoguidance: no existe el guía {f}")
            g = self.build_net(self.config["net"])
            g.load_state_dict(load_file(str(f)), strict=True)
            g = g.to(self.device).eval().requires_grad_(False)
            if self.device.type == "cuda" and self.channels_last:
                g = g.to(memory_format=torch.channels_last)
            cache[tag] = g
        return cache[tag]

    @torch.no_grad()
    def generate_latents(self, labels: torch.Tensor, steps: int | None = None,
                         cfg: float | None = None, generator: torch.Generator | None = None,
                         solver: str | None = None, interval=None, cads=None,
                         guide: str | None = None) -> torch.Tensor:
        """`interval` = (σ_lo, σ_hi] para CFG limitado; `cads` = (s, τ1, τ2); `guide` = etiqueta del
        guía de autoguidance (p.ej. "guide_f0.125"; `cfg` pasa a ser su escala). Ver models/guidance.py.

        Tras la llamada, `self.last_guidance` guarda la especificación y las evaluaciones de red
        por imagen realmente hechas (NFE efectivo, menor que 2·NFE si hay intervalo).
        """
        from luadgen.models.guidance import GuidanceSpec

        steps = int(steps or self.steps)
        cfg = self.cfg_scale if cfg is None else float(cfg)
        solver = solver or self.solver
        labels = labels.to(self.device, torch.long)
        gnet = self.get_guide(guide) if guide else None
        outs = []
        self.net.eval()
        for i in range(0, labels.shape[0], self.max_batch):
            spec = GuidanceSpec.make(cfg, interval, cads, guide=gnet, guide_name=guide)  # NFE nuevo por lote
            with self._autocast():
                outs.append(self.sample_latents(labels[i:i + self.max_batch], steps, spec,
                                                generator, solver).float())
            self.last_guidance = spec
        return torch.cat(outs, 0)

    @torch.no_grad()
    def sample(self, labels: torch.LongTensor, steps: int | None = None, cfg: float = 1.0,
               generator: torch.Generator | None = None, solver: str | None = None,
               interval=None, cads=None, guide: str | None = None) -> torch.Tensor:
        z = self.generate_latents(labels, steps, cfg, generator, solver, interval, cads, guide)
        return self.decode(z)

    # --------------------------------------------------------------- checkpoints
    @classmethod
    def from_config(cls, config: dict, device="cpu") -> "LatentGenerator":
        net = cls.build_net(config["net"])
        return cls(net, config).to(device)

    @classmethod
    def from_checkpoint(cls, path: str, device, weights: str = "ema") -> "LatentGenerator":
        """`path` = directorio `{ckpt}/{name}` o ruta a `ema.safetensors`."""
        from safetensors.torch import load_file

        p = Path(path)
        d = p if p.is_dir() else p.parent
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        wfile = p if p.is_file() else d / f"{weights}.safetensors"
        gen = cls.from_config(config, "cpu")
        gen.net.load_state_dict(load_file(str(wfile)), strict=True)
        gen = gen.to(device).eval()
        gen.ckpt_dir, gen.weights_name = d, wfile.stem  # guías de autoguidance y trazabilidad
        if torch.device(device).type == "cuda" and getattr(cls, "channels_last", False):
            gen.net.to(memory_format=torch.channels_last)
        return gen


def save_net(net: nn.Module, path: str | Path) -> None:
    from safetensors.torch import save_file

    sd = {k: v.detach().contiguous().cpu() for k, v in net.state_dict().items()}
    save_file(sd, str(path))
