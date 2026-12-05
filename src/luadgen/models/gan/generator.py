"""`GANGenerator`: envoltorio del G FastGAN-lite que cumple `luadgen.models.base.Generator`.

Muestreo en 1 paso: `steps` y `cfg` se ignoran (no hay guidance). Truncamiento opcional estilo
BigGAN (z ~ N(0,1) truncada a |z| ≤ τ; τ=None/0 → sin truncar). Como FastGAN proyecta z a la
hiperesfera, esto equivale a sesgar la dirección de z, no su norma (precisión ↑ / recall ↓).

Checkpoints: `{ckpt}/{name}/ema.safetensors` (G-EMA, incl. buffers de BN y u/v de spectral norm)
+ `config.json` (`kind: "gan"`). Sin pickle.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn

from luadgen.models.base import Generator
from luadgen.models.gan.blocks import fuse_spectral_norm
from luadgen.models.gan.networks_fastgan import FastGANGenerator
from luadgen.utils.common import CLASSES


def sample_z(n: int, z_dim: int, generator: torch.Generator | None, device,
             truncation: float | None = None) -> torch.Tensor:
    """Ruido reproducible (se genera en el device del `generator`). τ>0 → normal truncada."""
    gdev = generator.device if generator is not None else torch.device(device)
    if truncation:
        lo = 0.5 * (1 + math.erf(-truncation / math.sqrt(2)))
        u = torch.rand(n, z_dim, generator=generator, device=gdev) * (1 - 2 * lo) + lo
        z = math.sqrt(2) * torch.erfinv(2 * u - 1)
    else:
        z = torch.randn(n, z_dim, generator=generator, device=gdev)
    return z.to(device)


class GANGenerator(Generator):
    kind = "gan"

    def __init__(self, net: nn.Module, config: dict):
        super().__init__()
        self.net = net
        self.config = config
        self.name = config.get("name", "gan")
        self.classes = config.get("classes", CLASSES)
        self.num_classes = int(config.get("num_classes", len(self.classes)))
        self.z_dim = int(config["net"].get("z_dim", 256))
        smp = config.get("sampler", {})
        self.truncation = smp.get("truncation") or None
        self.max_batch = int(smp.get("batch", 64))
        self.amp_dtype: torch.dtype | None = torch.bfloat16  # None → fp32 (TF32)
        self.steps, self.solver, self.cfg_scale = 1, None, 1.0  # para scripts/sample.py
        self.fused = False

    # ------------------------------------------------------------------ construcción
    @staticmethod
    def build_net(net_cfg: dict) -> FastGANGenerator:
        cfg = dict(net_cfg)
        typ = cfg.pop("type", "fastgan_lite")
        if typ != "fastgan_lite":
            raise ValueError(f"tipo de G no soportado: {typ}")
        return FastGANGenerator(**cfg)

    @classmethod
    def from_config(cls, config: dict, device="cpu") -> "GANGenerator":
        net_cfg = dict(config["net"])
        net_cfg.setdefault("num_classes", int(config.get("num_classes", len(CLASSES))))
        return cls(cls.build_net(net_cfg), config).to(device)

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    def fuse(self) -> "GANGenerator":
        """Hornea spectral norm en pesos planos (solo inferencia; ~gratis y algo más rápido)."""
        if not self.fused:
            fuse_spectral_norm(self.net)
            self.fused = True
        return self

    # ------------------------------------------------------------------ muestreo
    def _autocast(self):
        if self.amp_dtype is None or self.device.type != "cuda":
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    @torch.no_grad()
    def generate(self, labels: torch.Tensor, generator: torch.Generator | None = None,
                 truncation: float | None = None, z: torch.Tensor | None = None) -> torch.Tensor:
        """Imágenes float en [-1, 1] (N,3,256,256) en el device del modelo."""
        self.net.eval()
        dev = self.device
        labels = labels.to(dev, torch.long)
        trunc = self.truncation if truncation is None else (truncation or None)
        outs = []
        for i in range(0, labels.shape[0], self.max_batch):
            y = labels[i:i + self.max_batch]
            zz = (z[i:i + self.max_batch].to(dev) if z is not None
                  else sample_z(y.shape[0], self.z_dim, generator, dev, trunc))
            with self._autocast():
                outs.append(self.net(zz, y).float().clamp_(-1, 1))
        return torch.cat(outs, 0)

    @staticmethod
    def to_uint8(x: torch.Tensor) -> torch.Tensor:
        return ((x + 1) * 127.5).round_().clamp_(0, 255).to(torch.uint8).contiguous()

    @torch.no_grad()
    def sample(self, labels: torch.LongTensor, steps: int | None = None, cfg: float = 1.0,
               generator: torch.Generator | None = None, truncation: float | None = None,
               **_ignored) -> torch.Tensor:
        """Contrato: uint8 (N,3,256,256) en CPU. `steps`, `cfg` (y `solver`) se ignoran."""
        return self.to_uint8(self.generate(labels, generator, truncation)).cpu()

    # ------------------------------------------------------------------ checkpoints
    @classmethod
    def from_checkpoint(cls, path: str, device, weights: str = "ema",
                        fuse: bool = True) -> "GANGenerator":
        """`path` = directorio `{ckpt}/{name}` o ruta a un `.safetensors` del mismo dir."""
        from safetensors.torch import load_file

        p = Path(path)
        d = p if p.is_dir() else p.parent
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        wfile = p if p.is_file() else d / f"{weights}.safetensors"
        gen = cls.from_config(config, "cpu")
        gen.net.load_state_dict(load_file(str(wfile)), strict=True)
        gen = gen.to(device).eval()
        if fuse:
            gen.fuse()
        if torch.device(device).type == "cuda":
            gen.net.to(memory_format=torch.channels_last)
        return gen
