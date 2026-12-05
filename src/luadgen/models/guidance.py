"""Guía en inferencia para los generadores latentes (sin reentrenar).

* CFG clásico:  out = u + w·(c − u)  (Ho & Salimans 2022), ver `base.cfg_forward`.
* CFG en intervalo limitado (Kynkäänniemi et al., NeurIPS 2024, arXiv 2404.07724): la guía solo
  se aplica si el nivel de ruido σ ∈ (σ_lo, σ_hi]; fuera del intervalo se hace UNA sola pasada
  condicional (w = 1) → además ahorra evaluaciones de red.
  σ se expresa en unidades del latente normalizado (std ≈ 1 por canal):
    DDPM (VP):          σ = sqrt((1 − ᾱ_t) / ᾱ_t)
    Flow (x_t=(1−t)x0+tε): σ = t / (1 − t)
* CADS, condition-annealed sampling (Sadat et al., ICLR 2024, arXiv 2310.17347): ruido gaussiano
  decreciente sobre el EMBEDDING de clase,
      ŷ = sqrt(γ(τ))·y + s·sqrt(1 − γ(τ))·n,   γ = 1 si τ ≤ τ1, 0 si τ ≥ τ2, lineal entre medias,
  con τ ∈ [0,1] el tiempo normalizado (1 = ruido puro). Después se re-escala ŷ a la media/std de
  y (por muestra) y se mezcla con ψ (ψ = 1 recomendado). Solo se perturban las filas
  condicionales; las del token nulo (pasada incondicional de CFG) quedan intactas.
* Autoguidance (Karras et al., NeurIPS 2024, arXiv 2406.02507): out = g + w·(c − g), con c = D(x|y) el
  modelo principal y g = D₀(x|y) un guía CONDICIONAL "peor" (aquí: la misma red menos entrenada, EMA
  corta, guardada durante el entrenamiento v2 como guide_f*.safetensors). Sustituye a la pasada
  incondicional de CFG (no se combinan); 2 evaluaciones de red por paso guiado. El intervalo de σ se
  respeta si se da (el paper lo desaconseja, la rejilla no lo usa).

Todo es determinista dado el `torch.Generator` del muestreo.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from luadgen.models.base import cfg_forward, randn


@dataclass
class GuidanceSpec:
    scale: float = 1.0
    interval: tuple[float, float] | None = None          # (σ_lo, σ_hi]
    cads: tuple[float, float, float] | None = None       # (s, τ1, τ2)
    cads_psi: float = 1.0
    guide: nn.Module | None = field(default=None, repr=False)  # autoguidance: red guía condicional
    guide_name: str | None = None
    net_evals: int = field(default=0, repr=False)        # evaluaciones de red POR IMAGEN acumuladas
    steps_guided: int = field(default=0, repr=False)

    @classmethod
    def make(cls, cfg, interval=None, cads=None, guide=None, guide_name=None) -> "GuidanceSpec":
        if isinstance(cfg, GuidanceSpec):
            return cfg
        if guide is not None and cads:
            raise ValueError("autoguidance y CADS no se combinan en este protocolo")
        iv = tuple(float(v) for v in interval) if interval else None
        if iv is not None and not (0 <= iv[0] < iv[1]):
            raise ValueError(f"intervalo de guía inválido: {iv}")
        cd = tuple(float(v) for v in cads) if cads else None
        if cd is not None:
            if len(cd) == 1:
                cd = (cd[0], 0.6, 0.9)  # τ por defecto del paper
            if not (cd[0] >= 0 and 0 <= cd[1] < cd[2] <= 1):
                raise ValueError(f"parámetros CADS inválidos (s, τ1, τ2): {cd}")
        return cls(scale=float(1.0 if cfg is None else cfg), interval=iv, cads=cd, guide=guide,
                   guide_name=guide_name)

    def scale_at(self, sigma: float) -> float:
        if self.scale == 1.0 or self.interval is None:
            return self.scale
        lo, hi = self.interval
        return self.scale if lo < sigma <= hi else 1.0

    def describe(self) -> dict:
        return {"cfg": self.scale, "cfg_interval": list(self.interval) if self.interval else None,
                "cads": list(self.cads) if self.cads else None, "cads_psi": self.cads_psi,
                "autoguide": self.guide_name}


def cads_gamma(tau: float, tau1: float, tau2: float) -> float:
    if tau <= tau1:
        return 1.0
    if tau >= tau2:
        return 0.0
    return (tau2 - tau) / (tau2 - tau1)


def class_embedding_module(net: nn.Module) -> nn.Module:
    """Embedding de clase de nuestras redes (UNetDenoiser → diffusers class_embedding; DiT → y_embedder)."""
    for path in ("unet.class_embedding", "y_embedder", "_orig_mod.unet.class_embedding", "_orig_mod.y_embedder"):
        m = net
        try:
            for p in path.split("."):
                m = getattr(m, p)
        except AttributeError:
            continue
        if isinstance(m, nn.Module):
            return m
    raise AttributeError(f"no encuentro el embedding de clase en {type(net).__name__}")


@contextlib.contextmanager
def cads_context(net: nn.Module, null_id: int, gamma: float, s: float, psi: float,
                 generator: torch.Generator | None):
    """Hook temporal sobre el embedding de clase que aplica CADS a las filas no nulas."""
    if gamma >= 1.0:
        yield
        return
    emb = class_embedding_module(net)

    def hook(_m, inputs, out):
        labels = inputs[0]
        y = out.float()
        n = randn(y.shape, generator, y.device)
        yh = math.sqrt(gamma) * y + s * math.sqrt(1.0 - gamma) * n
        if psi > 0:
            mu, sd = y.mean(-1, keepdim=True), y.std(-1, keepdim=True)
            mh, sh = yh.mean(-1, keepdim=True), yh.std(-1, keepdim=True).clamp_min(1e-6)
            yh = psi * ((yh - mh) / sh * sd + mu) + (1 - psi) * yh
        keep = (labels == null_id).view(-1, *([1] * (y.dim() - 1)))
        return torch.where(keep, y, yh).to(out.dtype)

    h = emb.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def guided_forward(net: nn.Module, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor,
                   spec: GuidanceSpec, null_id: int, sigma: float, tau: float,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Una evaluación guiada en el paso con nivel de ruido `sigma` y tiempo normalizado `tau`."""
    w = spec.scale_at(sigma)
    spec.net_evals += 1 if w == 1.0 else 2
    spec.steps_guided += int(w != 1.0)
    if spec.guide is not None:
        c = net(x, t, y)
        if w == 1.0:
            return c
        g = spec.guide(x, t, y)
        return g + w * (c - g)
    if spec.cads is None:
        return cfg_forward(net, x, t, y, w, null_id)
    s, t1, t2 = spec.cads
    with cads_context(net, null_id, cads_gamma(tau, t1, t2), s, spec.cads_psi, generator):
        return cfg_forward(net, x, t, y, w, null_id)
