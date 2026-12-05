"""Bloques de Projected GAN / FastGAN (re-implementación limpia, PyTorch puro, sin custom ops).

Atribución: arquitectura de
  - Projected GAN — Sauer, Chitta, Müller, Geiger, NeurIPS 2021 (arXiv:2111.01007),
    github.com/autonomousvision/projected-gan (licencia MIT, (c) 2021 Axel Sauer).
  - FastGAN — Liu, Zhu, Song, Elgammal, ICLR 2021 (arXiv:2101.04775): GLU, SLE (SEBlock), InitLayer.
  - Fusión de escalas (CSM) tomada de MiDaS (Ranftl et al., TPAMI 2020; MIT).
Este fichero se ha escrito a partir de la descripción de esas arquitecturas; no copia código
de terceros ni ejecuta nada descargado.

Diferencia deliberada respecto al original: la normalización espectral se calcula SIEMPRE en
fp32 aunque el forward vaya bajo autocast bf16 (la iteración de potencia en bf16 mete ~0.4 % de
ruido en sigma).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import _SpectralNorm


# ============================================================================ spectral norm fp32
class _SpectralNormFP32(_SpectralNorm):
    """`_SpectralNorm` de torch con la iteración de potencia y sigma fuera de autocast."""

    def forward(self, weight: torch.Tensor) -> torch.Tensor:  # noqa: D401
        with torch.autocast(device_type=weight.device.type, enabled=False):
            return super().forward(weight.float())


def spectral_norm(module: nn.Module, n_power_iterations: int = 1, eps: float = 1e-12) -> nn.Module:
    dim = 1 if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)) else 0
    parametrize.register_parametrization(
        module, "weight", _SpectralNormFP32(module.weight, n_power_iterations, dim, eps))
    return module


def fuse_spectral_norm(model: nn.Module) -> nn.Module:
    """Hornea W/sigma en un peso normal (inferencia: elimina el coste de la parametrización).

    Debe llamarse en modo eval (sin iteración de potencia). Irreversible para ese objeto.
    """
    model.eval()
    for m in list(model.modules()):
        if parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
    return model


def conv2d(*a, **k) -> nn.Module:
    return spectral_norm(nn.Conv2d(*a, **k))


def conv_transpose2d(*a, **k) -> nn.Module:
    return spectral_norm(nn.ConvTranspose2d(*a, **k))


def linear(*a, **k) -> nn.Module:
    return spectral_norm(nn.Linear(*a, **k))


# ============================================================================ generador
class GLU(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * torch.sigmoid(b)


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


def normalize_second_moment(x: torch.Tensor, dim: int = 1, eps: float = 1e-8) -> torch.Tensor:
    """Proyecta z a la hiperesfera de radio sqrt(dim) (PGGAN)."""
    return x * (x.square().mean(dim=dim, keepdim=True) + eps).rsqrt()


class InitLayer(nn.Module):
    """z (N, nz) → (N, channel, 4, 4) con ConvTranspose 4×4 + BN + GLU."""

    def __init__(self, nz: int, channel: int, sz: int = 4):
        super().__init__()
        self.init = nn.Sequential(conv_transpose2d(nz, channel * 2, sz, 1, 0, bias=False),
                                  nn.BatchNorm2d(channel * 2), GLU())

    def forward(self, z):
        return self.init(z.view(z.shape[0], -1, 1, 1))


class CCBN(nn.Module):
    """BatchNorm condicional (BigGAN): gain/bias por clase a partir de un embedding."""

    def __init__(self, num_features: int, cond_dim: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.gain = linear(cond_dim, num_features)
        self.bias = linear(cond_dim, num_features)
        self.eps, self.momentum = eps, momentum
        self.register_buffer("stored_mean", torch.zeros(num_features))
        self.register_buffer("stored_var", torch.ones(num_features))

    def forward(self, x, c):
        gain = (1 + self.gain(c)).view(c.shape[0], -1, 1, 1)
        bias = self.bias(c).view(c.shape[0], -1, 1, 1)
        out = F.batch_norm(x, self.stored_mean, self.stored_var, None, None, self.training,
                           self.momentum, self.eps)
        return out * gain + bias


class UpBlockSmallCond(nn.Module):
    """FastGAN-lite: upsample nearest ×2 → conv3×3 (SN) → CCBN(clase) → GLU."""

    def __init__(self, in_planes: int, out_planes: int, cond_dim: int):
        super().__init__()
        self.conv = conv2d(in_planes, out_planes * 2, 3, 1, 1, bias=False)
        self.bn = CCBN(out_planes * 2, cond_dim)
        self.act = GLU()

    def forward(self, x, c):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.act(self.bn(self.conv(x), c))


class SEBlock(nn.Module):
    """Skip-Layer Excitation (FastGAN): modula canales de un mapa grande con uno pequeño."""

    def __init__(self, ch_in: int, ch_out: int):
        super().__init__()
        self.main = nn.Sequential(nn.AdaptiveAvgPool2d(4),
                                  conv2d(ch_in, ch_out, 4, 1, 0, bias=False), Swish(),
                                  conv2d(ch_out, ch_out, 1, 1, 0, bias=False), nn.Sigmoid())

    def forward(self, feat_small, feat_big):
        return feat_big * self.main(feat_small)


# ============================================================================ discriminador
class SeparableConv2d(nn.Module):
    def __init__(self, cin: int, cout: int, kernel_size: int = 3, bias: bool = False):
        super().__init__()
        self.depthwise = conv2d(cin, cin, kernel_size, padding=kernel_size // 2, groups=cin, bias=bias)
        self.pointwise = conv2d(cin, cout, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class DownBlock(nn.Module):
    """÷2 espacial. separable=True (config fastgan_lite): depthwise+pointwise 3×3 y AvgPool."""

    def __init__(self, cin: int, cout: int, separable: bool = False):
        super().__init__()
        if separable:
            self.main = nn.Sequential(SeparableConv2d(cin, cout, 3), nn.BatchNorm2d(cout),
                                      nn.LeakyReLU(0.2), nn.AvgPool2d(2, 2))
        else:
            self.main = nn.Sequential(conv2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout),
                                      nn.LeakyReLU(0.2))

    def forward(self, x):
        return self.main(x)


class FeatureFusionBlock(nn.Module):
    """CSM (MiDaS): suma con la escala inferior, upsample bilineal ×2 y conv 1×1."""

    def __init__(self, features: int, expand: bool = False):
        super().__init__()
        out = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out, 1, 1, 0, bias=True)

    def forward(self, *xs):
        y = xs[0] if len(xs) == 1 else xs[0] + xs[1]
        y = F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=True)
        return self.out_conv(y)
