"""Discriminador proyectado multi-escala y condicional (Projected GAN, Sauer et al. 2021; MIT).

D(x, y) = concat_k  D_k( P_k( DiffAugment(x) ), y )   con P = FRandomProj congelada y 4 mini-D
(uno por escala de features), cada uno con salida 5×5 "patch logits" condicionados por
proyección (Miyato & Koyama 2018): logit = <cls(h), embed(y)> / sqrt(cmap_dim).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from luadgen.models.gan.blocks import DownBlock, conv2d
from luadgen.models.gan.diffaug import diff_augment
from luadgen.models.gan.projector import FRandomProj

CHANNEL_DICT = {4: 512, 8: 512, 16: 256, 32: 128, 64: 64, 128: 64, 256: 32}


class SingleDiscCond(nn.Module):
    def __init__(self, nc: int, start_sz: int, end_sz: int = 8, separable: bool = True,
                 num_classes: int = 6, cmap_dim: int = 64, embedding_dim: int = 128):
        super().__init__()
        nfc = dict(CHANNEL_DICT)
        nfc[start_sz] = nc
        layers, sz = [], start_sz
        while sz > end_sz:
            layers.append(DownBlock(nfc[sz], nfc[sz // 2], separable=separable))
            sz //= 2
        self.main = nn.Sequential(*layers)
        self.cmap_dim = cmap_dim
        self.cls = conv2d(nfc[end_sz], cmap_dim, 4, 1, 0, bias=False)
        self.embed = nn.Embedding(num_classes, embedding_dim)
        self.embed_proj = nn.Sequential(nn.Linear(embedding_dim, cmap_dim), nn.LeakyReLU(0.2))

    def forward(self, x, labels):
        out = self.cls(self.main(x))                                     # (N, cmap, 5, 5)
        cmap = self.embed_proj(self.embed(labels.long()))[:, :, None, None]
        return (out * cmap).sum(dim=1, keepdim=True) * (1.0 / math.sqrt(self.cmap_dim))


class MultiScaleD(nn.Module):
    def __init__(self, channels, resolutions, num_discs: int = 4, separable: bool = True,
                 num_classes: int = 6, cmap_dim: int = 64, embedding_dim: int = 128):
        super().__init__()
        self.mini_discs = nn.ModuleDict({
            str(i): SingleDiscCond(c, r, 8, separable, num_classes, cmap_dim, embedding_dim)
            for i, (c, r) in enumerate(zip(channels[:num_discs], resolutions[:num_discs]))})

    def forward(self, features: dict, labels) -> torch.Tensor:
        return torch.cat([d(features[k], labels).flatten(1) for k, d in self.mini_discs.items()], 1)


class ProjectedDiscriminator(nn.Module):
    """`features(x)` (congelado, sin grad de parámetros) y `heads(feats, y)` (entrenable) separados
    para poder extraer features de reales+falsos en una sola pasada y sin grafo en el paso de D."""

    def __init__(self, num_classes: int = 6, cout: int = 64, expand: bool = True,
                 num_discs: int = 4, separable: bool = True, cmap_dim: int = 64,
                 embedding_dim: int = 128, diffaug: str = "color,translation,cutout",
                 translation_ratio: float = 0.125, cutout_ratio: float = 0.2,
                 pretrained: bool = True, weights_dir: str | None = None, **_):
        super().__init__()
        self.diffaug = diffaug
        self.translation_ratio, self.cutout_ratio = translation_ratio, cutout_ratio
        self.feature_network = FRandomProj(cout=cout, expand=expand, pretrained=pretrained,
                                           weights_dir=weights_dir)
        self.discriminator = MultiScaleD(self.feature_network.CHANNELS,
                                         self.feature_network.RESOLUTIONS, num_discs, separable,
                                         num_classes, cmap_dim, embedding_dim)

    def trainable_parameters(self):
        return self.discriminator.parameters()

    def features(self, x: torch.Tensor) -> dict:
        if self.diffaug:
            x = diff_augment(x, self.diffaug, self.translation_ratio, self.cutout_ratio)
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        return self.feature_network(x)

    def heads(self, feats: dict, labels) -> torch.Tensor:
        return self.discriminator(feats, labels)

    def forward(self, x, labels):
        return self.heads(self.features(x), labels)
