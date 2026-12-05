"""Generador FastGAN-lite condicional (config `fastgan_lite --cond=True` de Projected GAN).

Re-implementación limpia (ver atribución en `blocks.py`; Projected GAN, MIT). Estructura:
z (N, z_dim) → hiperesfera → InitLayer 4×4 → 6 UpBlocks (lite: 1 conv + BN condicional por
clase + GLU) hasta 256×256, con Skip-Layer Excitation 4→64, 8→128, 16→256, y conv 3×3 → RGB
(sin tanh, como el original; la salida se recorta a [-1, 1] al muestrear).
La clase entra por un embedding (num_classes → z_dim) que alimenta todos los CCBN.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from luadgen.models.gan.blocks import (InitLayer, SEBlock, UpBlockSmallCond, conv2d,
                                       normalize_second_moment)

NFC_MULTI = {2: 16, 4: 16, 8: 8, 16: 4, 32: 2, 64: 2, 128: 1, 256: 0.5}


class FastGANGenerator(nn.Module):
    def __init__(self, z_dim: int = 256, num_classes: int = 6, ngf: int = 128,
                 img_resolution: int = 256, img_channels: int = 3, **_):
        super().__init__()
        if img_resolution != 256:
            raise ValueError("solo se implementa 256×256")
        self.z_dim, self.num_classes, self.img_resolution = z_dim, num_classes, img_resolution
        nfc = {k: int(v * ngf) for k, v in NFC_MULTI.items()}
        self.init = InitLayer(z_dim, channel=nfc[2], sz=4)
        self.feat_8 = UpBlockSmallCond(nfc[4], nfc[8], z_dim)
        self.feat_16 = UpBlockSmallCond(nfc[8], nfc[16], z_dim)
        self.feat_32 = UpBlockSmallCond(nfc[16], nfc[32], z_dim)
        self.feat_64 = UpBlockSmallCond(nfc[32], nfc[64], z_dim)
        self.feat_128 = UpBlockSmallCond(nfc[64], nfc[128], z_dim)
        self.feat_256 = UpBlockSmallCond(nfc[128], nfc[256], z_dim)
        self.se_64 = SEBlock(nfc[4], nfc[64])
        self.se_128 = SEBlock(nfc[8], nfc[128])
        self.se_256 = SEBlock(nfc[16], nfc[256])
        self.to_big = conv2d(nfc[256], img_channels, 3, 1, 1, bias=True)
        self.embed = nn.Embedding(num_classes, z_dim)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c = self.embed(labels.long())
        z = normalize_second_moment(z)
        feat_4 = self.init(z)
        feat_8 = self.feat_8(feat_4, c)
        feat_16 = self.feat_16(feat_8, c)
        feat_32 = self.feat_32(feat_16, c)
        feat_64 = self.se_64(feat_4, self.feat_64(feat_32, c))
        feat_128 = self.se_128(feat_8, self.feat_128(feat_64, c))
        feat_256 = self.se_256(feat_16, self.feat_256(feat_128, c))
        return self.to_big(feat_256)
