"""Red de features proyectada (Projected GAN, Sauer et al. 2021; MIT): EfficientNet-lite0 de
ImageNet CONGELADA + proyecciones aleatorias fijas CCM (conv 1×1 por escala) y CSM (fusión
top-down estilo MiDaS). Nada de esta red se entrena.

Carga segura de pesos: se construye el modelo timm con `pretrained=False` y se cargan los pesos
`timm/tf_efficientnet_lite0.in1k` (Apache-2.0) explícitamente desde `model.safetensors` del Hub
(nunca pickle). Caché en `{work}/weights/timm` (fuera de OneDrive). Si el fichero ya está en
caché no hay acceso a red.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from luadgen.models.gan.blocks import FeatureFusionBlock

HF_REPO = "timm/tf_efficientnet_lite0.in1k"
DEFAULT_WEIGHTS_DIR = "C:/Users/niaib/luad_work/weights/timm"


def load_efficientnet_lite0(pretrained: bool = True, cache_dir: str | None = None) -> nn.Module:
    import timm

    model = timm.create_model("tf_efficientnet_lite0", pretrained=False)
    if pretrained:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        cache_dir = cache_dir or os.environ.get("LUADGEN_TIMM_CACHE", DEFAULT_WEIGHTS_DIR)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(HF_REPO, "model.safetensors", cache_dir=cache_dir)
        sd = load_file(path)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # solo se toleran diferencias en el clasificador (no se usa)
        bad = [k for k in list(missing) + list(unexpected) if not k.startswith("classifier")]
        if bad:
            raise RuntimeError(f"pesos EfficientNet-lite0 incompatibles: {bad[:5]}")
    # tf_efficientnet_lite0: mean = std = 0.5 → la entrada en [-1, 1] ya está normalizada
    cfg = getattr(model, "pretrained_cfg", {}) or {}
    assert tuple(cfg.get("mean", (0.5,) * 3)) == (0.5, 0.5, 0.5), cfg.get("mean")
    assert tuple(cfg.get("std", (0.5,) * 3)) == (0.5, 0.5, 0.5), cfg.get("std")
    return model


class FRandomProj(nn.Module):
    """x ∈ [-1,1] (N,3,256,256) → 4 mapas {'0':(64,128²), '1':(64,64²), '2':(128,32²), '3':(256,16²)}."""

    def __init__(self, cout: int = 64, expand: bool = True, pretrained: bool = True,
                 weights_dir: str | None = None, **_):
        super().__init__()
        m = load_efficientnet_lite0(pretrained, weights_dir)
        # timm 1.x: bn1 = BatchNormAct2d (incluye la ReLU6)
        self.layer0 = nn.Sequential(m.conv_stem, m.bn1, *m.blocks[0:2])   # /4
        self.layer1 = nn.Sequential(*m.blocks[2:3])                        # /8
        self.layer2 = nn.Sequential(*m.blocks[3:5])                        # /16
        self.layer3 = nn.Sequential(*m.blocks[5:9])                        # /32
        with torch.no_grad():
            t = torch.zeros(1, 3, 224, 224)
            chans = []
            for layer in (self.layer0, self.layer1, self.layer2, self.layer3):
                layer.eval()
                t = layer(t)
                chans.append(t.shape[1])
        outc = [cout, cout * 2, cout * 4, cout * 8] if expand else [cout] * 4
        self.ccm = nn.ModuleList(nn.Conv2d(ci, co, 1, 1, 0, bias=True) for ci, co in zip(chans, outc))
        self.csm3 = FeatureFusionBlock(outc[3], expand=expand)
        self.csm2 = FeatureFusionBlock(outc[2], expand=expand)
        self.csm1 = FeatureFusionBlock(outc[1], expand=expand)
        self.csm0 = FeatureFusionBlock(outc[0], expand=False)
        self.CHANNELS = [cout, cout, cout * 2, cout * 4] if expand else [cout] * 4
        self.RESOLUTIONS = [128, 64, 32, 16]  # im_res fijado a 256 (como el original), ×2 por CSM
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # siempre en eval (BN congeladas)
        return super().train(False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        o0 = self.layer0(x)
        o1 = self.layer1(o0)
        o2 = self.layer2(o1)
        o3 = self.layer3(o2)
        c0, c1, c2, c3 = (proj(o) for proj, o in zip(self.ccm, (o0, o1, o2, o3)))
        s3 = self.csm3(c3)
        s2 = self.csm2(s3, c2)
        s1 = self.csm1(s2, c1)
        s0 = self.csm0(s1, c0)
        return {"0": s0, "1": s1, "2": s2, "3": s3}
