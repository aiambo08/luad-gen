"""DiffAugment (Zhao, Liu, Lin, Zhu, Han — NeurIPS 2020, arXiv:2006.10738; código original
github.com/mit-han-lab/data-efficient-gans, BSD-2-Clause). Re-implementación vectorizada con la
misma semántica: color (brillo ±0.5, saturación ×[0,2], contraste ×[0.5,1.5]), traslación entera
con relleno a cero (±ratio·tamaño) y cutout (cuadrado a cero de ratio·tamaño).

Se aplica por igual a reales y falsos dentro del D (diferenciable respecto a la imagen), así que
no se filtra al generador. Projected GAN usa policy='color,translation,cutout'.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def rand_brightness(x):
    return x + (torch.rand(x.shape[0], 1, 1, 1, dtype=x.dtype, device=x.device) - 0.5)


def rand_saturation(x):
    m = x.mean(dim=1, keepdim=True)
    return (x - m) * (torch.rand(x.shape[0], 1, 1, 1, dtype=x.dtype, device=x.device) * 2) + m


def rand_contrast(x):
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return (x - m) * (torch.rand(x.shape[0], 1, 1, 1, dtype=x.dtype, device=x.device) + 0.5) + m


def rand_translation(x, ratio: float = 0.125):
    b, c, h, w = x.shape
    sh, sw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    ty = torch.randint(-sh, sh + 1, (b, 1), device=x.device)
    tx = torch.randint(-sw, sw + 1, (b, 1), device=x.device)
    xp = F.pad(x, [sw, sw, sh, sh])  # ceros fuera
    rows = (torch.arange(h, device=x.device)[None] + sh - ty)  # (b,h): out[i] = in[i - ty]
    cols = (torch.arange(w, device=x.device)[None] + sw - tx)
    xp = xp.gather(2, rows[:, None, :, None].expand(b, c, h, w + 2 * sw))
    return xp.gather(3, cols[:, None, None, :].expand(b, c, h, w))


def rand_cutout(x, ratio: float = 0.2):
    b, _, h, w = x.shape
    ch, cw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    oy = torch.randint(0, h + (1 - ch % 2), (b, 1, 1), device=x.device) - ch // 2
    ox = torch.randint(0, w + (1 - cw % 2), (b, 1, 1), device=x.device) - cw // 2
    yy = torch.arange(h, device=x.device)[None, :, None]
    xx = torch.arange(w, device=x.device)[None, None, :]
    inside = (yy >= oy) & (yy < oy + ch) & (xx >= ox) & (xx < ox + cw)
    return x * (~inside).unsqueeze(1).to(x.dtype)


AUGMENT_FNS = {"color": [rand_brightness, rand_saturation, rand_contrast],
               "translation": [rand_translation], "cutout": [rand_cutout]}


def diff_augment(x: torch.Tensor, policy: str = "color,translation,cutout",
                 translation_ratio: float = 0.125, cutout_ratio: float = 0.2) -> torch.Tensor:
    if not policy:
        return x
    for p in policy.split(","):
        p = p.strip()
        for f in AUGMENT_FNS[p]:
            if f is rand_translation:
                x = f(x, translation_ratio)
            elif f is rand_cutout:
                x = f(x, cutout_ratio)
            else:
                x = f(x)
    return x.contiguous()
