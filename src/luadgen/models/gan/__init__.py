"""GAN condicional de 1 paso: Projected GAN (FastGAN-lite G + D proyectado EfficientNet-lite0).

Re-implementación limpia en PyTorch puro (sin custom ops CUDA, sin pickle) de
Projected GAN — Sauer et al., NeurIPS 2021, github.com/autonomousvision/projected-gan (MIT),
con DiffAugment (Zhao et al. 2020, BSD-2-Clause) y la arquitectura FastGAN (Liu et al. 2021).
Registro: `luadgen.models._REGISTRY["gan"] = ("luadgen.models.gan", "GANGenerator")`.
"""
from luadgen.models.gan.generator import GANGenerator, sample_z

__all__ = ["GANGenerator", "sample_z"]
