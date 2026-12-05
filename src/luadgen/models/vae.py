"""Wrapper del VAE congelado de Stable Diffusion (stabilityai/sd-vae-ft-ema).

- 256×256×3 ↔ 4×32×32 (factor 8), latentes multiplicados por `scale` (0.18215).
- Pesos en bf16 (bf16 evita los overflow conocidos del VAE de SD en fp16), channels_last.
- Encode/decode por trozos para caber holgadamente en 8 GB.
- Codificación con la MEDIA del posterior (determinista; la std del posterior del VAE de
  SD es ~1e-2–1e-3 tras escalar, despreciable frente a la escala de los datos).
"""
from __future__ import annotations

import os

import torch

DEFAULT_HF_CACHE = "C:/Users/niaib/luad_work/cache/hf"


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    """Transformación diedral D4 nº k ∈ [0,8) sobre los dos últimos ejes de un NCHW.

    Orden del contrato: k = rot·2 + flip, con rot ∈ 0..3 (rot90 antihorario, rot veces)
    y flip ∈ {0,1} (volteo horizontal aplicado DESPUÉS de la rotación).
    """
    rot, flip = divmod(int(k), 2)
    y = torch.rot90(x, rot, dims=(-2, -1)) if rot else x
    return torch.flip(y, dims=(-1,)) if flip else y


def dihedral_inverse(x: torch.Tensor, k: int) -> torch.Tensor:
    rot, flip = divmod(int(k), 2)
    y = torch.flip(x, dims=(-1,)) if flip else x
    return torch.rot90(y, -rot, dims=(-2, -1)) if rot else y


class VAE:
    def __init__(self, name: str = "stabilityai/sd-vae-ft-ema", scale: float = 0.18215,
                 device="cuda", dtype: torch.dtype = torch.bfloat16, cache_dir: str | None = None):
        from diffusers import AutoencoderKL

        cache_dir = cache_dir or os.environ.get("LUADGEN_HF_CACHE", DEFAULT_HF_CACHE)
        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == "cuda" else torch.float32
        self.scale = scale
        self.model = AutoencoderKL.from_pretrained(name, torch_dtype=self.dtype,
                                                   cache_dir=cache_dir, use_safetensors=True)
        self.model.requires_grad_(False).eval().to(self.device)
        if self.device.type == "cuda":
            self.model.to(memory_format=torch.channels_last)

    @staticmethod
    def to_input(x: torch.Tensor) -> torch.Tensor:
        """uint8 NHWC/NCHW o float [-1,1] NCHW → float NCHW [-1,1]."""
        if x.dtype == torch.uint8:
            if x.shape[-1] == 3 and x.shape[1] != 3:
                x = x.permute(0, 3, 1, 2)
            x = x.float().div_(127.5).sub_(1.0)
        return x

    @torch.no_grad()
    def encode(self, x: torch.Tensor, batch: int = 32, sample: bool = False,
               generator: torch.Generator | None = None) -> torch.Tensor:
        """Imágenes → latentes escalados float32 (N,4,32,32) en self.device."""
        out = []
        for i in range(0, x.shape[0], batch):
            xb = self.to_input(x[i:i + batch].to(self.device, non_blocking=True))
            xb = xb.to(self.dtype).contiguous(memory_format=torch.channels_last)
            dist = self.model.encode(xb).latent_dist
            z = dist.sample(generator) if sample else dist.mean
            out.append(z.float() * self.scale)
        return torch.cat(out, 0)

    @torch.no_grad()
    def decode(self, z: torch.Tensor, batch: int = 16) -> torch.Tensor:
        """Latentes escalados → uint8 (N,3,H,W) en self.device."""
        out = []
        for i in range(0, z.shape[0], batch):
            zb = (z[i:i + batch].to(self.device) / self.scale).to(self.dtype)
            img = self.model.decode(zb.contiguous(memory_format=torch.channels_last)).sample
            out.append(img.float().clamp_(-1, 1).add_(1).mul_(127.5).round_().to(torch.uint8))
        return torch.cat(out, 0)
