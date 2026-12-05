"""DiT (Peebles & Xie 2023) implementado desde cero, entrenado con Flow Matching (SiT-style).

- Patchify conv p×p (p=2) → 256 tokens para latentes 32×32.
- Bloques adaLN-Zero: la modulación (shift, scale, gate) se regresa del embedding c = t + y;
  la capa de modulación se inicializa a CERO → gates = 0 → cada bloque es la identidad
  al inicio, y la capa final también se inicializa a cero (salida 0).
- Embedding posicional 2D sin-cos fijo (por defecto) o aprendido (inicializado a sin-cos).
- Embedding de clase con token nulo (índice = num_classes) para CFG.
- Atención con `F.scaled_dot_product_attention` (flash / mem-efficient en sm_89).
- Gradient checkpointing opcional por bloque (para batch grande en 8 GB).

Opciones v2 (LightningDiT, Yao et al. 2025, arXiv 2501.01423; REPA, Yu et al. 2025, arXiv 2410.06940),
todas desactivadas por defecto → los checkpoints v1 cargan idénticos:
- ``norm="rmsnorm"``: RMSNorm (sin afín) en lugar de LayerNorm en los bloques adaLN.
- ``mlp="swiglu"``: SwiGLU con oculto 2/3·mlp_ratio·dim (mismos parámetros que el MLP GELU).
- ``rope=True``: RoPE 2D axial sobre q/k (mitad del head_dim para filas, mitad para columnas);
  con ``pos_emb="none"`` sustituye al embedding absoluto.
- ``qk_norm=True``: RMSNorm (afín) por cabeza sobre q y k.
- ``repa_depth=k`` + ``repa_dim``: proyector MLP (dim→projector_dim→projector_dim→repa_dim, SiLU) sobre
  la salida del bloque k; ``forward(..., return_repa=True)`` devuelve también esa proyección (B,N,repa_dim).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from luadgen.models.base import LatentGenerator
from luadgen.models.flow_matching import FlowObjective, sample_flow

DIT_CONFIGS = {
    "DiT-XS/2": dict(hidden_size=192, depth=4, num_heads=3, patch_size=2),   # solo tests
    "DiT-S/2": dict(hidden_size=384, depth=12, num_heads=6, patch_size=2),
    "DiT-B/2": dict(hidden_size=768, depth=12, num_heads=12, patch_size=2),
    "DiT-B/4": dict(hidden_size=768, depth=12, num_heads=12, patch_size=4),
}


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device,
                                                            dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def sincos_pos_embed_2d(dim: int, grid: int) -> np.ndarray:
    """(grid², dim) como en MAE/DiT."""
    gh, gw = np.meshgrid(np.arange(grid, dtype=np.float64), np.arange(grid, dtype=np.float64),
                         indexing="xy")

    def emb1d(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    return np.concatenate([emb1d(dim // 2, gw), emb1d(dim // 2, gh)], axis=1).astype(np.float32)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 256, time_scale: float = 1000.0):
        super().__init__()
        self.freq_dim, self.time_scale = freq_dim, time_scale
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t):
        return self.mlp(timestep_embedding(t * self.time_scale, self.freq_dim))


def make_norm(kind: str, dim: int, affine: bool = False) -> nn.Module:
    if kind == "layernorm":
        return nn.LayerNorm(dim, elementwise_affine=affine, eps=1e-6)
    if kind == "rmsnorm":
        return nn.RMSNorm(dim, eps=1e-6, elementwise_affine=affine)
    raise ValueError(f"norma desconocida: {kind}")


def rope_2d_cos_sin(head_dim: int, grid: int, base: float = 10000.0):
    """cos/sin (N, head_dim) del RoPE 2D axial; token n = fila·grid + columna (orden de patchify)."""
    if head_dim % 4:
        raise ValueError(f"RoPE 2D necesita head_dim múltiplo de 4 (es {head_dim})")
    q = head_dim // 4
    inv = 1.0 / base ** (torch.arange(q, dtype=torch.float64) / q)
    rows, cols = torch.meshgrid(torch.arange(grid, dtype=torch.float64),
                                torch.arange(grid, dtype=torch.float64), indexing="ij")
    ay = rows.reshape(-1, 1) * inv
    ax = cols.reshape(-1, 1) * inv
    ang = torch.cat([ay, ay, ax, ax], dim=-1)
    return ang.cos().float(), ang.sin().float()


def _rotate_half_2d(x: torch.Tensor) -> torch.Tensor:
    """rotate_half dentro de cada mitad (filas | columnas) del head_dim."""
    x = x.unflatten(-1, (2, 2, x.shape[-1] // 4))
    return torch.stack([-x[..., 1, :], x[..., 0, :]], dim=-2).flatten(-3)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B,H,N,D); cos/sin (N,D)."""
    return x * cos.to(x.dtype) + _rotate_half_2d(x) * sin.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool = False):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        hd = dim // heads
        self.q_norm = nn.RMSNorm(hd, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(hd, eps=1e-6) if qk_norm else nn.Identity()

    def forward(self, x, rope=None):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, norm: str = "layernorm",
                 mlp: str = "gelu", qk_norm: bool = False):
        super().__init__()
        self.norm1 = make_norm(norm, dim)
        self.attn = Attention(dim, heads, qk_norm=qk_norm)
        self.norm2 = make_norm(norm, dim)
        if mlp == "gelu":
            hid = int(dim * mlp_ratio)
            self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(approximate="tanh"),
                                     nn.Linear(hid, dim))
        elif mlp == "swiglu":
            self.mlp = SwiGLU(dim, int(round(2 / 3 * mlp_ratio * dim / 8)) * 8)
        else:
            raise ValueError(f"mlp desconocido: {mlp}")
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c, rope=None):
        sh_a, sc_a, g_a, sh_m, sc_m, g_m = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + g_a.unsqueeze(1) * self.attn(modulate(self.norm1(x), sh_a, sc_a), rope)
        x = x + g_m.unsqueeze(1) * self.mlp(modulate(self.norm2(x), sh_m, sc_m))
        return x


class FinalLayer(nn.Module):
    def __init__(self, dim: int, patch: int, out_ch: int, norm: str = "layernorm"):
        super().__init__()
        self.norm = make_norm(norm, dim)
        self.linear = nn.Linear(dim, patch * patch * out_ch)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm(x), shift, scale))


class DiT(nn.Module):
    """`net(x, t, y)`: x (B,C,H,W), t∈[0,1] (B,), y∈[0, num_classes] (B,) → (B,C,H,W)."""

    def __init__(self, input_size: int = 32, in_channels: int = 4, patch_size: int = 2,
                 hidden_size: int = 768, depth: int = 12, num_heads: int = 12,
                 mlp_ratio: float = 4.0, num_classes: int = 6, pos_emb: str = "sincos",
                 time_scale: float = 1000.0, grad_checkpointing: bool = False,
                 norm: str = "layernorm", mlp: str = "gelu", rope: bool = False, qk_norm: bool = False,
                 repa_depth: int = 0, repa_dim: int = 768, projector_dim: int = 2048):
        super().__init__()
        self.in_channels = self.out_channels = in_channels
        self.patch_size = patch_size
        self.grid = input_size // patch_size
        self.num_classes = num_classes
        self.grad_checkpointing = grad_checkpointing
        self.x_embedder = nn.Conv2d(in_channels, hidden_size, patch_size, stride=patch_size)
        self.t_embedder = TimestepEmbedder(hidden_size, time_scale=time_scale)
        self.y_embedder = nn.Embedding(num_classes + 1, hidden_size)  # +1 = token nulo
        pe = torch.from_numpy(sincos_pos_embed_2d(hidden_size, self.grid)).unsqueeze(0)
        if pos_emb == "learned":
            self.pos_embed = nn.Parameter(pe.clone())
        elif pos_emb == "sincos":
            self.register_buffer("pos_embed", pe, persistent=True)
        elif pos_emb == "none":
            if not rope:
                raise ValueError("pos_emb='none' sin RoPE deja al modelo sin información posicional")
            self.pos_embed = None
        else:
            raise ValueError(f"pos_emb desconocido: {pos_emb}")
        self.use_rope = bool(rope)
        if rope:
            cos, sin = rope_2d_cos_sin(hidden_size // num_heads, self.grid)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio, norm=norm, mlp=mlp,
                                              qk_norm=qk_norm) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, norm=norm)
        if repa_depth and not 1 <= repa_depth <= depth:
            raise ValueError(f"repa_depth={repa_depth} fuera de [1, {depth}]")
        self.repa_depth = int(repa_depth)
        self.projector = (nn.Sequential(nn.Linear(hidden_size, projector_dim), nn.SiLU(),
                                        nn.Linear(projector_dim, projector_dim), nn.SiLU(),
                                        nn.Linear(projector_dim, repa_dim))
                          if self.repa_depth else None)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(_basic)
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embedder.bias)
        nn.init.normal_(self.y_embedder.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for blk in self.blocks:  # adaLN-Zero
            nn.init.zeros_(blk.adaLN_modulation[-1].weight)
            nn.init.zeros_(blk.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def unpatchify(self, x):
        B, p, c, g = x.shape[0], self.patch_size, self.out_channels, self.grid
        x = x.view(B, g, g, p, p, c).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, c, g * p, g * p)

    def forward(self, x, t, y, return_repa: bool = False):
        x = self.x_embedder(x).flatten(2).transpose(1, 2)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        c = self.t_embedder(t) + self.y_embedder(y)
        rope = (self.rope_cos, self.rope_sin) if self.use_rope else None
        z = None
        for i, blk in enumerate(self.blocks):
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, c, rope, use_reentrant=False)
            else:
                x = blk(x, c, rope)
            if return_repa and i + 1 == self.repa_depth:
                z = self.projector(x)
        out = self.unpatchify(self.final_layer(x, c))
        if return_repa:
            if z is None:
                raise RuntimeError("return_repa=True pero la red no tiene proyector REPA (repa_depth=0)")
            return out, z
        return out


class DiTGenerator(LatentGenerator):
    kind = "dit"
    default_solver = "heun"
    default_steps = 20
    solvers = ("euler", "heun", "dpm++")
    channels_last = False

    @staticmethod
    def build_net(net_cfg: dict) -> nn.Module:
        cfg = dict(net_cfg)
        cfg.pop("type", None)
        arch = cfg.pop("arch", None)
        if arch:
            cfg = {**DIT_CONFIGS[arch], **cfg}
        return DiT(**cfg)

    @staticmethod
    def build_objective(obj_cfg: dict, device):
        return FlowObjective(**{k: v for k, v in obj_cfg.items() if k != "type"})

    def sample_latents(self, labels, steps, cfg, generator, solver):
        shift = float(self.config.get("sampler", {}).get("shift", 1.0))
        return sample_flow(self.net, labels, steps, cfg, self.null_id, generator, solver, shift)
