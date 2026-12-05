"""Flow Matching / Rectified Flow compartido por FM-UNet y DiT-FM (estilo SiT / SD3).

Convención: x_t = (1−t)·x0 + t·ε,  t ∈ [0,1]  (t=0 datos, t=1 ruido).
Objetivo: velocidad v = dx_t/dt = ε − x0, pérdida MSE.  Muestreo t ~ logit-normal(m, s).
Muestreo: se integra la ODE dx/dt = v(x,t) de t=1 a t=0 (Euler, Heun, DPM-Solver++ 2M).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from luadgen.models.base import randn

SOLVERS = ("euler", "heun", "dpm++")


def interpolate(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor):
    """Devuelve (x_t, v_target)."""
    tt = t.view(-1, *([1] * (x0.dim() - 1))).to(x0.dtype)
    return (1 - tt) * x0 + tt * eps, eps - x0


class FlowObjective:
    """MSE de velocidad + términos opcionales (v2):

    * ``dir_loss_weight`` λ_dir: pérdida de dirección de la velocidad, λ_dir·(1 − cos(v̂, v)) por muestra
      (LightningDiT, Yao et al. 2025, arXiv 2501.01423). Coseno suavizado
      cos_δ = ⟨v̂, v⟩ / (sqrt(‖v̂‖² + δ)·‖v‖), δ = ``dir_eps`` (1.0): la capa final inicializada a cero da
      v̂ = 0 al principio, donde el gradiente del coseno exacto (∝ 1/‖v̂‖) explota (medido: grad-norm
      ~5e7 en los primeros pasos). Con ‖v̂‖² ~ 4096·2 por muestra en régimen, δ = 1 es despreciable.
    * ``repa_weight`` λ_repa: REPA (Yu et al. 2025, arXiv 2410.06940), λ_repa·(1 − cos) por token entre la
      proyección de una capa intermedia de la red y las features del codificador congelado (``repa_target``,
      (B,N,D)); requiere ``net(x, t, y, return_repa=True)``. (1 − cos) en vez de −cos: mismo gradiente,
      pérdida ≥ 0 legible en los logs.
    Tras cada ``loss`` quedan en ``self.terms`` los términos (tensores sin grafo) para el log.
    """

    def __init__(self, t_sampling: str = "logit_normal", ln_mean: float = 0.0, ln_std: float = 1.0,
                 t_eps: float = 1e-5, dir_loss_weight: float = 0.0, repa_weight: float = 0.0,
                 dir_eps: float = 1.0):
        self.t_sampling = t_sampling
        self.ln_mean, self.ln_std, self.t_eps = ln_mean, ln_std, t_eps
        self.dir_loss_weight, self.repa_weight = float(dir_loss_weight), float(repa_weight)
        self.dir_eps = float(dir_eps)
        self.terms: dict[str, torch.Tensor] = {}

    def sample_t(self, n: int, device) -> torch.Tensor:
        if self.t_sampling == "logit_normal":
            t = torch.sigmoid(torch.randn(n, device=device) * self.ln_std + self.ln_mean)
        elif self.t_sampling == "uniform":
            t = torch.rand(n, device=device)
        else:
            raise ValueError(self.t_sampling)
        return t.clamp(self.t_eps, 1 - self.t_eps)

    def loss(self, net, x0: torch.Tensor, y: torch.Tensor,
             repa_target: torch.Tensor | None = None) -> torch.Tensor:
        eps = torch.randn_like(x0)
        t = self.sample_t(x0.shape[0], x0.device)
        xt, v = interpolate(x0, eps, t)
        use_repa = self.repa_weight > 0 and repa_target is not None
        if use_repa:
            pred, z = net(xt, t, y, return_repa=True)
        else:
            pred = net(xt, t, y)
        pred, v = pred.float(), v.float()
        mse = F.mse_loss(pred, v)
        total = mse
        terms = {"mse": mse.detach()}
        if self.dir_loss_weight > 0:
            p, q = pred.flatten(1), v.flatten(1)
            cos = (p * q).sum(1) / ((p * p).sum(1).add(self.dir_eps).sqrt() * q.norm(dim=1).clamp_min(1e-6))
            d = (1 - cos).mean()
            total = total + self.dir_loss_weight * d
            terms["dir"] = d.detach()
        if use_repa:
            r = (1 - F.cosine_similarity(z.float(), repa_target.float(), dim=-1)).mean()
            total = total + self.repa_weight * r
            terms["repa"] = r.detach()
        self.terms = terms
        return total


def time_grid(steps: int, device, shift: float = 1.0) -> torch.Tensor:
    """Rejilla 1→0 (steps+1 puntos). shift>1 concentra pasos en t alto (SD3)."""
    t = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float64)
    if shift != 1.0:
        t = shift * t / (1 + (shift - 1) * t)
    return t


def flow_sigma(t: float) -> float:
    """Nivel de ruido equivalente (escala VE) de x_t = (1−t)x0 + tε: σ = t/(1−t)."""
    return math.inf if t >= 1.0 else t / (1.0 - t)


@torch.no_grad()
def sample_flow(net, labels: torch.Tensor, steps: int, cfg, null_id: int,
                generator: torch.Generator | None = None, solver: str = "euler",
                shift: float = 1.0, shape=(4, 32, 32), x1: torch.Tensor | None = None) -> torch.Tensor:
    """Integra la ODE de t=1 (ruido) a t=0. NFE: euler=steps, heun=2·steps−1, dpm++=steps.

    `cfg`: float o `guidance.GuidanceSpec` (CFG en intervalo de σ + CADS).
    La rejilla temporal se maneja como floats de Python (sin sincronizaciones GPU→CPU).
    """
    from luadgen.models.guidance import GuidanceSpec, guided_forward

    spec = GuidanceSpec.make(cfg)
    device = labels.device
    n = labels.shape[0]
    x = randn((n, *shape), generator, device) if x1 is None else x1.to(device).float()
    ts = time_grid(steps, "cpu", shift).tolist()

    def v(xc, tc: float):
        return guided_forward(net, xc, torch.full((n,), tc, device=device), labels, spec, null_id,
                              sigma=flow_sigma(tc), tau=tc, generator=generator).float()

    if solver == "euler":
        for i in range(steps):
            x = x + (ts[i + 1] - ts[i]) * v(x, ts[i])
    elif solver == "heun":
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            d0 = v(x, t0)
            xe = x + dt * d0
            if i == steps - 1:  # último paso: Euler (como EDM); ahorra 1 NFE
                x = xe
            else:
                x = x + dt * 0.5 * (d0 + v(xe, t1))
    elif solver in ("dpm++", "dpmpp", "dpm++2m"):
        # DPM-Solver++(2M) en predicción de datos: alpha_t = 1-t, sigma_t = t, lambda = log(alpha/sigma).
        # 1er orden == DDIM (== Euler en RF); corrección multistep de 2º orden si h finito.
        x0_prev, h_prev = None, None
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            x0_hat = x - t0 * v(x, t0)
            a0, s0, a1, s1 = 1 - t0, t0, 1 - t1, t1
            lam0 = math.log(a0 / s0) if a0 > 0 else -math.inf
            lam1 = math.log(a1 / s1) if s1 > 0 else math.inf
            h = lam1 - lam0
            if x0_prev is None or not math.isfinite(h) or not math.isfinite(h_prev):
                d = x0_hat
            else:
                r = h_prev / h
                d = (1 + 1 / (2 * r)) * x0_hat - (1 / (2 * r)) * x0_prev
            x = (s1 / s0) * x + (a1 - a0 * s1 / s0) * d
            x0_prev, h_prev = x0_hat, h
    else:
        raise ValueError(f"solver desconocido para flow: {solver}")
    return x


def nfe(solver: str, steps: int) -> int:
    return 2 * steps - 1 if solver == "heun" else steps
