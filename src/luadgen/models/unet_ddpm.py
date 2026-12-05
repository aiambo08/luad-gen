"""LDM-DDPM: UNet2DModel (diffusers) sobre latentes 4×32×32 del VAE SD congelado.

Decisiones (documentadas en configs/ldm.yaml):
- Parametrización v-prediction (Salimans & Ho 2022) + schedule `scaled_linear` de SD
  (β 0.00085→0.012), 1000 pasos. Configurable (`prediction_type`, `beta_schedule`; con
  `squaredcos_cap_v2` se activa `lambda_min_clipped` en DPM-Solver++).
- Pesado de pérdida Min-SNR-γ (Hang et al. 2023, γ=5) opcional (acelera convergencia).
- Condicionamiento por clase: `num_class_embeds = num_classes + 1` (último = token nulo, CFG).
- Muestreo: DDIM (η=0) y DPM-Solver++(2M) de diffusers, `timestep_spacing="trailing"`
  (empieza exactamente en t=T-1); DDPM ancestral como referencia.
"""
from __future__ import annotations

import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from luadgen.models.base import LatentGenerator, randn

DEFAULT_UNET = dict(
    sample_size=32, in_channels=4, out_channels=4, layers_per_block=2,
    block_out_channels=[128, 256, 256, 512],
    down_block_types=["DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"],
    up_block_types=["AttnUpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"],
    attention_head_dim=64, norm_num_groups=32, dropout=0.0,
)


class UNetDenoiser(nn.Module):
    """Adaptador `net(x, t, y)` sobre diffusers.UNet2DModel.

    `time_scale` convierte el tiempo nativo del objetivo al rango del embedding sinusoidal
    (DDPM: t∈{0..999} → ×1; Flow: t∈[0,1] → ×1000), de modo que ambas UNets son idénticas.
    """

    def __init__(self, num_classes: int = 6, time_scale: float = 1.0, **unet_kwargs):
        super().__init__()
        from diffusers import UNet2DModel

        kw = {**DEFAULT_UNET, **unet_kwargs}
        for k in ("block_out_channels", "down_block_types", "up_block_types"):
            kw[k] = tuple(kw[k])
        self.time_scale = float(time_scale)
        self.unet = UNet2DModel(num_class_embeds=num_classes + 1, **kw)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t = t.float() * self.time_scale if self.time_scale != 1.0 else t
        return self.unet(x, t, class_labels=y).sample


def _sched_kwargs(obj_cfg: dict) -> dict:
    kw = dict(num_train_timesteps=int(obj_cfg.get("num_train_timesteps", 1000)),
              beta_schedule=obj_cfg.get("beta_schedule", "scaled_linear"),
              prediction_type=obj_cfg.get("prediction_type", "v_prediction"))
    for k in ("beta_start", "beta_end"):
        if k in obj_cfg:
            kw[k] = float(obj_cfg[k])
    if kw["beta_schedule"] == "scaled_linear":
        kw.setdefault("beta_start", 0.00085)
        kw.setdefault("beta_end", 0.012)
    return kw


class DDPMObjective:
    def __init__(self, obj_cfg: dict, device):
        from diffusers import DDPMScheduler

        kw = _sched_kwargs(obj_cfg)
        sched = DDPMScheduler(**kw, clip_sample=False)
        self.T = kw["num_train_timesteps"]
        self.pred = kw["prediction_type"]
        ac = sched.alphas_cumprod.to(device=device, dtype=torch.float32)
        self.sqrt_a = ac.sqrt()
        self.sqrt_1ma = (1 - ac).sqrt()
        self.snr = ac / (1 - ac)
        self.min_snr_gamma = obj_cfg.get("min_snr_gamma", 5.0)

    def targets(self, x0, noise, t):
        a = self.sqrt_a[t].view(-1, 1, 1, 1)
        s = self.sqrt_1ma[t].view(-1, 1, 1, 1)
        xt = a * x0 + s * noise
        if self.pred == "v_prediction":
            tgt = a * noise - s * x0
        elif self.pred == "epsilon":
            tgt = noise
        else:
            tgt = x0
        return xt, tgt

    def loss(self, net, x0: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        xt, tgt = self.targets(x0, noise, t)
        pred = net(xt, t, y)
        mse = F.mse_loss(pred.float(), tgt.float(), reduction="none").mean(dim=(1, 2, 3))
        if self.min_snr_gamma:
            snr = self.snr[t]
            g = torch.clamp(snr, max=float(self.min_snr_gamma))
            w = {"v_prediction": g / (snr + 1), "epsilon": g / snr}.get(self.pred, g)
            mse = mse * w
        return mse.mean()


def make_scheduler(solver: str, obj_cfg: dict):
    from diffusers import DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler

    kw = _sched_kwargs(obj_cfg)
    if solver == "ddim":
        return DDIMScheduler(**kw, clip_sample=False, set_alpha_to_one=True,
                             timestep_spacing="trailing")
    extra = {"lambda_min_clipped": -5.1} if kw["beta_schedule"] == "squaredcos_cap_v2" else {}
    if solver in ("dpm++", "dpmpp", "dpm++2m"):
        return DPMSolverMultistepScheduler(**kw, algorithm_type="dpmsolver++", solver_order=2,
                                           timestep_spacing="trailing", lower_order_final=True,
                                           **extra)
    if solver in ("dpm++k", "dpm++2m-karras"):
        # mismos pasos de DPM-Solver++(2M) pero con la rejilla de σ de Karras et al. (2022, EDM)
        return DPMSolverMultistepScheduler(**kw, algorithm_type="dpmsolver++", solver_order=2,
                                           use_karras_sigmas=True, lower_order_final=True, **extra)
    if solver == "unipc":
        # UniPC (Zhao et al., NeurIPS 2023, arXiv 2302.04867), predictor-corrector B(h)=bh2
        from diffusers import UniPCMultistepScheduler

        return UniPCMultistepScheduler(**kw, solver_order=2, solver_type="bh2", predict_x0=True,
                                       timestep_spacing="trailing", lower_order_final=True)
    if solver == "ddpm":
        return DDPMScheduler(**kw, clip_sample=False, timestep_spacing="trailing")
    raise ValueError(f"solver desconocido para ldm: {solver}")


class LDMGenerator(LatentGenerator):
    kind = "ldm"
    default_solver = "dpm++"
    default_steps = 20
    solvers = ("ddim", "dpm++", "dpm++k", "unipc", "ddpm")
    channels_last = True

    @staticmethod
    def build_net(net_cfg: dict) -> nn.Module:
        cfg = dict(net_cfg)
        cfg.pop("type", None)
        return UNetDenoiser(time_scale=1.0, **cfg)

    @staticmethod
    def build_objective(obj_cfg: dict, device):
        return DDPMObjective(obj_cfg, device)

    def sample_latents(self, labels, steps, cfg, generator, solver):
        from luadgen.models.guidance import GuidanceSpec, guided_forward

        spec = GuidanceSpec.make(cfg)
        obj_cfg = self.config.get("objective", {})
        sched = make_scheduler(solver, obj_cfg)
        sched.set_timesteps(steps, device=self.device)
        n = labels.shape[0]
        T = int(sched.config.num_train_timesteps)
        ac = sched.alphas_cumprod.double().cpu()
        x = randn((n, 4, 32, 32), generator, self.device) * sched.init_noise_sigma
        # UniPC (determinista) no acepta `generator` en step(); DDPM/DPM++ sí
        step_kw = {"generator": generator} if "generator" in inspect.signature(sched.step).parameters else {}
        for t in sched.timesteps:
            ti = int(t)  # el paso de la rejilla (≤1 sincronización por paso, despreciable)
            a = float(ac[min(max(ti, 0), T - 1)])
            sigma = math.sqrt((1 - a) / a)
            xin = sched.scale_model_input(x, t)
            out = guided_forward(self.net, xin, t.expand(n), labels, spec, self.null_id,
                                 sigma=sigma, tau=ti / T, generator=generator)
            x = sched.step(out.float(), t, x, **step_kw).prev_sample
        return x
