"""FM-UNet: MISMA UNet que el LDM-DDPM, entrenada con Flow Matching / Rectified Flow.

Aísla el eje *objetivo* (DDPM-v vs FM) manteniendo la arquitectura. El tiempo continuo
t∈[0,1] se escala ×1000 antes del embedding sinusoidal (mismo rango que DDPM).
"""
from __future__ import annotations

import torch.nn as nn

from luadgen.models.base import LatentGenerator
from luadgen.models.flow_matching import FlowObjective, sample_flow
from luadgen.models.unet_ddpm import UNetDenoiser


class FlowUNetGenerator(LatentGenerator):
    kind = "flow"
    default_solver = "heun"
    default_steps = 20
    solvers = ("euler", "heun", "dpm++")
    channels_last = True

    @staticmethod
    def build_net(net_cfg: dict) -> nn.Module:
        cfg = dict(net_cfg)
        cfg.pop("type", None)
        return UNetDenoiser(time_scale=1000.0, **cfg)

    @staticmethod
    def build_objective(obj_cfg: dict, device):
        return FlowObjective(**{k: v for k, v in obj_cfg.items() if k != "type"})

    def sample_latents(self, labels, steps, cfg, generator, solver):
        shift = float(self.config.get("sampler", {}).get("shift", 1.0))
        return sample_flow(self.net, labels, steps, cfg, self.null_id, generator, solver, shift)
