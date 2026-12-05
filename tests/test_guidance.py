"""Tests de la guía en inferencia v6.1 (CFG en intervalo, CADS, solvers nuevos) — CPU, redes diminutas."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from luadgen.models import get_generator_class
from luadgen.models.dit import DiT
from luadgen.models.flow_matching import flow_sigma, sample_flow, time_grid
from luadgen.models.guidance import (GuidanceSpec, cads_context, cads_gamma, class_embedding_module,
                                     guided_forward)
from luadgen.models.train_utils import gen_config

from test_models import NC, TINY_DIT_KW, make_cfg  # noqa: E402


def test_spec_interval_and_parsing():
    s = GuidanceSpec.make(2.0, interval=(0.3, 2.0))
    assert s.scale_at(0.2) == 1.0 and s.scale_at(0.3) == 1.0  # (lo, hi]: lo excluido
    assert s.scale_at(1.0) == 2.0 and s.scale_at(2.0) == 2.0 and s.scale_at(2.5) == 1.0
    assert GuidanceSpec.make(2.0).scale_at(100.0) == 2.0  # sin intervalo: siempre
    assert GuidanceSpec.make(1.0, interval=(0.3, 2.0)).scale_at(1.0) == 1.0
    assert GuidanceSpec.make(1.5, cads=(0.1,)).cads == (0.1, 0.6, 0.9)  # τ por defecto del paper
    with pytest.raises(ValueError):
        GuidanceSpec.make(1.5, interval=(2.0, 1.0))
    with pytest.raises(ValueError):
        GuidanceSpec.make(1.5, cads=(0.1, 0.9, 0.6))
    assert GuidanceSpec.make(s) is s


def test_cads_gamma_schedule():
    assert cads_gamma(0.0, 0.6, 0.9) == 1.0 and cads_gamma(0.6, 0.6, 0.9) == 1.0
    assert cads_gamma(0.75, 0.6, 0.9) == pytest.approx(0.5)
    assert cads_gamma(0.9, 0.6, 0.9) == 0.0 and cads_gamma(1.0, 0.6, 0.9) == 0.0


def test_flow_sigma():
    assert flow_sigma(0.0) == 0.0 and flow_sigma(0.5) == pytest.approx(1.0)
    assert flow_sigma(1.0) == float("inf")


class CountingNet(nn.Module):
    """Red de juguete con embedding de clase (como DiT) que cuenta filas evaluadas."""

    def __init__(self):
        super().__init__()
        self.y_embedder = nn.Embedding(NC + 1, 8)
        self.rows = 0

    def forward(self, x, t, y):
        self.rows += x.shape[0]
        e = self.y_embedder(y).mean(-1).view(-1, 1, 1, 1)
        return 0.1 * x + e


def test_interval_skips_unconditional_pass():
    net = CountingNet()
    steps, n = 6, 3
    spec = GuidanceSpec.make(2.0, interval=(0.4, 2.5))  # σ de la rejilla: inf,5,2,1,0.5,0.2 → 3 guiados
    sample_flow(net, torch.zeros(n, dtype=torch.long), steps, spec, NC, solver="euler", shape=(4, 4, 4))
    ts = time_grid(steps, "cpu").tolist()[:-1]
    guided = sum(0.4 < flow_sigma(t) <= 2.5 for t in ts)
    assert guided == 3
    assert 0 < guided < steps
    assert spec.steps_guided == guided
    assert spec.net_evals == steps + guided  # por imagen
    assert net.rows == n * (steps + guided)


def test_cads_hook_only_touches_conditional_rows_and_is_removed():
    torch.manual_seed(0)
    net = CountingNet()
    emb = class_embedding_module(net)
    y = torch.tensor([0, 3, NC, NC])
    ref = emb(y).detach().clone()
    g = torch.Generator().manual_seed(5)
    with cads_context(net, NC, gamma=0.25, s=0.1, psi=1.0, generator=g):
        out = emb(y)
    assert torch.equal(out[2:], ref[2:])  # token nulo intacto
    assert not torch.allclose(out[:2], ref[:2])
    # rescalado ψ=1: misma media/std por muestra que el embedding original
    assert torch.allclose(out[:2].mean(-1), ref[:2].mean(-1), atol=1e-5)
    assert torch.allclose(out[:2].std(-1), ref[:2].std(-1), atol=1e-5)
    assert torch.equal(emb(y), ref)  # hook retirado
    with cads_context(net, NC, gamma=1.0, s=0.1, psi=1.0, generator=g):  # γ=1 → sin cambio
        assert torch.equal(emb(y), ref)


def test_cads_is_deterministic_and_changes_samples():
    torch.manual_seed(0)
    net = DiT(**TINY_DIT_KW())
    for p in net.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    lab = torch.tensor([0, 1, 2])

    def run(cads):
        spec = GuidanceSpec.make(1.5, cads=cads)
        return sample_flow(net, lab, 4, spec, NC, generator=torch.Generator().manual_seed(1),
                           solver="heun", shape=(4, 32, 32))

    a, b, c = run((0.25, 0.6, 0.9)), run((0.25, 0.6, 0.9)), run(None)
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)


def test_guided_forward_matches_plain_cfg_without_extras():
    from luadgen.models.base import cfg_forward

    net = CountingNet()
    x, t, y = torch.randn(2, 4, 4, 4), torch.rand(2), torch.tensor([1, 2])
    spec = GuidanceSpec.make(3.0)
    assert torch.allclose(guided_forward(net, x, t, y, spec, NC, sigma=1.0, tau=0.5),
                          cfg_forward(net, x, t, y, 3.0, NC))


@pytest.mark.parametrize("solver", ["dpm++", "dpm++k", "unipc"])
def test_ldm_new_solvers_with_interval_and_cads(tmp_path, solver):
    cfg = make_cfg("ldm", tmp_path)
    cfg["model"]["objective"].update(beta_schedule="scaled_linear")
    gen = get_generator_class("ldm").from_config(gen_config(cfg, 0))
    z = gen.generate_latents(torch.tensor([0, 3]), steps=6, cfg=2.0,
                             generator=torch.Generator().manual_seed(0), solver=solver,
                             interval=(0.3, 2.0), cads=(0.1, 0.6, 0.9))
    assert z.shape == (2, 4, 32, 32) and torch.isfinite(z).all()
    lg = gen.last_guidance
    assert 6 <= lg.net_evals < 12  # el intervalo evita parte de las pasadas incondicionales


def _load_script(name):
    p = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_selection_stages_and_cli_roundtrip():
    sel = _load_script("select_on_val")
    smp = _load_script("sample")  # noqa: F841  (importable)
    for kind in ("ldm", "flow", "dit"):
        a = sel.stage_a(kind)
        b = sel.stage_b(a[0])
        c = sel.stage_c(b[-1])
        assert len(b) == 1 + len(sel.STAGE_B_ALWAYS) + len(sel.STAGE_B_INTERVALS) * len(sel.STAGE_B_INTERVAL_CFG)
        assert all(r["cads"][0] in sel.STAGE_C_CADS for r in c)
        cli = sel.to_cli(kind, c[0])
        assert "--cfg-interval" in cli and "--cads" in cli
    # si gana cfg 1.0, CADS se prueba sobre 1.5
    assert all(r["cfg"] == sel.STAGE_A_CFG for r in sel.stage_c({"solver": "heun", "steps": 10, "cfg": 1.0}))
    # el criterio: recall mínimo y desempate por NFE contados
    rows = [{"idx": 0, "fid_intra_official": 100.0, "recall_global": 0.50, "net_evals_per_img": 40},
            {"idx": 1, "fid_intra_official": 90.0, "recall_global": 0.30, "net_evals_per_img": 40},  # excluida
            {"idx": 2, "fid_intra_official": 99.0, "recall_global": 0.45, "net_evals_per_img": 26}]
    assert sel.choose("ldm", rows) == 2
