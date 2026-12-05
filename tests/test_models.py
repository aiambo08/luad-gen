"""Tests de los generadores latentes (CPU, modelos diminutos, sin descargar el VAE)."""
from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from luadgen.models import get_generator_class, load_generator
from luadgen.models.base import Generator, cfg_forward, drop_labels, save_net
from luadgen.models.dit import DiT, DiTBlock
from luadgen.models.flow_matching import FlowObjective, interpolate, sample_flow
from luadgen.models.train_utils import EMA, LatentStore, gen_config, save_checkpoint
from luadgen.models.vae import dihedral, dihedral_inverse

NC = 6
TINY_UNET = dict(type="unet", num_classes=NC, block_out_channels=[32, 64], layers_per_block=1,
                 down_block_types=["DownBlock2D", "AttnDownBlock2D"],
                 up_block_types=["AttnUpBlock2D", "UpBlock2D"], attention_head_dim=16,
                 norm_num_groups=8)
TINY_DIT = dict(type="dit", arch="DiT-XS/2", num_classes=NC, depth=2)


class DummyVAE:
    """Sustituye al VAE de SD: 4×32×32 → uint8 3×256×256 (sin descargas)."""

    def decode(self, z, batch=16):
        x = F.interpolate(z[:, :3].float(), scale_factor=8, mode="nearest")
        return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def make_cfg(kind: str, tmp_path) -> dict:
    net = {"ldm": TINY_UNET, "flow": TINY_UNET, "dit": TINY_DIT}[kind]
    obj = {"ldm": {"num_train_timesteps": 1000, "beta_schedule": "squaredcos_cap_v2",
                   "prediction_type": "v_prediction"},
           "flow": {"t_sampling": "logit_normal"}, "dit": {"t_sampling": "logit_normal"}}[kind]
    return {"model": {"kind": kind, "name": f"{kind}_test", "net": dict(net), "objective": obj,
                      "sampler": {"steps": 3, "cfg": 1.0, "batch": 4}},
            "latent": {"vae": "stabilityai/sd-vae-ft-ema", "scale": 0.18215},
            "classes": ["lepidic", "acinar", "papillary", "micropapillary", "solid", "cribriform"],
            "paths": {"ckpt": str(tmp_path / "ckpt"), "logs": str(tmp_path / "logs")}}


@pytest.mark.parametrize("kind", ["ldm", "flow", "dit"])
def test_net_shapes(kind, tmp_path):
    G = get_generator_class(kind)
    net = G.build_net(make_cfg(kind, tmp_path)["model"]["net"])
    x = torch.randn(3, 4, 32, 32)
    t = torch.tensor([0, 500, 999]) if kind == "ldm" else torch.rand(3)
    y = torch.tensor([0, 5, NC])  # incluye el token nulo
    assert net(x, t, y).shape == x.shape


@pytest.mark.parametrize("kind", ["ldm", "flow", "dit"])
def test_generator_contract_and_roundtrip(kind, tmp_path):
    torch.manual_seed(0)
    cfg = make_cfg(kind, tmp_path)
    G = get_generator_class(kind)
    gen = G.from_config(gen_config(cfg, 0), "cpu")
    for p in gen.net.parameters():  # pesos no triviales (DiT/adaLN-Zero sale 0 al inicio)
        p.data.add_(0.01 * torch.randn_like(p))
    assert isinstance(gen, Generator)
    gen.vae = DummyVAE()
    solver = {"ldm": "ddim", "flow": "heun", "dit": "euler"}[kind]
    labels = torch.tensor([0, 1, 2, 3, 4, 5])
    out = gen.sample(labels, steps=3, cfg=2.0, generator=torch.Generator().manual_seed(1),
                     solver=solver)
    assert out.dtype == torch.uint8 and out.shape == (6, 3, 256, 256) and out.device.type == "cpu"

    ema = EMA(gen.net)
    opt = torch.optim.AdamW(gen.net.parameters())
    d = tmp_path / "ckpt" / cfg["model"]["name"]
    save_checkpoint(d, gen.net, ema, opt, 7, cfg, {"train_minutes": 0.1})
    assert json.loads((d / "config.json").read_text())["kind"] == kind
    gen2 = load_generator(str(d), "cpu")
    gen2.vae = DummyVAE()
    out2 = gen2.sample(labels, steps=3, cfg=2.0, generator=torch.Generator().manual_seed(1),
                       solver=solver)
    assert torch.equal(out, out2)


@pytest.mark.parametrize("schedule", ["scaled_linear", "squaredcos_cap_v2"])
@pytest.mark.parametrize("pred", ["v_prediction", "epsilon"])
def test_ldm_all_solvers_finite(tmp_path, schedule, pred):
    cfg = make_cfg("ldm", tmp_path)
    cfg["model"]["objective"].update(beta_schedule=schedule, prediction_type=pred)
    gen = get_generator_class("ldm").from_config(gen_config(cfg, 0))
    obj = gen.build_objective(cfg["model"]["objective"], "cpu")
    loss = obj.loss(gen.net, torch.randn(2, 4, 32, 32), torch.tensor([0, NC]))
    assert torch.isfinite(loss)
    for s in ("ddim", "dpm++", "ddpm"):
        z = gen.generate_latents(torch.tensor([0, 3]), steps=5, cfg=1.5,
                                 generator=torch.Generator().manual_seed(0), solver=s)
        assert z.shape == (2, 4, 32, 32) and torch.isfinite(z).all(), s


def test_safetensors_roundtrip(tmp_path):
    from safetensors.torch import load_file

    net = DiT(**{**TINY_DIT_KW(), "pos_emb": "learned"})
    save_net(net, tmp_path / "w.safetensors")
    sd = load_file(str(tmp_path / "w.safetensors"))
    net2 = DiT(**{**TINY_DIT_KW(), "pos_emb": "learned"})
    net2.load_state_dict(sd)
    for (k, a), (_, b) in zip(net.state_dict().items(), net2.state_dict().items()):
        assert torch.equal(a, b), k


def TINY_DIT_KW():
    return dict(hidden_size=64, depth=2, num_heads=4, patch_size=2, num_classes=NC)


def test_ema_update():
    m = nn.Linear(4, 4)
    ema = EMA(m, decay=0.9, warmup=False)
    old = ema.shadow.weight.clone()
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    assert torch.allclose(ema.shadow.weight, 0.9 * old + 0.1 * m.weight)
    ema_w = EMA(m, decay=0.9999, warmup=True)
    assert ema_w.current_decay() == pytest.approx(0.1)  # (1+0)/(10+0)
    ema_w.num_updates = 10**7
    assert ema_w.current_decay() == pytest.approx(0.9999)


def test_cfg_null_token():
    y = torch.zeros(20000, dtype=torch.long)
    yd = drop_labels(y, 0.1, NC)
    assert set(yd.unique().tolist()) <= {0, NC}
    assert abs((yd == NC).float().mean().item() - 0.1) < 0.01

    class Toy(nn.Module):
        def forward(self, x, t, y):
            return x + y.float().view(-1, 1, 1, 1)

    x, t, y = torch.randn(3, 4, 2, 2), torch.rand(3), torch.tensor([0, 1, 2])
    assert torch.equal(cfg_forward(Toy(), x, t, y, 1.0, NC), x + y.float().view(-1, 1, 1, 1))
    c, u = x + y.float().view(-1, 1, 1, 1), x + NC
    assert torch.allclose(cfg_forward(Toy(), x, t, y, 3.0, NC), u + 3.0 * (c - u))
    # tablas de embedding con hueco para el token nulo
    dit = DiT(**TINY_DIT_KW())
    assert dit.y_embedder.num_embeddings == NC + 1


def test_fm_interpolation_and_solvers():
    x0, eps = torch.randn(4, 4, 8, 8), torch.randn(4, 4, 8, 8)
    xt0, v = interpolate(x0, eps, torch.zeros(4))
    xt1, _ = interpolate(x0, eps, torch.ones(4))
    assert torch.allclose(xt0, x0) and torch.allclose(xt1, eps) and torch.allclose(v, eps - x0)
    t = FlowObjective().sample_t(10000, "cpu")
    assert 0 < t.min() and t.max() < 1 and abs(t.mean() - 0.5) < 0.02

    class Oracle(nn.Module):  # velocidad exacta del camino recto que pasa por x0
        def forward(self, x, t, y):
            tt = t.view(-1, 1, 1, 1)
            return (x - x0) / tt.clamp_min(1e-8)

    for solver in ("euler", "heun", "dpm++"):
        out = sample_flow(Oracle(), torch.zeros(4, dtype=torch.long), 4, 1.0, NC,
                          solver=solver, shape=(4, 8, 8), x1=eps)
        assert torch.allclose(out, x0, atol=1e-4), solver


def test_dit_adaln_zero_identity():
    torch.manual_seed(0)
    net = DiT(**TINY_DIT_KW())
    x, c = torch.randn(2, 16, 64), torch.randn(2, 64)
    for blk in net.blocks:  # gates = 0 → identidad exacta
        assert isinstance(blk, DiTBlock) and torch.equal(blk(x, c), x)
    out = net(torch.randn(2, 4, 32, 32), torch.rand(2), torch.tensor([0, NC]))
    assert torch.count_nonzero(out) == 0


def test_dihedral_order_and_inverse():
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).view(2, 3, 4, 4)
    outs = [dihedral(x, k) for k in range(8)]
    assert len({o.flatten().tolist().__str__() for o in outs}) == 8
    for k in range(8):
        assert torch.equal(dihedral_inverse(outs[k], k), x)
    assert torch.equal(dihedral(x, 1), torch.flip(x, dims=(-1,)))
    assert torch.equal(dihedral(x, 2), torch.rot90(x, 1, dims=(-2, -1)))


def test_latent_store_balanced_sampling():
    y = torch.cat([torch.zeros(9000), torch.ones(900), torch.full((100,), 2)]).long()
    x = torch.randn(y.shape[0], 4, 32, 32).half()
    x[:, 0, 0, 0] = y.half()  # cada latente "recuerda" su clase
    st = LatentStore(x, y, "cpu", num_classes=3, class_power=0.0)
    xb, yb = st.sample(30000)
    frac = torch.bincount(yb, minlength=3).float() / 30000
    assert torch.allclose(frac, torch.full((3,), 1 / 3), atol=0.02)
    assert torch.equal(xb[:, 0, 0, 0].round().long(), yb)
    st_nat = LatentStore(x, y, "cpu", num_classes=3, class_power=1.0)
    _, yn = st_nat.sample(30000)
    assert abs((yn == 0).float().mean().item() - 0.9) < 0.02


def test_ddpm_v_target_consistency():
    from luadgen.models.unet_ddpm import DDPMObjective

    obj = DDPMObjective({"beta_schedule": "squaredcos_cap_v2", "prediction_type": "v_prediction"},
                        "cpu")
    x0, n = torch.randn(5, 4, 8, 8), torch.randn(5, 4, 8, 8)
    t = torch.tensor([0, 10, 500, 900, 999])
    xt, v = obj.targets(x0, n, t)
    a = obj.sqrt_a[t].view(-1, 1, 1, 1)
    s = obj.sqrt_1ma[t].view(-1, 1, 1, 1)
    assert torch.allclose(a * xt - s * v, x0, atol=1e-5)


# ----------------------------------------------------------------------------- GPU (con cerrojo)
@pytest.fixture(scope="session")
def gpu_session_lock():
    """Toma el cerrojo inter-proceso de la GPU para toda la sesión de tests CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("sin CUDA")
    from luadgen.utils.common import gpu_lock

    with gpu_lock("pytest_models") as lk:
        yield lk


@pytest.mark.parametrize("kind", ["ldm", "dit"])
def test_train_loop_and_resume(kind, tmp_path, gpu_session_lock):
    """Bucle real (AMP bf16, EMA, ckpt, resume) con modelos diminutos y latentes aleatorios."""
    from luadgen.models.train_utils import train

    cfg = make_cfg(kind, tmp_path)
    cfg.update(seed=0, latent={"vae": "stabilityai/sd-vae-ft-ema", "scale": 0.18215})
    cfg["paths"]["cache"] = str(tmp_path / "cache")
    cfg["train"] = {"batch_size": 8, "grad_accum": 2, "max_steps": 6, "log_every": 3,
                    "ckpt_every": 3, "preview_every": 0, "warmup_steps": 2, "class_power": 0.0}
    s1 = train(cfg, random_latents=256)
    assert s1["steps"] == 6 and s1["stop_reason"] == "max_steps"
    recs = [json.loads(line) for line in
            (tmp_path / "logs" / cfg["model"]["name"] / "metrics.jsonl").read_text().splitlines()]
    assert {"step", "loss", "lr", "it_s", "img_s", "vram_peak_gb", "elapsed_min"} <= set(recs[-1])
    cfg["train"]["max_steps"] = 9
    s2 = train(cfg, resume=True, random_latents=256)
    assert s2["steps"] == 9
    gen = load_generator(str(tmp_path / "ckpt" / cfg["model"]["name"]), "cuda")
    assert json.loads((tmp_path / "ckpt" / cfg["model"]["name"] / "config.json").read_text())["step"] == 9
    gen.vae = DummyVAE()
    out = gen.sample(torch.tensor([0, 5]), steps=2, cfg=1.5)
    assert out.shape == (2, 3, 256, 256) and out.dtype == torch.uint8


def test_latent_denormalization_before_decode(tmp_path):
    cfg = make_cfg("flow", tmp_path)
    cfg["latent"].update(shift=[1.0, 2.0, 3.0, 4.0], std=[0.5, 0.5, 2.0, 2.0])
    gen = get_generator_class("flow").from_config(gen_config(cfg, 0))
    seen = {}

    class Spy(DummyVAE):
        def decode(self, z, batch=16):
            seen["z"] = z
            return super().decode(z, batch)

    gen.vae = Spy()
    gen.decode(torch.zeros(1, 4, 32, 32))
    assert torch.allclose(seen["z"][0, :, 0, 0], torch.tensor([1.0, 2.0, 3.0, 4.0]))
