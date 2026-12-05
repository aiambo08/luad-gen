"""Tests de la Etapa 2 (v2): DiT v2 (RMSNorm/SwiGLU/RoPE/QK-norm/REPA), pérdidas FM v2, WSD,
EMAs extra + guías, objetivos REPA con D4, autoguidance y etapas E/D de la selección en val."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from luadgen.models import get_generator_class, load_generator
from luadgen.models.dit import DiT, apply_rope, rope_2d_cos_sin
from luadgen.models.flow_matching import FlowObjective
from luadgen.models.guidance import GuidanceSpec, guided_forward
from luadgen.models.train_utils import RepaTargets, ema_tag, gen_config, guide_tag, lr_at
from luadgen.models.vae import dihedral

NC = 6
V2 = dict(hidden_size=64, depth=3, num_heads=4, patch_size=2, num_classes=NC, pos_emb="none", rope=True,
          norm="rmsnorm", mlp="swiglu", qk_norm=True, repa_depth=2, repa_dim=32, projector_dim=48)
ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- arquitectura
def test_dit_v2_shapes_and_repa_output():
    net = DiT(**V2)
    x, t, y = torch.randn(3, 4, 32, 32), torch.rand(3), torch.tensor([0, 5, NC])
    assert net(x, t, y).shape == x.shape
    out, z = net(x, t, y, return_repa=True)
    assert out.shape == x.shape and z.shape == (3, 256, 32)
    assert net.pos_embed is None and "rope_cos" not in net.state_dict()  # RoPE no persistente


def test_dit_v1_state_dict_unchanged():
    keys = set(DiT(hidden_size=64, depth=2, num_heads=4, num_classes=NC).state_dict())
    assert not any(("projector" in k) or ("q_norm" in k) or ("rope" in k) or ("w12" in k) for k in keys)
    assert "pos_embed" in keys
    with pytest.raises(RuntimeError):
        DiT(hidden_size=64, depth=2, num_heads=4, num_classes=NC)(
            torch.randn(1, 4, 32, 32), torch.rand(1), torch.zeros(1, dtype=torch.long), return_repa=True)


def test_swiglu_keeps_param_count():
    a = DiT(hidden_size=384, depth=1, num_heads=6, num_classes=NC)
    b = DiT(hidden_size=384, depth=1, num_heads=6, num_classes=NC, mlp="swiglu")
    pa = sum(p.numel() for p in a.blocks[0].mlp.parameters())
    pb = sum(p.numel() for p in b.blocks[0].mlp.parameters())
    assert abs(pa - pb) / pa < 0.01


def test_rope_2d_is_relative():
    """<R(p)q, R(p')k> depende solo de p − p' (por eje)."""
    torch.manual_seed(0)
    hd, g = 16, 8
    cos, sin = rope_2d_cos_sin(hd, g)
    q = torch.randn(hd).expand(1, 1, g * g, hd)
    k = torch.randn(hd).expand(1, 1, g * g, hd)
    qr, kr = apply_rope(q, cos, sin)[0, 0], apply_rope(k, cos, sin)[0, 0]
    tok = lambda r, c: r * g + c  # noqa: E731
    s1 = qr[tok(1, 2)] @ kr[tok(3, 5)]
    s2 = qr[tok(4, 1)] @ kr[tok(6, 4)]  # mismo desplazamiento (+2, +3)
    s3 = qr[tok(4, 1)] @ kr[tok(6, 5)]  # otro desplazamiento
    assert torch.allclose(s1, s2, atol=1e-5) and not torch.allclose(s1, s3, atol=1e-3)
    assert torch.allclose(apply_rope(q, cos, sin).norm(dim=-1), q.norm(dim=-1), atol=1e-5)  # rotación


def test_dit_v2_generator_roundtrip(tmp_path):
    from luadgen.models.train_utils import EMA, save_checkpoint

    cfg = {"model": {"kind": "dit", "name": "dv2", "net": {"type": "dit", **V2},
                     "objective": {}, "sampler": {"steps": 2, "batch": 4}},
           "latent": {"vae": "x", "scale": 0.18215}, "classes": ["a", "b", "c", "d", "e", "f"],
           "paths": {"ckpt": str(tmp_path)}}
    gen = get_generator_class("dit").from_config(gen_config(cfg, 0))
    for p in gen.net.parameters():
        p.data.add_(0.01 * torch.randn_like(p))
    save_checkpoint(tmp_path / "dv2", gen.net, EMA(gen.net), torch.optim.AdamW(gen.net.parameters()), 1, cfg,
                    {"train_minutes": 0.0})
    g2 = load_generator(str(tmp_path / "dv2"), "cpu")
    z1 = gen.generate_latents(torch.tensor([0, 1]), steps=2, cfg=1.0, generator=torch.Generator().manual_seed(0),
                              solver="dpm++")
    z2 = g2.generate_latents(torch.tensor([0, 1]), steps=2, cfg=1.0, generator=torch.Generator().manual_seed(0),
                             solver="dpm++")
    assert torch.equal(z1, z2)


# ----------------------------------------------------------------------------- pérdidas / lr
def test_flow_objective_v2_terms_and_grads():
    torch.manual_seed(0)
    net = DiT(**V2)
    for p in net.parameters():
        p.data.add_(0.01 * torch.randn_like(p))
    obj = FlowObjective(dir_loss_weight=1.0, repa_weight=0.5)
    x0, y = torch.randn(4, 4, 32, 32), torch.tensor([0, 1, 2, NC])
    tgt = torch.randn(4, 256, 32)
    loss = obj.loss(net, x0, y, repa_target=tgt)
    assert set(obj.terms) == {"mse", "dir", "repa"}
    expect = obj.terms["mse"] + 1.0 * obj.terms["dir"] + 0.5 * obj.terms["repa"]
    assert torch.allclose(loss.detach(), expect, atol=1e-6)
    assert 0 <= obj.terms["dir"] <= 2 and 0 <= obj.terms["repa"] <= 2
    loss.backward()
    assert net.projector[0].weight.grad is not None and net.projector[0].weight.grad.abs().sum() > 0
    # sin términos extra = MSE de v1 exacta
    obj1 = FlowObjective()
    torch.manual_seed(1)
    l1 = obj1.loss(net, x0, y)
    assert set(obj1.terms) == {"mse"} and torch.allclose(l1, obj1.terms["mse"])


def test_wsd_schedule():
    kw = dict(min_ratio=0.0, decay_frac=0.2, shape="1-sqrt")
    assert lr_at(10, 1.0, 100, "wsd", 0, frac=0.01, **kw) == pytest.approx(0.11)  # warmup manda
    assert lr_at(500, 1.0, 100, "wsd", 0, frac=0.5, **kw) == 1.0
    assert lr_at(500, 1.0, 100, "wsd", 0, frac=0.8, **kw) == 1.0
    assert lr_at(500, 1.0, 100, "wsd", 0, frac=0.9, **kw) == pytest.approx(1 - math.sqrt(0.5))
    assert lr_at(500, 1.0, 100, "wsd", 0, frac=1.0, **kw) == pytest.approx(0.0)
    assert lr_at(500, 1.0, 100, "wsd", 0, frac=0.9, min_ratio=0.1, decay_frac=0.2, shape="linear") == \
        pytest.approx(0.1 + 0.9 * 0.5)
    assert lr_at(500, 1.0, 100, "wsd", 0, frac=None, **kw) == 1.0
    assert ema_tag(0.999) == "ema_0.999" and guide_tag(0.0625) == "guide_f0.0625"


# ----------------------------------------------------------------------------- REPA + D4
def test_repa_targets_follow_dihedral():
    n, g, d, T = 3, 4, 5, 8
    feats = torch.randn(n, g * g, d).half()
    rt = RepaTargets(feats, T, "cpu")
    rows = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8 + 3, 16 + 6])
    out = rt.get(rows)
    for j, r in enumerate(rows.tolist()):
        i, k = divmod(r, T)
        grid = feats[i].float().T.reshape(1, d, g, g)
        want = dihedral(grid, k).reshape(d, g * g).T
        assert torch.equal(out[j].float(), want), (r, k)


def test_repa_batcher_consistent_and_balanced():
    """Latente, etiqueta y objetivo REPA del MISMO parche/vista; distribución por clase = LatentStore."""
    from luadgen.models.train_utils import LatentStore, RepaBatcher

    T, n_p = 8, 30
    lab_p = torch.cat([torch.zeros(20), torch.ones(8), torch.full((2,), 2)]).long()  # desbalanceado
    y = lab_p.repeat_interleave(T)
    x = torch.zeros(n_p * T, 4, 32, 32).half()
    x[:, 0, 0, 0] = torch.arange(n_p * T).half()  # cada latente "recuerda" su fila
    feats = torch.zeros(n_p, 16, 3).half()
    feats[:, :, 0] = torch.arange(n_p).half().view(-1, 1)  # cada feature "recuerda" su parche
    feats[:, :, 1] = torch.arange(16).half()  # ... y su posición en la rejilla
    st = LatentStore(x, y, "cpu", num_classes=3, class_power=0.0)
    b = RepaBatcher(st, RepaTargets(feats, T, "cpu"), batch=64, seed=0)
    seen = []
    for _ in range(60):
        xb, yb, tg = b.next()
        rows = xb[:, 0, 0, 0].round().long()
        assert torch.equal(y[rows], yb)
        assert torch.equal(tg[:, 0, 0].round().long(), rows // T)  # mismo parche
        for j in range(4):  # rejilla transformada por la D4 de esa fila
            g = torch.arange(16.0).view(1, 1, 4, 4)
            assert torch.equal(tg[j, :, 1], dihedral(g, int(rows[j] % T)).flatten().half())
        seen.append(yb)
    b.close()
    frac = torch.bincount(torch.cat(seen), minlength=3).float() / (60 * 64)
    assert torch.allclose(frac, torch.full((3,), 1 / 3), atol=0.03)


def test_dir_loss_bounded_gradient_at_zero_output():
    class Zero(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(()))

        def forward(self, x, t, y):
            return self.w * x

    net = Zero()
    obj = FlowObjective(dir_loss_weight=1.0)
    obj.loss(net, torch.randn(4, 4, 32, 32), torch.zeros(4, dtype=torch.long)).backward()
    assert torch.isfinite(net.w.grad) and net.w.grad.abs() < 1e4  # coseno exacto: ~1e8


def test_latent_store_returns_row_index():
    from luadgen.models.train_utils import LatentStore

    y = torch.arange(40) % 4
    x = torch.zeros(40, 4, 32, 32).half()
    x[:, 0, 0, 0] = torch.arange(40).half()
    st = LatentStore(x, y, "cpu", num_classes=4, class_power=0.0)
    xb, yb, idx = st.sample(64, return_idx=True)
    assert torch.equal(xb[:, 0, 0, 0].long(), idx) and torch.equal(y[idx], yb)


# ----------------------------------------------------------------------------- autoguidance
def test_autoguidance_formula_and_nfe():
    class Toy(nn.Module):
        def __init__(self, a):
            super().__init__()
            self.a = a

        def forward(self, x, t, y):
            return self.a * x + y.float().view(-1, 1, 1, 1)

    x, t, y = torch.randn(2, 4, 2, 2), torch.rand(2), torch.tensor([1, 2])
    main, guide = Toy(2.0), Toy(0.5)
    spec = GuidanceSpec.make(2.5, guide=guide, guide_name="guide_f0.125")
    out = guided_forward(main, x, t, y, spec, NC, sigma=1.0, tau=0.5)
    c, gg = main(x, t, y), guide(x, t, y)
    assert torch.allclose(out, gg + 2.5 * (c - gg)) and spec.net_evals == 2
    s1 = GuidanceSpec.make(1.0, guide=guide)
    assert torch.equal(guided_forward(main, x, t, y, s1, NC, 1.0, 0.5), c) and s1.net_evals == 1
    assert spec.describe()["autoguide"] == "guide_f0.125"
    with pytest.raises(ValueError):
        GuidanceSpec.make(2.0, cads=(0.1,), guide=guide)


# ----------------------------------------------------------------------------- selección en val
def test_selection_stages_v2(tmp_path):
    sv = _load_script("select_on_val")
    d = tmp_path / "ck"
    d.mkdir()
    for f in ("ema", "ema_0.999", "ema_0.9999", "model", "guide_f0.25", "guide_f0.0625", "guide_f0.125"):
        (d / f"{f}.safetensors").write_bytes(b"")
    assert sv.weight_variants(str(d)) == ["ema", "ema_0.999", "ema_0.9999"]
    assert sv.guide_variants(str(d)) == ["guide_f0.0625", "guide_f0.125", "guide_f0.25"]
    assert sv.weight_variants(str(tmp_path / "nada")) == [] and sv.guide_variants(str(d / "ema.safetensors")) == []
    ge = sv.stage_e("dit", sv.weight_variants(str(d)))
    assert [c["weights"] for c in ge] == ["ema", "ema_0.999", "ema_0.9999"] and all(c["cfg"] == 1.0 for c in ge)
    base = {"stage": "C", "weights": "ema_0.999", "solver": "dpm++", "steps": 10, "cfg": 1.5,
            "interval": [0.3, 2.0], "cads": [0.1, 0.6, 0.9]}
    gd = sv.stage_d(base, ["guide_f0.125"])
    assert len(gd) == len(sv.STAGE_D_W)
    assert all("interval" not in c and "cads" not in c and c["weights"] == "ema_0.999" for c in gd)
    cli = sv.to_cli("dit", gd[1])
    assert cli[-4:] == ["--weights", "ema_0.999", "--guide", "guide_f0.125"]
    assert "--weights" not in sv.to_cli("dit", {"solver": "dpm++", "steps": 10, "cfg": 1.0, "weights": "ema"})
    b = sv.stage_b({"weights": "ema_0.9999", "solver": "heun", "steps": 10})
    assert all(c["weights"] == "ema_0.9999" for c in b)
    assert sv.config_of({**gd[0], "idx": 3, "fid": 1.0}) == gd[0]
    # v1 sin ficheros extra: rejilla idéntica a la de v6.1
    assert "weights" not in sv.stage_a("dit")[0]


def test_selection_dry_run_v2(tmp_path, capsys):
    sv = _load_script("select_on_val")
    d = tmp_path / "ck"
    d.mkdir()
    for f in ("ema", "ema_0.999", "guide_f0.125"):
        (d / f"{f}.safetensors").write_bytes(b"")
    sv.main(["--model", "dit", "--ckpt", str(d), "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    stages = [c["stage"] for c in out["grid"]]
    assert stages[:2] == ["E", "E"] and stages[-1] == "D" and stages.count("D") == len(sv.STAGE_D_W)


# ----------------------------------------------------------------------------- GAN v2 (LeCam)
def test_lecam_reg_matches_paper_formula():
    from luadgen.models.gan.trainer import lecam_reg

    dr, df = torch.tensor([1.0, -0.5, 2.0]), torch.tensor([-1.0, 0.3])
    ema = torch.tensor([0.8, -0.2])  # (α_R, α_F)
    want = torch.relu(dr - (-0.2)).pow(2).mean() + torch.relu(0.8 - df).pow(2).mean()
    assert torch.allclose(lecam_reg(dr, df, ema), want)


def test_early_stop_decide_with_phikon_key():
    from luadgen.models.gan.early_stop import decide

    h = [{"kimg": 602, "fid_intra_official": 100, "fd_phikon_intra_official": 50, "recall_global": 0.1},
         {"kimg": 627, "fid_intra_official": 90, "fd_phikon_intra_official": 55, "recall_global": 0.1},
         {"kimg": 652, "fid_intra_official": 120, "fd_phikon_intra_official": 40, "recall_global": 0.12}]
    kw = dict(patience=1000, min_rel=0.01, recall_margin=0.10, min_kimg=0)
    assert decide(h, **kw)["best"]["kimg"] == 627
    assert decide(h, **kw, key="fd_phikon_intra_official")["best"]["kimg"] == 652


def test_gan_finetune_lecam_from_v1_state_cpu(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_gan import tiny_cfg

    from luadgen.models.gan.trainer import train as gtrain

    base = tiny_cfg(tmp_path)
    gtrain(base, random_data=24)  # "v1": 2 pasos, 0.004 kimg
    v2 = tiny_cfg(tmp_path)
    v2["model"]["name"] = "gan_v2_test"
    v2["train"].update(max_steps=4, init_from=str(tmp_path / "ckpt" / "gan_test"),
                       lecam={"weight": 0.3, "ema_decay": 0.99})
    s = gtrain(v2, random_data=24)
    assert s["steps"] == 4 and s["kimg"] == pytest.approx(0.008) and s["init_kimg"] == pytest.approx(0.004)
    assert s["lecam"] == {"weight": 0.3, "ema_decay": 0.99} and s["train_minutes"] < 1
    st = torch.load(tmp_path / "ckpt" / "gan_v2_test" / "train_state.pt", weights_only=True)
    assert st["lecam_ema"].shape == (2,) and json.loads(st["init_info"])["init_kimg"] == pytest.approx(0.004)
    recs = [json.loads(x) for x in (tmp_path / "logs" / "gan_v2_test" / "metrics.jsonl").read_text().splitlines()]
    assert all("lecam_reg" in r for r in recs) and any(r["lecam_reg"] > 0 for r in recs)
    v2["train"]["max_steps"] = 6
    assert gtrain(v2, resume=True, random_data=24)["steps"] == 6  # reanuda el propio v2, no init_from


def test_v2_configs_load():
    from luadgen.utils.common import load_config

    d = load_config(ROOT / "configs" / "dit_v2.yaml")
    assert d["model"]["name"] == "dit_v2" and d["model"]["objective"]["repa_weight"] == 0.5
    f = load_config(ROOT / "configs" / "flow_v2.yaml")
    assert f["model"]["name"] == "flow_v2" and f["train"]["lr_schedule"] == "wsd"
    g = load_config(ROOT / "configs" / "gan_v2.yaml")  # hereda gan.yaml → default.yaml
    assert g["model"]["name"] == "gan_v2" and g["model"]["disc"]["num_discs"] == 4
    assert g["train"]["early_stop"]["criterion"] == "fd_phikon" and g["train"]["lr_g"] == 2e-4
    assert g["paths"]["ckpt"].endswith("ckpt")


# ----------------------------------------------------------------------------- bucle (GPU, cerrojo)
@pytest.fixture(scope="module")
def gpu_lock_v2():
    if not torch.cuda.is_available():
        pytest.skip("sin CUDA")
    from luadgen.utils.common import gpu_lock

    with gpu_lock("pytest_v2") as lk:
        yield lk


def test_train_loop_v2_emas_guides_repa_resume(tmp_path, gpu_lock_v2):
    from luadgen.models.train_utils import train

    sys.path.insert(0, str(ROOT / "tests"))
    from test_models import DummyVAE

    cfg = {"seed": 0, "model": {"kind": "dit", "name": "dv2", "net": {"type": "dit", **V2},
                                "objective": {"t_sampling": "logit_normal", "dir_loss_weight": 1.0,
                                              "repa_weight": 0.5},
                                "sampler": {"steps": 2, "cfg": 1.0, "batch": 4, "solver": "dpm++"}},
           "latent": {"vae": "stabilityai/sd-vae-ft-ema", "scale": 0.18215},
           "classes": ["lepidic", "acinar", "papillary", "micropapillary", "solid", "cribriform"],
           "paths": {"ckpt": str(tmp_path / "ckpt"), "logs": str(tmp_path / "logs"),
                     "cache": str(tmp_path / "cache"), "work": str(tmp_path / "work")},
           "train": {"batch_size": 8, "grad_accum": 1, "max_steps": 6, "log_every": 3, "ckpt_every": 3,
                     "preview_every": 0, "warmup_steps": 2, "class_power": 0.0, "lr_schedule": "wsd",
                     "max_minutes": 30, "ema_decay": 0.9995, "ema_extra_decays": [0.999, 0.9999],
                     "guide_snapshots": {"fractions": [0.0], "ema": 0.999}, "repa": {"T": 8}}}
    s1 = train(cfg, random_latents=256)
    ck = tmp_path / "ckpt" / "dv2"
    assert s1["steps"] == 6 and s1["ema_weights"] == ["ema", "ema_0.999", "ema_0.9999"]
    assert (ck / "ema_0.999.safetensors").exists() and (ck / "ema_0.9999.safetensors").exists()
    assert (ck / "guide_f0.safetensors").exists() and "guide_f0" in s1["guides"]
    assert s1["guides"]["guide_f0"]["step"] == 0
    recs = [json.loads(line) for line in (tmp_path / "logs" / "dv2" / "metrics.jsonl").read_text().splitlines()]
    assert {"loss_mse", "loss_dir", "loss_repa"} <= set(recs[-1])
    cfg["train"]["max_steps"] = 9
    s2 = train(cfg, resume=True, random_latents=256)
    assert s2["steps"] == 9 and s2["guides"]["guide_f0"]["step"] == 0  # el guía no se reescribe
    gen = get_generator_class("dit").from_checkpoint(str(ck), "cuda", weights="ema_0.999")
    gen.vae = DummyVAE()
    out = gen.sample(torch.tensor([0, 5]), steps=2, cfg=2.0, solver="dpm++", guide="guide_f0")
    assert out.shape == (2, 3, 256, 256) and gen.last_guidance.net_evals == 4
