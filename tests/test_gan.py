"""Tests de la GAN (Projected GAN / FastGAN-lite). CPU, redes diminutas, sin descargas.

Los tests CUDA toman `gpu_lock` una sola vez por sesión (fixture) y se saltan si no
hay GPU.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from luadgen.models import get_generator_class, load_generator
from luadgen.models.base import Generator
from luadgen.models.gan import GANGenerator, sample_z
from luadgen.models.gan.diffaug import diff_augment, rand_cutout, rand_translation
from luadgen.models.gan.discriminator import ProjectedDiscriminator
from luadgen.models.gan.networks_fastgan import FastGANGenerator
from luadgen.models.gan.trainer import ImageStore, ckpt_config, dihedral_gpu, train

CLASSES = ["lepidic", "acinar", "papillary", "micropapillary", "solid", "cribriform"]
NC = len(CLASSES)
TINY_NET = {"type": "fastgan_lite", "z_dim": 32, "ngf": 8, "img_resolution": 256}


def tiny_cfg(tmp_path) -> dict:
    return {"seed": 0, "classes": CLASSES,
            "model": {"kind": "gan", "name": "gan_test", "net": dict(TINY_NET),
                      "disc": {"pretrained": False, "cout": 8, "cmap_dim": 8, "embedding_dim": 8},
                      "sampler": {"truncation": None, "batch": 4}},
            "paths": {"ckpt": str(tmp_path / "ckpt"), "logs": str(tmp_path / "logs"),
                      "work": str(tmp_path), "cache": str(tmp_path / "cache")},
            "train": {"device": "cpu", "batch_size": 2, "batch_gpu": 2, "max_steps": 2,
                      "log_every": 1, "preview_kimg": 0.002, "preview_per_class": 1,
                      "ckpt_kimg": 0.002, "amp": "none", "channels_last": False}}


def tiny_gen(seed: int = 0) -> GANGenerator:
    torch.manual_seed(seed)
    cfg = {"kind": "gan", "name": "gan_test", "net": dict(TINY_NET), "num_classes": NC,
           "classes": CLASSES, "sampler": {"batch": 4}}
    return GANGenerator.from_config(cfg).eval()


# ----------------------------------------------------------------------------- redes
def test_generator_shapes_and_params():
    G = FastGANGenerator(z_dim=32, ngf=8, num_classes=NC)
    x = G(torch.randn(3, 32), torch.tensor([0, 3, 5]))
    assert x.shape == (3, 3, 256, 256) and torch.isfinite(x).all()
    # tamaño oficial (ngf 128): ~81.6M parámetros
    assert 80e6 < sum(p.numel() for p in FastGANGenerator(ngf=128).parameters()) < 83e6


def test_conditional_output_per_class():
    gen = tiny_gen()
    z = torch.randn(1, 32).repeat(NC, 1)
    out = gen.generate(torch.arange(NC), z=z)
    assert out.shape == (NC, 3, 256, 256)
    for i in range(NC):  # misma z, distinta clase → distinta imagen
        for j in range(i + 1, NC):
            assert (out[i] - out[j]).abs().mean() > 1e-4
    # determinista en eval con z fija
    assert torch.equal(out, gen.generate(torch.arange(NC), z=z))


def test_discriminator_shapes_and_frozen_features():
    D = ProjectedDiscriminator(num_classes=NC, pretrained=False, cout=8, cmap_dim=8, embedding_dim=8)
    D.train()
    assert not D.feature_network.training
    assert all(not p.requires_grad for p in D.feature_network.parameters())
    x = torch.randn(2, 3, 256, 256, requires_grad=True)
    feats = D.features(x)
    assert [tuple(f.shape[1:]) for f in feats.values()] == [(8, 128, 128), (8, 64, 64),
                                                            (16, 32, 32), (32, 16, 16)]
    logits = D.heads(feats, torch.tensor([1, 4]))
    assert logits.shape == (2, 4 * 25)  # 4 mini-D × 5×5 logits
    logits.mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0  # el gradiente llega a la imagen
    # condicionamiento: misma imagen, clase distinta → logits distintos
    D.eval()
    with torch.no_grad():
        f = D.feature_network(torch.randn(1, 3, 256, 256))
        assert not torch.allclose(D.heads(f, torch.tensor([0])), D.heads(f, torch.tensor([5])))


def test_diffaugment():
    x = torch.rand(4, 3, 64, 64) + 1.0  # sin ceros
    assert diff_augment(x).shape == x.shape
    t = rand_translation(x, 0.125)
    assert t.shape == x.shape and set(torch.unique(t[t < 1]).tolist()) <= {0.0}
    c = rand_cutout(x, 0.25)
    zeros = (c == 0).all(1).flatten(1).sum(1)
    assert (zeros > 0).all() and (zeros <= 16 * 16).all()


def test_dihedral_gpu_is_permutation():
    x = torch.randint(0, 255, (16, 3, 8, 8), dtype=torch.uint8)
    y = dihedral_gpu(x)
    assert y.shape == x.shape
    for i in range(16):
        assert torch.equal(torch.sort(x[i].flatten()).values, torch.sort(y[i].flatten()).values)
        cands = [torch.rot90(x[i].flip(2) if f else x[i], k, (1, 2)) for k in range(4) for f in (0, 1)]
        assert any(torch.equal(y[i], c) for c in cands)


def test_image_store_balanced_sampling():
    store = ImageStore.random(60, "cpu", NC, class_power=0.0, dihedral=True, seed=1)
    x, y = store.sample(8)
    assert x.shape == (8, 3, 256, 256) and x.dtype == torch.float32
    assert -1.0 <= x.min() and x.max() <= 1.0 and y.max() < NC
    assert np.allclose(store.class_p, 1 / NC)


# ----------------------------------------------------------------------------- contrato
def test_contract_sample_uint8_cpu_and_reproducible():
    gen = tiny_gen()
    assert isinstance(gen, Generator) and get_generator_class("gan") is GANGenerator
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 0])  # > max_batch=4 → troceado
    g1 = torch.Generator().manual_seed(7)
    a = gen.sample(labels, steps=50, cfg=3.0, generator=g1, solver="heun")  # se ignoran
    assert a.dtype == torch.uint8 and a.device.type == "cpu" and a.shape == (7, 3, 256, 256)
    b = gen.sample(labels, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_truncation():
    z = sample_z(4096, 8, torch.Generator().manual_seed(0), "cpu", truncation=0.7)
    assert z.abs().max() <= 0.7 + 1e-5 and z.std() > 0.3
    gen = tiny_gen()
    assert gen.sample(torch.tensor([0, 1]), truncation=0.5).shape == (2, 3, 256, 256)


def test_safetensors_roundtrip_and_registry(tmp_path):
    from safetensors.torch import save_file

    gen = tiny_gen(seed=3)
    # el G en train mueve u/v de spectral norm y stats de BN → estado no trivial
    gen.net.train()
    gen.net(torch.randn(4, 32), torch.arange(4))
    gen.net.eval()
    d = tmp_path / "gan_test"
    d.mkdir()
    save_file({k: v.contiguous() for k, v in gen.net.state_dict().items()}, str(d / "ema.safetensors"))
    cfg = tiny_cfg(tmp_path)
    (d / "config.json").write_text(json.dumps(ckpt_config(cfg, 10, 640)), encoding="utf-8")
    z = torch.randn(NC, 32)
    ref = gen.generate(torch.arange(NC), z=z)
    for fuse in (False, True):
        g2 = GANGenerator.from_checkpoint(str(d), "cpu", fuse=fuse)
        assert torch.allclose(g2.generate(torch.arange(NC), z=z), ref, atol=1e-5), fuse
    g3 = load_generator(str(d), device="cpu")  # kind inferido de config.json
    assert isinstance(g3, GANGenerator) and g3.fused
    assert torch.allclose(g3.generate(torch.arange(NC), z=z), ref, atol=1e-5)


# ----------------------------------------------------------------------------- entrenamiento
def test_train_smoke_resume_cpu(tmp_path):
    cfg = tiny_cfg(tmp_path)
    s = train(cfg, random_data=24)
    assert s["steps"] == 2 and s["stop_reason"] == "max_steps"
    ck = tmp_path / "ckpt" / "gan_test"
    for f in ("ema.safetensors", "G.safetensors", "D.safetensors", "train_state.pt", "config.json"):
        assert (ck / f).exists(), f
    logs = tmp_path / "logs" / "gan_test"
    recs = [json.loads(line) for line in (logs / "metrics.jsonl").read_text().splitlines()]
    assert {"step", "kimg", "loss_G", "loss_D_real", "loss_D_fake", "img_s", "vram_peak_gb",
            "elapsed_min"} <= set(recs[0])
    assert list(logs.glob("samples_kimg*.png"))
    cfg["train"]["max_steps"] = 4
    s2 = train(cfg, resume=True, random_data=24)
    assert s2["steps"] == 4 and abs(s2["kimg"] - 0.008) < 1e-9
    gen = load_generator(str(ck), device="cpu")
    assert gen.sample(torch.tensor([0, 5])).shape == (2, 3, 256, 256)


# ----------------------------------------------------------------------------- parada temprana
def _row(kimg, fid, rec=0.5):
    return {"kimg": kimg, "fid_intra_official": fid, "recall_global": rec}


def test_early_stop_decide_rules():
    from luadgen.models.gan.early_stop import decide

    kw = dict(patience=2, min_rel=0.01, recall_margin=0.10, min_kimg=0)
    h = [_row(50, 100), _row(100, 80), _row(150, 79.5), _row(200, 85)]
    d = decide(h, **kw)  # 79.5 no mejora un 1 % a 80 → no cuenta como mejora
    assert d["best"]["kimg"] == 100 and d["bad"] == 2 and d["stop"]
    assert not decide(h, **{**kw, "min_kimg": 300})["stop"]  # nunca antes de min_kimg
    # colapso: FID baja pero el recall cae > margen respecto al mejor visto → inadmisible
    h2 = [_row(50, 100, 0.6), _row(100, 70, 0.4)]
    d2 = decide(h2, **kw)
    assert d2["best"]["kimg"] == 50 and d2["bad"] == 1 and not d2["stop"]
    assert decide([], **kw) == {"best": None, "bad": 0, "stop": False, "best_recall_seen": -np.inf}


def test_train_early_stop_integration_cpu(tmp_path, monkeypatch):
    """Evalúa tras cada ckpt, guarda best/, para por paciencia, excluye el tiempo de evaluación
    del presupuesto y reanuda el historial (evaluate() simulado: sin Inception ni datos reales)."""
    import time as _time

    from luadgen.models.gan import early_stop as ES

    fids = iter([100.0, 90.0, 95.0, 96.0, 97.0, 98.0])
    calls = []

    def fake_eval(self, G_ema, gen_config, step, kimg, train_minutes):
        calls.append(step)
        _time.sleep(0.6)  # "evaluación lenta": no debe contar en train_minutes
        return {"step": step, "kimg": kimg, "train_minutes": train_minutes,
                "fid_intra_official": next(fids), "fid_global": 0.0, "precision_global": 0.5,
                "recall_global": 0.5, "seconds_eval": 0.6}

    monkeypatch.setattr(ES.ValEarlyStopper, "evaluate", fake_eval)
    cfg = tiny_cfg(tmp_path)
    cfg["train"].update(preview_kimg=0, early_stop={"enabled": True, "allow_random_data": True,
                                                    "patience": 2, "min_kimg": 0})
    ck = tmp_path / "ckpt" / "gan_test"
    t0 = _time.perf_counter()
    s1 = train(cfg, random_data=24)  # 2 pasos → evals en step 1 y 2 (el final no repite)
    wall = _time.perf_counter() - t0
    assert calls == [1, 2] and s1["early_stop"]["best_kimg"] == pytest.approx(0.004)
    assert s1["train_minutes"] * 60 <= wall - 1.1  # los 1.2 s de "evaluación" excluidos
    assert json.loads((ck / "best" / "config.json").read_text())["step"] == 2
    cfg["train"]["max_steps"] = 50
    s2 = train(cfg, resume=True, random_data=24)  # reanuda: 2 evals previas, sin re-evaluar step 2
    assert calls == [1, 2, 3, 4] and s2["stop_reason"] == "early_stop" and s2["steps"] == 4
    st = json.loads((ck / "early_stop.json").read_text())
    assert [r["step"] for r in st["history"]] == [1, 2, 3, 4] and st["stop"] and st["best"]["step"] == 2
    assert load_generator(str(ck / "best"), device="cpu").sample(torch.tensor([0])).shape == (1, 3, 256, 256)
    # desactivada por defecto en smoke con datos aleatorios
    cfg2 = tiny_cfg(tmp_path / "b")
    cfg2["train"]["early_stop"] = {"enabled": True}
    assert "early_stop" not in train(cfg2, random_data=24)


# ----------------------------------------------------------------------------- CUDA
@pytest.fixture(scope="session")
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("sin CUDA")
    from luadgen.utils.common import gpu_lock

    with gpu_lock("gan_pytest"):
        old = os.environ.get("LUAD_GPU_LOCK_DISABLE")
        os.environ["LUAD_GPU_LOCK_DISABLE"] = "1"  # ya tenemos el cerrojo: evita re-entrada
        try:
            yield torch.device("cuda")
        finally:
            if old is None:
                os.environ.pop("LUAD_GPU_LOCK_DISABLE", None)
            else:
                os.environ["LUAD_GPU_LOCK_DISABLE"] = old


def test_cuda_bf16_sampling_matches_contract(gpu):
    gen = tiny_gen().to(gpu)
    gen.net.to(memory_format=torch.channels_last)
    out = gen.sample(torch.arange(NC), generator=torch.Generator(device=gpu).manual_seed(0))
    assert out.dtype == torch.uint8 and out.device.type == "cpu" and out.shape == (NC, 3, 256, 256)
    gen.amp_dtype = None  # fp32
    z = torch.randn(NC, 32, device=gpu)
    a = gen.generate(torch.arange(NC), z=z)
    gen.amp_dtype = torch.bfloat16
    b = gen.generate(torch.arange(NC), z=z)
    assert (a - b).abs().mean() < 0.05
