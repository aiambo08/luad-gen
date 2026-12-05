"""Tests de la línea 1 de la Etapa 4 (src/luadgen/eval/calibration.py)."""
from __future__ import annotations

import numpy as np
import pytest

from luadgen.eval import calibration as Cal

C = 6
D = 16


def _data(n_groups=30, per=40, seed=0, group_shift=1.0):
    """Features gaussianas con efecto de grupo (lámina) y de clase: los grupos comparten un desplazamiento."""
    rng = np.random.default_rng(seed)
    f, y, g = [], [], []
    cls_mu = rng.normal(0, 3, (C, D))
    for gi in range(n_groups):
        mu_g = rng.normal(0, group_shift, D)
        for c in rng.choice(C, size=3, replace=False):
            f.append(cls_mu[c] + mu_g + rng.normal(0, 1, (per, D)))
            y += [c] * per
            g += [f"G{gi}"] * per
    return np.concatenate(f).astype(np.float32), np.array(y), np.array(g)


def test_stratified_idx_caps_and_pool():
    rng = np.random.default_rng(0)
    y = np.array([0] * 10 + [1] * 3)
    idx = Cal.stratified_idx(y, 5, rng)
    assert (y[idx] == 0).sum() == 5 and (y[idx] == 1).sum() == 3
    pool = np.arange(13) >= 5
    idx = Cal.stratified_idx(y, {0: 2, 1: 1}, rng, pool=pool)
    assert pool[idx].all() and len(idx) == 3 and len(np.unique(idx)) == 3


def test_half_split_grouped_is_group_disjoint_and_balanced():
    _, y, g = _data()
    rng = np.random.default_rng(1)
    a, b = Cal.half_split(y, g, rng)
    assert not (set(g[a]) & set(g[b]))
    for c in range(C):
        fr = (a & (y == c)).sum() / (y == c).sum()
        assert 0.15 < fr < 0.85
    a2, b2 = Cal.half_split(y, None, rng)
    assert (a2 ^ b2).all()
    for c in range(C):
        assert abs((a2 & (y == c)).sum() - (b2 & (y == c)).sum()) <= 1
    assert set(g[a2]) & set(g[b2])  # no agrupado: comparte grupos


def test_ungrouped_floor_is_optimistic_with_group_effect():
    """Con efecto de lámina, dos mitades que comparten láminas parecen más cercanas que val vs test."""
    vf, vy, vg = _data(seed=1)
    tf, ty, tg = _data(seed=2)
    vg = np.char.add("V", vg)
    r = Cal.floor_grouping((vf, vy, vg), (tf, ty, tg), n_per_class=60, repeats=3, seed=0, k=3, kid_subsets=3)
    p = r["paired"]["testA_vs_testB_ungrouped_minus_val"]["mean_official"]["fid"]
    assert p["ratio_mean"] < 0.9 and p["frac_reps_lower"] == 1.0
    assert set(r["conditions"]) == set(Cal.FLOOR_CONDS)


def test_n_sweep_shapes_and_rank_stability():
    tf, ty, _ = _data(seed=3)
    rng = np.random.default_rng(4)
    src = {"floor": _data(seed=5)[:2]}
    for i, s in enumerate([0.0, 0.5, 1.0, 2.0]):  # calidad decreciente y clara
        f, y, _ = _data(seed=10 + i)
        src[f"m{i}"] = (f + rng.normal(s, 0.3, (1, D)).astype(np.float32), y)
    sw = Cal.n_sweep((tf, ty), src, ns=(20, 40), repeats=3, seed=0, k=3, kid_subsets=2)
    assert sw["values"]["fid"].shape == (3, 2, 5)
    assert sw["n_eff"]["m0@20"]["lepidic"] == 20
    summ = Cal.sweep_summary(sw)
    assert set(summ["official_mean"]["fid"]) == set(src)
    rs = Cal.rank_stability({"a": sw, "b": sw}, "fid")
    assert rs["models"] == ["m0", "m1", "m2", "m3"]
    assert rs["across_n"]["a"]["20->40"]["median"] > 0.6
    assert rs["across_spaces"]["20"]["a|b"]["median"] == pytest.approx(1.0)
    fr = Cal.floor_ratios(sw)
    assert fr["fid"]["m3"]["40"] > fr["fid"]["m0"]["40"]


def test_kendall_tau_nan_handling():
    assert Cal.kendall_tau(np.array([1., 2, 3]), np.array([1., 2, 3])) == pytest.approx(1.0)
    assert np.isnan(Cal.kendall_tau(np.array([1., np.nan]), np.array([1., 2])))


def test_leak_inflation():
    def mk(v):
        return {"spaces": {"inception": {"sweep": {
            "official_mean": {"fid": {"floor": {"200": {"mean": v}}}},
            "per_class_mean": {"fid": {"floor": {"200": {"lepidic": v}}}}}}}}
    r = Cal.leak_inflation(mk(50.0), mk(100.0), metrics=["fid"])
    assert r["inception"]["fid"]["ratio_leaky_over_slide"] == pytest.approx(0.5)


def test_cmmd_reference_behaviour():
    from luadgen.eval import metrics as M

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 32))
    assert M.cmmd(x, x) == pytest.approx(0.0, abs=1e-9)
    same = M.cmmd(x[:150], x[150:], unbiased=True)
    shifted = M.cmmd(x, x + rng.normal(0, 1.5, (1, 32)))
    assert abs(same) < 0.5 and shifted > 5 * max(abs(same), 1e-3)
    # escala de referencia: kernel gaussiano sigma=10 sobre vectores unitarios ⇒ MMD² ≤ 2·(1−e^{-2/200})·1000
    assert shifted <= 2 * (1 - np.exp(-2 / 200)) * 1000 + 1e-9


def test_rank_stability_metric_per_space_and_cmmd_in_sweep():
    tf, ty, _ = _data(seed=3)
    src = {"floor": _data(seed=5)[:2]}
    for i, s in enumerate([0.0, 1.0, 2.0]):
        f, y, _ = _data(seed=20 + i)
        src[f"m{i}"] = (f + s, y)
    sw_c = Cal.n_sweep((tf, ty), src, ns=(20, 40), repeats=2, seed=0, k=3, kid_subsets=2, with_cmmd=True)
    sw_f = Cal.n_sweep((tf, ty), src, ns=(20, 40), repeats=2, seed=0, k=3, kid_subsets=2)
    assert np.isfinite(sw_c["values"]["cmmd"]).all() and np.isnan(sw_f["values"]["cmmd"]).all()
    rs = Cal.rank_stability({"clip": sw_c, "inception": sw_f}, {"clip": "cmmd", "inception": "fid"})
    assert set(rs["across_n"]) == {"clip", "inception"}
    assert -1.0 <= rs["across_spaces"]["40"]["clip|inception"]["median"] <= 1.0
    rs2 = Cal.rank_stability({"clip": sw_c, "inception": sw_f}, "cmmd")  # inception sin CMMD: se omite
    assert list(rs2["across_n"]) == ["clip"]


def test_new_extractors_registered():
    from luadgen.eval import features as Fe

    for n in ("clip", "hoptimus0", "phikon2"):
        assert n in Fe._EXTRACTORS
    assert Fe.ClipL14.size == 336 and Fe.ClipL14.interp == "bicubic"
