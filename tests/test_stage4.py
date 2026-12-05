"""Tests de la Etapa 4 (docs/PLAN_ETAPA4.md §0.3): subconjuntos anidados por grupo, carga de latentes de un
subconjunto, normalización por canal, bootstrap agrupado y Holm."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from luadgen.data import subsets as S
from luadgen.eval import bootstrap as B
from luadgen.models.train_utils import LatentStore, RepaTargets, latent_channel_stats

C = 6


def _fake_meta(n_groups=120, seed=0):
    """Meta sintética: grupos Da con 1–3 clases y tamaños desiguales (como ANORAK)."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        cls = rng.choice(C, size=rng.integers(1, 4), replace=False)
        for c in cls:
            rows += [(f"Da{g:03d}", int(c))] * int(rng.integers(5, 120))
    return pd.DataFrame(rows, columns=["case_id", "label"])


def test_subsets_nested_grouped_and_close_to_target():
    meta = _fake_meta()
    subs = S.build_nested_subsets(meta, (0.1, 0.25, 0.5), seed=1234, n_classes=C)
    keys = list(subs)
    assert keys == ["0.10", "0.25", "0.50"]
    full = meta.groupby("label").size()
    prev = set()
    for k in keys:
        cases = set(subs[k]["cases"])
        assert prev <= cases  # anidados
        prev = cases
        frac = meta[meta.case_id.isin(cases)].groupby("label").size() / full
        assert np.all(np.abs(frac.to_numpy() - float(k)) < 0.08), (k, frac.round(3).tolist())
    # determinista con la semilla, distinto con otra
    assert S.build_nested_subsets(meta, (0.1, 0.25, 0.5), seed=1234, n_classes=C) == subs
    assert S.build_nested_subsets(meta, (0.1, 0.25, 0.5), seed=7, n_classes=C) != subs


def test_subsets_respect_merged_groups():
    meta = _fake_meta(60, seed=1)
    merged = {"Da000": ["Da000", "Da001", "Da002"]}
    subs = S.build_nested_subsets(meta, (0.1, 0.5), seed=3, n_classes=C, merged_groups=merged)
    for s in subs.values():
        inside = {"Da000", "Da001", "Da002"} & set(s["cases"])
        assert inside in (set(), {"Da000", "Da001", "Da002"})  # un grupo fusionado entra entero o no entra


def test_latent_rows():
    r = S.latent_rows(np.array([0, 3]), 8)
    assert r.tolist() == list(range(8)) + list(range(24, 32))


def _write_patch_dir(tmp_path, meta):
    meta = meta.copy()
    meta.insert(0, "idx", np.arange(len(meta)))
    meta.to_csv(tmp_path / "train_meta.csv", index=False)
    cases = sorted(meta.case_id.unique()) + ["Da999"]  # un caso del split sin parches (como en ANORAK)
    (tmp_path / "splits.json").write_text(json.dumps(
        {"splits": {"train": cases}, "sha256": {"train": S.sha256_of_cases(cases)}, "merged_groups": {}}))
    return meta


def test_write_and_load_subset_indices(tmp_path):
    meta = _write_patch_dir(tmp_path, _fake_meta(50, seed=2))
    classes = [f"c{i}" for i in range(C)]
    doc = S.write_subsets(tmp_path, classes, (0.25, 0.5), seed=5)
    idx25 = S.load_subset_indices(tmp_path, 0.25)
    idx50 = S.load_subset_indices(tmp_path, "0.50")
    assert set(idx25) <= set(idx50)
    assert len(idx25) == doc["subsets"]["0.25"]["n_patches"]
    assert set(meta.case_id.iloc[idx25]) == set(doc["subsets"]["0.25"]["cases"])
    assert len(S.load_subset_indices(tmp_path, 1.0)) == len(meta)
    with pytest.raises(KeyError):
        S.load_subset_indices(tmp_path, 0.1)
    # manipular la lista de casos rompe el SHA-256
    d = json.loads((tmp_path / S.SUBSETS_FILE).read_text())
    d["subsets"]["0.25"]["cases"].append("Da999")
    (tmp_path / S.SUBSETS_FILE).write_text(json.dumps(d))
    with pytest.raises(RuntimeError):
        S.load_subset_indices(tmp_path, 0.25)


def test_latent_store_rows_and_repa_alignment(tmp_path):
    T, n = 8, 10
    d = tmp_path / "latents"
    d.mkdir()
    x = np.arange(n * T, dtype=np.float16)[:, None, None, None] * np.ones((1, 4, 2, 2), np.float16)
    np.save(d / "train_latents.npy", x)
    np.save(d / "train_latent_labels.npy", np.repeat(np.arange(n) % C, T))
    pidx = np.array([1, 4, 7])
    rows = S.latent_rows(pidx, T)
    st = LatentStore.from_files(str(tmp_path), "train", "cpu", C, rows=rows, on_gpu=False)
    assert st.n == len(rows)
    assert sorted(st.x[:, 0, 0, 0].float().tolist()) == sorted(float(r) for r in rows)
    feats = np.arange(n, dtype=np.float32)[:, None, None] * np.ones((1, 4, 3), np.float32)
    np.save(tmp_path / "f.npy", feats)
    rp = RepaTargets.from_file(str(tmp_path / "f.npy"), T, "cpu", patch_idx=pidx)
    assert rp.n * rp.T == st.n
    got = rp.get(torch.tensor([0, 9, 23]))[:, 0, 0].tolist()  # fila j del store → parche pidx[j // T]
    assert got == [1.0, 4.0, 7.0]


def test_latent_channel_stats_matches_numpy():
    x = torch.randn(1000, 4, 3, 3, dtype=torch.float32) * torch.tensor([1., 2., .5, 3.]).view(1, 4, 1, 1) + 1
    mu, sd = latent_channel_stats(x.half(), chunk=128)
    xn = x.half().double().numpy()
    np.testing.assert_allclose(mu, xn.mean((0, 2, 3)), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(sd, xn.std((0, 2, 3)), rtol=1e-6)


def test_weighted_metrics_match_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, C, 500)
    p = np.where(rng.random(500) < 0.7, y, rng.integers(0, C, 500))
    m = B.metrics_from_confusion(B.weighted_confusion(y, p, np.ones((1, 500)), C), list(range(5)))
    ref = f1_score(y, p, labels=list(range(5)), average="macro")
    assert m["macro_f1"][0] == pytest.approx(ref)
    # pesos enteros = duplicar parches
    w = rng.integers(0, 3, 500).astype(float)
    m2 = B.metrics_from_confusion(B.weighted_confusion(y, p, w[None], C), list(range(5)))
    rep = np.repeat(np.arange(500), w.astype(int))
    assert m2["macro_f1"][0] == pytest.approx(f1_score(y[rep], p[rep], labels=list(range(5)), average="macro"))


def test_group_weights_resample_whole_groups():
    groups = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 2)
    w = B.group_weights(groups, 200, seed=1)
    assert w.shape == (200, 10)
    assert np.all(w[:, :5] == w[:, [0]]) and np.all(w[:, 5:8] == w[:, [5]])  # mismo peso dentro del grupo
    assert np.all((w[:, 0] + w[:, 5] + w[:, 8]) == 3)  # se sacan G = 3 grupos por réplica


def test_compare_arms_identical_and_better():
    rng = np.random.default_rng(1)
    N = 600
    y = rng.integers(0, C, N)
    groups = np.repeat(np.arange(40), N // 40)
    base = np.stack([np.where(rng.random(N) < 0.6, y, rng.integers(0, C, N)) for _ in range(3)])
    better = np.stack([np.where(rng.random(N) < 0.9, y, rng.integers(0, C, N)) for _ in range(3)])
    r = B.compare_arms(y, groups, base, {"same": base.copy(), "better": better}, C, list(range(5)), 3,
                       n_boot=300)
    assert r["arms"]["same"]["delta_macro_f1"] == 0
    assert r["arms"]["same"]["delta_macro_f1_ci"] == [0.0, 0.0]
    assert r["arms"]["same"]["p_macro_f1_holm"] == 1.0
    b = r["arms"]["better"]
    assert b["delta_macro_f1"] > 0.2 and b["delta_macro_f1_ci"][0] > 0 and b["significant_holm"]


def test_holm():
    adj = B.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)  # monótono


def test_infer_slide_ids_runs_and_merge():
    from luadgen.data.build_dataset import infer_slide_ids

    stems = ["train001_Da10", "train002_Da500", "train003_Da5",   # caída grande → lámina nueva
             "train004_Da400", "train005_Da350", "train006_Da900",  # caída pequeña (50) → misma con merge
             "train007_Da100"]
    strict = infer_slide_ids(stems, merge_drop=0)
    assert len(set(strict.values())) == 4
    cons = infer_slide_ids(stems, merge_drop=100)
    assert cons["train004_Da400"] == cons["train005_Da350"] == cons["train006_Da900"]
    assert cons["train001_Da10"] == cons["train002_Da500"] != cons["train003_Da5"]
    assert len(set(cons.values())) == 3
    # el orden de entrada no importa (se ordena por NNN)
    assert infer_slide_ids(stems[::-1], 100) == cons
    with pytest.raises(ValueError):
        infer_slide_ids(["val001_Da3"])


def test_subsets_use_slide_column_when_present():
    meta = _fake_meta(80, seed=4).rename(columns={"case_id": "slide"})
    meta["slide"] = meta["slide"].str.replace("Da", "WSI")
    meta["case_id"] = "Da" + (np.arange(len(meta)) % 7).astype(str)  # Da sin sentido entre láminas
    subs = S.build_nested_subsets(meta, (0.25, 0.5), seed=1, n_classes=C)
    assert all(c.startswith("Da") is False for c in subs["0.50"]["cases"])


def test_search_nested_subsets_nested_and_deterministic():
    meta = _fake_meta(40, seed=6)
    a = S.search_nested_subsets(meta, (0.1, 0.25, 0.5), seed=1234, n_classes=C, n_iter=300)
    assert a == S.search_nested_subsets(meta, (0.1, 0.25, 0.5), seed=1234, n_classes=C, n_iter=300)
    prev = set()
    full = meta.groupby("label").size()
    for k, s in a.items():
        assert prev <= set(s["cases"])
        prev = set(s["cases"])
        frac = meta[meta.case_id.isin(prev)].groupby("label").size().reindex(full.index, fill_value=0) / full
        assert (frac > 0).all()
        assert np.max(np.abs(frac - float(k)) / float(k)) == pytest.approx(s["max_rel_dev"], abs=1e-3)
