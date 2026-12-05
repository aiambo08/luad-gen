"""Tests del pipeline de datos (``luadgen.data``): SAT, regla de pureza, límites, split,
construcción extremo a extremo sobre datos sintéticos y verificación del dataset real."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from luadgen.data.build_dataset import (META_COLUMNS, build, hamming_matrix, sha256_of_cases,
                                        stratified_group_split, union_groups)
from luadgen.data.tiling import (TilingParams, cap_per_group, cap_waterfill, class_count_maps, dhash,
                                 extract_patches, integral_image, laplacian_variance, purity_from_counts,
                                 scan_image, tissue_mask, window_grid, window_sums)
from luadgen.utils.common import load_config

CLASSES = ["lepidic", "acinar", "papillary", "micropapillary", "solid", "cribriform"]
LABEL_MAP = {0: "background", 1: "cribriform", 2: "micropapillary", 3: "solid", 4: "papillary",
             5: "acinar", 6: "lepidic"}


def make_params(**kw) -> TilingParams:
    base = dict(classes=CLASSES, label_map=LABEL_MAP, patch_size=32, native_window=36, stride=12,
                per_class_stride={"micropapillary": 6}, min_purity=0.9, min_coverage=0.4,
                per_class_min_tissue={"lepidic": 0.3}, min_tissue=0.5, min_blur_var=5.0)
    base.update(kw)
    return TilingParams(**base)


def blocky_mask(rng, h, w, block=24, p_bg=0.3) -> np.ndarray:
    """Máscara por bloques (regiones puras) con fondo y algo de ruido de borde."""
    gh, gw = -(-h // block), -(-w // block)
    g = rng.integers(1, 7, size=(gh, gw)).astype(np.uint8)
    g[rng.random((gh, gw)) < p_bg] = 0
    m = np.kron(g, np.ones((block, block), np.uint8))[:h, :w]
    noise = rng.random((h, w)) < 0.03
    m[noise] = rng.integers(0, 7, size=int(noise.sum()))
    return np.ascontiguousarray(m)


def he_like_image(rng, mask) -> np.ndarray:
    """Imagen RGB con textura (pasa el filtro de desenfoque) y fondo blanco donde mask==0 a veces."""
    h, w = mask.shape
    img = np.empty((h, w, 3), np.uint8)
    img[..., 0] = rng.integers(120, 220, (h, w))
    img[..., 1] = rng.integers(40, 140, (h, w))
    img[..., 2] = rng.integers(140, 230, (h, w))
    white = (mask == 0) & (rng.random((h, w)) < 0.5)
    img[white] = 245
    return img


# ---------------------------------------------------------------------------
# SAT y regla de pureza
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed,h,w,P,s", [(0, 50, 70, 16, 5), (1, 97, 64, 31, 7), (2, 40, 40, 40, 1),
                                          (3, 128, 90, 36, 12)])
def test_sat_equals_bruteforce(seed, h, w, P, s):
    rng = np.random.default_rng(seed)
    m = rng.integers(0, 7, size=(h, w)).astype(np.uint8)
    ys, xs = window_grid(h, w, P, s)
    got = class_count_maps(m, 7, ys, xs, P)
    for a, y in enumerate(ys):
        for b, x in enumerate(xs):
            assert np.array_equal(got[a, b], np.bincount(m[y:y + P, x:x + P].ravel(), minlength=7))
    # SAT de valores reales (float64)
    f = rng.random((h, w))
    sat = integral_image(f, np.float64)
    ref = np.array([[f[y:y + P, x:x + P].sum() for x in xs] for y in ys])
    np.testing.assert_allclose(window_sums(sat, ys, xs, P), ref, rtol=1e-12, atol=1e-9)


def test_window_grid_edges():
    ys, xs = window_grid(100, 30, 36, 10)
    assert ys.tolist() == [0, 10, 20, 30, 40, 50, 60] and xs.size == 0
    ys, xs = window_grid(36, 36, 36, 10)
    assert ys.tolist() == [0] and xs.tolist() == [0]


def test_purity_definition():
    """Dominancia sobre píxeles anotados; cobertura sobre todos; el fondo nunca domina."""
    K, P = 6, 10  # 100 px; canal 6 = no anotado
    c = np.zeros((1, 1, 7), np.int32)
    c[0, 0, [1, 3, 6]] = [36, 4, 60]  # acinar 36, micro 4, fondo 60
    label, dom, cov = purity_from_counts(c, K, P)
    assert label[0, 0] == 1 and dom[0, 0] == pytest.approx(0.9) and cov[0, 0] == pytest.approx(0.4)
    c[0, 0] = 0
    c[0, 0, 6] = 100  # sólo fondo
    label, dom, cov = purity_from_counts(c, K, P)
    assert dom[0, 0] == 0 and cov[0, 0] == 0


def test_lut_uses_config_mapping():
    p = make_params()
    lut = p.lut()
    for v, name in LABEL_MAP.items():
        assert lut[v] == (CLASSES.index(name) if name in CLASSES else len(CLASSES))
    assert lut[200] == len(CLASSES)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scan_image_matches_bruteforce(seed):
    rng = np.random.default_rng(seed)
    mask = blocky_mask(rng, 220, 240, block=40, p_bg=0.2)
    img = he_like_image(rng, mask)
    params = make_params()
    got = scan_image(img, mask, params)
    lab = params.lut()[mask]
    tissue, _ = tissue_mask(img, params.sat_thresh_min, params.sat_thresh_max)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    Wn, K = params.native_window, params.n_classes
    expected = set()
    for s in sorted({params.class_stride(c) for c in range(K)}):
        ys, xs = window_grid(*mask.shape, Wn, s)
        for y in ys:
            for x in xs:
                cnt = np.bincount(lab[y:y + Wn, x:x + Wn].ravel(), minlength=K + 1)
                ann = cnt[:K].sum()
                if ann == 0:
                    continue
                k = int(np.argmax(cnt[:K]))
                if params.class_stride(k) != s:
                    continue
                ok = (cnt[k] / ann >= params.class_min_purity(k)
                      and ann / Wn ** 2 >= params.class_min_coverage(k)
                      and tissue[y:y + Wn, x:x + Wn].mean() >= params.class_min_tissue(k)
                      and laplacian_variance(gray[y:y + Wn, x:x + Wn]) >= params.min_blur_var)
                if ok:
                    expected.add((int(x), int(y), k))
    got_set = set(zip(got["x"].tolist(), got["y"].tolist(), got["label"].tolist()))
    assert got_set == expected
    assert len(expected) > 0, "el caso sintético debería aceptar alguna ventana"
    assert (got["purity"] >= 0.9 - 1e-6).all() and (got["coverage"] >= 0.4 - 1e-6).all()


def test_scan_image_small_image_returns_empty():
    params = make_params()
    out = scan_image(np.zeros((20, 20, 3), np.uint8), np.ones((20, 20), np.uint8), params)
    assert out["n_windows"] == 0 and out["x"].size == 0


def test_native_window_hook():
    p = make_params(patch_size=256, native_window=None, source_mpp=0.456, target_mpp=0.5)
    assert p.native_window == 281
    assert make_params(patch_size=256, native_window=None, source_mpp=0.5, target_mpp=0.5).native_window == 256


def test_extract_patches_shapes():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)
    out = extract_patches(img, [0, 100], [50, 119], 281, 256)
    assert out.shape == (2, 256, 256, 3) and out.dtype == np.uint8
    same = extract_patches(img, [10], [20], 64, 64)
    assert np.array_equal(same[0], img[20:84, 10:74])


def test_dhash_properties():
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.integers(0, 256, (281, 281, 3), dtype=np.uint8), (0, 0), 3)
    b = cv2.GaussianBlur(rng.integers(0, 256, (281, 281, 3), dtype=np.uint8), (0, 0), 3)
    ok, enc = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 85])
    a_jpg = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    H = np.stack([dhash(a), dhash(a_jpg), dhash(b)])
    d = hamming_matrix(H, H)
    assert d[0, 0] == 0 and d[0, 1] <= 24 and d[0, 2] > 64


# ---------------------------------------------------------------------------
# Límites y split
# ---------------------------------------------------------------------------


def test_caps_deterministic_and_bounded():
    rng = np.random.default_rng(0)
    keys = rng.choice(["a", "b", "c", "d"], size=1000, p=[0.7, 0.2, 0.08, 0.02])
    k1, k2 = cap_per_group(keys, 50, seed=7), cap_per_group(keys, 50, seed=7)
    assert np.array_equal(k1, k2)
    assert all((keys[k1] == g).sum() == min(50, (keys == g).sum()) for g in "abcd")
    assert not np.array_equal(k1, cap_per_group(keys, 50, seed=8))
    w = cap_waterfill(keys, 300, seed=7)
    assert w.sum() == 300 and np.array_equal(w, cap_waterfill(keys, 300, seed=7))
    kept = pd.Series(keys[w]).value_counts()
    assert kept["d"] == (keys == "d").sum() and kept["c"] == (keys == "c").sum()  # grupos pequeños intactos
    assert cap_waterfill(keys, 5000, seed=7).all()


def _toy_counts(seed=0, n=60):
    rng = np.random.default_rng(seed)
    X = rng.poisson(lam=[30, 20, 5, 2, 15, 6], size=(n, 6)) * (rng.random((n, 6)) < 0.4)
    return pd.DataFrame(X, index=[f"Da{i}" for i in range(n)])


def test_split_disjoint_complete_and_stratified():
    counts = _toy_counts()
    all_cases = list(counts.index) + ["Da900", "Da901"]
    sp = stratified_group_split(counts, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1, all_cases=all_cases)
    sets = [set(v) for v in sp.values()]
    assert sum(len(s) for s in sets) == len(all_cases) and set().union(*sets) == set(all_cases)
    assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:])
    for c in counts.columns:
        if (counts[c] > 0).sum() >= 3:
            for s in sp.values():
                assert counts.loc[[x for x in s if x in counts.index], c].sum() > 0
    tr = counts.loc[[x for x in sp["train"] if x in counts.index]].sum() / counts.sum()
    assert ((tr > 0.45) & (tr < 0.9)).all()


def test_split_deterministic_with_seed():
    counts = _toy_counts(3)
    r = {"train": 0.7, "val": 0.15, "test": 0.15}
    a = stratified_group_split(counts, r, seed=5)
    assert a == stratified_group_split(counts, r, seed=5)
    assert sha256_of_cases(a["train"]) == sha256_of_cases(list(reversed(a["train"])))


def test_union_groups():
    g = union_groups(["Da1", "Da2", "Da3", "Da4"], [("Da2", "Da4"), ("Da4", "Da3")])
    assert g == {"Da1": "Da1", "Da2": "Da2", "Da3": "Da2", "Da4": "Da2"}


# ---------------------------------------------------------------------------
# Construcción extremo a extremo (sintética) + PatchDataset
# ---------------------------------------------------------------------------


def _synthetic_dataset(root: Path, n_images=14, seed=0):
    from scipy.io import savemat

    rng = np.random.default_rng(seed)
    (root / "image").mkdir(parents=True)
    (root / "mask").mkdir()
    for i in range(n_images):
        h, w = rng.integers(150, 260, size=2)
        m = blocky_mask(rng, int(h), int(w), block=40, p_bg=0.2)
        img = he_like_image(rng, m)
        stem = f"train{i:03d}_Da{100 + i // 2}"  # 2 crops por Da
        cv2.imwrite(str(root / "image" / f"{stem}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        savemat(str(root / "mask" / f"{stem}.mat"), {"mask": m})


def _toy_cfg(root: Path, cache: Path) -> dict:
    return {
        "seed": 3, "classes": CLASSES, "mask_label_map": LABEL_MAP,
        "paths": {"raw_images": str(root / "image"), "raw_masks": str(root / "mask"), "cache": str(cache)},
        "data": {"patch_size": 32, "native_window": 36, "stride": 18, "per_class_stride": {},
                 "min_purity": 0.9, "min_coverage": 0.4, "min_tissue": 0.3, "min_blur_var": 5.0,
                 "split": {"train": 0.6, "val": 0.2, "test": 0.2}, "split_alpha": 0.5,
                 "max_patches_per_case_class": 30, "max_patches_per_class": {"acinar": 40},
                 "dedup": {"crop_hamming": 24, "patch_hamming": 24, "drop_cross_split": True}},
    }


@pytest.fixture(scope="module")
def toy_build(tmp_path_factory):
    root = tmp_path_factory.mktemp("anorak")
    _synthetic_dataset(root)
    cfg = _toy_cfg(root, root / "cache")
    stats1 = build(cfg, workers=2, out_dir=root / "out1", preview_png=None)
    stats2 = build(cfg, workers=2, out_dir=root / "out2", preview_png=None)
    return root, cfg, stats1, stats2


def test_build_outputs_shapes_and_meta(toy_build):
    root, cfg, stats, _ = toy_build
    out = root / "out1"
    total = 0
    for s in ("train", "val", "test"):
        X = np.load(out / f"{s}_images.npy", mmap_mode="r")
        meta = pd.read_csv(out / f"{s}_meta.csv")
        assert X.dtype == np.uint8 and X.shape[1:] == (32, 32, 3) and X.shape[0] == len(meta)
        assert list(meta.columns) == META_COLUMNS
        assert (meta["idx"].to_numpy() == np.arange(len(meta))).all()
        assert meta["label"].between(0, len(CLASSES) - 1).all()
        assert (meta["label_name"] == np.asarray(CLASSES)[meta["label"]]).all()
        total += len(meta)
    assert total == stats["total_patches"] > 0
    assert sum(stats["counts"]["acinar"].values()) <= 40  # max_patches_per_class
    assert not (out / "_staging").exists()


def test_build_splits_disjoint_by_case(toy_build):
    root, *_ = toy_build
    out = root / "out1"
    sp = json.loads((out / "splits.json").read_text(encoding="utf-8"))
    sets = {s: set(v) for s, v in sp["splits"].items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    for s in sets:
        assert sp["sha256"][s] == sha256_of_cases(sp["splits"][s])
        meta = pd.read_csv(out / f"{s}_meta.csv")
        assert set(meta["case_id"]) <= sets[s]
    assert sp["patient_disjoint_guaranteed"] is False


def test_build_patch_content_matches_source(toy_build):
    root, cfg, *_ = toy_build
    out = root / "out1"
    meta = pd.read_csv(out / "train_meta.csv")
    X = np.load(out / "train_images.npy", mmap_mode="r")
    for i in range(0, len(meta), max(1, len(meta) // 5)):
        r = meta.iloc[i]
        img = cv2.cvtColor(cv2.imread(str(root / "image" / r.src_file)), cv2.COLOR_BGR2RGB)
        ref = extract_patches(img, [r.x], [r.y], 36, 32)[0]
        assert np.array_equal(X[i], ref)


def test_build_deterministic(toy_build):
    root, _, s1, s2 = toy_build
    for s in ("train", "val", "test"):
        assert pd.read_csv(root / "out1" / f"{s}_meta.csv").equals(pd.read_csv(root / "out2" / f"{s}_meta.csv"))
        assert np.array_equal(np.load(root / "out1" / f"{s}_images.npy"), np.load(root / "out2" / f"{s}_images.npy"))
    assert s1["counts"] == s2["counts"]


def test_patch_dataset(toy_build):
    torch = pytest.importorskip("torch")
    from luadgen.data.dataset import PatchDataset, dihedral_np

    root, *_ = toy_build
    ds = PatchDataset("train", root / "out1")
    x, y = ds[0]
    assert isinstance(x, torch.Tensor) and x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert -1.0 <= float(x.min()) and float(x.max()) <= 1.0 and isinstance(y, int)
    raw = np.asarray(ds.images[0])
    np.testing.assert_allclose(x.permute(1, 2, 0).numpy(), raw / 127.5 - 1.0, atol=1e-6)
    ds_aug = PatchDataset("train", root / "out1", dihedral_aug=True)
    xa, _ = ds_aug[0]
    cands = [torch.from_numpy(np.ascontiguousarray(dihedral_np(raw, t))).permute(2, 0, 1).float() / 127.5 - 1
             for t in range(8)]
    assert any(torch.allclose(xa, c) for c in cands)
    assert len({dihedral_np(raw, t).tobytes() for t in range(8)}) == 8 or raw.std() == 0


# ---------------------------------------------------------------------------
# Dataset real (si está construido)
# ---------------------------------------------------------------------------


def _real_patch_dir():
    try:
        cfg = load_config()
    except Exception:  # pragma: no cover
        return None, None
    d = Path(cfg["paths"]["cache"]) / "patches"
    return (cfg, d) if (d / "stats.json").exists() else (cfg, None)


@pytest.mark.skipif(_real_patch_dir()[1] is None, reason="dataset real no construido")
def test_real_dataset_contract():
    cfg, d = _real_patch_dir()
    sp = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    sets = {s: set(v) for s, v in sp["splits"].items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    params = TilingParams.from_config(cfg)
    for s in ("train", "val", "test"):
        meta = pd.read_csv(d / f"{s}_meta.csv")
        X = np.load(d / f"{s}_images.npy", mmap_mode="r")
        assert X.shape == (len(meta), params.patch_size, params.patch_size, 3) and X.dtype == np.uint8
        assert list(meta.columns) == META_COLUMNS
        assert set(meta["case_id"]) <= sets[s]
        assert sp["sha256"][s] == sha256_of_cases(sp["splits"][s])
        min_pur = meta["label"].map(lambda c: params.class_min_purity(c))
        min_cov = meta["label"].map(lambda c: params.class_min_coverage(c))
        assert (meta["purity"] >= min_pur - 1e-4).all() and (meta["coverage"] >= min_cov - 1e-4).all()
