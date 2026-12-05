"""Tests de las métricas de evaluación sobre casos sintéticos con respuesta conocida."""
import numpy as np
import pytest

from luadgen.eval import metrics as M

D = 64


@pytest.fixture(scope="module")
def gauss():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(D, D)) / np.sqrt(D)
    cov = A @ A.T + 0.5 * np.eye(D)
    L = np.linalg.cholesky(cov)
    x = rng.normal(size=(4000, D)) @ L.T
    y = rng.normal(size=(4000, D)) @ L.T
    return x, y, cov


def test_fid_identical_is_zero(gauss):
    x, _, _ = gauss
    assert abs(M.fid_from_feats(x, x)) < 1e-6


def test_fid_symmetric(gauss):
    x, y, _ = gauss
    y2 = y * 1.3 + 0.5
    assert M.fid_from_feats(x, y2) == pytest.approx(M.fid_from_feats(y2, x), rel=1e-6, abs=1e-6)


def test_fid_matches_closed_form_shifted_gaussians():
    # Estadísticos exactos: N(0,S) vs N(mu,S) -> FID = ||mu||^2 ; N(0,S1) vs N(0,S2) diagonal -> sum (sqrt a - sqrt b)^2
    rng = np.random.default_rng(1)
    mu = rng.normal(size=D)
    A = rng.normal(size=(D, D))
    S = A @ A.T / D + np.eye(D)
    assert M.frechet_distance(np.zeros(D), S, mu, S) == pytest.approx(mu @ mu, rel=1e-6)
    a, b = rng.uniform(0.5, 2, D), rng.uniform(0.5, 2, D)
    closed = mu @ mu + ((np.sqrt(a) - np.sqrt(b)) ** 2).sum()
    assert M.frechet_distance(np.zeros(D), np.diag(a), mu, np.diag(b)) == pytest.approx(closed, rel=1e-6)
    # general (no diagonal) vs forma simétrica estable
    B = rng.normal(size=(D, D))
    S2 = B @ B.T / D + 0.3 * np.eye(D)
    assert M.frechet_distance(np.zeros(D), S, mu, S2) == pytest.approx(
        M.fid_closed_form_gaussians(np.zeros(D), S, mu, S2), rel=1e-6)


def test_fid_empirical_shift(gauss):
    x, y, _ = gauss
    shift = np.full(D, 0.25)
    # FID(x, y+shift) ≈ ||shift||^2 + FID(x,y) (muestras finitas)
    f0 = M.fid_from_feats(x, y)
    f1 = M.fid_from_feats(x, y + shift)
    assert f1 - f0 == pytest.approx(shift @ shift, rel=0.15)


def test_fid_small_n_singular_is_finite():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(50, 256)), rng.normal(size=(60, 256)) + 0.1
    fid, info = M.fid_from_feats(x, y, return_info=True)
    assert np.isfinite(fid) and fid > 0


def test_weighted_stats_equal_unweighted_for_uniform(gauss):
    x, _, _ = gauss
    mu1, s1 = M.feature_stats(x)
    mu2, s2 = M.feature_stats(x, np.ones(len(x)))
    assert np.allclose(mu1, mu2) and np.allclose(s1, s2)


def test_kid_identical_near_zero_and_shift_positive(gauss):
    x, y, _ = gauss
    k_same, _ = M.kid(x, y, num_subsets=20, max_subset_size=500)
    k_shift, _ = M.kid(x, y + 1.0, num_subsets=20, max_subset_size=500)
    assert abs(k_same) < 0.05 * k_shift and k_shift > 0


def test_prdc_identical_sets():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(500, 32)).astype(np.float32)
    r = M.prdc(x, x.copy(), k=5)
    assert r["precision"] == pytest.approx(1.0) and r["recall"] == pytest.approx(1.0)
    assert r["coverage"] == pytest.approx(1.0)


def test_prdc_matches_reference_impl():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(300, 16)).astype(np.float32)
    y = (rng.normal(size=(250, 16)) * 1.2 + 0.3).astype(np.float32)
    a = M.prdc_once(x, y, 5)
    b = M._prdc_numpy(x, y, 5)
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-6)


def test_prdc_disjoint_sets_zero():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 16))
    y = rng.normal(size=(300, 16)) + 50
    r = M.prdc(x, y, k=5)
    assert r["precision"] == 0 and r["recall"] == 0


def test_nn_distance_matches_bruteforce():
    rng = np.random.default_rng(6)
    q, r = rng.normal(size=(300, 40)), rng.normal(size=(1000, 40))
    d = M.nn_distance(q, r, device="cpu", chunk_q=64, chunk_r=256)
    ref = np.sqrt(((q[:, None] - r[None]) ** 2).sum(-1)).min(1)
    assert np.allclose(d, ref, atol=1e-6)


def test_dcr_copies_zero():
    rng = np.random.default_rng(7)
    train = rng.normal(size=(2000, 64))
    test = rng.normal(size=(500, 64))
    copies = train[rng.choice(2000, 300, replace=False)] + 1e-6 * rng.normal(size=(300, 64))
    s = M.dcr_summary(M.nn_distance(copies, train, device="cpu"), M.nn_distance(test, train, device="cpu"))
    assert s["relative_dcr"] < 1e-3 and s["copy_rate"] == 1.0


def test_dcr_independent_same_distribution_near_one():
    rng = np.random.default_rng(8)
    train = rng.normal(size=(3000, 64))
    test = rng.normal(size=(800, 64))
    syn = rng.normal(size=(800, 64))
    s = M.dcr_summary(M.nn_distance(syn, train, device="cpu"), M.nn_distance(test, train, device="cpu"))
    assert s["relative_dcr"] == pytest.approx(1.0, abs=0.05)
    assert s["copy_rate"] < 0.05


def test_class_matched_weights():
    ry = np.array([0] * 10 + [1] * 30)
    fy = np.array([0] * 50 + [1] * 50)
    w = M.class_matched_weights(ry, fy)
    assert w[ry == 0].sum() == pytest.approx(w[ry == 1].sum())


def test_dihedral_np_group():
    from luadgen.eval.features import dihedral_np

    x = np.arange(2 * 4 * 4 * 3).reshape(2, 4, 4, 3)
    outs = {dihedral_np(x, t).tobytes() for t in range(8)}
    assert len(outs) == 8


def test_fid_nuclear_matches_sqrtm():
    rng = np.random.default_rng(9)
    for n1, n2, d in ((80, 60, 128), (500, 400, 32)):
        x, y = rng.normal(size=(n1, d)), rng.normal(size=(n2, d)) * 1.1 + 0.2
        assert M.fid_nuclear(x, y) == pytest.approx(M.fid_closed_form_gaussians(*M.feature_stats(x), *M.feature_stats(y)), rel=1e-6)
    x, y = rng.normal(size=(500, 32)), rng.normal(size=(400, 32)) + 0.3
    w = rng.uniform(0.2, 2, 500)
    assert M.fid_nuclear(x, y, w1=w) == pytest.approx(M.fid_from_feats(x, y, w1=w), rel=1e-6)


def test_fid_infinity_below_finite_fid():
    rng = np.random.default_rng(10)
    real, fake = rng.normal(size=(2000, 32)), rng.normal(size=(400, 32))
    r = M.fid_infinity(real, fake)
    assert r["fid_inf"] < M.fid_from_feats(real, fake) and r["slope"] > 0
    ci = M.fid_bootstrap(real[:300], fake, n_boot=30)
    assert ci["ci_low"] < ci["ci_high"]


# ---- Tests CUDA (opt-in: LUAD_GPU_TESTS=1; serializados con gpu_lock a nivel de sesión) ----
import os  # noqa: E402


@pytest.fixture(scope="session")
def cuda_session():
    torch = pytest.importorskip("torch")
    if os.environ.get("LUAD_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("tests GPU desactivados (LUAD_GPU_TESTS=1 para activarlos)")
    from luadgen.utils.common import gpu_lock

    with gpu_lock("eval_pytest"):
        yield "cuda"


def test_nn_distance_cuda_matches_cpu(cuda_session):
    rng = np.random.default_rng(11)
    q, r = rng.normal(size=(500, 128)), rng.normal(size=(3000, 128))
    d_gpu = M.nn_distance(q, r, device=cuda_session, chunk_q=128, chunk_r=1024)
    d_cpu = M.nn_distance(q, r, device="cpu")
    assert np.allclose(d_gpu, d_cpu, atol=1e-5)
