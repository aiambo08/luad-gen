"""Métricas de evaluación de generadores sobre features (Inception clean-fid o de dominio).

* FID  — distancia de Fréchet en float64 (misma fórmula que clean-fid: ``scipy.linalg.sqrtm``
  con control de parte imaginaria; si la parte imaginaria es significativa (n pequeño →
  covarianzas singulares) se usa la forma simétrica estable vía autovalores y se marca).
* KID  — MMD² insesgado con kernel polinómico cúbico ``(x·y/d + 1)^3`` sobre subconjuntos
  (protocolo clean-fid/Bińkowski: 100 subconjuntos de tamaño ≤1000) → media ± std.
* PRDC — ``prdc.compute_prdc`` (Naeem et al. 2020, k=5); por defecto *balanceado*: se
  submuestrea el conjunto mayor al tamaño del menor (R repeticiones) porque precision/recall
  dependen del nº de muestras de cada conjunto.
* DCR  — distancia L2 al vecino más cercano de TRAIN (GPU, por bloques). DCR relativo =
  mediana(DCR syn→train) / mediana(DCR test→train) (≈1 bien; →0 memorización), ratio del
  percentil 5 y *copy rate* = fracción de sintéticos más cerca de train que el percentil 1 de
  test→train.
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import scipy.linalg
import torch

# --------------------------------------------------------------------------------------
# FID
# --------------------------------------------------------------------------------------


def feature_stats(feats: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Media y covarianza (float64, insesgada como ``np.cov``). Con ``weights`` (por muestra) se
    usa la covarianza ponderada con pesos de frecuencia normalizados (aweights de np.cov)."""
    x = np.asarray(feats, dtype=np.float64)
    if weights is None:
        return x.mean(0), np.cov(x, rowvar=False)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    mu = (w[:, None] * x).sum(0)
    return mu, np.cov(x, rowvar=False, aweights=w)


def _sqrtm(a: np.ndarray) -> np.ndarray:
    # Igual que clean-fid (scipy.linalg.sqrtm); `disp` está obsoleto desde SciPy 1.16.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = scipy.linalg.sqrtm(a)
    return out[0] if isinstance(out, tuple) else out


def _trace_sqrt_product_sym(s1: np.ndarray, s2: np.ndarray) -> float:
    """tr(sqrt(S1 S2)) = tr(sqrt(S1^½ S2 S1^½)) vía eigh (estable, siempre real)."""
    w1, v1 = np.linalg.eigh(s1)
    r1 = (v1 * np.sqrt(np.clip(w1, 0, None))) @ v1.T
    m = r1 @ s2 @ r1
    w = np.linalg.eigvalsh((m + m.T) / 2)
    return float(np.sqrt(np.clip(w, 0, None)).sum())


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6, imag_atol: float = 1e-3,
                     return_info: bool = False):
    """Distancia de Fréchet entre gaussianas (fórmula de clean-fid/pytorch-fid, float64)."""
    mu1, mu2 = np.atleast_1d(mu1).astype(np.float64), np.atleast_1d(mu2).astype(np.float64)
    sigma1, sigma2 = np.atleast_2d(sigma1).astype(np.float64), np.atleast_2d(sigma2).astype(np.float64)
    assert mu1.shape == mu2.shape and sigma1.shape == sigma2.shape
    diff = mu1 - mu2
    info = {"method": "sqrtm", "imag_max": 0.0, "eps_offset": False}
    covmean = _sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        info["eps_offset"] = True
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = _sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        info["imag_max"] = float(np.max(np.abs(np.diagonal(covmean).imag)))
        covmean = covmean.real
    tr_covmean = float(np.trace(covmean))
    if info["imag_max"] > imag_atol or not np.isfinite(tr_covmean):
        # Covarianzas singulares (n < d): fallback estable y real.
        info["method"] = "eigh_sym"
        tr_covmean = _trace_sqrt_product_sym(sigma1, sigma2)
    fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)
    return (fid, info) if return_info else fid


def fid_from_feats(f1: np.ndarray, f2: np.ndarray, w1: np.ndarray | None = None,
                   w2: np.ndarray | None = None, return_info: bool = False, method: str = "auto"):
    """FID entre dos conjuntos de features.

    ``method="auto"``: si min(n1, n2) < d se usa la forma exacta por norma nuclear (``fid_nuclear``,
    ~100x más rápida que sqrtm 2048×2048 y siempre real); si no, ``scipy.linalg.sqrtm`` como
    clean-fid. Ambas son matemáticamente idénticas (ver tests); ``method="sqrtm"`` fuerza clean-fid.
    """
    if len(f1) < 2 or len(f2) < 2:
        return (float("nan"), {"method": "n<2"}) if return_info else float("nan")
    d = np.shape(f1)[1]
    if method == "nuclear" or (method == "auto" and w2 is None and min(len(f1), len(f2)) < d):
        v = fid_nuclear(f1, f2, w1=w1)
        return (v, {"method": "nuclear", "imag_max": 0.0}) if return_info else v
    mu1, s1 = feature_stats(f1, w1)
    mu2, s2 = feature_stats(f2, w2)
    return frechet_distance(mu1, s1, mu2, s2, return_info=return_info)


def fid_nuclear(f1: np.ndarray, f2: np.ndarray, w1: np.ndarray | None = None) -> float:
    """FID exacto vía norma nuclear (rápido para n pequeño, siempre real).

    Con S1 = AᵀA, S2 = BᵀB (A, B = features centradas / sqrt(n-1)) se cumple
    tr sqrt(S1 S2) = ||A Bᵀ||_* (suma de valores singulares de una matriz n1×n2), sin
    sqrtm de d×d. Permite bootstrap y FID∞ baratos. Idéntico a ``frechet_distance``.
    """
    x = np.asarray(f1, np.float64)
    y = np.asarray(f2, np.float64)
    if w1 is None:
        mu1 = x.mean(0)
        a = (x - mu1) / np.sqrt(len(x) - 1)
    else:
        w = np.asarray(w1, np.float64) / np.sum(w1)
        mu1 = (w[:, None] * x).sum(0)
        a = (x - mu1) * np.sqrt(w / (1 - (w ** 2).sum()))[:, None]  # = np.cov(aweights) normalización
    mu2 = y.mean(0)
    b = (y - mu2) / np.sqrt(len(y) - 1)
    nuc = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    d = mu1 - mu2
    return float(d @ d + (a * a).sum() + (b * b).sum() - 2 * nuc)


def fid_bootstrap(f1: np.ndarray, f2: np.ndarray, n_boot: int = 200, seed: int = 0, alpha: float = 0.05) -> dict:
    """Incertidumbre del FID por bootstrap (re-muestreo con reemplazo de ambos conjuntos).

    El re-muestreo con reemplazo duplica puntos y sesga mucho el FID al alza (medido: +13 sobre 53
    con n≈400), así que los IC percentil/básico no son fiables; se reporta el IC normal
    FID ± z·std_boot (std bootstrap como error estándar) y el sesgo bootstrap como diagnóstico.
    """
    rng = np.random.default_rng(seed)
    point = fid_nuclear(f1, f2)
    vals = np.array([fid_nuclear(f1[rng.integers(0, len(f1), len(f1))], f2[rng.integers(0, len(f2), len(f2))])
                     for _ in range(n_boot)])
    from scipy.stats import norm

    z, sd = float(norm.ppf(1 - alpha / 2)), float(vals.std(ddof=1))
    return {"ci_low": point - z * sd, "ci_high": point + z * sd, "std": sd,
            "boot_bias": float(vals.mean() - point), "n_boot": n_boot, "type": "normal 95% (bootstrap SE)"}


def fid_infinity(real: np.ndarray, fake: np.ndarray, num_points: int = 8, repeats: int = 3, min_frac: float = 0.25,
                 seed: int = 0) -> dict:
    """FID∞ (Chong & Forsyth, CVPR 2020): FID(n) ≈ FID∞ + b/n ajustado sobre subconjuntos de los
    sintéticos de tamaño n ∈ [min_frac·N, N]; se extrapola a n→∞ (real fijo)."""
    nf = len(fake)
    n_lo = max(20, int(min_frac * nf))
    if nf < 2 * n_lo or len(real) < 2:
        return {"fid_inf": float("nan"), "slope": float("nan")}
    rng = np.random.default_rng(seed)
    ns = np.unique(np.linspace(n_lo, nf, num_points).astype(int))
    ys = [np.mean([fid_nuclear(real, fake[rng.choice(nf, n, replace=False)]) for _ in range(repeats if n < nf else 1)])
          for n in ns]
    b, a = np.polyfit(1.0 / ns, ys, 1)
    return {"fid_inf": float(a), "slope": float(b), "ns": ns.tolist(), "fids": [float(v) for v in ys]}


def fid_closed_form_gaussians(mu1, s1, mu2, s2) -> float:
    """Wasserstein-2² entre gaussianas (para tests): usa la forma simétrica."""
    d = np.asarray(mu1) - np.asarray(mu2)
    return float(d @ d + np.trace(s1) + np.trace(s2) - 2 * _trace_sqrt_product_sym(np.asarray(s1), np.asarray(s2)))


# --------------------------------------------------------------------------------------
# KID
# --------------------------------------------------------------------------------------


def kid(f1: np.ndarray, f2: np.ndarray, num_subsets: int = 100, max_subset_size: int = 1000,
        seed: int = 0) -> tuple[float, float]:
    """KID (MMD² insesgado, kernel polinómico de grado 3) → (media, std entre subconjuntos)."""
    # float32 para los productos (kernel ~O(1)); acumulación en float64
    f1 = np.asarray(f1, dtype=np.float32)
    f2 = np.asarray(f2, dtype=np.float32)
    n = f1.shape[1]
    m = min(len(f1), len(f2), max_subset_size)
    if m < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = np.empty(num_subsets)
    for i in range(num_subsets):
        x = f2[rng.choice(len(f2), m, replace=False)]
        y = f1[rng.choice(len(f1), m, replace=False)]
        kxx = (x @ x.T / n + 1) ** 3
        kyy = (y @ y.T / n + 1) ** 3
        kxy = (x @ y.T / n + 1) ** 3
        vals[i] = ((kxx.sum(dtype=np.float64) - np.trace(kxx, dtype=np.float64)) / (m * (m - 1))
                   + (kyy.sum(dtype=np.float64) - np.trace(kyy, dtype=np.float64)) / (m * (m - 1))
                   - 2 * kxy.mean(dtype=np.float64))
    return float(vals.mean()), float(vals.std())


# --------------------------------------------------------------------------------------
# CMMD
# --------------------------------------------------------------------------------------


def cmmd(x: np.ndarray, y: np.ndarray, sigma: float = 10.0, scale: float = 1000.0, normalize: bool = True,
         unbiased: bool = False) -> float:
    """CMMD (Jayasumana et al., CVPR 2024): MMD² con kernel gaussiano sobre embeddings CLIP normalizados L2.

    Igual que la implementación de referencia (google-research/cmmd): ``gamma = 1/(2·sigma²)`` con sigma=10,
    estimador V (medias con diagonal) y escala ×1000. ``unbiased=True`` quita las diagonales (estimador U)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if normalize:
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    g = 1.0 / (2 * sigma ** 2)
    xx, yy = (x * x).sum(1), (y * y).sum(1)

    def k(a, b, na, nb):
        return np.exp(-g * np.maximum(na[:, None] + nb[None, :] - 2 * a @ b.T, 0))

    kxx, kyy, kxy = k(x, x, xx, xx), k(y, y, yy, yy), k(x, y, xx, yy)
    if unbiased:
        n, m = len(x), len(y)
        sxx = (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
        syy = (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
    else:
        sxx, syy = kxx.mean(), kyy.mean()
    return float(scale * (sxx + syy - 2 * kxy.mean()))


# --------------------------------------------------------------------------------------
# PRDC
# --------------------------------------------------------------------------------------


def _prdc_numpy(real: np.ndarray, fake: np.ndarray, k: int) -> dict:
    """Implementación de referencia (idéntica en definición a ``prdc.compute_prdc``)."""
    from sklearn.metrics import pairwise_distances

    def kth(d, k):
        return np.partition(d, k, axis=-1)[:, k]  # k-ésimo vecino (columna 0 = sí mismo)

    rr = pairwise_distances(real, real, n_jobs=1)
    ff = pairwise_distances(fake, fake, n_jobs=1)
    rf = pairwise_distances(real, fake, n_jobs=1)
    r_rad, f_rad = kth(rr, k), kth(ff, k)
    precision = (rf < r_rad[:, None]).any(axis=0).mean()
    recall = (rf < f_rad[None, :]).any(axis=1).mean()
    density = (1.0 / k) * (rf < r_rad[:, None]).sum(axis=0).mean()
    coverage = (rf.min(axis=1) < r_rad).mean()
    return dict(precision=float(precision), recall=float(recall), density=float(density), coverage=float(coverage))


def prdc_once(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
    try:
        from prdc import compute_prdc
    except ImportError:  # pragma: no cover
        return _prdc_numpy(real, fake, k)
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):  # prdc imprime tamaños por stdout
        out = compute_prdc(real_features=np.asarray(real, np.float32), fake_features=np.asarray(fake, np.float32),
                           nearest_k=k)
    return {kk: float(v) for kk, v in out.items()}


def prdc(real: np.ndarray, fake: np.ndarray, k: int = 5, balance: bool = True, repeats: int = 5,
         max_n: int = 5000, seed: int = 0) -> dict:
    """PRDC con protocolo explícito.

    ``balance=True``: ambos conjuntos se submuestrean a ``n = min(n_real, n_fake, max_n)``
    (``repeats`` veces si hay submuestreo) → media y std. Así la comparación entre clases y
    modelos no depende del tamaño del conjunto real de referencia.
    """
    nr, nf = len(real), len(fake)
    if min(nr, nf) <= k + 1:
        nan = float("nan")
        return dict(precision=nan, recall=nan, density=nan, coverage=nan, n_real=nr, n_fake=nf, n_used=0)
    rng = np.random.default_rng(seed)
    if balance:
        n = min(nr, nf, max_n)
        reps = repeats if (nr > n or nf > n) else 1
    else:
        n = None
        reps = 1 if (nr <= max_n and nf <= max_n) else repeats
    res = []
    for _ in range(reps):
        nr_use = min(nr, n if n else max_n)
        nf_use = min(nf, n if n else max_n)
        ri = rng.choice(nr, nr_use, replace=False) if nr_use < nr else np.arange(nr)
        fi = rng.choice(nf, nf_use, replace=False) if nf_use < nf else np.arange(nf)
        res.append(prdc_once(real[ri], fake[fi], k))
    out = {m: float(np.mean([r[m] for r in res])) for m in res[0]}
    if reps > 1:
        out.update({f"{m}_std": float(np.std([r[m] for r in res])) for m in res[0]})
    out.update(n_real=nr, n_fake=nf, n_used_real=int(nr_use), n_used_fake=int(nf_use), repeats=reps, k=k)
    return out


# --------------------------------------------------------------------------------------
# DCR
# --------------------------------------------------------------------------------------


@torch.no_grad()
def nn_distance(query: np.ndarray, ref: np.ndarray, device: str | torch.device | None = None,
                chunk_q: int = 2048, chunk_r: int = 32768, return_index: bool = False):
    """Distancia L2 mínima de cada fila de ``query`` a ``ref`` (vectorizado, GPU por bloques).

    La búsqueda del vecino usa ||q||²+||r||²-2q·r en float32 (matmul en GPU); la distancia del
    vecino elegido se recalcula exactamente en float64 (evita error de cancelación en DCR≈0).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    q_all = torch.from_numpy(np.ascontiguousarray(query, dtype=np.float32))
    r_all = torch.from_numpy(np.ascontiguousarray(ref, dtype=np.float32))
    nq = len(q_all)
    best_d2 = torch.full((nq,), float("inf"))
    best_i = torch.zeros(nq, dtype=torch.long)
    # Desactivar TF32 para que el argmin sea fiable
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for rs in range(0, len(r_all), chunk_r):
            r = r_all[rs: rs + chunk_r].to(device)
            r2 = (r * r).sum(1)
            for qs in range(0, nq, chunk_q):
                q = q_all[qs: qs + chunk_q].to(device)
                d2 = (q * q).sum(1, keepdim=True) + r2[None, :] - 2.0 * (q @ r.T)
                v, i = d2.min(1)
                v, i = v.cpu(), i.cpu() + rs
                upd = v < best_d2[qs: qs + chunk_q]
                best_d2[qs: qs + chunk_q][upd] = v[upd]
                best_i[qs: qs + chunk_q][upd] = i[upd]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    idx = best_i.numpy()
    d = np.linalg.norm(np.asarray(query, np.float64) - np.asarray(ref, np.float64)[idx], axis=1)
    return (d, idx) if return_index else d


def dcr_summary(dcr_syn: np.ndarray, dcr_ref: np.ndarray) -> dict:
    """Resumen DCR: ``dcr_ref`` = distancias real-held-out→train (referencia de privacidad)."""
    dcr_syn, dcr_ref = np.asarray(dcr_syn, np.float64), np.asarray(dcr_ref, np.float64)
    if len(dcr_syn) == 0 or len(dcr_ref) == 0:
        nan = float("nan")
        return dict(relative_dcr=nan, p5_ratio=nan, copy_rate=nan, n_syn=len(dcr_syn), n_ref=len(dcr_ref))
    med_s, med_r = np.median(dcr_syn), np.median(dcr_ref)
    p5_s, p5_r = np.percentile(dcr_syn, 5), np.percentile(dcr_ref, 5)
    p1_r = np.percentile(dcr_ref, 1)
    return dict(
        relative_dcr=float(med_s / med_r) if med_r > 0 else float("nan"),
        p5_ratio=float(p5_s / p5_r) if p5_r > 0 else float("nan"),
        copy_rate=float((dcr_syn < p1_r).mean()),
        frac_below_p5_ref=float((dcr_syn < p5_r).mean()),
        median_dcr_syn=float(med_s), median_dcr_ref=float(med_r),
        p5_dcr_syn=float(p5_s), p5_dcr_ref=float(p5_r), p1_dcr_ref=float(p1_r),
        min_dcr_syn=float(dcr_syn.min()),
        n_syn=int(len(dcr_syn)), n_ref=int(len(dcr_ref)),
    )


# --------------------------------------------------------------------------------------
# Conjunto completo de métricas para un par (real, sintético)
# --------------------------------------------------------------------------------------


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def distribution_metrics(real: np.ndarray, fake: np.ndarray, k: int = 5, kid_subsets: int = 100,
                         prdc_balance: bool = True, prdc_repeats: int = 5, seed: int = 0,
                         real_weights: np.ndarray | None = None, with_fid: bool = True,
                         fid_boot: int = 0, fid_inf: bool = False) -> dict:
    out: dict = {"n_real": int(len(real)), "n_fake": int(len(fake))}
    if with_fid:
        fid, info = fid_from_feats(real, fake, w1=real_weights, return_info=True)
        out["fid"] = fid
        out["fid_info"] = info
        if fid_boot and min(len(real), len(fake)) >= 2:
            out["fid_ci95"] = fid_bootstrap(real, fake, n_boot=fid_boot, seed=seed)
        if fid_inf:
            out["fid_inf"] = fid_infinity(real, fake, seed=seed)
        out["kid"], out["kid_std"] = kid(real, fake, num_subsets=kid_subsets, seed=seed)
    out["prdc"] = prdc(real, fake, k=k, balance=prdc_balance, repeats=prdc_repeats, seed=seed)
    return out


def class_matched_weights(real_labels: np.ndarray, fake_labels: np.ndarray) -> np.ndarray:
    """Pesos por muestra real para que la mezcla de clases real iguale la de los sintéticos."""
    w = np.zeros(len(real_labels), np.float64)
    fk = np.bincount(fake_labels, minlength=real_labels.max() + 1 if len(real_labels) else 1)
    for c in np.unique(real_labels):
        m = real_labels == c
        if c < len(fk) and fk[c] > 0:
            w[m] = fk[c] / m.sum()
    return w


def summarize_classes(per_class: dict, classes: Sequence[str], key_path: Sequence[str]) -> float:
    vals = []
    for c in classes:
        v = per_class.get(c)
        for k in key_path:
            v = None if v is None else v.get(k)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")
