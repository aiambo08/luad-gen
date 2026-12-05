"""Bootstrap agrupado para el downstream (Etapa 4, línea 3; ``docs/PLAN_ETAPA4.md``).

Se remuestrean con reemplazo los **grupos** de test (``DaNNN``), no los parches, porque los parches de un
mismo grupo están correlacionados. Cada réplica asigna a cada parche el peso = nº de veces que salió su
grupo; las métricas se calculan con matrices de confusión ponderadas. Para cada brazo se promedia la métrica
sobre sus semillas de entrenamiento (las semillas son la misma fuente de varianza en ambos brazos; el IC
refleja la incertidumbre del test, con las semillas promediadas).
"""
from __future__ import annotations

import numpy as np


def group_weights(groups: np.ndarray, n_boot: int, seed: int = 1234) -> np.ndarray:
    """(n_boot, N) pesos por parche: multiplicidad de su grupo en cada réplica."""
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    G = len(uniq)
    draws = rng.integers(0, G, size=(n_boot, G))
    mult = np.zeros((n_boot, G), dtype=np.float64)
    np.add.at(mult, (np.repeat(np.arange(n_boot), G), draws.ravel()), 1.0)
    return mult[:, inv]


def weighted_confusion(y: np.ndarray, p: np.ndarray, w: np.ndarray, C: int) -> np.ndarray:
    """w: (B, N) → (B, C, C) con filas = verdad, columnas = predicción."""
    code = (np.asarray(y, np.int64) * C + np.asarray(p, np.int64))
    B = w.shape[0]
    out = np.zeros((B, C * C))
    for b in range(B):
        out[b] = np.bincount(code, weights=w[b], minlength=C * C)
    return out.reshape(B, C, C)


def metrics_from_confusion(cm: np.ndarray, classes_eval: list[int]) -> dict[str, np.ndarray]:
    """cm (B,C,C) → macro-F1 sobre ``classes_eval`` y recall por clase (B, C)."""
    tp = np.diagonal(cm, axis1=1, axis2=2)
    support = cm.sum(2)
    predicted = cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        denom = support + predicted
        f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
    ce = np.asarray(classes_eval)
    present = support[:, ce] > 0
    macro = np.where(present.any(1), (f1[:, ce] * present).sum(1) / np.maximum(present.sum(1), 1), np.nan)
    return {"macro_f1": macro, "recall": recall}


def arm_metrics(y: np.ndarray, preds: np.ndarray, w: np.ndarray, C: int, classes_eval: list[int]) -> dict:
    """preds (S, N) de S semillas → métricas promediadas sobre semillas, por réplica (B,)."""
    acc = None
    for s in range(preds.shape[0]):
        m = metrics_from_confusion(weighted_confusion(y, preds[s], w, C), classes_eval)
        acc = m if acc is None else {k: acc[k] + m[k] for k in acc}
    return {k: v / preds.shape[0] for k, v in acc.items()}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """p ajustados por Holm–Bonferroni (monótonos, recortados a 1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def bootstrap_p(delta_boot: np.ndarray) -> float:
    """p bilateral por bootstrap: 2·min(P(Δ*≤0), P(Δ*≥0)), con corrección +1."""
    d = delta_boot[~np.isnan(delta_boot)]
    n = len(d)
    lo = (np.sum(d <= 0) + 1) / (n + 1)
    hi = (np.sum(d >= 0) + 1) / (n + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def compare_arms(y: np.ndarray, groups: np.ndarray, base_preds: np.ndarray, arms: dict[str, np.ndarray],
                 C: int, classes_eval: list[int], focus_class: int, n_boot: int = 2000, seed: int = 1234,
                 alpha: float = 0.05) -> dict:
    """Δ(brazo − baseline) de macro-F1 y del recall de ``focus_class``, con IC percentil y Holm."""
    w = group_weights(groups, n_boot, seed)
    ones = np.ones((1, len(y)))
    base_b = arm_metrics(y, base_preds, w, C, classes_eval)
    base_pt = arm_metrics(y, base_preds, ones, C, classes_eval)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    res, pv = {}, {}
    for name, pr in arms.items():
        if pr.shape[1] != len(y):
            raise ValueError(f"{name}: {pr.shape[1]} predicciones != {len(y)} parches de test")
        a_b = arm_metrics(y, pr, w, C, classes_eval)
        a_pt = arm_metrics(y, pr, ones, C, classes_eval)
        d_f1 = a_b["macro_f1"] - base_b["macro_f1"]
        d_rc = a_b["recall"][:, focus_class] - base_b["recall"][:, focus_class]
        res[name] = {
            "n_seeds": int(pr.shape[0]),
            "macro_f1": float(a_pt["macro_f1"][0]),
            "delta_macro_f1": float(a_pt["macro_f1"][0] - base_pt["macro_f1"][0]),
            "delta_macro_f1_ci": [float(v) for v in np.nanpercentile(d_f1, q)],
            "p_macro_f1": bootstrap_p(d_f1),
            "delta_recall_focus": float(a_pt["recall"][0, focus_class] - base_pt["recall"][0, focus_class]),
            "delta_recall_focus_ci": [float(v) for v in np.nanpercentile(d_rc, q)],
            "p_recall_focus": bootstrap_p(d_rc),
        }
        pv[name] = res[name]["p_macro_f1"]
    adj = holm(pv)
    for name in res:
        res[name]["p_macro_f1_holm"] = adj[name]
        res[name]["significant_holm"] = bool(adj[name] < alpha)
    return {"baseline_macro_f1": float(base_pt["macro_f1"][0]), "n_boot": n_boot, "seed": seed,
            "n_groups": int(len(np.unique(groups))), "n_patches": int(len(y)), "arms": res}
