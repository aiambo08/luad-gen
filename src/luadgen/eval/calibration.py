"""Línea 1 de la Etapa 4: calibración de la evaluación generativa con n pequeño (docs/PLAN_ETAPA4.md).

Todo trabaja sobre features ya cacheadas (CPU):

* **1a** ``floor_grouping``: suelo real-vs-real *agrupado* (val vs test, láminas disjuntas) frente a
  *no agrupado* (dos mitades aleatorias del mismo test que comparten láminas, como medigan) y frente a dos
  mitades del test disjuntas por lámina. Mismo n por clase y la misma mitad de referencia B para val y para
  la mitad no agrupada A (comparación emparejada por repetición).
* **1c** ``n_sweep``: métricas intra-clase con n ∈ {50, 100, 200, 400} por clase, para el suelo (val) y para
  cada generador, contra el test completo. Submuestreo sin reemplazo; si n ≥ disponibles se usan todas
  (n efectivo registrado). PRDC con 1 submuestreo por réplica (la variabilidad la dan las réplicas).
* **1d** ``rank_stability``: τ de Kendall del orden de los modelos entre n consecutivos (misma réplica) y entre
  espacios (mismo n, misma réplica).
* **1e** ``floor_ratios``: cociente modelo / suelo al mismo n, por espacio.
* **1f** ``leak_inflation``: suelo con el split con fuga frente al split por lámina.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from luadgen.eval import metrics as M
from luadgen.utils.common import CLASSES, OFFICIAL

METRICS = ("fid", "kid", "precision", "recall", "density", "coverage", "cmmd")
LOWER_BETTER = {"fid": True, "kid": True, "precision": False, "recall": False, "density": False,
                "coverage": False, "cmmd": True}
# Métrica principal de cada espacio para la concordancia entre espacios (1d): CMMD solo tiene sentido en CLIP.
PRIMARY = {"clip": "cmmd"}


# --------------------------------------------------------------------------------------
# Muestreo
# --------------------------------------------------------------------------------------


def stratified_idx(y: np.ndarray, n_per_class: int | dict, rng: np.random.Generator,
                   pool: np.ndarray | None = None) -> np.ndarray:
    """Índices con ``n`` por clase (o todos si hay menos), sin reemplazo. ``pool``: máscara de candidatos.
    ``n_per_class`` puede ser un dict clase→n."""
    pool = np.ones(len(y), bool) if pool is None else pool
    out = []
    for c in np.unique(y[pool]):
        p = np.flatnonzero(pool & (y == c))
        n = n_per_class[int(c)] if isinstance(n_per_class, dict) else n_per_class
        n = min(int(n), len(p))
        out.append(p if n == len(p) else rng.choice(p, n, replace=False))
    return np.sort(np.concatenate(out)) if out else np.zeros(0, int)


def half_split(y: np.ndarray, groups: np.ndarray | None, rng: np.random.Generator,
               n_search: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Dos mitades disjuntas (máscaras A, B).

    ``groups=None``: mitad aleatoria por clase (comparten grupos). Con ``groups``: los grupos se asignan enteros
    a A o B; de ``n_search`` asignaciones aleatorias se elige la de menor desviación máxima de 0.5 en la
    fracción de cada clase, exigiendo que cada clase con ≥2 grupos tenga parches en ambas mitades.
    """
    if groups is None:
        a = np.zeros(len(y), bool)
        for c in np.unique(y):
            p = rng.permutation(np.flatnonzero(y == c))
            a[p[: len(p) // 2]] = True
        return a, ~a
    ug, gi = np.unique(groups, return_inverse=True)
    cls = np.unique(y)
    cnt = np.zeros((len(ug), len(cls)))
    np.add.at(cnt, (gi, np.searchsorted(cls, y)), 1)
    tot = cnt.sum(0)
    need_both = (cnt > 0).sum(0) >= 2
    best, best_dev = None, np.inf
    for _ in range(n_search):
        assign = rng.random(len(ug)) < 0.5
        if assign.all() or not assign.any():
            continue
        ca = cnt[assign].sum(0)
        if (need_both & ((ca == 0) | (ca == tot))).any():
            continue
        dev = np.max(np.abs(ca / tot - 0.5))
        if dev < best_dev:
            best, best_dev = assign, dev
    if best is None:
        raise ValueError("no hay asignación por grupos con todas las clases en ambas mitades")
    a = best[gi]
    return a, ~a


# --------------------------------------------------------------------------------------
# Métricas intra-clase (rápidas: FID por norma nuclear, KID con pocos subconjuntos, PRDC 1 vez)
# --------------------------------------------------------------------------------------


def intra_metrics(ref_f: np.ndarray, ref_y: np.ndarray, fake_f: np.ndarray, fake_y: np.ndarray, k: int = 5,
                  seed: int = 0, kid_subsets: int = 10, prdc_repeats: int = 1,
                  classes: Sequence[str] = CLASSES, with_cmmd: bool = False) -> dict:
    """{clase: {fid, kid, precision, recall, density, coverage, cmmd, n_ref, n_fake}} + ``mean_official``.
    ``cmmd`` solo con ``with_cmmd`` (espacio CLIP); si no, NaN."""
    out = {}
    for ci, c in enumerate(classes):
        rm, fm = ref_y == ci, fake_y == ci
        if fm.sum() <= k + 1 or rm.sum() <= k + 1:
            continue
        r, f = ref_f[rm], fake_f[fm]
        d = {"fid": M.fid_from_feats(r, f), "kid": M.kid(r, f, num_subsets=kid_subsets, seed=seed + ci)[0]}
        p = M.prdc(r, f, k=k, balance=True, repeats=prdc_repeats, seed=seed + ci)
        d.update({m: p[m] for m in ("precision", "recall", "density", "coverage")})
        d["cmmd"] = M.cmmd(r, f) if with_cmmd else float("nan")
        d.update(n_ref=int(rm.sum()), n_fake=int(fm.sum()))
        out[c] = d
    out["mean_official"] = {m: _mean([out[c][m] for c in OFFICIAL if c in out]) for m in METRICS}
    return out


def _mean(v) -> float:
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def _agg(runs: list[dict]) -> dict:
    """Media/std por clave de clase y métrica sobre réplicas."""
    keys = sorted({c for r in runs for c in r})
    out = {}
    for c in keys:
        out[c] = {}
        for m in METRICS:
            v = np.array([r[c][m] if c in r else np.nan for r in runs], float)
            out[c][m] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))} if np.isfinite(v).any() else None
        if c != "mean_official":
            out[c]["n_fake"] = int(np.median([r[c]["n_fake"] for r in runs if c in r]))
            out[c]["n_ref"] = int(np.median([r[c]["n_ref"] for r in runs if c in r]))
    return out


# --------------------------------------------------------------------------------------
# 1a: suelo agrupado frente a no agrupado
# --------------------------------------------------------------------------------------

FLOOR_CONDS = ("val_vs_testB", "testA_vs_testB_ungrouped", "testA_vs_testB_grouped")


def floor_grouping(val: tuple, test: tuple, n_per_class: int = 200, repeats: int = 10, seed: int = 1234,
                   k: int = 5, kid_subsets: int = 10, with_cmmd: bool = False) -> dict:
    """``val``/``test`` = (features, labels, groups). Devuelve por condición la media/std por clase y las
    diferencias emparejadas (no agrupado − val) y (agrupado-en-test − val) por réplica."""
    vf, vy, _ = val
    tf, ty, tg = test
    rng = np.random.default_rng(seed)
    runs = {c: [] for c in FLOOR_CONDS}
    for rep in range(repeats):
        a, b = half_split(ty, None, rng)
        a2, b2 = half_split(ty, tg, rng)
        n_c = {int(c): min(n_per_class, int((vy == c).sum()), int((a & (ty == c)).sum()),
                           int((a2 & (ty == c)).sum())) for c in np.unique(ty)}
        iv = stratified_idx(vy, n_c, rng)
        ia = stratified_idx(ty, n_c, rng, pool=a)
        ia2 = stratified_idx(ty, n_c, rng, pool=a2)
        s = seed + 1000 * rep
        kw = dict(k=k, seed=s, kid_subsets=kid_subsets, with_cmmd=with_cmmd)
        runs["val_vs_testB"].append(intra_metrics(tf[b], ty[b], vf[iv], vy[iv], **kw))
        runs["testA_vs_testB_ungrouped"].append(intra_metrics(tf[b], ty[b], tf[ia], ty[ia], **kw))
        runs["testA_vs_testB_grouped"].append(intra_metrics(tf[b2], ty[b2], tf[ia2], ty[ia2], **kw))
    out = {"protocol": {"n_per_class_max": n_per_class, "repeats": repeats, "seed": seed, "k": k,
                        "kid_subsets": kid_subsets, "reference": "mitad B del test (misma B para val y para A no "
                        "agrupada); la condición agrupada usa su propia mitad B' disjunta por grupo"},
           "conditions": {c: _agg(r) for c, r in runs.items()}, "paired": {}}
    base = runs["val_vs_testB"]
    for cond in FLOOR_CONDS[1:]:
        pd_ = {}
        for c in list(CLASSES) + ["mean_official"]:
            pd_[c] = {}
            for m in METRICS:
                d = np.array([r[c][m] - b_[c][m] for r, b_ in zip(runs[cond], base) if c in r and c in b_], float)
                q = np.array([r[c][m] / b_[c][m] for r, b_ in zip(runs[cond], base)
                              if c in r and c in b_ and b_[c][m]], float)
                d, q = d[np.isfinite(d)], q[np.isfinite(q)]
                pd_[c][m] = None if not len(d) else {
                    "diff_mean": float(np.nanmean(d)), "diff_std": float(np.nanstd(d)),
                    "frac_reps_lower": float(np.mean(d < 0)),
                    "ratio_mean": float(np.mean(q)) if len(q) else None}
        out["paired"][f"{cond}_minus_val"] = pd_
    return out


# --------------------------------------------------------------------------------------
# 1c: barrido de n
# --------------------------------------------------------------------------------------


def n_sweep(ref: tuple, sources: dict[str, tuple], ns: Sequence[int] = (50, 100, 200), repeats: int = 200,
            seed: int = 1234, k: int = 5, kid_subsets: int = 10, with_cmmd: bool = False,
            progress=None) -> dict:
    """``ref`` = (features, labels) del test completo; ``sources`` = {nombre: (features, labels)} (el suelo es
    la fuente ``floor`` = val). Devuelve ``values[metric]`` con forma (repeats, len(ns), len(sources)) de la
    media intra-clase oficial, más ``per_class`` medio y el n efectivo por fuente y n.
    ``progress(rep_hechas, repeats)``: callback opcional tras cada réplica (no afecta a los resultados)."""
    rf, ry = ref
    names = list(sources)
    vals = {m: np.full((repeats, len(ns), len(names)), np.nan) for m in METRICS}
    pcs = {m: np.full((repeats, len(ns), len(names), len(CLASSES)), np.nan) for m in METRICS}
    n_eff = {}
    rng = np.random.default_rng(seed)
    for rep in range(repeats):
        for j, n in enumerate(ns):
            for si, nm in enumerate(names):
                f, y = sources[nm]
                idx = stratified_idx(y, n, rng)
                r = intra_metrics(rf, ry, f[idx], y[idx], k, seed + rep * 7919 + j * 31 + si, kid_subsets,
                                  with_cmmd=with_cmmd)
                for m in METRICS:
                    vals[m][rep, j, si] = r["mean_official"][m]
                    for ci, c in enumerate(CLASSES):
                        if c in r:
                            pcs[m][rep, j, si, ci] = r[c][m]
                if rep == 0:
                    n_eff[f"{nm}@{n}"] = {c: r[c]["n_fake"] for c in CLASSES if c in r}
        if progress is not None:
            progress(rep + 1, repeats)
    return {"ns": list(ns), "sources": names, "repeats": repeats, "values": vals, "per_class": pcs,
            "n_eff": n_eff}


def sweep_summary(sw: dict) -> dict:
    out = {}
    for m, v in sw["values"].items():
        out[m] = {nm: {str(n): {"mean": float(np.nanmean(v[:, j, si])), "std": float(np.nanstd(v[:, j, si])),
                                "p2.5": float(np.nanpercentile(v[:, j, si], 2.5)),
                                "p97.5": float(np.nanpercentile(v[:, j, si], 97.5))}
                       for j, n in enumerate(sw["ns"])}
                  for si, nm in enumerate(sw["sources"])}
    pc = {}
    for m, v in sw["per_class"].items():
        pc[m] = {nm: {str(n): {c: float(np.nanmean(v[:, j, si, ci])) for ci, c in enumerate(CLASSES)
                               if np.isfinite(v[:, j, si, ci]).any()}
                      for j, n in enumerate(sw["ns"])}
                 for si, nm in enumerate(sw["sources"])}
    return {"official_mean": out, "per_class_mean": pc}


# --------------------------------------------------------------------------------------
# 1d: estabilidad del orden; 1e: cociente frente al suelo
# --------------------------------------------------------------------------------------


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """τ-b de Kendall entre dos vectores de puntuaciones (NaN si hay < 2 valores finitos)."""
    from scipy.stats import kendalltau

    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return float("nan")
    t = kendalltau(a[m], b[m]).statistic
    return float(t)


def _tau_stats(t: np.ndarray, thr: float = 0.8) -> dict:
    t = t[np.isfinite(t)]
    if not len(t):
        return {"median": None}
    return {"median": float(np.median(t)), "mean": float(t.mean()), "p2.5": float(np.percentile(t, 2.5)),
            "p97.5": float(np.percentile(t, 97.5)), f"frac_ge_{thr}": float((t >= thr).mean()), "n": int(len(t))}


def rank_stability(sweeps: dict[str, dict], metric: str | dict = "fid", exclude: Sequence[str] = ("floor",),
                   thr: float = 0.8) -> dict:
    """``sweeps`` = {espacio: salida de n_sweep} con las mismas fuentes, ns y réplicas.

    * ``across_n[espacio][n→n']``: τ entre el orden de los modelos a n y al n siguiente (misma réplica).
    * ``stable_n[espacio]``: menor n con mediana τ(n, n siguiente) ≥ ``thr`` (pre-registro: resultado 2).
    * ``across_spaces[n][e1|e2]``: τ entre espacios al mismo n (misma réplica).
    * ``vs_full[espacio][n]``: τ frente al orden con el mayor n medio (referencia).

    ``metric`` puede ser un dict espacio→métrica (p. ej. FID en los espacios de features y CMMD en CLIP);
    los espacios sin valores finitos para su métrica se omiten.
    """
    mt = (lambda s: metric.get(s, "fid")) if isinstance(metric, dict) else (lambda s: metric)
    sweeps = {s: v for s, v in sweeps.items() if mt(s) in v["values"] and np.isfinite(v["values"][mt(s)]).any()}
    if not sweeps:
        return {"metric": metric, "skipped": "sin valores"}
    out = {"metric": metric, "threshold": thr, "across_n": {}, "stable_n": {}, "across_spaces": {}, "vs_full": {}}
    sp = list(sweeps)
    ref = sweeps[sp[0]]
    keep = [i for i, nm in enumerate(ref["sources"]) if nm not in exclude]
    ns = ref["ns"]
    for s in sp:
        v = sweeps[s]["values"][mt(s)][:, :, keep]
        out["across_n"][s] = {}
        stable = None
        for j in range(len(ns) - 1):
            t = np.array([kendall_tau(v[r, j], v[r, j + 1]) for r in range(len(v))])
            st = _tau_stats(t, thr)
            out["across_n"][s][f"{ns[j]}->{ns[j + 1]}"] = st
            if stable is None and st["median"] is not None and st["median"] >= thr:
                stable = ns[j]
        out["stable_n"][s] = stable
        full = np.nanmean(v[:, -1], 0)
        out["vs_full"][s] = {str(n): _tau_stats(np.array([kendall_tau(v[r, j], full) for r in range(len(v))]), thr)
                             for j, n in enumerate(ns)}
    for j, n in enumerate(ns):
        out["across_spaces"][str(n)] = {}
        for a in range(len(sp)):
            for b in range(a + 1, len(sp)):
                va = sweeps[sp[a]]["values"][mt(sp[a])][:, j, keep]
                vb = sweeps[sp[b]]["values"][mt(sp[b])][:, j, keep]
                t = np.array([kendall_tau(va[r], vb[r]) for r in range(len(va))])
                out["across_spaces"][str(n)][f"{sp[a]}|{sp[b]}"] = _tau_stats(t, thr)
    out["models"] = [ref["sources"][i] for i in keep]
    return out


def floor_ratios(sw: dict, floor: str = "floor", metrics: Sequence[str] = ("fid", "kid")) -> dict:
    """Cociente media(modelo) / media(suelo) al mismo n (1e), por métrica."""
    fi = sw["sources"].index(floor)
    out = {}
    for m in metrics:
        v = sw["values"][m]
        fl = np.nanmean(v[:, :, fi], 0)
        out[m] = {nm: {str(n): float(np.nanmean(v[:, j, si]) / fl[j]) for j, n in enumerate(sw["ns"])}
                  for si, nm in enumerate(sw["sources"]) if nm != floor}
    return out


# --------------------------------------------------------------------------------------
# 1f: inflado por la fuga
# --------------------------------------------------------------------------------------


def leak_inflation(leaky: dict, slide: dict, n: str = "200", metrics: Sequence[str] = METRICS) -> dict:
    """Compara el suelo (val vs test completo, mismo n) del split con fuga con el del split por lámina, a partir
    de dos salidas de ``scripts/calibration.py``. Cociente con fuga / por lámina (< 1 en FID/KID = la fuga hace
    parecer más cercanos val y test)."""
    out = {}
    for sp in sorted(set(leaky.get("spaces", {})) & set(slide.get("spaces", {}))):
        a = leaky["spaces"][sp]["sweep"]["official_mean"]
        b = slide["spaces"][sp]["sweep"]["official_mean"]
        pa = leaky["spaces"][sp]["sweep"]["per_class_mean"]
        pb = slide["spaces"][sp]["sweep"]["per_class_mean"]
        out[sp] = {}
        for m in metrics:
            if "floor" not in a.get(m, {}) or n not in a[m]["floor"] or n not in b[m]["floor"]:
                continue
            la, sl = a[m]["floor"][n]["mean"], b[m]["floor"][n]["mean"]
            out[sp][m] = {"leaky": la, "slide": sl, "ratio_leaky_over_slide": la / sl if sl else None,
                          "per_class": {c: {"leaky": pa[m]["floor"][n].get(c), "slide": pb[m]["floor"][n].get(c)}
                                        for c in CLASSES}}
    return out
