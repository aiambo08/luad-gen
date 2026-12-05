"""Subconjuntos anidados del train (Etapa 4, ``docs/PLAN_ETAPA4.md`` §0.3).

Se muestrean **grupos de split** (la lámina inferida ``slide`` si el meta la tiene, si no ``DaNNN``; los
grupos fusionados por dHash de ``splits.json`` cuentan como uno), nunca parches sueltos, de modo que un subconjunto contiene todos los parches de los grupos
elegidos. Los subconjuntos son **anidados** (10 % ⊂ 25 % ⊂ 50 % ⊂ 100 %): cada fracción parte de la
anterior y solo añade grupos.

Algoritmo (voraz, determinista dada la semilla):

1. Se baraja el orden de los grupos una vez (``seed``).
2. Para cada fracción f (de menor a mayor) el objetivo por clase es ``f · N_c``.
3. Mientras quede alguna clase por debajo de su objetivo, se toma la de mayor déficit relativo c*, se
   miran los ``k`` primeros grupos no elegidos (en el orden barajado) que contienen c*, y se añade el que
   minimiza el error ``Σ_c ((n_c − f·N_c) / (f·N_c))²``. Si ninguno lo mejora, c* se da por cerrada.

Val y test no cambian. El fichero ``splits_subsets.json`` guarda los casos de cada fracción y su SHA-256
(mismo formato que ``splits.json``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_FRACS = (0.10, 0.25, 0.50)
SUBSETS_FILE = "splits_subsets.json"


def sha256_of_cases(cases) -> str:
    return hashlib.sha256("\n".join(sorted(cases)).encode("utf-8")).hexdigest()


def group_col(meta: pd.DataFrame) -> str:
    """Unidad de agrupación: ``slide`` (lámina inferida, split de la Etapa 4) si existe, si no ``case_id``."""
    return "slide" if "slide" in meta.columns else "case_id"


def frac_key(frac: float) -> str:
    """0.1 → '0.10' (clave estable en el JSON)."""
    return f"{float(frac):.2f}"


def case_groups(cases, merged_groups: dict | None = None) -> dict[str, str]:
    """case_id → grupo de split (representante del grupo fusionado o el propio case_id)."""
    g = {c: c for c in cases}
    for rep, members in (merged_groups or {}).items():
        for c in members:
            if c in g:
                g[c] = rep
    return g


def _error(counts: np.ndarray, target: np.ndarray) -> float:
    m = target > 0
    return float((((counts[m] - target[m]) / target[m]) ** 2).sum())


def build_nested_subsets(meta: pd.DataFrame, fracs=DEFAULT_FRACS, seed: int = 1234, n_classes: int | None = None,
                         merged_groups: dict | None = None, k_candidates: int = 5) -> dict:
    """Devuelve ``{frac_key: {"groups": [...], "cases": [...]}}`` anidados.

    ``meta`` necesita ``label`` y la columna de grupo (``slide`` o ``case_id``; una fila por parche del train).
    """
    gc = group_col(meta)
    fracs = sorted(float(f) for f in fracs)
    if not fracs or fracs[0] <= 0 or fracs[-1] > 1:
        raise ValueError(f"fracciones fuera de (0, 1]: {fracs}")
    labels = meta["label"].to_numpy(dtype=np.int64)
    C = int(n_classes or labels.max() + 1)
    gmap = case_groups(sorted(meta[gc].unique()), merged_groups)
    grp = meta[gc].map(gmap).to_numpy()
    groups = sorted(set(grp))
    gi = {g: i for i, g in enumerate(groups)}
    M = np.zeros((len(groups), C), dtype=np.int64)  # parches por grupo y clase
    np.add.at(M, (np.array([gi[g] for g in grp]), labels), 1)
    N = M.sum(0)

    order = np.random.default_rng(seed).permutation(len(groups))
    chosen = np.zeros(len(groups), dtype=bool)
    counts = np.zeros(C, dtype=np.int64)
    out = {}
    for f in fracs:
        target = f * N
        closed = np.zeros(C, dtype=bool)
        while True:
            deficit = np.where(target > 0, (target - counts) / np.maximum(target, 1e-9), -np.inf)
            deficit[closed] = -np.inf
            c = int(np.argmax(deficit))
            if deficit[c] <= 0:
                break
            cand = [g for g in order if not chosen[g] and M[g, c] > 0][:k_candidates]
            if not cand:
                closed[c] = True
                continue
            e0 = _error(counts, target)
            errs = [_error(counts + M[g], target) for g in cand]
            b = int(np.argmin(errs))
            if errs[b] >= e0 and counts[c] > 0:
                closed[c] = True  # ningún grupo acerca al objetivo: la clase queda cerrada
                continue
            chosen[cand[b]] = True
            counts += M[cand[b]]
        sel = [groups[g] for g in np.flatnonzero(chosen)]
        sel_set = set(sel)
        out[frac_key(f)] = {"groups": sorted(sel), "cases": sorted(c for c, g in gmap.items() if g in sel_set)}
    return out


def search_nested_subsets(meta: pd.DataFrame, fracs=DEFAULT_FRACS, seed: int = 1234, n_classes: int | None = None,
                          merged_groups: dict | None = None, n_iter: int = 20_000) -> dict:
    """Como :func:`build_nested_subsets`, pero por búsqueda aleatoria (para grupos grandes: láminas).

    Para cada fracción f (de menor a mayor), partiendo del subconjunto anterior, se prueban ``n_iter``
    órdenes aleatorios de los grupos restantes y todos sus prefijos; se elige el que minimiza la desviación
    relativa máxima por clase ``max_c |n_c/N_c − f| / f``, exigiendo al menos un grupo con cada clase.
    Determinista dada la semilla; solo usa recuentos de etiquetas.
    """
    fracs = sorted(float(f) for f in fracs)
    gc = group_col(meta)
    labels = meta["label"].to_numpy(dtype=np.int64)
    C = int(n_classes or labels.max() + 1)
    gmap = case_groups(sorted(meta[gc].unique()), merged_groups)
    grp = meta[gc].map(gmap).to_numpy()
    groups = sorted(set(grp))
    gi = {g: i for i, g in enumerate(groups)}
    M = np.zeros((len(groups), C), dtype=np.float64)
    np.add.at(M, (np.array([gi[g] for g in grp]), labels), 1.0)
    N = np.maximum(M.sum(0), 1)
    present = M.sum(0) > 0
    rng = np.random.default_rng(seed)
    chosen = np.zeros(len(groups), dtype=bool)
    out = {}
    for f in fracs:
        base = M[chosen].sum(0)
        rest = np.flatnonzero(~chosen)
        best, best_sel = np.inf, None
        for _ in range(n_iter):
            perm = rest[rng.permutation(len(rest))]
            # fila L = subconjunto anterior + los L primeros grupos de la permutación (L = 0..len(rest))
            cum = np.vstack([base[None, :], base[None, :] + np.cumsum(M[perm], 0)])
            dev = (np.abs(cum[:, present] / N[present] - f) / f).max(1)
            dev[(cum[:, present] <= 0).any(1)] = np.inf
            if not chosen.any():
                dev[0] = np.inf
            L = int(np.argmin(dev))
            if dev[L] < best:
                best, best_sel = float(dev[L]), perm[:L]
        if best_sel is None:
            raise RuntimeError(f"ningún subconjunto {f} contiene todas las clases")
        chosen[best_sel] = True
        sel = [groups[g] for g in np.flatnonzero(chosen)]
        sel_set = set(sel)
        out[frac_key(f)] = {"groups": sorted(sel), "cases": sorted(c for c, g in gmap.items() if g in sel_set),
                            "max_rel_dev": round(best, 4)}
    return out


def describe_subset(meta: pd.DataFrame, cases, classes) -> dict:
    """Parches, fracción y nº de grupos por clase de un subconjunto."""
    gc = group_col(meta)
    m = meta[meta[gc].isin(set(cases))]
    full = meta.groupby("label").size().reindex(range(len(classes)), fill_value=0)
    n = m.groupby("label").size().reindex(range(len(classes)), fill_value=0)
    ng = m.groupby("label")[gc].nunique().reindex(range(len(classes)), fill_value=0)
    return {
        "n_patches": int(len(m)),
        "frac_patches": round(len(m) / max(len(meta), 1), 4),
        "n_patches_by_class": {c: int(n[i]) for i, c in enumerate(classes)},
        "frac_by_class": {c: round(float(n[i]) / max(int(full[i]), 1), 4) for i, c in enumerate(classes)},
        "n_groups_by_class": {c: int(ng[i]) for i, c in enumerate(classes)},
    }


def write_subsets(patch_dir: str | Path, classes, fracs=DEFAULT_FRACS, seed: int = 1234,
                  k_candidates: int = 5, out_path: str | Path | None = None, method: str = "search",
                  n_iter: int = 20_000) -> dict:
    patch_dir = Path(patch_dir)
    meta = pd.read_csv(patch_dir / "train_meta.csv")
    splits = json.loads((patch_dir / "splits.json").read_text(encoding="utf-8"))
    # splits.json lista todos los Da del train (también los que no aportaron parches tras los filtros)
    if sha256_of_cases(splits["splits"]["train"]) != splits["sha256"]["train"]:
        raise RuntimeError("splits.json: SHA-256 del train no coincide con su lista de casos")
    extra = set(meta[group_col(meta)].unique()) - set(splits["splits"]["train"])
    if extra:
        raise RuntimeError(f"train_meta.csv tiene casos fuera del train de splits.json: {sorted(extra)[:5]}")
    if method == "search":
        subs = search_nested_subsets(meta, fracs, seed, len(classes), splits.get("merged_groups"), n_iter)
    else:
        subs = build_nested_subsets(meta, fracs, seed, len(classes), splits.get("merged_groups"), k_candidates)
    doc = {
        "seed": seed, "selection": method,
        "k_candidates" if method != "search" else "n_iter": k_candidates if method != "search" else n_iter,
        "method": ("subconjuntos anidados de grupos del train, estratificados por clase "
                   + ("(búsqueda aleatoria: mínima desviación relativa máxima por clase)" if method == "search"
                      else "(voraz sobre el déficit relativo)") + "; ver luadgen/data/subsets.py"),
        "base_train_sha256": splits["sha256"]["train"],
        "group_col": group_col(meta),
        "nested": True,
        "subsets": {},
    }
    prev = set()
    for k, s in subs.items():
        assert prev <= set(s["cases"]), "los subconjuntos deben ser anidados"
        prev = set(s["cases"])
        doc["subsets"][k] = {"n_cases": len(s["cases"]), "sha256": sha256_of_cases(s["cases"]),
                             **describe_subset(meta, s["cases"], classes), "cases": s["cases"]}
    out_path = Path(out_path) if out_path else patch_dir / SUBSETS_FILE
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def load_subset_indices(patch_dir: str | Path, frac: float | str) -> np.ndarray:
    """Índices (filas de ``train_meta.csv`` / ``train_images.npy``) del subconjunto, ordenados.

    ``frac`` = 1 (o '1.00') devuelve todo el train. Comprueba el SHA-256 guardado.
    """
    patch_dir = Path(patch_dir)
    meta = pd.read_csv(patch_dir / "train_meta.csv")
    key = frac_key(float(frac))
    if key == "1.00":
        return np.arange(len(meta), dtype=np.int64)
    doc = json.loads((patch_dir / SUBSETS_FILE).read_text(encoding="utf-8"))
    if key not in doc["subsets"]:
        raise KeyError(f"subconjunto {key} no existe en {SUBSETS_FILE}: {sorted(doc['subsets'])}")
    s = doc["subsets"][key]
    if sha256_of_cases(s["cases"]) != s["sha256"]:
        raise RuntimeError(f"SHA-256 del subconjunto {key} no coincide")
    idx = np.flatnonzero(meta[group_col(meta)].isin(set(s["cases"])).to_numpy())
    if len(idx) != s["n_patches"]:
        raise RuntimeError(f"subconjunto {key}: {len(idx)} parches != {s['n_patches']} registrados")
    return idx.astype(np.int64)


def latent_rows(patch_idx: np.ndarray, T: int) -> np.ndarray:
    """Parche i → filas ``i·T + k`` (k = 0..T-1) del fichero de latentes D4."""
    patch_idx = np.asarray(patch_idx, dtype=np.int64)
    return (patch_idx[:, None] * T + np.arange(T, dtype=np.int64)[None, :]).ravel()
