"""Construcción del dataset de parches de ANORAK (contrato: ``docs/INTERFACES.md`` §1).

Fases (cada una cronometrada en ``stats.json``):

1. ``list``    — empareja imágenes y máscaras; ``case_id`` = sufijo ``DaNNN`` del nombre.
                 **Atención:** ``DaNNN`` es el índice de *tile* dentro de una WSI (proxy de
                 grupo), no un identificador de paciente (49 pacientes, ID no disponible).
2. ``scan``    — :func:`luadgen.data.tiling.scan_image` en paralelo (``multiprocessing.Pool``
                 sobre imágenes, planificación LPT: imágenes grandes primero) + dHash del
                 crop completo y de cada ventana candidata.
3. ``dedup``   — crops casi idénticos (dHash) se fusionan en un mismo grupo de split.
4. ``cap``     — ``max_patches_per_case_class`` (por Da y clase) y ``max_patches_per_class``
                 (por clase, *water-filling* entre casos para conservar diversidad).
5. ``split``   — partición agrupada y estratificada (:func:`stratified_group_split`) y
                 eliminación de val/test de parches casi duplicados de otro split (dHash).
6. ``extract`` — recorte nativo → resize a 256 y escritura en paralelo en
                 ``{split}_images.npy`` (memmap ``np.lib.format.open_memmap``; cada worker
                 escribe un rango disjunto de filas).
7. ``preview`` — rejilla de 8 parches por clase de *train*.

Salidas en ``{cache}/patches/``: ``{split}_images.npy``, ``{split}_meta.csv``,
``splits.json``, ``stats.json`` y ``candidates.csv`` (todas las ventanas aceptadas).
Se escriben primero en ``_staging/`` y se publican al final (ver :func:`_publish`).
Las coordenadas ``x, y`` del meta están en px **nativos** del crop (ventana ``native_window``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from luadgen.data.tiling import (TilingParams, cap_per_group, cap_waterfill, dhash, extract_patches,
                                 load_pair, scan_image)
from luadgen.utils.common import get_logger

SPLITS = ("train", "val", "test")
META_COLUMNS = ["idx", "case_id", "src_file", "x", "y", "label", "label_name", "purity", "tissue_frac",
                "blur_var", "coverage"]
CASE_RE = re.compile(r"_(Da\d+)$", re.IGNORECASE)
TRAIN_RE = re.compile(r"^train(\d+)_Da(\d+)$", re.IGNORECASE)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

log = get_logger("luadgen.data")


# ---------------------------------------------------------------------------
# Inventario
# ---------------------------------------------------------------------------


def case_id_from_stem(stem: str) -> str:
    """``train001_Da382`` → ``Da382`` (id de tile dentro de la WSI; proxy de grupo)."""
    m = CASE_RE.search(stem)
    if not m:
        raise ValueError(f"Nombre sin identificador DaNNN: {stem}")
    return m.group(1)


def infer_slide_ids(stems, merge_drop: int = 100) -> dict[str, str]:
    """Lámina (WSI) inferida de cada crop ANORAK a partir del nombre ``trainNNN_DaK`` (Etapa 4).

    ``DaK`` es el índice fila-mayor de la rejilla de tiles *dentro* de una lámina (``cws_generator.py`` del repo
    de ANORAK), y ``NNN`` conserva el orden de las carpetas por lámina. Ordenando por NNN, cada lámina es un
    tramo con K creciente: se abre lámina nueva cuando K cae ``merge_drop`` o más (``merge_drop=0``: cualquier
    no-aumento → 47 tramos; ``100`` → 43 grupos, fusionando 4 caídas pequeñas que podrían estar dentro de una
    misma lámina; es la opción conservadora para la disjunción). Inferido, no es un ID oficial: corroborado por
    color y fecha de las máscaras (``docs/etapa4/patient_id_search.md``). 49 WSI = 49 pacientes (Pan et al.).
    """
    parsed = []
    for st in stems:
        m = TRAIN_RE.match(st)
        if not m:
            raise ValueError(f"nombre no compatible con trainNNN_DaK: {st}")
        parsed.append((int(m.group(1)), int(m.group(2)), st))
    parsed.sort()
    out, g, prev = {}, 0, None
    for _, da, st in parsed:
        if prev is not None and (da - prev <= -merge_drop if merge_drop > 0 else da <= prev):
            g += 1
        out[st] = f"WSI{g:02d}"
        prev = da
    return out


def list_pairs(image_dir: str | os.PathLike, mask_dir: str | os.PathLike) -> pd.DataFrame:
    """Inventario de pares imagen/máscara ordenado por nombre de fichero."""
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    rows = []
    for p in sorted(image_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        mp = mask_dir / f"{p.stem}.mat"
        if not mp.exists():
            log.warning("Sin máscara para %s; se omite", p.name)
            continue
        rows.append({"src_file": p.name, "case_id": case_id_from_stem(p.stem),
                     "image_path": str(p), "mask_path": str(mp), "file_size": p.stat().st_size})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Workers (nivel de módulo: picklables con spawn en Windows)
# ---------------------------------------------------------------------------


def _init_worker() -> None:
    """Un hilo por proceso: el paralelismo lo da el pool (evita sobre-suscripción)."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    import cv2

    cv2.setNumThreads(1)


def _scan_task(args) -> dict:
    src_file, image_path, mask_path, params = args
    t0 = time.perf_counter()
    image, mask = load_pair(image_path, mask_path)
    t1 = time.perf_counter()
    res = scan_image(image, mask, params)
    Wn = params.native_window
    res["phash"] = (np.stack([dhash(image[y:y + Wn, x:x + Wn]) for x, y in zip(res["x"], res["y"])])
                    if len(res["x"]) else np.zeros((0, 32), np.uint8))
    t2 = time.perf_counter()
    res.update(src_file=src_file, shape=mask.shape, crop_hash=dhash(image), t_load=t1 - t0, t_scan=t2 - t1)
    return res


def _extract_task(args) -> tuple[int, float]:
    image_path, mask_path, params, out_path, rows, xs, ys = args
    t0 = time.perf_counter()
    image, _ = load_pair(image_path, mask_path)
    patches = extract_patches(image, xs, ys, params.native_window, params.patch_size)
    mm = np.load(out_path, mmap_mode="r+")
    mm[rows[0]:rows[-1] + 1] = patches  # filas contiguas por imagen (meta ordenada por src_file)
    mm.flush()
    del mm
    return len(rows), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Hash perceptual: distancias de Hamming
# ---------------------------------------------------------------------------


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distancias de Hamming entre hashes empaquetados ``(Na, B)`` y ``(Nb, B)`` uint8 (B múltiplo de 8)."""
    a64 = np.ascontiguousarray(a).view(np.uint64)
    b64 = np.ascontiguousarray(b).view(np.uint64)
    return np.bitwise_count(a64[:, None, :] ^ b64[None, :, :]).sum(axis=-1, dtype=np.int32)


def near_pairs(a: np.ndarray, b: np.ndarray, thr: int, chunk: int = 512) -> np.ndarray:
    """Pares ``(i, j)`` con Hamming(a_i, b_j) ≤ thr (por bloques para acotar memoria)."""
    out = [np.zeros((0, 2), np.int64)]
    for i0 in range(0, len(a), chunk):
        ii, jj = np.nonzero(hamming_matrix(a[i0:i0 + chunk], b) <= thr)
        out.append(np.stack([ii + i0, jj], axis=1))
    return np.concatenate(out)


def union_groups(keys: list[str], pairs: list[tuple[str, str]]) -> dict[str, str]:
    """Union-find: clave → representante (mínimo lexicográfico) de su componente."""
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {k: find(k) for k in keys}


# ---------------------------------------------------------------------------
# Partición agrupada y estratificada
# ---------------------------------------------------------------------------


def balanced_random_group_split(case_counts: pd.DataFrame, ratios: dict[str, float], seed: int,
                                 all_cases: list[str] | None = None, n_iter: int = 400_000,
                                 min_groups: int = 2, batch: int = 2000) -> dict[str, list[str]]:
    """Partición por grupos grandes (láminas, Etapa 4) por búsqueda aleatoria sembrada.

    Con 43 láminas muy desiguales, la estratificación voraz se aleja hasta un 117 % de la proporción objetivo en
    alguna clase. Aquí se muestrean ``n_iter`` asignaciones aleatorias (cada grupo a un split con probabilidad
    ``ratios``) y se elige la que minimiza la **desviación relativa máxima** ``|frac_{s,c} − r_s| / r_s`` sobre
    splits y clases, con la restricción de que cada clase tenga al menos ``min_groups`` grupos en cada split
    que no sea train. El criterio solo usa recuentos de etiquetas (nunca resultados) y es determinista dada la
    semilla. Los grupos sin parches (``all_cases``) van a train.
    """
    names = list(ratios)
    r = np.array([ratios[k] for k in names], dtype=float)
    G = case_counts.to_numpy(dtype=float)
    N = np.maximum(G.sum(0), 1)
    P = (G > 0).astype(float)
    eye = np.eye(len(names))
    rng = np.random.default_rng(seed)
    best, best_A = np.inf, None
    for _ in range(max(1, n_iter // batch)):
        A = rng.choice(len(names), size=(batch, len(G)), p=r / r.sum())
        oh = eye[A]
        frac = np.einsum("bns,nc->bsc", oh, G) / N
        dev = (np.abs(frac - r[None, :, None]) / r[None, :, None]).max((1, 2))
        nonzero = N > 0
        ng = np.einsum("bns,nc->bsc", oh, P)[:, :, nonzero]
        others = [i for i, k in enumerate(names) if k != "train"]
        ok = ng[:, others, :].min((1, 2)) >= min_groups
        dev = np.where(ok, dev, np.inf)
        j = int(np.argmin(dev))
        if dev[j] < best:
            best, best_A = float(dev[j]), A[j].copy()
    if best_A is None:
        raise RuntimeError("ninguna partición cumple min_groups; baja min_groups")
    out = {k: [] for k in names}
    for g, a in zip(case_counts.index, best_A):
        out[names[a]].append(g)
    for c in all_cases or []:
        if c not in case_counts.index:
            out["train"].append(c)
    log.info("split por búsqueda aleatoria: desviación relativa máxima %.3f (%d candidatos)", best, n_iter)
    return {k: sorted(v) for k, v in out.items()}


def stratified_group_split(case_counts: pd.DataFrame, ratios: dict[str, float], seed: int,
                           all_cases: list[str] | None = None, alpha: float = 0.5) -> dict[str, list[str]]:
    """Partición por grupos que aproxima las proporciones ``ratios`` en **cada clase**.

    Algoritmo (estratificación iterativa de Sechidis et al., 2011, adaptada a grupos):

    1. Objetivos por split ``s`` y clase ``c``: ``ratio_s · parches_c`` y ``ratio_s · grupos_c``
       (``grupos_c`` = nº de grupos con algún parche de ``c``).
    2. Mientras queden grupos con parches sin asignar: se elige la clase ``c`` con menos
       parches pendientes (la más rara en ese momento); entre los grupos pendientes que la
       contienen se toma el de más parches de ``c`` (desempates con un orden aleatorio
       sembrado) y se asigna al split con mayor demanda restante combinada::

           demanda[s] = α·(obj_parches − act_parches)/parches_c + (1−α)·(obj_grupos − act_grupos)/grupos_c

       (desempate: mayor demanda de grupos global, después orden fijo train/val/test).
       Con ``α = 1`` sólo se equilibran parches: un grupo muy grande en train empuja el
       resto de grupos de la clase a val/test y train pierde diversidad; ``α = 0.5``
       equilibra a la vez volumen (parches) y diversidad (grupos).
    3. Los grupos sin parches se reparten para ajustar las proporciones en nº de grupos.

    Repartir primero las clases raras, del grupo mayor al menor, garantiza que cada split
    reciba al menos un grupo de cada clase si la clase tiene ≥ 3 grupos. Los grupos nunca
    se dividen: los splits son disjuntos por construcción.
    """
    rng = np.random.default_rng(seed)
    names = list(ratios)
    r = np.array([ratios[s] for s in names], dtype=np.float64)
    r = r / r.sum()
    counts = case_counts.loc[case_counts.sum(axis=1) > 0]
    cases = list(counts.index)
    perm = rng.permutation(len(cases))
    tiebreak = {c: int(perm[i]) for i, c in enumerate(cases)}
    X = counts.to_numpy(dtype=np.float64)
    Xc = (X > 0).astype(np.float64)
    tot_p = np.maximum(X.sum(axis=0), 1.0)
    tot_c = np.maximum(Xc.sum(axis=0), 1.0)
    desired, desired_c = r[:, None] * tot_p[None, :], r[:, None] * tot_c[None, :]
    current, current_c = np.zeros_like(desired), np.zeros_like(desired)
    n_cases_total = len(all_cases) if all_cases is not None else len(cases)
    case_n = np.zeros(len(names))
    assign: dict[str, list[str]] = {s: [] for s in names}

    pending = np.ones(len(cases), dtype=bool)
    while pending.any():
        rem = X[pending].sum(axis=0)
        c = int(np.argmin(np.where(rem > 0, rem, np.inf)))
        cand = sorted(np.flatnonzero(pending & (X[:, c] > 0)), key=lambda i: (-X[i, c], tiebreak[cases[i]]))
        i = cand[0]
        demand = (alpha * (desired[:, c] - current[:, c]) / tot_p[c]
                  + (1 - alpha) * (desired_c[:, c] - current_c[:, c]) / tot_c[c])
        case_demand = r * n_cases_total - case_n
        s = max(range(len(names)), key=lambda k: (round(demand[k], 9), case_demand[k], -k))
        assign[names[s]].append(cases[i])
        current[s] += X[i]
        current_c[s] += Xc[i]
        case_n[s] += 1
        pending[i] = False

    if all_cases is not None:  # grupos sin parches: equilibran el nº de grupos
        rest = sorted(set(all_cases) - set(cases))
        for cs in [rest[i] for i in rng.permutation(len(rest))]:
            s = int(np.argmax(r * n_cases_total - case_n))
            assign[names[s]].append(cs)
            case_n[s] += 1
    return {s: sorted(v) for s, v in assign.items()}


def sha256_of_cases(cases: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(cases)).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Vista previa
# ---------------------------------------------------------------------------


def save_preview(images_path: Path, meta: pd.DataFrame, classes: list[str], out_png: Path,
                 per_class: int = 8, seed: int = 0, thumb: int = 128) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import cv2
    import matplotlib.pyplot as plt

    mm = np.load(images_path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 1.3, len(classes) * 1.4))
    for ci, name in enumerate(classes):
        idx = meta.index[meta["label"] == ci].to_numpy()
        pick = np.sort(rng.choice(idx, size=min(per_class, len(idx)), replace=False)) if len(idx) else []
        for j in range(per_class):
            ax = axes[ci, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j < len(pick):
                ax.imshow(cv2.resize(np.asarray(mm[pick[j]]), (thumb, thumb), interpolation=cv2.INTER_AREA))
            if j == 0:
                ax.set_ylabel(f"{name}\n(n={len(idx)})", fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("ANORAK — parches de train (256×256 a 0.5 µm/px = 128 µm)", fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    del mm  # libera el mapeo antes de mover el fichero (Windows)


# ---------------------------------------------------------------------------
# Publicación transaccional de las salidas
# ---------------------------------------------------------------------------


def _publish(staging: Path, final_dir: Path) -> None:
    """Mueve las salidas de ``staging`` a ``final_dir`` de forma transaccional.

    En Windows un ``.npy`` abierto como memmap por otro proceso no puede truncarse ni
    sobrescribirse. Fase 1: se renombran los ficheros existentes a ``*.old`` (si alguno
    falla, se deshacen los renombrados y se aborta: el dataset anterior queda íntegro y el
    nuevo permanece en ``_staging``). Fase 2: se mueven los nuevos. Fase 3: se intentan
    borrar los ``*.old`` (si siguen mapeados se dejan y se avisa).
    """
    names = sorted(p.name for p in staging.iterdir())
    renamed: list[Path] = []
    try:
        for n in names:
            dst = final_dir / n
            if dst.exists():
                old = final_dir / f"{n}.old"
                if old.exists():
                    old.unlink()
                os.replace(dst, old)
                renamed.append(dst)
    except OSError as e:
        for dst in reversed(renamed):
            os.replace(final_dir / f"{dst.name}.old", dst)
        raise RuntimeError(f"No se pudo publicar el dataset (¿fichero en uso por otro proceso?): {e}. "
                           f"Salidas nuevas conservadas en {staging}") from e
    for n in names:
        os.replace(staging / n, final_dir / n)
    staging.rmdir()
    for dst in renamed:
        try:
            (final_dir / f"{dst.name}.old").unlink()
        except OSError:
            log.warning("%s.old sigue en uso; bórralo cuando termine el otro proceso", dst.name)


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------


def build(cfg: dict, workers: int | None = None, out_dir: str | os.PathLike | None = None,
          preview_png: str | os.PathLike | None = None, limit: int | None = None) -> dict:
    """Ejecuta el pipeline completo y devuelve el diccionario de ``stats.json``."""
    t_total = time.perf_counter()
    timings: dict[str, float] = {}
    params = TilingParams.from_config(cfg)
    dcfg = cfg["data"]
    dd = dcfg.get("dedup", {}) or {}
    crop_thr, patch_thr = int(dd.get("crop_hamming", 24)), int(dd.get("patch_hamming", 24))
    seed = int(cfg["seed"])
    workers = int(workers or dcfg.get("num_workers") or os.cpu_count() or 1)
    final_dir = Path(out_dir or Path(cfg["paths"]["cache"]) / "patches")
    out_dir = final_dir / "_staging"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    classes = params.classes

    # 1. Inventario ------------------------------------------------------------
    t = time.perf_counter()
    pairs = list_pairs(cfg["paths"]["raw_images"], cfg["paths"]["raw_masks"])
    if limit:
        pairs = pairs.iloc[:limit].reset_index(drop=True)
    timings["list"] = time.perf_counter() - t
    log.info("%d pares imagen/máscara, %d ids Da; ventana nativa %d px → %d px; workers=%d",
             len(pairs), pairs.case_id.nunique(), params.native_window, params.patch_size, workers)

    # 2. Escaneo paralelo --------------------------------------------------------
    t = time.perf_counter()
    order = pairs.sort_values("file_size", ascending=False)  # LPT: grandes primero
    tasks = [(r.src_file, r.image_path, r.mask_path, params) for r in order.itertuples()]
    with Pool(workers, initializer=_init_worker) as pool:
        results = list(pool.imap_unordered(_scan_task, tasks, chunksize=1))
    results.sort(key=lambda d: d["src_file"])
    timings["scan"] = time.perf_counter() - t
    n_windows = int(sum(r["n_windows"] for r in results))

    group_by = str(dcfg.get("group_by", "case"))
    if group_by not in ("case", "slide"):
        raise ValueError(f"data.group_by debe ser 'case' o 'slide': {group_by}")
    if group_by == "slide":
        sid = infer_slide_ids([Path(f).stem for f in pairs.src_file], int(dcfg.get("slide_merge_drop", 100)))
        pairs["slide"] = [sid[Path(f).stem] for f in pairs.src_file]
        log.info("Split por lámina inferida: %d láminas (merge_drop=%s)", pairs.slide.nunique(),
                 dcfg.get("slide_merge_drop", 100))
    case_of = dict(zip(pairs.src_file, pairs.case_id))
    # clave de split: el Da (Etapas 1/2) o la lámina inferida (Etapa 4)
    key_of = dict(zip(pairs.src_file, pairs.slide)) if group_by == "slide" else case_of
    frames, hashes = [], []
    for r in results:
        if len(r["x"]):
            frames.append(pd.DataFrame({"case_id": case_of[r["src_file"]], "split_key": key_of[r["src_file"]],
                                        "src_file": r["src_file"],
                                        **{k: r[k] for k in ("x", "y", "label", "purity", "coverage",
                                                              "tissue_frac", "blur_var")}}))
            hashes.append(r["phash"])
    cand = pd.concat(frames, ignore_index=True)
    cand["label"] = cand["label"].astype(np.int64)
    cand["label_name"] = np.asarray(classes)[cand["label"].to_numpy()]
    cand["hrow"] = np.arange(len(cand))
    H_all = np.concatenate(hashes)
    cand = cand.sort_values(["case_id", "label", "src_file", "y", "x"], kind="mergesort").reset_index(drop=True)
    cand.drop(columns="hrow").to_csv(out_dir / "candidates.csv", index=False, float_format="%.5g")
    n_scanned = cand.groupby("label_name").size()
    log.info("Escaneo: %d ventanas evaluadas, %d aceptadas en %.1fs", n_windows, len(cand), timings["scan"])

    # 3. Dedup de crops: crops casi idénticos → mismo grupo de split -------------
    t = time.perf_counter()
    ch = np.stack([r["crop_hash"] for r in results])
    files = [r["src_file"] for r in results]
    d = hamming_matrix(ch, ch)
    iu, ju = np.nonzero(np.triu(d <= crop_thr, k=1))
    dup_crops = [(files[i], files[j], int(d[i, j])) for i, j in zip(iu, ju)]
    da_keys = sorted(set(key_of.values()))  # claves de split (Da o lámina)
    group_of = union_groups(da_keys, [(key_of[a], key_of[b]) for a, b, _ in dup_crops])
    cand["group"] = cand["split_key"].map(group_of)
    nn = np.sort(d + np.eye(len(d), dtype=np.int32) * 10_000, axis=1)[:, 0]
    timings["dedup"] = time.perf_counter() - t
    log.info("Dedup crops: %d pares con Hamming ≤ %d (NN mediana %.0f / 256 bits)", len(dup_crops), crop_thr,
             np.median(nn))

    # 4. Límites -----------------------------------------------------------------
    t = time.perf_counter()
    cap_cc = int(dcfg.get("max_patches_per_case_class") or 0)
    cand = cand.loc[cap_per_group((cand["case_id"] + "|" + cand["label_name"]).to_numpy(), cap_cc, seed)]
    n_after_case_cap = cand.groupby("label_name").size()
    class_caps = dict(dcfg.get("max_patches_per_class") or {})
    keep = np.ones(len(cand), dtype=bool)
    for name, cap in class_caps.items():
        sel = np.flatnonzero(cand["label_name"].to_numpy() == name)
        keep[sel] = cap_waterfill(cand["case_id"].to_numpy()[sel], int(cap), seed, tag="|" + name)
    cand = cand.loc[keep].reset_index(drop=True)
    timings["cap"] = time.perf_counter() - t

    # 5. Partición + dedup de parches entre splits ------------------------------
    t = time.perf_counter()
    gcounts = (cand.groupby(["group", "label"]).size().unstack(fill_value=0)
               .reindex(columns=range(len(classes)), fill_value=0))
    ratios = {s: float(dcfg["split"][s]) for s in SPLITS}
    alpha = float(dcfg.get("split_alpha", 0.5))
    split_method = str(dcfg.get("split_method", "stratified"))
    if split_method == "random_search":
        split_groups = balanced_random_group_split(gcounts, ratios, seed, all_cases=sorted(set(group_of.values())),
                                                   n_iter=int(dcfg.get("split_search_iters", 400_000)),
                                                   min_groups=int(dcfg.get("split_min_groups", 2)))
    else:
        split_groups = stratified_group_split(gcounts, ratios, seed, all_cases=sorted(set(group_of.values())),
                                              alpha=alpha)
    g2s = {g: s for s, gs in split_groups.items() for g in gs}
    split_cases = {s: sorted(c for c in da_keys if g2s[group_of[c]] == s) for s in SPLITS}
    if group_by == "slide":  # comprobación extra: ningún Da-crop (fichero) en dos splits
        f2s = cand.groupby("src_file")["group"].first().map(g2s)
        assert f2s.notna().all()
    sets = [set(v) for v in split_cases.values()]
    assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:]), "Da repetidos entre splits"
    cand["split"] = cand["group"].map(g2s)

    # val se compara con train; test con train ∪ val. Se elimina el parche de val/test.
    H = H_all[cand["hrow"].to_numpy()]
    split_arr = cand["split"].to_numpy()
    drop = np.zeros(len(cand), dtype=bool)
    xdup = {}
    for s, ref_splits in (("val", ("train",)), ("test", ("train", "val"))):
        idx_s = np.flatnonzero(split_arr == s)
        idx_r = np.flatnonzero(np.isin(split_arr, ref_splits))
        pr = near_pairs(H[idx_s], H[idx_r], patch_thr)
        hit = np.unique(pr[:, 0])
        xdup[s] = int(len(hit))
        if dd.get("drop_cross_split", True):
            drop[idx_s[hit]] = True
    cand = cand.loc[~drop].reset_index(drop=True)
    timings["split"] = time.perf_counter() - t
    log.info("Dedup parches entre splits (Hamming ≤ %d): val %d, test %d", patch_thr, xdup["val"], xdup["test"])

    # 6. Extracción paralela a memmap ----------------------------------------
    t = time.perf_counter()
    paths = dict(zip(pairs.src_file, zip(pairs.image_path, pairs.mask_path)))
    P = params.patch_size
    split_meta: dict[str, pd.DataFrame] = {}
    ext_tasks = []
    for s in SPLITS:
        m = (cand[cand["split"] == s].sort_values(["src_file", "label", "y", "x"], kind="mergesort")
             .reset_index(drop=True))
        m.insert(0, "idx", np.arange(len(m), dtype=np.int64))
        split_meta[s] = m
        out_path = out_dir / f"{s}_images.npy"
        mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(len(m), P, P, 3))
        del mm  # crea el fichero con cabecera; los workers lo abren en r+
        for src, g in m.groupby("src_file", sort=False):
            ext_tasks.append((len(g), (*paths[src], params, str(out_path), g["idx"].to_numpy(),
                                       g["x"].to_numpy(), g["y"].to_numpy())))
    ext_tasks.sort(key=lambda a: -a[0])  # LPT
    with Pool(workers, initializer=_init_worker) as pool:
        written = sum(n for n, _ in pool.imap_unordered(_extract_task, [a for _, a in ext_tasks], chunksize=1))
    assert written == len(cand)
    for s, m in split_meta.items():
        cols = META_COLUMNS + (["slide"] if group_by == "slide" else [])
        if group_by == "slide":
            m["slide"] = m["split_key"]
        m[cols].to_csv(out_dir / f"{s}_meta.csv", index=False, float_format="%.5g")
    timings["extract"] = time.perf_counter() - t

    # 7. splits.json / preview / stats -------------------------------------------
    members: dict[str, list[str]] = {}
    for c, g in group_of.items():
        members.setdefault(g, []).append(c)
    splits_doc = {
        "seed": seed, "ratios": ratios, "alpha": alpha,
        "group_key": ("slide = lámina inferida de trainNNN_DaK (infer_slide_ids; 1 lámina = 1 paciente)"
                      if group_by == "slide" else
                      "case_id = DaNNN (id de tile dentro de la WSI, PROXY; no es id de paciente)"),
        "group_by": group_by,
        "split_method": split_method,
        "method": "iterative stratified group split (Sechidis 2011) sobre grupos Da fusionados por dHash de crops",
        "splits": split_cases,
        "n_cases": {s: len(v) for s, v in split_cases.items()},
        "sha256": {s: sha256_of_cases(v) for s, v in split_cases.items()},
        "merged_groups": {g: sorted(v) for g, v in sorted(members.items()) if len(v) > 1},
        "disjoint_by_case_id": group_by == "case",
        "disjoint_by_inferred_slide": group_by == "slide",
        "patient_disjoint_guaranteed": False,
    }
    with open(out_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits_doc, f, indent=2)

    t = time.perf_counter()
    if preview_png:
        save_preview(out_dir / "train_images.npy", split_meta["train"], classes, Path(preview_png), seed=seed)
    timings["preview"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_total

    table = (cand.groupby(["label_name", "split"]).size().unstack(fill_value=0)
             .reindex(index=classes, columns=list(SPLITS), fill_value=0))
    cases_tab = (cand.groupby(["label_name", "split"])["split_key"].nunique().unstack(fill_value=0)
                 .reindex(index=classes, columns=list(SPLITS), fill_value=0))
    bytes_on_disk = {s: (out_dir / f"{s}_images.npy").stat().st_size for s in SPLITS}
    stats = {
        "counts": {c: {s: int(table.loc[c, s]) for s in SPLITS} for c in classes},
        "cases_with_class": {c: {s: int(cases_tab.loc[c, s]) for s in SPLITS} for c in classes},
        "totals": {s: int(table[s].sum()) for s in SPLITS},
        "total_patches": int(len(cand)),
        "funnel": {"accepted_windows": {c: int(n_scanned.get(c, 0)) for c in classes},
                   "after_case_class_cap": {c: int(n_after_case_cap.get(c, 0)) for c in classes},
                   "final": {c: int(table.loc[c].sum()) for c in classes}},
        "n_images": int(len(pairs)), "n_case_ids": int(pairs.case_id.nunique()),
        "n_split_groups": int(len(members)),
        "n_windows_evaluated": n_windows,
        "dedup": {"hash": "dHash 16x16 (256 bits)", "crop_hamming_thr": crop_thr,
                  "near_duplicate_crop_pairs": [list(x) for x in dup_crops],
                  "crop_nn_hamming_median": float(np.median(nn)), "crop_nn_hamming_min": int(nn.min()),
                  "patch_hamming_thr": patch_thr, "cross_split_patches_removed": xdup},
        "grouping_caveat": ("case_id = DaNNN es el índice de tile dentro de la WSI (proxy). Los 731 crops "
                            "proceden de 49 WSI/pacientes TRACERx sin ID disponible: la disjunción por "
                            "paciente entre train/val/test NO puede garantizarse."),
        "patient_disjoint_guaranteed": False,
        "bytes_on_disk": bytes_on_disk, "gb_on_disk": round(sum(bytes_on_disk.values()) / 1e9, 3),
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
        "scan_cpu_s": {"load": round(sum(r["t_load"] for r in results), 2),
                       "scan": round(sum(r["t_scan"] for r in results), 2)},
        "workers": workers,
        "params": dict(params.__dict__),
        "class_caps": class_caps, "max_patches_per_case_class": cap_cc,
    }
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, default=str)
    _publish(out_dir, final_dir)
    log.info("Parches por clase/split:\n%s", table.to_string())
    log.info("Tiempos: %s", stats["timings_s"])
    return stats
