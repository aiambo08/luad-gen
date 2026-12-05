"""Benchmark HPC del cálculo de pureza por ventana (tiling) — eje "aceleración".

Cómputo de referencia (idéntico en todas las variantes): para cada máscara etiquetada
``lab`` (H×W, valores 0..V-1; V = 6 patrones + "no anotado") y la rejilla de ventanas
nativas ``P×P`` (P = 281) con paso ``s`` (por defecto 70, el más denso usado), obtener el
recuento de píxeles por valor de cada ventana ``counts[ny, nx, V]`` (int32) y aplicar la
regla de selección (dominancia ≥ min_purity y cobertura ≥ min_coverage, por clase).

Variantes:

a)  ``python_naive``     bucles Python puros por ventana y píxel (subconjunto → extrapolado).
a') ``numpy_loop``       bucle Python por ventana + ``np.bincount`` (subconjunto → extrapolado).
b)  ``numpy_sat``        *summed-area tables* + indexado vectorizado sobre toda la rejilla
                         (la implementación de producción, ``luadgen.data.tiling``).
    ``numpy_band``       SAT "dispersa": sólo las filas frontera de la rejilla
                         (``np.add.reduceat`` + prefijos), sin la SAT completa.
    ``stride sweep``     tiempo por imagen vs paso (281…17 px) para ver dónde compensa la SAT.
c)  ``numba_sat``        SAT one-hot + ventanas con ``@njit`` (1 hilo).
    ``numba_sat_par``    lo mismo con ``@njit(parallel=True)`` / ``prange`` (2 pasadas paralelas).
    ``numba_brute_par``  fuerza bruta O(P²) por ventana con ``prange`` (algoritmo vs hardware).
    ``numba_band``/``numba_band_par``  histograma deslizante por bandas de filas (cada píxel
                         entra y sale una vez de la banda; sin SAT completa de V·H·W·4 bytes),
                         paralelo por franjas de columnas disjuntas.
d)  ``multiprocessing``  pipeline completo por imagen (lectura + tejido + SAT + blur + dHash)
                         con ``Pool`` de 1, 2, 4, 8, 16, 28 procesos: speedup, eficiencia,
                         Karp–Flatt y ajuste de Amdahl de la fracción serie.
    ``numba threads``    escalado fuerte de los kernels ``prange`` con 1..28 hilos.
e)  ``torch_*`` (GPU)    one-hot + ``avg_pool2d`` y SAT con ``cumsum`` en CUDA, extremo a
                         extremo (incluye H2D de la máscara y D2H del resultado). Se ejecuta
                         bajo ``gpu_lock``; si la GPU está ocupada se omite (``--gpu-only``
                         permite añadirlo más tarde al JSON existente).

Todas las variantes se verifican contra ``numpy_sat`` con igualdad exacta (assert).

    python bench/bench_tiling.py [--stride 70] [--workers 1,2,4,8,16,28] [--gpu auto|skip|only]

Salidas: ``results/bench_tiling.json``, ``report/figures/bench_tiling_speedup.png``,
``report/figures/bench_tiling_scaling.png``.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numba  # noqa: E402
import numpy as np  # noqa: E402
from numba import njit, prange  # noqa: E402

from luadgen.data.build_dataset import _init_worker, _scan_task, list_pairs  # noqa: E402
from luadgen.data.tiling import TilingParams, class_count_maps, purity_from_counts, window_grid  # noqa: E402
from luadgen.utils.common import GPU_LOCK_PATH, get_logger, gpu_lock, load_config  # noqa: E402

log = get_logger("bench_tiling")

# ---------------------------------------------------------------------------
# a) Python puro y bucle NumPy
# ---------------------------------------------------------------------------


def counts_python_naive(lab_rows: list, windows: list[tuple[int, int]], P: int, V: int) -> list[list[int]]:
    """Recuento por ventana con bucles Python anidados (sin NumPy)."""
    out = []
    for y, x in windows:
        c = [0] * V
        for i in range(y, y + P):
            row = lab_rows[i]
            for j in range(x, x + P):
                c[row[j]] += 1
        out.append(c)
    return out


def rule_python(c: list[int], K: int, P: int, min_pur, min_cov) -> tuple[int, bool]:
    """Regla de selección en Python puro para una ventana."""
    ann = sum(c[:K])
    k = max(range(K), key=lambda i: c[i])
    ok = ann > 0 and c[k] / ann >= min_pur[k] and ann / (P * P) >= min_cov[k]
    return k, ok


def counts_numpy_loop(lab: np.ndarray, ys, xs, P: int, V: int) -> np.ndarray:
    """Bucle Python sobre ventanas; ``np.bincount`` vectoriza sólo el interior."""
    out = np.empty((len(ys), len(xs), V), np.int32)
    for a, y in enumerate(ys):
        for b, x in enumerate(xs):
            out[a, b] = np.bincount(lab[y:y + P, x:x + P].ravel(), minlength=V)
    return out


def counts_numpy_sat(lab, ys, xs, P, V):
    return class_count_maps(lab, V, ys, xs, P)


def counts_numpy_band(lab, ys, xs, P, V):
    """SAT dispersa: sumas por bloques de filas entre fronteras {y, y+P} (``reduceat``),
    prefijo sobre bloques → bandas (ny, W), y prefijo horizontal → ventanas."""
    U = np.unique(np.concatenate([ys, ys + P]))
    ia, ib = np.searchsorted(U, ys), np.searchsorted(U, ys + P)
    out = np.empty((len(ys), len(xs), V), np.int32)
    C = np.zeros((len(U), lab.shape[1]), np.int32)
    Q = np.zeros((len(ys), lab.shape[1] + 1), np.int32)
    sub = lab[U[0]:U[-1]]
    for v in range(V):
        blk = np.add.reduceat(sub == v, U[:-1] - U[0], axis=0, dtype=np.int32)
        np.cumsum(blk, axis=0, out=C[1:])
        np.cumsum(C[ib] - C[ia], axis=1, out=Q[:, 1:])
        out[..., v] = Q[:, xs + P] - Q[:, xs]
    return out


# ---------------------------------------------------------------------------
# c) Numba — cada kernel se compila en serie (njit) y en paralelo (parallel=True);
#    en modo serie ``prange`` equivale a ``range``.
# ---------------------------------------------------------------------------


def _sat_onehot(lab, V):
    """SAT one-hot (H+1, W+1, V) en dos pasadas: prefijos por fila (paralelo por filas) y
    acumulación vertical por bloques de columnas (paralelo por bloques; acceso por filas)."""
    H, W = lab.shape
    S = np.zeros((H + 1, W + 1, V), np.int32)
    for i in prange(H):
        for j in range(W):
            for v in range(V):
                S[i + 1, j + 1, v] = S[i + 1, j, v]
            S[i + 1, j + 1, lab[i, j]] += 1
    nblk = 64
    bw = (W + nblk - 1) // nblk
    for blk in prange(nblk):
        j0 = 1 + blk * bw
        j1 = min(W + 1, j0 + bw)
        for i in range(1, H + 1):
            for j in range(j0, j1):
                for v in range(V):
                    S[i, j, v] += S[i - 1, j, v]
    return S


def _sat_windows(S, ys, xs, P):
    V = S.shape[2]
    out = np.empty((len(ys), len(xs), V), np.int32)
    for a in prange(len(ys)):
        y0 = ys[a]
        y1 = y0 + P
        for b in range(len(xs)):
            x0 = xs[b]
            x1 = x0 + P
            for v in range(V):
                out[a, b, v] = S[y1, x1, v] - S[y0, x1, v] - S[y1, x0, v] + S[y0, x0, v]
    return out


def _brute(lab, ys, xs, P, V):
    ny, nx = len(ys), len(xs)
    out = np.zeros((ny, nx, V), np.int32)
    for t in prange(ny * nx):
        a = t // nx
        b = t % nx
        for i in range(ys[a], ys[a] + P):
            for j in range(xs[b], xs[b] + P):
                out[a, b, lab[i, j]] += 1
    return out


def _band(lab, ys, xs, P, V, nstrip):
    """Histograma deslizante por bandas de filas (estilo Huang) + prefijos horizontales.

    1) Para cada franja de columnas (prange, escrituras disjuntas) se mantiene el histograma
       por columna de la banda de filas ``[ys[a], ys[a]+P)``: al pasar de ``a-1`` a ``a`` se
       restan las filas que salen y se suman las que entran → cada píxel se visita 2 veces.
    2) Para cada banda (prange) se hace un prefijo sobre columnas y se restan los extremos.
    Memoria O(ny·W·V) en lugar de O(H·W·V)."""
    H, W = lab.shape
    ny, nx = len(ys), len(xs)
    R = np.zeros((ny, W, V), np.int32)
    for st in prange(nstrip):
        j0 = st * W // nstrip
        j1 = (st + 1) * W // nstrip
        col = np.zeros((j1 - j0, V), np.int32)
        for i in range(ys[0], ys[0] + P):
            for j in range(j0, j1):
                col[j - j0, lab[i, j]] += 1
        for j in range(j0, j1):
            for v in range(V):
                R[0, j, v] = col[j - j0, v]
        for a in range(1, ny):
            for i in range(ys[a - 1], ys[a]):
                for j in range(j0, j1):
                    col[j - j0, lab[i, j]] -= 1
            for i in range(ys[a - 1] + P, ys[a] + P):
                for j in range(j0, j1):
                    col[j - j0, lab[i, j]] += 1
            for j in range(j0, j1):
                for v in range(V):
                    R[a, j, v] = col[j - j0, v]
    out = np.empty((ny, nx, V), np.int32)
    for a in prange(ny):
        pre = np.zeros((W + 1, V), np.int32)
        for j in range(W):
            for v in range(V):
                pre[j + 1, v] = pre[j, v] + R[a, j, v]
        for b in range(nx):
            for v in range(V):
                out[a, b, v] = pre[xs[b] + P, v] - pre[xs[b], v]
    return out


_sat_ser, _sat_par = njit(cache=True)(_sat_onehot), njit(parallel=True, cache=True)(_sat_onehot)
_win_ser, _win_par = njit(cache=True)(_sat_windows), njit(parallel=True, cache=True)(_sat_windows)
_brute_par = njit(parallel=True, cache=True)(_brute)
_band_ser, _band_par = njit(cache=True)(_band), njit(parallel=True, cache=True)(_band)


def counts_numba_sat(lab, ys, xs, P, V):
    return _win_ser(_sat_ser(lab, V), ys, xs, P)


def counts_numba_sat_par(lab, ys, xs, P, V):
    return _win_par(_sat_par(lab, V), ys, xs, P)


def counts_numba_brute_par(lab, ys, xs, P, V):
    return _brute_par(lab, ys, xs, P, V)


def counts_numba_band(lab, ys, xs, P, V):
    return _band_ser(lab, ys, xs, P, V, 1)


def counts_numba_band_par(lab, ys, xs, P, V):
    return _band_par(lab, ys, xs, P, V, 4 * numba.get_num_threads())


# ---------------------------------------------------------------------------
# e) GPU (torch)
# ---------------------------------------------------------------------------


def make_torch_variants() -> dict:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    dev = torch.device("cuda")

    def stride_of(ys, xs, P):
        return int(ys[1] - ys[0]) if len(ys) > 1 else (int(xs[1] - xs[0]) if len(xs) > 1 else P)

    def avgpool(lab, ys, xs, P, V):
        # Sumas enteras ≤ P² < 2^24 exactas en fp32; ×P²/P² puede redondear → round().
        t = torch.from_numpy(lab).to(dev, non_blocking=True)
        oh = F.one_hot(t.long(), V).permute(2, 0, 1).float().unsqueeze(0)
        cnt = F.avg_pool2d(oh, P, stride=stride_of(ys, xs, P), divisor_override=1)
        cnt = cnt[0, :, :len(ys), :len(xs)].round().to(torch.int32).permute(1, 2, 0)
        return cnt.cpu().numpy()

    def sat(lab, ys, xs, P, V):
        t = torch.from_numpy(lab).to(dev, non_blocking=True)
        oh = F.one_hot(t.long(), V).to(torch.int32)  # (H,W,V)
        S = torch.zeros((oh.shape[0] + 1, oh.shape[1] + 1, V), dtype=torch.int32, device=dev)
        S[1:, 1:] = oh.cumsum(0).cumsum(1)
        y0 = torch.from_numpy(ys).to(dev)[:, None]
        x0 = torch.from_numpy(xs).to(dev)[None, :]
        y1, x1 = y0 + P, x0 + P
        return (S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]).cpu().numpy()

    return {"torch_avgpool_gpu": avgpool, "torch_sat_gpu": sat,
            "_sync": torch.cuda.synchronize, "_device": torch.cuda.get_device_name(0), "_torch": torch.__version__}


def gpu_lock_is_free() -> bool:
    """Sondeo no bloqueante del cerrojo de GPU (para no esperar horas a un entrenamiento)."""
    if os.environ.get("LUAD_GPU_LOCK_DISABLE") == "1":
        return True
    GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GPU_LOCK_PATH, "a+") as fh:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return True
        except OSError:
            return False


# ---------------------------------------------------------------------------
# Medida
# ---------------------------------------------------------------------------


class Rule:
    """Regla de selección vectorizada (común a todas las variantes, incluida en el tiempo)."""

    def __init__(self, params: TilingParams):
        K = params.n_classes
        self.K, self.P = K, params.native_window
        self.min_pur = np.array([params.class_min_purity(c) for c in range(K)])
        self.min_cov = np.array([params.class_min_coverage(c) for c in range(K)])

    def __call__(self, counts):
        label, pur, cov = purity_from_counts(counts, self.K, self.P)
        return label, (cov > 0) & (pur >= self.min_pur[label]) & (cov >= self.min_cov[label])


def load_label_masks(pairs, params: TilingParams) -> list[np.ndarray]:
    from scipy.io import loadmat

    lut = params.lut()
    return [lut[loadmat(p)["mask"]] for p in pairs["mask_path"]]


def time_variant(fn, masks, grids, P, V, rule, ref, repeats=3, sync=None) -> tuple[float, bool]:
    """Mediana de ``repeats`` pasadas (recuentos + regla) sobre ``masks``; verifica contra ``ref``."""
    times, ok = [], True
    for r in range(repeats):
        if sync:
            sync()
        t0 = time.perf_counter()
        outs = []
        for m, (ys, xs) in zip(masks, grids):
            c = fn(m, ys, xs, P, V)
            outs.append((c, rule(c)))
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
        if r == 0 and ref is not None:
            ok = all(np.array_equal(c, rc) and np.array_equal(acc[1], racc[1])
                     for (c, acc), (rc, racc) in zip(outs, ref))
    return float(np.median(times)), ok


def amdahl_fit(p: np.ndarray, speedup: np.ndarray) -> float:
    """Fracción serie f que minimiza el error cuadrático de S(p) = 1 / (f + (1−f)/p)."""
    from scipy.optimize import minimize_scalar

    def loss(f):
        return float(np.sum((1.0 / (f + (1 - f) / p) - speedup) ** 2))

    return float(minimize_scalar(loss, bounds=(0.0, 1.0), method="bounded").x)


def scaling_block(workers: list[int], times: list[float]) -> dict:
    p = np.asarray(workers, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    S = t[0] / t * p[0]  # referido a workers[0] (= 1)
    E = S / p
    kf = [None] + [float((1 / s - 1 / q) / (1 - 1 / q)) for s, q in zip(S[1:], p[1:])]
    f = amdahl_fit(p, S)
    return {"workers": workers, "time_s": [round(x, 4) for x in t.tolist()],
            "speedup": [round(x, 3) for x in S.tolist()], "efficiency": [round(x, 3) for x in E.tolist()],
            "karp_flatt": [None if k is None else round(k, 4) for k in kf],
            "amdahl_serial_fraction": round(f, 4), "amdahl_max_speedup": round(1 / f, 1) if f > 0 else None}


def background_load(seconds: float = 2.0) -> dict:
    """Carga de CPU del sistema (otros procesos) medida justo antes de un experimento."""
    try:
        import psutil

        return {"cpu_percent": psutil.cpu_percent(interval=seconds),
                "ram_used_gb": round(psutil.virtual_memory().used / 1e9, 1)}
    except ImportError:
        return {}


def cpu_info() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "python": platform.python_version(),
            "numpy": np.__version__, "numba": numba.__version__,
            "numba_threads_max": numba.config.NUMBA_NUM_THREADS}
    try:
        import psutil

        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    return info


# ---------------------------------------------------------------------------
# Figuras (paleta categórica validada, slots 1–3; texto en tinta neutra)
# ---------------------------------------------------------------------------

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_speedup(res: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    v = res["variants"]
    order = sorted(v, key=lambda k: -v[k]["time_s"])
    times = [v[k]["time_s"] for k in order]
    base = v["python_naive"]["time_s"]
    labels = [k + (" *" if v[k].get("extrapolated") else "") for k in order]
    colors = [C3 if "gpu" in k else (C2 if k.startswith("numba") else C1) for k in order]
    sw = res.get("stride_sweep")
    h = 0.42 * len(order) + 1.4
    if sw:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, h), gridspec_kw={"width_ratios": [1.45, 1]})
    else:
        fig, ax = plt.subplots(figsize=(7.4, h))
    ax.barh(labels, times, color=colors, height=0.6)
    ax.set_xscale("log")
    for i, t in enumerate(times):
        ax.text(t * 1.15, i, f"{t:.3g} s  ·  ×{base / t:,.0f}", va="center", fontsize=8.5, color=INK)
    c = res["config"]
    ax.set_xlabel(f"Tiempo para las {c['n_images']} máscaras (s, escala log)", color=INK)
    ax.set_xlim(min(times) / 2, max(times) * 40)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Pureza por ventana {c['window']}×{c['window']} px, paso {c['stride']} "
                 f"({c['n_windows']:,} ventanas): tiempo y speedup vs Python puro", fontsize=9.5, color=INK,
                 loc="left")
    handles = [Patch(color=C1, label="Python / NumPy"), Patch(color=C2, label="Numba (CPU)")]
    if any("gpu" in k for k in order):
        handles.append(Patch(color=C3, label="GPU (torch, con transferencias)"))
    # Arriba a la derecha: las barras superiores (las más rápidas) son cortas → zona libre.
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
    fig.text(0.01, 0.01, "* extrapolado desde un subconjunto (tiempo por ventana × nº de ventanas)",
             fontsize=7.5, color=INK2)
    if sw:
        styles = {"numpy_loop": (INK2, "o", ":"), "numpy_sat": (C1, "s", "-"), "numpy_band": (C1, "^", "--"),
                  "numba_band_par": (C2, "D", "-")}
        wpi = np.asarray(sw["windows_per_image"])
        for name, ms in sw["ms_per_image"].items():
            col, mk, ls = styles.get(name, (INK, "o", "-"))
            bx.plot(wpi, ms, color=col, marker=mk, ls=ls, lw=2, ms=6, label=name)
        for x, st in zip(wpi, sw["strides"]):
            bx.annotate(f"s={st}", (x, bx.get_ylim()[0]), xytext=(0, 4), textcoords="offset points",
                        fontsize=7, color=INK2, ha="center")
        bx.set_xscale("log")
        bx.set_yscale("log")
        bx.set_xlabel("Ventanas por imagen 2000×2000 (paso s decreciente →)", color=INK)
        bx.set_ylabel("ms por imagen", color=INK)
        bx.set_title(f"Coste vs densidad de ventanas ({sw['n_images']} imágenes)", fontsize=9.5,
                     color=INK, loc="left")
        _style(bx)
        bx.legend(fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_scaling(res: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nt = res.get("numba_threads", {})
    series = [(res.get("multiprocessing"), "Pool de procesos (pipeline completo)", C1, "o"),
              (nt.get("numba_band_par"), "Numba prange — bandas", C2, "s"),
              (nt.get("numba_sat_par"), "Numba prange — SAT completa", C3, "^")]
    series = [s for s in series if s[0] is not None]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    pmax = max(max(d["workers"]) for d, *_ in series)
    for d, label, col, mk in series:
        p = np.asarray(d["workers"])
        f = d["amdahl_serial_fraction"]
        pp = np.linspace(1, p.max(), 200)
        a1.plot(p, d["speedup"], marker=mk, color=col, lw=2, ms=6, label=label)
        a1.plot(pp, 1 / (f + (1 - f) / pp), color=col, lw=1, ls="--", label=f"  Amdahl f = {f:.3f}")
        a2.plot(p, d["efficiency"], marker=mk, color=col, lw=2, ms=6, label=label)
    a1.plot([1, pmax], [1, pmax], color=INK2, lw=1, ls=":", label="ideal")
    a1.set_xlabel("Nº de procesos / hilos", color=INK)
    a1.set_ylabel("Speedup  T(1) / T(p)", color=INK)
    a1.set_title("Escalado fuerte", fontsize=10, color=INK, loc="left")
    a2.axhline(1.0, color=INK2, lw=1, ls=":")
    a2.set_ylim(0, 1.15)
    a2.set_xlabel("Nº de procesos / hilos", color=INK)
    a2.set_ylabel("Eficiencia  S(p) / p", color=INK)
    a2.set_title("Eficiencia paralela", fontsize=10, color=INK, loc="left")
    ncore = res["config"]["cpu"].get("physical_cores")
    for ax in (a1, a2):
        _style(ax)
        ax.set_xticks(series[0][0]["workers"])
        if ncore:
            ax.axvline(ncore, color=GRID, lw=6, zorder=0)
    if ncore:
        a2.text(ncore, 1.07, f" {ncore} núcleos físicos", fontsize=7.5, color=INK2)
    a1.legend(fontsize=7.2, frameon=False, loc="upper left")
    a2.legend(fontsize=7.2, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------


def finalize_variants(res: dict) -> None:
    n = res["config"]["n_windows"]
    base = res["variants"]["python_naive"]["time_s"]
    loopb = res["variants"]["numpy_loop"]["time_s"]
    npsat = res["variants"]["numpy_sat"]["time_s"]
    for d in res["variants"].values():
        d["speedup_vs_python"] = round(base / d["time_s"], 1)
        d["speedup_vs_numpy_loop"] = round(loopb / d["time_s"], 2)
        d["speedup_vs_numpy_sat"] = round(npsat / d["time_s"], 2)
        d["windows_per_s"] = round(n / d["time_s"], 0)


def run_gpu(res, masks, grids, P, V, rule, ref, repeats) -> None:
    tv = make_torch_variants()
    if not tv:
        res["gpu_status"] = "no disponible (torch sin CUDA)"
        return
    if not gpu_lock_is_free():
        res["gpu_status"] = "omitido: GPU ocupada por otro proceso (gpu_lock); usar --gpu only más tarde"
        log.warning(res["gpu_status"])
        return
    sync = tv.pop("_sync")
    res["config"]["gpu"], res["config"]["torch"] = tv.pop("_device"), tv.pop("_torch")
    with gpu_lock("data_bench"):
        for name, fn in tv.items():
            fn(masks[0], *grids[0], P, V)  # calentamiento (contexto CUDA, kernels)
            sync()
            t, ok = time_variant(fn, masks, grids, P, V, rule, ref, repeats, sync=sync)
            res["variants"][name] = {"time_s": t, "includes_transfers": True}
            res["equivalence"][name] = bool(ok)
            log.info("%s: %.3fs ok=%s", name, t, ok)
    res["gpu_status"] = "ok"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--stride", type=int, default=70, help="paso en px nativos (70 = el más denso usado)")
    ap.add_argument("--workers", default="1,2,4,8,16,28")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--naive-windows", type=int, default=96, help="ventanas para Python puro")
    ap.add_argument("--loop-every", type=int, default=8, help="numpy_loop sobre 1 de cada N máscaras")
    ap.add_argument("--limit", type=int, default=None, help="usar sólo N imágenes")
    ap.add_argument("--sweep-images", type=int, default=24)
    ap.add_argument("--sweep-strides", default="281,140,70,35,17",
                    type=lambda v: [int(x) for x in v.split(",")])
    ap.add_argument("--gpu", choices=["auto", "skip", "only"], default="auto",
                    help="only: añade las variantes GPU a un JSON existente")
    ap.add_argument("--no-mp", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "bench_tiling.json"))
    ap.add_argument("--fig-dir", default=str(ROOT / "report" / "figures"))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    params = TilingParams.from_config(cfg)
    P, s, V = params.native_window, args.stride, params.n_classes + 1
    rule = Rule(params)
    pairs = list_pairs(cfg["paths"]["raw_images"], cfg["paths"]["raw_masks"])
    if args.limit:
        pairs = pairs.iloc[:args.limit].reset_index(drop=True)
    workers = [int(w) for w in args.workers.split(",")]

    t0 = time.perf_counter()
    masks = load_label_masks(pairs, params)
    t_load = time.perf_counter() - t0
    grids = [window_grid(*m.shape, P, s) for m in masks]
    keep = [k for k, (ys, xs) in enumerate(grids) if len(ys) and len(xs)]  # imágenes < P no tienen ventanas
    masks, grids = [masks[k] for k in keep], [grids[k] for k in keep]
    n_windows = int(sum(len(ys) * len(xs) for ys, xs in grids))
    n_px = int(sum(m.size for m in masks))
    log.info("%d máscaras (%.1f Mpx), %d ventanas %d px (paso %d); carga %.1fs",
             len(masks), n_px / 1e6, n_windows, P, s, t_load)
    ref = [(c, rule(c)) for c in (counts_numpy_sat(m, ys, xs, P, V) for m, (ys, xs) in zip(masks, grids))]

    if args.gpu == "only":
        with open(args.out, encoding="utf-8") as f:
            res = json.load(f)
        run_gpu(res, masks, grids, P, V, rule, ref, args.repeats)
        finalize_variants(res)
        assert all(res["equivalence"].values()), res["equivalence"]
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        plot_speedup(res, Path(args.fig_dir) / "bench_tiling_speedup.png")
        return

    res = {"config": {"window": P, "output_patch": params.patch_size, "stride": s, "n_values": V,
                      "n_images": len(masks), "n_windows": n_windows, "megapixels": round(n_px / 1e6, 1),
                      "repeats": args.repeats, "cpu": cpu_info(), "mask_load_s": round(t_load, 2),
                      "rule": "dominancia>=min_purity & cobertura>=min_coverage (por clase), incluida en el tiempo",
                      "background_load_start": background_load()},
           "variants": {}, "equivalence": {}}

    # b) referencia: NumPy SAT ------------------------------------------------
    t, ok = time_variant(counts_numpy_sat, masks, grids, P, V, rule, ref, args.repeats)
    res["variants"]["numpy_sat"] = {"time_s": t}
    res["equivalence"]["numpy_sat"] = ok
    log.info("numpy_sat: %.3fs", t)
    t, ok = time_variant(counts_numpy_band, masks, grids, P, V, rule, ref, args.repeats)
    res["variants"]["numpy_band"] = {"time_s": t}
    res["equivalence"]["numpy_band"] = ok
    log.info("numpy_band: %.3fs ok=%s", t, ok)

    # a) Python puro: subconjunto de ventanas repartido entre imágenes ------------
    rng = np.random.default_rng(0)
    idx_img = rng.choice(len(masks), size=min(12, len(masks)), replace=False)
    per_img = max(1, args.naive_windows // len(idx_img))
    t_naive, n_naive, ok = 0.0, 0, True
    for k in idx_img:
        ys, xs = grids[k]
        rows = masks[k].tolist()  # conversión a listas Python: preparación, no cronometrada
        sel = [(int(rng.integers(len(ys))), int(rng.integers(len(xs)))) for _ in range(per_img)]
        wins = [(int(ys[a]), int(xs[b])) for a, b in sel]
        t1 = time.perf_counter()
        out = counts_python_naive(rows, wins, P, V)
        dec = [rule_python(c, rule.K, P, rule.min_pur, rule.min_cov) for c in out]
        t_naive += time.perf_counter() - t1
        n_naive += len(wins)
        rc, (rl, racc) = ref[k]
        ok &= all(list(rc[a, b]) == o and bool(racc[a, b]) == d[1] and (not d[1] or rl[a, b] == d[0])
                  for (a, b), o, d in zip(sel, out, dec))
    per_win = t_naive / n_naive
    res["variants"]["python_naive"] = {"time_s": per_win * n_windows, "extrapolated": True,
                                       "measured_windows": n_naive, "measured_s": round(t_naive, 3),
                                       "s_per_window": per_win}
    res["equivalence"]["python_naive"] = bool(ok)
    log.info("python_naive: %.2e s/ventana → %.0fs extrapolado", per_win, per_win * n_windows)

    # a') bucle NumPy (1 de cada N máscaras) ------------------------------------
    sub = list(range(0, len(masks), args.loop_every))
    sub_w = sum(len(grids[k][0]) * len(grids[k][1]) for k in sub)
    t1 = time.perf_counter()
    outs = [(c, rule(c)) for c in (counts_numpy_loop(masks[k], *grids[k], P, V) for k in sub)]
    t_loop = time.perf_counter() - t1
    res["variants"]["numpy_loop"] = {"time_s": t_loop / sub_w * n_windows, "extrapolated": True,
                                     "measured_windows": sub_w, "measured_s": round(t_loop, 3)}
    res["equivalence"]["numpy_loop"] = all(np.array_equal(o[0], ref[k][0]) for o, k in zip(outs, sub))
    log.info("numpy_loop: %.0fs extrapolado", res["variants"]["numpy_loop"]["time_s"])

    # c) Numba (compilación excluida y reportada) ---------------------------------
    numba_variants = [("numba_sat", counts_numba_sat), ("numba_sat_par", counts_numba_sat_par),
                      ("numba_brute_par", counts_numba_brute_par), ("numba_band", counts_numba_band),
                      ("numba_band_par", counts_numba_band_par)]
    for name, fn in numba_variants:
        t1 = time.perf_counter()
        fn(masks[0], *grids[0], P, V)  # JIT (o carga desde la caché de Numba)
        t_jit = time.perf_counter() - t1
        reps = 1 if name == "numba_brute_par" else args.repeats
        t, ok = time_variant(fn, masks, grids, P, V, rule, ref, reps)
        res["variants"][name] = {"time_s": t, "jit_first_call_s": round(t_jit, 3),
                                 "threads": numba.get_num_threads() if name.endswith("_par") else 1}
        res["equivalence"][name] = bool(ok)
        log.info("%s: %.3fs (jit %.2fs) ok=%s", name, t, t_jit, ok)

    # Barrido de paso: coste por imagen (subconjunto de imágenes 2000×2000) ------------
    big = [k for k, m in enumerate(masks) if m.shape == (2000, 2000)][:args.sweep_images]
    sweep = {"strides": args.sweep_strides, "n_images": len(big), "ms_per_image": {}, "windows_per_image": []}
    sweep_fns = [("numpy_loop", counts_numpy_loop), ("numpy_sat", counts_numpy_sat),
                 ("numpy_band", counts_numpy_band), ("numba_band_par", counts_numba_band_par)]
    for st in args.sweep_strides:
        gs = [window_grid(*masks[k].shape, P, st) for k in big]
        sweep["windows_per_image"].append(len(gs[0][0]) * len(gs[0][1]))
        r0 = [counts_numpy_sat(masks[k], *g, P, V) for k, g in zip(big, gs)]
        for name, fn in sweep_fns:
            t1 = time.perf_counter()
            o = [fn(masks[k], *g, P, V) for k, g in zip(big, gs)]
            dt = (time.perf_counter() - t1) / len(big) * 1e3
            assert all(np.array_equal(a, b) for a, b in zip(o, r0)), f"{name} stride {st}"
            sweep["ms_per_image"].setdefault(name, []).append(round(dt, 3))
        log.info("sweep stride %d: %s", st, {k: v[-1] for k, v in sweep["ms_per_image"].items()})
    res["stride_sweep"] = sweep

    # Escalado de hilos Numba -------------------------------------------------------
    max_thr = numba.config.NUMBA_NUM_THREADS
    thr_list = [w for w in workers if w <= max_thr]
    res["numba_threads"] = {"background_load": background_load()}
    for name, fn in [("numba_sat_par", counts_numba_sat_par), ("numba_band_par", counts_numba_band_par)]:
        t_thr = []
        for w in thr_list:
            numba.set_num_threads(w)
            t, ok = time_variant(fn, masks, grids, P, V, rule, ref, args.repeats)
            assert ok, f"{name} con {w} hilos difiere"
            t_thr.append(t)
            log.info("%s threads=%d: %.3fs", name, w, t)
        res["numba_threads"][name] = scaling_block(thr_list, t_thr)
    numba.set_num_threads(max_thr)

    # e) GPU ---------------------------------------------------------------------------
    if args.gpu == "auto":
        run_gpu(res, masks, grids, P, V, rule, ref, args.repeats)
    else:
        res["gpu_status"] = "omitido (--gpu skip)"

    finalize_variants(res)
    assert all(res["equivalence"].values()), f"Resultados distintos: {res['equivalence']}"

    # d) Multiprocessing sobre imágenes (pipeline completo de scan) -------------------
    if not args.no_mp:
        sub_pairs = pairs.iloc[keep] if len(keep) < len(pairs) else pairs
        tasks = [(r.src_file, r.image_path, r.mask_path, params)
                 for r in sub_pairs.sort_values("file_size", ascending=False).itertuples()]

        def run(nw):
            t1 = time.perf_counter()
            with Pool(nw, initializer=_init_worker) as pool:
                out = list(pool.imap_unordered(_scan_task, tasks, chunksize=1))
            return time.perf_counter() - t1, sorted(out, key=lambda d: d["src_file"])

        def signature(out):
            return [(d["src_file"], d["x"].tobytes(), d["y"].tobytes(), d["label"].tobytes()) for d in out]

        t_warm, warm = run(max(workers))  # calienta la caché de ficheros del SO
        sig_ref = signature(warm)
        t_mp, loads = [], []
        for nw in workers:
            loads.append(background_load(1.0))
            t, out = run(nw)
            assert signature(out) == sig_ref, f"Resultados distintos con {nw} procesos"
            t_mp.append(t)
            log.info("multiprocessing workers=%d: %.2fs (carga previa %s)", nw, t, loads[-1])
        res["multiprocessing"] = scaling_block(workers, t_mp)
        res["multiprocessing"].update(
            warmup_s=round(t_warm, 2), identical_results=True, background_load_before_each=loads,
            task="load + tejido + SAT pureza/cobertura + blur + dHash por imagen (strides por clase de la config)",
            serial_cpu_breakdown_s={"load": round(sum(d["t_load"] for d in warm), 2),
                                    "scan": round(sum(d["t_scan"] for d in warm), 2)})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    fig_dir = Path(args.fig_dir)
    plot_speedup(res, fig_dir / "bench_tiling_speedup.png")
    plot_scaling(res, fig_dir / "bench_tiling_scaling.png")
    log.info("Resultados en %s", args.out)
    for k, d in sorted(res["variants"].items(), key=lambda kv: -kv[1]["time_s"]):
        log.info("%-18s %10.3fs  x%-10.1f (vs numpy_sat x%.2f)", k, d["time_s"], d["speedup_vs_python"],
                 d["speedup_vs_numpy_sat"])


if __name__ == "__main__":
    main()
