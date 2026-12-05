"""Extracción de parches por patrón mediante *summed-area tables* (SAT).

Núcleo del pipeline de curación de ANORAK (ver ``docs/research_notes.md`` §0):

1. Lectura del par imagen/máscara (``.mat``, clave ``mask``) y verificación de tamaños.
2. Resolución: los crops están a ``source_mpp`` ≈ 0.456 µm/px. Se evalúan ventanas
   **nativas** de ``native_window`` px (281 = 256·0.5/0.456) y cada parche aceptado se
   redimensiona a ``patch_size`` (256) con ``cv2.INTER_AREA`` → 128 µm a 0.5 µm/px.
   Todos los criterios se calculan sobre la ventana nativa (máscara sin interpolar).
3. Máscara de tejido por saturación HSV con umbral de Otsu acotado.
4. Recuento por clase de **todas** las ventanas candidatas de una rejilla con paso
   configurable (en px nativos), en O(1) por ventana gracias a imágenes integrales de la
   codificación *one-hot* de la máscara; evaluación vectorizada sobre toda la rejilla.
5. Filtro de desenfoque: varianza del Laplaciano (``cv2.Laplacian``, gris) de la ventana,
   evaluada de forma perezosa sólo en las ventanas que superan los demás criterios
   (decenas por imagen): evita dos SAT float64 de la imagen completa (~64 MB por proceso,
   relevante con 28 procesos) y usa la definición estándar por parche.

Regla de selección (las anotaciones de ANORAK sólo trazan el epitelio tumoral; estroma,
luces y aire quedan en 0, por lo que la pureza "sobre todos los píxeles" es inviable):

- ``label``     = patrón anotado dominante (argmax sobre los valores 1..6 mapeados a clase).
- ``purity``    = *dominancia* = px del patrón dominante / px anotados  ≥ ``min_purity``.
- ``coverage``  = px anotados / px de la ventana                       ≥ ``min_coverage``.
- ``tissue_frac`` ≥ ``min_tissue``  y  ``blur_var`` ≥ ``min_blur_var``.
Los umbrales y el paso admiten valores por clase (``per_class_*``).

El mapeo valor-de-máscara → patrón se lee de ``cfg['mask_label_map']`` y los índices
de clase del modelo de ``cfg['classes']``; ninguno de los dos se fija en el código.
"""
from __future__ import annotations

import os
import zlib
from dataclasses import dataclass, field

import cv2
import numpy as np

__all__ = [
    "TilingParams",
    "load_pair",
    "tissue_mask",
    "integral_image",
    "window_grid",
    "window_sums",
    "class_count_maps",
    "purity_from_counts",
    "laplacian_variance",
    "scan_image",
    "extract_patches",
    "dhash",
    "cap_per_group",
    "cap_waterfill",
]

# ---------------------------------------------------------------------------
# Parámetros
# ---------------------------------------------------------------------------


@dataclass
class TilingParams:
    """Parámetros de tiling derivados de ``cfg['data']`` (ver ``configs/default.yaml``)."""

    classes: list[str]
    label_map: dict[int, str]
    patch_size: int = 256
    native_window: int | None = None
    stride: int = 140
    per_class_stride: dict[str, int] = field(default_factory=dict)
    min_purity: float = 0.90
    per_class_min_purity: dict[str, float] = field(default_factory=dict)
    min_coverage: float = 0.40
    per_class_min_coverage: dict[str, float] = field(default_factory=dict)
    min_tissue: float = 0.60
    per_class_min_tissue: dict[str, float] = field(default_factory=dict)
    min_blur_var: float = 30.0
    source_mpp: float = 0.5
    target_mpp: float = 0.5
    sat_thresh_min: float = 8.0
    sat_thresh_max: float = 25.0

    def __post_init__(self) -> None:
        if self.native_window is None:  # hook de reescalado: identidad si source == target
            self.native_window = int(round(self.patch_size * self.target_mpp / self.source_mpp))

    @classmethod
    def from_config(cls, cfg: dict) -> "TilingParams":
        d = cfg["data"]
        tissue = d.get("tissue", {}) or {}
        return cls(
            classes=list(cfg["classes"]),
            label_map={int(k): str(v) for k, v in cfg["mask_label_map"].items()},
            patch_size=int(d["patch_size"]),
            native_window=int(d["native_window"]) if d.get("native_window") else None,
            stride=int(d["stride"]),
            per_class_stride=dict(d.get("per_class_stride") or {}),
            min_purity=float(d["min_purity"]),
            per_class_min_purity=dict(d.get("per_class_min_purity") or {}),
            min_coverage=float(d.get("min_coverage", 0.0)),
            per_class_min_coverage=dict(d.get("per_class_min_coverage") or {}),
            min_tissue=float(d["min_tissue"]),
            per_class_min_tissue=dict(d.get("per_class_min_tissue") or {}),
            min_blur_var=float(d["min_blur_var"]),
            source_mpp=float(d.get("source_mpp", 0.5)),
            target_mpp=float(d.get("target_mpp", 0.5)),
            sat_thresh_min=float(tissue.get("sat_thresh_min", 8.0)),
            sat_thresh_max=float(tissue.get("sat_thresh_max", 25.0)),
        )

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def lut(self) -> np.ndarray:
        """Tabla valor-de-máscara (0..255) → índice de clase del modelo.

        Los valores sin patrón del modelo (0 = otros/no anotado, desconocidos) se envían
        al índice ``n_classes`` (canal "no anotado"), que nunca domina.
        """
        lut = np.full(256, self.n_classes, dtype=np.uint8)
        for value, name in self.label_map.items():
            if name in self.classes:
                lut[value] = self.classes.index(name)
        return lut

    def _per_class(self, table: dict, default, c: int):
        return table.get(self.classes[c], default)

    def class_stride(self, c: int) -> int:
        return int(self._per_class(self.per_class_stride, self.stride, c))

    def class_min_purity(self, c: int) -> float:
        return float(self._per_class(self.per_class_min_purity, self.min_purity, c))

    def class_min_coverage(self, c: int) -> float:
        return float(self._per_class(self.per_class_min_coverage, self.min_coverage, c))

    def class_min_tissue(self, c: int) -> float:
        return float(self._per_class(self.per_class_min_tissue, self.min_tissue, c))


# ---------------------------------------------------------------------------
# E/S
# ---------------------------------------------------------------------------


def load_pair(image_path: str | os.PathLike, mask_path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray]:
    """Carga imagen RGB uint8 ``(H,W,3)`` y máscara uint8 ``(H,W)`` a resolución nativa.

    Si los tamaños no coinciden: diferencias ≤ 2 px se resuelven recortando ambos al
    tamaño común (artefactos de redondeo); diferencias mayores reescalan la máscara al
    tamaño de la imagen con vecino más próximo. (En ANORAK/10016027 no hay desajustes.)
    """
    from scipy.io import loadmat

    # cv2.imread no admite rutas no ASCII en Windows ("Politécnica", "5º"): se decodifica
    # desde el buffer en memoria.
    img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"No se pudo leer la imagen {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask = np.ascontiguousarray(loadmat(str(mask_path))["mask"]).astype(np.uint8, copy=False)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if img.shape[:2] != mask.shape:
        dh, dw = abs(img.shape[0] - mask.shape[0]), abs(img.shape[1] - mask.shape[1])
        if max(dh, dw) <= 2:
            h, w = min(img.shape[0], mask.shape[0]), min(img.shape[1], mask.shape[1])
            img, mask = img[:h, :w], mask[:h, :w]
        else:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


# ---------------------------------------------------------------------------
# Máscara de tejido
# ---------------------------------------------------------------------------


def tissue_mask(image: np.ndarray, thresh_min: float = 8.0, thresh_max: float = 25.0) -> tuple[np.ndarray, float]:
    """Tejido = saturación HSV > umbral, con umbral = clip(Otsu(S), thresh_min, thresh_max).

    El acotado superior es necesario porque los crops de ANORAK son mayoritariamente
    tejido: Otsu "puro" separaría tejido pálido de tejido intenso (umbral ≈ 50) y
    descartaría tejido válido. El fondo de vidrio/aire tiene S ≲ 15.
    Devuelve ``(mask_bool, umbral_usado)``.
    """
    sat = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 1]
    otsu, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(otsu, thresh_min, thresh_max))
    return sat > thr, thr


# ---------------------------------------------------------------------------
# Summed-area tables
# ---------------------------------------------------------------------------


def integral_image(a: np.ndarray, dtype=np.int32) -> np.ndarray:
    """SAT con borde de ceros: ``S[i, j] = sum(a[:i, :j])``, forma ``(H+1, W+1)``."""
    h, w = a.shape
    s = np.zeros((h + 1, w + 1), dtype=dtype)
    s[1:, 1:] = a
    # cumsum in situ sobre el array contiguo completo (fila/columna 0 son ceros):
    # ~3× más rápido que escribir en la vista no contigua s[1:, 1:].
    np.cumsum(s, axis=0, out=s)
    np.cumsum(s, axis=1, out=s)
    return s


def window_grid(h: int, w: int, window: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Esquinas superiores-izquierdas ``ys, xs`` de la rejilla de ventanas válidas."""
    ys = np.arange(0, h - window + 1, stride, dtype=np.int64) if h >= window else np.zeros(0, np.int64)
    xs = np.arange(0, w - window + 1, stride, dtype=np.int64) if w >= window else np.zeros(0, np.int64)
    return ys, xs


def window_sums(sat: np.ndarray, ys: np.ndarray, xs: np.ndarray, window: int) -> np.ndarray:
    """Suma de cada ventana de la rejilla ``ys × xs`` en O(1): 4 accesos a la SAT.

    Vectorizado (indexado avanzado): devuelve ``(len(ys), len(xs))`` sin bucles Python.
    """
    y0, x0 = ys[:, None], xs[None, :]
    y1, x1 = y0 + window, x0 + window
    return sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]


def class_count_maps(label_mask: np.ndarray, n_values: int, ys, xs, window: int) -> np.ndarray:
    """Recuento de píxeles por valor (0..n_values-1) en cada ventana → ``(ny, nx, n_values)`` int32.

    Una SAT por canal *one-hot*, construida y liberada de una en una (memoria
    ~4·H·W bytes en lugar de ``4·H·W·V``).
    """
    out = np.empty((len(ys), len(xs), n_values), dtype=np.int32)
    for v in range(n_values):
        out[..., v] = window_sums(integral_image(label_mask == v, np.int32), ys, xs, window)
    return out


def laplacian_variance(gray_window: np.ndarray) -> float:
    """Varianza del Laplaciano (``ksize=1``, bordes reflejados) de una ventana en gris."""
    return float(cv2.Laplacian(gray_window, cv2.CV_64F).var())


def purity_from_counts(counts: np.ndarray, n_classes: int, window: int):
    """De ``counts[..., 0..K]`` (canal K = no anotado) a ``(label, dominancia, cobertura)``."""
    ann = counts[..., :n_classes].sum(axis=-1)
    label = np.argmax(counts[..., :n_classes], axis=-1)
    dom_cnt = np.take_along_axis(counts, label[..., None], axis=-1)[..., 0]
    dominance = np.divide(dom_cnt, ann, out=np.zeros(ann.shape, np.float64), where=ann > 0)
    coverage = ann / float(window * window)
    return label, dominance, coverage


# ---------------------------------------------------------------------------
# Escaneo de una imagen
# ---------------------------------------------------------------------------

_FIELDS = {"x": np.int32, "y": np.int32, "label": np.int16, "purity": np.float32,
           "coverage": np.float32, "tissue_frac": np.float32, "blur_var": np.float32}
_FLAGS = ("ok_purity", "ok_coverage", "ok_tissue", "ok_blur")


def _empty_scan(return_all: bool) -> dict:
    out = {k: np.zeros(0, t) for k, t in _FIELDS.items()}
    if return_all:
        out.update({k: np.zeros(0, bool) for k in _FLAGS})
    out["n_windows"] = 0
    return out


def scan_image(image: np.ndarray, mask: np.ndarray, params: TilingParams, return_all: bool = False) -> dict:
    """Evalúa todas las ventanas nativas candidatas de una imagen y devuelve las aceptadas.

    Se evalúa una rejilla por cada paso distinto de ``per_class_stride``; una ventana de la
    rejilla de paso ``s`` sólo se considera si su clase dominante tiene paso ``s`` (así no
    hay duplicados entre clases). Devuelve un dict de arrays 1-D ``x, y`` (px nativos),
    ``label, purity, coverage, tissue_frac, blur_var`` + ``n_windows`` evaluadas.
    Con ``return_all=True`` incluye las ventanas rechazadas y los flags de cada criterio.
    """
    Wn, K = params.native_window, params.n_classes
    h, w = mask.shape
    stride_c = np.array([params.class_stride(c) for c in range(K)])
    min_pur = np.array([params.class_min_purity(c) for c in range(K)])
    min_cov = np.array([params.class_min_coverage(c) for c in range(K)])
    min_tis = np.array([params.class_min_tissue(c) for c in range(K)])
    n = float(Wn * Wn)

    grids = {}
    for s in sorted(set(stride_c.tolist())):
        ys, xs = window_grid(h, w, Wn, s)
        if len(ys) and len(xs):
            grids[s] = (ys, xs)
    if not grids:
        return _empty_scan(return_all)

    # Recuentos por clase: una SAT por canal one-hot, liberada tras evaluar todas las rejillas.
    lab = params.lut()[mask]
    counts = {s: np.empty((len(ys), len(xs), K + 1), np.int32) for s, (ys, xs) in grids.items()}
    for v in range(K + 1):
        sat = integral_image(lab == v, np.int32)
        for s, (ys, xs) in grids.items():
            counts[s][..., v] = window_sums(sat, ys, xs, Wn)
    del sat, lab

    tissue, _ = tissue_mask(image, params.sat_thresh_min, params.sat_thresh_max)
    tissue_sat = integral_image(tissue, np.int32)
    del tissue
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    parts, n_windows = [], 0
    for s, (ys, xs) in grids.items():
        n_windows += len(ys) * len(xs)
        label, purity, coverage = purity_from_counts(counts[s], K, Wn)
        tfrac = window_sums(tissue_sat, ys, xs, Wn) / n

        on_grid = (stride_c[label] == s) & (coverage > 0)
        flags = {
            "ok_purity": purity >= min_pur[label],
            "ok_coverage": coverage >= min_cov[label],
            "ok_tissue": tfrac >= min_tis[label],
        }
        pre = on_grid if return_all else on_grid & np.logical_and.reduce(list(flags.values()))
        iy, ix = np.nonzero(pre)
        bvar = np.array([laplacian_variance(gray[y:y + Wn, x:x + Wn]) for y, x in zip(ys[iy], xs[ix])])
        ok_blur = bvar >= params.min_blur_var
        if not return_all:
            iy, ix, bvar, ok_blur = iy[ok_blur], ix[ok_blur], bvar[ok_blur], ok_blur[ok_blur]
        part = {"x": xs[ix], "y": ys[iy], "label": label[iy, ix], "purity": purity[iy, ix],
                "coverage": coverage[iy, ix], "tissue_frac": tfrac[iy, ix], "blur_var": bvar}
        part = {k: np.asarray(v).astype(_FIELDS[k]) for k, v in part.items()}
        if return_all:
            part.update({k: f[iy, ix] for k, f in flags.items()})
            part["ok_blur"] = ok_blur
        parts.append(part)

    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((out["x"], out["y"], out["label"]))  # orden determinista: clase, y, x
    out = {k: v[order] for k, v in out.items()}
    out["n_windows"] = n_windows
    return out


# ---------------------------------------------------------------------------
# Recorte, reescalado y hash perceptual
# ---------------------------------------------------------------------------


def extract_patches(image: np.ndarray, xs, ys, window: int, out_size: int) -> np.ndarray:
    """Recorta ventanas nativas ``window×window`` y las lleva a ``out_size`` → ``(N, S, S, 3)`` uint8.

    ``INTER_AREA`` al reducir (antialiasing), ``INTER_CUBIC`` al ampliar, copia si son iguales.
    """
    out = np.empty((len(xs), out_size, out_size, image.shape[2]), dtype=np.uint8)
    interp = cv2.INTER_AREA if window > out_size else cv2.INTER_CUBIC
    for i, (x, y) in enumerate(zip(xs, ys)):
        crop = image[y:y + window, x:x + window]
        out[i] = crop if window == out_size else cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return out


def dhash(image: np.ndarray, size: int = 16) -> np.ndarray:
    """*Difference hash* de ``size²`` bits (gris, ``INTER_AREA`` a (size+1)×size), empaquetado en uint8.

    Robusto a recompresión JPEG/PNG, pequeños cambios de color y reescalado; la distancia
    de Hamming entre imágenes no relacionadas ronda ``size²/2``.
    """
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    small = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.packbits((small[:, 1:] > small[:, :-1]).ravel())


# ---------------------------------------------------------------------------
# Límites de parches
# ---------------------------------------------------------------------------


def _rng_for(seed: int, key: str) -> np.random.Generator:
    """Generador estable por grupo: independiente del orden y del resto de grupos."""
    return np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])


def cap_per_group(group_keys: np.ndarray, cap: int | None, seed: int) -> np.ndarray:
    """Máscara booleana que conserva como máximo ``cap`` elementos por grupo (submuestreo sembrado)."""
    keys = np.asarray(group_keys).astype(str)
    keep = np.ones(len(keys), dtype=bool)
    if not cap or cap <= 0:
        return keep
    uniq, inv = np.unique(keys, return_inverse=True)
    for g, key in enumerate(uniq):
        idx = np.flatnonzero(inv == g)
        if len(idx) > cap:
            chosen = _rng_for(seed, key).choice(len(idx), size=cap, replace=False)
            keep[np.delete(idx, chosen)] = False
    return keep


def cap_waterfill(group_keys: np.ndarray, total: int | None, seed: int, tag: str = "") -> np.ndarray:
    """Conserva ``total`` elementos repartidos entre grupos por *water-filling*.

    Se busca la mayor cuota ``q`` tal que ``Σ_g min(n_g, q) ≤ total``; cada grupo conserva
    ``min(n_g, q)`` (submuestreo sembrado) y el sobrante se reparte en +1 a los grupos
    mayores (orden aleatorio sembrado). Así se recortan los casos grandes y se mantienen
    todos los casos pequeños (máxima diversidad de casos).
    """
    keys = np.asarray(group_keys).astype(str)
    keep = np.ones(len(keys), dtype=bool)
    if not total or total <= 0 or len(keys) <= total:
        return keep
    uniq, inv, sizes = np.unique(keys, return_inverse=True, return_counts=True)
    lo, hi = 0, int(sizes.max())
    while lo < hi:  # búsqueda binaria de la cuota
        mid = (lo + hi + 1) // 2
        if np.minimum(sizes, mid).sum() <= total:
            lo = mid
        else:
            hi = mid - 1
    quota = np.minimum(sizes, lo)
    extra = total - int(quota.sum())
    if extra > 0:
        big = np.flatnonzero(sizes > lo)
        big = big[_rng_for(seed, "waterfill" + tag).permutation(len(big))][:extra]
        quota[big] += 1
    for g, key in enumerate(uniq):
        idx = np.flatnonzero(inv == g)
        if quota[g] < len(idx):
            chosen = _rng_for(seed, key + tag).choice(len(idx), size=int(quota[g]), replace=False)
            keep[np.delete(idx, chosen)] = False
    return keep
