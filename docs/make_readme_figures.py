"""README figures (EN + ES). Reads only results/*.json and synthetic samples; recomputes nothing.

The English figures are produced by the SAME plotting functions used for the paper
(report/make_stage4_figs.py, report/make_gallery_fig.py, bench/plot_benches.py, bench/bench_tiling.py);
a thin layer translates every text artist to English right before saving, so numbers and layout are
identical to the paper figures. The Spanish README uses report/figures/ directly.

    python docs/make_readme_figures.py --samples <dir with {model}/{class}/0000.png> --work <luad_work>

--samples needs ldm, flow_v2, dit_v2, gan_v2 (first images per class, no manual selection);
--work needs ckpt/flow_v2_slide_f{10,25,50}/early_stop.json (training logs of the early-stopping runs).
Only matplotlib, numpy and Pillow are required: torch is stubbed because the plot functions never use it.
"""
from __future__ import annotations

import argparse
import functools
import importlib
import json
import re
import sys
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
CLASSES = ["lepidic", "acinar", "papillary", "micropapillary", "solid", "cribriform"]
CLASS_LBL = {"en": ["Lepidic", "Acinar", "Papillary", "Micropapillary", "Solid", "Cribriform"],
             "es": ["Lepídico", "Acinar", "Papilar", "Micropapilar", "Sólido", "Cribiforme"]}

# Ordered (regex, replacement) pairs: longest / most specific first.
ES_EN = [
    # --- Stage 4: calibration
    (r"FID intra no agrupado / agrupado", "intra-class FID, ungrouped / grouped"),
    (r"\(a\) Suelo real-vs-real sin agrupar: optimismo", "(a) Ungrouped real-vs-real floor: optimism"),
    (r"\(b\) Fuga entre splits: suelo val→test a n=200", "(b) Split leakage: val→test floor at n=200"),
    (r"suelo agrupado \(= 1\)", "grouped floor (= 1)"),
    (r"split con fuga", "leaky split"),
    (r"split por lámina", "slide-level split"),
    (r"FID: con fuga / por lámina", "FID: leaky / slide-level"),
    (r"recall: con fuga / por lámina", "recall: leaky / slide-level"),
    (r"cociente \(escala log\)", "ratio (log scale)"),
    # --- Stage 4: autoguidance vs data
    (r"\(i\) mejor sin autoguía", "(i) best without autoguidance"),
    (r"\(ii\) mejor con autoguía", "(ii) best with autoguidance"),
    (r"suelo real val→test \(n=200\)", "real val→test floor (n=200)"),
    (r"fracción real de parches de train \(escala log\)", "actual fraction of training patches (log scale)"),
    (r"FID intra Inception en test \(5 of\.\)", "Inception intra-class FID, test (5 official)"),
    (r"\(a\) Test, 3 semillas × 200/clase \(media ± sd\)", "(a) Test, 3 seeds × 200/class (mean ± sd)"),
    (r"\(b\) Beneficio de la autoguía frente a los datos", "(b) Autoguidance benefit vs. training data"),
    (r"\(n = 4 medias\)", "(n = 4 means)"),
    # --- Stage 4: early stopping
    (r"minutos de entrenamiento \(evaluación excluida\)", "training minutes (evaluation excluded)"),
    (r"FID intra Inception en val \(5 of\.\)", "Inception intra-class FID, val (5 official)"),
    (r"\(a\) Puntuación de la parada temprana", "(a) Early-stopping score"),
    (r"guarda de memorización \(0\.10\)", "memorization guard (0.10)"),
    (r"fracción con DCR < p5\(val→train\)", "fraction with DCR < p5(val→train)"),
    (r"\(b\) Memorización frente al subconjunto \(×8 D4\)", "(b) Memorization vs. training subset (×8 D4)"),
    (r"Círculo = evaluación elegida \(mejor admisible\)\. La primera evaluación sin mejora inicia la paciencia; "
     r"tras 3 se adelanta el enfriamiento WSD\.",
     "Circle = selected evaluation (best admissible). The first evaluation without improvement starts the "
     "patience counter; after 3, the WSD cooldown is brought forward."),
    # --- Stage 4: downstream forest plot
    (r"Δ macro-F1 \(5 clases oficiales\) frente al baseline real de la misma fracción; IC95 bootstrap agrupado "
     r"por lámina",
     "Δ macro-F1 (5 official classes) vs. the real-only baseline at the same fraction; 95% CI, slide-grouped "
     "bootstrap"),
    (r"oráculo \(generador entrenado con 100 %\)", "oracle (generator trained on 100 %)"),
    (r"generador del MISMO subconjunto", "generator trained on the SAME subset"),
    (r"oráculo gen\. 100 %", "oracle gen. 100 %"),
    (r"solo sintéticos \(1×\)", "synthetic only (1×)"),
    (r"solo sintéticos", "synthetic only"),
    (r"rebalanceo", "rebalancing"),
    (r"% real  \(baseline", "% real data  (baseline"),
    # --- GPU benchmarks
    (r"NFE \(evaluaciones de la red por muestra; CFG ×2 forwards\)",
     "NFE (network evaluations per sample; CFG = 2 forwards)"),
    (r"img/s \(latente \+ decode VAE → uint8\)", "img/s (latent + VAE decode → uint8)"),
    (r"Muestreo: velocidad vs nº de evaluaciones", "Sampling: speed vs. number of evaluations"),
    (r"\(1 paso,", "(1 step,"),
    (r"img/s \(solo red; GAN: 1 forward\)", "img/s (network only; GAN: 1 forward)"),
    (r"Precisión y CUDA graphs vs batch", "Precision and CUDA graphs vs. batch"),
    (r"img/s \(paso completo\)", "img/s (full step)"),
    (r"Paso de entrenamiento: optimizaciones acumuladas \(speedup vs fp32 puro · VRAM pico\)",
     "Training step: cumulative optimizations (speed-up vs. plain fp32 · peak VRAM)"),
    # --- CPU tiling benchmark
    (r"Tiempo para las (\d+) máscaras \(s, escala log\)", r"Time for all \1 masks (s, log scale)"),
    (r"Pureza por ventana (\S+) px, paso (\d+) \(([\d,]+) ventanas\): tiempo y speedup vs Python puro",
     r"Window purity \1 px, stride \2 (\3 windows): time and speed-up vs. pure Python"),
    (r"GPU \(torch, con transferencias\)", "GPU (torch, incl. transfers)"),
    (r"\* extrapolado desde un subconjunto \(tiempo por ventana × nº de ventanas\)",
     "* extrapolated from a subset (time per window × number of windows)"),
    (r"Ventanas por imagen 2000×2000 \(paso s decreciente →\)", "Windows per 2000×2000 image (decreasing stride s →)"),
    (r"ms por imagen", "ms per image"),
    (r"Coste vs densidad de ventanas \((\d+) imágenes\)", r"Cost vs. window density (\1 images)"),
    (r"Pool de procesos \(pipeline completo\)", "Process pool (full pipeline)"),
    (r"Numba prange — bandas", "Numba prange — bands"),
    (r"Numba prange — SAT completa", "Numba prange — full SAT"),
    (r"Nº de procesos / hilos", "Number of processes / threads"),
    (r"Escalado fuerte", "Strong scaling"),
    (r"Eficiencia  S\(p\) / p", "Efficiency  S(p) / p"),
    (r"Eficiencia paralela", "Parallel efficiency"),
    (r"(\d+) núcleos físicos", r"\1 physical cores"),
    # --- gallery
    *[(rf"^{es}$", en) for es, en in zip(CLASS_LBL["es"], CLASS_LBL["en"])],
]
_RULES = [(re.compile(p), r) for p, r in ES_EN]


def tr(s: str) -> str:
    for pat, rep in _RULES:
        s = pat.sub(rep, s)
    return s


def _translate_figure(fig: Figure) -> None:
    for ax in fig.axes:  # fixed tick labels are re-generated at draw time from the formatter
        for axis in (ax.xaxis, ax.yaxis):
            for fmt in (axis.get_major_formatter(), axis.get_minor_formatter()):
                if isinstance(fmt, mticker.FixedFormatter):
                    fmt.seq = [tr(str(x)) for x in fmt.seq]
                # set_ticks(..., labels) in matplotlib >= 3.5: FuncFormatter(partial(_format_with_dict, {tick: label}))
                f = getattr(fmt, "func", None)
                if isinstance(f, functools.partial) and f.args and isinstance(f.args[0], dict):
                    for key, val in f.args[0].items():
                        f.args[0][key] = tr(str(val))
    for t in fig.findobj(Text):
        txt = t.get_text()
        if txt:
            t.set_text(tr(txt))


_orig_savefig = Figure.savefig


def _savefig_en(self, fname, *a, **k):
    self.canvas.draw()  # materialize tick labels before translating
    _translate_figure(self)
    out = ASSETS / "en" / Path(fname).name
    out.parent.mkdir(parents=True, exist_ok=True)
    print("  ->", out.relative_to(ROOT))
    ret = _orig_savefig(self, out, *a, **k)
    left = {t.get_text() for t in self.findobj(Text) if _SPANISH.search(t.get_text())}
    if left:
        print("     WARNING untranslated:", sorted(left))
    return ret


_SPANISH = re.compile(r"[áéíóúñ¿]|\b(de|del|por|con|sin|solo|frente|paso|suelo|lámina|muestreo|semillas)\b", re.I)


def make_hero(samples: Path, lang: str, rows: int = 4) -> None:
    """Banner: columns = growth patterns, rows = the first `rows` samples of FM-UNet v2 (no selection)."""
    fig, axes = plt.subplots(rows, len(CLASSES), figsize=(len(CLASSES) * 1.6, rows * 1.6 + 0.3))
    for c, cls in enumerate(CLASSES):
        for r in range(rows):
            ax = axes[r, c]
            ax.imshow(Image.open(samples / "flow_v2" / cls / f"{r:04d}.png").convert("RGB"))
            ax.set_axis_off()
        axes[0, c].set_title(CLASS_LBL[lang][c], fontsize=11, pad=5, fontfamily="DejaVu Sans")
    plt.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.005, wspace=0.025, hspace=0.025)
    out = ASSETS / f"hero_{lang}.jpg"
    _orig_savefig(fig, out, dpi=170, pil_kwargs={"quality": 87, "optimize": True})
    plt.close(fig)
    print("  ->", out.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)

    print("hero banners")
    for lang in ("en", "es"):
        make_hero(a.samples, lang)

    sys.modules.setdefault("torch", mock.MagicMock())  # bench modules import torch at module level
    for p in (ROOT / "report", ROOT / "bench", ROOT / "src"):
        sys.path.insert(0, str(p))
    Figure.savefig = _savefig_en
    try:
        print("stage-4 figures (EN)")
        s4 = importlib.import_module("make_stage4_figs")
        s4.W = a.work
        s4.fig_calibration()
        s4.fig_ag_fraction()
        s4.fig_early_stop()
        s4.fig_forest()

        print("gallery (EN)")
        gal = importlib.import_module("make_gallery_fig")
        gal.CLASS_ES = CLASS_LBL["en"]
        sys.argv = ["make_gallery_fig", "--samples", str(a.samples), "--out", "gallery_models.jpg"]
        gal.main()

        print("benchmarks (EN)")
        pb = importlib.import_module("plot_benches")
        load = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8"))  # noqa: E731
        pb.plot_sampling(load("bench_sampling.json"), Path("bench_sampling_speed.png"))
        pb.plot_train(load("bench_train_step.json"), Path("bench_train_opt.png"))
        bt = importlib.import_module("bench_tiling")
        res = load("bench_tiling.json")
        bt.plot_speedup(res, Path("bench_tiling_speedup.png"))
        bt.plot_scaling(res, Path("bench_tiling_scaling.png"))
    finally:
        Figure.savefig = _orig_savefig


if __name__ == "__main__":
    main()
