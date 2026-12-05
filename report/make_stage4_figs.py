"""Figuras de la Etapa 4 (solo lee results/; no recalcula nada).

    python report/make_stage4_figs.py
Salida en report/figures/: s4_calibration.png, s4_ag_fraction.png, s4_early_stop.png, s4_l3_forest.png
Paleta categórica validada (dataviz: validate_palette.js, modo claro): azul, naranja, aqua, amarillo.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, SL = ROOT / "results", ROOT / "results" / "slide"
OUT = ROOT / "report" / "figures"
W = Path("C:/Users/niaib/luad_work")
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 7, "savefig.dpi": 300,
})
SPACES = ["inception", "dinov2", "phikon", "clip", "hoptimus0"]
SP_LBL = {"inception": "Inception", "dinov2": "DINOv2-L", "phikon": "Phikon", "clip": "CLIP", "hoptimus0": "H-opt.-0"}
FTICKS = ([0.096, 0.225, 0.485, 1.0], ["9.6 %", "22.5 %", "48.5 %", "100 %"])  # ascendente: FixedLocator ordena


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fig_calibration():
    """(a) suelo no agrupado / suelo val→test por espacio y split; (b) inflado por la fuga a n=200."""
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    x = np.arange(len(SPACES))
    for k, (path, lbl, col) in enumerate(((RES / "calibration.json", "split con fuga", C1),
                                          (SL / "calibration.json", "split por lámina", C2))):
        c = load(path)
        v = [c["spaces"][s]["floor_grouping"]["paired"]["testA_vs_testB_ungrouped_minus_val"]["mean_official"]
             ["fid"]["ratio_mean"] for s in SPACES]
        b = ax[0].bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=lbl, edgecolor="white", linewidth=1)
        ax[0].bar_label(b, fmt="%.2f", fontsize=6, color=INK, padding=1)
    ax[0].axhline(1, color=INK2, lw=0.8, ls="--")
    ax[0].text(-0.45, 1.02, "suelo agrupado (= 1)", ha="left", va="bottom", fontsize=6.5, color=INK2)
    ax[0].set_xticks(x, [SP_LBL[s] for s in SPACES])
    ax[0].set_ylim(0, 1.32)
    ax[0].set_ylabel("FID intra no agrupado / agrupado")
    ax[0].set_title("(a) Suelo real-vs-real sin agrupar: optimismo")
    ax[0].legend(loc="upper right", ncol=2)
    d = load(SL / "calibration_1f.json")["by_n"]["200"]
    v = [(d[s].get("fid") or d[s].get("cmmd"))["ratio_leaky_over_slide"] for s in SPACES]
    rl = [d[s]["recall"]["leaky"] for s in SPACES]
    rs = [d[s]["recall"]["slide"] for s in SPACES]
    b = ax[1].bar(x - 0.2, v, 0.36, color=C1, label="FID: con fuga / por lámina", edgecolor="white")
    ax[1].bar_label(b, fmt="%.2f", fontsize=6, color=INK, padding=1)
    b2 = ax[1].bar(x + 0.2, np.array(rl) / np.array(rs), 0.36, color=C3, label="recall: con fuga / por lámina",
                   edgecolor="white")
    ax[1].bar_label(b2, fmt="%.1f", fontsize=6, color=INK, padding=1)
    ax[1].axhline(1, color=INK2, lw=0.8, ls="--")
    ax[1].set_xticks(x, [SP_LBL[s] for s in SPACES])
    ax[1].set_yscale("log")
    ax[1].set_ylim(0.5, 6)
    ax[1].set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax[1].yaxis.set_minor_formatter(mticker.NullFormatter())
    ax[1].set_ylabel("cociente (escala log)")
    ax[1].set_title("(b) Fuga entre splits: suelo val→test a n=200")
    ax[1].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "s4_calibration.png")
    plt.close(fig)


FR = {"flow_v2_slide": 1.0, "flow_v2_slide_f50": 0.485, "flow_v2_slide_f25": 0.225, "flow_v2_slide_f10": 0.096}


def fig_ag_fraction():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    f = np.array(list(FR.values()))
    S = {m: load(SL / f"ag_ablation_{m}.json")["summary"] for m in FR}
    for k, lbl, col, mk in (("i", "(i) mejor sin autoguía", C2, "s"), ("ii", "(ii) mejor con autoguía", C1, "o")):
        mu = [S[m][f"inception_fid_intra_official_{k}"]["mean"] for m in FR]
        sd = [S[m][f"inception_fid_intra_official_{k}"]["sd"] for m in FR]
        ax[0].errorbar(f, mu, yerr=sd, color=col, marker=mk, ms=4.5, lw=1.6, capsize=2, label=lbl)
    floor = 89.3  # results/slide/calibration.json, suelo Inception n=200 (val→test, media de 200 réplicas)
    ax[0].axhline(floor, color=INK2, lw=0.8, ls="--")
    ax[0].text(0.1, floor + 1, "suelo real val→test (n=200)", fontsize=6.5, color=INK2, va="bottom")
    ax[0].set_xscale("log")
    ax[0].set_xticks(*FTICKS)
    ax[0].minorticks_off()
    ax[0].set_xlabel("fracción real de parches de train (escala log)")
    ax[0].set_ylabel("FID intra Inception en test (5 of.)")
    ax[0].set_title("(a) Test, 3 semillas × 200/clase (media ± sd)")
    ax[0].legend(loc="upper right")
    reg = load(SL / "ag_regression_logf.json")
    for m, fr in FR.items():
        ps = S[m]["delta_ag"]["per_seed"]
        ax[1].scatter([fr] * len(ps), ps, s=14, color=C1, alpha=0.55, linewidths=0, zorder=3)
        ax[1].scatter([fr], [np.mean(ps)], s=34, color=C1, edgecolors="white", linewidths=1, zorder=4)
        ax[1].annotate(f"{np.mean(ps):+.3f}", (fr, np.mean(ps)), textcoords="offset points", xytext=(6, 2),
                       fontsize=6.5, color=INK)
    a, b = reg["pooled_seeds"]["intercept"], reg["pooled_seeds"]["slope_per_log_f"]
    xs = np.geomspace(0.09, 1.05, 50)
    ax[1].plot(xs, a + b * np.log(xs), color=INK2, lw=1, ls="-")
    mo = reg["means_only"]
    ax[1].text(0.098, 0.012, f"Δ_AG = {a:.3f} − {abs(b):.3f}·ln f\nR² = {mo['r2']:.2f}, p = {mo['p_two_sided']:.3f} "
               "(n = 4 medias)", fontsize=6.5, color=INK, va="bottom")
    ax[1].set_xscale("log")
    ax[1].set_xticks(*FTICKS)
    ax[1].minorticks_off()
    ax[1].set_ylim(0, 0.23)
    ax[1].set_xlabel("fracción real de parches de train (escala log)")
    ax[1].set_ylabel("Δ_AG = 1 − FID(ii)/FID(i)")
    ax[1].set_title("(b) Beneficio de la autoguía frente a los datos")
    fig.tight_layout()
    fig.savefig(OUT / "s4_ag_fraction.png")
    plt.close(fig)


def fig_early_stop():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    cols = {10: C2, 25: C4, 50: C1}
    for f, col in cols.items():
        d = load(W / f"ckpt/flow_v2_slide_f{f}/early_stop.json")
        h = [r for r in d["history"]]
        t = [r["train_minutes"] for r in h]
        best = d["best"]["step"] if isinstance(d.get("best"), dict) else None
        ax[0].plot(t, [r["fid_intra_official"] for r in h], color=col, lw=1.6, marker="o", ms=3, label=f"f{f}")
        ax[1].plot(t, [r["frac_below_p5"] for r in h], color=col, lw=1.6, marker="o", ms=3, label=f"f{f}")
        for r in h:
            if r["step"] == best:
                for a_, key in ((ax[0], "fid_intra_official"), (ax[1], "frac_below_p5")):
                    a_.scatter([r["train_minutes"]], [r[key]], s=70, facecolors="none", edgecolors=col, lw=1.4,
                               zorder=5)
        ax[0].annotate(f"f{f}", (t[-1], h[-1]["fid_intra_official"]), textcoords="offset points", xytext=(4, 0),
                       fontsize=7, color=INK, va="center")
        ax[1].annotate(f"f{f}", (t[-1], h[-1]["frac_below_p5"]), textcoords="offset points", xytext=(4, 0),
                       fontsize=7, color=INK, va="center")
    ax[0].set_ylim(95, 210)
    ax[0].set_xlabel("minutos de entrenamiento (evaluación excluida)")
    ax[0].set_ylabel("FID intra Inception en val (5 of.)")
    ax[0].set_title("(a) Puntuación de la parada temprana")
    ax[1].axhline(0.10, color=INK2, lw=0.8, ls="--")
    ax[1].text(163, 0.097, "guarda de memorización (0.10)", fontsize=6.5, color=INK2, va="top", ha="right")
    ax[1].set_xlabel("minutos de entrenamiento (evaluación excluida)")
    ax[1].set_ylabel("fracción con DCR < p5(val→train)")
    ax[1].set_title("(b) Memorización frente al subconjunto (×8 D4)")
    for a_ in ax:
        a_.set_xlim(0, 165)
        a_.legend(loc="upper right" if a_ is ax[0] else "upper left")
    fig.text(0.5, -0.01, "Círculo = evaluación elegida (mejor admisible). La primera evaluación sin mejora "
             "inicia la paciencia; tras 3 se adelanta el enfriamiento WSD.", ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "s4_early_stop.png", bbox_inches="tight")
    plt.close(fig)


def fig_forest():
    rows = []
    lab = {"flow_v2_slide_s5_r0.5": "gen. 100 %, 0.5×", "flow_v2_slide_s5_r1": "gen. 100 %, 1×",
           "flow_v2_slide_s5_r2": "gen. 100 %, 2×", "flow_v2_slide_s5": "gen. 100 %, rebalanceo",
           "flow_v2_slide_s5_r1_synonly": "solo sintéticos (1×)"}
    for f in (10, 25, 50):
        lab[f"flow_v2_slide_f{f}_f{f}_s5"] = f"gen. f{f}, rebalanceo"
        lab[f"flow_v2_slide_f{f}_f{f}_s5_r1"] = f"gen. f{f}, 1×"
        lab[f"flow_v2_slide_f{f}_s5_r1"] = "oráculo gen. 100 %, 1×"
    for tag, ttl in (("f10", "9.6 % real"), ("f25", "22.5 % real"), ("f50", "48.5 % real"), ("f100", "100 % real")):
        d = load(SL / f"bootstrap_l3_{tag}.json")
        rows.append(("hdr", f"{ttl}  (baseline macro-F1 {d['baseline_macro_f1']:.3f})", None, None, None))
        for k, a in d["arms"].items():
            kind = "oracle" if "oráculo" in lab[k] else ("syn" if "solo" in lab[k] else "own")
            rows.append((kind, lab[k], a["delta_macro_f1"], a["delta_macro_f1_ci"], a["p_macro_f1_holm"]))
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    y = 0
    yt, yl = [], []
    for kind, name, dm, ci, p in rows:
        if kind == "hdr":
            y -= 0.4
            ax.text(-0.075, y, name, fontsize=7.5, fontweight="bold", color=INK, va="center")
            y -= 1
            continue
        col = {"oracle": C1, "own": C2, "syn": C3}[kind]
        mk = {"oracle": "D", "own": "o", "syn": "s"}[kind]
        ax.plot(ci, [y, y], color=col, lw=2, solid_capstyle="round")
        ax.scatter([dm], [y], color=col, marker=mk, s=30, zorder=3, edgecolors="white", linewidths=0.8)
        ax.text(0.345, y, f"{dm:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  p_Holm {p:.3f}", fontsize=6.5, color=INK,
                va="center")
        yt.append(y)
        yl.append(name)
        y -= 1
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yt, yl)
    ax.set_xlim(-0.08, 0.34)
    ax.set_ylim(y + 0.3, 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ macro-F1 (5 clases oficiales) frente al baseline real de la misma fracción; IC95 bootstrap "
                  "agrupado por lámina")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=C2, marker="o", lw=2, label="generador del MISMO subconjunto"),
                       Line2D([], [], color=C1, marker="D", lw=2, label="oráculo (generador entrenado con 100 %)"),
                       Line2D([], [], color=C3, marker="s", lw=2, label="solo sintéticos")],
              loc="lower right", bbox_to_anchor=(1.0, 0.0))
    fig.subplots_adjust(left=0.22, right=0.72, top=0.98, bottom=0.1)
    fig.savefig(OUT / "s4_l3_forest.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_calibration()
    fig_ag_fraction()
    fig_early_stop()
    fig_forest()
    print("ok:", sorted(p.name for p in OUT.glob("s4_*.png")))
