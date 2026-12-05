"""Figuras y tabla resumen de los benchmarks GPU (lee JSON; no ejecuta nada en GPU).

Entradas: results/bench_sampling.json, results/bench_train_step.json (+ *_profile.json).
Salidas:
  report/figures/bench_sampling_speed.png  (a) img/s vs NFE por modelo/solver (latente+decode),
                                           (b) img/s vs batch: bf16 / fp32(TF32) / CUDA graphs.
  report/figures/bench_train_opt.png       escalera de optimizaciones del paso de entrenamiento.
  results/bench_gpu_summary.md             tablas listas para el informe (solo números medidos).

  python -I bench/plot_benches.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_common import C1, C2, C3, C4, INK, INK2, MODEL_COLORS, style_ax  # noqa: E402

SOLVER_STYLE = {"euler": ("o", "-"), "heun": ("s", "--"), "dpm++": ("D", "-"), "ddim": ("^", ":"),
                "ddpm": ("v", ":")}
MODEL_LABEL = {"ldm": "LDM-DDPM (UNet)", "flow": "FM-UNet", "dit": "DiT-S/2 (FM)", "gan": "Projected GAN"}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ok(r):
    return not r.get("oom") and not r.get("error") and not r.get("failed")


# ============================================================================= figuras
def plot_sampling(S: dict, out_png: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    sweep = [r for r in S.get("sweep", []) if ok(r)]
    key = "img_per_s_total" if all("img_per_s_total" in r for r in sweep) else "img_per_s_latent_only"
    for kind in ("ldm", "flow", "dit"):
        for solver in SOLVER_STYLE:
            rs = sorted([r for r in sweep if r["model"] == kind and r["solver"] == solver],
                        key=lambda r: r["nfe"])
            if not rs:
                continue
            mk, ls = SOLVER_STYLE[solver]
            ax.plot([r["nfe"] for r in rs], [r[key] for r in rs], color=MODEL_COLORS[kind], marker=mk,
                    ls=ls, lw=1.8, ms=5, label=f"{MODEL_LABEL[kind]} · {solver}")
    gan = [r for r in S.get("gan", []) if ok(r) and r["dtype"] == "bf16" and r["mode"] == "eager"]
    if gan:
        best = max(gan, key=lambda r: r["img_per_s_total"])
        ax.scatter([1], [best["img_per_s_total"]], color=MODEL_COLORS["gan"], marker="*", s=160, zorder=5,
                   label=f"{MODEL_LABEL['gan']} (1 paso, B={best['batch']})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("NFE (evaluaciones de la red por muestra; CFG ×2 forwards)", color=INK)
    ax.set_ylabel("img/s (latente + decode VAE → uint8)" if key == "img_per_s_total" else "img/s (latente)",
                  color=INK)
    p = S.get("protocol", {})
    ax.set_title(f"Muestreo: velocidad vs nº de evaluaciones (bf16, B={p.get('batch_sweep')}, "
                 f"CFG {p.get('cfg')})", fontsize=9.5, color=INK, loc="left")
    style_ax(ax)
    ax.legend(fontsize=6.8, frameon=False, ncol=2, loc="lower left")

    abl = [r for r in S.get("ablation", []) if ok(r) and r["cfg"] == p.get("cfg")]
    variants = [("bf16", "eager", "-", "bf16"), ("fp32", "eager", ":", "fp32 (TF32)"),
                ("bf16", "cudagraph", "--", "bf16 + CUDA graphs"), ("bf16", "compile", "-.", "bf16 + compile")]
    for kind in ("ldm", "flow", "dit"):
        for dt, mode, ls, lab in variants:
            rs = sorted([r for r in abl if r["model"] == kind and r["dtype"] == dt and r["mode"] == mode],
                        key=lambda r: r["batch"])
            if rs:
                bx.plot([r["batch"] for r in rs], [r["img_per_s_latent_only"] for r in rs],
                        color=MODEL_COLORS[kind], ls=ls, marker="o", ms=4, lw=1.6,
                        label=f"{kind} · {lab}")
    for dt, mode, ls, lab in variants[:3]:
        rs = sorted([r for r in S.get("gan", []) if ok(r) and r["dtype"] == dt and r["mode"] == mode],
                    key=lambda r: r["batch"])
        if rs:
            bx.plot([r["batch"] for r in rs], [r["img_per_s_gpu"] for r in rs], color=MODEL_COLORS["gan"],
                    ls=ls, marker="*", ms=6, lw=1.6, label=f"gan · {lab}")
    bx.set_xscale("log", base=2)
    bx.set_yscale("log")
    bx.set_xlabel("batch", color=INK)
    bx.set_ylabel("img/s (solo red; GAN: 1 forward)", color=INK)
    ms = S.get("models", {})
    steps_txt = ", ".join(f"{k} {v.get('default_solver')}-{v.get('default_steps')}" for k, v in ms.items()
                          if k != "gan")
    bx.set_title(f"Precisión y CUDA graphs vs batch ({steps_txt})", fontsize=9.5, color=INK, loc="left")
    style_ax(bx)
    bx.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_train(T: dict, out_png: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lad = [r for r in T.get("ladder", []) if ok(r)]
    kinds = [k for k in ("ldm", "flow", "dit", "gan") if any(r["model"] == k for r in lad)]
    if not kinds:
        return
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.4 * len(kinds) + 1, 3.6), squeeze=False)
    vcol = {"fp32": INK2, "+TF32": C1, "+AMP bf16": C2, "+channels_last": C3, "+AdamW fused": C4,
            "+torch.compile": "#c9a227", "+torch.compile (NCHW)": "#c9a227"}
    for ax, kind in zip(axes[0], kinds):
        rs = [r for r in lad if r["model"] == kind and ok(r)]
        if not rs:
            continue
        base = rs[0]["img_per_s"]
        labels = [r["variant"].replace("AdamW", "Adam") if kind == "gan" else r["variant"] for r in rs]
        vals = [r["img_per_s"] for r in rs]
        ax.barh(range(len(rs)), vals, color=[vcol.get(r["variant"], INK2) for r in rs], height=0.6)
        ax.set_yticks(range(len(rs)), labels)
        ax.invert_yaxis()
        for i, r in enumerate(rs):
            vr = f" · {r['vram_peak_gb']:.1f} GB" if r.get("vram_peak_gb") else ""
            ax.text(r["img_per_s"], i, f" ×{r['img_per_s'] / base:.2f}{vr}", va="center", fontsize=7.5, color=INK)
        ax.set_xlim(0, max(vals) * 1.55)
        ax.set_xlabel("img/s (paso completo)", color=INK, fontsize=8.5)
        ax.set_title(f"{MODEL_LABEL[kind]} (B={rs[0]['batch']})", fontsize=9, color=INK, loc="left")
        style_ax(ax)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Paso de entrenamiento: optimizaciones acumuladas (speedup vs fp32 puro · VRAM pico)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ============================================================================= tabla
def fmt(v, nd=1):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def summary_md(S, T, PS, PT) -> str:
    L = ["# Benchmarks GPU (generado por bench/plot_benches.py; solo números medidos)", ""]
    env = (S or T or {}).get("env", {})
    peak = env.get("peak", {})
    L += [f"GPU: {env.get('gpu', env.get('device'))} · torch {env.get('torch')} · CUDA {env.get('cuda')} · "
          f"triton: {env.get('triton')}", ""]
    if peak.get("peak_fp32_tflops"):
        L += [f"Picos teóricos (derivados, ver supuestos en el JSON): FP32 {peak['peak_fp32_tflops']} TFLOPS · "
              f"BF16 tensor (acum. FP32) {peak['peak_bf16_tensor_fp32acc_tflops']} TFLOPS "
              f"({peak['sm_count']} SMs @ {peak['sm_clock_max_mhz']} MHz máx).", ""]
    if any(X and X.get("protocol", {}).get("tiny") for X in (S, T)):
        L += ["**ATENCIÓN: ejecución --tiny (smoke test); números no válidos para el informe.**", ""]
    if S:
        fl = S.get("flops", {})
        L += ["## Muestreo", "", "FLOPs (FlopCounterMode, matmul/conv/SDPA): " + ", ".join(
            f"{k} = {v:.1f} GFLOP" for k, v in fl.items()), ""]
        L += ["### Configuración por defecto de cada modelo (bf16, eager)", "",
              "| Modelo | solver-pasos | NFE | CFG | B | img/s latente | img/s total | ms/NFE | VRAM pico GB | TFLOPS ef. |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for kind, m in S.get("models", {}).items():
            if kind == "gan":
                g = [r for r in S.get("gan", []) if ok(r) and r["dtype"] == "bf16" and r["mode"] == "eager"]
                if g:
                    r = max(g, key=lambda r: r["img_per_s_total"])
                    L.append(f"| gan | 1 paso | 1 | – | {r['batch']} | {fmt(r['img_per_s_gpu'])} | "
                             f"{fmt(r['img_per_s_total'])} | – | {fmt(r['vram_peak_gb'], 2)} | {fmt(r['tflops_eff'], 2)} |")
                continue
            rs = [r for r in S.get("ablation", []) if ok(r) and r["model"] == kind and r["dtype"] == "bf16"
                  and r["mode"] == "eager" and r["cfg"] == S["protocol"]["cfg"]]
            if rs:
                r = max(rs, key=lambda r: r["batch"])
                L.append(f"| {kind} | {r['solver']}-{r['steps']} | {r['nfe']} | {r['cfg']} | {r['batch']} | "
                         f"{fmt(r['img_per_s_latent_only'])} | {fmt(r.get('img_per_s_total'))} | "
                         f"{fmt(r['ms_per_nfe'])} | {fmt(r['vram_peak_gb_latent'], 2)} | {fmt(r['tflops_eff_latent'], 2)} |")
        L += ["", "### Ablación (solver/pasos por defecto)", "",
              "| Modelo | B | dtype | modo | CFG | img/s latente | VRAM GB | TFLOPS ef. |", "|---|---|---|---|---|---|---|---|"]
        for r in S.get("ablation", []):
            if ok(r):
                L.append(f"| {r['model']} | {r['batch']} | {r['dtype']} | {r['mode']} | {r['cfg']} | "
                         f"{fmt(r['img_per_s_latent_only'])} | {fmt(r['vram_peak_gb_latent'], 2)} | "
                         f"{fmt(r['tflops_eff_latent'], 2)} |")
            else:
                L.append(f"| {r['model']} | {r['batch']} | {r['dtype']} | {r['mode']} | {r.get('cfg')} | "
                         f"{'OOM' if r.get('oom') else 'error'} | – | – |")
        L += ["", "### Decode VAE", "", "| B | img/s GPU | img/s → uint8 CPU | VRAM GB | TFLOPS ef. |", "|---|---|---|---|---|"]
        for r in S.get("decode", []):
            if ok(r):
                L.append(f"| {r['batch']} | {fmt(r['img_per_s_gpu'])} | {fmt(r['img_per_s_to_cpu'])} | "
                         f"{fmt(r['vram_peak_gb'], 2)} | {fmt(r['tflops_eff'], 2)} |")
        L.append("")
        for n in sorted(set(S.get("notes", []))):
            L.append(f"- {n}")
        L.append("")
    if T:
        L += ["## Paso de entrenamiento (escalera acumulativa)", "",
              "| Modelo | variante | B | ms/paso | img/s | speedup | VRAM GB | TFLOPS ef. | época (13 365 parches) s |",
              "|---|---|---|---|---|---|---|---|---|"]
        base = {}
        for r in T.get("ladder", []):
            if not ok(r):
                why = "OOM" if r.get("oom") else "falló (inductor)" if r.get("failed") else "error"
                L.append(f"| {r['model']} | {r['variant']} | {r['batch']} | {why} | | | | | |")
                continue
            b = base.setdefault(r["model"], r["img_per_s"])
            L.append(f"| {r['model']} | {r['variant']} | {r['batch']} | {fmt(r['ms_per_step'])} | {fmt(r['img_per_s'])} | "
                     f"×{r['img_per_s'] / b:.2f} | {fmt(r['vram_peak_gb'], 2)} | {fmt(r['tflops_eff'], 2)} | "
                     f"{fmt(r['epoch_s_unique'])} |")
        L += ["", "### Batch (configuración final)", "", "| Modelo | B | img/s | VRAM GB |", "|---|---|---|---|"]
        for r in T.get("batch", []):
            L.append(f"| {r['model']} | {r['batch']} | {'OOM' if r.get('oom') else fmt(r['img_per_s'])} | "
                     f"{fmt(r.get('vram_peak_gb'), 2)} |")
        rr = T.get("real_runs", {})
        if rr:
            L += ["", "### Ejecuciones reales (de los logs de entrenamiento)", "",
                  "| Run | terminado | pasos | GPU-h | img/s mediana | VRAM pico GB | imágenes vistas | épocas (únicas / ×8) |",
                  "|---|---|---|---|---|---|---|---|"]
            for k, r in rr.items():
                L.append(f"| {k} | {r['finished']} | {r['steps']} | {r['gpu_h']:.2f} | {r['img_s_median']:.1f} | "
                         f"{r['vram_peak_gb']:.2f} | {r['images_seen']:,} | {r['epochs_unique']:.1f} / "
                         f"{r.get('epochs_dihedral_x8', r['epochs_unique'] / 8):.1f} |")
        for n in sorted(set(T.get("notes", []))):
            L.append(f"- {n}")
        L.append("")
    for title, P in (("Profiler — muestreo", PS), ("Profiler — entrenamiento", PT)):
        if not P:
            continue
        L += [f"## {title} (top-5 por tiempo {next(iter(P.values()))['time_basis']})", ""]
        for kind, p in P.items():
            L.append(f"- **{kind}**: " + "; ".join(f"{t['name']} {t['pct']}%" for t in p["top"][:5]))
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampling", default=str(ROOT / "results" / "bench_sampling.json"))
    ap.add_argument("--train", default=str(ROOT / "results" / "bench_train_step.json"))
    ap.add_argument("--fig-dir", default=str(ROOT / "report" / "figures"))
    ap.add_argument("--summary", default=str(ROOT / "results" / "bench_gpu_summary.md"))
    a = ap.parse_args(argv)
    S, T = load(Path(a.sampling)), load(Path(a.train))
    PS = load(Path(a.sampling).with_name(Path(a.sampling).stem + "_profile.json"))
    PT = load(Path(a.train).with_name("bench_train_profile.json"))
    fig_dir = Path(a.fig_dir)
    if S:
        plot_sampling(S, fig_dir / "bench_sampling_speed.png")
    if T:
        plot_train(T, fig_dir / "bench_train_opt.png")
    Path(a.summary).write_text(summary_md(S, T, PS, PT), encoding="utf-8")
    print(f"figuras en {fig_dir}; resumen en {a.summary}")


if __name__ == "__main__":
    main()
