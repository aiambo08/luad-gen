"""Resumen en Markdown de la línea 1 (calibración) a partir de las salidas de scripts/calibration.py.

    python scripts/summarize_calibration.py results/calibration.json [--slide results/slide/calibration.json]
        [--f1 results/slide/calibration_1f.json] [--out results/calibration_summary.md]

Tablas: 1a (suelo no agrupado / agrupado frente a val), 1c (FID intra medio por n: suelo y modelos), 1d (n estable,
τ entre espacios), 1e (cociente frente al suelo) y 1f (inflado por la fuga). Solo lee JSON; no recalcula nada.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def f(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def sec_1a(c: dict) -> list[str]:
    out = ["### 1a. Suelo agrupado frente a no agrupado (cociente frente a val→test-B, FID/FD intra 5 oficiales)", "",
           "| Espacio | No agrupado / val | Agrupado-en-test / val | ΔRecall no agrupado | ΔCoverage no agrupado |",
           "|---|---|---|---|---|"]
    for sp, r in c["spaces"].items():
        fg = r.get("floor_grouping")
        if not fg:
            continue
        u = fg["paired"]["testA_vs_testB_ungrouped_minus_val"]["mean_official"]
        g = fg["paired"]["testA_vs_testB_grouped_minus_val"]["mean_official"]
        out.append(f"| {sp} | {f((u['fid'] or {}).get('ratio_mean'))} | {f((g['fid'] or {}).get('ratio_mean'))} | "
                   f"{f((u['recall'] or {}).get('diff_mean'), 3)} | {f((u['coverage'] or {}).get('diff_mean'), 3)} |")
    return out + [""]


def sec_1c(c: dict, metric: str = "fid") -> list[str]:
    out = []
    for sp, r in c["spaces"].items():
        sw = r.get("sweep")
        if not sw:
            continue
        m = metric if metric in sw["official_mean"] and sp != "clip" else ("cmmd" if sp == "clip" else metric)
        tab = sw["official_mean"].get(m, {})
        if not tab:
            continue
        ns = [str(n) for n in c["ns"]]
        out += [f"### 1c. {sp}: {m.upper()} intra (media de 5 oficiales; media ± sd de {c['repeats']} réplicas)", "",
                "| Fuente | " + " | ".join(f"n={n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
        for src, v in tab.items():
            out.append(f"| {src} | " + " | ".join(f"{f(v[n]['mean'], 3 if m == 'cmmd' else 1)} ± "
                                                   f"{f(v[n]['std'], 3 if m == 'cmmd' else 1)}" if n in v else "—"
                                                   for n in ns) + " |")
        out.append("")
    return out


def sec_1d(c: dict) -> list[str]:
    rs = c.get("rank_stability")
    if not rs:
        return ["### 1d. Estabilidad del orden: no disponible (menos de 2 modelos o espacios)", ""]
    out = ["### 1d. Estabilidad del orden de los modelos (τ de Kendall, réplicas emparejadas)", ""]
    fid = rs.get("fid", {})
    out += ["| Espacio | n estable (mediana τ(n, n siguiente) ≥ 0.8) | " +
            " | ".join(fid.get("across_n", {}).get(next(iter(fid.get("across_n", {"": {}})), ""), {}).keys()) + " |"]
    keys = list(fid.get("across_n", {}).get(next(iter(fid.get("across_n", {"": {}})), ""), {}).keys())
    out.append("|---|---|" + "---|" * len(keys))
    for sp, d in fid.get("across_n", {}).items():
        out.append(f"| {sp} | {fid['stable_n'].get(sp)} | " + " | ".join(f(d[k]["median"]) for k in keys) + " |")
    pr = rs.get("primary", {})
    if pr.get("across_spaces"):
        n = str(max(int(k) for k in pr["across_spaces"]))
        out += ["", f"Concordancia entre espacios a n={n} (métrica principal: FID; CMMD en CLIP), mediana τ:", "",
                "| Par | τ mediana | IC 2.5–97.5 |", "|---|---|---|"]
        for pair, st in pr["across_spaces"][n].items():
            out.append(f"| {pair} | {f(st.get('median'))} | {f(st.get('p2.5'))}–{f(st.get('p97.5'))} |")
    return out + [""]


def sec_1e(c: dict) -> list[str]:
    out = ["### 1e. Cociente modelo / suelo al n máximo (FID intra)", ""]
    rows, sps = {}, []
    for sp, r in c["spaces"].items():
        fr = r.get("floor_ratios", {}).get("fid")
        if not fr:
            continue
        sps.append(sp)
        n = str(max(c["ns"]))
        for m, v in fr.items():
            rows.setdefault(m, {})[sp] = v.get(n)
    if not rows:
        return []
    out += ["| Modelo | " + " | ".join(sps) + " |", "|---|" + "---|" * len(sps)]
    for m, v in rows.items():
        out.append(f"| {m} | " + " | ".join(f(v.get(sp)) for sp in sps) + " |")
    return out + [""]


def sec_1f(d: dict) -> list[str]:
    out = ["### 1f. Inflado del suelo por la fuga (val→test, cociente split con fuga / split por lámina)", ""]
    for n, by in d.get("by_n", {}).items():
        if not any(by.values()):  # n que solo existe en uno de los dos splits
            continue
        out += [f"n = {n}", "", "| Espacio | FID con fuga | FID por lámina | cociente | recall fuga / lámina |",
                "|---|---|---|---|---|"]
        for sp, m in by.items():
            fi, re = m.get("fid") or m.get("cmmd") or {}, m.get("recall") or {}
            out.append(f"| {sp} | {f(fi.get('leaky'))} | {f(fi.get('slide'))} | {f(fi.get('ratio_leaky_over_slide'), 3)} | "
                       f"{f(re.get('leaky'), 3)} / {f(re.get('slide'), 3)} |")
        out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("leaky")
    ap.add_argument("--slide", default=None)
    ap.add_argument("--f1", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lines = ["# Línea 1: calibración de la evaluación (resumen automático)", ""]
    for tag, p in (("Split con fuga (Etapas 1/2, 7 modelos)", a.leaky), ("Split por lámina", a.slide)):
        if not p or not Path(p).exists():
            continue
        c = json.loads(Path(p).read_text(encoding="utf-8"))
        lines += [f"## {tag} — `{p}`", "", f"Modelos: {', '.join(c['models'])}; n ∈ {c['ns']}; réplicas {c['repeats']}; "
                  f"grupos = {c['group_col']}. Un sd = 0 indica que a ese n se usan todas las muestras de la fuente "
                  "(sin submuestreo).", ""]
        lines += sec_1a(c) + sec_1c(c) + sec_1d(c) + sec_1e(c)
    if a.f1 and Path(a.f1).exists():
        lines += sec_1f(json.loads(Path(a.f1).read_text(encoding="utf-8")))
    out = Path(a.out) if a.out else Path(a.leaky).with_name(Path(a.leaky).stem + "_summary.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"guardado {out}")


if __name__ == "__main__":
    main()
