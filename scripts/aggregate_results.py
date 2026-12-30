"""Agrega results/*.json → results/summary.csv + results/summary.md (tabla MULTIAXIAL).

Ejes: calidad (FID global / intra-clase), fidelidad (precision), diversidad (recall, coverage),
memorización (DCR relativo, copy rate), utilidad (accuracy condicional, ΔF1 downstream),
hardware (img/s de muestreo, VRAM pico muestreo/entrenamiento, GPU-horas de entrenamiento).
Hardware: DIR/sampling_profile.json (embebido en el json de evaluación) y {logs}/{model}/metrics.jsonl.

    python scripts/aggregate_results.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # consola cp1252 en Windows

from luadgen.utils.common import OFFICIAL, load_config  # noqa: E402

TIME_KEYS = ("elapsed_s", "time_s", "wall_s", "train_time_s", "elapsed", "time", "wall_time", "seconds")


def _num(v):
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def first(d: dict, keys, default=None):
    for k in keys:
        if k in d and _num(d[k]) is not None:
            return _num(d[k])
    return default


def train_log_stats(logs_dir: Path, model: str) -> dict:
    """Lee {logs}/{model}/metrics.jsonl con claves flexibles."""
    f = logs_dir / model / "metrics.jsonl"
    if not f.exists():
        return {}
    t_max, vram, ips, steps = None, None, [], None
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = first(r, TIME_KEYS)
        tm = first(r, ("total_min", "elapsed_min", "train_minutes"))  # train_utils registra minutos
        if tm is not None:
            t = tm * 60
        if t is not None:
            t_max = t if t_max is None else max(t_max, t)
        for k, v in r.items():
            kl = k.lower()
            if ("vram" in kl or "max_mem" in kl or "mem_peak" in kl) and _num(v) is not None:
                g = _num(v) / (1024 if ("mb" in kl or "mib" in kl) else 1)
                vram = g if vram is None else max(vram, g)
            if kl in ("img_s", "img/s", "img_per_s", "imgs_per_s", "images_per_s") and _num(v) is not None:
                ips.append(_num(v))
        if _num(r.get("step")) is not None:
            steps = _num(r["step"])
    out = {"train_gpu_hours": t_max / 3600 if t_max is not None else None, "train_vram_peak_gb": vram,
           "train_img_per_s": sum(ips) / len(ips) if ips else None, "train_steps": steps}
    return out


def fmt(v, nd=2):
    if v is None:
        return "–"
    if isinstance(v, str):
        return v
    return f"{v:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--results", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    rdir = Path(args.results or cfg["paths"]["results"])
    logs = Path(cfg["paths"]["logs"])
    rows = []
    floor = None
    if (rdir / "real_floor.json").exists():
        floor = json.loads((rdir / "real_floor.json").read_text())
    for f in sorted(rdir.glob("*.json")):
        try:
            res = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(res, dict) or res.get("type") != "generative_eval":
            continue
        name = res["model_name"]
        s = res["spaces"]["inception"]["summary"]
        row = {"model": name,
               "fid_global": s.get("fid_global"), "fid_global_cls_matched": s.get("fid_global_class_matched"),
               "fid_intra_official": s.get("fid_intra_mean_official"), "kid_global_x1e3": (s.get("kid_global") or 0) * 1e3 if s.get("kid_global") is not None else None,
               "precision": s.get("precision_global"), "precision_intra_official": s.get("precision_intra_mean_official"),
               "recall": s.get("recall_global"), "recall_intra_official": s.get("recall_intra_mean_official"),
               "density": s.get("density_global"), "coverage": s.get("coverage_global"),
               "relative_dcr": s.get("relative_dcr_global"), "copy_rate": s.get("copy_rate_global"),
               "p5_dcr_ratio": s.get("p5_ratio_global")}
        for sp, r in res["spaces"].items():
            if sp == "inception":
                continue
            row[f"fd_global_{sp}"] = r["summary"].get("fid_global")
            row[f"fd_intra_official_{sp}"] = r["summary"].get("fid_intra_mean_official")
            row[f"precision_{sp}"] = r["summary"].get("precision_global")
            row[f"recall_{sp}"] = r["summary"].get("recall_global")
            row[f"coverage_{sp}"] = r["summary"].get("coverage_global")
            row[f"relative_dcr_{sp}"] = r["summary"].get("relative_dcr_global")
        # cociente frente al suelo real a n EMPAREJADO (val 200/clase vs test), por espacio:
        # 1.0 = indistinguible de la variabilidad entre pacientes (research: evaluar contra el suelo)
        if floor is not None:
            for sp, key in (("inception", "fid_intra_official"), ("inception", "fid_global"),
                            ("dinov2", "fd_intra_official_dinov2"), ("phikon", "fd_intra_official_phikon")):
                fl = floor.get("spaces", {}).get(sp, {}).get("val200_vs_test", {}).get("summary", {})
                fk = "fid_intra_mean_official" if "intra" in key else "fid_global"
                fv = (fl.get(fk) or {}).get("mean") if isinstance(fl.get(fk), dict) else None
                if fv and row.get(key) is not None:
                    row[f"{key}_over_floor200"] = row[key] / fv
        pc = res["spaces"]["inception"]["per_class"]
        for c in OFFICIAL:
            row[f"fid_{c}"] = pc.get(c, {}).get("fid")
        cl = res.get("classifier") or {}
        row["cond_acc"] = cl.get("cond_accuracy")
        row["cond_acc_official"] = cl.get("cond_accuracy_official")
        ds_f = rdir / f"downstream_{name}.json"
        if ds_f.exists():
            ds = json.loads(ds_f.read_text())
            row["delta_macro_f1"] = ds["delta"]["macro_f1"]
            row["macro_f1_real_plus_syn"] = ds["real_plus_syn"]["agg"]["macro_f1"]["mean"]
            row["macro_f1_real_plus_syn_std"] = ds["real_plus_syn"]["agg"]["macro_f1"]["std"]
            row["macro_f1_real"] = ds["baseline"]["macro_f1"]["mean"]
            for c in ("papillary", "micropapillary", "solid", "cribriform"):
                row[f"delta_recall_{c}"] = ds["delta"]["recall"].get(c)
        prof = res.get("sampling_profile") or {}
        row["sample_img_per_s"] = first(prof, ("img_per_s", "img/s", "images_per_s", "throughput"))
        row["sample_vram_peak_gb"] = first(prof, ("vram_peak_gb", "vram_gb", "max_memory_gb", "peak_vram_gb"))
        if row["sample_vram_peak_gb"] is None:
            mb = first(prof, ("vram_peak_mb", "max_memory_mb"))
            row["sample_vram_peak_gb"] = mb / 1024 if mb is not None else None
        row["sample_steps"] = first(prof, ("steps", "nfe"))
        cands = [prof.get("name"), prof.get("model"), name]
        stats = {}
        for cn in cands:
            if isinstance(cn, str) and cn:
                stats = train_log_stats(logs, cn)
                if stats:
                    break
        row.update(stats)
        rows.append(row)

    if floor is not None:
        fs = floor["spaces"]["inception"]["val_vs_test_full"]["summary"]
        rows.append({"model": "REAL floor (val vs test)", "fid_global": fs.get("fid_global"),
                     "fid_intra_official": fs.get("fid_intra_mean_official"),
                     "kid_global_x1e3": fs["kid_global"] * 1e3 if fs.get("kid_global") is not None else None,
                     "precision": fs.get("precision_global"), "recall": fs.get("recall_global"),
                     "density": fs.get("density_global"), "coverage": fs.get("coverage_global"),
                     "relative_dcr": fs.get("relative_dcr_global"), "copy_rate": fs.get("copy_rate_global")})

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    rdir.mkdir(parents=True, exist_ok=True)
    with open(rdir / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})

    cols = [("Modelo", "model", 0), ("FID glob ↓", "fid_global", 1), ("FID intra 5of ↓", "fid_intra_official", 1),
            ("KID×1e3 ↓", "kid_global_x1e3", 2), ("Prec ↑", "precision", 3), ("Rec ↑", "recall", 3),
            ("Cov ↑", "coverage", 3), ("DCR rel (≈1)", "relative_dcr", 3), ("copy ↓", "copy_rate", 3),
            ("Acc cond ↑", "cond_acc", 3), ("ΔF1 ↑", "delta_macro_f1", 3), ("img/s ↑", "sample_img_per_s", 1),
            ("VRAM mues. GB", "sample_vram_peak_gb", 2), ("VRAM entr. GB", "train_vram_peak_gb", 2),
            ("GPU-h entr.", "train_gpu_hours", 2)]
    split_note = ("test disjunto por lámina inferida" if cfg["data"].get("group_by") == "slide"
                  else "test con fuga: NO disjunto por lámina/paciente, ver README")
    lines = [f"# Tabla multiaxial (Inception clean-fid; referencia real = {split_note})", "",
             "| " + " | ".join(c[0] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(k), nd) if nd else str(r.get(k)) for _, k, nd in cols) + " |")
    lines += ["", "Calidad: FID/KID · Fidelidad: precision · Diversidad: recall/coverage · Memorización: DCR "
              "relativo (≈1 ideal, →0 plagio) y copy rate (frac. sintéticos más cerca de train que el p1 real) · "
              "Utilidad: accuracy condicional del clasificador real y ΔF1 macro downstream (3 semillas) · Hardware.",
              "FID intra-clase con n=200 sintéticos/clase: comparar con el suelo real a igual n en results/real_floor.json.",
              "Los JSON de esta carpeta anteriores al 30/12/2026 etiquetan `real_reference` como «case-"
              "disjoint»: es la clave DaNNN original, que resultó no identificar pacientes."]
    (rdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
