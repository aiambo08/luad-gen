"""Etapa 4, línea 2 (docs/PLAN_ETAPA4.md): ablación pre-registrada autoguidance (ii) frente a la mejor
configuración SIN autoguidance (i), en TEST, por modelo (fracción de datos).

* (i) y (ii) salen de la rejilla YA evaluada en val por ``select_on_val.py`` (results/<split>/selection_<m>.json),
  con su MISMO criterio (``select_on_val.choose``): (i) sobre las filas sin ``guide``; (ii) sobre las filas con
  ``guide``. No se mira test para elegir nada.
* Cada configuración se muestrea con 3 semillas (``--seeds``, def. 10 11 12: distintas de selección=1000,
  muestreo final=0, rebalanceo=1, cal400=2) × 200/clase y se evalúa contra test UNA vez.
* Métrica primaria: Δ_AG = 1 − FID(ii)/FID(i), FID intra Inception (media de las 5 clases oficiales), emparejado
  por semilla → media ± sd. Secundarias: recall global (Inception, PRDC k=5) y FD intra DINOv2.

    LUADGEN_CONFIG=configs/data_slide.yaml python scripts/ag_ablation.py flow_v2_slide flow_v2_slide_f10 ...
Salida: <results>/ag_ablation_<m>.json (reanudable: reutiliza muestras y features ya hechas).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import select_on_val as SOV  # noqa: E402
from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval import metrics as M  # noqa: E402
from luadgen.eval.runner import save_json  # noqa: E402
from luadgen.utils.common import CLASSES, OFFICIAL, get_logger, load_config  # noqa: E402

log = get_logger("ag_ablation")
W = Path("C:/Users/niaib/luad_work")


def pick(sel: dict) -> dict:
    rows = sel["grid"]
    no_ag = [r for r in rows if not r.get("guide")]
    ag = [r for r in rows if r.get("guide")]
    if not no_ag or not ag:
        raise ValueError(f"{sel['name']}: la rejilla no tiene filas con y sin guía")
    by = {r["idx"]: r for r in rows}
    i, ii = by[SOV.choose(sel["model"], no_ag)], by[SOV.choose(sel["model"], ag)]
    return {"i": i, "ii": ii}


def metrics(cfg, syn_dir: Path, dev: str, real: dict) -> dict:
    out = {}
    for sp in ("inception", "dinov2"):
        rf, ry = real[sp]
        sf, sy, _ = Fe.synthetic_features(cfg, syn_dir, sp, device=dev)
        per = {c: float(M.fid_from_feats(rf[ry == ci], sf[sy == ci])) for ci, c in enumerate(CLASSES)
               if (sy == ci).sum() > 1}
        out[f"{sp}_fid_intra_official"] = float(np.mean([per[c] for c in OFFICIAL]))
        out[f"{sp}_fid_per_class"] = per
        if sp == "inception":
            p = M.prdc(rf, sf, k=5, balance=True, repeats=3, seed=100)
            out.update(recall_global=p["recall"], precision_global=p["precision"], coverage_global=p["coverage"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int, default=[10, 11, 12])
    ap.add_argument("--n-per-class", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = load_config(None)
    res = Path(cfg["paths"]["results"])
    tag = "samples" if res.name == "results" else f"samples_{Path(__import__('os').environ.get('LUADGEN_CONFIG', 'x')).stem}"
    root = W / tag / "ag_ablation"
    Fe.set_hf_home(cfg)
    real = {sp: Fe.real_features(cfg, "test", sp, a.device) for sp in ("inception", "dinov2")}
    py = sys.executable
    for m in a.models:
        sel = json.loads((res / f"selection_{m}.json").read_text(encoding="utf-8"))
        ck = Path(sel["ckpt"])
        cfgs = pick(sel)
        out_p = res / f"ag_ablation_{m}.json"
        out = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
        out.update({"type": "ag_ablation", "model": m, "ckpt": str(ck), "seeds": a.seeds,
                    "n_per_class": a.n_per_class, "real_split": "test",
                    "configs": {k: {**SOV.config_of(r), "val_fid_intra_official": r["fid_intra_official"],
                                    "val_recall_global": r["recall_global"], "cli": SOV.to_cli(sel["model"], r)}
                                for k, r in cfgs.items()}})
        runs = out.setdefault("runs", {})
        for k, r in cfgs.items():
            cli = SOV.to_cli(sel["model"], r)
            for s in a.seeds:
                key = f"{k}_s{s}"
                if key in runs:
                    continue
                d = root / m / key
                if not (d / "sampling_profile.json").exists():
                    log.info(f"[{m}] muestreo {key}: {' '.join(cli)}")
                    subprocess.run([py, "-I", str(HERE / "sample.py"), "--model", sel["model"], "--ckpt", str(ck),
                                    "--n-per-class", str(a.n_per_class), "--seed", str(s), "--out", str(d), *cli],
                                   check=True)
                runs[key] = metrics(cfg, d, a.device, real)
                log.info(f"[{m}] {key}: FIDintra5 Inception {runs[key]['inception_fid_intra_official']:.2f}, "
                         f"DINOv2 {runs[key]['dinov2_fid_intra_official']:.2f}, R {runs[key]['recall_global']:.3f}")
                save_json(out, out_p)
        fi = np.array([runs[f"i_s{s}"]["inception_fid_intra_official"] for s in a.seeds])
        fii = np.array([runs[f"ii_s{s}"]["inception_fid_intra_official"] for s in a.seeds])
        d_ag = 1 - fii / fi
        summ = {"delta_ag": {"mean": float(d_ag.mean()), "sd": float(d_ag.std(ddof=1)), "per_seed": d_ag.tolist()}}
        for met in ("inception_fid_intra_official", "dinov2_fid_intra_official", "recall_global"):
            for k in ("i", "ii"):
                v = np.array([runs[f"{k}_s{s}"][met] for s in a.seeds])
                summ[f"{met}_{k}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
        out["summary"] = summ
        save_json(out, out_p)
        log.info(f"[{m}] Δ_AG = {d_ag.mean():+.3f} ± {d_ag.std(ddof=1):.3f}  → {out_p}")


if __name__ == "__main__":
    main()
