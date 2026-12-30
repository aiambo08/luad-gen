"""Suelo real-vs-real: métricas entre dos conjuntos REALES de splits distintos (val vs test, train vs test).

Solo es disjunto por lámina con `data.group_by: slide`; el split original (clave DaNNN) tiene fuga.

Es la referencia inalcanzable para un generador perfecto con el mismo protocolo: un FID
sintético-vs-test cercano al FID val-vs-test (a igual n) indica calidad del orden de la
variabilidad entre pacientes. Incluye una versión con n emparejado (n=200 por clase, como los
sintéticos, R repeticiones) para cuantificar el sesgo de FID con n pequeño. La DCR relativa
val→train / test→train debe ser ≈1 (comprobación de cordura de la métrica).

    python scripts/real_floor.py [--n-per-class 200] [--repeats 5] [--domain phikon|dinov2|none]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # consola cp1252 en Windows

import numpy as np  # noqa: E402

from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval.runner import save_json, space_metrics  # noqa: E402
from luadgen.utils.common import CLASSES, get_logger, load_config  # noqa: E402

log = get_logger("real_floor")


def stratified(y, n_per_class, rng):
    idx = []
    for c in np.unique(y):
        p = np.flatnonzero(y == c)
        idx.append(rng.choice(p, min(n_per_class, len(p)), replace=False))
    return np.sort(np.concatenate(idx))


def agg(runs: list[dict]) -> dict:
    out = {"summary": {}, "per_class": {}}
    for k in runs[0]["summary"]:
        v = np.array([r["summary"][k] if r["summary"][k] is not None else np.nan for r in runs], float)
        out["summary"][k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
    for c in runs[0]["per_class"]:
        d = {}
        for key, getter in {"fid": lambda r: r.get("fid"), "kid": lambda r: r.get("kid"),
                            "precision": lambda r: r["prdc"]["precision"], "recall": lambda r: r["prdc"]["recall"],
                            "density": lambda r: r["prdc"]["density"], "coverage": lambda r: r["prdc"]["coverage"],
                            "relative_dcr": lambda r: r.get("dcr", {}).get("relative_dcr")}.items():
            v = np.array([getter(r["per_class"][c]) if c in r["per_class"] else np.nan for r in runs], float)
            d[key] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
        d["n_real"] = runs[0]["per_class"][c]["n_real"]
        d["n_fake"] = runs[0]["per_class"][c]["n_fake"]
        out["per_class"][c] = d
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-per-class", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--domain", default="phikon", choices=["none", "dinov2", "phikon"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-inception", action="store_true", help="solo el espacio de dominio (fusiona en --out)")
    ap.add_argument("--boot", type=int, default=200, help="bootstrap FID por clase (val vs test)")
    ap.add_argument("--boot-train", type=int, default=50, help="bootstrap FID por clase (train vs test)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    Fe.set_hf_home(cfg)
    k = int(cfg.get("eval", {}).get("prdc_k", 5))
    out = Path(args.out) if args.out else Path(cfg["paths"]["results"]) / "real_floor.json"
    import json

    res = {"type": "real_floor", "spaces": {}}
    if out.exists():  # fusiona espacios ya calculados (p. ej. Inception en CPU + Phikon en GPU)
        try:
            res = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            pass
    spaces = ([] if args.no_inception else ["inception"]) + ([args.domain] if args.domain != "none" else [])
    for sp in spaces:
        tr_f, tr_y = Fe.real_features(cfg, "train", sp, args.device)
        va_f, va_y = Fe.real_features(cfg, "val", sp, args.device)
        te_f, te_y = Fe.real_features(cfg, "test", sp, args.device)
        r = {"n": {s: {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}
                   for s, y in (("train", tr_y), ("val", va_y), ("test", te_y))}}
        log.info(f"[{sp}] val vs test (n completo)")
        r["val_vs_test_full"] = space_metrics(te_f, te_y, va_f, va_y, tr_f, k=k, seed=cfg["seed"], device=args.device,
                                              fid_boot=args.boot)
        log.info(f"[{sp}] train vs test (n completo)")
        r["train_vs_test_full"] = space_metrics(te_f, te_y, tr_f, tr_y, None, k=k, seed=cfg["seed"], device=args.device,
                                                fid_boot=args.boot_train, fid_boot_global=0, fid_inf=False)
        rng = np.random.default_rng(cfg["seed"])
        runs = []
        for rep in range(args.repeats):
            idx = stratified(va_y, args.n_per_class, rng)
            runs.append(space_metrics(te_f, te_y, va_f[idx], va_y[idx], tr_f, k=k, kid_subsets=50,
                                      seed=cfg["seed"] + rep, device=args.device, fid_boot=0, fid_boot_global=0,
                                      fid_inf=False))
        r[f"val{args.n_per_class}_vs_test"] = agg(runs)
        r[f"val{args.n_per_class}_vs_test"]["protocol"] = (
            f"val estratificado a <= {args.n_per_class}/clase (como los sintéticos), {args.repeats} repeticiones; mean±std")
        res["spaces"][sp] = r
    save_json(res, out)
    s = res["spaces"].get("inception")
    if s is None:
        log.info(f"guardado {out}")
        return
    print("FID global val-vs-test:", s["val_vs_test_full"]["summary"]["fid_global"])
    print("FID intra (5 of.) val-vs-test:", s["val_vs_test_full"]["summary"]["fid_intra_mean_official"])
    print(f"n={args.n_per_class}:", {kk: (None if v["mean"] is None else round(v["mean"], 3)) for kk, v in s[f"val{args.n_per_class}_vs_test"]["summary"].items()})
    log.info(f"guardado {out}")


if __name__ == "__main__":
    from luadgen.utils.common import gpu_lock

    with gpu_lock("eval_real_floor"):  # serializa la GPU entre agentes (OOM en vez de spill a RAM compartida)
        main()
