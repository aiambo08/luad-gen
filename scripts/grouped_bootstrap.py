"""IC95 por bootstrap agrupado (por lámina inferida si test_meta tiene ``slide``; si no, por DaNNN) de ΔmacroF1 (5 oficiales) y Δrecall de micropapilar + Holm.

    python scripts/grouped_bootstrap.py --baseline results/downstream_preds/real_baseline_resnet18_s5.npz \
        --arms results/downstream_preds/flow_v2_s5.npz results/downstream_preds/dit_v2_s5.npz ... \
        [--n-boot 2000] [--out results/bootstrap_f100.json]

Holm se aplica sobre los brazos pasados en ``--arms`` (= los generadores comparados en esa fracción).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from luadgen.data.dataset import resolve_patch_dir  # noqa: E402
from luadgen.eval.bootstrap import compare_arms  # noqa: E402
from luadgen.utils.common import load_config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--focus", default="micropapillary")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    classes, official = cfg["classes"], cfg["official_classes"]
    meta = pd.read_csv(resolve_patch_dir(cfg["paths"]["cache"]) / "test_meta.csv")
    base = np.load(a.baseline)
    y = base["y_true"].astype(np.int64)
    if len(y) != len(meta) or not np.array_equal(y, meta["label"].to_numpy()):
        raise ValueError("y_true del baseline no coincide con test_meta.csv")
    arms = {}
    for f in a.arms:
        d = np.load(f)
        if not np.array_equal(d["y_true"].astype(np.int64), y):
            raise ValueError(f"{f}: y_true distinto del baseline")
        arms[Path(f).stem] = d["preds"].astype(np.int64)
    gcol = "slide" if "slide" in meta.columns else "case_id"
    res = compare_arms(y, meta[gcol].to_numpy(), base["preds"].astype(np.int64), arms, len(classes),
                       [classes.index(c) for c in official], classes.index(a.focus), a.n_boot, a.seed)
    res.update({"baseline_file": str(Path(a.baseline)), "metric": "macro-F1 (5 oficiales), media de semillas",
                "focus_class": a.focus, "group_key": gcol})
    print(f"baseline macroF1 {res['baseline_macro_f1']:.4f}  ({res['n_groups']} grupos, {res['n_patches']} parches)")
    for k, r in res["arms"].items():
        lo, hi = r["delta_macro_f1_ci"]
        print(f"{k:40s} ΔF1 {r['delta_macro_f1']:+.4f} [{lo:+.4f}, {hi:+.4f}] p_Holm {r['p_macro_f1_holm']:.3f}  "
              f"Δrec_{a.focus[:5]} {r['delta_recall_focus']:+.3f} {np.round(r['delta_recall_focus_ci'], 3).tolist()}")
    out = Path(a.out) if a.out else Path(cfg["paths"]["results"]) / f"bootstrap_{Path(a.baseline).stem}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
