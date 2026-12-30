"""Evalúa una carpeta de sintéticos DIR/{class_name}/*.png contra el split real held-out.

Ejemplo:
    python scripts/evaluate.py --syn C:/Users/niaib/luad_work/samples/ldm --real-split test \
        --model-name ldm --out results/ldm.json [--domain phikon dinov2 | none] [--dcr-d8]

Salida: results/NAME.json (protocolo + métricas por clase/global en cada espacio de features +
accuracy condicional del clasificador + perfil de muestreo) y results/NAME.md (tablas).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # consola cp1252 en Windows

import numpy as np  # noqa: E402

from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval.runner import conditional_accuracy, markdown_row, save_json, space_metrics  # noqa: E402
from luadgen.utils.common import CLASSES, get_logger, load_config, seed_everything  # noqa: E402

log = get_logger("evaluate")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--syn", required=True, help="carpeta DIR/{class_name}/*.png")
    ap.add_argument("--real-split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--domain", nargs="+", default=["phikon", "dinov2"], choices=["none", "dinov2", "phikon"],
                    help="extractores adicionales (PRDC/DCR/FD en cada espacio); v6.1: Phikon (histología) + "
                         "DINOv2 ViT-L/14 (FD_DINOv2, Stein et al. 2023)")
    ap.add_argument("--dcr-d8", action="store_true",
                    help="referencia DCR = train con las 8 transformaciones diedrales (detecta copias rotadas)")
    ap.add_argument("--classifier", default=None, help="ruta .safetensors (def: {ckpt}/classifier/classifier.safetensors)")
    ap.add_argument("--no-classifier", action="store_true")
    ap.add_argument("--prdc-repeats", type=int, default=5)
    ap.add_argument("--kid-subsets", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    Fe.set_hf_home(cfg)
    seed_everything(cfg["seed"])
    k = int(cfg.get("eval", {}).get("prdc_k", 5))
    syn_dir = Path(args.syn)
    name = args.model_name or syn_dir.name
    out = Path(args.out) if args.out else Path(cfg["paths"]["results"]) / f"{name}.json"
    t_start = time.perf_counter()

    res = {"type": "generative_eval", "model_name": name, "syn_dir": str(syn_dir.resolve()),
           "real_split": args.real_split, "spaces": {}}
    spaces = ["inception"] + [d for d in dict.fromkeys(args.domain) if d != "none"]
    syn_paths = None
    for sp in spaces:
        t0 = time.perf_counter()
        syn_f, syn_y, syn_paths = Fe.synthetic_features(cfg, syn_dir, sp, args.device, args.batch_size)
        t_syn = time.perf_counter() - t0
        real_f, real_y = Fe.real_features(cfg, args.real_split, sp, args.device, batch_size=args.batch_size)
        train_f, _ = Fe.real_features(cfg, "train", sp, args.device, dihedral8=args.dcr_d8, batch_size=args.batch_size)
        log.info(f"[{sp}] syn {len(syn_f)} real-{args.real_split} {len(real_f)} train-ref {len(train_f)}")
        r = space_metrics(real_f, real_y, syn_f, syn_y, train_f, k=k, kid_subsets=args.kid_subsets,
                          with_fid=True, prdc_repeats=args.prdc_repeats, seed=cfg["seed"], device=args.device)
        r["syn_feature_seconds"] = t_syn
        r["syn_feature_img_per_s"] = len(syn_f) / max(t_syn, 1e-9)
        res["spaces"][sp] = r
        if sp != "inception":  # FD en espacio de dominio ≠ FID (no comparable con la literatura)
            r["note"] = f"'fid' en este espacio es la distancia de Fréchet sobre features {sp} (FD_{sp}), no FID"

    syn_y_all = Fe.list_synthetic(syn_dir)[1]
    split_note = ("inferred-slide-disjoint held-out" if cfg["data"].get("group_by") == "slide"
                  else "DaNNN-disjoint held-out; NOT slide/patient-disjoint")
    res["protocol"] = {
        "feature_extractor": "clean-fid InceptionV3 (pool3 2048-d), mode=clean (PIL bicubic float 299)",
        "domain_extractors": spaces[1:],
        "real_reference": f"{args.real_split} ({split_note})",
        "n_syn_per_class": {c: int((syn_y_all == i).sum()) for i, c in enumerate(CLASSES)},
        "prdc": {"k": k, "balanced_subsampling": True, "repeats": args.prdc_repeats},
        "kid": {"kernel": "poly3 (x.y/d+1)^3", "subsets": args.kid_subsets, "max_subset_size": 1000},
        "dcr": {"metric": "L2 in feature space", "reference": "train" + (" x8 dihedral" if args.dcr_d8 else ""),
                "relative": "median(DCR syn->train)/median(DCR real_heldout->train)",
                "copy_rate": "frac syn with DCR < p1(DCR real_heldout->train)",
                "frac_below_p5_ref": "frac syn with DCR < p5(DCR real_heldout->train)",
                "features": "L2-normalized (research_notes 3.4)"},
        "fid_uncertainty": "per-class 95% bootstrap CI (200 resamples, both sets) + FID-inf (Chong&Forsyth 2020, extrapolation in 1/n_syn)",
        "fid_global_class_matched": "real stats weighted so class mix equals the synthetic mix",
        "warning": "FID is biased upward for small n (bias ~ O(1/n)); compare per-class FIDs only at equal n "
                   "and against results/real_floor.json",
    }

    if not args.no_classifier:
        cpath = Path(args.classifier) if args.classifier else Path(cfg["paths"]["ckpt"]) / "classifier" / "classifier.safetensors"
        if cpath.exists():
            res["classifier"] = conditional_accuracy(cpath, syn_paths, syn_y_all, args.device)
        else:
            log.warning(f"clasificador no encontrado ({cpath}); se omite accuracy condicional")

    prof = syn_dir / "sampling_profile.json"
    if prof.exists():
        res["sampling_profile"] = json.loads(prof.read_text())
    res["eval_seconds"] = time.perf_counter() - t_start
    save_json(res, out)
    md = markdown_row(res)
    out.with_suffix(".md").write_text(f"# {name}\n\n{md}\n", encoding="utf-8")
    print(md)
    log.info(f"guardado {out} ({res['eval_seconds']:.1f}s)")


if __name__ == "__main__":
    import contextlib

    from luadgen.utils.common import gpu_lock

    # --device cpu no toca la GPU: no espera al cerrojo (si no, bloquearía durante un entrenamiento)
    _cpu = any(a in ("--device=cpu",) for a in sys.argv) or (
        "--device" in sys.argv and sys.argv.index("--device") + 1 < len(sys.argv)
        and sys.argv[sys.argv.index("--device") + 1] == "cpu")
    with (contextlib.nullcontext() if _cpu else gpu_lock("eval_evaluate")):  # serializa la GPU entre agentes
        main()
