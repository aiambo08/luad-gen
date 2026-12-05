"""Línea 1 de la Etapa 4 (docs/PLAN_ETAPA4.md): calibración de la evaluación con n pequeño. Solo CPU, sobre
features cacheadas (nunca extrae: si falta una caché, falla).

    # split con fuga (Etapas 1/2, 7 modelos)
    python scripts/calibration.py
    # split por lámina (tras el post-entrenamiento de flow_v2_slide)
    python scripts/calibration.py --config configs/data_slide.yaml
    # 1f: inflado del suelo por la fuga
    python scripts/calibration.py --compare-1f results/calibration.json results/slide/calibration.json

Salida: ``<results>/calibration.json`` (+ ``<stem>_sweep_<espacio>.npz`` con las réplicas crudas).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--spaces", nargs="+", default=["inception", "dinov2", "phikon"],
                help="también clip (CMMD), hoptimus0 o phikon2 cuando sus features estén cacheadas")
ap.add_argument("--models", nargs="*", default=None, help="por defecto: todos los <results>/*.json con syn_dir")
ap.add_argument("--syn-suffix", default="_cal400",
                help="usa {syn_dir}{sufijo} si existe para todos los modelos (400/clase, semilla 2; plan 1c); '' = 200/clase")
ap.add_argument("--ns", nargs="+", type=int, default=[50, 100, 200])
ap.add_argument("--repeats", type=int, default=200, help="réplicas del barrido de n (1c/1d)")
ap.add_argument("--floor-n", type=int, default=200)
ap.add_argument("--floor-repeats", type=int, default=20, help="réplicas de 1a")
ap.add_argument("--kid-subsets", type=int, default=10)
ap.add_argument("--group-col", default="slide", choices=["slide", "case_id"])
ap.add_argument("--threads", type=int, default=6, help="hilos BLAS (deja CPU a un entrenamiento en GPU)")
ap.add_argument("--skip", nargs="*", default=[], choices=["1a", "1c"])
ap.add_argument("--out", default=None)
ap.add_argument("--force", action="store_true", help="recalcula también los espacios ya guardados en --out")
ap.add_argument("--compare-1f", nargs=2, metavar=("LEAKY_JSON", "SLIDE_JSON"), default=None)
ap.add_argument("--merge", nargs="+", metavar="JSON", default=None,
                help="fusiona salidas por espacio en --out (+ npz) y calcula 1d con todos los espacios")
args = ap.parse_args()
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = str(args.threads)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(args.threads)

from luadgen.data.build_dataset import infer_slide_ids  # noqa: E402
from luadgen.eval import calibration as Cal  # noqa: E402
from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval.runner import save_json  # noqa: E402
from luadgen.utils.common import get_logger, load_config  # noqa: E402

log = get_logger("calibration")


def real(cfg, split, sp):
    f = Fe.feats_dir(cfg) / f"{sp}_{split}.npy"
    if not f.exists():
        raise FileNotFoundError(f"falta {f} (se calcula en el post-entrenamiento, con GPU)")
    feats, y = Fe.real_features(cfg, split, sp, device="cpu")
    meta = pd.read_csv(Fe.patches_dir(cfg) / f"{split}_meta.csv")
    if not np.array_equal(Fe.labels_from_meta(meta), y):
        raise ValueError(f"{sp}_{split}: labels de la caché no coinciden con la meta")
    if args.group_col == "slide" and "slide" not in meta.columns:
        stems = meta["src_file"].map(lambda s: Path(s).stem)
        m = infer_slide_ids(sorted(set(stems)), merge_drop=100)
        groups = stems.map(m).to_numpy()
    else:
        groups = meta[args.group_col].astype(str).to_numpy()
    return feats.astype(np.float32), y, groups


def models_for(cfg):
    res = Path(cfg["paths"]["results"])
    out = {}
    for p in sorted(res.glob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (isinstance(r, dict) and r.get("syn_dir") and "spaces" in r and r.get("real_split") == "test"
                and not p.stem.startswith("vae_recon")):  # reconstrucciones del VAE: techo, no generador
            out[r.get("model_name", p.stem)] = r["syn_dir"]
    if args.models:
        out = {m: out[m] for m in args.models}
    if args.syn_suffix:
        alt = {m: d + args.syn_suffix for m, d in out.items()}
        if all(Path(d).is_dir() for d in alt.values()):
            return alt
        log.info(f"sin {args.syn_suffix} para todos los modelos: se usan las muestras de 200/clase")
    return out


def main():
    if args.merge:
        if not args.out:
            raise SystemExit("--merge necesita --out")
        merge(args.merge, Path(args.out))
        return
    if args.compare_1f:
        a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare_1f)
        out = {"type": "calibration_1f", "leaky": args.compare_1f[0], "slide": args.compare_1f[1],
               "by_n": {str(n): Cal.leak_inflation(a, b, n=str(n)) for n in a.get("ns", [200])}}
        o = Path(args.out) if args.out else Path(args.compare_1f[1]).with_name("calibration_1f.json")
        save_json(out, o)
        log.info(f"guardado {o}")
        return
    cfg = load_config(args.config)
    k = int(cfg.get("eval", {}).get("prdc_k", 5))
    res_dir = Path(cfg["paths"]["results"])
    out_p = Path(args.out) if args.out else res_dir / "calibration.json"
    models = models_for(cfg)
    log.info(f"modelos: {list(models)}; espacios: {args.spaces}; ns={args.ns}; réplicas={args.repeats}")
    out = {"type": "calibration", "config": args.config or os.environ.get("LUADGEN_CONFIG") or "default",
           "group_col": args.group_col, "ns": args.ns, "repeats": args.repeats, "models": list(models),
           "syn_dirs": models,
           "spaces": {}}
    if out_p.exists():
        prev = json.loads(out_p.read_text(encoding="utf-8"))
        if (prev.get("ns") == args.ns and prev.get("group_col") == args.group_col
                and prev.get("repeats") == args.repeats and prev.get("models") == list(models)):
            out["spaces"] = prev.get("spaces", {})  # fusiona espacios calculados antes (reanudable)
    sweeps = {}
    for sp in args.spaces:
        if not args.force and sp in out["spaces"] and "sweep" in out["spaces"][sp] and "1c" not in args.skip                 and (out_p.parent / f"{out_p.stem}_sweep_{sp}.npz").exists():
            log.info(f"[{sp}] ya hecho en {out_p.name}: se salta (--force para recalcular)")
            continue
        t0 = time.perf_counter()
        va, te = real(cfg, "val", sp), real(cfg, "test", sp)
        r = out["spaces"].get(sp, {})
        r["n"] = {"val": np.bincount(va[1], minlength=6).tolist(), "test": np.bincount(te[1], minlength=6).tolist(),
                  "test_groups": int(len(np.unique(te[2]))), "val_groups": int(len(np.unique(va[2])))}
        if "1a" not in args.skip:
            log.info(f"[{sp}] 1a suelo agrupado vs no agrupado ({args.floor_repeats} réplicas)")
            r["floor_grouping"] = Cal.floor_grouping(va, te, args.floor_n, args.floor_repeats, cfg["seed"], k,
                                                     args.kid_subsets, with_cmmd=sp == "clip")
        if "1c" not in args.skip:
            src = {"floor": (va[0], va[1])}
            for m, d in models.items():
                f, y, _ = Fe.synthetic_features(cfg, d, sp, device="cpu", cache_only=True)
                src[m] = (f.astype(np.float32), y)
            log.info(f"[{sp}] 1c barrido de n ({len(src)} fuentes)")
            t1 = time.perf_counter()

            def prog(done, tot, sp=sp, t1=t1):
                if done % 10 == 0 or done == tot:
                    el = time.perf_counter() - t1
                    log.info(f"[{sp}] 1c réplica {done}/{tot} ({el / 60:.1f} min; quedan ≈"
                             f"{el / done * (tot - done) / 60:.0f} min)")

            sw = Cal.n_sweep((te[0], te[1]), src, args.ns, args.repeats, cfg["seed"], k, args.kid_subsets,
                             with_cmmd=sp == "clip", progress=prog)
            np.savez_compressed(out_p.parent / f"{out_p.stem}_sweep_{sp}.npz", ns=np.array(sw["ns"]),
                                sources=np.array(sw["sources"]),
                                **{f"v_{m}": v for m, v in sw["values"].items()},
                                **{f"pc_{m}": v for m, v in sw["per_class"].items()})
            sweeps[sp] = sw
            r["sweep"] = Cal.sweep_summary(sw)
            r["sweep"]["n_eff"] = sw["n_eff"]
            r["floor_ratios"] = Cal.floor_ratios(sw)
        r["seconds"] = time.perf_counter() - t0
        out["spaces"][sp] = r
        save_json(out, out_p)  # guardado incremental
        log.info(f"[{sp}] hecho en {r['seconds'] / 60:.1f} min")
    add_rank_stability(out, out_p, sweeps)
    save_json(out, out_p)
    log.info(f"guardado {out_p}")
    report(out)


def load_sweep(npz: Path) -> dict:
    z = np.load(npz)
    return {"ns": z["ns"].tolist(), "sources": z["sources"].tolist(),
            "values": {m: z[f"v_{m}"] for m in Cal.METRICS if f"v_{m}" in z.files}}


def add_rank_stability(out: dict, out_p: Path, sweeps: dict) -> None:
    """1d con todos los espacios de ``out`` (los ya cargados en ``sweeps`` y los npz junto a ``out_p``)."""
    for sp in out["spaces"]:
        npz = out_p.parent / f"{out_p.stem}_sweep_{sp}.npz"
        if sp not in sweeps and npz.exists():
            sweeps[sp] = load_sweep(npz)
    if sweeps and len({tuple(s["sources"]) for s in sweeps.values()}) == 1 and len(out["models"]) >= 2:
        out["rank_stability"] = {m: Cal.rank_stability(sweeps, m) for m in Cal.METRICS if m != "cmmd"}
        # concordancia entre espacios con la métrica principal de cada uno (FID; CMMD en CLIP)
        out["rank_stability"]["primary"] = Cal.rank_stability(sweeps, {s: Cal.PRIMARY.get(s, "fid")
                                                                        for s in sweeps})


MERGE_KEYS = ("type", "config", "group_col", "ns", "repeats", "models", "syn_dirs")


def merge(inputs: list[str], out_p: Path) -> None:
    """Junta salidas de un proceso por espacio (``--spaces X --out <stem>_X.json``) en ``out_p``: copia los npz a
    ``<out_stem>_sweep_<espacio>.npz`` y calcula 1d con todos los espacios. Exige el mismo protocolo."""
    import shutil

    out = None
    for p in map(Path, inputs):
        r = json.loads(p.read_text(encoding="utf-8"))
        if out is None:
            out = {k: r.get(k) for k in MERGE_KEYS} | {"spaces": {}, "merged_from": []}
        bad = [k for k in MERGE_KEYS if r.get(k) != out[k]]
        if bad:
            raise ValueError(f"{p}: protocolo distinto en {bad}")
        for sp, v in r.get("spaces", {}).items():
            if sp in out["spaces"]:
                raise ValueError(f"espacio {sp} repetido ({p})")
            src = p.parent / f"{p.stem}_sweep_{sp}.npz"
            if "sweep" in v:
                if not src.exists():
                    raise FileNotFoundError(src)
                dst = out_p.parent / f"{out_p.stem}_sweep_{sp}.npz"
                if src.resolve() != dst.resolve():
                    shutil.copyfile(src, dst)
            out["spaces"][sp] = v
        out["merged_from"].append(str(p))
    add_rank_stability(out, out_p, {})
    save_json(out, out_p)
    log.info(f"fusionado {list(out['spaces'])} → {out_p}")
    report(out)


def report(out: dict) -> None:
    for sp, r in out["spaces"].items():
        fg = r.get("floor_grouping")
        if fg:
            p = fg["paired"]["testA_vs_testB_ungrouped_minus_val"]["mean_official"]["fid"]
            g = fg["paired"]["testA_vs_testB_grouped_minus_val"]["mean_official"]["fid"]
            print(f"[{sp}] FID intra: no agrupado/val = {p['ratio_mean']:.3f}, agrupado-en-test/val = "
                  f"{g['ratio_mean']:.3f}")
    rs = out.get("rank_stability", {}).get("fid")
    if rs:
        print("n estable (τ≥0.8):", rs["stable_n"])


if __name__ == "__main__":
    main()
