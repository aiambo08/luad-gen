"""Prueba downstream: clasificador entrenado en real-train vs real-train + sintéticos, test real.

    python scripts/downstream.py --syn DIR --model-name ldm [--mode rebalance|fixed] [--n-syn-per-class 200]
                                 [--seeds 0 1 2] [--time-budget 5]

* Baseline (sin sintéticos) = sobremuestreo real (muestreo balanceado por clase) + aumentos
  clásicos (diedral + color jitter); se cachea en results/downstream_real_baseline_{arch}.json
  y se reutiliza para todos los generadores (mismas semillas y configuración).
* ``rebalance``: a cada clase c se añaden min(n_max - n_c, n_syn_c) sintéticos (n_max = clase
  mayoritaria de train); ``fixed``: min(N, n_syn_c) sintéticos por clase.
* Mismo protocolo en ambos brazos (muestreo balanceado, early stopping en val real, test real).
Salida: results/downstream_{model}.json con mean±std (3 semillas) de macro-F1, balanced
accuracy y recall por clase, y Δ respecto al baseline.

Etapa 4 (docs/PLAN_ETAPA4.md, línea 3):
* ``--real-frac f``: el train real es el subconjunto anidado f (splits_subsets.json); val/test no cambian.
* ``--syn-ratio r``: sintéticos por clase = round(r · n_c real) (sustituye al rebalanceo).
* ``--syn-only``: entrena solo con sintéticos (por defecto r = 1, la misma distribución de clases que el real).
* ``--seeds 0 1 2 3 4``.
* Siempre se guardan las predicciones por parche de test (``results/downstream_preds/*.npz``) para el
  bootstrap agrupado (scripts/grouped_bootstrap.py).
Los nombres de salida llevan sufijos (``_f10``, ``_s5``, ``_r1``, ``_synonly``) cuando el protocolo no es el de
la Etapa 1/2, para no sobrescribir resultados ya publicados.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # consola cp1252 en Windows

import numpy as np  # noqa: E402

from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval.runner import save_json  # noqa: E402
from luadgen.utils.common import CLASSES, OFFICIAL, append_jsonl, get_logger, load_config, seed_everything  # noqa: E402

log = get_logger("downstream")
KEYS = ("macro_f1", "macro_f1_official", "balanced_accuracy", "accuracy")


def run_arm(xtr, ytr, xva, yva, xte, yte, seeds, args, logf, tag, preds_path: Path | None = None):
    from luadgen.eval.classifier import classification_metrics, predict_logits, train_classifier

    runs, preds = [], []
    for s in seeds:
        seed_everything(s)
        model, hist = train_classifier(xtr, ytr, xva, yva, arch=args.arch, batch_size=args.batch_size,
                                       max_epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
                                       patience=args.patience, time_budget_min=args.time_budget, seed=s,
                                       device=args.device,
                                       log_fn=lambda r: append_jsonl(logf, {"arm": tag, "seed": s, **r}))
        pred = predict_logits(model, xte, device=args.device).argmax(1)
        preds.append(np.asarray(pred, dtype=np.int8))
        m = classification_metrics(yte, pred)
        m["seed"], m["train_seconds"], m["best_epoch"] = s, hist["train_seconds"], hist["best_epoch"]
        log.info(f"[{tag}] seed {s}: macroF1 {m['macro_f1']:.4f} balAcc {m['balanced_accuracy']:.4f}")
        runs.append(m)
        del model
    if preds_path is not None:
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(preds_path, y_true=np.asarray(yte, np.int8), preds=np.stack(preds),
                            seeds=np.asarray(seeds, np.int64))
    return {"runs": runs, "agg": aggregate(runs), "n_train_per_class": {c: int((ytr == i).sum()) for i, c in enumerate(CLASSES)}}


def aggregate(runs):
    agg = {}
    for k in KEYS:
        v = np.array([r[k] for r in runs], float)
        agg[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    agg["recall"] = {}
    for c in CLASSES:
        v = np.array([np.nan if r["recall"][c] is None else r["recall"][c] for r in runs], float)
        agg["recall"][c] = None if np.isnan(v).all() else {"mean": float(np.nanmean(v)),
                                                            "std": float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0}
    return agg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", default=None)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--mode", default="rebalance", choices=["rebalance", "fixed"])
    ap.add_argument("--real-frac", type=float, default=1.0, help="subconjunto anidado del train real")
    ap.add_argument("--syn-ratio", type=float, default=None, help="sintéticos por clase = r · n_c real")
    ap.add_argument("--syn-only", action="store_true", help="entrena solo con sintéticos")
    ap.add_argument("--n-syn-per-class", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--time-budget", type=float, default=5.0, help="minutos por entrenamiento")
    ap.add_argument("--recompute-baseline", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    Fe.set_hf_home(cfg)
    import torch

    torch.backends.cudnn.benchmark = True
    res_dir = Path(cfg["paths"]["results"])
    logf = Path(cfg["paths"]["logs"]) / "downstream" / "metrics.jsonl"

    # memmap siempre: con brazos sintéticos el train real solo se copia una vez dentro de xaug (ahorra RAM;
    # mismos valores). Si hay que entrenar el baseline al 100 %, se carga en RAM más abajo como antes.
    xtr, ytr = Fe.load_real_split(cfg, "train", mmap=True)
    if args.real_frac < 1.0:
        from luadgen.data.dataset import resolve_patch_dir
        from luadgen.data.subsets import load_subset_indices

        sub = load_subset_indices(resolve_patch_dir(cfg["paths"]["cache"]), args.real_frac)
        xtr, ytr = np.ascontiguousarray(xtr[sub]), ytr[sub]
        log.info(f"train real = subconjunto {args.real_frac:.2f}: {len(sub)} parches "
                 f"{np.bincount(ytr, minlength=len(CLASSES)).tolist()}")
    xva, yva = Fe.load_real_split(cfg, "val", mmap=False)
    xte, yte = Fe.load_real_split(cfg, "test", mmap=False)
    proto = {k: getattr(args, k) for k in ("arch", "epochs", "steps_per_epoch", "batch_size", "patience",
                                           "time_budget", "seeds")}
    # Sufijo de protocolo: vacío para el de la Etapa 1/2 (100 % real, semillas 0 1 2) → mismos ficheros.
    suffix = ""
    if args.real_frac < 1.0:
        proto["real_frac"] = args.real_frac
        suffix += f"_f{round(args.real_frac * 100):d}"
    if list(args.seeds) != [0, 1, 2]:
        suffix += f"_s{len(args.seeds)}"
    preds_dir = res_dir / "downstream_preds"

    base_f = res_dir / f"downstream_real_baseline_{args.arch}{suffix}.json"
    base = json.loads(base_f.read_text()) if base_f.exists() and not args.recompute_baseline else None
    if base is None or base.get("protocol") != proto:
        log.info("entrenando baseline real (sobremuestreo + aumentos clásicos)")
        xtr = np.ascontiguousarray(xtr)  # en RAM, como antes
        base = {"type": "downstream_baseline", "protocol": proto,
                **run_arm(xtr, ytr, xva, yva, xte, yte, args.seeds, args, logf, "real" + suffix,
                          preds_path=preds_dir / f"real_baseline_{args.arch}{suffix}.npz")}
        save_json(base, base_f)
    if args.syn is None:
        print(json.dumps(base["agg"], indent=1))
        return

    name = args.model_name or Path(args.syn).name
    from luadgen.eval.features import list_synthetic

    paths, sy = list_synthetic(args.syn)
    counts = np.bincount(ytr, minlength=len(CLASSES))
    rng = np.random.default_rng(1234)
    sel = []
    ratio = args.syn_ratio if args.syn_ratio is not None else (1.0 if args.syn_only else None)
    if ratio is not None:
        mode = f"ratio{ratio:g}"
    else:
        mode = args.mode
    for ci in range(len(CLASSES)):
        pool = np.flatnonzero(sy == ci)
        if ratio is not None:
            want = int(round(ratio * counts[ci]))
        else:
            want = max(0, counts.max() - counts[ci]) if args.mode == "rebalance" else args.n_syn_per_class
        if want > len(pool):
            log.warning(f"clase {CLASSES[ci]}: se piden {want} sintéticos y solo hay {len(pool)}")
        want = min(want, len(pool))
        sel.append(rng.choice(pool, want, replace=False) if want else np.array([], int))
    sel = np.sort(np.concatenate(sel)).astype(int)
    ys = sy[sel]
    log.info(f"sintéticos añadidos por clase: {dict(zip(CLASSES, np.bincount(ys, minlength=len(CLASSES)).tolist()))}")
    # Igual que np.concatenate([xtr, load_images(sel)]) pero sin tener a la vez xtr, xs y xaug en RAM:
    # se reserva xaug una vez y los PNG se escriben directamente en su sitio (mismo orden → arrays idénticos).
    n0 = 0 if args.syn_only else len(xtr)
    xaug = np.empty((n0 + len(sel),) + xtr.shape[1:], np.uint8)
    if n0:
        xaug[:n0] = xtr
    from concurrent.futures import ThreadPoolExecutor

    def _put(j):
        xaug[n0 + j] = Fe._load_png(paths[sel[j]])

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(_put, range(len(sel))))
    del xtr
    if args.syn_only:
        yaug = ys
        arm_tag = f"syn-only:{name}"
    else:
        yaug = np.concatenate([ytr, ys])
        arm_tag = f"real+{name}"
    out_suffix = suffix + (f"_r{ratio:g}" if ratio is not None else "") + ("_synonly" if args.syn_only else "")
    arm = run_arm(xaug, yaug, xva, yva, xte, yte, args.seeds, args, logf, arm_tag + out_suffix,
                  preds_path=preds_dir / f"{name}{out_suffix}.npz")
    delta = {k: arm["agg"][k]["mean"] - base["agg"][k]["mean"] for k in KEYS}
    delta["recall"] = {c: (arm["agg"]["recall"][c]["mean"] - base["agg"]["recall"][c]["mean"])
                       if arm["agg"]["recall"][c] and base["agg"]["recall"][c] else None for c in CLASSES}
    out = {"type": "downstream", "model_name": name, "syn_dir": str(Path(args.syn).resolve()), "mode": mode,
           "real_frac": args.real_frac, "syn_only": bool(args.syn_only),
           "protocol": proto, "n_syn_added": {c: int((ys == i).sum()) for i, c in enumerate(CLASSES)},
           "baseline": base["agg"], "real_plus_syn": arm, "delta": delta}
    save_json(out, Path(args.out) if args.out else res_dir / f"downstream_{name}{out_suffix}.json")
    log.info(f"ΔmacroF1 = {delta['macro_f1']:+.4f}; Δrecall = {delta['recall']}")


if __name__ == "__main__":
    from luadgen.utils.common import gpu_lock

    with gpu_lock("eval_downstream"):  # serializa la GPU entre agentes (OOM en vez de spill a RAM compartida)
        main()
