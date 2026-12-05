"""Entrena el clasificador de patrones (proxy de experto) sobre parches REALES de train.

    python scripts/train_classifier.py [--arch resnet18|convnext_tiny] [--time-budget 20] [--name classifier]

Guarda {ckpt}/classifier/{name}.safetensors + .json (config, val y test) y
results/classifier_{name}.json; log por época en {logs}/classifier/metrics.jsonl.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # consola cp1252 en Windows

import numpy as np  # noqa: E402

from luadgen.eval import features as Fe  # noqa: E402
from luadgen.eval.runner import save_json  # noqa: E402
from luadgen.utils.common import append_jsonl, get_logger, load_config, seed_everything  # noqa: E402

log = get_logger("train_classifier")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--name", default="classifier")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--time-budget", type=float, default=20.0, help="minutos")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    Fe.set_hf_home(cfg)
    seed = cfg["seed"] if args.seed is None else args.seed
    seed_everything(seed)
    import torch

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from luadgen.eval.classifier import classification_metrics, predict_logits, save_classifier, train_classifier

    t0 = time.perf_counter()
    xtr, ytr = Fe.load_real_split(cfg, "train", mmap=False)
    xva, yva = Fe.load_real_split(cfg, "val", mmap=False)
    xte, yte = Fe.load_real_split(cfg, "test", mmap=True)
    log.info(f"datos: train {len(ytr)} val {len(yva)} test {len(yte)} (carga {time.perf_counter() - t0:.1f}s)")
    logf = Path(cfg["paths"]["logs"]) / "classifier" / "metrics.jsonl"
    model, hist = train_classifier(xtr, ytr, xva, yva, arch=args.arch, batch_size=args.batch_size, lr=args.lr,
                                   max_epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
                                   patience=args.patience, time_budget_min=args.time_budget, seed=seed,
                                   device=args.device, log_fn=lambda r: append_jsonl(logf, {"name": args.name, **r}))
    pred = predict_logits(model, xte, device=args.device).argmax(1)
    test = classification_metrics(yte, pred)
    log.info(f"TEST macroF1 {test['macro_f1']:.4f} (oficial {test['macro_f1_official']:.4f}) "
             f"balAcc {test['balanced_accuracy']:.4f} recall {test['recall']}")
    ck = Path(cfg["paths"]["ckpt"]) / "classifier" / f"{args.name}.safetensors"
    save_classifier(model, ck, extra={"val": hist.get("best_val"), "test": test, "train_seconds": hist["train_seconds"],
                                      "config": hist["config"]})
    save_json({"type": "classifier", "name": args.name, "ckpt": str(ck), "test": test, "history": hist},
              Path(cfg["paths"]["results"]) / f"classifier_{args.name}.json")
    log.info(f"guardado {ck}")


if __name__ == "__main__":
    from luadgen.utils.common import gpu_lock

    with gpu_lock("eval_train_classifier"):  # serializa la GPU entre agentes (OOM en vez de spill a RAM compartida)
        main()
