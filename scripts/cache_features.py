"""Precalcula (GPU) y cachea features reales y sintéticas para la línea 1 de la Etapa 4 (calibration.py solo lee
cachés). Reutiliza ``real_features``/``synthetic_features`` (mismas firmas de caché que la evaluación).

    python scripts/cache_features.py --spaces clip --splits val test
    python scripts/cache_features.py --spaces inception dinov2 phikon clip --syn C:/Users/niaib/luad_work/samples/flow_v2_cal400
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from luadgen.eval import features as Fe  # noqa: E402
from luadgen.utils.common import get_logger, gpu_lock, load_config  # noqa: E402

log = get_logger("cache_features")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--spaces", nargs="+", required=True)
    ap.add_argument("--splits", nargs="*", default=[])
    ap.add_argument("--syn", nargs="*", default=[], help="dirs {dir}/{clase}/*.png")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    Fe.set_hf_home(cfg)
    for sp in args.spaces:
        for split in args.splits:
            t0 = time.perf_counter()
            f, _ = Fe.real_features(cfg, split, sp, args.device)
            log.info(f"[{sp}] real {split}: {f.shape} ({time.perf_counter() - t0:.0f}s)")
        for d in args.syn:
            t0 = time.perf_counter()
            f, _, _ = Fe.synthetic_features(cfg, d, sp, args.device)
            log.info(f"[{sp}] syn {Path(d).name}: {f.shape} ({time.perf_counter() - t0:.0f}s)")
        Fe._EXTRACTOR_CACHE.clear()  # libera VRAM antes del siguiente codificador
        import torch

        torch.cuda.empty_cache()


if __name__ == "__main__":
    with gpu_lock("cache_features"):
        main()
