"""CLI: construye el dataset de parches de ANORAK en ``{cache}/patches``.

    python scripts/build_dataset.py [--config configs/default.yaml] [--workers 28] [--limit N]

Salidas: ``{split}_images.npy``, ``{split}_meta.csv``, ``splits.json``, ``stats.json``
y la vista previa ``report/figures/data_preview.png``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from luadgen.data.build_dataset import build  # noqa: E402
from luadgen.utils.common import load_config, seed_everything  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML de configuración (por defecto configs/default.yaml)")
    ap.add_argument("--workers", type=int, default=None, help="procesos del pool (por defecto os.cpu_count())")
    ap.add_argument("--out", default=None, help="directorio de salida (por defecto {cache}/patches)")
    ap.add_argument("--preview", default=str(ROOT / "report" / "figures" / "data_preview.png"))
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="procesar sólo las N primeras imágenes (depuración)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    build(cfg, workers=args.workers, out_dir=args.out,
          preview_png=None if args.no_preview else args.preview, limit=args.limit)


if __name__ == "__main__":
    main()
