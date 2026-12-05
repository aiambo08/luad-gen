"""Subconjuntos anidados del train por grupos DaNNN (Etapa 4, líneas 2 y 3b).

    python scripts/build_subsets.py [--fracs 0.10 0.25 0.50] [--seed 1234]

Escribe ``{cache}/patches/splits_subsets.json`` y una copia en ``results/splits_subsets.json``.
Val y test no cambian.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from luadgen.data.dataset import resolve_patch_dir  # noqa: E402
from luadgen.data.subsets import DEFAULT_FRACS, SUBSETS_FILE, write_subsets  # noqa: E402
from luadgen.utils.common import load_config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", type=float, nargs="+", default=list(DEFAULT_FRACS))
    ap.add_argument("--seed", type=int, default=None, help="por defecto, la del config (1234)")
    ap.add_argument("--k-candidates", type=int, default=5)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    patch_dir = resolve_patch_dir(cfg["paths"]["cache"])
    doc = write_subsets(patch_dir, cfg["classes"], a.fracs, int(a.seed if a.seed is not None else cfg["seed"]),
                        a.k_candidates)
    res = Path(cfg["paths"]["results"])
    res.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(patch_dir / SUBSETS_FILE, res / SUBSETS_FILE)
    for k, s in doc["subsets"].items():
        print(f"f={k}: {s['n_cases']} grupos, {s['n_patches']} parches ({s['frac_patches']:.3f})")
        for c in cfg["classes"]:
            print(f"   {c:15s} {s['n_patches_by_class'][c]:5d}  frac {s['frac_by_class'][c]:.3f}  "
                  f"grupos {s['n_groups_by_class'][c]}")


if __name__ == "__main__":
    main()
