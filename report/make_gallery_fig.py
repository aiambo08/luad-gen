"""Figura de galería del paper: filas = patrones, columnas = modelos x K muestras.

Usa las K PRIMERAS muestras (0000.png, 0001.png, ...) de cada carpeta de test, sin selección manual.
Solo sintéticos (no se difunden parches reales de ANORAK).

    python report/make_gallery_fig.py --samples C:/Users/niaib/luad_work/samples --out report/figures/gallery_models.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

CLASSES = ["lepidic", "acinar", "papillary", "micropapillary", "solid", "cribriform"]
CLASS_ES = ["Lepídico", "Acinar", "Papilar", "Micropapilar", "Sólido", "Cribiforme"]
MODELS = [("ldm", "LDM"), ("flow_v2", "FM-UNet v2"), ("dit_v2", "DiT v2"), ("gan_v2", "GAN v2")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--px", type=int, default=160, help="lado de cada miniatura")
    a = ap.parse_args()

    ncol = len(MODELS) * a.k
    fig, axes = plt.subplots(len(CLASSES), ncol, figsize=(ncol * 0.62 + 0.5, len(CLASSES) * 0.62 + 0.35))
    for r, cls in enumerate(CLASSES):
        for m, (mdir, _) in enumerate(MODELS):
            for j in range(a.k):
                ax = axes[r, m * a.k + j]
                img = Image.open(a.samples / mdir / cls / f"{j:04d}.png").convert("RGB")
                ax.imshow(img.resize((a.px, a.px), Image.LANCZOS))
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if m * a.k + j == 0:
                    ax.set_ylabel(CLASS_ES[r], fontsize=7, rotation=90, labelpad=2)
                if r == 0 and j == a.k // 2:
                    ax.set_title(MODELS[m][1], fontsize=8, pad=3)
    plt.subplots_adjust(left=0.035, right=0.995, top=0.95, bottom=0.005, wspace=0.03, hspace=0.03)
    # separadores verticales entre modelos
    for m in range(1, len(MODELS)):
        x0 = axes[0, m * a.k - 1].get_position().x1
        x1 = axes[0, m * a.k].get_position().x0
        fig.add_artist(plt.Line2D([(x0 + x1) / 2] * 2, [0.005, 0.95], color="white", lw=2.5))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300, pil_kwargs={"quality": 88})
    print("ok", a.out)


if __name__ == "__main__":
    main()
