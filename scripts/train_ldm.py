"""Entrena LDM-DDPM (UNet, v-prediction, schedule scaled_linear, Min-SNR γ=5) sobre latentes precomputados.

Ejemplo:
  C:/Users/niaib/luad_work/env/python.exe scripts/train_ldm.py --config configs/ldm.yaml --max-minutes 240
Reanudar (presupuesto acumulado): ... --resume --total-minutes 480
Smoke test: ... --random-latents 4096 --max-steps 200 --no-preview --name ldm_smoke
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from luadgen.models.train_utils import train_main  # noqa: E402

if __name__ == "__main__":
    train_main(str(Path(__file__).resolve().parents[1] / "configs" / "ldm.yaml"))
