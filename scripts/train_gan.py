"""Entrena la GAN condicional de 1 paso (Projected GAN, FastGAN-lite G) en píxeles 256×256.

Ejemplo (presupuesto de reloj):
  C:/Users/niaib/luad_work/env/python.exe scripts/train_gan.py --config configs/gan.yaml --max-minutes 180
Reanudar con presupuesto acumulado:
  ... --resume --total-minutes 360
Smoke test (datos aleatorios, sin checkpoints):
  ... --random-data 512 --max-steps 200 --no-preview --no-ckpt --name gan_smoke

Salidas: {logs}/gan/metrics.jsonl, {logs}/gan/samples_kimg*.png,
{ckpt}/gan/{ema,G,D}.safetensors + train_state.pt + config.json.

Por qué no StyleGAN2-ADA (comprobado en esta máquina, 2026-10-31):
  - `where cl` → no encontrado en PATH. Hay MSVC 14.50 (VS 18 Community) y 14.29 (BuildTools 2019)
    instalados, pero NO hay CUDA toolkit (sin nvcc, sin CUDA_PATH); torch 2.11+cu128 solo trae
    el runtime. Las custom ops (bias_act, upfirdn2d, filtered_lrelu) se compilan con nvcc → no
    compilables sin instalar el toolkit 12.8 (~3 GB) y además MSVC 14.50 no está en la lista de
    compiladores soportados por nvcc 12.8 (requeriría -allow-unsupported-compiler).
  - Sin ops: stylegan2-ada cae a la implementación "ref" (lenta: [E] 35–60 s/kimg en la 4060 →
    150–250 kimg en 2.5 h) y su grid_sample_gradfix no soporta doble backward en torch 2.x
    (R1 + ADA geométrica rompe); stylegan3 lanza excepción sin cl.exe (sin fallback).
  → Projected GAN (PyTorch puro, converge en pocas GPU-h) como GAN principal.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from luadgen.models.gan.trainer import train_main  # noqa: E402

if __name__ == "__main__":
    train_main(str(Path(__file__).resolve().parents[1] / "configs" / "gan.yaml"))
