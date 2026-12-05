# Reproducibilidad y determinismo — LUAD-Gen

Qué se puede reproducir, con qué garantías y qué no. Complementa `docs/security_review.md` §5.

## 1. Entorno

- Python 3.11.18, Windows 11, driver NVIDIA 591.59, GPU RTX 4060 Laptop (8 GB, sm_89).
- Versiones exactas en `requirements-lock.txt` (idéntico a `pip freeze` del entorno usado; `torch==2.11.0+cu128`,
  `torchvision==0.26.0+cu128`, `diffusers==0.42.1`, `clean-fid==0.1.35`, `prdc==0.2`, `numba==0.68.1`, …).
- Instalación:
  ```bash
  pip install -r requirements-lock.txt     # incluye --extra-index-url cu128 y `-e .`
  ```
- Sin CUDA toolkit (no hay `nvcc`): todo el código es PyTorch puro, sin extensiones compiladas.

## 2. Semillas

| Fase | Semilla | Dónde |
|---|---|---|
| Split train/val/test | `seed: 1234` (`configs/default.yaml`) | registrada en `{cache}/patches/splits.json` |
| Entrenamiento LDM/Flow/DiT | `seed` del config (1234) + `torch.Generator` propio del muestreador de lotes | `train_utils.train_main` |
| Entrenamiento GAN | `seed` del config / `--seed` | `gan/trainer.py` (estado RNG de NumPy guardado en `train_state.pt`) |
| Muestreo | `scripts/sample.py --seed` (def. 0) → `torch.Generator` | `sampling_profile.json` |
| Clasificador / downstream | `--seed` / semillas 0, 1, 2 | `results/classifier_*.json`, `results/downstream_*.json` |
| Evaluación (PRDC, KID, bootstrap) | `seed` del config | `results/{model}.json` (protocolo) |

`seed_everything(seed)` fija `random`, NumPy, `PYTHONHASHSEED` y `torch` (CPU + CUDA).
Los checkpoints guardan además el estado RNG de torch/CUDA en `train_state.pt` para reanudar (`--resume`).

## 3. Determinismo: reproducible en distribución, no bit a bit

El entrenamiento prioriza velocidad (eje de aceleración del proyecto):

| Ajuste | Valor en entrenamiento | Efecto |
|---|---|---|
| `torch.backends.cuda.matmul.allow_tf32` / `cudnn.allow_tf32` | `True` | matmul/conv FP32 con mantisa de 10 bits |
| `torch.set_float32_matmul_precision` | `"high"` | idem |
| `torch.backends.cudnn.benchmark` | `True` (LDM/Flow/DiT); `False` en GAN (`cudnn_benchmark` en `gan.yaml`) | el algoritmo de conv se elige por autotuning → puede variar entre ejecuciones |
| AMP | `bf16` autocast | redondeo distinto al FP32 |
| `seed_everything(deterministic=...)` | `False` | no se activa `cudnn.deterministic` |
| Atomics en backward (scatter/índices, atención) | no deterministas en CUDA | sumas en distinto orden |
| Parada | por reloj (`--max-minutes 150`) | el nº de pasos depende de la velocidad de la máquina |

Consecuencias:
- Dos entrenamientos con la misma semilla **no** dan pesos idénticos; sí dan modelos estadísticamente
  equivalentes (mismas curvas de pérdida dentro del ruido). Con presupuesto de reloj, otra GPU hará otro nº de pasos;
  para reproducir exactamente el nº de pasos usar `--max-steps` con el valor registrado en `config.json` (`step`) del checkpoint.
- El **muestreo** con un checkpoint dado y la misma `--seed`, batch y dtype es repetible en la misma máquina salvo
  diferencias de redondeo en bf16; los PNG pueden diferir en algún nivel de gris entre GPUs.
- La **evaluación** desactiva TF32 en la búsqueda de vecino más cercano del DCR (`luadgen/eval/metrics.py`) para que el
  argmin sea fiable; la ruta de FID en memoria reproduce clean-fid (|ΔFID| = 7e-4, `results/verify_cleanfid.json`).
- El pipeline de **datos** (tiling, pureza, dedup) es determinista en CPU (verificado: resultados idénticos con 1–28 procesos
  en `bench/bench_tiling.py`).

Para un entrenamiento determinista (más lento, no usado en los resultados) habría que poner
`seed_everything(seed, deterministic=True)`, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
TF32 desactivado y `--max-steps` en lugar de minutos.

## 4. Manifiestos

- `{cache}/patches/splits.json`: casos (DaNNN) de cada split, SHA256 por lista, semilla, método
  (split estratificado por grupos), `disjoint_by_case_id: true`, `patient_disjoint_guaranteed: false`.
- `{cache}/patches/stats.json`: nº de parches por clase/split y tiempos de cada fase.
- `{cache}/latents/{split}_latents_meta.json`: estadísticas de normalización por canal (de **train**), copiadas a `config.json` de cada checkpoint.
- Checkpoint `{ckpt}/{name}/`: `ema.safetensors` (pesos de muestreo), `model.safetensors`, `train_state.pt` (solo para reanudar),
  `config.json` (arquitectura, objetivo, stats de latente, paso) y `run_config.json` (config completa del entrenamiento).
- Logs `{logs}/{name}/`: `metrics.jsonl`, `train.log`, `run_config.json`, previsualizaciones.

## 5. Uso de la GPU (`gpu_lock`)

Toda sección CUDA va dentro de `with luadgen.utils.common.gpu_lock("owner"):`:
- cerrojo inter-proceso sobre `C:/Users/niaib/luad_work/gpu.lock` (`msvcrt` en Windows, `fcntl` en POSIX; ruta configurable con `LUAD_GPU_LOCK`);
- escribe `gpu.owner` con proceso y hora;
- limita el asignador a 0.92 de la VRAM para que un exceso dé OOM en lugar de desbordarse a memoria compartida WDDM (ralentiza >50×);
- desactivable con `LUAD_GPU_LOCK_DISABLE=1` (tests).

Los entrenamientos se lanzan en serie con `scripts/run_training_queue.sh` (mismo presupuesto de reloj por modelo).

## 6. Seguridad de la carga

Pesos en `safetensors`; `torch.load(..., weights_only=True)` solo para `train_state.pt`; scripts ejecutados con `python -I`.
