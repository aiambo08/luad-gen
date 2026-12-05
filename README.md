# LUAD-Gen — generación condicionada de patrones de crecimiento de LUAD

Generadores profundos **condicionados por patrón** que sintetizan parches H&E de 256×256 px a 0.5 µm/px
(≈20×) de los patrones de crecimiento del adenocarcinoma de pulmón (LUAD), entrenados en GPU sobre el
dataset ANORAK, para rebalancear biobancos y entrenar clasificadores. Proyecto de la asignatura
APMD (Aceleradores), UPM. Autor: Aibo Ni.

- **Clases** (índice del modelo): `0 lepídico · 1 acinar · 2 papilar · 3 micropapilar · 4 sólido · 5 cribiforme`.
  Las 5 primeras son las oficiales; cribiforme (alto grado, IASLC 2020) se genera como clase extra y
  todas las métricas se reportan también solo sobre las 5 oficiales.
- **Modelos** (mismo split y mismo presupuesto de reloj, 150 min de GPU cada uno):
  LDM-DDPM, Flow Matching (misma UNet), DiT-S/2 con Flow Matching y una GAN de 1 paso (Projected GAN), más tres
  versiones v2 pre-registradas (FM-UNet v2, DiT v2 con REPA, GAN v2 con LeCam) con WSD, `torch.compile` y autoguía.
- **Evaluación**: FID intra-clase y global, precision/recall de manifold (k=5), DCR relativo, más KID,
  density/coverage, accuracy condicional de un clasificador real y prueba *downstream*, siempre frente a un suelo
  real-vs-real al mismo n y en varios espacios (Inception, DINOv2, Phikon, CLIP-CMMD, H-optimus-0).
- **Etapa 4 (pre-registrada, split por lámina)**: calibración de la evaluación, autoguía frente a la cantidad de
  datos (10/25/50/100 %) con parada temprana en val, y utilidad *downstream* con pocos datos.
- **Aceleración**: benchmarks CPU (NumPy / Numba / multiprocessing) y GPU (bf16, TF32, `channels_last`,
  `torch.compile`, latentes precomputados en GPU, solvers de pocos pasos).
- **Informe**: [`report/paper.pdf`](report/paper.pdf) (fuente `report/paper.tex`, 14 págs.).

> Estado y tareas pendientes: [`docs/STATUS.md`](docs/STATUS.md). Contratos entre módulos:
> [`docs/INTERFACES.md`](docs/INTERFACES.md). Decisiones con fuentes: [`docs/research_notes.md`](docs/research_notes.md).

## Estructura

```
luad-gen/
├── configs/          default.yaml (rutas, datos, eval) + ldm/flow/dit/dit_b/gan.yaml (heredan con `base:`)
├── src/luadgen/
│   ├── data/         tiling, pureza (summed-area tables, Numba), filtros, dedup, split, PatchDataset
│   ├── models/       VAE, UNet DDPM, Flow Matching, DiT, GAN (gan/), bucle de entrenamiento común
│   ├── eval/         features (Inception clean-fid, Phikon, DINOv2), FID/KID/PRDC/DCR, clasificador
│   └── utils/        config, semillas, logger, gpu_lock
├── scripts/          CLIs: dataset, latentes, entrenamiento, muestreo, evaluación, downstream, agregación
├── bench/            bench_tiling.py (CPU) y bench_sampling.py (GPU)
├── tests/            pytest (CPU; tests GPU opcionales)
├── results/          métricas JSON/CSV/MD (sin imágenes reales)
├── gallery/          galería de sintéticos (200 por clase)
├── report/           paper.tex (IEEEtran, español) + figuras
└── docs/             STATUS, INTERFACES, research_notes, security_review, REPRODUCIBILITY
```

Los datos pesados (parches, latentes, features, checkpoints, logs, entorno) viven **fuera** del repositorio,
en `C:/Users/niaib/luad_work` (`paths.*` en `configs/default.yaml`), porque el proyecto está en OneDrive.

## Instalación

Probado en Windows 11, Python 3.11.18, RTX 4060 Laptop 8 GB, driver 591.59. No requiere CUDA toolkit ni compilador
(todo es PyTorch puro).

```bash
conda create -p C:/Users/niaib/luad_work/env python=3.11
C:/Users/niaib/luad_work/env/python.exe -m pip install -r requirements-lock.txt
#   requirements-lock.txt ya incluye --extra-index-url https://download.pytorch.org/whl/cu128
#   (torch==2.11.0+cu128) e instala este paquete en modo editable (-e .)
C:/Users/niaib/luad_work/env/python.exe -m pytest -q        # suite CPU
```

En otra máquina basta con cambiar `paths.work/cache/ckpt/logs` en `configs/default.yaml`
y, si se quiere, la ruta del cerrojo de GPU con la variable `LUAD_GPU_LOCK`.
Ejecutar los scripts con `python -I` (modo aislado). Detalles de versiones, semillas y determinismo en
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Datos

ANORAK (Pan et al., Zenodo [10.5281/zenodo.10016027](https://doi.org/10.5281/zenodo.10016027)), uso académico no comercial.
Colocar el contenido descargado de forma que existan:

```
<raíz del proyecto>/LUAD/anorakGradingData/10016027/trainset/image/*.png|jpg   (crops ≤2000×2000 a ×20)
<raíz del proyecto>/LUAD/anorakGradingData/10016027/trainset/mask/*.mat        (clave `mask`, uint8)
```

(rutas `paths.raw_images` / `paths.raw_masks`, relativas a `luad-gen/`).

Decisiones verificadas (ver `docs/research_notes.md` §0–1):

| Aspecto | Decisión |
|---|---|
| Mapeo máscara → patrón | `1 cribiforme, 2 micropapilar, 3 sólido, 4 papilar, 5 acinar, 6 lepídico` (0 = sin anotar). Verificado con la tabla oficial de Zenodo, el código del repo, la paleta de figshare e inspección visual. El orden de columnas de `fig5b_*.txt` **no** es el de los índices. |
| Resolución | los crops están a 0.456 µm/px → ventana nativa de **281 px** redimensionada a **256 px** (= 128 µm a 0.5 µm/px) |
| Pureza | **dominancia** = px del patrón / px anotados ≥ 0.9 **y** **cobertura** = px anotados / px ventana ≥ 0.4 (la definición literal "≥90 % del parche" deja ~20 parches por clase porque las anotaciones solo trazan el epitelio tumoral) |
| Otros filtros | tejido (Otsu sobre saturación; mín. 0.6, 0.4 en micropapilar y lepídico), desenfoque (varianza Laplaciana ≥ 30), dedup perceptual (dHash) dentro y entre splits |
| Paso | 140 px nativos (50 % de solape); 70 px en micropapilar (clase limitante) |
| Split | 70/15/15 estratificado y **agrupado por `DaNNN`**, semilla 1234 |

Resultado: **17 354 parches** (train 13 365 / val 1 835 / test 2 154; 334 / 85 / 67 grupos DaNNN).
Por clase en train: lepídico 2 682, acinar 2 788, papilar 2 312, micropapilar 1 131, sólido 2 877, cribiforme 1 575.

> ⚠ **Limitación — el split de las Etapas 1–2 NO es disjunto por paciente.** `DaNNN` es el índice fila-mayor del
> tile dentro de su lámina, no un identificador de caso, y ANORAK no publica el mapa crop → lámina/paciente (49
> pacientes TRACERx, una lámina cada uno). Ordenando `trainNNN_DaK` por NNN, K crece en 47 tramos que el color y la
> fecha de las máscaras confirman como láminas, y **las 47 aparecen en dos o más splits**: train, val y test comparten
> pacientes (`docs/etapa4/patient_id_search.md`). `splits.json` lo registra (`patient_disjoint_guaranteed: false`).
> La Etapa 4 mide el efecto: la fuga rebaja el FID del suelo real-vs-real a 0.77–0.94×, infla su recall hasta 3.4× y
> sube la macro-F1 del clasificador real de 0.591 a 0.727.

**Split por lámina (Etapa 4, `configs/data_slide.yaml`).** 43 grupos conservadores de láminas inferidas (42 con
parches puros) repartidos 26/8/8 por búsqueda aleatoria equilibrada (400 000 asignaciones, semilla 1234), sin ninguna
lámina en más de un split: train 12 542 / val 2 382 / test 2 430 parches. Subconjuntos anidados del train por lámina
con fracción real de parches 0.096 / 0.225 / 0.485 (`splits_subsets.json`). Caché en `luad_work/cache_slide`,
resultados en `results/slide/`. Limitaciones: las láminas son inferidas, el test tiene solo 8 láminas y en el 10 %
micropapilar, sólido y cribiforme salen de una sola lámina cada uno.

## Pipeline (comandos)

Todos los comandos desde `luad-gen/`, con `PY=C:/Users/niaib/luad_work/env/python.exe`. Las secciones CUDA esperan
a la GPU mediante `gpu_lock` (una sola tarea de GPU a la vez).

```bash
# 1. Dataset de parches → {cache}/patches/{split}_images.npy, _meta.csv, splits.json, stats.json
$PY -I scripts/build_dataset.py [--workers 28] [--no-preview]

# 2. Latentes SD-VAE (sd-vae-ft-ema, congelado) con aumento diedral ×8 → {cache}/latents/
$PY -I scripts/encode_latents.py [--splits train val test]

# 3. Clasificador de patrones (proxy de experto; para accuracy condicional y filtrado)
$PY -I scripts/train_classifier.py --arch resnet18

# 4. Entrenamientos (mismo presupuesto de reloj); en cola:
bash scripts/run_training_queue.sh 150 ldm flow dit gan
#    o uno a uno:
$PY -I scripts/train_ldm.py  --config configs/ldm.yaml  --max-minutes 150
$PY -I scripts/train_flow.py --config configs/flow.yaml --max-minutes 150
$PY -I scripts/train_dit.py  --config configs/dit.yaml  --max-minutes 150    # DiT-S/2 (dit_b.yaml = DiT-B/2)
$PY -I scripts/train_gan.py  --config configs/gan.yaml  --max-minutes 150
#    reanudar con presupuesto acumulado: --resume --total-minutes 300

# 5. Muestreo → DIR/{clase}/{i:04d}.png + DIR/sampling_profile.json
$PY -I scripts/sample.py --ckpt C:/Users/niaib/luad_work/ckpt/flow --n-per-class 200 \
      [--steps 20 --solver heun --cfg 1.5 --dtype bf16 --seed 0] --out C:/Users/niaib/luad_work/samples/flow

# 6. Evaluación. Selección de CFG / pasos / checkpoint SOLO contra val:
$PY -I scripts/evaluate.py --syn <DIR> --real-split val  --model-name flow_cfg1.5 --out results/sel/flow_cfg1.5.json
#    configuración final: test UNA sola vez por modelo
$PY -I scripts/evaluate.py --syn <DIR> --real-split test --model-name flow --dcr-d8 [--domain phikon]

# 7. Suelo real-vs-real (referencia) y downstream (3 semillas)
$PY -I scripts/real_floor.py
$PY -I scripts/downstream.py --syn <DIR> --model-name flow --seeds 0 1 2

# 8. Tabla multiaxial → results/summary.csv, results/summary.md
$PY -I scripts/aggregate_results.py

# Etapa 4 (split por lámina): todo lo anterior con LUADGEN_CONFIG=configs/data_slide.yaml
export LUADGEN_CONFIG=configs/data_slide.yaml
$PY -I scripts/build_subsets.py                                        # subconjuntos anidados por lámina
bash scripts/run_training_queue.sh 150 flow_v2_slide flow_v2_slide_f10  # f10/25/50 con parada temprana en val
WAIT_QUEUE=0 SKIP_DOWNSTREAM=1 bash scripts/run_post_training.sh flow_v2_slide_f10   # selección en val + test
$PY -I scripts/calibration.py --config configs/data_slide.yaml --syn-suffix "" --ns 50 100 200 \
      --spaces inception --threads 1 --out results/slide/calibration_inception.json   # línea 1, un proceso por espacio
$PY -I scripts/calibration.py --merge results/slide/calibration_*.json --out results/slide/calibration.json
$PY -I scripts/ag_ablation.py flow_v2_slide flow_v2_slide_f50 flow_v2_slide_f25 flow_v2_slide_f10   # línea 2
$PY -I scripts/downstream.py --seeds 0 1 2 3 4 --real-frac 0.1 --syn <DIR> --model-name <m> --syn-ratio 1  # línea 3
$PY -I scripts/grouped_bootstrap.py --baseline <preds.npz> --arms <a.npz> ... --out results/slide/bootstrap_l3_f10.json
$PY -I scripts/summarize_calibration.py results/calibration.json --slide results/slide/calibration.json \
      --f1 results/slide/calibration_1f.json --out results/calibration_summary.md
$PY -I report/make_stage4_figs.py                                      # figuras de la Etapa 4

# Benchmarks
$PY -I bench/bench_tiling.py [--workers 1,2,4,8,16,28] [--gpu auto|skip|only]   # CPU (máquina ociosa)
$PY -I bench/bench_sampling.py --models ldm flow dit --ckpt-flow <dir> ...       # GPU: solver × pasos × batch × dtype × compile
$PY -I scripts/bench_gan.py [--ckpt <dir>]                                        # GAN, 1 paso
$PY -I scripts/verify_cleanfid.py                                                 # equivalencia con clean-fid
```

## Modelos

| Modelo | Espacio | Red | Objetivo / muestreo | Config |
|---|---|---|---|---|
| LDM-DDPM | latente SD-VAE 32×32×4 | UNet (diffusers `UNet2DModel`), 75.4 M | v-prediction, `scaled_linear` 1000 pasos, Min-SNR γ=5; DPM-Solver++ 20 pasos, CFG 1.5 | `configs/ldm.yaml` |
| Flow Matching | latente | la **misma** UNet | rectified flow, t ~ logit-normal(0,1); ODE Heun 20 pasos, CFG 1.5 | `configs/flow.yaml` |
| DiT-S/2 | latente | Transformer adaLN-Zero, patch 2 | el **mismo** objetivo FM que Flow (aísla la arquitectura) | `configs/dit.yaml` (`dit_b.yaml`: DiT-B/2) |
| GAN | píxeles 256×256 | Projected GAN: G FastGAN-lite condicional (25.2 M) + D proyectado sobre EfficientNet-lite0 congelada, DiffAugment | 1 paso | `configs/gan.yaml` |

Modelos latentes (LDM, Flow, DiT): condicionamiento por clase con token nulo (id 6) y *label dropout* 10 % para CFG;
muestreo de clases ∝ n_c^0.5; EMA 0.9995; AdamW lr 1e-4; bf16; lote efectivo 128 (64×2).
GAN: Adam lr 2e-4 (β = 0, 0.99), lote 32, EMA por kimg, aumento diedral sobre los reales, mismo muestreo de clases.

**Por qué Projected GAN y no StyleGAN2-ADA.** StyleGAN2-ADA necesita compilar sus *custom ops* CUDA con `nvcc`; en esta
máquina no hay CUDA toolkit (PyTorch solo trae el runtime) y el MSVC instalado no está soportado por nvcc 12.8. Sin
las ops, StyleGAN2-ADA cae a una implementación de referencia muy lenta (estimado: 150–250 kimg en 2.5 h) cuyo
`grid_sample_gradfix` no admite doble backward en torch 2.x (rompe R1 + ADA). Projected GAN es PyTorch puro y converge
en pocas GPU-horas. Detalle en el docstring de `scripts/train_gan.py`.

## Evaluación

Protocolo (`docs/research_notes.md` §3, `src/luadgen/eval/`):

- **Features**: Inception-v3 de clean-fid (`mode="clean"`, pool3 2048-d) para FID/KID/PRDC/DCR; además Phikon
  (ViT-B/16 de histopatología) como espacio de dominio para PRDC y DCR. Ruta en memoria verificada frente a clean-fid
  (|ΔFID| = 7e-4, 11× más rápida; `results/verify_cleanfid.json`).
- **FID** global e intra-clase (n = 200 sintéticos por clase), con IC por bootstrap y FID∞; **KID**.
- **Precision / Recall / Density / Coverage** (k = 5, 5 repeticiones).
- **DCR relativo** = mediana DCR(sintético→train) / mediana DCR(test→train) sobre features L2-normalizadas (≈1 ideal,
  →0 copia), más `p5_ratio` y `copy_rate`; con `--dcr-d8` la referencia de train incluye sus 8 rotaciones/volteos.
- **Accuracy condicional**: clasificador ResNet-18 entrenado solo en real (test macro-F1 0.737, `results/classifier_classifier.json`).
- **Downstream**: clasificador real vs real + sintéticos (rebalanceo), 3 semillas, macro-F1 y recall por clase;
  el baseline es sobremuestreo real + aumentos clásicos.

**Selección sin fuga**: CFG, nº de pasos y checkpoint se eligen **solo** con `--real-split val`; cada modelo final se
evalúa contra test **una única vez**.

**Suelo real-vs-real** (`results/real_floor.json`, val contra test, Inception): FID global 19.2, FID intra-clase
(5 oficiales) 69.0 (FID∞ 60.1), precision 0.64, recall 0.70, DCR relativo 1.015; a n = 200 por clase: FID global 25.0,
intra 76.6. Ni siquiera dos conjuntos reales cumplen las metas orientativas del enunciado (FID intra < 25, precision > 0.75),
así que los generadores se comparan contra este suelo a igual n.

## Resultados

Detalle completo en [`report/paper.pdf`](report/paper.pdf). Tablas multiaxiales: [`results/summary.md`](results/summary.md)
(Etapas 1–2) y [`results/slide/summary.md`](results/slide/summary.md) (Etapa 4), generadas por `scripts/aggregate_results.py`.

**Etapas 1–2 (split con fuga; test, Inception, 200 sintéticos/clase).** Suelo val@200/test: FID intra 76.6.

| Modelo | FID global | FID intra (5 of.) | × suelo | Recall | Copias | Acc. cond. | ΔF1 downstream |
|---|---|---|---|---|---|---|---|
| LDM-DDPM | 44.3 | 89.9 | 1.17 | 0.46 | 0.2 % | 0.84 | +0.005 |
| FM-UNet | 45.3 | 92.1 | 1.20 | 0.43 | 0.1 % | 0.86 | −0.002 |
| DiT-S/2-FM | 87.2 | 129.9 | 1.70 | 0.18 | 0.0 % | 0.63 | −0.008 |
| Projected GAN | 45.0 | 102.3 | 1.34 | 0.07 | 1.2 % | 0.99 | +0.004 |
| **FM-UNet v2** | **34.0** | **80.9** | **1.06** | **0.61** | 0.25 % | 0.92 | +0.008 |
| DiT v2 | 36.5 | 86.9 | 1.13 | 0.60 | 0.25 % | 0.90 | +0.011 |
| GAN v2 | 44.8 | 102.7 | 1.34 | 0.09 | 2.0 % | 0.88 | +0.003 |

**Etapa 4 (split por lámina).**
- *Calibración (línea 1)*: un suelo real-vs-real sin agrupar (estilo medigan) es 2–5× más optimista que el agrupado
  en los 5 espacios; el orden de los modelos es estable desde n = 50/clase, pero la concordancia entre espacios es
  moderada (τ 0.52–0.90); la GAN pasa de 1.38× el suelo en Inception a 4.08× en DINOv2 (`results/calibration_summary.md`).
- *Modelo de referencia sin fuga*: `flow_v2_slide` da FID intra 93.3 frente a un suelo de 89.4 (1.04×; 1.06× con fuga).
- *Autoguía frente a datos (línea 2)*: Δ_AG = 1 − FID(con autoguía)/FID(sin) en test = +0.069 (100 %), +0.094 (48.5 %),
  +0.158 (22.5 %), +0.207 (9.6 %); +4.2 puntos por cada reducción a la mitad (R² 0.98, p = 0.009). La parada temprana
  en val paró f10 y f25 a los 78 y 94 min (de 150) antes de que memorizaran.
- *Utilidad (línea 3)*: un generador entrenado con el **mismo** subconjunto escaso no mejora al clasificador en ninguna
  fracción (H3 no se cumple); uno entrenado con el 100 % sí: +0.218 de macro-F1 con el 10 % real (IC95 agrupado por
  lámina [0.105, 0.326], p_Holm 0.003). Con el 100 % real ningún brazo es significativo.

**Aceleración.** Pureza por ventana: histograma deslizante por bandas en Numba ×411 frente a Python puro (1 hilo), la SAT
está limitada por ancho de banda y no escala con hilos (`results/bench_tiling.json`). `torch.compile`: ×1.4–1.5 en
entrenamiento latente (+37 % de pasos en FM-UNet v2) y ×1.7–2.1 en muestreo. Calibración por procesos independientes:
de 9–10 h estimadas a 1 h 24 min.

## Checkpoints

`{ckpt}/{name}/` con `name ∈ {ldm, flow, dit_s2, gan, flow_v2, dit_v2, gan_v2, flow_v2_slide, flow_v2_slide_f{10,25,50}}`
(por defecto `C:/Users/niaib/luad_work/ckpt/`). Los v2 guardan además `ema_0.999/0.9999.safetensors` y las guías
`guide_f{0.0625,0.125,0.25}.safetensors`; con parada temprana, `best/` contiene el modelo elegido (con sus guías
anteriores) y `early_stop.json` el historial de evaluaciones en val.

| Fichero | Contenido |
|---|---|
| `ema.safetensors` | pesos EMA usados para muestrear |
| `model.safetensors` (GAN: `G.safetensors`, `D.safetensors`) | pesos crudos |
| `config.json` | arquitectura, objetivo, estadísticas de normalización del latente, paso |
| `run_config.json` | config completa del entrenamiento |
| `train_state.pt` | optimizador y RNG, solo para `--resume` (cargado con `weights_only=True`) |

Descarga: `TBD` (los checkpoints no se versionan en git; `.gitignore` excluye `*.safetensors`, `*.pt`, `*.npy`).
Carga: `luadgen.models.load_generator(path, device)` o `scripts/sample.py --ckpt <dir>`.

## Hardware

NVIDIA RTX 4060 Laptop **8 GB** (sm_89, bf16/TF32), CPU de 28 hilos, 32 GB RAM, Windows 11 (WDDM). Todo el diseño cabe en
8 GB: latentes precomputados (y cargados en GPU, 0.82 GB), bf16 autocast, acumulación de gradiente, `channels_last`,
y `gpu_lock` limita cada proceso al 92 % de la VRAM para evitar el desbordamiento a memoria compartida de WDDM.

## Datos reales, privacidad y licencias

- **No se redistribuyen parches reales.** `results/` contiene solo métricas y `gallery/` solo sintéticos.
- `report/figures/data_preview.png` contiene **48 parches reales de train**: se usa dentro del informe académico con
  cita, pero **no debe subirse a un repositorio público** (excluirlo o sustituirlo por una figura CC BY de figshare).
- Pesos y datos descargados se cargan de forma segura: `safetensors`, `torch.load(weights_only=True)`, sin `pickle`.

| Componente | Uso en el proyecto | Licencia | Notas |
|---|---|---|---|
| ANORAK dataset (Pan et al., Zenodo 10.5281/zenodo.10016027) | datos de entrenamiento/evaluación | académico, no comercial | no redistribuir parches reales |
| ANORAK figuras (figshare 24599796) / paper Nat Cancer 2024 | validación visual / cita | CC BY 4.0 | |
| AIgrading (github.com/xi11/AIgrading) | solo referencia (mapeo de etiquetas) | GPL-3.0 | no vendorizado |
| `stabilityai/sd-vae-ft-ema` | VAE congelado (latentes) | MIT | safetensors |
| `owkin/phikon` | extractor de dominio (PRDC/DCR) | Owkin non-commercial | safetensors |
| `timm/tf_efficientnet_lite0.in1k` | discriminador proyectado (GAN) | Apache-2.0 | safetensors |
| `timm/resnet18.a1_in1k`, `convnext_tiny.fb_in1k`, DINOv2-S | clasificador / extractor opcional | Apache-2.0 | safetensors |
| DINOv2 ViT-L/14 (Meta) | extractor de evaluación | Apache-2.0 | safetensors |
| CLIP ViT-L/14@336 (OpenAI, vía timm) | extractor de evaluación (CMMD) | MIT | safetensors |
| `bioptimus/H-optimus-0` | extractor de evaluación (línea 1) | Apache-2.0, acceso condicionado en HF | safetensors |
| Kaiko ViT-B/16 | alineación REPA en DiT v2 (no se usa en métricas) | ver ficha del modelo | safetensors |
| Inception-v3 FID (`inception-2015-12-05.pt`, NVIDIA) | FID/KID/PRDC | Apache-2.0 (pesos TF originales) | TorchScript (`jit.load`) |
| Projected GAN (Sauer et al. 2021) | arquitectura GAN (re-implementada) | MIT | |
| FastGAN (Liu et al. 2021) | bloques del generador (re-implementados) | ver repo original (no accesible) | atribución |
| DiffAugment (Zhao et al. 2020) | aumentos del GAN (re-implementados) | BSD-2-Clause | |
| MiDaS (CSM, Ranftl et al.) | fusión de escalas del D | MIT | |
| clean-fid 0.1.35 | resize + Inception | MIT | |
| prdc 0.2 | referencia de PRDC (tests) | MIT | |
| PyTorch, diffusers, transformers, timm, NumPy, SciPy, scikit-learn, Numba | infraestructura | BSD/Apache-2.0/MIT | ver `requirements-lock.txt` |

Los modelos son de investigación: sin validación por patólogo, no aptos para uso clínico.
