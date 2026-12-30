<div align="center">

# LUAD-Gen

### Generación condicionada por patrón de histología de adenocarcinoma de pulmón en una sola GPU de portátil de 8 GB

[English](README.md) · **Español**

![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11%20%2B%20cu128-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX%204060%20Laptop%208%20GB-76B900?logo=nvidia&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-141%20tests-0A9EDC?logo=pytest&logoColor=white)
![Paper](https://img.shields.io/badge/paper-14%20p%C3%A1gs.-B31B1B)
[![Licencia: MIT](https://img.shields.io/badge/c%C3%B3digo-MIT-2EA44F)](LICENSE)

<img src="docs/assets/hero_es.jpg" width="92%" alt="Parches H&E sintéticos generados por FM-UNet v2, una columna por patrón de crecimiento">

<sub><b>100 % sintéticos.</b> Parches H&E de 256×256 (≈0.5 µm/px) del mejor modelo (FM-UNet v2 con autoguía),
una columna por patrón de crecimiento IASLC. Son las cuatro primeras muestras de cada clase, sin seleccionar.</sub>

</div>

---

## Resumen rápido

- **Siete generadores condicionados por clase** (difusión latente, *flow matching* con UNet y con Transformer, una
  Projected GAN y tres recetas "v2" pre-registradas) entrenados sobre **ANORAK** con el mismo
  **presupuesto de 2.5 GPU-h en una GPU de portátil de 8 GB**.
- **Mejor modelo:** *flow matching* latente con WSD, `torch.compile`, EMA y **autoguía**. Queda a **1.04–1.06×** de
  un suelo de FID *real-vs-real* al mismo tamaño de muestra, con recall 0.61 y sin indicios de memorización.
- **El split original filtraba pacientes entre train, val y test.** Lo detecté y repetí el estudio sobre un
  **split por lámina** con un **plan pre-registrado**. Resultados:
  1. **Calibración:** un suelo real-vs-real sin agrupar es **2–5× demasiado optimista**, y la fuga infla el recall
     hasta **3.4×**.
  2. **Autoguía frente a datos:** su beneficio **crece de forma monótona al reducir los datos**: +4.2 puntos de FID
     por cada reducción a la mitad (R² = 0.98).
  3. **Utilidad:** un generador entrenado con el *mismo* subconjunto escaso **no** ayuda al clasificador (resultado
     negativo pre-registrado). La ganancia solo aparece si el generador vio más láminas (+0.218 de macro-F1,
     p de Holm = 0.003).
- **HPC:** un núcleo de histograma deslizante en Numba es **411× más rápido** que Python puro. Lanzar procesos
  independientes redujo la calibración de **9–10 h a 1 h 24 min**. `torch.compile` fue la optimización de GPU más
  rentable en un portátil limitado por potencia.

<details>
<summary><b>Índice</b></summary>

1. [Resumen](#resumen)
2. [Contribuciones](#contribuciones)
3. [Datos](#datos)
4. [Métodos](#métodos)
5. [Protocolo de evaluación](#protocolo-de-evaluación)
6. [Resultados](#resultados)
7. [Aceleración y *profiling*](#aceleración-y-profiling)
8. [Limitaciones y uso responsable](#limitaciones-y-uso-responsable)
9. [Estructura del repositorio](#estructura-del-repositorio)
10. [Reproducir los resultados](#reproducir-los-resultados)
11. [Licencia](#licencia)
12. [Artículo, documentación y cita](#artículo-documentación-y-cita)

</details>

## Resumen

Los patrones micropapilar y papilar del adenocarcinoma de pulmón (LUAD) están infrarrepresentados en los biobancos:
el micropapilar, por ejemplo, ocupa solo el 3.7 % de los píxeles anotados de ANORAK. Esto penaliza a los
clasificadores de graduación IASLC/OMS, en los que un 20 % de patrón de alto grado cambia el grado. Este proyecto
entrena **generadores de parches H&E condicionados por patrón** (256×256, 0.5 µm/px) con 2.5 GPU-h cada uno en una
RTX 4060 Laptop de 8 GB.

Hay cuatro modelos base (LDM-DDPM, FM-UNet, DiT-S/2-FM y Projected GAN) y tres modelos v2 pre-registrados (WSD,
`torch.compile`, REPA, autoguía, LeCam). El mejor, FM-UNet v2, queda a **1.06×** de un suelo real-vs-real en FID
intra-clase al mismo *n*, con recall 0.61 y sin indicios de copia.

Después descubrí que el split original compartía láminas (pacientes) entre train, val y test. Repetí el estudio,
pre-registrado, sobre un **split por lámina inferida**. Tiene tres líneas de trabajo: (1) la calibración de la
evaluación generativa con *n* pequeño, (2) la autoguía en función del tamaño del conjunto de entrenamiento y (3) la
utilidad *downstream* de los sintéticos con pocos datos. Completa el trabajo un estudio de aceleración CPU/GPU que
incluye resultados negativos documentados.

## Contribuciones

**Parte 1: comparación de modelos con presupuesto fijo** (Etapas 1–2 del artículo)

1. Hasta donde sé, los **primeros generadores condicionados por patrón entrenados sobre ANORAK** con el conjunto
   IASLC completo (cribiforme incluido), curación reproducible y un criterio de pureza redefinido.
2. Una **comparación a igual presupuesto** (2.5 GPU-h, 8 GB) de difusión latente, *flow matching* con UNet y con
   Transformer, y una GAN. Le sigue una segunda ronda pre-registrada que incluye la primera aplicación de la
   **autoguía a H&E** que conozco.
3. Un protocolo sin fugas: **selección solo en val**, **test evaluado una única vez** por modelo y un suelo
   real-vs-real refinado.

**Parte 2: repetición por lámina, pre-registrada antes de ver resultados** (Etapa 4, [`docs/PLAN_ETAPA4.md`](docs/PLAN_ETAPA4.md))

4. Una **calibración de la evaluación generativa con *n* pequeño**: agrupación, tamaño de muestra, espacio de
   características (5 codificadores) y fuga.
5. La primera medida que conozco de **cómo cambia el beneficio de la autoguía con la cantidad de datos de
   entrenamiento**.
6. Un **resultado negativo** sobre la utilidad de los sintéticos con pocos datos, con un **brazo oráculo** que
   muestra de dónde sale la ganancia.
7. Una **parada temprana por validación con guarda de memorización** para generadores latentes.
8. Un **estudio de aceleración CPU/GPU** con resultados negativos documentados.

## Datos

**Fuente.** *Training set* de ANORAK ([Pan et al., *Nature Cancer* 2024](https://doi.org/10.5281/zenodo.10016027)):
731 crops de hasta 2000×2000 px de 49 WSI de TRACERx, con máscaras dispersas de patólogos. Solo admite uso académico
no comercial, así que **este repositorio no contiene parches reales**: `results/` solo guarda métricas y todas las
imágenes que se muestran son sintéticas.

**Curación.** Estas son las decisiones que verifiqué (detalles en [`docs/research_notes.md`](docs/research_notes.md)):

| Aspecto | Decisión |
|---|---|
| Mapeo máscara → patrón | `1 cribiforme · 2 micropapilar · 3 sólido · 4 papilar · 5 acinar · 6 lepídico`. El orden de columnas de los ficheros auxiliares **no** coincide con los índices de la máscara. Lo comprobé con la tabla de Zenodo, el código oficial, la paleta de las figuras e inspección visual. |
| Resolución | Los crops están a ≈0.456 µm/px, no a 0.5. Las ventanas nativas de 281 px se reducen a 256 px (`INTER_AREA`). |
| Pureza | Las anotaciones trazan solo el epitelio tumoral, así que la regla literal "≥ 90 % del parche" deja ~20 parches acinares. El criterio pasó a ser **dominancia ≥ 0.9** *y* **cobertura ≥ 0.4**. |
| Filtros | Tejido (Otsu sobre saturación), desenfoque (varianza del Laplaciano), dedup perceptual (dHash) dentro de cada split y entre splits. |
| Resultado | **17 354 parches**: train 13 365 / val 1 835 / test 2 154. |

> [!WARNING]
> **El split de las Etapas 1–2 no es disjunto por paciente.** La clave de grupo `DaNNN` resultó ser el índice del
> tile dentro de la lámina, no un identificador de caso. Al ordenar `trainNNN_DaK` aparecen 47 tramos crecientes,
> que confirmé como láminas por el color y la fecha de las máscaras, y **todas las láminas aparecen en dos o más
> splits** ([`docs/etapa4/patient_id_search.md`](docs/etapa4/patient_id_search.md)). La Etapa 4 mide el efecto de esa
> fuga y repite el estudio sobre un **split por lámina**: 43 grupos conservadores de láminas inferidas, repartidos
> 26/8/8 por búsqueda aleatoria equilibrada (train 12 542 / val 2 382 / test 2 430 parches), más subconjuntos
> anidados con el 9.6 / 22.5 / 48.5 % de los parches de train.

## Métodos

```mermaid
flowchart LR
    A["ANORAK<br/>731 crops + máscaras dispersas"] --> B["Tiling + pureza<br/>(histograma deslizante en Numba)"]
    B --> C["17 354 parches curados<br/>6 patrones de crecimiento"]
    C --> D["Latentes SD-VAE 32×32×4<br/>aumento diedral ×8"]
    C --> G
    D --> E["Generadores latentes<br/>LDM · FM-UNet · DiT"]
    E --> F["Selección SOLO en VAL<br/>solver × NFE × guía × EMA"]
    G["GAN en píxeles<br/>Projected GAN"] --> F
    F --> H["TEST, una vez por modelo<br/>5 espacios · suelo al mismo n"]
    H --> I["Utilidad downstream<br/>clasificador + bootstrap por lámina"]
```

| Modelo | Espacio | Red | Objetivo y muestreo |
|---|---|---|---|
| **LDM-DDPM** | latente SD-VAE | UNet (`diffusers`, 75.4 M) | v-prediction, Min-SNR γ=5; DPM-Solver++ |
| **FM-UNet** | latente | la **misma** UNet | *rectified flow*, *t* logit-normal; ODE Heun/DPM++ |
| **DiT-S/2-FM** | latente | Transformer adaLN-Zero, patch 2 | el **mismo** objetivo FM, que aísla la arquitectura |
| **Projected GAN** | píxeles | G FastGAN-lite (25.2 M) + D proyectado sobre EfficientNet-lite0 congelada | 1 paso, DiffAugment |
| **Recetas v2** | | FM-UNet v2 · DiT v2 (REPA con Kaiko ViT-B/16, SwiGLU, RoPE) · GAN v2 (LeCam) | WSD, `torch.compile`, varias EMA, **autoguía** |

Todos los modelos latentes usan condicionamiento por clase con token nulo y *label dropout* del 10 %, muestreo de
clases ∝ n<sub>c</sub><sup>0.5</sup>, bf16 y un lote efectivo de 128. La **autoguía** guía al modelo con una
*instantánea temprana de su propio entrenamiento* (por ejemplo, al 25 % del presupuesto), así que en muestreo cuesta
lo mismo que la CFG y no exige entrenar nada más. La **parada temprana (Etapa 4)** evalúa el FID en val cada 12.5 min
de GPU con guardas de recall y de memorización por DCR, paciencia 3 y adelanto del enfriamiento WSD.

<details>
<summary><b>¿Por qué Projected GAN y no StyleGAN2-ADA?</b></summary>

StyleGAN2-ADA necesita compilar sus *custom ops* de CUDA con `nvcc`. En esta máquina no hay CUDA toolkit (PyTorch
solo trae el runtime) y su MSVC no está soportado por nvcc 12.8. Sin las ops, StyleGAN2-ADA cae a una
implementación de referencia lenta (unos 150–250 kimg estimados en 2.5 h) cuyo `grid_sample_gradfix` no admite
doble backward en torch 2.x, lo que rompe R1 + ADA. Projected GAN es PyTorch puro y converge en pocas GPU-horas.
Hay más detalle en el docstring de `scripts/train_gan.py`.
</details>

## Protocolo de evaluación

- **Métricas**: **FID** global e intra-clase (con IC por *bootstrap* y FID∞), **KID**, **precision / recall /
  density / coverage** (k = 5), **DCR** relativo y tasa de copias (memorización), **accuracy condicional** de un
  clasificador entrenado solo con datos reales y macro-F1 **downstream**.
- **Cinco espacios de características**: Inception (clean-fid), DINOv2-L, Phikon (histopatología), CLIP (CMMD) y
  H-optimus-0. Un modelo tiene que ser coherente en todos: Inception apenas castiga el colapso de modos de la GAN y
  DINOv2 sí.
- **Un suelo real-vs-real al mismo *n*.** Ni siquiera dos conjuntos reales cumplen las metas orientativas del
  enunciado (FID intra < 25, precision > 0.75), así que cada cifra se da como **cociente frente al suelo**.
- **Sin fugas en la selección**: CFG/autoguía, NFE, solver y EMA se eligen **solo en val**, y cada modelo final se
  evalúa contra test **una única vez**.
- Mi ruta clean-fid en memoria coincide con `clean-fid` (|ΔFID| = 7·10⁻⁴) y es 11× más rápida.

## Resultados

### Parte 1: comparación de modelos (split original, test, Inception, 200 muestras por clase)

| Modelo | FID global ↓ | FID intra (5 of.) ↓ | × suelo ↓ | Recall ↑ | Copias ↓ | Acc. cond. ↑ | Δ macro-F1 |
|---|---|---|---|---|---|---|---|
| LDM-DDPM | 44.3 | 89.9 | 1.17 | 0.46 | 0.2 % | 0.84 | +0.005 |
| FM-UNet | 45.3 | 92.1 | 1.20 | 0.43 | 0.1 % | 0.86 | −0.002 |
| DiT-S/2-FM | 87.2 | 129.9 | 1.70 | 0.18 | 0.0 % | 0.63 | −0.008 |
| Projected GAN | 45.0 | 102.3 | 1.34 | 0.07 | 1.2 % | 0.99 | +0.004 |
| **FM-UNet v2** | **34.0** | **80.9** | **1.06** | **0.61** | 0.25 % | 0.92 | +0.008 |
| DiT v2 | 36.5 | 86.9 | 1.13 | 0.60 | 0.25 % | 0.90 | +0.011 |
| GAN v2 | 44.8 | 102.7 | 1.34 | 0.09 | 2.0 % | 0.88 | +0.003 |

<sub>Suelo real-vs-real (val@200 frente a test): FID intra 76.6. Tablas multiaxiales completas:
[`results/summary.md`](results/summary.md).</sub>

La receta v2 cierra casi toda la distancia al suelo. La GAN consigue un FID de Inception competitivo pero con un
**recall casi nulo** (colapso de modos), y LeCam no lo corrigió.

<p align="center"><img src="report/figures/gallery_models.jpg" width="95%" alt="Muestras de LDM, FM-UNet v2, DiT v2 y GAN v2 para cada patrón"></p>
<p align="center"><sub>Las tres primeras muestras de test por clase y modelo (sin seleccionar). LDM, FM-UNet v2 y
DiT v2 parten del mismo ruido inicial, por eso sus composiciones se parecen. GAN v2 muestra la baja diversidad que
mide el recall.</sub></p>

### Parte 2: split por lámina (pre-registrada)

**Modelo de referencia sin fuga.** `flow_v2_slide` alcanza un FID intra-clase de **93.3** frente a un suelo de 89.4,
es decir **1.04×** (1.06× con fuga). Las conclusiones *relativas* de la Parte 1 se mantienen; las cifras *absolutas*
estaban infladas.

| Modelo (split por lámina) | Datos reales de train | GPU-h | FID intra ↓ | Recall ↑ | Acc. cond. ↑ |
|---|---|---|---|---|---|
| `flow_v2_slide` | 100 % | 2.49 | 93.3 | 0.61 | 0.92 |
| `flow_v2_slide_f50` | 48.5 % | 2.50 | 99.9 | 0.52 | 0.88 |
| `flow_v2_slide_f25` | 22.5 % | 1.55 (parada temprana) | 111.2 | 0.38 | 0.81 |
| `flow_v2_slide_f10` | 9.6 % | 1.30 (parada temprana) | 133.7 | 0.26 | 0.66 |

#### Línea 1: calibrar la evaluación

<p align="center"><img src="report/figures/s4_calibration.png" width="92%" alt="Optimismo del suelo sin agrupar e inflado por la fuga en cinco espacios"></p>

- Un suelo real-vs-real **sin agrupar** (al estilo de medigan) es **2–5× más optimista** que uno agrupado por lámina,
  en los cinco espacios de características.
- La fuga rebaja el FID del suelo a **0.77–0.94×**, infla el recall hasta **3.4×** y sube la macro-F1 del
  clasificador real de 0.591 a 0.727.
- El orden de los modelos es **estable desde 50 muestras por clase**, pero la concordancia entre espacios es solo
  moderada (τ de Kendall 0.52–0.90). La GAN pasa de 1.38× el suelo en Inception a 4.08× en DINOv2.

#### Línea 2: menos datos, autoguía y parada temprana

<p align="center"><img src="report/figures/s4_ag_fraction.png" width="92%" alt="El beneficio de la autoguía crece al reducir los datos"></p>

Δ<sub>AG</sub> = 1 − FID(con autoguía) / FID(mejor sin ella) en test: **+0.069** (100 %), **+0.094** (48.5 %),
**+0.158** (22.5 %) y **+0.207** (9.6 %), con 3 semillas y desviaciones pequeñas. Son **+4.2 puntos por cada
reducción de los datos a la mitad** (R² = 0.98, p = 0.009). La autoguía es gratis y rinde más justo cuando escasean
los datos.

<p align="center"><img src="report/figures/s4_early_stop.png" width="92%" alt="Parada temprana en val con guarda de memorización"></p>

La parada temprana en val detuvo los entrenamientos con el 10 % y el 25 % a los 78 y 94 de 150 minutos. Eso devolvió
**72 y 56 minutos de GPU (un 37–48 % del cómputo)** y entregó un modelo **mejor** que el último checkpoint, que ya
empezaba a memorizar su subconjunto.

#### Línea 3: ¿sirven los parches sintéticos para clasificar?

<p align="center"><img src="report/figures/s4_l3_forest.png" width="80%" alt="Forest plot de Δ macro-F1 con IC por bootstrap agrupado por lámina"></p>

- **La hipótesis pre-registrada H3 no se cumple.** Un generador entrenado con el *mismo* subconjunto escaso no mejora
  al clasificador en ninguna fracción.
- Un **generador oráculo** entrenado con el 100 % de las láminas sí ayuda: **+0.218 de macro-F1** con el 10 % de
  datos reales (IC95 [0.105, 0.326], *bootstrap* agrupado por lámina, p de Holm = 0.003).
- **Conclusión:** un generador no aporta información que no estuviera en sus propios datos. Con el 100 % de datos
  reales, ningún brazo es significativo.

## Aceleración y *profiling*

<p align="center"><img src="report/figures/bench_train_opt.png" width="100%" alt="Optimizaciones acumuladas del paso de entrenamiento por modelo"></p>

| Dónde | Qué funcionó | Qué no |
|---|---|---|
| **CPU: pureza por ventana** (718 máscaras, 193 690 ventanas) | Cambiar el *algoritmo*: el histograma deslizante por bandas es **×411** frente a Python puro con 1 hilo, y la fuerza bruta paralela **×558** | La *summed-area table* está **limitada por ancho de banda de memoria**: `prange` con 28 hilos da 0.96× (Karp–Flatt ≈ 1) |
| **CPU: pipeline del dataset** | Un *pool* de procesos escala hasta **5.75×** con 16 procesos | Se estanca a partir de ahí (Amdahl f = 0.13, máximo 7.7×) |
| **CPU: calibración** (miles de FID con *n* pequeño) | Un proceso por espacio y split, más `--merge`: **de 9–10 h a 1 h 24 min**, con resultado idéntico bit a bit | Los hilos de BLAS no ayudan con matrices pequeñas |
| **GPU: entrenamiento** | bf16 1.8×, `torch.compile` (triton-windows) **2.6–2.7× acumulado** en las UNet con la VRAM de 4.0 a 2.8 GB; la cadena completa en DiT **11.1×**; FM-UNet v2 dio **+37 % de pasos** en el mismo reloj | `channels_last` −4–5 %; en la GAN, `compile` + `channels_last` hace fallar a *inductor* |
| **GPU: muestreo** | `compile` ≈ **2×**; CUDA graphs **−77 % de VRAM** | El decode del VAE es el cuello de botella (622 GFLOP/img) |
| **Sistema** | Un **cerrojo de GPU** entre procesos evita el desbordamiento a memoria del sistema de WDDM, que ralentiza **más de 50×** (medido) | El portátil está **limitado por potencia** (reloj SM mediano de 2490 frente a 3105 MHz, "SW power cap") |

<details>
<summary><b>Más figuras de benchmarks</b></summary>

<p align="center"><img src="report/figures/bench_tiling_speedup.png" width="95%" alt="Benchmark CPU de tiling"></p>
<p align="center"><img src="report/figures/bench_tiling_scaling.png" width="80%" alt="Escalado fuerte del pipeline en CPU"></p>
<p align="center"><img src="report/figures/bench_sampling_speed.png" width="95%" alt="Velocidad de muestreo frente a NFE y lote"></p>

Cifras en bruto: [`results/bench_gpu_summary.md`](results/bench_gpu_summary.md), `results/bench_*.json`.
</details>

## Limitaciones y uso responsable

- **Láminas inferidas.** Se infieren del orden de los ficheros y del color y la fecha de las máscaras; no son
  identificadores oficiales. El test por lámina tiene solo **8 láminas**, así que los IC agrupados son amplios.
- **Un solo entrenamiento por fracción de datos.** Las semillas de muestreo y de clasificador no capturan la varianza
  entre entrenamientos, y la regresión de Δ<sub>AG</sub> descansa en 4 puntos.
- **Cómputo.** Un VAE de SD no entrenado en H&E y un presupuesto de 2.5 GPU-h, unas 10⁴ veces menos que los grandes
  generadores de patología, así que los FID **no son comparables** con esos trabajos. La GAN v2 es un *fine-tune*
  LeCam con 38 minutos extra.
- **Sin validación por patólogo.** Ni el realismo morfológico ni los artefactos (como la tinta) han sido juzgados por
  expertos. Los modelos son **solo de investigación y no aptos para uso clínico**. Los sintéticos solo deben servir
  para aumentar el entrenamiento, validando siempre con datos reales.

## Estructura del repositorio

```
luad-gen/
├── configs/        configuraciones YAML (default.yaml + una por modelo; data_slide.yaml para el split por lámina)
├── src/luadgen/
│   ├── data/       tiling, pureza (summed-area tables, Numba), filtros, dedup, split, PatchDataset
│   ├── models/     VAE, UNet DDPM, flow matching, DiT, Projected GAN, autoguía, parada temprana en val
│   ├── eval/       extractores (Inception, DINOv2, Phikon, CLIP, H-optimus-0), FID/KID/PRDC/DCR/CMMD, calibración
│   └── utils/      config, semillas, logger, cerrojo de GPU entre procesos
├── scripts/        CLIs: dataset, latentes, entrenamiento, muestreo, evaluación, downstream, bootstrap, agregación
├── bench/          benchmarks de CPU (NumPy / Numba / multiprocessing) y GPU (precisión, compile, CUDA graphs)
├── tests/          suite pytest (CPU; tests de GPU opcionales)
├── results/        solo métricas (JSON / CSV / MD); results/slide/ = Etapa 4
├── report/         paper.tex / paper.pdf (14 págs.), paper_corto (5 págs.), figuras y sus scripts
└── docs/           plan, reproducibilidad, interfaces, notas de investigación, revisión de seguridad, cuaderno (STATUS.md)
```

## Reproducir los resultados

Probado en Windows 11, Python 3.11, RTX 4060 Laptop (8 GB), CPU de 28 hilos y 32 GB de RAM. Todo es PyTorch puro:
no hace falta CUDA toolkit ni compilador.

```bash
conda create -p <work>/env python=3.11
<work>/env/python -m pip install -r requirements-lock.txt   # torch 2.11.0+cu128; instala este paquete con -e .
<work>/env/python -m pytest -q                              # suite de tests en CPU
```

Los artefactos pesados (parches, latentes, features, checkpoints, logs) viven **fuera del repositorio**. Ajusta
`paths.work / cache / ckpt / logs` en [`configs/default.yaml`](configs/default.yaml) (y, si quieres, `LUAD_GPU_LOCK`)
a tu propia carpeta; los orquestadores `.sh` fijan además la ruta del intérprete en su línea `PY=`. Descarga ANORAK
de Zenodo ([10.5281/zenodo.10016027](https://doi.org/10.5281/zenodo.10016027)) en
`../LUAD/anorakGradingData/10016027/trainset/{image,mask}`.

<details>
<summary><b>Comandos del pipeline completo</b></summary>

```bash
# 1. Dataset de parches → {cache}/patches/  (splits.json, stats.json)
python -I scripts/build_dataset.py --workers 28
# 2. Latentes del SD-VAE congelado con aumento diedral ×8
python -I scripts/encode_latents.py --splits train val test
# 3. Clasificador de patrones (accuracy condicional, baseline downstream)
python -I scripts/train_classifier.py --arch resnet18
# 4. Entrenamientos con el mismo presupuesto de reloj
bash scripts/run_training_queue.sh 150 ldm flow dit gan
python -I scripts/train_flow.py --config configs/flow_v2.yaml --max-minutes 150   # reanudar: --resume --total-minutes N
# 5-7. Selección en val → muestreo → evaluación única en test → suelo y downstream
bash scripts/run_post_training.sh flow_v2
# 8. Tabla multiaxial → results/summary.{csv,md}
python -I scripts/aggregate_results.py

# Etapa 4 (split por lámina)
export LUADGEN_CONFIG=configs/data_slide.yaml
python -I scripts/build_subsets.py
bash scripts/run_training_queue.sh 150 flow_v2_slide flow_v2_slide_f10 flow_v2_slide_f25 flow_v2_slide_f50
python -I scripts/calibration.py --config configs/data_slide.yaml --syn-suffix "" --ns 50 100 200 \
      --spaces inception --threads 1 --out results/slide/calibration_inception.json   # un proceso por espacio
python -I scripts/calibration.py --merge results/slide/calibration_*.json --out results/slide/calibration.json
python -I scripts/ag_ablation.py flow_v2_slide flow_v2_slide_f50 flow_v2_slide_f25 flow_v2_slide_f10
python -I scripts/downstream.py --seeds 0 1 2 3 4 --real-frac 0.1 --syn <DIR> --model-name <m> --syn-ratio 1
python -I scripts/grouped_bootstrap.py --baseline <preds.npz> --arms <a.npz> ... --out results/slide/bootstrap_l3_f10.json

# Figuras: artículo (español) y README (inglés)
python -I report/make_stage4_figs.py
python -I docs/make_readme_figures.py --samples <carpeta de muestras> --work <carpeta de trabajo>

# Benchmarks
python -I bench/bench_tiling.py --workers 1,2,4,8,16,28
python -I bench/bench_sampling.py --models ldm flow dit
```
Más detalle sobre semillas, determinismo y versiones: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
</details>

**Checkpoints.** Los 11 generadores entrenados (≈4 GB, `safetensors`) no se versionan en git; están disponibles bajo
petición. Se cargan con `luadgen.models.load_generator(path, device)` o con `scripts/sample.py --ckpt <dir>`.

<details>
<summary><b>Componentes de terceros y licencias</b></summary>

| Componente | Uso | Licencia |
|---|---|---|
| Dataset ANORAK (Pan et al., Zenodo 10.5281/zenodo.10016027) | datos de entrenamiento y evaluación | académico, no comercial (no se redistribuyen parches reales) |
| `stabilityai/sd-vae-ft-ema` | VAE congelado (latentes) | MIT |
| `owkin/phikon` | espacio de evaluación | Owkin no comercial (solo como métrica) |
| `bioptimus/H-optimus-0` | espacio de evaluación | Apache-2.0, acceso condicionado |
| DINOv2 (Meta), CLIP ViT-L/14 (OpenAI), timm ResNet-18 / EfficientNet-lite0 | evaluación / clasificador / discriminador de la GAN | Apache-2.0 / MIT |
| Kaiko ViT-B/16 | alineación REPA en DiT v2 (no se usa en las métricas) | ver ficha del modelo |
| Projected GAN, FastGAN, DiffAugment, MiDaS | bloques de arquitectura reimplementados | MIT / BSD-2 (atribución) |
| clean-fid, prdc, PyTorch, diffusers, timm, NumPy, Numba, scikit-learn | infraestructura | MIT / BSD / Apache-2.0 |

Todos los pesos se cargan con `safetensors` o con `torch.load(weights_only=True)`, nunca con *pickle* sin
restricciones. Revisión de seguridad: [`docs/security_review.md`](docs/security_review.md).
</details>

## Licencia

El **código** se publica con [licencia MIT](LICENSE); las atribuciones de los componentes reimplementados están en
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). La MIT **no** cubre los datos de ANORAK, los pesos de terceros, los
generadores entrenados ni sus muestras sintéticas: ANORAK es solo para uso académico, así que todo lo derivado debe
tratarse como **académico y no comercial**. Los artículos de `report/` son © Aibo Ni.

## Artículo, documentación y cita

- 📄 **Artículo completo** (14 págs.): [`report/paper.pdf`](report/paper.pdf) · **Versión corta** (5 págs.):
  [`report/paper_corto.pdf`](report/paper_corto.pdf)
- 🧪 **Plan pre-registrado de la Etapa 4 y sus enmiendas:** [`docs/PLAN_ETAPA4.md`](docs/PLAN_ETAPA4.md)
- 📓 **Cuaderno de laboratorio** (cada ejecución, incidencia y decisión): [`docs/STATUS.md`](docs/STATUS.md)
- 🔁 **Reproducibilidad:** [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) · contratos entre módulos: [`docs/INTERFACES.md`](docs/INTERFACES.md)

```bibtex
@misc{ni2026luadgen,
  author = {Ni, Aibo},
  title  = {{LUAD-Gen}: Pattern-conditioned generation of lung adenocarcinoma histology on a single 8 GB GPU},
  year   = {2026},
  note   = {Course project, Hardware Accelerators (APMD), Universidad Polit{\'e}cnica de Madrid},
  url    = {https://github.com/aiambo08/luad-gen}
}
```

<sub>Desarrollado por **Aibo Ni** para la asignatura *Aceleradores* (APMD) de la Universidad Politécnica de Madrid, 2026.</sub>
