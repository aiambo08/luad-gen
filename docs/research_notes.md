# Research notes — LUAD-Gen (agente RESEARCH)

Fecha: 2026-10-31. Entorno verificado: `C:\Users\niaib\luad_work\env` → Python 3.11.18, torch 2.11.0+cu128,
diffusers 0.42.1, clean-fid 0.1.35, prdc 0.2, timm 1.0.30, safetensors 0.8.0 (transformers y triton NO instalados).
GPU: RTX 4060 Laptop, 8188 MiB, driver 591.59.

Etiquetado de confianza: **[V]** = verificado (fuente primaria, código o medición propia en estos datos);
**[E]** = estimación razonada, a confirmar con benchmark.

---

## 0. DECISIONES RECOMENDADAS (resumen ejecutivo)

1. **Mapeo de etiquetas ANORAK [V, confianza muy alta]**. Lo fija la tabla oficial del registro Zenodo 10.5281/zenodo.10016027,
   y concuerda con el código del repo, la paleta de las máscaras PNG de figshare y la inspección visual:

   | índice `.mat` | patrón | RGB en las máscaras PNG | ¿clase oficial? |
   |---|---|---|---|
   | 0 | otros / no tejido / no anotado | (0,0,0) | — (se ignora) |
   | 1 | **cribiforme** | (0,255,255) cian | extra (6ª clase) |
   | 2 | **micropapilar** | (255,0,255) magenta | sí (G3) |
   | 3 | **sólido** | (128,0,0) granate | sí (G3) |
   | 4 | **papilar** | (255,255,0) amarillo | sí (G2) |
   | 5 | **acinar** | (255,0,0) rojo | sí (G2) |
   | 6 | **lepídico** | (0,0,255) azul | sí (G1) |

   ⚠ **Trampa:** el orden de columnas de `fig5b_*_individual_pix.txt` (`lep aci pap cri mic sol`) **NO** es el orden de índices de la máscara.
   Config sugerida: `mask_label_map: {1: cribriform, 2: micropapillary, 3: solid, 4: papillary, 5: acinar, 6: lepidic}`.

2. **Resolución [V]**. Los crops son tiles "cws" de ≤2000×2000 px a **×20 ≈ 0.45 µm/px** (TRACERx escaneado a ×40 = 0.228 µm/px y
   reducido ×2 → ~0.456 µm/px). **No están a 0.5 µm/px.** Para cumplir la especificación (256 px a 0.5 µm/px = 128 µm de lado):
   **extraer ventanas de 281×281 px nativos y redimensionar a 256×256** (factor 0.456/0.5 ≈ 0.912; PIL `LANCZOS` o `cv2.INTER_AREA`;
   máscara con `NEAREST`, o calcular la pureza sobre la ventana nativa de 281 px). Esto además coincide con el dominio de Phikon (TCGA a 20×, ~0.5 µm/px).

3. **Pureza: redefinirla [V, medido]**. Las anotaciones son *ajustadas al epitelio tumoral* (estroma, luces glandulares y espacios
   alveolares quedan en 0). Con "≥90 % de los píxeles del parche = patrón k" solo salen (ventana 281, stride 281) 21 parches acinares,
   21 micropapilares y 40 lepídicos → **inviable**. Recomendado:
   - `dominancia_k = px_k / px_anotados(1..6) ≥ 0.9` (sin contaminación de otro patrón) **y**
   - `cobertura = px_anotados / px_ventana ≥ 0.4` (+ filtro de tejido y de desenfoque).
   Recuento medido con ventana 281 px nativos (cobertura ≥ 0.4):

   | stride | cribiforme | micropapilar | sólido | papilar | acinar | lepídico |
   |---|---|---|---|---|---|---|
   | 281 (sin solape) | 567 (78 crops) | **119 (56)** | 2114 (110) | 964 (128) | 1032 (182) | 1049 (86) |
   | 140 (50 % solape) | 1967 (82) | **365 (67)** | 7521 (112) | 3337 (131) | 3718 (192) | 3690 (88) |

   Con cobertura ≥ 0.5 y stride 140: 1766 / 292 / 6889 / 2916 / 2392 / 2806. Micropapilar es la clase limitante (~250 parches de train
   tras el 70 %); usar **muestreo balanceado por clase** y vigilar la memorización (DCR) en esa clase.
   Advertencia: el paper dice que el training set está *"sparsely annotated"*: un 0 no garantiza que el píxel no sea tumor de otro patrón
   (riesgo de contaminación). Lo mitiga el filtro *classifier-based*.

4. **Split [V]: `DaNNN` NO es un identificador de caso.** En el pipeline cws de ANORAK, `Da0.jpg, Da1.jpg, …` es el **índice de tile
   dentro de una WSI** (README del repo). Hay 486 valores Da distintos en 731 crops (rango 35–1030), y crops de slides distintas pueden
   compartir Da. El training set procede de **49 WSI de 49 pacientes de TRACERx100** (paper), pero el nombre del fichero **no lleva el ID
   de slide/paciente**. Recomendación: agrupar el split por `DaNNN` (evita solape intra-tile), deduplicar con hash perceptual, y **declarar
   en el informe que no es posible garantizar disjunción por paciente** (limitación). `case_id` en `INTERFACES.md` debe
   documentarse como "Da tile id (proxy)".

5. **Métricas**:
   - FID/KID: `cleanfid` mode `"clean"` (Inception-v3 TF pool3, 2048-d) sobre carpetas PNG por clase. Lanzar siempre con **CWD fuera de
     OneDrive**: en Windows clean-fid descarga `inception-2015-12-05.pt` en `./`. Usar `use_dataparallel=False` y `num_workers=0`
     (o un guard `if __name__ == "__main__"`).
   - PRDC (k=5) y DCR: calcular con **dos extractores**: Inception pool3 (comparabilidad) y **Phikon (`owkin/phikon`, ViT-B/16, CLS de
     768-d, *no gated*, safetensors, licencia no comercial de Owkin, válida para uso académico)**. Como alternativa genérica,
     **DINOv2 ViT-L/14** (`facebook/dinov2-large`, Apache-2.0, no gated) para el FD_DINOv2 (Stein et al. 2023).
   - **DCR relativo** = mediana_i min_j ‖f(syn_i) − f(train_j)‖₂ / mediana_i min_j ‖f(test_i) − f(train_j)‖₂, con features
     L2-normalizadas, por clase y global; reportar también el p5 y el % de sintéticos con DCR < p5(test→train).
   - Calcular siempre los **suelos real-vs-real** (FID/PRDC/DCR de test frente a train) para interpretar las cifras con n pequeño.

6. **Modelos (2–3 GPU-h cada uno, bf16)**:
   - **LDM-DDPM**: `UNet2DModel` (~75 M, `block_out_channels=(128,256,256,512)`), latentes SD-VAE-ft-EMA 32×32×4 (×0.18215),
     ε-pred, `scaled_linear` (0.00085→0.012), 1000 pasos, **Min-SNR γ=5**, AdamW lr 1e-4 (warmup 1k), batch 64–128,
     EMA 0.9995, `num_class_embeds=7` (6 = null) con drop 10 % para CFG.
   - **Flow Matching**: la misma UNet, convención diffusers (x_t = (1−σ)x₀ + σε, objetivo v = ε − x₀), t ~ **logit-normal(0,1)**,
     Euler/Heun con 4–64 pasos.
   - **DiT**: **DiT-S/2** como principal (DiT-B/2 solo si el benchmark da más de 100 img/s), mismo objetivo que la LDM para aislar el
     efecto de la arquitectura. Ojo con el *quirk* de `DiTTransformer2DModel` (ver §4c).
   - **GAN**: **Projected GAN `fastgan_lite --cond=True`** (PyTorch puro, MIT, DiffAugment, converge muy rápido) como GAN principal.
     StyleGAN2-ADA oficial solo como opcional: en Windows exige MSVC y el *fallback* "ref" es lento, y en 2–3 h solo da para ~0.2–0.4 Mimg.
7. **Muestreo**: `DPMSolverMultistepScheduler(algorithm_type="dpmsolver++", solver_order=2)` con {5, 8, 10, 15, 20, 25, 50} pasos,
   frente a DDIM-50 y DDPM-250/1000 como referencia; para FM: Euler {4…64}, Heun {4…32} (NFE = 2N−1) y DPM-Solver++ con `use_flow_sigmas`.
   Barrido de CFG {1.0, 1.5, 2, 3, 4} (precisión ↑ / recall ↓).
8. **torch.compile**: viable con **`pip install "triton-windows>=3.6,<3.7"`** (torch 2.11 ↔ Triton 3.6). Requiere vcredist y long
   paths activados; no necesita CUDA toolkit ni MSVC para kernels GPU. Dejarlo **opcional, con fallback a eager**, y medir (§6).

---

## 1. Verificación del mapeo de etiquetas y de la resolución

### 1.1 Fuentes primarias
- **Zenodo 10.5281/zenodo.10016027** ("Lung adenocarcinoma growth pattern annotations for H&E images", Pan X. et al., publicado
  2024-01-10). La descripción incluye la tabla *"Interpretation of the digital label for the training data"*:
  0 (0,0,0) others, including non-tissue · 1 (0,255,255) cribriform · 2 (255,0,255) micropapillary · 3 (128,0,0) solid ·
  4 (255,255,0) papillary · 5 (255,0,0) acinar · 6 (0,0,255) lepidic. **[V]** (API `https://zenodo.org/api/records/10016027`).
- **Repo oficial `github.com/xi11/AIgrading`** (GPL-3.0). Hallazgos en el código:
  - `training_patch/img2patch.py`: `loadmat(label_file)['mask']` → PNG en escala de grises y entrenamiento con
    `sparse_categorical_crossentropy` y `--num_class 7`. Es decir, el valor de la máscara es directamente el índice de clase.
  - `inference_slide/ss1_final.py` mapea los colores RGB a dígitos: verde/cian→1 *cribriform*, magenta→2 *micropapillary*,
    (128,0,0)→3 *solid*, amarillo→4 *papillary*, rojo→5 *acinar*, azul→6 *lepidic*. Coincide con Zenodo. El README dice "cyan-cribriform",
    mientras que `predict_gp.py` pinta el 1 en verde (BGR (0,255,0)): es una inconsistencia cosmética del repo que no afecta a los índices.
- **figshare 10.6084/m9.figshare.24599796** (CC BY 4.0): las PNG de `24599796/*` usan exactamente la paleta de Zenodo
  (medido: (0,0,255), (255,255,0), (255,0,0), (128,0,0), (0,255,255), (255,0,255); ExtendedDataFig7f añade blanco = fuera de tejido). **[V]**

### 1.2 Plausibilidad por recuento de píxeles [V]
Fracción de los píxeles tumorales (1–6) con el mapeo verificado: sólido 35.1 %, acinar 18.5 %, papilar 17.3 %, lepídico 15.5 %,
cribiforme 9.9 %, **micropapilar 3.7 %** (el más raro, como se esperaba). Que el acinar no domine es coherente con un training set
*curado/enriquecido* y con anotación dispersa (49 WSI, anotadas por 3 patólogos), no con la prevalencia clínica. Con el orden ingenuo de
columnas del `.txt` (lep, aci, pap, cri, mic, sol), el acinar sería el 3.7 % y el papilar el 35 %, lo que es implausible.
Crops que contienen cada etiqueta: 1:84, 2:141, 3:114, 4:140, 5:208, 6:88. Etiqueta mayoritaria por crop: acinar 181, papilar 125, sólido 107, lepídico 86, cribiforme 69, micropapilar 69, ninguna 94.

### 1.3 Inspección visual [V]
Diagnósticos guardados en el scratchpad (`.../scratchpad/diag/label_montage.png`, `overlay_label{2,5,6}_*.png`):
- 5 → glándulas con luz, contorneadas una a una (acinar). 2 → nidos/flóculos sin eje fibrovascular flotando en los espacios aéreos
  (micropapilar). 6 → crecimiento a lo largo de los septos alveolares (lepídico). 3 → láminas sólidas. 4 → ejes fibrovasculares
  revestidos (papilar). 1 → patrón en criba (cribiforme). Todo es coherente con el mapeo de Zenodo.
- Las anotaciones siguen el epitelio: estroma, luces y espacios aéreos = 0. De ahí la redefinición de pureza (§0.3).

### 1.4 Resolución
- Paper (Pan et al., *Nat Cancer* 2024, Methods): TRACERx escaneado a "×40 (0.228 μm per pixel)". Parches de entrenamiento
  "768 × 768 pixels at ×20, approximately 0.45 μm per pixel". Inferencia con "tiles of 2,000 × 2,000 pixels … downsampled to ×20
  (approximately 0.45 μm per pixel)". **[V]**
- Los crops (≤2000×2000, el máximo exacto es 2000) son tiles cws a ×20. Los PNG/JPG no traen metadatos de DPI útiles (JFIF density 1:1).
  Escala visual coherente: núcleos tumorales de ~11 µm suponiendo 0.45 µm/px. **Conclusión: ~0.45–0.46 µm/px; reescalar ×0.912 a 0.5 µm/px.**
- Otros detalles: 589 PNG + 142 JPG (artefactos JPEG en ~19 % de las fuentes). Guardar todos los parches como PNG y registrar
  `src_format` en el meta para poder comprobar que no introduce sesgo en FID/clasificador.
- Nota: ANORAK entrena redimensionando parches de 768 a 384 (`--img_size 384`), es decir, a ~0.9 µm/px efectivos. Es irrelevante para nosotros.

---

## 2. Licencia y citación

- **Dataset (Zenodo 10016027)**: acceso "open", pero la descripción indica *"available through Zenodo for academic non-commercial use
  only"*. Para uso comercial hay que contactar con ctc.tracerx@ucl.ac.uk. No declara licencia SPDX. → Uso académico permitido;
  **no redistribuir** los parches reales (la galería solo debe contener sintéticos; DCR para evitar plagio).
- **Figuras (figshare 24599796)**: CC BY 4.0. **Paper**: CC BY 4.0. **Código AIgrading**: GPL-3.0 (no copiar código en nuestro repo
  salvo que lo licenciemos compatible; basta con citarlo).
- Citas:
  - Pan X, AbdulJabbar K, Coelho-Lima J, Grapa A-I, Zhang H, Cheung AHK, Baena J, Karasaki T, Wilson CR, Sereno M, Veeriah S,
    Aitken SJ, Hackshaw A, Nicholson AG, Jamal-Hanjani M, Swanton C, Yuan Y, Le Quesne J, Moore DA; TRACERx Consortium.
    *The artificial intelligence-based model ANORAK improves histopathological grading of lung adenocarcinoma.* Nat Cancer
    2024;5(2):347–363. doi:10.1038/s43018-023-00694-w (PMC10899116).
  - Pan X, AbdulJabbar K, et al. *Lung adenocarcinoma growth pattern annotations for H&E images* [Dataset]. Zenodo, 2024.
    doi:10.5281/zenodo.10016027.
  - Pan X, et al. figshare, 2023. doi:10.6084/m9.figshare.24599796.v2.
- Modelos de terceros: `stabilityai/sd-vae-ft-ema` (MIT), `owkin/phikon` y `phikon-v2` (Owkin non-commercial, no gated),
  `facebook/dinov2-*` (Apache-2.0), Inception de clean-fid (TorchScript de NVIDIA, se carga con `torch.jit.load`; fuente oficial, pero
  avisar a Security de que no es `weights_only`), `timm` EfficientNet-lite0 para Projected GAN (Apache-2.0). Los pesos de
  `facebook/DiT-XL-2-256` son CC-BY-NC (no los usamos: entrenamos desde cero).

---

## 3. Protocolos de métricas

### 3.1 clean-fid 0.1.35 (API verificada en el código fuente) [V]
```python
from cleanfid import fid
# Carpetas (recursivo; png/jpg); Inception-v3 TF (pool3, 2048-d); resize PIL bicúbico a 299 en mode="clean"
score = fid.compute_fid(syn_dir, real_dir, mode="clean", model_name="inception_v3",
                        num_workers=0, batch_size=64, device=torch.device("cuda"), use_dataparallel=False)
kid   = fid.compute_kid(syn_dir, real_dir, mode="clean", num_workers=0, batch_size=64)   # subsets de ≤1000
# Features en memoria → cachear y reutilizar (más rápido para intra-clase y bootstrap)
model = fid.build_feature_extractor("clean", device, use_dataparallel=False)
f_real = fid.get_folder_features(real_dir, model, num_workers=0, batch_size=64, device=device, mode="clean")  # (N,2048)
fid_val = fid.fid_from_feats(f_syn, f_real)         # = frechet_distance(mu1,sig1,mu2,sig2)
kid_val = fid.kernel_distance(f_syn, f_real, num_subsets=100, max_subset_size=1000)
# Generador en memoria: compute_fid(gen=fn, dataset_name=..., ...) solo admite estadísticas de referencia precomputadas;
# para arrays propios es más sencillo: uint8 (B,3,H,W) → model(batch.float()) tras el resize "clean"
# (o volcar PNG y usar las carpetas). get_batch_features(batch, model, device) acepta tensores ya redimensionados a 299.
# Extractor propio: compute_fid(..., custom_feat_extractor=fn) recibe float 0–255 (B,3,299,299) tras el resize clean.
```
Gotchas en Windows: (a) `feature_extractor()` descarga el TorchScript en **`./` si `platform.system()=="Windows"`**, así que hay que
fijar el CWD en `C:\Users\niaib\luad_work\cache`. (b) Usar `num_workers=0` o un guard `__main__`. (c) No mezclar JPG y PNG entre
real y sintético: guardar ambos como PNG.

Recomendaciones de protocolo:
- **Global**: 6 clases × n sintéticos (p. ej. 1000/clase) frente a todo el test real. **Intra-clase**: sintéticos de la clase k frente
  al test real de la clase k. FID está sesgado hacia arriba con n pequeño (Chong & Forsyth, CVPR 2020): fijar el mismo n en todos
  los modelos, reportar **KID** (insesgado) junto al FID y dar IC por bootstrap (p. ej. 200 remuestreos).
- Suelos: FID(test_real, train_real) y FID(val_real, test_real) como "FID real-vs-real" de referencia, y FID de las reconstrucciones
  del VAE (techo alcanzable por cualquier LDM).
- Con test pequeño (micropapilar ≈ 50–80 parches), el FID intra-clase de esa clase no es fiable: marcarlo en la tabla.

### 3.2 PRDC (prdc 0.2) [V]
```python
from prdc import compute_prdc
m = compute_prdc(real_features=f_real, fake_features=f_syn, nearest_k=5)  # dict: precision, recall, density, coverage
```
- Orden: **real primero**. Usa distancia euclídea (sklearn, `n_jobs=8`) y matrices N×M densas (no hay problema con n ≲ 10k).
- Naeem et al. (ICML 2020) recomiendan k=5 y n_real ≈ n_fake. Submuestrear sintéticos a n = n_real de la clase y promediar varias
  semillas. Precision/recall: Kynkäänniemi et al. (NeurIPS 2019).
- Espacio de features: reportar Inception (pool3) **y** Phikon. Las métricas sobre Inception en histología son poco fiables
  (features de ImageNet; Kynkäänniemi et al., ICLR 2023 demuestran que FID es manipulable a través de las clases de ImageNet, algo
  relevante para Projected GAN, cuyo discriminador usa features de ImageNet).

### 3.3 Extractores de features (gating verificado con la API de HF el 2026-10-31) [V]
| modelo | arquitectura / dim | gated | licencia | notas |
|---|---|---|---|---|
| **owkin/phikon** | ViT-B/16, 224 px, CLS 768 | **no** | Owkin non-commercial | iBOT sobre 40 M tiles TCGA a 20×. `transformers.ViTModel`, safetensors. **Recomendado** |
| owkin/phikon-v2 | ViT-L/16, 1024 | no | Owkin NC | más pesado |
| kaiko-ai/midnight | ViT-g/14 (~1.1 B) | no | MIT | caro en 8 GB, pero cabe en bf16 para inferencia |
| facebook/dinov2-large | ViT-L/14, 1024 | no | Apache-2.0 | FD_DINOv2 (Stein et al., NeurIPS 2023) |
| 1aurent/vit_small_patch8_224.lunit_dino | ViT-S/8 | no | Lunit NC | timm |
| bioptimus/H-optimus-0, histai/hibou-b/L, prov-gigapath | — | auto (requiere aceptar términos y token) | Apache-2.0 | evitar por fricción |
| MahmoodLab/UNI, UNI2-h, CONCH, paige-ai/Virchow2 | — | sí | CC-BY-NC-ND | no usar |

Phikon: entrada 224 px (redimensionar 256→224 o recortar al centro; fijarlo en el protocolo), normalización ImageNet
(`preprocessor_config.json`), feature = `last_hidden_state[:, 0]`. Hay que instalar `transformers` (no está en el env).
Cargar desde `model.safetensors` con `use_safetensors=True`.

### 3.4 DCR relativo
- DCR (*Distance to Closest Record*) viene de datos sintéticos tabulares (Park et al., VLDB 2018; Zhao et al., CTAB-GAN 2021). La
  versión *holdout-based* (Platzer & Reutterer, Front. Big Data 2021) compara la distribución DCR(sintético→train) con
  DCR(holdout→train): **si los sintéticos están más cerca del train que un holdout real, hay memorización**. En imagen médica se aplica
  en espacios de embedding (p. ej. Dar et al., arXiv:2307.01148, sobre memorización en LDM 3D médicos). Crítica: *The DCR Delusion*
  (arXiv:2505.01524) muestra que un DCR "bueno" **no** garantiza privacidad. Hay que presentarlo como métrica de copia/memorización,
  no como garantía.
- Definición operativa del proyecto:
  `DCR_rel = median_i min_j d(f(s_i), f(t_j)) / median_i min_j d(f(h_i), f(t_j))`, con s = sintéticos, t = train real
  (exactamente el conjunto con el que se entrenó el generador), h = test real held-out y d = euclídea sobre features L2-normalizadas
  (Phikon como principal; Inception como secundaria). ≈1 ideal; ≪1 indica copia; >1 suele indicar baja fidelidad.
  Reportar además el p5, la fracción de sintéticos con DCR < p5(h→t) y los **top-k pares más cercanos** en una figura (inspección visual).
- Importante: como los parches de train se solapan (stride 140), el DCR(h→t) solo es honesto si test y train no comparten crop/tile
  (split agrupado). Calcular también en el espacio de píxeles/LPIPS a 64 px como comprobación de copia literal.

---

## 4. Hiperparámetros para 8 GB (RTX 4060 Laptop)

### Presupuesto de cómputo [E]
FLOPs forward por imagen medidos con `torch.utils.flop_counter` (latente 32×32×4, bs 1; FLOPs = 2·MAC):
UNet (128,256,256,512) 75.4 M params: **13.7 GFLOP** · UNet (128,256,384,512) 89.5 M: 15.7 · **DiT-S/2** 35.2 M: **10.9** ·
DiT-B/2 138 M: 43.6 (el paper DiT da 6.06/23.0 "Gflops" en MAC, lo que coincide). Entrenamiento ≈ 3× forward. Con un pico bf16 ≈ 25–30 TFLOPS
y un MFU realista del 30–40 % (~10 TFLOPS efectivos, portátil con *throttling* térmico):
- UNet-75M: ~240 img/s → en 2.5 h ≈ 2.2 M imágenes ≈ **30–35 k pasos a bs 64**.
- DiT-S/2: ~300 img/s → ≈ 2.7 M imágenes ≈ **20 k pasos a bs 128** (o 40 k a bs 64).
- DiT-B/2: ~75 img/s → ≈ 0.7 M imágenes ≈ 11 k pasos a bs 64. Insuficiente para un DiT-B (los DiT convergen lentamente) → **solo DiT-S/2**.
Confirmarlo con un benchmark de 200 pasos antes de fijar presupuestos. Dataset ≈ 14 k parches de train (cobertura ≥ 0.4, stride 140)
× 8 transformaciones diédricas, de modo que 2 M imágenes ≈ 150 épocas: hay riesgo de memorización en micropapilar, así que hay que monitorizar DCR por checkpoint.

### 4.0 Común a LDM / FM / DiT
- VAE `stabilityai/sd-vae-ft-ema` (`AutoencoderKL`, MIT): 256→32×32×4, `latent = posterior.mean * 0.18215` (o `.sample()`; la σ
  posterior del SD-VAE es pequeña). **Medir la std de los latentes de H&E**: si difiere de 1 en más de un 20 %, usar
  `1/std_medida` en vez de 0.18215 (guardar el factor en la config). Codificar en fp32/bf16 a bs 32 (cabe sin problema). Decodificar en bf16/fp32.
- **Precomputar latentes de las 8 transformaciones diédricas** (flips + rot90; la histología es invariante a rotación; el VAE no es
  equivariante, así que hay que codificar cada versión). Tenerlos en GPU, porque 14k×8×4×32×32 en fp16 ≈ 0.9 GB.
- CFG: reservar el índice **6 = null** (6 clases + 1), con label-drop p=0.1 en entrenamiento; al muestrear,
  `eps = eps_u + w·(eps_c − eps_u)` en un único forward de batch 2B.
- Optimizador: `torch.optim.AdamW(lr=1e-4, betas=(0.9,0.999), weight_decay=0, fused=True)`, warmup lineal de 1000 pasos, grad-clip 1.0,
  autocast bf16, TF32 activado, `channels_last` (UNet). **EMA**: con 20–40 k pasos, 0.9999 es demasiado lento (vida media de 6.9 k pasos);
  usar **0.9995** (vida media de ~1.4 k) con warmup `min(decay, (1+n)/(10+n))`, o la EMA post-hoc de EDM2 (Karras et al., CVPR 2024) si sobra tiempo.
- Muestreo de clases balanceado (p ∝ n_k^0.5 o uniforme) para no infra-entrenar micropapilar.

### 4.a LDM-DDPM (diffusers 0.42 `UNet2DModel`) [V API]
```python
UNet2DModel(sample_size=32, in_channels=4, out_channels=4, layers_per_block=2,
            block_out_channels=(128,256,256,512),
            down_block_types=("DownBlock2D","AttnDownBlock2D","AttnDownBlock2D","AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D","AttnUpBlock2D","AttnUpBlock2D","UpBlock2D"),
            attention_head_dim=64, dropout=0.1, num_class_embeds=7)   # forward(sample, timestep, class_labels)
```
- `DDPMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012, prediction_type="epsilon")`.
  Loss MSE con **Min-SNR-γ=5** (Hang et al., ICCV 2023; ~3× más rápido en convergencia). Batch 64–128 (< 6 GB en bf16; no necesita checkpointing).
- `UNet2DConditionModel` (cross-attention) no aporta nada para etiquetas discretas, así que se queda `UNet2DModel` + `num_class_embeds`.
- Dropout 0.1 recomendable por el dataset pequeño.

### 4.b Flow Matching / Rectified Flow
- Misma UNet (comparación justa). Convención **diffusers/SD3**: `x_t = (1−σ)·x0 + σ·ε`, el modelo predice `v = ε − x0`, timestep = σ·1000.
  σ ~ **logit-normal(m=0, s=1)** (Esser et al., ICML 2024, SD3), es decir `σ = sigmoid(N(0,1))`. Shift = 1.0 (resolución latente pequeña).
- Loss MSE sin ponderación extra. Mismos lr, batch y EMA que la LDM.
- Muestreo: Euler 4/8/16/32/64 pasos (≈10–20 suele bastar), Heun 4/8/16/32 (`FlowMatchHeunDiscreteScheduler`), y
  `DPMSolverMultistepScheduler(use_flow_sigmas=True, prediction_type="flow_prediction", flow_shift=1.0)` (verificado en diffusers 0.42).
  Referencias: Lipman et al. ICLR 2023 (flow matching); Liu et al. ICLR 2023 (rectified flow).

### 4.c DiT (adaLN-Zero)
- DiT-S/2: hidden 384, profundidad 12, 6 cabezas; DiT-B/2: 768/12/12; patch 2 → 256 tokens; pos-emb sin-cos fija (Peebles & Xie, ICCV 2023).
  Los hiperparámetros del paper son AdamW 1e-4 constante, wd 0, bs 256, EMA 0.9999, class-drop 0.1 y CFG. Aquí: **bs 128 (S) / 64 (B), lr 1e-4–2e-4 con warmup, EMA 0.9995**.
- Objetivo: el mismo que la LDM (ε, scaled_linear, sin σ aprendida, `out_channels=4`) para aislar la arquitectura. Opción "SiT" (Ma et al.,
  ECCV 2024) con el objetivo de FM si se quiere el mejor DiT posible.
- **Quirk de diffusers `DiTTransformer2DModel` [V]**: cada bloque tiene **su propia** `CombinedTimestepLabelEmbeddings` (por eso salen
  35 M params en S/2, frente a 33 M) y cada `LabelEmbedding` aplica su **propio** label-drop aleatorio en `train()`. Los drops no están
  sincronizados entre bloques, lo que rompe el entrenamiento incondicional para CFG. Solución: tras construir el modelo,
  `for m in model.modules(): if isinstance(m, LabelEmbedding): m.dropout_prob = 0.0` (la tabla conserva 7 entradas porque se dimensionó
  con dropout > 0; el índice 6 es el null) y hacer el drop **fuera** del modelo. Otra opción es implementar un DiT propio (~250 líneas) con
  adaLN compartido. Firma: `DiTTransformer2DModel(num_attention_heads=6, attention_head_dim=64, in_channels=4, out_channels=4,
  num_layers=12, sample_size=32, patch_size=2, num_embeds_ada_norm=6)`, `forward(hidden_states, timestep, class_labels)`.

### 4.d GAN
**StyleGAN2-ADA oficial en Windows [V, código revisado]**
- `NVlabs/stylegan2-ada-pytorch`: `bias_act`/`upfirdn2d` intentan compilar el plugin CUDA y, si falla, **sí hacen fallback** a la
  implementación de referencia ("Falling back to slow reference implementation"). `conv2d_gradfix` y `grid_sample_gradfix` solo
  soportan torch 1.7–1.9 y en torch 2.x vuelven a `F.conv2d`/`F.grid_sample`, pero **`grid_sampler_2d_backward` no admite doble
  backward nativo**, y la regularización R1 con ADA geométrica lo necesita: rompe en torch moderno sin parchear.
- `NVlabs/stylegan3` (también con `--cfg=stylegan2`): arregla los gradfix para torch ≥ 1.11/1.12, pero `custom_ops.get_plugin` **lanza
  una excepción si no hay MSVC (cl.exe)** y no tiene fallback automático. Además usa `pkg_resources` (deprecado y retirado en setuptools
  recientes; la última en PyPI es la 84.x → fijar `setuptools<81` o parchear). Requiere VS Build Tools + CUDA toolkit 12.8 con nvcc, o un parche a `impl='ref'`.
- Coste de referencia (docs/configs.md de stylegan3): 256², 1 GPU, `--batch=16 --gamma=0.8192 --map-depth=2 --glr=0.0025 --dlr=0.0025
  --cbase=16384` → 20.8 s/kimg en V100, 4.5 GB. En una 4060 Laptop con ops "ref": **[E] 35–60 s/kimg → 2.5 h ≈ 150–250 kimg**, muy lejos
  de los ≥ 2–5 Mimg que suele necesitar StyleGAN2-ADA. FID esperable alto (≫ 30).
- **Recomendación: Projected GAN** (`autonomousvision/projected-gan`, MIT; Sauer et al., NeurIPS 2021): `--cfg=fastgan_lite --cond=True
  --mirror=True --batch=32 --batch-gpu=16`. El generador FastGAN es PyTorch puro (las custom ops solo se usan con `--cfg=stylegan2`), y el
  discriminador con features de EfficientNet-lite0 de ImageNet + DiffAugment (color, translation, cutout) le permite alcanzar FIDs del
  estado del arte con mucho menos cómputo (el paper habla de "hasta 40× más rápido"). EMA `ema_kimg = batch·10/32`. Requiere `dataset.json`
  con etiquetas para `--cond`. **Caveat**: al usar features de ImageNet en el D, puede "optimizar" el FID de Inception
  (Kynkäänniemi et al., 2023), así que el veredicto debe apoyarse en las métricas con Phikon/DINOv2.
- Alternativa propia: StyleGAN2 "lite" en PyTorch puro (modulated conv vía grouped conv + `F.interpolate`/blur con `conv2d`),
  DiffAugment, R1 γ≈1 lazy (cada 16 pasos), lr 2.5e-3 Adam (0, 0.99), EMA de G con vida media de 10 kimg, bs 16–32 y mapping de 2 capas con
  embedding de clase concatenado a z. Más trabajo; solo si Projected GAN falla en Windows.
- Conditional ADA (si se usa la oficial): `--cond=1 --mirror=1 --aug=ada --target=0.6`; γ entre 0.4 y 3.2 (barrer ×2).

### 4.e Rangos de FID publicados en histopatología (orientativos, no comparables directamente)
- PathologyGAN (Quiros et al., MIDL 2020): FID **16.65** (mama, VGH/NKI) y **32.05** (colorrectal, NCT), 224 px. [V]
- PathLDM (Yellapragada et al., WACV 2024): FID **7.64** en TCGA-BRCA con 3.2 M parches de 256 px a 10×, DDIM-50, CFG 1.75. [V]
- LDM frente a StyleGAN2 en tiles colorrectales (Comput Biol Med 2024): la difusión gana en clases complejas y StyleGAN2 compite en las simples.
- Expectativa **[E]** para nuestro caso (~14 k parches, 6 clases, 2–3 GPU-h, test pequeño): FID global con Inception de **~15–40**, e intra-clase
  más alto por el sesgo de n (sobre todo micropapilar). La meta "< 25 notable" es alcanzable globalmente con LDM/FM. Interpretar siempre
  frente al suelo real-vs-real.

---

## 5. Solvers de muestreo (diffusers 0.42, API verificada)
```python
from diffusers import DPMSolverMultistepScheduler, DDIMScheduler
sch = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012,
                                  prediction_type="epsilon", algorithm_type="dpmsolver++", solver_order=2,
                                  lower_order_final=True, timestep_spacing="trailing")   # use_karras_sigmas=True como ablación
sch.set_timesteps(N)
for t in sch.timesteps:
    eps = cfg_forward(x, t, y, w)            # batch 2B (cond + null)
    x = sch.step(eps, t, x).prev_sample
```
- DPM-Solver++(2M) es el recomendado con guidance (Lu et al., 2022). Curva calidad/velocidad: N ∈ {5, 8, 10, 15, 20, 25, 50}, más
  DDIM-50/100 y DDPM ancestral 250/1000 como referencia. Medir img/s (sin contar la decodificación del VAE y con ella), VRAM pico y FID/KID por punto.
  `UniPCMultistepScheduler` como alternativa en el régimen de 5–10 pasos.
- El decoder del VAE suele dominar el coste con pocos pasos: decodificar en lotes de 16–32 en bf16 y medirlo por separado.
- Muestreo GAN: un forward, con *truncation* ψ ∈ {1.0, 0.7} como ablación (precisión ↑ / recall ↓).

---

## 6. torch.compile en Windows
- Triton oficial no publica wheels para Windows; el fork **`triton-windows`** (PyPI; repo `triton-lang/triton-windows`, antes
  `woct0rdho/triton-windows`) sí. Tabla de compatibilidad del README: torch 2.6↔3.2, 2.7↔3.3, 2.8↔3.4, 2.9↔3.5, 2.10↔3.6. torch 2.11 fija
  `triton==3.6.0` en Linux (metadata de PyPI), así que con nuestro **torch 2.11.0+cu128: `pip install "triton-windows>=3.6,<3.7"`**.
  Última versión en PyPI: 3.9.0.post30.
- Requisitos: GPU Ampere o posterior (sm_89 soportada oficialmente; Turing se dejó de soportar en 3.3), **vcredist** instalado y **long paths** activados (reiniciar).
  CUDA toolkit y MSVC **no** son necesarios para kernels GPU: lleva una toolchain CUDA mínima y TinyCC integradas. MSVC solo hace falta
  para `torch.compile` en CPU. Cachés en `C:\Users\<user>\.triton\cache` y `%TEMP%\torchinductor_<user>`: borrarlos al cambiar de
  versión de Python, Triton o torch. No llamar a ningún script `triton.py`. El env está en una ruta ASCII (`C:\Users\niaib\luad_work`), así
  que no hay problemas por la ruta del proyecto en OneDrive.
- **Recomendación**: hacerlo opcional (`--compile`), con fallback a eager si falla `import triton`. `mode="default"` para entrenar y
  `mode="reduce-overhead"` (CUDA graphs) en el bucle de muestreo, que tiene shapes fijas. Medir y reportar la ganancia (suele estar en
  1.1–1.4× en UNets pequeñas [E]) y el tiempo de compilación. No compilar el VAE salvo que el decode sea el cuello de botella.

---

## 7. Riesgos y notas para otros agentes
- **Data/HPC**: el mapeo de §0.1 va en la config; ventana nativa de 281 px → 256; la pureza según §0.3; `case_id = DaNNN` (proxy, §0.4); guardar en PNG y registrar `src_format`.
- **Eval**: CWD fuera de OneDrive al usar clean-fid; cachear features por split; suelos real-vs-real; bootstrap; Phikon necesita `transformers`.
- **Security**: dataset solo para uso académico no comercial (no publicar parches reales); el Inception de clean-fid se carga con `torch.jit.load`
  (no weights_only; URL oficial de NVIDIA); los checkpoints de Projected GAN y StyleGAN se guardan como pickle, así que solo se cargan los nuestros
  y se exportan a safetensors; código AIgrading con GPL-3.0 (no vendorizar).
- **Gen-Model**: quirk del DiT de diffusers (§4.c); la EMA debe ajustarse al número de pasos real; muestreo balanceado de clases.

---

## Fuentes
- Paper ANORAK: https://pmc.ncbi.nlm.nih.gov/articles/PMC10899116/ · doi:10.1038/s43018-023-00694-w
- Repo: https://github.com/xi11/AIgrading (README; `training_patch/img2patch.py`, `train_main.py`; `inference_slide/predict_gp.py`, `ss1_final.py`)
- Dataset: https://zenodo.org/records/10016027 (API: https://zenodo.org/api/records/10016027) · checkpoint: https://zenodo.org/records/15272883
- Figuras: https://doi.org/10.6084/m9.figshare.24599796
- clean-fid: https://github.com/GaParmar/clean-fid (`cleanfid/fid.py`, `features.py`, `inception_torchscript.py`); Parmar et al., CVPR 2022.
- PRDC: https://github.com/clovaai/generative-evaluation-prdc ; Naeem et al., ICML 2020; Kynkäänniemi et al., NeurIPS 2019.
- KID: Bińkowski et al., ICLR 2018. Sesgo de FID: Chong & Forsyth, CVPR 2020. ImageNet y FID: Kynkäänniemi et al., ICLR 2023.
  Métricas con DINOv2: Stein et al., NeurIPS 2023.
- DCR: Park et al., VLDB 2018; Platzer & Reutterer, Front. Big Data 2021; https://arxiv.org/abs/2307.01148 ; https://arxiv.org/abs/2505.01524 ;
  https://arxiv.org/abs/2101.08658
- Phikon: https://huggingface.co/owkin/phikon (Filiot et al., medRxiv 2023). DINOv2: https://huggingface.co/facebook/dinov2-large
- SD VAE: https://huggingface.co/stabilityai/sd-vae-ft-ema · LDM: Rombach et al., CVPR 2022 · CFG: Ho & Salimans 2022 · Min-SNR: Hang et al., ICCV 2023
- DiT: Peebles & Xie, ICCV 2023 (https://github.com/facebookresearch/DiT) · SiT: Ma et al., ECCV 2024 · EDM2: Karras et al., CVPR 2024
- Rectified flow / FM: Liu et al., ICLR 2023; Lipman et al., ICLR 2023; SD3 logit-normal: Esser et al., ICML 2024
- DPM-Solver++: Lu et al., arXiv:2211.01095
- StyleGAN2-ADA: https://github.com/NVlabs/stylegan2-ada-pytorch ; StyleGAN3 configs: https://github.com/NVlabs/stylegan3/blob/main/docs/configs.md ; Karras et al., NeurIPS 2020
- Projected GAN: https://github.com/autonomousvision/projected-gan ; Sauer et al., NeurIPS 2021 (arXiv:2111.01007). DiffAugment: Zhao et al., NeurIPS 2020
- PathologyGAN: https://arxiv.org/abs/1907.02644 · PathLDM: https://arxiv.org/abs/2309.00748
- triton-windows: https://github.com/woct0rdho/triton-windows · https://pypi.org/project/triton-windows/
