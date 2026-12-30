# Revisión de seguridad, integridad y QA — LUAD-Gen

Fecha: 2026-10-31 · Agente: Security & Integrity + QA · Alcance: `luad-gen/` + caché `C:/Users/niaib/luad_work/cache`.
Todo lo de este informe se ha verificado **solo en CPU** (`CUDA_VISIBLE_DEVICES=-1`) mientras la GPU entrenaba.
Severidad: **CRÍTICA** (invalida resultados / incumple licencia) · **ALTA** · **MEDIA** · **BAJA** · **OK** (verificado, sin hallazgo).

---

## 1. Fuga de datos e integridad de la evaluación

| # | Comprobación | Resultado | Sev. |
|---|---|---|---|
| 1.1 | `splits.json`: casos DaNNN disjuntos | train 334 / val 85 / test 67 casos, intersecciones = 0; `disjoint_by_case_id: true`; SHA256 por lista; seed 1234 | OK |
| 1.2 | Meta CSV vs `splits.json` | `case_id` de cada `{split}_meta.csv` ⊆ lista del split; `src_file` sin solape entre splits; `idx` = 0..N-1; nº filas = nº imágenes (13 365 / 1 835 / 2 154) | OK |
| 1.3 | Duplicados exactos entre splits | hash MD5 (submuestreo 4×) de todos los parches: 0 coincidencias train–val, train–test, val–test. Además el pipeline elimina near-dups por dHash (`drop_cross_split`) | OK |
| 1.4 | Latentes ↔ parches | `{split}_latents.npy` = 8 × N filas exactas (106 920 / 14 680 / 17 232), float16, finitos; `latent_labels == repeat(meta.label, 8)` (orden sample-first) en los 3 splits | OK |
| 1.5 | Normalización de latentes | Se lee `{train.split}_latents_meta.json` con `train.split: train` en todas las configs → stats de **train**; se guardan en `config.json` del checkpoint. Ojo: val/test tienen su propio `channel_mean` en su meta (inofensivo mientras nadie entrene con `split: val/test`; test nuevo lo bloquea) | OK |
| 1.6 | Clasificador de patrones | Entrena en train, early stopping en **val**, test solo para reporte; normalización = mean/std ImageNet del modelo timm (no derivada de datos) | OK |
| 1.7 | Referencias de métricas | `evaluate.py`: FID/KID/PRDC contra `--real-split` (por defecto **test**); DCR contra **train** (×8 diedral con `--dcr-d8`), y la referencia DCR(test→train) usa la misma referencia | OK |
| 1.8 | Selección de modelo | Ningún código actual usa test para elegir checkpoint. **Riesgo de proceso**: `evaluate.py` usa test por defecto; si se eligen checkpoint/CFG/nº de pasos mirando métricas de test, hay fuga de selección | **MEDIA** |
| 1.9 | Disjunción por paciente | DaNNN = índice de tile, no paciente (49 pacientes TRACERx). Documentado en `research_notes.md` §0.4, `INTERFACES.md` y `splits.json` (`patient_disjoint_guaranteed: false`). **Falta en el informe/README** | **MEDIA** (documentación) |
| 1.10 | `downstream.py` | brazos real / real+sint con mismo protocolo, early stop en val, test final; generadores entrenados solo con train | OK |

Recomendaciones: (a) elegir checkpoint, `cfg` y `steps` con `--real-split val` y evaluar test **una sola vez** por configuración final;
(b) declarar en el informe que las métricas sobre test son *tile-disjuntas* pero no *paciente-disjuntas*, lo que probablemente
**infla** FID/PRDC y el F1 downstream y **reduce** DCR(test→train) (y por tanto infla ligeramente DCR relativo).

## 2. Deserialización insegura y descargas

| Patrón | Hallazgo | Sev. |
|---|---|---|
| `torch.load` | 2 usos (`train_utils.py:205`, `gan/trainer.py:147`), ambos `weights_only=True` (estado de reanudación propio) | OK |
| `pickle`, `np.load(allow_pickle=True)`, `eval`/`exec`, `yaml.load` sin SafeLoader, `trust_remote_code`, `subprocess(shell=True)`, `os.system` | ninguno (`yaml.safe_load`; `np.load` por defecto sin pickle) | OK |
| Pesos HF | `stabilityai/sd-vae-ft-ema` (`use_safetensors=True`), `owkin/phikon` (`use_safetensors=True`), `timm/tf_efficientnet_lite0.in1k` (`hf_hub_download("model.safetensors")` + `safetensors.load_file`), `timm/resnet18.a1_in1k`, `convnext_tiny.fb_in1k`, DINOv2 (timm 1.0.30 prefiere `.safetensors` y si no `torch.load(weights_only=True)`). Todos no *gated* | OK |
| Inception clean-fid | `inception-2015-12-05.pt` (CDN NVIDIA) se carga con `torch.jit.load` (TorchScript = puede ejecutar código; no hay `weights_only`). Fuente oficial, sin verificación de hash. SHA256 local: `f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4` | **BAJA** |
| Revisiones HF | se descarga `main` (sin `revision=`). Snapshots usados: VAE `f04b2c4b98319346dad8c65879f680b1997b204a`, Phikon `057cc0295895c2df3dd7681a89680da6015cbefe`, resnet18 `491b427b…` | **BAJA** |
| Checkpoints propios | `ema.safetensors` + `config.json` (sin pickle); `train_state.pt` solo con tensores (cargado con `weights_only=True`) | OK |

Recomendaciones: comprobar el SHA256 de Inception antes de `jit.load` y fijar `revision=` en `from_pretrained`/`hf_hub_download`.

## 3. Licencias

> **Actualización 30/12/2026.** El repositorio es público con licencia MIT para el código (`LICENSE`,
> `THIRD_PARTY_NOTICES.md`). `data_preview*.png` (3.2) está en `.gitignore` y nunca se ha subido. La clave DaNNN no
> identifica pacientes: el split original tiene fuga entre láminas (`docs/etapa4/patient_id_search.md`).

| # | Hallazgo | Sev. |
|---|---|---|
| 3.1 | Datos ANORAK (Zenodo 10016027): **uso académico no comercial, no redistribuir parches reales**. `gallery/` vacío; `results/` solo JSON/CSV/MD de métricas; `.gitignore` excluye `*.npy`, `*.safetensors`, `*.pt`, `*.ckpt`, `gallery/**/*.png` | OK |
| 3.2 | `report/figures/data_preview.png` contiene **48 parches reales de train** (no está en `.gitignore`). Aceptable dentro del informe académico con cita, pero **no** debe publicarse en un repositorio público | **MEDIA** |
| 3.3 | Código ANORAK/AIgrading (GPL-3.0): no hay código copiado (grep de referencias y revisión de módulos de datos/eval: implementación propia) | OK |
| 3.4 | GAN: re-implementación de Projected GAN (MIT, verificado vía API de GitHub) con bloques FastGAN (GLU, SLE, InitLayer…) y DiffAugment (BSD-2-Clause, verificado). Atribución presente en `gan/__init__.py` y `gan/blocks.py`. El repo original FastGAN-pytorch ya no es accesible (404) y su licencia no se ha podido verificar (posiblemente GPL-3.0); como el código se ha escrito desde la descripción (no copiado), el riesgo es bajo | **BAJA** |
| 3.5 | No se usa código de StyleGAN2-ADA (Nvidia Source Code License, no comercial) | OK |
| 3.6 | Pesos: SD-VAE MIT; **Phikon licencia Owkin no comercial** (solo métrica secundaria; compatible con uso académico); timm Apache-2.0; Inception (TF original Apache-2.0, port NVIDIA) | OK |

### Tabla de terceros (para el README)

| Componente | Uso en el proyecto | Licencia | Notas |
|---|---|---|---|
| ANORAK dataset (Pan et al., Zenodo 10.5281/zenodo.10016027) | datos de entrenamiento/evaluación | académico, no comercial | no redistribuir parches reales |
| ANORAK figuras (figshare 24599796) / paper Nat Cancer 2024 | validación visual / cita | CC BY 4.0 | |
| AIgrading (github.com/xi11/AIgrading) | solo referencia (mapeo de etiquetas) | GPL-3.0 | no vendorizado |
| `stabilityai/sd-vae-ft-ema` | VAE congelado (latentes) | MIT | safetensors |
| `owkin/phikon` | extractor de dominio (PRDC/DCR) | Owkin non-commercial | safetensors |
| `timm/tf_efficientnet_lite0.in1k` | discriminador proyectado (GAN) | Apache-2.0 | safetensors |
| `timm/resnet18.a1_in1k`, `convnext_tiny.fb_in1k`, DINOv2-S | clasificador / extractor opcional | Apache-2.0 | safetensors |
| Inception-v3 FID (`inception-2015-12-05.pt`, NVIDIA) | FID/KID/PRDC | Apache-2.0 (pesos TF originales) | TorchScript (`jit.load`) |
| Projected GAN (Sauer et al. 2021) | arquitectura GAN (re-implementada) | MIT | |
| FastGAN (Liu et al. 2021) | bloques del generador (re-implementados) | ver repo original (no accesible) | atribución |
| DiffAugment (Zhao et al. 2020) | aumentos del GAN (re-implementados) | BSD-2-Clause | |
| MiDaS (CSM, Ranftl et al.) | fusión de escalas del D | MIT | |
| clean-fid 0.1.35 | resize + Inception | MIT | |
| prdc 0.2 | referencia de PRDC (tests) | MIT | |
| PyTorch, diffusers, transformers, timm, NumPy, SciPy, scikit-learn, Numba | infraestructura | BSD/Apache-2.0/MIT | ver `requirements-lock.txt` |

## 4. Memorización (DCR)

- Implementado: DCR = distancia L2 entre features **L2-normalizadas** al vecino más cercano de **train**; `relative_dcr = mediana(sint→train) / mediana(test→train)`,
  `p5_ratio`, `copy_rate` (fracción de sintéticos con DCR < p1 de test→train), `frac_below_p5_ref`, `min_dcr_syn`; por clase y global, en Inception y Phikon. **OK**
- Variante D8 (`--dcr-d8`): la referencia train se expande a las 8 transformaciones diedrales (detecta copias rotadas/volteadas, relevante porque
  los generadores se entrenan con aumentos diedrales). Test nuevo: sintéticos = rotaciones de train → `relative_dcr ≈ 0`, `copy_rate = 1`. **OK**
- Pendiente: `inception_train_d8` / `phikon_train_d8` aún no están en `{cache}/feats` (8 × 13 365 imágenes → tarea GPU tras los entrenamientos). **BAJA**
- Umbrales recomendados (por clase, sobre todo micropapilar, n=1 131 en train):

| Indicador | Verde | Ámbar | Rojo (memorización) |
|---|---|---|---|
| `relative_dcr` (D8) | ≥ 0.90 | 0.75–0.90 | < 0.75 |
| `p5_ratio` | ≥ 0.80 | 0.60–0.80 | < 0.60 |
| `copy_rate` (esperado ≈ 0.01) | ≤ 0.02 | 0.02–0.05 | > 0.05 |
| `frac_below_p5_ref` (esperado ≈ 0.05) | ≤ 0.08 | 0.08–0.15 | > 0.15 |

  Ante ámbar/rojo: inspeccionar los top-k pares más cercanos (figura) y una comprobación en píxeles a 64 px. DCR **no** es garantía de privacidad
  (*The DCR Delusion*, arXiv:2505.01524). Con la fuga a nivel paciente (1.9) DCR(test→train) puede estar sesgado a la baja, lo que hace el test más laxo.

## 5. Reproducibilidad

| # | Hallazgo | Sev. |
|---|---|---|
| 5.1 | Semillas: split (1234, en `splits.json`), entrenamiento (`seed_everything` + `torch.Generator` por store), muestreo (`--seed`, `torch.Generator` en `sample.py`), clasificador/downstream (seeds 0,1,2), evaluación (seed de config para PRDC/KID/bootstrap), codificación de latentes | OK |
| 5.2 | `requirements-lock.txt` presente (versiones exactas). Contiene una línea `-e c:\users\...` con ruta local y caracteres corruptos, y `torch==2.11.0+cu128` sin `--extra-index-url` | **BAJA** |
| 5.3 | Checkpoints: `config.json` del modelo (arquitectura, objetivo, stats de latente, step); la config completa se guarda en `{logs}/{model}/run_config.json`, **no** junto al checkpoint; no hay commit git (repo sin commits) para registrar el hash del código | **BAJA** |
| 5.4 | Determinismo: `seed_everything(deterministic=False)` y `cudnn.benchmark=True` + TF32/bf16 en entrenamiento → reproducible en distribución, **no bit a bit**. `INTERFACES.md` pide "determinismo documentado" pero no existe esa sección | **BAJA** |
| 5.5 | Splits: SHA256 de las listas de casos en `splits.json` (manifiesto) | OK |

## 6. QA — tests (CPU)

- Suite completa antes de los cambios: **70 passed, 4 skipped** (los 4 son tests GPU: `LUAD_GPU_TESTS`/sin CUDA) en 27 s.
- Añadido `tests/test_integrity.py` (11 tests): mapeo `mask_label_map` de `configs/default.yaml` = mapeo verificado y comprobado sobre una
  máscara hecha a mano con 6 bandas puras a través de `scan_image`; herencia `base:` + *deep merge* + rutas absolutas; todas las configs de
  entrenamiento usan `train.split: train`, heredan el mapeo y tienen rutas pesadas fuera de OneDrive; `gpu_lock` exclusivo entre procesos
  (fichero temporal, nunca el cerrojo real) y desactivable con `LUAD_GPU_LOCK_DISABLE=1`; `evaluate.py` extremo a extremo en CPU sobre carpetas
  diminutas con `--dcr-d8` (detecta copias rotadas).
- Resultado tras los cambios: **81 passed, 4 skipped** (GPU) en 34 s; el test extremo a extremo de `evaluate.py` tarda ~24 s en CPU
  (bootstrap de FID desactivado en el test). Con n=6 por clase la PRDC por clase sale `—` (n ≤ k), como se espera.
- Caminos críticos aún sin test: `sample.py` (CLI completo), `downstream.py`, `encode_latents.py` (requieren GPU/VAE), `aggregate_results.py`.

## 7. Higiene

| # | Hallazgo | Sev. |
|---|---|---|
| 7.1 | Secretos/tokens (grep `hf_…`, `api_key`, `token=`, `password`, claves privadas, e-mail): ninguno | OK |
| 7.2 | Cachés HF fuera de OneDrive: `luad_work/cache/hf` (VAE) y `luad_work/hf_cache` (Phikon, timm) — dos ubicaciones distintas (inconsistente pero seguro) | BAJA |
| 7.3 | Repo: 4.3 MB, ningún fichero > 5 MB; sin scripts temporales; cachés Numba en `bench/__pycache__` (ignorados) | OK |
| 7.4 | `evaluate.py` tomaba `gpu_lock` incluso con `--device cpu` → bloqueo de horas durante un entrenamiento (corregido). `real_floor.py`, `train_classifier.py`, `downstream.py`, `verify_cleanfid.py` tienen el mismo patrón (no corregido) | BAJA |

## 8. Cambios realizados por este agente

1. `tests/test_integrity.py` (nuevo, 11 tests CPU).
2. `scripts/evaluate.py`: en `__main__`, no se adquiere `gpu_lock` si `--device cpu` (sin cambio funcional en GPU).
3. `.gitignore`: añadidos `*.bin`, `*.pth`, `*.onnx`, `*.log`, `.env`, `samples/`.
4. `docs/security_review.md` (este documento).

Ningún cambio en `src/luadgen/models/*`, `scripts/train_*.py` ni `configs/*.yaml`.

## 9. Checklist final

- [x] Splits disjuntos por DaNNN, sin duplicados exactos entre splits, hashes de split registrados
- [x] Latentes alineados con parches y etiquetas; normalización con stats de train
- [x] Clasificador: train / early-stop val / test solo reporte
- [x] FID/KID/PRDC contra test; DCR contra train (+ variante D8)
- [ ] Selección de checkpoint/CFG/pasos **solo con val** (proceso, pendiente de los entrenamientos)
- [ ] Limitación "no disjunto por paciente" en informe y README
- [x] Sin pickle/`torch.load` inseguro/`eval`/`shell=True`; pesos en safetensors
- [ ] Verificar SHA256 de Inception y fijar `revision=` de HF
- [x] Galería y resultados sin parches reales; pesados ignorados en git
- [ ] Sacar `report/figures/data_preview.png` de cualquier publicación pública (o sustituir por figura CC BY de figshare)
- [ ] Tabla de terceros en README
- [ ] Features D8 de train (Inception/Phikon) y DCR-D8 por modelo
- [ ] `requirements-lock.txt` portable; copiar `run_config.json` al directorio del checkpoint; primer commit git
- [ ] Sección de determinismo en README
- [x] Suite de tests CPU en verde
