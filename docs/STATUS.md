# Estado del proyecto (orquestador)

> **▶ Etapa 4 (contribución investigadora): plan en docs/PLAN_ETAPA4.md — S1 empieza 27/11. Paper (Etapa 3) en borrador, pendiente de correcciones de citas.**
> Etapa 1 (cadena v6.1 sobre los 4 modelos v1) TERMINADA el 22/11/2026.

## Hecho
- [x] Research: mapeo etiquetas verificado (1 cri, 2 mic, 3 sol, 4 pap, 5 aci, 6 lep), mpp 0.456 → ventana 281→256, pureza = dominancia≥0.9 & cobertura≥0.4, DaNNN = tile id (no paciente). `docs/research_notes.md`
- [x] Data: 17,354 parches (train 13,365 / val 1,835 / test 2,154), 24/24 tests, dedup OK. lepidic min_tissue 0.40.
- [x] Bench tiling CPU (kernels): Numba band par 586× vs Python puro; SAT memory-bound.
- [x] Eval: clean-fid equivalencia verificada (|ΔFID| 7e-4, 11× más rápido); feats Inception cacheadas; clasificador test macro-F1 0.737.
- [x] gpu_lock inter-proceso (evita spill WDDM).
- [x] Eval completo: 17 tests OK; real_floor.json (val-vs-test Inception: FID global 19.2, intra-oficial 69.0 [FID∞ 60.1], P 0.64, R 0.70, DCR 1.015; @200/clase: FID 25.0 / intra 76.6). ¡Ni lo real cumple <25 intra / P>0.75! → reportar contra el suelo real.
- [x] Latentes reales codificados (19:37).

## Pendiente
- [~] Entrenamientos (150 min/modelo, mismo presupuesto):
  - [x] LDM-DDPM: 19:58→22:28 del 31/10, 17,417 pasos (stop max_minutes), loss 0.297→0.217, ~240 img/s, VRAM pico 5.26 GB.
        ckpt OK en C:/Users/niaib/luad_work/ckpt/ldm/ (ema/model.safetensors + config.json + train_state.pt).
        Preview final: logs/ldm/samples_step17417.png. Cualitativo: micropapilar/sólido/acinar bien; cribiforme
        lavado y sin arquitectura en criba; lepídico poco distinguible de acinar → vigilar en eval por clase.
  - [~] Cola reanudada 01/11 09:43: `bash scripts/run_training_queue.sh 150 flow dit gan` (≈7.5 h GPU,
        fin estimado ≈17:30). Logs: C:/Users/niaib/luad_work/logs/queue/{queue.log,flow.out,dit.out,gan.out}.
        Flow arrancó con el código antiguo → al terminar copiar logs/flow/run_config.json a ckpt/flow/.
        (dit y gan ya guardan run_config.json junto al ckpt.)
- [ ] Bench tiling: re-ejecutar strong scaling multiprocessing con máquina OCIOSA; añadir variante GPU (torch) y `prange` sobre imágenes (grano grueso).
- [ ] Bench sampling (solvers × pasos, img/s, VRAM; bf16 vs fp32; torch.compile si triton-windows).
- [ ] Evaluación completa + downstream (3 semillas) + tabla multiaxial.
- [ ] Galería 200/clase (5 oficiales + cribiforme).
- [x] Security review + QA (sin críticos/altos; 81 tests OK). Acciones derivadas:
  - [ ] Selección de CFG/pasos/checkpoint SOLO en val (`--real-split val`); test una única vez por modelo final.
  - [ ] Evaluación final con `--dcr-d8` (Inception y Phikon).
  - [ ] Caveat de paciente + tabla de terceros (docs/security_review.md) en informe y README.
  - [ ] data_preview.png (parches reales) fuera de repos públicos.
  - [x] Guardar config de entrenamiento junto a ckpt (run_config.json; copiado a mano para ldm). [ ] sección de no-determinismo (TF32/cudnn); lock portable; primer commit (AUTORIZADO por el usuario: hacerlo al final, sin data_preview.png si el repo fuese a publicarse).
- [~] Informe: report/paper.tex compila (6 págs IEEEtran, 31 refs; tectonic en C:/Users/niaib/luad_work/tex_env, añadir Library\bin al PATH). Pendiente: rellenar \PENDING/\TBD (63 celdas), recortar para ≤6 págs, autor = Aibo Ni (hecho), techo de reconstrucción VAE (FID recon vs real, GPU), ~~arreglar leyenda en bench_tiling_speedup.png~~ (hecho 01/11).
- [ ] README.

## Sesión 01/11 (orquestación autónoma multiagente)
- 09:43 cola `flow dit gan` relanzada (fin ≈17:30). 10:04: flow paso 2400, ~265 img/s, VRAM 5.11 GB.
- Agentes (solo CPU, ficheros disjuntos, sin tocar código que importa el entrenamiento):
  - [x] Docs: README.md, docs/REPRODUCIBILITY.md (semillas/determinismo), requirements-lock.txt portable.
  - [x] Writer: paper.tex pulido sin números nuevos (6 págs, 66 \TBD + 14 \PENDING mapeados a scripts).
  - [x] Pipeline: scripts/select_on_val.py (criterio a priori: min FID intra 5 of. en VAL, recall ≥ mejor−0.10),
        vae_recon_ceiling.py, run_post_training.sh (reanudable; D8 feats → selección val → 200/clase → eval test 1 vez
        → techo VAE → downstream 3 semillas → galería del mejor según val → aggregate). sample.py: --truncation (GAN).
  - [x] Profiling: bench/bench_common.py, bench_sampling.py (solvers×pasos, bf16/fp32, CUDA graphs, FLOPs/TFLOPS,
        torch.profiler), bench_train_step.py (escalera fp32→TF32→bf16→channels_last→fused AdamW), plot_benches.py,
        run_benches.sh. torch.compile omitido: triton no instalado. Pico bf16 teórico = SUPUESTO no verificado.
- Lanzado en background (espera QUEUE DONE): run_post_training.sh → run_benches.sh → bench_tiling.py (máquina ociosa;
  json previo en luad_work/bench_tiling_prev.json). Log de la cadena: C:/Users/niaib/luad_work/logs/chain.log.
- Otros: leyenda bench_tiling_speedup.png; run_config.json junto al ckpt; data_preview.png en .gitignore; docstrings
  train_ldm/train_dit corregidos.
- Pendiente tras la cola: corregir rc=$? en run_training_queue.sh (siempre 0); lock/paths portables; rellenar paper;
  primer commit (sin data_preview.png).
- Aviso: en Windows `CUDA_VISIBLE_DEVICES=""` NO oculta la GPU; usar `-1`.
- **11:10 INCIDENCIA:** el portátil entró en suspensión por inactividad (AC, 15 min) 10:24:34→11:09:34 durante el preview
  del paso 5000 del flow; el proceso se congeló y los 45.0 min cuentan en `train_minutes` (preview "2724 s").
  Medidas: (1) keep-awake con SetThreadExecutionState (sin cambiar ajustes de energía; se libera al acabar la cadena);
  (2) cadena v2 `C:/Users/niaib/luad_work/chain.sh`: tras QUEUE DONE → `train_flow.py --resume --total-minutes 195`
  (= 150 min efectivos, mismo presupuesto) → post-training → benches → tiling. Documentar en el informe.
- **11:16 PARADA MANUAL (decisión del usuario):** cola, flow (paso ~5800), cadena y keep-awake detenidos. La cola llegó a
  lanzar DiT ~1 min (matado; logs apartados en logs/dit_s2_aborted_20261101_1116, sin ckpt). GPU libre.
  - Flow: ckpt válido en ckpt/flow = **step 5000, train_minutes 40.5** (guardado 10:24:19, ANTES de la suspensión)
    → reanudar con `--total-minutes 150` da exactamente 150 min efectivos (ya no hace falta el parche de 195).
    metrics.jsonl recortado a step ≤ 5000 (copia íntegra en metrics_hasta_parada_20261101.jsonl / train_hasta_parada_*.log).
  - Arreglado `rc=$?` en run_training_queue.sh (ahora registra el código real).

## Sesión 03/11
- **11:10 cadena v3 relanzada** (procesos desacoplados de la sesión: keep_awake PID 12900, chain.sh vía Git Bash
  PID 13816, train_flow PID 8364). Flow "reanudado en step 5000 (40.5 min previos)", total_min=150.
  Fin estimado: flow ≈13:00 → dit ≈15:30 → gan ≈18:00 → post ≈21:00 → benches+tiling ≈22:00.
- Aviso: desde PowerShell, `bash.exe` resuelve a WSL (System32) → usar `C:\Program Files\Git\bin\bash.exe`.
- Para parar: `taskkill /T /F /PID <chain PID>` y matar python/keep_awake por PID (verificar con Win32_Process).
  OJO: el taskkill /T desde chain.sh NO alcanza a run_training_queue.sh ni a su python (Git Bash rompe el árbol)
  → matar también esos PIDs (buscar por CommandLine).
- [x] **Flow TERMINADO 13:05:** 17,722 pasos, stop total_minutes (train_minutes registrado 154.1: incluye arranque
  del resume/previews; LDM 17,417 pasos / 150.0 min → comparables). Loss 1.367 (step 5000) → 1.334. VRAM pico 5.26 GB.
  ckpt + run_config.json en ckpt/flow/. Previews logs/flow/samples_step{10000,15000,17722}.png.
- **13:07 PARADA MANUAL (usuario):** DiT parado a ~1 min (sin ckpt; logs en logs/dit_s2_aborted_20261103_1307 y
  queue/dit_aborted_20261103_1307.out). Cola, cadena y keep-awake detenidos; GPU libre. La GAN no llegó a arrancar.
  Cadena v3 archivada en luad_work/chain_v3_flow_done.sh; **chain.sh = v4** (dit gan → post → benches → tiling).

## Sesión 04/11
- **18:59 cadena v4 lanzada** (desacoplada: keep_awake PID 43292, chain.sh Git Bash PID 43024). GPU libre al inicio, en AC.
  DiT-S/2 desde cero: 32.5M params, batch 128, step 100 a los 0.7 min, ~299 img/s (2.3 it/s), VRAM pico 5.03 GB.
  Fin estimado: dit ≈21:30 → gan ≈00:00 → post ≈03:00 → benches+tiling ≈04:00 (05/11).
- [x] **DiT TERMINADO 21:29:** 21,912 pasos, stop max_minutes (150.0 min), loss 1.995 (step 100) → 1.358, ~314 img/s,
  VRAM pico 5.19 GB, rc=0. Previews logs/dit_s2/samples_step{5000,10000,...}.png.
- 21:29 GAN arrancada: step 100 a 1.0 min, ~68 img/s (≈610 kimg en 150 min), VRAM pico 5.80 GB, D/G equilibrados.
- **22:20 PARADA MANUAL (usuario, "en el checkpoint más cercano"):** se esperó al ckpt de 200 kimg (escrito completo
  22:19:09: **step 6250, train_minutes 49.6**) y después se mataron cadena v4, cola, train_gan y keep-awake. GPU libre.
  Preview logs/gan/samples_kimg00200.png. Logs post-ckpt (step 6300) se pierden al reanudar (normal).
  Cadena v4 archivada en luad_work/chain_v4_dit_done.sh; **chain.sh = v5** (gan --resume --total-minutes 150
  → post → benches → tiling). Resta ≈100 min de GAN + ≈3.5 h post/benches.
- **22:40 PARADA TEMPRANA de la GAN por FID en VAL (petición del usuario: no gastar GPU de más sin perjudicar
  la investigación).** Análisis previo de la pérdida (difusión): 87–90 % de la caída ocurre en la 1.ª mitad del
  presupuesto; último 30 % = −0.6…−1.0 % (LDM 0.2191→0.2168, Flow 1.3441→1.3359, DiT 1.3720→1.3587), aún por
  encima del ruido. Pero la pérdida NO se usa como criterio: en difusión correlaciona mal con FID en la meseta y
  en la GAN no mide calidad. Implementado `src/luadgen/models/gan/early_stop.py` + integración en trainer.py:
  tras cada ckpt (50 kimg) y al reanudar → 200/clase G-EMA sin truncar, semilla fija 2000 (pareado) → Inception vs
  **val** → criterio = el de select_on_val (min FID intra 5 oficiales, recall ≥ mejor visto − 0.10); mejora si
  < mejor·0.99; paciencia 4 evals (200 kimg), min_kimg 300; mejor G-EMA → ckpt/gan/best/ (run_post_training.sh
  usa best/ si existe: función ckdir); tiempo de evaluación EXCLUIDO de train_minutes (nunca supera 150 min).
  Estado reanudable en ckpt/gan/early_stop.json. Config: configs/gan.yaml `train.early_stop`; `--no-early-stop`.
  Verificado: 2 tests nuevos (decide + integración CPU) → suite 86 passed/1 skipped; smoke GPU con datos reales:
  ~11 s/eval (26 s la 1.ª, carga Inception), VRAM pico 5.89 GB (antes 5.80). Artefactos del smoke borrados.
  **Para el informe:** (1) la GAN usa snapshot elegido en val y la difusión el ckpt final (asimetría: es la
  práctica estándar en GANs, no-monótonas; test intacto); (2) análisis de meseta de pérdida como discusión de
  eficiencia; (3) limitación: sin ckpts intermedios de difusión no se puede medir FID vs presupuesto.
  Corrección: la GAN es Projected GAN + FastGAN-lite (no StyleGAN2-ADA). Filas de previews = orden CLASSES
  (lepidic, acinar, papillary, micropapillary, solid, cribriform).

## Sesión 06/11
- **22:06 cadena v5 lanzada** (desacoplada: keep_awake PID 5180, chain.sh Git Bash PID 4688). GPU libre, en AC.
  GAN reanudada en step 6250 / 49.6 min; ~65–67 img/s, VRAM pico 5.89 GB. Eval inicial de early-stop @200 kimg
  (val): FIDintra5 118.39, FIDglob 65.63, P 0.672, **R 0.042** (recall muy bajo → vigilar colapso de modos).
  Para parar: ver gotchas de sesión 03/11 (matar por PID + CommandLine).
- [x] **GAN TERMINADA 23:49:04 (rc=0):** 18,822 pasos, 602 kimg, stop total_minutes (train_minutes 150.0; 1.8 min de
  evals excluidos), ~67 img/s, VRAM pico 5.89 GB. G 25.2M params, D 2.8M entrenables + 3.3M congelados.
  Early-stop en val (10 evals, ckpt/gan/early_stop.json); **mejor = 450 kimg → ckpt/gan/best/** (lo usa el post):
  | kimg | FIDintra5 | FIDglob | P | R |
  |---|---|---|---|---|
  | 200 | 118.4 | 65.6 | .672 | .042 |
  | 250 | 113.9 | 65.9 | .748 | .023 |
  | 300 | 108.8 | 61.0 | .762 | .055 |
  | 350 | 113.3 | 56.1 | .790 | .063 |
  | 400 | 118.4 | 58.6 | .772 | .070 |
  | **450** | **100.3** | **47.0** | .818 | .077 |
  | 500 | 109.0 | 54.5 | .799 | .089 |
  | 550 | 103.4 | 48.9 | .777 | .118 |
  | 600 | 108.0 | 50.1 | .825 | .100 |
  | 602 (final) | 109.4 | 51.4 | .837 | .093 |
  La paciencia 4/4 se alcanzó justo en el último eval, coincidiendo con el fin de presupuesto.
  **Para el informe:** (1) FID intra @200/clase es ruidoso (±5–10 entre evals); con paciencia 2 se habría parado
  en 400 kimg (FIDintra 118 vs 100) → justifica paciencia 4. (2) Recall muy bajo (0.02–0.12, suelo real 0.70):
  colapso parcial de modos; el filtro "recall ≥ mejor − 0.10" no discrimina con recall < 0.10 (limitación).
  (3) El snapshot elegido (450) no es el de mayor recall (550) → elegir por FID intra penaliza diversidad.
- **23:49 PARADA MANUAL (usuario: "cuando termine la GAN, para y continuamos otro día").** El post-training arrancó
  solo y se mató en la fase D8 (100/13365, sin ficheros escritos; gpu.lock es de SO → liberado). Cadena v5, post y
  keep-awake detenidos; GPU libre. Cadena v5 archivada en luad_work/chain_v5_gan_done.sh; **chain.sh = v6**.
  **Los 4 modelos están entrenados.**

## Sesión 22/11 (deep research + cadena v6.1)
- **Deep research** (6 líneas): `reports/Mejoras generativas LUAD con 8 GB.md` (+ `research_notes/`). Plan acordado
  (deadline blando: finales de diciembre): Etapa 1 = cadena v6.1 sobre los 4 modelos v1 (comparación justa, mismo
  presupuesto) → Etapa 2 = modelos v2 PRE-REGISTRADOS desde la bibliografía (DiT/Flow v2 con snapshots, GAN+LeCam,
  opcional DiT-XL/2+DiffFit como brazo preentrenado aparte) por el MISMO pipeline (val → test una vez) → Etapa 3 = paper.
  Nota: Flow/DiT ya usaban t logit-normal (no es mejora nueva). Sin ckpts intermedios de difusión → autoguidance
  necesita un guía nuevo o los snapshots de los v2.
- **Cambios v6.1 (código, sin reentrenar)**:
  - `models/guidance.py` (nuevo): CFG en intervalo de σ (Kynkäänniemi 2024; salta la pasada incondicional fuera
    del intervalo → NFE contado real) y CADS (Sadat 2024; hook sobre el embedding de clase, solo filas no nulas).
    LDM: σ=sqrt((1−ᾱ)/ᾱ); Flow/DiT: σ=t/(1−t). Solvers LDM nuevos: `unipc` (bh2) y `dpm++k` (Karras).
  - `sample.py`: `--cfg-interval LO HI`, `--cads S [T1 T2]`; perfil con `net_evals_per_image`.
  - `select_on_val.py`: rejilla por etapas A (solver×pasos, cfg 1.5) → B (cfg 1/1.5/2/3 siempre + 1.5–4 × 3
    intervalos) → C (CADS s 0.05/0.1/0.25) — ~25 configs/modelo; mismo criterio a priori sobre todas las filas;
    progreso en `selection_*.partial.json` (reanudable). GAN sin cambios (truncación).
  - `evaluate.py`: espacios Inception + Phikon + **DINOv2 ViT-L/14** (FD_DINOv2; juez no usado en ningún entrenamiento).
    `run_post_training.sh` fase 1 añade D8 de DINOv2 y fase 1b el suelo real DINOv2 (`real_floor.py --no-inception
    --domain dinov2`). `aggregate_results.py`: FD/coverage por espacio y cocientes frente al suelo a n=200/clase.
  - Benches: **triton-windows 3.7.1.post27** instalado (pareja de torch 2.11) → torch.compile funciona (smoke DiT-S/2
    fwd bf16: 929 → 1505 img/s, err. rel. 0.37 %; 1.ª compilación ~50 s). Cachés en `luad_work/tmp/{ind,trc}`
    (rutas cortas). `run_benches.sh` registra nvidia-smi cada 500 ms → `bench/summarize_clocks.py` →
    `results/bench_clocks.json` (reloj SM mediano, potencia, throttling, factor MFU). OJO: `clocks.max.sm` = 3105 MHz.
  - Tests: `tests/test_guidance.py` (11) → suite 94 passed / 4 skipped (CPU). Smoke GPU de la selección completa con
    n=5/clase (LDM 24 configs 1.0 min, DiT 22 configs 0.8 min; ficheros en scratchpad, no en results/).
- **chain.sh = v6.1** (v6 original archivada en luad_work/chain_v6_original.sh).

## (HISTÓRICO, YA EJECUTADO 22/11 — NO relanzar: rehace toda la Etapa 1) Cómo se lanzó la cadena v6.1
```
powershell -ExecutionPolicy Bypass -File C:\Users\niaib\luad_work\keep_awake.ps1     # terminal 1 (o en background)
"C:\Program Files\Git\bin\bash.exe" C:/Users/niaib/luad_work/chain.sh               # terminal 2 (NO el bash de WSL)
```
chain.sh (v6.1): run_post_training.sh (~3–4 h: D8 ×3 espacios, suelo DINOv2, selección por etapas, test, techo
VAE, downstream, galería) → bench/run_benches.sh (~40–50 min, con compile) → bench_tiling.py (máquina ociosa).
Arrancar PRIMERO chain.sh y después keep_awake (keep_awake sale si la última línea de chain.log dice CHAIN DONE).
Log: C:/Users/niaib/luad_work/logs/chain.log (+ logs/queue, logs/post, logs/bench).

### Cadena v6.1 TERMINADA (22/11/2026 20:18)
- post-entrenamiento rc=0 (18:05) · benches rc=0 (19:38) · tiling rc=0 (20:06, CHAIN DONE).
- Val eligió en los 3 modelos de difusión DPM++ **sin CFG** (LDM 20 pasos; Flow/DiT 10): CFG/intervalo/CADS
  quedan dentro del empate del 2 % → gana la opción más barata (criterio pre-registrado).
- Test (cociente vs suelo real n=200/clase, FID intra Inception / FD intra DINOv2 / FD intra Phikon):
  LDM 1.17/1.90/1.24 · Flow 1.20/2.22/1.28 · GAN 1.34/4.00/1.80 · DiT 1.70/3.85/1.65. ΔF1 downstream ≈ 0 en todos.
  FD intra DINOv2 del LDM (132.8) ≈ reconstrucción VAE de val (132.6). Tabla: `results/summary.md|csv`.
- bench_train_step abortó en el peldaño torch.compile de la GAN (aserción de strides de inductor con
  channels_last). Arreglo: reintento NCHW + registro del fallo (`bench_train_step.py`) y `--merge`; GAN
  re-medida con `luad_work/after_chain.sh` (compile NCHW 83.0 img/s vs 68.7 eager). plot_benches ignora
  peldaños fallidos. Copia del JSON parcial: `luad_work/bench_train_step_partial_20261122.json`.
- Relojes (`results/bench_clocks.json`): SM mediana 2490 MHz (máx 3105; factor MFU 1.25), 80 W, 68 °C,
  mayoría de muestras con 0x4 (SW power cap) → limitado por potencia, no por temperatura.
- Siguiente: Etapa 2 (modelos v2 pre-registrados) — requiere OK del usuario para entrenar.

## ▶ PRÓXIMA SESIÓN — Etapa 2 (modelos v2 pre-registrados)
Estado al cerrar (22/11/2026 21:30): Etapa 1 completa y guardada (`results/summary.md|csv`, `selection_*.json`,
`bench_*.json`, `bench_clocks*.json`, galería LDM, figuras en `report/figures/`). Nada corriendo. Deadline blando:
finales de diciembre. Reglas: GPU en serie; selección solo en VAL, test UNA vez por modelo final; mismo presupuesto
(150 min) por modelo; cada v2 pasa por el MISMO `scripts/run_post_training.sh`; reportar solo números medidos.

**Qué dicen los datos de la Etapa 1 (y por qué este orden):**
- LDM es el mejor (FID intra 1.17× suelo); su FD intra DINOv2 ≈ reconstrucción VAE de val → poco margen en el LDM.
- DiT-S/2 es el más débil (1.70× / 3.85×) → mayor margen: prioridad 1.
- CFG/intervalo/CADS no aportan (empate <2 %) → la mejora debe venir del entrenamiento, no del muestreo.
- GAN: colapso de modos (recall Inception 0.07; 0 en DINOv2/Phikon) → fine-tune LeCam.
- torch.compile en entrenamiento: +42–47 % img/s (LDM 234→345, Flow 246→348, DiT 290→412; GAN NCHW 69→83)
  → los v2 entrenan con compile = ~1.45× más pasos en los mismos 150 min (declararlo en el paper).

**Plan de la sesión (en este orden; pedir OK al usuario antes de lanzar cada entrenamiento):**
1. Código (CPU, sin GPU), con tests:
   - `train_utils.py`: snapshots crudos cada N pasos (~300 MB c/u, en `luad_work/ckpt/<run>/snapshots/`),
     snapshot temprano con EMA corta (guía de autoguidance), LR WSD (warmup–stable–decay por tiempo, decay
     en el último ~20 % del presupuesto), `compile: true` en el bucle (cachés en `luad_work/tmp/{ind,trc}`).
   - DiT v2 (`models/dit.py` + `configs/dit_v2.yaml`): REPA (capa ~4, λ=0.5, features precalculadas de un
     codificador que NO se usa para evaluar → NO DINOv2-L ni Phikon; candidato DINOv2-B — comprobar que no
     contamina el FD_DINOv2-L o usar otro), RMSNorm/SwiGLU/RoPE/QK-norm, dirección de velocidad.
   - Flow v2 (`configs/flow_v2.yaml`): WSD + snapshots + compile (logit-normal ya lo tenía).
   - GAN: LeCam desde `ckpt/gan/best` (450 kimg), máx. 38 min, snapshot cada 50 kimg; selección por
     coverage/recall de val + FD Phikon. Después, opcional, D vision-aided (DINOv2-S).
   - Autoguidance en `models/guidance.py` (guía = snapshot temprano) + etapa en `select_on_val.py`.
   - `run_post_training.sh`: aceptar los nombres `dit_v2`, `flow_v2`, `gan_v2` sin tocar los resultados v1.
2. GPU (≈2.5 h cada uno, en serie, con keep_awake): DiT v2 → Flow v2 → GAN LeCam (~40 min) →
   post-entrenamiento de los v2 (val → test una vez).
3. Opcional (brazo preentrenado aparte): DiT-XL/2 + DiffFit sobre los mismos latentes SD-VAE (CC-BY-NC).
4. Etapa 3: paper (`report/paper.tex`, rellenar \TBD/\PENDING con `results/`), README, primer commit
   (sin `data_preview.png` si el repo es público).

**Pendientes menores detectados:**
- `bench_sampling` GAN con CUDA graphs: OOM a B=64/128 (registrado; B=16–32 ≈560 img/s).
- Bug de inductor (compile + channels_last en el backward de la GAN): usar NCHW si se compila la GAN en v2.
- Ficheros auxiliares: `luad_work/after_chain.sh` y `luad_work/keep_awake_after.ps1` (ya usados; reutilizables).

## Sesión 23/11 — Etapa 2 (modelos v2 PRE-REGISTRADOS antes de entrenar)
Decisión del usuario: codificador REPA = **Kaiko ViT-B/16** (DINO sobre TCGA, `hf-hub:1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms`),
NO usado en ninguna métrica → Inception y DINOv2-L limpios; posible afinidad con Phikon (también ViT-B SSL/TCGA) → declararlo.

**Código (CPU, con tests; suite 110+ passed):**
- `train_utils.py`: `lr_schedule: wsd` (decaimiento 1-sqrt en el último 20 % del presupuesto de RELOJ, a 0);
  `ema_extra_decays` (EMAs en paralelo → `ema_{d}.safetensors`); `guide_snapshots` (EMA 0.999 guardada al
  6.25/12.5/25 % del presupuesto → `guide_f*.safetensors` + `guides.json`); `repa` (`RepaTargets`: features por
  parche original, D4 nº k aplicada a la rejilla de tokens); `compile` con cachés en `luad_work/tmp/{ind,trc}`;
  log de términos de pérdida (`loss_mse/dir/repa`).
  Desviación del plan: en vez de snapshots crudos cada N pasos, EMAs en paralelo (la EMA post-hoc no es
  reconstruible desde snapshots crudos espaciados; así la longitud de EMA se elige en VAL sin aproximaciones).
- `dit.py`: opciones v2 (RMSNorm, SwiGLU 2/3, RoPE 2D axial + `pos_emb: none`, QK-norm, proyector REPA en el
  bloque k) — todas off por defecto; los ckpts v1 cargan igual (verificado). DiT-S/2 v2 = 32.48M (= v1) +
  proyector 6.56M (solo entrenamiento).
- `flow_matching.FlowObjective`: `dir_loss_weight` (1−cos de la velocidad, LightningDiT) y `repa_weight`.
- `guidance.py` + `base.py`: autoguidance (`guide=`: g + w·(c−g), guía = misma red menos entrenada);
  `from_checkpoint(weights=...)` para elegir EMA.
- `sample.py`: `--weights`, `--guide`. `select_on_val.py`: etapa **E** (EMA, antes de A; DPM++ 10 [ldm 20] sin CFG)
  y etapa **D** (autoguidance guía × w∈{1.5,2,2.5,3}, después de C); solo si el ckpt trae esos ficheros
  (los v1 no cambian). `chosen_cli` incluye `--weights/--guide`.
- GAN: `lecam` (λ 0.3, EMA 0.99, fórmula del código oficial) + `init_from` (fine-tune) + criterio de snapshot
  `fd_phikon` en `early_stop.py` (FD intra Phikon 5 oficiales s.a. recall Inception).
  Limitación: `ckpt/gan/best` (450 kimg) solo tiene G-EMA → el fine-tune parte del ÚNICO estado completo
  (602 kimg), que se evalúa primero y compite. Total GAN v2 = 150 + 38 min (declarar).
- `run_post_training.sh`: acepta `dit_v2 flow_v2 gan_v2` (kind = nombre sin `_v2`; ckpt/resultados con el
  nombre v2, sin tocar v1); galería = mejor en VAL entre TODAS las selecciones. `run_training_queue.sh`: entradas
  v2 (gan_v2 siempre 38 min) y `QUEUE_LOG`.
- Nuevos: `configs/{dit_v2,flow_v2,gan_v2}.yaml`, `scripts/precompute_repa_feats.py`, `tests/test_v2.py`.

**Pre-registro (no se cambia tras ver resultados):**
| modelo | cambios vs v1 | presupuesto |
|---|---|---|
| dit_v2 | RMSNorm+SwiGLU+RoPE+QK-norm; dir-loss λ1; REPA λ0.5 bloque 4 (Kaiko); WSD; compile; EMAs 0.999/0.9995/0.9999; guías | 150 min |
| flow_v2 | WSD; compile; EMAs; guías | 150 min |
| gan_v2 | LeCam λ0.3 desde 602 kimg; snapshot por FD Phikon cada 25 kimg | +38 min |
Selección: misma rejilla v6.1 + etapas E/D; mismo criterio (FID intra Inception 5 oficiales en VAL, recall −0.10,
empate 2 % → menos NFE). Test UNA vez por modelo final.

**Cómo lanzar (tras OK del usuario), en Git-bash, y keep_awake aparte:**
```
QUEUE_LOG=queue_v2.log "C:/Program Files/Git/bin/bash.exe" scripts/run_training_queue.sh 150 dit_v2 flow_v2 gan_v2
QUEUE_LOG=queue_v2.log "C:/Program Files/Git/bin/bash.exe" scripts/run_post_training.sh dit_v2 flow_v2 gan_v2
```

**Preparación GPU hecha (23/11, sin entrenar):**
- Features REPA: `luad_work/cache/repa/kaiko_vitb16_train.npy` (13365×256×768 fp16, 5.3 GB; 41 s, 323 img/s).
  Chequeo D4 (coseno medio por token feats(D_k x) vs D_k(feats x), 256 parches): 0.92–0.97 según k, frente a
  0.65 entre parches distintos → la aproximación de rotar la rejilla es buena. Meta en `_meta.json`.
- Smokes (compile, 400–500 pasos, ckpts borrados; logs en `luad_work/logs/v2/smoke_*.log`):
  DiT v2 320 img/s, VRAM 5.40 GB (1.ª compilación ~2 min); Flow v2 360 img/s, 4.41 GB; GAN v2 (LeCam) 66 img/s,
  6.21 GB, evaluación de partida en 602 kimg: FID intra 109.4, FD Phikon intra 1354.6, R 0.093 (= v1).
- Arreglos tras el smoke: (1) cos de la pérdida de dirección suavizado (δ=1): con la capa final a cero el
  gradiente explotaba (grad-norm medio 4.6e7 en los 50 primeros pasos → 21); (2) `RepaBatcher`: muestreo en CPU
  + gather en hilo (sin sync GPU→CPU). El throughput no cambió (320 img/s): el coste es el proyector REPA
  (~+20 % FLOPs) y SwiGLU/RoPE/QK-norm, no los datos. Aun así > v1 (eager, ~290 img/s).
- Suite: 116 passed, 1 skipped.

### ▶ PRÓXIMA SESIÓN — lanzar la Etapa 2 (23/11 el usuario decidió NO lanzar aún; nada corriendo, GPU libre)
Todo listo. Cadena = `luad_work/chain_v2.sh` (cola dit_v2 150 → flow_v2 150 → gan_v2 38 min → post-entrenamiento
de los 3; ~8.5–9 h). Con OK del usuario, en este orden:
```
"C:\Program Files\Git\bin\bash.exe" C:/Users/niaib/luad_work/chain_v2.sh            # 1.º (NO el bash de WSL)
powershell -ExecutionPolicy Bypass -File C:\Users\niaib\luad_work\keep_awake.ps1   # 2.º (sale con CHAIN DONE)
```
Logs: `logs/chain.log`, `logs/queue/queue_v2.log` + `{dit_v2,flow_v2,gan_v2}.out`, `logs/<name>/train.log`
(previews cada 5000 pasos), `logs/post/`. Después: Etapa 3 (paper) con v1 + v2.
**Alternativa de uno en uno** (`luad_work/step_v2.sh <dit_v2|flow_v2|gan_v2> [train|post|both]`, mismo keep_awake):
orden recomendado dit_v2 → flow_v2 → gan_v2. No reentrena si ya existe `ckpt/<modelo>/config.json`. Los configs
v2 están PRE-REGISTRADOS: si tras ver un resultado se cambia el config de otro modelo, declararlo en el paper.

## Sesión 24/11 — Etapa 2 DE UNO EN UNO (decisión del usuario: no la cadena completa)
- **18:23 lanzado `step_v2.sh dit_v2`** (entrenar 150 min + post-entrenamiento ~1–1.5 h; fin estimado ≈22:00–22:30).
  PID bash 58248, keep_awake PID 41764 (sale con "CHAIN DONE" en `logs/chain.log`). Arranque OK: VRAM 5.40 GB, compile OK.
- Siguientes (cada uno con OK del usuario, mismo procedimiento: 1.º step_v2.sh, 2.º keep_awake.ps1): `flow_v2` → `gan_v2`.

## Sesión 24/11 (noche) — DiT v2

- 18:23 `step_v2.sh dit_v2`. 19:57 suspensión por tapa (~8 min, contados en el presupuesto); 20:39 **batería agotada** → apagado. Último ckpt: step 15000 @109,5 min (antes del decaimiento WSD).
- Métricas huérfanas 15100–16000 de la ejecución perdida → `luad_work/logs/dit_v2/metrics_lost_run_15100-16000.jsonl` (copia completa: `metrics_backup_before_resume.jsonl`).
- 22:11 reanudado (`luad_work/resume_dit_v2.sh`: `--resume --total-minutes 150`). 22:52 **entrenamiento OK**: 21.100 steps, 150,0 min, loss final 1,867, WSD completo. (Suspensión de ~15 s a las 22:15, despreciable.)
- Post: **selección en val HECHA** → `--solver dpm++ --steps 10 --cfg 2 --weights ema_0.999 --guide guide_f0.25` (autoguidance; FID intra5 val 95,1, P 0,66, R 0,61, Cov 0,69; mejor CFG normal ≈113,5). **Muestreo 200/clase HECHO.**
- 23:20 **PARADA MANUAL** del usuario durante la evaluación en test (el `eval rc=1` del log es por el kill; no hay `results/dit_v2.json`, test no visto).

### ▶ PRÓXIMA SESIÓN
1. Enchufado + tapa abierta. `"C:\Program Files\Git\bin\bash.exe" C:/Users/niaib/luad_work/step_v2.sh dit_v2 post` y después `keep_awake.ps1` → test, techo VAE, downstream, galería (~1 h; salta lo ya hecho).
2. Luego flow_v2 → gan_v2, de uno en uno, solo con OK del usuario.

## Sesión 25/11 — DiT v2 post (reanudado)
- 13:16 `step_v2.sh dit_v2 post` (bash PID 49936) + keep_awake (PID 49160). Enchufado (80 %). Salta selección y
  muestreo (ya hechos) → eval test → techo VAE → downstream → galería (~1 h).
- 13:41 **post dit_v2 TERMINADO** (todo rc=0; eval test 2 min, downstream 16 min, galería ← dit_v2 por mejor FID
  intra en VAL). TEST (una vez), Inception: FID glob 36,5 · FID intra5 86,9 · KID×1e3 19,5 · P 0,532 · R 0,603 ·
  Cov 0,473 · rel-DCR 1,026 · copy 0,003 · acc cond 0,900 · ΔF1 macro +0,011 (baseline 0,727 ± 0,005, 3 semillas).
  vs v1 (dit_s2): FID intra 129,9 → 86,9; recall 0,184 → 0,603. Mejor modelo en FID glob/intra y recall
  (LDM 44,3/89,9; suelo real 19,2/69,0). Tabla: `results/summary.md`.
- Nada corriendo, GPU libre. **Siguiente: flow_v2** (`step_v2.sh flow_v2` + keep_awake; ~2,5 h + post) solo con OK.
- 13:45 **lanzado `step_v2.sh flow_v2`** (entrenar 150 min + post; bash PID 35716, keep_awake PID 41028; enchufado).
  El usuario avisa de que probablemente tendrá que cortar durante el entrenamiento. Ckpt cada 5000 pasos (batch 64×2 a ~2,7 it/s ≈ 31 min; 1.º ≈14:17, luego ≈14:48, 15:19, 15:50);
  el presupuesto cuenta `train_minutes` del ckpt → cortar no gasta presupuesto, solo reloj desde el último ckpt.
  Para reanudar NO usar step_v2.sh (salta el train si existe ckpt/flow_v2/config.json): usar
  `train_flow.py --config configs/flow_v2.yaml --resume --total-minutes 150` y luego post (como resume_dit_v2.sh).
- 13:5x el usuario prevé parar tras el paso 10000 → parada automática armada (CANCELADA, ver 14:20): `luad_work/stop_after_ckpt.sh flow_v2 10000`
  (espera a que `ckpt/flow_v2/config.json` diga step 10000 ≈14:48, mata step_v2/queue/python/keep_awake y lo anota en chain.log).
  **Reanudar (próxima sesión, con OK):** `"C:\Program Files\Git\bin\bash.exe" C:/Users/niaib/luad_work/resume_flow_v2.sh`
  y después keep_awake.ps1 → (ver 14:20 para lo que queda) (incluye todo el decaimiento WSD, que empieza en 120 min) + post (~1 h).
- **14:20 PARADA MANUAL** (usuario, antes del paso 10000): parado en step ~5200; **último ckpt step 5000 @32,5 min**
  (`luad_work/ckpt/flow_v2`). Métricas 5100–5200 → `logs/flow_v2/metrics_lost_run_5100-5200.jsonl` (copia completa:
  `metrics_backup_before_resume.jsonl`). Guías f0.0625/0.125 ya guardados (f0.25 se guardará a 37,5 min al reanudar).
  Nada corriendo, GPU libre.
### ▶ PRÓXIMA SESIÓN
1. Enchufado + tapa abierta. `"C:\Program Files\Git\bin\bash.exe" C:/Users/niaib/luad_work/resume_flow_v2.sh` y después
   `keep_awake.ps1` → ~117,5 min de entrenamiento restantes (WSD decae en los últimos 30) + post (~1 h) ≈ 3 h.
   Si hay que volver a cortar: parar justo tras un ckpt (cada 5000 pasos ≈31 min; `stop_after_ckpt.sh flow_v2 <N>`).
2. Luego gan_v2 (38 min + post), solo con OK.

### Sesión 26/11
- 11:06 **reanudado flow_v2** con `resume_flow_v2.sh` (bash PID 61800, keep_awake PID 60480; enchufado). Reanudó OK en step 5000 / 32.5 min; ~2,75 it/s, loss ~1.365, VRAM pico 4.4 GB. Fin entrenamiento ≈13:05 (150 min, WSD decae desde 120 min ≈12:35) → post (~1 h) ≈14:05, escribe CHAIN DONE. Después: gan_v2 solo con OK.

- 12:22 usuario pide parar en el ckpt 20000 → armado `stop_after_ckpt.sh flow_v2 20000` (PID 67160; ahora también mata `resume_<m>.sh`). Ckpt 20000 ≈12:39 (~124 min, ya ~4 min dentro del decaimiento WSD). Reanudar después: Git-bash `resume_flow_v2.sh` + keep_awake.ps1 (~26 min de entrenamiento + post ~1 h).
- 12:38 **flow_v2 parado** tras ckpt step 20000 @123.8 min (loss 1.329, lr 6.4e-5 ya en decaimiento WSD). rc=1/CHAIN DONE en chain.log = por el kill (anotado). Post NO ejecutado. Nada corriendo, GPU libre. Reanudar (con OK, enchufado y tapa abierta): Git-bash `luad_work/resume_flow_v2.sh` + keep_awake.ps1 → ~26 min entrenamiento + post ~1 h. Después gan_v2.
- 15:59 usuario autoriza encadenar automáticamente en esta sesión → lanzado `luad_work/session_26_11.sh` (flow_v2 resume+post → gan_v2 train+post; escribe `SESION 26/11 AFTER DONE`) + `keep_awake_after.ps1` (PIDs 69132 / 72808, enchufado). flow_v2 reanudó OK en step 20000 (lr 5.8e-5, continuo con el decaimiento). Previsto: flow train ≈16:25, post ≈17:25, gan_v2 ≈18:10, post ≈19:30.
- 16:27 flow_v2 train DONE rc=0 (24,199 steps, 150.0 min). Selección val elegida: dpm++ 10 pasos, ema_0.9999, cfg 1.5 + autoguía guide_f0.25. ~17:12 usuario: **parar tras el post de flow_v2** → matado solo `session_26_11.sh` (gan_v2 NO se lanza), post de flow_v2 sigue; keep_awake_after → keep_awake.ps1 (para en CHAIN DONE). Siguiente sesión: `step_v2.sh gan_v2` + keep_awake.ps1 (con OK).
- **17:29 flow_v2 post DONE** (todo rc=0). TEST Inception: FID glob 34.0 / intra5 80.9 / P 0.570 / R 0.612 / Cov 0.547 / relDCR 1.01 / copy 0.3 %; DINOv2: FID glob 89.5 (dit_v2 88.0) / intra 118.4 (dit_v2 121.7) / R 0.306 (0.226). Clasificador F1 0.919 (dit_v2 0.901). Downstream ΔmacroF1 +0.008 (dit_v2 +0.011). **Nuevo mejor modelo en Inception; galería ahora de flow_v2.** Nada corriendo, GPU libre. Siguiente: gan_v2 (`step_v2.sh gan_v2` + keep_awake.ps1, ~38 min + post) solo con OK.
- 21:14 usuario: "continua con el proceso" → lanzado `step_v2.sh gan_v2` (bash PID 30064, keep_awake PID 22560; enchufado). Fine-tune LeCam (λ=0.3) desde ckpt/gan 602 kimg; ~66 img/s, VRAM pico 6.2 GB.
- 21:55 gan_v2 train DONE rc=0: 755 kimg, 38.0 min (max_minutes; 8 evals early-stop, 1.8 min excluidos). Mejor val (fd_phikon) @725 kimg → `ckpt/gan_v2/best` (usado en post).
- **22:15 gan_v2 post DONE** (todo rc=0, ~20 min). TEST Inception: FID glob 44.8 / intra5 102.7 / KID 21.5 / P 0.824 / R 0.087 / Cov 0.593 / relDCR 0.94 / copy 2.0 % / cond.acc 0.875 / ΔF1 +0.003 — prácticamente igual que gan v1 (45.0/102.3/R 0.073). DINOv2 FID glob 220 (gan 232), Phikon 975 (gan 1056); recall DINOv2/Phikon sigue en 0 → LeCam NO arregla el colapso de modos. Galería sigue de flow_v2. **ETAPA 2 COMPLETA.** Nada corriendo, GPU libre. Siguiente: Etapa 3 (paper).

## Sesión 26/11 (noche) — Etapa 3: paper
- 22:20–22:35 **paper.tex reescrito con resultados v1+v2** (copia del borrador anterior: `luad_work/paper_backup_20261126.tex`).
  Compila con tectonic (Library\bin de `luad_work/tex_env` en PATH) → **6 págs, 0 overfull, sin \TBD/\PENDING**.
  Tablas: multiaxial (7 modelos + suelo@200 + rec. VAE val), FID por clase, selección en val por familia de guía,
  cocientes vs suelo por codificador. Figuras: galería nueva `figures/gallery_models.jpg`
  (`report/make_gallery_fig.py`: primeras 3 muestras de test por clase de LDM/FM-UNet v2/DiT v2/GAN v2, sin selección),
  bench_tiling_speedup.png, bench_train_opt.png. 10 refs nuevas en refs.bib (autoguidance, REPA, LeCam, WSD, DINOv2,
  Stein 2023, CFG-intervalo, CADS, LightningDiT, Kaiko).
- Hallazgos nuevos que recoge el paper: (1) autoguía = palanca dominante en val (DiT v2 116.4→95.1, FM v2 97.2→92.8);
  receta v2 sin guía: DiT −11 %, FM −2 %; (2) misma semilla → misma composición en LDM/FM v2/DiT v2; artefactos
  verdes (tinta) en papilar; (3) varios modelos quedan bajo el suelo val@200 en lepídico (suelo no es cota estricta);
  (4) tiling 22/11: tiempos 1 hilo varían hasta 2.9× entre pasadas (CPU híbrida) → se reportan órdenes de magnitud.
- Pendiente Etapa 3: revisión del usuario; README (resultados finales); primer commit (autorizado, sin data_preview.png).

## ▶ ETAPA 4 — contribución investigadora (plan aprobado por el usuario 26/11)
Informe de novedad: `../reports/Contribución científica de LUAD Gen.md` (raíz del proyecto). Plan + pre-registro:
**`docs/PLAN_ETAPA4.md`** (líneas 1 calibración de evaluación, 2 autoguía vs fracción de datos [GPU, OK por sesión],
3 downstream con pocos datos y generador del MISMO subconjunto; ≈25–28 h GPU; S1 = correcciones de citas del paper +
búsqueda de IDs de paciente + código). Nada lanzado aún.

## Sesión 27/11 — Etapa 4, semana 1 (solo CPU; GPU sin usar)
- **0.3 código (hecho, 122 tests OK):** `src/luadgen/data/subsets.py` + `scripts/build_subsets.py` (subconjuntos
  anidados 10/25/50 % por grupo DaNNN, semilla 1234 → `splits_subsets.json` en cache/patches y results/);
  `data.subset` en `train_utils` (normalización por canal del propio subconjunto; REPA filtrado);
  `configs/flow_v2_f{10,25,50}.yaml`; `downstream.py --real-frac/--syn-ratio/--syn-only` + predicciones por parche
  (`results/downstream_preds/*.npz`, sufijos `_fNN/_sN/_rR/_synonly` para no pisar resultados previos);
  `src/luadgen/eval/bootstrap.py` + `scripts/grouped_bootstrap.py` (IC95 agrupado + Holm); `tests/test_stage4.py`.
  Pendiente: `calibration.py`, CMMD, codificador nuevo.
- **0.1 paper (hecho, falta revisión del usuario):** 18 cambios de citas/afirmaciones (tabla del informe) y 36
  referencias verificadas en refs.bib (descartadas: página NVIDIA no verificable, issue PyTorch #206645 que no
  coincide con lo afirmado). Welch real del downstream: p=0.055 (F1), p=0.063 (micropapilar). **Ahora ocupa 8
  páginas (límite 6)** → decisión (a)/(b) del plan pendiente. Backup: luad_work/paper_backup_20261127.tex.
- **0.2 pacientes — HALLAZGO:** sin mapa oficial, pero los nombres `trainNNN_DaK` ordenados por NNN forman 47
  tramos con Da creciente (≈366 esperados al azar) = láminas inferidas (corroborado por color y fecha de las
  máscaras; detalles en `docs/etapa4/patient_id_search.md`, `inferred_wsi_groups.csv`). **Las 47 láminas aparecen
  en ≥2 splits: el split actual NO es disjunto por lámina/paciente** (Da es un índice de rejilla, el mismo número
  en láminas distintas no significa nada). Lepídico solo en 13 láminas. **Decisión del usuario pendiente** antes
  de cualquier GPU de la Etapa 4 (los subconjuntos por DaNNN quedarían obsoletos si se re-parte por lámina).
- **Decisión del usuario (27/11):**
  - "Etapa 4 por lámina". Las Etapas 1/2 se quedan en el paper con la fuga declarada (paper.tex: Datos, con un párrafo sobre la fuga, y Discusión (i)).
  - Paper: **sin límite de páginas por ahora** ("paper completo y detallado"); ocupa 8 páginas.
  - Enmienda 1 en `docs/PLAN_ETAPA4.md`.
- **Hecho (CPU):**
  - `build_dataset` con `data.group_by: slide` y `split_method: random_search`. Regresión: el modo DaNNN reproduce bit a bit los splits y metas de las Etapas 1/2.
  - `cache_slide/patches` construido (43 láminas, 26/8/8; 17 354 parches; 0 láminas en más de un split, comprobado también con los 47 tramos).
  - `splits_subsets.json` por lámina en `cache_slide/patches` y `results/slide`.
  - `configs/data_slide.yaml`, `flow_v2_slide{,_f10,_f25,_f50}.yaml`.
  - `$LUADGEN_CONFIG` en `load_config`. `run_post_training.sh` resuelve con él la caché, `results/slide`, `samples_data_slide` y `logs/post_data_slide`, sin galería y con la fase 1a de suelo si falta. El modo por defecto es idéntico, comprobado en DRY_RUN.
  - Cola: `flow_v2_slide*`. Junction `cache_slide/hf` → `cache/hf`. 125 tests OK.
  - Borrados los subconjuntos por DaNNN y `configs/flow_v2_f*.yaml` (obsoletos).
- **▶ SIGUIENTE (con OK de GPU):** Git-bash `luad_work/session_slide_1.sh` y después `keep_awake.ps1`. Unas 4.5–5 h: latentes, `flow_v2_slide` (150 min) y post. Enchufado y con la tapa abierta.
- **CPU pendiente:** `calibration.py` (línea 1, con 1f), CMMD, codificador nuevo y revisión del paper por el usuario.
- **Sesión cerrada 27/11** por el usuario ("para la siguiente sesión"): nada en marcha, GPU libre. Empezar la próxima por el ▶ SIGUIENTE de arriba.

## Sesión 29/11 — GPU sesión 1 (split por lámina) + línea 1 en CPU, en paralelo (OK del usuario)
- **11:15 lanzado** `luad_work/session_slide_1.sh` (bash 21068) + `keep_awake.ps1` (13548), enchufado. Latentes
  ≈ 6 parches/s (×8 diedrales) → fin ≈12:00; luego `flow_v2_slide` 150 min y post ≈1.5–2 h (fin ≈16:30–17:00).
- **Código (CPU, 137 tests OK):**
  - `src/luadgen/eval/calibration.py`: 1a `floor_grouping` (val vs mitad B del test frente a mitad A no agrupada,
    misma B, y frente a mitades del test disjuntas por lámina), 1c `n_sweep`, 1d `rank_stability` (τ de Kendall
    entre n y entre espacios; métrica por espacio, CMMD en CLIP), 1e `floor_ratios`, 1f `leak_inflation`.
  - `scripts/calibration.py` (solo cachés; nunca extrae; `--threads` para no quitar CPU al entrenamiento;
    `--syn-suffix _cal400`; `--compare-1f`). Grupos = lámina inferida (`infer_slide_ids`, merge_drop=100).
  - `metrics.cmmd` (implementación de referencia: RBF σ=10 sobre CLIP normalizado, estimador V, ×1000).
  - Extractores nuevos en `features.py`: `clip` (timm ViT-L/14@336 OpenAI, safetensors), `hoptimus0`
    (Bioptimus, Apache-2.0, **gated**: requiere sesión de HF), `phikon2` (Owkin, sin gating). `synthetic_features(cache_only=)`.
  - `scripts/cache_features.py` (GPU) y `luad_work/session_cal_1.sh` (**no lanzado; necesita OK**): 400/clase
    nuevas con semilla 2 de los 7 modelos → features → calibración completa (con fuga y por lámina) → 1f.
- **Preliminar en marcha (CPU, 6 hilos):** calibración del split con fuga con las 200/clase existentes
  (n ∈ {50,100,200}, 200 réplicas) → `results/calibration.json`. Al terminar, renombrar a
  `calibration_prelim200*` (lo sustituye la versión con 400/clase). Smoke (2 réplicas, Inception): suelo no
  agrupado / val ≈ 0.62 en FID intra; mitades por lámina dentro del test / val ≈ 1.27; flow_v2 a n=200 = 80.9
  (= oficial, comprobación).
- **H-optimus-0:** el usuario inició sesión en HF (`hf auth login`) y aceptó las condiciones; acceso comprobado;
  pesos (4.5 GB) en `luad_work/hf_cache`; se carga en bf16 en GPU. Smoke en CPU: hoptimus0 1536-d, clip 768-d OK.
- **12:00 lanzado** `luad_work/session_cal_1.sh` con `HOPTIMUS=1` (bash 8408): espera a "session_slide_1 CHAIN DONE"
  y luego 400/clase (semilla 2) → features (inception/dinov2/phikon/clip/hoptimus0) → calibración completa
  (con fuga n ≤ 400 y por lámina) → 1f. Renombra antes la preliminar a `calibration_prelim200*`.
  Fin estimado ≈ 20:00–21:00 (la parte CPU final, 2–3 h, ya no necesita la GPU).
- **13:42 calibración preliminar DONE** (split con fuga, 200/clase, 20 réplicas en 1a y 200 en 1c; `results/calibration.json`, se renombrará a prelim200):
  - 1a, FID intra (5 oficiales). Cociente frente a val-vs-test:
    - Mitades no agrupadas del test: 0.60 (Inception), 0.40 (DINOv2), 0.25 (Phikon). Recall +0.18/+0.22/+0.48; coverage +0.38/+0.41/+0.68.
    - Mitades del test disjuntas por lámina: 1.34 / 1.29 / 1.63.
    - OJO: en el split con fuga, val-vs-test tampoco es disjunto por lámina. La condición limpia es la de mitades por lámina (con la mitad de láminas). Cuantificarlo es el 1f.
  - 1d: con 200/clase, τ ≥ 0.8 ya a n=50 en los 3 espacios (mediana τ 50→100 = 0.9). n=200 usa las 200 muestras fijas, así que hay que esperar a las 400/clase.
  - Concordancia entre espacios (τ FID a n=200): Inception–DINOv2 0.81, DINOv2–Phikon 0.71, Inception–Phikon 0.52.
  - 1e, cociente frente al suelo a n=200: GAN 1.34 (Inception), 3.97 (DINOv2), 1.80 (Phikon); flow_v2 1.06 / 1.68 / 1.21.
- **16:13 session_slide_1 DONE** (todo rc=0). Test de flow_v2_slide frente al suelo con val (200/clase):
  - FID intra: Inception 93.3 / 89.4 = 1.04×; DINOv2 127.7 / 74.9 = 1.70×; Phikon 1118 / 1016 = 1.10×.
  - Downstream en el split por lámina: real 0.591 macro-F1 frente a real+sint 0.570 (**Δ −0.022**). Micropapilar +0.024, papilar −0.128.
- **16:54 la parte GPU de session_cal_1 terminó** (400/clase de los 7 modelos; features de inception/dinov2/phikon/clip/hoptimus0 en con fuga, y clip/hoptimus0 por lámina). La preliminar quedó renombrada a `calibration_prelim200*`.
- **17:35 PARADO por el usuario**, durante la calibración CPU (Inception a medias, no guardado). Procesos matados y GPU libre.
  - Motivo: secuencial ≈ 9–10 h. La CPU va al 16 %; las matrices pequeñas no escalan con hilos.
  - `calibration.py` ya es reanudable: salta espacios guardados; `--force` para recalcular.
- **▶ PRÓXIMA SESIÓN (solo CPU, ~2.5–3 h):** paralelizar `calibration.py`:
  - Un proceso por espacio con `--spaces X --out results/calibration_X.json`, 2–4 hilos cada uno.
  - Añadir `--merge`, que junta los JSON y npz y calcula `rank_stability` (1d) con todos los espacios.
  - Lo mismo para el split por lámina (`--config configs/data_slide.yaml --syn-suffix "" --ns 50 100 200`). Después, `--compare-1f`.
  - Misma semilla y 200 réplicas (pre-registro). No hace falta GPU: todas las features están cacheadas.

## Sesión 05/12 — calibración (línea 1) paralelizada por espacio (solo CPU)
- **Código:**
  - `scripts/calibration.py --merge J1 J2 … --out X.json` junta las salidas por espacio y copia los npz a `X_sweep_<espacio>.npz`.
    Exige el mismo protocolo (ns, réplicas, modelos, syn_dirs, group_col) y calcula 1d con todos los espacios.
  - Log de progreso cada 10 réplicas en 1c (callback de `n_sweep`; no cambia los resultados).
  - Smoke (2 réplicas, dinov2 + clip): dos procesos + `--merge` dan **el mismo JSON** que un solo proceso, 1d incluida. 134 tests OK, 5 omitidos.
- **08:32 lanzado** `luad_work/session_cal_2.sh` (bash 26308) + `keep_awake.ps1` (10300), enchufado:
  - Split con fuga: 5 procesos (inception, dinov2, phikon, clip, hoptimus0), n ∈ {50,100,200,400}, 200 réplicas, 4 hilos cada uno.
  - Split por lámina: 5 procesos, n ∈ {50,100,200}, 1 hilo cada uno.
  - Después: merge → `results/calibration.json` y `results/slide/calibration.json`, y 1f → `results/slide/calibration_1f.json`.
  - Logs en `luad_work/logs/etapa4/cal_{leaky,slide}_<espacio>.log`; fin = "session_cal_2 CHAIN DONE" en `chain.log`.
- **Procesos `python.exe` previos (PIDs 8196/8336):** son el servicio de Windows `TelegramAssistant`, que lanza vía NSSM el `bot.py` del usuario.
  - Consumo: ~150 MB, CPU despreciable, sin GPU.
  - No estorban, así que no se apagan.
- **El usuario pidió trabajo automatizado hasta su vuelta**, con criterio de parada en GPU contra el sobreajuste.
  - **Enmienda 2** en `docs/PLAN_ETAPA4.md`: parada temprana por validación (`src/luadgen/models/val_early_stop.py`).
  - Funcionamiento:
    - Evalúa en val cada 12.5 min con 200/clase.
    - Tiene guardas anti-colapso (recall) y anti-memorización (DCR frente al subconjunto de entrenamiento ×8).
    - Paciencia 3; nunca antes de 37.5 min.
    - Al disparar adelanta el enfriamiento WSD.
    - El post-entrenamiento usa `best/` si la mejor evaluación no es la final.
  - Integrada en `train_utils.train`: el tiempo de evaluación queda fuera del presupuesto. Hay 7 tests nuevos.
  - Smoke en GPU con el 10 % OK: disparo, enfriamiento, `stop_reason=early_stop`, `best/` cargable; pico de 5.8 GB.
  - Bloque `train.early_stop` añadido a `configs/flow_v2_slide_f{10,25,50}.yaml`.
- **08:46 lanzado** `luad_work/session_l2.sh` (bash 4048) + `keep_awake_l2.ps1` (23516).
  - `keep_awake_l2.ps1` solo se libera con "session_l2 CHAIN DONE", no con el CHAIN DONE de session_cal_2.
  - Para cada f ∈ {10, 25, 50}: train (≤150 min) → post con data_slide y `SKIP_DOWNSTREAM=1`.
  - Antes de cada train espera a que esté enchufado.
  - Velocidad de f10: 2.82 it/s, igual que flow_v2_slide (2.81), aunque la calibración corre en paralelo. Los procesos de calibración están en prioridad BelowNormal.
- **08:51 lanzado** `luad_work/session_l2b.sh` (bash 27988) + `keep_awake_until.ps1 -Marker "session_l2b CHAIN DONE"` (13908).
  - Espera a session_l2 y ejecuta `scripts/ag_ablation.py` (nuevo) sobre flow_v2_slide, f50, f25 y f10.
  - (i) mejor sin guía y (ii) mejor con autoguía, elegidas en val con el criterio de `select_on_val.choose` dentro de cada familia.
  - Test con 3 semillas (10, 11, 12) × 200/clase → `results/slide/ag_ablation_<m>.json`, con Δ_AG = 1 − FID(ii)/FID(i).
  - En flow_v2_slide: (i) = dpm++ 10 sin guía, EMA 0.9999; (ii) = autoguía w=2 con guide_f0.25.
- **09:03 incidente (resuelto, sin daño):**
  - Qué pasó: l2b y l3 esperaban con `grep "session_lX CHAIN DONE"`, pero su propio mensaje de inicio ("espera a session_lX CHAIN DONE") contenía el marcador. Arrancaron sin esperar.
  - Por qué no hubo daño: el `gpu_lock` del entrenamiento hizo esperar a los dos `sample.py`, así que nada corrió en paralelo en la GPU. Los maté a las 09:03; el entrenamiento de f10 siguió intacto.
  - Efecto secundario: los keep-awake con `Select-String` también se liberaron.
  - Arreglo:
    - Las esperas usan `grep -qx '\[[0-9:]*\] <marcador>'`, solo la línea exacta.
    - Los mensajes de inicio ya no contienen el marcador.
    - Un solo keep-awake para toda la secuencia: `keep_awake_until.ps1 -Marker "session_l3 CHAIN DONE" -Hours 48` (PID 24716, regex anclada).
  - Líneas falsas de `chain.log` anotadas.
- **09:04 relanzados en espera:** `session_l2b.sh` (bash 11652) y `session_l3.sh` (bash 31600, nuevo).
- **`session_l3.sh` (línea 3, después de l2b):**
  - Pools de sintéticos con semilla 3 y la configuración elegida en val de cada modelo: flow_v2_slide con 2× n_c (25 084) y cada f con la clase mayor del subconjunto.
  - 3a: baseline, r0.5, r1, r2, rebalanceo y solo sintéticos.
  - 3b: para cada f, baseline_f, f-gen con rebalanceo, f-gen 1× y oráculo 1× con flow_v2_slide.
  - 5 semillas; el clasificador ya tenía parada temprana en val (paciencia 4) y restaura el mejor epoch.
  - Logs en `luad_work/logs/etapa4/l3/`.
- **Duración estimada de la secuencia GPU:** l2 ≈ 8–10 h, l2b ≈ 1.5 h, l3 ≈ 8–9 h. Se puede parar en cualquier punto (todo es reanudable).
- **09:56 calibración DONE** (session_cal_2, todo rc=0). Tardó **1 h 24 min**, frente a las 9–10 h en secuencial.
  - Salidas: `results/calibration.json`, `results/slide/calibration.json`, `results/slide/calibration_1f.json` y el resumen `results/calibration_summary.md` (generado con el nuevo `scripts/summarize_calibration.py`).
  - **1a, suelo no agrupado (mitades del mismo test, estilo medigan) / val→test:**
    - Split con fuga: 0.60 (Inception), 0.40 (DINOv2), 0.25 (Phikon), 0.44 (CLIP), 0.34 (H-optimus-0).
    - Split por lámina: 0.51 / 0.36 / 0.18 / 0.34 / 0.30.
    - Conclusión: **el suelo no agrupado es entre 2 y 5 veces más optimista**. Recall +0.18…+0.74 y coverage +0.38…+0.90.
  - **1d:** el orden de los 7 modelos es estable ya con **n=50 por clase en los 5 espacios** (mediana τ(50→100) de 0.81 a 0.90; τ(200→400) de 0.90 a 1.00).
    - Concordancia entre espacios a n=400: τ de 0.52 (Phikon–CLIP) a 0.90 (Inception–CLIP, DINOv2–Phikon, DINOv2–H-optimus).
  - **1e:** Inception penaliza poco a la GAN (1.38× el suelo) frente a DINOv2 (4.08×), CLIP-CMMD (4.25×) y H-optimus (2.33×).
    - flow_v2 es el mejor en 4 de 5 espacios; en CLIP-CMMD gana dit_v2 (2.49 frente a 2.56).
  - **1f, a n=200:** la fuga rebaja el suelo FID val→test a 0.86× (Inception), 0.94× (DINOv2), 0.77× (Phikon), 0.79× (CLIP) y 0.84× (H-optimus), e infla el recall (H-optimus 0.53 frente a 0.155; Phikon 0.48 frente a 0.165).
- **f10, parada temprana en val (Enmienda 2 en acción):**

  | Min | FID intra val | Recall | memo (esperado ≈ 0.05) | copy (esperado ≈ 0.01) | ¿Admisible? |
  |---|---|---|---|---|---|
  | 12.5 | 201.8 | 0.007 | 0.005 | 0.000 | sí |
  | 25 | 154.7 | 0.033 | 0.074 | 0.041 | **sí, la mejor** |
  | 37.5 | 144.5 | 0.079 | 0.107 | 0.058 | no |
  | 50 | 139.6 | 0.079 | 0.128 | 0.071 | no |
  | 62.5 | 139.2 | 0.088 | 0.175 | 0.090 | no → **disparo** |

  - El FID en val sigue bajando un poco, pero la memorización sube sin parar: la fracción de sintéticos más cerca del train que el p5 de val pasa de 0.07 a 0.175, y la de copias de 0.04 a 0.09.
  - Es el patrón de sobreajuste esperado con 1208 parches. Como referencia, flow_v2_slide al 100 % da memo 0.07 en test.
  - Enfriamiento adelantado: 15.6 min desde los 62.5 min; fin ≈ 78 min, en vez de 150.
  - Pasará al post-entrenamiento el snapshot `best/` de los 25 min, con guías 0.0625 y 0.125.
  - Matiz para el paper: con el split por lámina, val tiene láminas distintas, así que "memo" mezcla copia con ajuste a la apariencia de las láminas del train. Aun así, copy (por debajo del p1) a 9× lo esperado indica copia real.
- **10:13 f10 train DONE** (rc=0):
  - `stop_reason=early_stop`, 13 020 pasos, **78.1 min de 150**, más ~12 min de evaluaciones.
  - Durante el enfriamiento el FID en val empeoró: 144.9 a los 75 min y 146.1 al final, con memo 0.18 y copy 0.11. El enfriamiento con sobreajuste no recupera nada.
  - Elegido `best/`: paso 4021, 25 min, con guías 0.0625 y 0.125. El post arrancó a las 10:13 con `best/`.
- **10:53 f10 post DONE** (todo rc=0; selección 22 min, test 14 min).
  - Configuración elegida en val: dpm++ 10 pasos, **autoguía w=2 con guide_f0.0625**.
  - **Test** (Inception; entre paréntesis, flow_v2_slide al 100 %):
    - FID global 52.5 (41.7); FID intra 5 oficiales 133.7 (93.3).
    - Recall 0.261 (0.608); coverage 0.325 (0.406).
    - DCR relativo 1.02 (0.97); copy 0.015 (0.020).
    - Accuracy condicional 0.662 (0.919).
  - En DINOv2: FD intra 195 (128), recall 0.05 (0.33).
  - El snapshot elegido por la parada temprana no copia en test. El DCR de test se mide frente al train COMPLETO ×8, menos sensible a copias del 10 %.
  - Pagan el precio la diversidad y la condicionalidad: 1 sola lámina para micropapilar, sólido y cribiforme.
- **10:53 START f25** (session_l2, automático).
- **12:37 f25 train DONE** (rc=0):
  - `stop_reason=early_stop`, 15 687 pasos, **93.8 min de 150**, más ~15 min de evaluaciones.
  - Curva en val (FIDintra5 / R / memo / copy):
    - 12.5 min: 191.1 / 0.003 / 0.001 / 0.000
    - 25 min: 139.2 / 0.055 / 0.036 / 0.015
    - **37.5 min: 127.6 / 0.099 / 0.080 / 0.028 (mejor admisible)**
    - 50 min: 123.3 / 0.140 / 0.107 / 0.043. Mejora un 3.4 %, pero memo 0.107 > 0.10, así que no es admisible.
    - 62.5 min: 123.4; 75 min: 122.3, con memo 0.13 y 0.12, tampoco admisibles. Disparo con paciencia 3/3 y enfriamiento de 18.8 min.
    - Final (93.8 min): 122.8 / 0.160 / 0.110 / 0.047.
  - Más allá del paso 6113 el FID solo mejora un 4 % y siempre por encima del umbral de memorización: la regla de la Enmienda 2 actúa como guardia de sobreajuste, como se pretendía.
  - Elegido `best/`: paso 6113, 37.5 min, con guías 0.0625 y 0.125. guide_f0.25 coincide con el paso elegido y se excluye. El post arrancó a las 12:38 con `best/`.
- **13:05 f25 post DONE** (rc=0).
  - Configuración elegida en val: dpm++ 10 pasos, ema_0.999, **autoguía w=2.5 con guide_f0.125**.
  - **Test** (Inception; entre paréntesis, f10 / 100 %):
    - FID global 49.8 (52.5 / 41.7); FID intra 5 oficiales **111.2** (133.7 / 93.3).
    - Recall 0.375 (0.261 / 0.608); coverage 0.346.
    - DCR relativo 1.00; copy 0.022 (0.015 / 0.020).
    - Accuracy condicional 0.809 (0.662 / 0.919).
  - DINOv2: FD intra 185 (195 / 128), recall 0.16 (0.05 / 0.33).
  - Monótono en f, sin copias en test. El peor es lepidic (FID 131.5, acc. condicional 0.48).
- **13:06 START f50** (session_l2, automático).
- **16:04 f50 train DONE** (rc=0):
  - `stop_reason=max_minutes`: llegó a los 150 min sin agotar la paciencia; la 3/3 se alcanzó justo a los 150 min. 23 645 pasos.
  - Curva en val (FIDintra5 / R / memo):
    - 37.5 min: 119.5 / 0.111 / 0.026
    - 62.5 min: 111.8 / 0.187 / 0.038
    - 87.5 min: 108.6 / 0.243 / 0.061
    - **112.5 min: 106.9 / 0.317 / 0.067 (mejor)**
    - 125 min: 106.8; 137.5 min: 107.0; 150 min: 107.3, con memo 0.07–0.08.
  - Con el 50 % la memorización se mantiene por debajo de 0.10 todo el presupuesto (con f10 y f25 se cruzaba hacia los 37–50 min). El modelo aún aprendía hasta ~113 min.
  - Elegido `best/`: paso 17 412, con guías 0.0625, 0.125 y 0.25.
  - **Incidencia de rendimiento:**
    - Qué pasó: entre las 13:48 y las 14:13 el entrenamiento bajó a ~0.8 it/s (lo normal es 2.8), y la evaluación de los 50 min tardó 822 s en lugar de ~66 s.
    - Causa: no identificada. No hay eventos de energía en el registro del sistema; carga externa o throttling.
    - Efecto: el reloj es de minutos de entrenamiento, así que f50 hizo ~1 400 pasos menos (~6 %) de los que le tocarían a 2.8 it/s. El tiempo de evaluación queda excluido del presupuesto. Es una advertencia menor para la comparación de "mismo cómputo".
- **16:48 f50 post DONE** (rc=0).
  - Configuración elegida en val: dpm++ 10 pasos, ema_0.999, **autoguía w=2.5 con guide_f0.25**.
  - **Test** (Inception): FID global 44.3; FID intra 5 oficiales **99.9** (f10 133.7 / f25 111.2 / 100 % 93.3).
  - Recall 0.521; coverage 0.376; DCR relativo 0.99; copy 0.013; accuracy condicional 0.879.
  - DINOv2: FD intra 160.8, recall 0.225.
  - Del hueco f10→100 % cierra el 84 % en FID intra y el 75 % en recall.
- **17:39 session_l2b DONE: ablación de autoguía en TEST** (3 semillas × 200/clase; (i)/(ii) elegidos en val dentro de cada familia).

  | modelo | real f | FID (i) sin AG | FID (ii) con AG | **Δ_AG** | DINOv2 (i)→(ii) | recall (i)→(ii) |
  |---|---|---|---|---|---|---|
  | flow_v2_slide | 1.0 | 97.4 ± 1.8 | 90.7 ± 2.4 | **+0.069 ± 0.008** | 152.5→128.7 | 0.50→0.67 |
  | f50 | 0.485 | 109.9 ± 1.1 | 99.5 ± 1.7 | **+0.094 ± 0.010** | 188.4→156.9 | 0.29→0.51 |
  | f25 | 0.225 | 129.7 ± 0.1 | 109.2 ± 0.6 | **+0.158 ± 0.005** | 258.1→180.9 | 0.15→0.41 |
  | f10 | 0.096 | 166.5 ± 1.5 | 132.1 ± 1.6 | **+0.207 ± 0.003** | 372.5→198.0 | 0.10→0.31 |

  - **Hipótesis de la línea 2 confirmada en dirección:** Δ_AG crece de forma monótona al bajar la fracción de datos (0.07 → 0.09 → 0.16 → 0.21), en las 3 semillas y en los dos espacios.
  - Falta la regresión de Δ_AG sobre log f, con las fracciones reales (CPU, pendiente).
  - Ojo: con el 100 %, en val (i) era ligeramente mejor en FID (111.1 frente a 112.2), pero en test con 3 semillas (ii) gana un 7 %. El conjunto de val es pequeño y ruidoso, coherente con 1c/1d.
- **Línea 3 (session_l3) en marcha:**
  - 18:14: pool de flow_v2_slide hecho (25 084 imágenes, 34 min).
  - 18:31: baseline real (5 semillas), macro-F1 **0.601 ± 0.030**; macro-F1 de las 5 oficiales 0.676; balanced accuracy 0.604.
  - El baseline acierta poco en cribriforme (recall 0.19) y papilar (0.38).
  - Siguen r0.5, r1, r2, rebalanceo, solo sintéticos y después 3b (f10/25/50). Estimación de fin: ~23:30–00:00.
- **Regresión de la línea 2 (H2)**, en `results/slide/ag_regression_logf.json`.
  - Modelo: Δ_AG = a + b·ln f, con f la fracción real (1 / 0.485 / 0.225 / 0.096).
  - Resultado: **b = −0.061** por unidad de ln f, es decir **+4.2 puntos de Δ_AG cada vez que se reducen los datos a la mitad**.
    - Con las 4 medias: R² 0.98, p = 0.009, n = 4.
    - Con las 12 semillas juntas: R² 0.97, p < 1e-8.
    - IC95 bootstrap de semillas: [−0.064, −0.058].
  - Monotonía H2 confirmada.
  - **Advertencia para el paper:** hay un solo entrenamiento por f, así que las semillas solo capturan la varianza del muestreo, no la del entrenamiento. La inferencia honesta es la de n = 4 medias (p = 0.009).
- **18:35 Memoria (línea 3):**
  - Situación: memoria comprometida 59.6 de 63.5 GB. El proceso downstream r0.5 tiene 14.4 GB privados; el resto es de las apps del usuario (mysqld 4.4, WizTree 3.2, navegadores ~7).
  - Riesgo: `downstream.py` tenía a la vez en RAM `xtr`, `xs` y `xaug`, así que el brazo r2 (25 k sintéticos) habría pedido unos 7 GB más y probablemente fallaría por MemoryError.
  - Arreglo, **sin cambio de resultados**:
    - El train real se abre como memmap, y solo se carga en RAM si hay que entrenar el baseline.
    - `xaug` se reserva una vez y los PNG se escriben directamente en su sitio, con la misma selección y orden.
    - Verificado que da un array idéntico a `np.concatenate`.
  - Se aplica desde el brazo r1, porque cada brazo es un proceso nuevo; r0.5 sigue con el código anterior.
  - Claude Code cortó por memoria baja el waiter de fin de l3; la cadena session_l3 sigue intacta.
- **18:42 session_l3b en espera** (`luad_work/session_l3b.sh`, PID 41644, solo CPU).
  - Arranca tras la línea exacta "session_l3 CHAIN DONE".
  - Calcula el bootstrap agrupado por lámina (2000 réplicas) con Holm por fracción: f100 (5 brazos) y f10/f25/f50 (rebalanceo, 1× y oráculo).
  - Salida en `results/slide/bootstrap_l3_<f>.json`.
  - El test por lámina solo tiene **8 láminas** (2430 parches), así que los IC agrupados serán anchos. Hay que tenerlo en cuenta al leer H3.
- **18:52 l3 r0.5 DONE** (real + 0.5× flow_v2_slide, 5 semillas).
  - macro-F1 0.579 ± 0.019 frente a 0.601 ± 0.030 del baseline: **Δ −0.022**.
  - Oficiales Δ −0.015; papilar −0.09, cribiforme −0.06, sólido +0.05.
  - Por ahora, sin ganancia con el 100 % real; el IC agrupado vendrá en l3b.
- **18:57 Comprobación de memoria:** con el arreglo, r1 (2× datos) ocupa 13.3 GB privados, frente a 14.4 GB de r0.5 con el código viejo. Comprometidos 57.3 de 63.5 GB. Para r2 se esperan ~15.8 GB: caben.
- **19:16 l3 r1 DONE** (real + 1× flow_v2_slide, 5 semillas).
  - macro-F1 0.607 ± 0.027: **Δ +0.006** (oficiales +0.009).
  - Micropapilar +0.04, sólido +0.06; el resto entre −0.02 y 0.
- **19:21 r2 en marcha:** 15.6 GB privados, el pico previsto; comprometidos 58.4 de 63.5 GB.
  - Claude Code volvió a cortar por memoria baja el waiter de fin. No se relanza sin que lo pida el usuario.
  - Las cadenas session_l3 y session_l3b siguen y son independientes del waiter.
- **22:28 session_l3 DONE** (23 pasos, todos rc=0) y **22:30 session_l3b DONE** (bootstrap agrupado por lámina, 8 láminas de test, 2000 réplicas, Holm por fracción).
  - Δ = macro-F1 de las 5 oficiales frente al baseline real de la misma fracción. IC95 sin ajustar; p ajustado por Holm.

  | f | baseline | brazo | ΔF1 [IC95] | p Holm | Δrecall micropapilar |
  |---|---|---|---|---|---|
  | 100 | 0.676 | 0.5× | −0.015 [−0.029, +0.009] | 0.62 | −0.01 |
  | | | 1× | +0.009 [−0.003, +0.020] | 0.62 | +0.04 |
  | | | 2× | −0.014 [−0.031, +0.005] | 0.62 | +0.01 |
  | | | rebalanceo | −0.024 [−0.046, +0.012] | 0.62 | −0.13 |
  | | | solo sintéticos (1×) | −0.021 [−0.071, +0.007] | 0.62 | +0.08 |
  | 10 | 0.357 | gen. f10, rebalanceo | −0.009 [−0.038, +0.007] | 0.44 | −0.01 |
  | | | gen. f10, 1× | −0.008 [−0.038, +0.016] | 0.44 | −0.01 |
  | | | **oráculo (gen. 100 %), 1×** | **+0.218 [+0.105, +0.326]** | **0.003** | +0.25 |
  | 25 | 0.531 | gen. f25, rebalanceo | −0.002 [−0.021, +0.019] | 0.99 | −0.01 |
  | | | gen. f25, 1× | −0.020 [−0.043, +0.001] | 0.13 | +0.08 |
  | | | oráculo, 1× | +0.130 [+0.006, +0.288] | 0.11 | +0.17 |
  | 50 | 0.577 | gen. f50, rebalanceo | −0.025 [−0.048, 0.000] | 0.16 | −0.08 |
  | | | gen. f50, 1× | +0.015 [−0.009, +0.056] | 0.35 | −0.07 |
  | | | oráculo, 1× | +0.080 [−0.006, +0.155] | 0.18 | −0.04 |

  - **H3 NO se confirma; es un resultado negativo pre-registrado.** El generador entrenado con el mismo subconjunto no mejora al clasificador en ninguna fracción: todos sus Δ están entre −0.025 y +0.015 y ningún IC excluye 0.
  - **El oráculo sí mejora, y la ganancia crece al bajar f:** +0.08 con el 50 %, +0.13 con el 25 % y +0.22 con el 10 %, este último significativo tras Holm.
  - Lectura: la ganancia viene de la información de las láminas que el generador vio y el subconjunto no. La síntesis por sí sola no añade nada. El oráculo es una cota superior, el escenario de un generador preentrenado con más datos, no un caso de pocos datos real.
  - **100 % real:** ningún brazo es significativo. El mejor es 1×, con +0.9 puntos (la literatura esperaba +0.5 a +4).
  - Entrenar solo con sintéticos queda a −2.1 puntos del real (0.655 frente a 0.676): los sintéticos del 100 % reproducen casi toda la información útil para clasificar.
  - **Advertencias:**
    - Con 8 láminas de test el bootstrap agrupado es grueso.
    - A f25, el IC del oráculo excluye 0 sin ajustar, pero no tras Holm (p = 0.11).
    - Las 5 semillas solo capturan la varianza del clasificador, no la del generador.
- **GPU de la Etapa 4: COMPLETA.** Queda trabajo en CPU: figuras, redacción (decisión (a)/(b) del paper), README, aviso de paciente y primer commit.

## Sesión 05/12 (noche) — paper completo con la Etapa 4 (solo CPU)
- **Decisión del usuario:** "olvídate del límite de las 6 páginas y haz el paper completo y detallado". La opción (a)/(b) del plan queda resuelta: un solo paper completo, sin límite.
- **`report/paper.tex` reescrito:** 14 páginas, compila con tectonic, 0 overfull y sin referencias indefinidas. Copia anterior en `luad_work/paper_backup_20261205.tex`.
  - Mantiene las Etapas 1–2 con la fuga declarada.
  - Incluye la Etapa 4 completa: split por lámina, pre-registro con tabla de hipótesis (H2 se cumple, H3 no), línea 1, modelo de referencia sin fuga, línea 2 (parada temprana + ablación + regresión) y línea 3 (tabla + forest plot).
  - Añade aceleración nueva (calibración paralela, parada temprana, cerrojo GPU como salvaguarda, memoria del downstream), limitaciones y conclusiones.
  - Revisé a mano cada cifra contra `results/`.
- **Figuras nuevas:** `report/make_stage4_figs.py` genera `s4_calibration`, `s4_ag_fraction`, `s4_early_stop` y `s4_l3_forest`. La paleta está validada con dataviz. Corregido un error de orden de ticks en el eje log.
- **`refs.bib`:** +9 referencias (CMMD, CLIP, H-optimus-0, Holm, Kendall, Prechelt, bootstrap por clústeres, Somepalli 2023 y Bussola, fuga en patología). Copia en `luad_work/refs_backup_20261205.bib`.
- **README actualizado:**
  - Resultados finales de las Etapas 1–2 y la Etapa 4, en lugar de TBD.
  - Aviso de pacientes reescrito con la fuga medida.
  - Sección del split por lámina, comandos de la Etapa 4, checkpoints v2/`best/` y licencias de los extractores nuevos.
- **Tests:** 141 OK, 5 omitidos (incluye el cambio de memoria de `downstream.py`).
- **Pendiente:**
  - Revisión del paper por el usuario, incluidas las 18 correcciones de citas de la tarea 0.1.
  - Primer commit (no es repo git todavía; solo con OK explícito; excluir `data_preview*.png`).
  - Opcional, si sobra GPU: DiT v2 en la Etapa 4 y varias semillas de entrenamiento por fracción.
- **Primer commit (05/12, OK del usuario: "haz primero el commit en un nuevo repositorio privado"):**
  - `8193b4a` en la rama `main`, subido a **https://github.com/aiambo08/luad-gen**, repositorio **PRIVADO**.
  - Contenido: 250 ficheros, ~12 MB.
  - `.gitignore` ampliado con `report/figures/data_preview*.png` (tejido real, incluida la vista previa del split por lámina) y los temporales de LaTeX.
  - Revisado antes de subir: ni secretos, ni parches reales, ni pesos, `.npy`/`.npz` o cachés.
- **Publicación (17/12, a petición del usuario):** repositorio pasado a **PÚBLICO** para el portfolio.
  - README reescrito con estructura de investigación en inglés (`README.md`) y español (`README.es.md`), `CITATION.cff`.
  - Figuras del README: `docs/make_readme_figures.py` (mismas funciones de las figuras del paper + capa de traducción
    al inglés; banners `docs/assets/hero_{en,es}.jpg` con las 4 primeras muestras por clase de FM-UNet v2, sin
    selección). Muestras y `early_stop.json` extraídos de los zips de entrega en OneDrive (`luad_work` se vació).
  - Añadida la versión corta del paper (`report/paper_corto.{tex,pdf}`).

## Sesión 30/12 — licencia y limpieza del repo público (solo CPU, sin ejecutar modelos)
- **Licencia:** MIT para el código (`LICENSE`, `CITATION.cff`, `pyproject.toml`, README EN/ES) + `THIRD_PARTY_NOTICES.md`. Datos, pesos y muestras quedan fuera (ANORAK: solo uso académico).
- **Etiqueta errónea:** `evaluate.py`, `aggregate_results.py` y `summary.md` decían «case-disjoint» en el split con fuga; ahora dependen de `data.group_by`. Los JSON ya generados no se han tocado.
- **Citas:** contrastadas con arXiv, Crossref y DataCite. Corregido el título de LightningDiT. `paper.pdf` recompilado (14 págs.) y `paper.bbl`, que estaba desfasado, actualizado.
- **Ojo:** `aggregate_results.py` lee de `luad_work/logs` la VRAM y las GPU-h de entrenamiento. Sin esos logs (están en el zip de material adicional) deja esas columnas vacías: no regenerar las tablas sin restaurarlos.
