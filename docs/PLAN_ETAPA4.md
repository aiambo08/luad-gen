# Etapa 4: contribución investigadora (plan y pre-registro)

**Fecha:** 26/11/2026. **Plazo:** finales de diciembre de 2026 (plazo blando del usuario).
**Origen:** el informe `reports/Contribución científica de LUAD Gen.md` (notas en `research_notes/Contribución científica de LUAD Gen/`).

**Decisión del usuario (26/11):**
- Este mes se hacen las líneas 1 (calibración de la evaluación) y 3 (utilidad con pocos datos), que no necesitan reentrenar o casi.
- La línea 2 (autoguía frente a cantidad de datos) se hace en sesiones de GPU, cada una con el OK del usuario como hasta ahora.

**Reglas (las mismas de siempre):**
- La GPU se usa en serie, un proceso cada vez.
- Toda selección se hace en val.
- Solo se informan números medidos.
- Lo que hay en este documento se fija **antes** de ver resultados. Si algo cambia después, se declara en el paper.

---

## 0. Tareas previas (solo CPU, semana 1)

### 0.1 Correcciones del paper (salen del informe)
Añadir estas citas:
- FastFID (Mathiasen & Hvilshøj 2020) para el FID por norma nuclear.
- medigan (Osuala et al.): el suelo real-vs-real y r_FID, cuyo inverso es nuestro cociente.
- CytoSyn y MedForj (suelos real-vs-real).
- Zhang et al. ICML 2024, Kadkhodaie et al. ICLR 2024 y StraightFM (misma semilla, misma composición).
- Sprockel Díaz et al. 2026 (patrones de LUAD con SD-LoRA, sin mejora downstream).
- MUPAD y U-REPA (REPA en patología).
- MOTFM y GeneFlow (FM frente a difusión).
- Akbar, Gu y Carlini (memorización).
- La política "Prefer No Sysmem Fallback" de NVIDIA (WDDM).

Rebajar estas afirmaciones:
- El desbordamiento WDDM ya está documentado. Lo nuestro es la medición y la protección por código.
- El FID por norma nuclear no es una aportación propia.
- FID_∞ queda fuera del rango del ajuste (N ≥ 5000).
- Decir "primeros generadores sobre ANORAK con el conjunto IASLC y cribiforme", no "primera síntesis de LUAD".

La lista completa está en la tabla de correcciones del informe, con unas 19 entradas.

### 0.2 Disjunción por paciente
- Buscar en el registro de Zenodo de ANORAK, en el repositorio y en los metadatos de las figuras si hay un mapa crop → WSI/paciente.
- Si aparece, rehacer los splits agrupando por paciente. Eso invalida la Etapa 1/2 y habría que decidirlo con el usuario.
- Si no aparece, queda declarado como limitación principal.
- Tiempo máximo: 1–2 h.

### 0.3 Código (con tests)
- **`build_subsets.py`**: subconjuntos **anidados** del train (10 % ⊂ 25 % ⊂ 50 % ⊂ 100 %), muestreando **grupos `DaNNN`** estratificados por clase hasta alcanzar la fracción de parches de cada clase. Semilla 1234. Se guardan en `splits_subsets.json` con SHA-256. Val y test no cambian.
- **`train_*`**: añadir `data.subset: <frac>` para usar un subconjunto y sus latentes.
- **`downstream.py`**:
  - `--real-frac` (usa el mismo subconjunto).
  - `--syn-ratio {0.5,1,2}`: sintéticos por clase como múltiplo del número real de esa clase, además del rebalanceo actual.
  - `--syn-only`.
  - `--seeds` con 5–10 semillas.
  - **Guardar las predicciones por parche** de test para el bootstrap agrupado.
- **`grouped_bootstrap.py`**: IC95 de ΔmacroF1 y de Δrecall de micropapilar, remuestreando **grupos `DaNNN`** de test (2000 réplicas), con corrección de Holm por el número de generadores comparados.
- **`calibration.py`** (línea 1): suelo agrupado frente a no agrupado, barrido de n y estabilidad del orden de modelos, todo sobre las características ya cacheadas.
- **CMMD** (Jayasumana, CVPR 2024): embeddings CLIP ViT-L/14 y MMD con kernel RBF. Funciona bien con n pequeño.
- **Codificador de patología reciente y abierto:**
  - Candidato: **H-optimus-0** (Bioptimus, ViT-g; comprobar licencia y que cabe en bf16 en 8 GB).
  - UNI2-h, Virchow2 y CONCH requieren aceptar sus condiciones en Hugging Face. Ofrecérselo al usuario.
  - Kaiko está **excluido** porque se usó en REPA.

---

## Línea 1: calibración de la evaluación con n pequeño
Casi sin GPU: extraer características nuevas y generar 400 por clase.

**Pregunta:** ¿cuánto dependen de la agrupación y de n las conclusiones de una evaluación generativa en patología?

| Medida | Qué se compara | Coste |
|---|---|---|
| 1a. Suelo agrupado frente a no agrupado | Val frente a test (agrupado), contra dos submuestras aleatorias disjuntas **del mismo** test con grupos compartidos (como hace medigan). Por clase, con n=200 y 3 espacios. | Segundos (cacheado) |
| 1b. Train–test como cota | Ya está medido (52.4). Se añade por clase y por espacio. | Ya hecho |
| 1c. Barrido de n | FID/FD intra, KID, PRDC y CMMD con n ∈ {50, 100, 200, 400} por clase, para el suelo y para los 7 modelos. Hay que generar 400 por clase (≈ 25 min de GPU en total, con semilla distinta de las usadas). | ~1 h de GPU |
| 1d. Estabilidad del orden | τ de Kendall del orden de los 7 modelos entre valores de n y entre espacios (Inception, DINOv2, Phikon, H-optimus-0, CMMD). 200 réplicas bootstrap. | CPU |
| 1e. Sesgo del espacio | El cociente frente al suelo de la GAN en cada espacio (réplica de Kynkäänniemi 2023 y Stein 2023 en H&E). | Ya hecho; se amplía a los espacios nuevos |

**Resultados pre-registrados (descriptivos, sin umbral de éxito):**
1. Diferencia del suelo agrupado frente al no agrupado, por clase y espacio.
2. Valor de n a partir del cual el orden de los modelos es estable (τ ≥ 0.8 con el siguiente n).
3. Concordancia del orden entre espacios.

Si el suelo no agrupado es claramente menor, es un resultado práctico para el campo: el suelo de medigan sería optimista en patología.

---

## Línea 2: autoguía frente a cantidad de datos (GPU, con OK por sesión)
**Pregunta:** ¿la ventaja de la autoguía sobre CFG crece cuando hay menos datos?

**Diseño:**
- **FM-UNet v2**, con exactamente la receta pre-registrada (`configs/flow_v2.yaml`), entrenado con los subconjuntos de **10 %, 25 % y 50 %**.
- Mismo presupuesto de **150 min**: el régimen estudiado es "menos datos, mismo cómputo".
- Guías al 6.25/12.5/25 % (ya implementado).
- El 100 % ya existe (flow_v2).
- DiT v2 queda como ampliación opcional si sobra tiempo.

**Coste:** 3 × (150 min de entrenamiento + ~1 h de post) ≈ **10.5 h de GPU** en 3 sesiones. Las reglas de siempre: enchufado, tapa abierta, keep_awake.

**Selección:**
- Igual que en v2 (etapas E/A/B/C/D en val), pero **con val completo**. Val no se submuestrea, porque es el juez.
- Se registran dos configuraciones por modelo:
  - (i) la mejor **sin autoguía**: sin guía, CFG o CFG en intervalo;
  - (ii) la mejor **con autoguía**.

**Test (pre-registrado):**
- Las configuraciones (i) y (ii) de **cada** fracción, incluidos flow_v2 y dit_v2 al 100 %, se evalúan en test **una vez cada una**.
- Se usan 3 semillas de muestreo × 200 por clase.
- Es una ablación de dos configuraciones fijas, no una selección.

**Métrica primaria:** mejora relativa del FID intra Inception en test, Δ_AG(f) = 1 − FID(ii)/FID(i), con media ± desviación estándar de las 3 semillas.
**Secundarias:** recall, FD intra DINOv2 y fracción óptima de la guía.

**Hipótesis H2:**
- Δ_AG(10 %) > Δ_AG(25 %) > Δ_AG(50 %) > Δ_AG(100 %): monotonía, con tendencia por regresión sobre log(f).
- Si no se cumple, se informa igual como resultado negativo.
- **Confirmación en test de lo visto en val:** a todos los f, Δ_AG(100 %) > 0, tanto en FM como en DiT.

---

## Línea 3: utilidad downstream
**Pregunta:** ¿cuándo ayudan los sintéticos a clasificar los patrones, y en qué clases?

### 3a. Con el 100 % real (generadores actuales; GPU solo para el clasificador)
- **Brazos:**
  - baseline;
  - {FM-UNet v2, DiT v2, LDM} × proporción de sintéticos {rebalanceo, 0.5×, 1×, 2×};
  - solo sintéticos con FM-UNet v2.
- **5 semillas** por brazo.
- Hace falta generar más sintéticos: hasta 2 × 2877 por clase, ≈ 35k imágenes por modelo. Eso son ≈ 40 min por modelo a 14 img/s, ≈ 2 h en total.
- Clasificador: ≈ 14 brazos × 5 semillas × ~5 min ≈ **6 h de GPU**, en 2 sesiones.

### 3b. Con pocos datos reales (generadores de la línea 2, **mismo subconjunto**)
- Fracciones reales f ∈ {10 %, 25 %, 50 %}.
- Brazos: baseline con f, y f + sintéticos del FM-UNet v2 entrenado con f (rebalanceo y 1×), con su mejor configuración en val.
- **Brazo de referencia "oráculo":** f + sintéticos de flow_v2 (entrenado con el 100 %). Se etiqueta como cota superior con fuga.
- 5 semillas. ≈ 3 × 4 brazos × 5 semillas × ≤5 min ≈ 4–5 h.

### Análisis pre-registrado
- **Métrica primaria:** ΔmacroF1 (5 clases oficiales) en test, con **IC95 por bootstrap agrupado por `DaNNN`**.
- **Secundaria:** Δrecall de micropapilar y precisión por clase. La precisión controla los sintéticos "prototípicos".
- **Comparaciones múltiples:** Holm sobre los generadores comparados en cada fracción.

**Hipótesis H3:**
- Con f ≤ 25 % y generador del mismo subconjunto, ΔmacroF1 > 0 con un IC95 que no incluye 0 después de Holm.
- Con 100 % real se espera una ganancia pequeña (literatura: +0.5 a +4 puntos), que se informa con su IC.
- Saturación o inversión con proporción 2× (como en Graikos 2024): se informa de forma descriptiva.

---

## Calendario

| Semana | CPU | GPU (con OK) |
|---|---|---|
| **S1** 27/11–03/12 | 0.1 paper; 0.2 pacientes; 0.3 código y tests | Línea 1: características nuevas y 400/clase (~1–2 h) |
| **S2** 04/12–10/12 | Análisis de la línea 1; borrador de figuras | Línea 3a: generar sintéticos (~2 h) y clasificadores (~6 h, 2 sesiones). Línea 2: FM 10 % (sesión 1, ~3.5 h) |
| **S3** 11/12–17/12 | Análisis de la línea 3a | Línea 2: FM 25 % y 50 % (2 sesiones). Test de (i)/(ii) a todos los f |
| **S4** 18/12–24/12 | Análisis de las líneas 2 y 3b; paper; README | Línea 3b: downstream con pocos datos (~4–5 h) |
| **S5** 25/12–31/12 | Margen; primer commit | Margen para repeticiones o fallos |

GPU total estimada: **≈ 25–28 h**, en unas 8 sesiones.

**Paper:** el del curso tiene un límite de 6 páginas. Se decide con el usuario si:
- (a) se reorganiza: la tabla por clase y la del tiling pasan a material suplementario, y entran las líneas 1–3;
- (b) el paper del curso se mantiene, con las correcciones 0.1, y aparte se escribe un manuscrito tipo workshop (MICCAI/MIDL short) con las líneas 1–3.

---

## Pendientes y riesgos
- **Patólogo:** no hay contacto por ahora. Es la limitación principal junto con la de paciente.
- **Licencias de codificadores:** UNI2-h y Virchow2 requieren que el usuario acepte sus condiciones en Hugging Face.
- **Riesgo con el 10 %:** el subconjunto puede ser muy pequeño en micropapilar (unos 113 parches de pocos grupos). Si un grupo domina, se informa del número de grupos por clase.
- **Varianza entre semillas de entrenamiento:** no medible con este presupuesto (una semilla de entrenamiento por fracción). Se declara, y las conclusiones se apoyan en la tendencia entre las 4 fracciones, no en una diferencia aislada.

---

## Enmienda 1 (27/11/2026, antes de cualquier resultado de la Etapa 4): split por lámina

**Motivo (tarea 0.2).** No hay un mapa oficial de crop a paciente. Pero los nombres `trainNNN_DaK`, ordenados por NNN, forman 47 tramos con K creciente, frente a unos 366 esperados al azar. Son las láminas: lo corroboran el color y la fecha de las máscaras (`docs/etapa4/patient_id_search.md`). Las 47 aparecen en 2 o más splits, así que el split de las Etapas 1/2 **no es disjunto por paciente**.

**Decisión del usuario:**
- Las Etapas 1/2 se mantienen en el paper, con la fuga declarada.
- La Etapa 4 se hace sobre un split **por lámina inferida**.

**Qué cambia:**
- **Agrupación:** `infer_slide_ids(merge_drop=100)` da 43 grupos conservadores. Fusiona 4 caídas pequeñas de K que podrían estar dentro de una misma lámina.
- **Configuración:** `configs/data_slide.yaml`, con caché `luad_work/cache_slide` y resultados en `results/slide`. Los parches, filtros y topes son los mismos (17 354).
- **Partición:**
  - Con 43 láminas desiguales, la estratificación voraz se desvía hasta un 117 % del 70/15/15 en alguna clase.
  - Se usa `balanced_random_group_split`: 400 000 asignaciones aleatorias con semilla 1234. Se elige la de mínima desviación relativa máxima, con al menos 2 láminas por clase en val y test.
  - Resultado: desviación máxima 0.38 y 26/8/8 láminas. El criterio solo usa recuentos de etiquetas.
- **Subconjuntos anidados:**
  - Son por lámina, mediante búsqueda aleatoria (`search_nested_subsets`, 20 000 órdenes, semilla 1234).
  - Fracciones reales por clase: 10 % → 6.6–13.4 %; 25 % → 18–30 %; 50 % → 45–53 %.
  - En el 10 %, micropapilar, sólido y cribiforme salen de **una sola lámina cada uno**. Es una limitación que se declara.
  - En la línea 2 se usa la fracción real de parches (0.096 / 0.225 / 0.485) como f en la regresión sobre log f.
- **Modelos:** la referencia al 100 % pasa a ser **`flow_v2_slide`**, con la misma receta y 150 min. Sustituye a flow_v2 y dit_v2 al 100 % en las líneas 2 y 3, porque esos se entrenaron con el split con fuga. DiT v2 queda fuera de la Etapa 4 salvo que sobre GPU.
- **Línea 3a:** los generadores de la comparación pasan a ser los entrenados con el split por lámina, es decir, solo FM-UNet v2 salvo ampliación.
- **Bootstrap y Holm:** se agrupan por lámina, que es la columna `slide` de los meta.
- **Línea 1:**
  - Se añade **1f**: suelo con val/test del split con fuga frente al suelo por lámina. Mide cuánto infla la fuga las métricas.
  - 1a (suelo agrupado frente a no agrupado) se calcula en ambos splits.
- **GPU añadida:** unas 4.5–5 h en la sesión 1, que comprende los latentes, `flow_v2_slide` y su post-entrenamiento (`luad_work/session_slide_1.sh`).

---

## Enmienda 2 (05/12/2026, antes de entrenar f10/f25/f50): parada temprana por validación

**Motivo.** Lo pide el usuario: no gastar GPU si el resultado deja de mejorar y, sobre todo, evitar el sobreajuste.
- Con el 10 % (1208 parches, 9664 latentes) y 150 min (~24k pasos × 128), cada latente se ve ~300 veces.
- Ese es justo el régimen de memorización de los modelos de difusión con pocos datos.

**Qué cambia (solo `flow_v2_slide_f10/f25/f50`; `flow_v2_slide` al 100 % ya estaba entrenado sin ella):**
- **Evaluación periódica en val.**
  - Cuándo: cada 12.5 min de entrenamiento.
  - Muestras: 200 por clase con la EMA principal, dpm++ 10 pasos, sin guía y semilla fija.
  - Puntuación: FID intra Inception, media de las 5 clases oficiales.
  - El tiempo de evaluación queda fuera del presupuesto de 150 min.
- **Guardas de admisibilidad:**
  - Anti-colapso: recall ≥ mejor visto − 0.10.
  - Anti-memorización: fracción de sintéticos con DCR por debajo del p5 de DCR val→train ≤ max(0.10, mínima vista + 0.05). El DCR se mide frente al **subconjunto usado para entrenar** ×8 diedrales.
- **Disparo y fin.**
  - Se dispara tras 3 evaluaciones sin mejora ≥ 1 %, y nunca antes de 37.5 min.
  - Al disparar se **adelanta el enfriamiento WSD**: 1-sqrt durante 0.25 × los minutos transcurridos, que equivale al 20 % del total, como en la receta. Después se para.
- **Modelo que pasa al post-entrenamiento:** la mejor evaluación admisible, incluida la final.
  - Si no es la final, se usa el snapshot `best/`, con sus 3 EMAs y solo los guías anteriores a él.
- **Implementación:** `src/luadgen/models/val_early_stop.py`, con tests en `tests/test_val_early_stop.py`. El smoke en GPU con el 10 % dio OK el 05/12.

**Consecuencias declaradas:**
- **"Mismo cómputo" deja de ser exacto:** el cómputo es ≤ 150 min. Se informan los minutos y pasos reales de cada fracción.
- **Guías:** siguen en el 6.25/12.5/25 % del presupuesto nominal (9.4/18.75/37.5 min). Si el modelo se para antes de los 150 min, el guía del 25 % es relativamente "más entrenado". Se informa la fracción real.
- **Sin efecto sobre la medida de Δ_AG(f):** la métrica primaria compara (i) y (ii) sobre el **mismo** modelo entrenado.
- **Post-entrenamiento:** sin la fase C de downstream. La utilidad con pocos datos se mide con el diseño de la línea 3b.
