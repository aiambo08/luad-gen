# Línea 1: calibración de la evaluación (resumen automático)

## Split con fuga (Etapas 1/2, 7 modelos) — `results/calibration.json`

Modelos: dit_s2, dit_v2, flow, flow_v2, gan, gan_v2, ldm; n ∈ [50, 100, 200, 400]; réplicas 200; grupos = slide. Un sd = 0 indica que a ese n se usan todas las muestras de la fuente (sin submuestreo).

### 1a. Suelo agrupado frente a no agrupado (cociente frente a val→test-B, FID/FD intra 5 oficiales)

| Espacio | No agrupado / val | Agrupado-en-test / val | ΔRecall no agrupado | ΔCoverage no agrupado |
|---|---|---|---|---|
| inception | 0.60 | 1.34 | 0.184 | 0.381 |
| dinov2 | 0.40 | 1.29 | 0.215 | 0.413 |
| phikon | 0.25 | 1.63 | 0.484 | 0.679 |
| clip | 0.44 | 1.29 | 0.202 | 0.402 |
| hoptimus0 | 0.34 | 1.36 | 0.437 | 0.657 |

### 1c. inception: FID intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 | n=400 |
|---|---|---|---|---|
| floor | 108.0 ± 1.6 | 88.9 ± 1.0 | 76.6 ± 0.5 | 69.7 ± 0.1 |
| dit_s2 | 158.4 ± 2.6 | 141.4 ± 1.5 | 129.1 ± 0.9 | 121.3 ± 0.0 |
| dit_v2 | 120.0 ± 2.1 | 100.7 ± 1.3 | 86.8 ± 0.7 | 78.1 ± 0.0 |
| flow | 122.6 ± 2.2 | 104.5 ± 1.3 | 91.8 ± 0.8 | 83.4 ± 0.0 |
| flow_v2 | 114.6 ± 1.8 | 95.5 ± 1.2 | 82.4 ± 0.7 | 73.8 ± 0.0 |
| gan | 126.4 ± 1.4 | 112.2 ± 0.9 | 102.6 ± 0.6 | 96.2 ± 0.0 |
| gan_v2 | 125.9 ± 1.5 | 112.0 ± 1.0 | 102.4 ± 0.5 | 96.2 ± 0.0 |
| ldm | 120.4 ± 2.0 | 102.1 ± 1.3 | 89.3 ± 0.8 | 81.1 ± 0.0 |

### 1c. dinov2: FID intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 | n=400 |
|---|---|---|---|---|
| floor | 91.1 ± 4.3 | 78.1 ± 2.5 | 70.6 ± 1.4 | 66.6 ± 0.1 |
| dit_s2 | 287.0 ± 8.2 | 274.1 ± 6.1 | 265.2 ± 3.2 | 259.5 ± 0.0 |
| dit_v2 | 145.3 ± 6.3 | 132.8 ± 4.2 | 123.3 ± 2.3 | 117.6 ± 0.0 |
| flow | 176.7 ± 5.4 | 163.6 ± 3.4 | 154.8 ± 1.9 | 149.3 ± 0.0 |
| flow_v2 | 139.1 ± 4.0 | 125.5 ± 2.6 | 116.6 ± 1.4 | 111.2 ± 0.0 |
| gan | 292.3 ± 12.3 | 281.8 ± 7.0 | 275.2 ± 4.5 | 271.4 ± 0.0 |
| gan_v2 | 279.3 ± 7.5 | 270.5 ± 4.4 | 264.1 ± 2.7 | 260.3 ± 0.0 |
| ldm | 155.5 ± 4.4 | 142.7 ± 2.8 | 134.4 ± 1.7 | 128.8 ± 0.0 |

### 1c. phikon: FID intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 | n=400 |
|---|---|---|---|---|
| floor | 943.9 ± 14.9 | 844.8 ± 7.9 | 783.8 ± 4.5 | 753.5 ± 1.3 |
| dit_s2 | 1471.5 ± 13.3 | 1377.3 ± 8.5 | 1312.2 ± 5.4 | 1272.8 ± 0.0 |
| dit_v2 | 1189.7 ± 13.4 | 1089.8 ± 8.5 | 1020.1 ± 5.0 | 978.9 ± 0.0 |
| flow | 1183.6 ± 12.6 | 1086.1 ± 7.9 | 1021.1 ± 4.8 | 980.6 ± 0.0 |
| flow_v2 | 1124.6 ± 13.2 | 1023.3 ± 8.7 | 955.3 ± 4.8 | 913.3 ± 0.0 |
| gan | 1491.6 ± 7.6 | 1438.3 ± 4.9 | 1401.3 ± 2.9 | 1378.8 ± 0.0 |
| gan_v2 | 1464.6 ± 7.1 | 1410.3 ± 4.5 | 1372.6 ± 2.6 | 1350.0 ± 0.0 |
| ldm | 1133.8 ± 12.0 | 1039.4 ± 7.7 | 974.9 ± 4.2 | 936.2 ± 0.0 |

### 1c. clip: CMMD intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 | n=400 |
|---|---|---|---|---|
| floor | 0.068 ± 0.006 | 0.062 ± 0.004 | 0.060 ± 0.002 | 0.059 ± 0.000 |
| dit_s2 | 0.885 ± 0.031 | 0.880 ± 0.019 | 0.877 ± 0.012 | 0.877 ± 0.000 |
| dit_v2 | 0.349 ± 0.011 | 0.344 ± 0.006 | 0.341 ± 0.004 | 0.340 ± 0.000 |
| flow | 0.497 ± 0.016 | 0.494 ± 0.011 | 0.492 ± 0.006 | 0.490 ± 0.000 |
| flow_v2 | 0.371 ± 0.011 | 0.367 ± 0.007 | 0.364 ± 0.004 | 0.363 ± 0.000 |
| gan | 0.791 ± 0.008 | 0.788 ± 0.005 | 0.786 ± 0.003 | 0.785 ± 0.000 |
| gan_v2 | 0.880 ± 0.009 | 0.877 ± 0.005 | 0.875 ± 0.003 | 0.875 ± 0.000 |
| ldm | 0.404 ± 0.010 | 0.400 ± 0.007 | 0.398 ± 0.004 | 0.397 ± 0.000 |

### 1c. hoptimus0: FID intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 | n=400 |
|---|---|---|---|---|
| floor | 677.3 ± 8.6 | 608.6 ± 4.9 | 555.3 ± 2.8 | 523.6 ± 0.9 |
| dit_s2 | 1313.0 ± 7.1 | 1268.4 ± 5.0 | 1230.4 ± 3.0 | 1202.5 ± 0.0 |
| dit_v2 | 1003.2 ± 8.9 | 943.5 ± 6.3 | 893.3 ± 3.7 | 857.1 ± 0.0 |
| flow | 1064.9 ± 9.2 | 1009.8 ± 5.9 | 964.4 ± 3.8 | 930.3 ± 0.0 |
| flow_v2 | 941.2 ± 9.2 | 880.2 ± 6.3 | 830.5 ± 3.7 | 793.4 ± 0.0 |
| gan | 1305.3 ± 5.4 | 1271.1 ± 3.6 | 1242.4 ± 2.4 | 1221.1 ± 0.0 |
| gan_v2 | 1220.7 ± 6.1 | 1186.1 ± 3.7 | 1156.3 ± 2.4 | 1134.7 ± 0.0 |
| ldm | 1009.5 ± 8.0 | 953.1 ± 5.5 | 905.9 ± 3.1 | 871.0 ± 0.0 |

### 1d. Estabilidad del orden de los modelos (τ de Kendall, réplicas emparejadas)

| Espacio | n estable (mediana τ(n, n siguiente) ≥ 0.8) | 50->100 | 100->200 | 200->400 |
|---|---|---|---|---|
| inception | 50 | 0.81 | 0.90 | 0.90 |
| dinov2 | 50 | 0.81 | 0.90 | 0.90 |
| phikon | 50 | 0.90 | 0.90 | 1.00 |
| clip | 50 | 0.90 | 1.00 | 1.00 |
| hoptimus0 | 50 | 0.90 | 1.00 | 1.00 |

Concordancia entre espacios a n=400 (métrica principal: FID; CMMD en CLIP), mediana τ:

| Par | τ mediana | IC 2.5–97.5 |
|---|---|---|
| inception|dinov2 | 0.71 | 0.71–0.71 |
| inception|phikon | 0.62 | 0.62–0.62 |
| inception|clip | 0.90 | 0.90–0.90 |
| inception|hoptimus0 | 0.81 | 0.81–0.81 |
| dinov2|phikon | 0.90 | 0.90–0.90 |
| dinov2|clip | 0.62 | 0.62–0.62 |
| dinov2|hoptimus0 | 0.90 | 0.90–0.90 |
| phikon|clip | 0.52 | 0.52–0.52 |
| phikon|hoptimus0 | 0.81 | 0.81–0.81 |
| clip|hoptimus0 | 0.71 | 0.71–0.71 |

### 1e. Cociente modelo / suelo al n máximo (FID intra)

| Modelo | inception | dinov2 | phikon | clip | hoptimus0 |
|---|---|---|---|---|---|
| dit_s2 | 1.74 | 3.90 | 1.69 | 5.28 | 2.30 |
| dit_v2 | 1.12 | 1.77 | 1.30 | 2.49 | 1.64 |
| flow | 1.20 | 2.24 | 1.30 | 3.23 | 1.78 |
| flow_v2 | 1.06 | 1.67 | 1.21 | 2.56 | 1.52 |
| gan | 1.38 | 4.08 | 1.83 | 4.25 | 2.33 |
| gan_v2 | 1.38 | 3.91 | 1.79 | 4.67 | 2.17 |
| ldm | 1.16 | 1.93 | 1.24 | 2.66 | 1.66 |

## Split por lámina — `results/slide/calibration.json`

Modelos: flow_v2_slide; n ∈ [50, 100, 200]; réplicas 200; grupos = slide. Un sd = 0 indica que a ese n se usan todas las muestras de la fuente (sin submuestreo).

### 1a. Suelo agrupado frente a no agrupado (cociente frente a val→test-B, FID/FD intra 5 oficiales)

| Espacio | No agrupado / val | Agrupado-en-test / val | ΔRecall no agrupado | ΔCoverage no agrupado |
|---|---|---|---|---|
| inception | 0.51 | 1.64 | 0.372 | 0.494 |
| dinov2 | 0.36 | 1.76 | 0.384 | 0.544 |
| phikon | 0.18 | 1.66 | 0.735 | 0.897 |
| clip | 0.34 | 1.64 | 0.289 | 0.525 |
| hoptimus0 | 0.30 | 1.41 | 0.711 | 0.887 |

### 1c. inception: FID intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 |
|---|---|---|---|
| floor | 120.4 ± 2.4 | 101.9 ± 1.4 | 89.3 ± 0.8 |
| flow_v2_slide | 126.4 ± 2.5 | 107.4 ± 1.4 | 93.3 ± 0.0 |

### 1c. dinov2: FID intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 |
|---|---|---|---|
| floor | 95.5 ± 2.6 | 83.2 ± 1.6 | 75.1 ± 0.9 |
| flow_v2_slide | 151.5 ± 4.5 | 137.3 ± 2.6 | 127.7 ± 0.0 |

### 1c. phikon: FID intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 |
|---|---|---|---|
| floor | 1163.8 ± 21.5 | 1075.2 ± 15.5 | 1018.3 ± 8.9 |
| flow_v2_slide | 1286.2 ± 19.2 | 1187.7 ± 10.3 | 1118.3 ± 0.0 |

### 1c. clip: CMMD intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 |
|---|---|---|---|
| floor | 0.143 ± 0.010 | 0.138 ± 0.006 | 0.136 ± 0.003 |
| flow_v2_slide | 0.409 ± 0.011 | 0.404 ± 0.007 | 0.402 ± 0.000 |

### 1c. hoptimus0: FID intra (media de 5 oficiales; media ± sd de 200 réplicas)

| Fuente | n=50 | n=100 | n=200 |
|---|---|---|---|
| floor | 776.8 ± 10.0 | 712.6 ± 6.9 | 660.9 ± 4.1 |
| flow_v2_slide | 959.6 ± 9.8 | 895.7 ± 5.7 | 841.4 ± 0.0 |

### 1d. Estabilidad del orden: no disponible (menos de 2 modelos o espacios)

### 1e. Cociente modelo / suelo al n máximo (FID intra)

| Modelo | inception | dinov2 | phikon | clip | hoptimus0 |
|---|---|---|---|---|---|
| flow_v2_slide | 1.05 | 1.70 | 1.10 | 2.04 | 1.27 |

### 1f. Inflado del suelo por la fuga (val→test, cociente split con fuga / split por lámina)

n = 50

| Espacio | FID con fuga | FID por lámina | cociente | recall fuga / lámina |
|---|---|---|---|---|
| clip | 14.01 | 16.68 | 0.840 | 0.860 / 0.764 |
| dinov2 | 91.11 | 95.54 | 0.954 | 0.841 / 0.733 |
| hoptimus0 | 677.28 | 776.77 | 0.872 | 0.721 / 0.443 |
| inception | 108.03 | 120.42 | 0.897 | 0.839 / 0.681 |
| phikon | 943.94 | 1163.80 | 0.811 | 0.659 / 0.401 |

n = 100

| Espacio | FID con fuga | FID por lámina | cociente | recall fuga / lámina |
|---|---|---|---|---|
| clip | 11.61 | 14.38 | 0.807 | 0.787 / 0.650 |
| dinov2 | 78.10 | 83.21 | 0.939 | 0.797 / 0.595 |
| hoptimus0 | 608.60 | 712.63 | 0.854 | 0.614 / 0.281 |
| inception | 88.91 | 101.89 | 0.873 | 0.762 / 0.554 |
| phikon | 844.78 | 1075.24 | 0.786 | 0.568 / 0.294 |

n = 200

| Espacio | FID con fuga | FID por lámina | cociente | recall fuga / lámina |
|---|---|---|---|---|
| clip | 10.15 | 12.88 | 0.788 | 0.716 / 0.553 |
| dinov2 | 70.62 | 75.13 | 0.940 | 0.733 / 0.480 |
| hoptimus0 | 555.31 | 660.88 | 0.840 | 0.530 / 0.155 |
| inception | 76.58 | 89.26 | 0.858 | 0.709 / 0.488 |
| phikon | 783.79 | 1018.30 | 0.770 | 0.476 / 0.165 |
