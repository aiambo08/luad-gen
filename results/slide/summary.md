# Tabla multiaxial (Inception clean-fid; referencia real = test disjunto por lámina inferida)

| Modelo | FID glob ↓ | FID intra 5of ↓ | KID×1e3 ↓ | Prec ↑ | Rec ↑ | Cov ↑ | DCR rel (≈1) | copy ↓ | Acc cond ↑ | ΔF1 ↑ | img/s ↑ | VRAM mues. GB | VRAM entr. GB | GPU-h entr. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flow_v2_slide | 41.7 | 93.3 | 21.39 | 0.383 | 0.608 | 0.406 | 0.974 | 0.020 | 0.919 | -0.022 | 15.1 | 2.51 | 5.16 | 2.49 |
| flow_v2_slide_f10 | 52.5 | 133.7 | 23.77 | 0.407 | 0.261 | 0.325 | 1.023 | 0.015 | 0.662 | – | 14.3 | 2.51 | 5.78 | 1.30 |
| flow_v2_slide_f25 | 49.8 | 111.2 | 25.53 | 0.381 | 0.375 | 0.346 | 1.000 | 0.022 | 0.809 | – | 14.9 | 2.51 | 5.87 | 1.55 |
| flow_v2_slide_f50 | 44.3 | 99.9 | 24.86 | 0.399 | 0.521 | 0.376 | 0.986 | 0.013 | 0.879 | – | 14.4 | 2.51 | 6.07 | 2.50 |
| vae_recon_test | 13.7 | 28.7 | 8.86 | 0.995 | 0.998 | 0.995 | 1.044 | 0.002 | 0.882 | – | 17.5 | 1.97 | – | – |
| vae_recon_val | 46.7 | 100.6 | 24.62 | 0.438 | 0.529 | 0.351 | 1.081 | 0.000 | 0.913 | – | 17.4 | 1.97 | – | – |
| REAL floor (val vs test) | 29.9 | 80.6 | 11.27 | 0.473 | 0.531 | 0.431 | 1.026 | 0.008 | – | – | – | – | – | – |

Calidad: FID/KID · Fidelidad: precision · Diversidad: recall/coverage · Memorización: DCR relativo (≈1 ideal, →0 plagio) y copy rate (frac. sintéticos más cerca de train que el p1 real) · Utilidad: accuracy condicional del clasificador real y ΔF1 macro downstream (3 semillas) · Hardware.
FID intra-clase con n=200 sintéticos/clase: comparar con el suelo real a igual n en results/real_floor.json.
Los JSON de esta carpeta anteriores al 30/12/2026 etiquetan `real_reference` como «case-disjoint»: es la clave DaNNN original, que resultó no identificar pacientes.
