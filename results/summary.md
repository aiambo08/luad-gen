# Tabla multiaxial (Inception clean-fid; referencia real = test con fuga: NO disjunto por lámina/paciente, ver README)

| Modelo | FID glob ↓ | FID intra 5of ↓ | KID×1e3 ↓ | Prec ↑ | Rec ↑ | Cov ↑ | DCR rel (≈1) | copy ↓ | Acc cond ↑ | ΔF1 ↑ | img/s ↑ | VRAM mues. GB | VRAM entr. GB | GPU-h entr. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dit_s2 | 87.2 | 129.9 | 93.60 | 0.339 | 0.184 | 0.221 | 1.110 | 0.000 | 0.631 | -0.008 | 19.9 | 2.06 | 5.19 | 2.50 |
| dit_v2 | 36.5 | 86.9 | 19.46 | 0.532 | 0.603 | 0.473 | 1.026 | 0.003 | 0.900 | 0.011 | 14.9 | 2.24 | 5.57 | 2.50 |
| flow | 45.3 | 92.1 | 35.54 | 0.539 | 0.431 | 0.439 | 1.037 | 0.001 | 0.863 | -0.002 | 19.0 | 2.22 | 5.26 | 2.46 |
| flow_v2 | 34.0 | 80.9 | 19.24 | 0.570 | 0.612 | 0.547 | 1.009 | 0.003 | 0.917 | 0.008 | 14.2 | 2.51 | 5.21 | 2.49 |
| gan | 45.0 | 102.3 | 20.19 | 0.771 | 0.073 | 0.521 | 0.955 | 0.012 | 0.987 | 0.004 | 468.7 | 3.37 | 5.89 | 2.50 |
| gan_v2 | 44.8 | 102.7 | 21.52 | 0.824 | 0.087 | 0.593 | 0.940 | 0.020 | 0.875 | 0.003 | 486.9 | 3.37 | 6.21 | 0.63 |
| ldm | 44.3 | 89.9 | 35.29 | 0.570 | 0.462 | 0.459 | 1.026 | 0.002 | 0.841 | 0.005 | 14.8 | 2.22 | 5.26 | 2.50 |
| vae_recon_test | 14.4 | 30.9 | 9.31 | 0.993 | 0.998 | 0.992 | 1.041 | 0.001 | 0.718 | – | 17.2 | 1.97 | – | – |
| vae_recon_val | 34.5 | 86.2 | 16.66 | 0.553 | 0.721 | 0.532 | 1.081 | 0.001 | 0.723 | – | 17.1 | 1.97 | – | – |
| REAL floor (val vs test) | 19.2 | 69.0 | 2.97 | 0.641 | 0.704 | 0.603 | 1.015 | 0.010 | – | – | – | – | – | – |

Calidad: FID/KID · Fidelidad: precision · Diversidad: recall/coverage · Memorización: DCR relativo (≈1 ideal, →0 plagio) y copy rate (frac. sintéticos más cerca de train que el p1 real) · Utilidad: accuracy condicional del clasificador real y ΔF1 macro downstream (3 semillas) · Hardware.
FID intra-clase con n=200 sintéticos/clase: comparar con el suelo real a igual n en results/real_floor.json.
Los JSON de esta carpeta anteriores al 30/12/2026 etiquetan `real_reference` como «case-disjoint»: es la clave DaNNN original, que resultó no identificar pacientes.
