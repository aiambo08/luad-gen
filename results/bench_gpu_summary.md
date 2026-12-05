# Benchmarks GPU (generado por bench/plot_benches.py; solo números medidos)

GPU: NVIDIA GeForce RTX 4060 Laptop GPU · torch 2.11.0+cu128 · CUDA 12.8 · triton: True

Picos teóricos (derivados, ver supuestos en el JSON): FP32 19.08 TFLOPS · BF16 tensor (acum. FP32) 38.15 TFLOPS (24 SMs @ 3105.0 MHz máx).

## Muestreo

FLOPs (FlopCounterMode, matmul/conv/SDPA): ldm_net_fwd_gflops_per_sample = 14.1 GFLOP, vae_decode_gflops_per_img = 622.2 GFLOP, flow_net_fwd_gflops_per_sample = 14.1 GFLOP, dit_net_fwd_gflops_per_sample = 12.1 GFLOP, gan_net_fwd_gflops_per_sample = 15.8 GFLOP

### Configuración por defecto de cada modelo (bf16, eager)

| Modelo | solver-pasos | NFE | CFG | B | img/s latente | img/s total | ms/NFE | VRAM pico GB | TFLOPS ef. |
|---|---|---|---|---|---|---|---|---|---|
| ldm | dpm++-20 | 20 | 1.5 | 128 | 17.5 | 10.5 | 365.9 | 2.24 | 9.84 |
| flow | heun-20 | 39 | 1.5 | 128 | 9.1 | 6.7 | 362.2 | 2.12 | 9.95 |
| dit | heun-20 | 39 | 1.5 | 128 | 11.4 | 7.9 | 288.6 | 0.94 | 10.74 |
| gan | 1 paso | 1 | – | 32 | 521.5 | 530.9 | – | 2.09 | 8.26 |

### Ablación (solver/pasos por defecto)

| Modelo | B | dtype | modo | CFG | img/s latente | VRAM GB | TFLOPS ef. |
|---|---|---|---|---|---|---|---|
| ldm | 16 | bf16 | eager | 1.5 | 19.7 | 0.81 | 11.11 |
| ldm | 32 | bf16 | eager | 1.5 | 18.6 | 1.02 | 10.46 |
| ldm | 64 | bf16 | eager | 1.5 | 17.9 | 1.42 | 10.08 |
| ldm | 128 | bf16 | eager | 1.5 | 17.5 | 2.24 | 9.84 |
| ldm | 16 | fp32 | eager | 1.5 | 12.7 | 0.74 | 7.12 |
| ldm | 32 | fp32 | eager | 1.5 | 12.1 | 1.02 | 6.83 |
| ldm | 64 | fp32 | eager | 1.5 | 11.6 | 1.59 | 6.55 |
| ldm | 128 | fp32 | eager | 1.5 | 11.6 | 2.72 | 6.55 |
| ldm | 16 | bf16 | cudagraph | 1.5 | 20.7 | 0.48 | 11.64 |
| ldm | 32 | bf16 | cudagraph | 1.5 | 18.8 | 0.49 | 10.56 |
| ldm | 64 | bf16 | cudagraph | 1.5 | 17.3 | 0.50 | 9.73 |
| ldm | 128 | bf16 | cudagraph | 1.5 | 17.4 | 0.52 | 9.82 |
| ldm | 16 | bf16 | compile | 1.5 | 30.7 | 0.60 | 17.25 |
| ldm | 32 | bf16 | compile | 1.5 | 35.5 | 0.68 | 20.00 |
| ldm | 64 | bf16 | compile | 1.5 | 36.4 | 0.83 | 20.47 |
| ldm | 128 | bf16 | compile | 1.5 | 36.7 | 1.16 | 20.64 |
| ldm | 64 | bf16 | eager | 1.0 | 38.0 | 1.06 | 10.70 |
| flow | 16 | bf16 | eager | 1.5 | 10.6 | 0.69 | 11.63 |
| flow | 32 | bf16 | eager | 1.5 | 9.8 | 0.90 | 10.73 |
| flow | 64 | bf16 | eager | 1.5 | 9.3 | 1.30 | 10.20 |
| flow | 128 | bf16 | eager | 1.5 | 9.1 | 2.12 | 9.95 |
| flow | 16 | fp32 | eager | 1.5 | 6.7 | 0.62 | 7.39 |
| flow | 32 | fp32 | eager | 1.5 | 6.3 | 0.91 | 6.89 |
| flow | 64 | fp32 | eager | 1.5 | 6.0 | 1.47 | 6.58 |
| flow | 128 | fp32 | eager | 1.5 | 6.0 | 2.60 | 6.58 |
| flow | 16 | bf16 | cudagraph | 1.5 | 10.8 | 0.35 | 11.82 |
| flow | 32 | bf16 | cudagraph | 1.5 | 9.9 | 0.36 | 10.91 |
| flow | 64 | bf16 | cudagraph | 1.5 | 9.3 | 0.38 | 10.25 |
| flow | 128 | bf16 | cudagraph | 1.5 | 9.1 | 0.40 | 10.00 |
| flow | 16 | bf16 | compile | 1.5 | 17.3 | 0.47 | 19.03 |
| flow | 32 | bf16 | compile | 1.5 | 18.5 | 0.56 | 20.32 |
| flow | 64 | bf16 | compile | 1.5 | 18.6 | 0.71 | 20.41 |
| flow | 128 | bf16 | compile | 1.5 | 18.6 | 1.04 | 20.46 |
| flow | 64 | bf16 | eager | 1.0 | 19.6 | 0.94 | 10.78 |
| dit | 16 | bf16 | eager | 1.5 | 13.3 | 0.36 | 12.60 |
| dit | 32 | bf16 | eager | 1.5 | 11.5 | 0.44 | 10.86 |
| dit | 64 | bf16 | eager | 1.5 | 11.5 | 0.61 | 10.82 |
| dit | 128 | bf16 | eager | 1.5 | 11.4 | 0.94 | 10.74 |
| dit | 16 | fp32 | eager | 1.5 | 7.5 | 0.35 | 7.06 |
| dit | 32 | fp32 | eager | 1.5 | 6.9 | 0.48 | 6.51 |
| dit | 64 | fp32 | eager | 1.5 | 6.7 | 0.74 | 6.37 |
| dit | 128 | fp32 | eager | 1.5 | 6.6 | 1.26 | 6.22 |
| dit | 16 | bf16 | cudagraph | 1.5 | 13.0 | 0.23 | 12.32 |
| dit | 32 | bf16 | cudagraph | 1.5 | 11.3 | 0.24 | 10.67 |
| dit | 64 | bf16 | cudagraph | 1.5 | 11.1 | 0.25 | 10.51 |
| dit | 128 | bf16 | cudagraph | 1.5 | 11.0 | 0.27 | 10.42 |
| dit | 16 | bf16 | compile | 1.5 | 17.9 | 0.30 | 16.95 |
| dit | 32 | bf16 | compile | 1.5 | 18.7 | 0.35 | 17.68 |
| dit | 64 | bf16 | compile | 1.5 | 18.9 | 0.45 | 17.88 |
| dit | 128 | bf16 | compile | 1.5 | 19.1 | 0.64 | 18.05 |
| dit | 64 | bf16 | eager | 1.0 | 23.5 | 0.48 | 11.08 |

### Decode VAE

| B | img/s GPU | img/s → uint8 CPU | VRAM GB | TFLOPS ef. |
|---|---|---|---|---|
| 16 | 26.5 | 26.5 | 2.21 | 16.48 |
| 32 | 26.4 | 26.4 | 2.22 | 16.44 |
| 64 | 26.2 | 26.3 | 2.23 | 16.31 |
| 128 | 26.2 | 26.1 | 2.24 | 16.31 |


## Paso de entrenamiento (escalera acumulativa)

| Modelo | variante | B | ms/paso | img/s | speedup | VRAM GB | TFLOPS ef. | época (13 365 parches) s |
|---|---|---|---|---|---|---|---|---|
| ldm | fp32 | 64 | 506.4 | 126.4 | ×1.00 | 4.59 | 5.36 | 105.8 |
| ldm | +TF32 | 64 | 433.6 | 147.6 | ×1.17 | 4.59 | 6.26 | 90.5 |
| ldm | +AMP bf16 | 64 | 279.8 | 228.7 | ×1.81 | 4.04 | 9.69 | 58.4 |
| ldm | +channels_last | 64 | 292.9 | 218.5 | ×1.73 | 4.03 | 9.26 | 61.2 |
| ldm | +AdamW fused | 64 | 273.4 | 234.1 | ×1.85 | 4.04 | 9.92 | 57.1 |
| ldm | +torch.compile | 64 | 185.6 | 344.9 | ×2.73 | 2.76 | 14.62 | 38.8 |
| flow | fp32 | 64 | 471.0 | 135.9 | ×1.00 | 4.60 | 5.76 | 98.4 |
| flow | +TF32 | 64 | 392.3 | 163.1 | ×1.20 | 4.60 | 6.91 | 81.9 |
| flow | +AMP bf16 | 64 | 260.9 | 245.3 | ×1.81 | 4.03 | 10.40 | 54.5 |
| flow | +channels_last | 64 | 275.0 | 232.8 | ×1.71 | 4.04 | 9.86 | 57.4 |
| flow | +AdamW fused | 64 | 260.5 | 245.7 | ×1.81 | 4.04 | 10.41 | 54.4 |
| flow | +torch.compile | 64 | 183.9 | 348.0 | ×2.56 | 2.76 | 14.75 | 38.4 |
| dit | fp32 | 64 | 1725.4 | 37.1 | ×1.00 | 6.33 | 1.37 | 360.3 |
| dit | +TF32 | 64 | 519.8 | 123.1 | ×3.32 | 6.33 | 4.55 | 108.5 |
| dit | +AMP bf16 | 64 | 226.5 | 282.6 | ×7.62 | 4.12 | 10.43 | 47.3 |
| dit | +AdamW fused | 64 | 221.1 | 289.5 | ×7.81 | 4.11 | 10.69 | 46.2 |
| dit | +torch.compile | 64 | 155.5 | 411.5 | ×11.09 | 3.49 | 15.19 | 32.5 |
| gan | fp32 | 32 | OOM | | | | | |
| gan | +TF32 | 32 | OOM | | | | | |
| gan | +AMP bf16 | 32 | 493.3 | 64.9 | ×1.00 | 5.79 | 5.42 | 206.0 |
| gan | +channels_last | 32 | 468.8 | 68.3 | ×1.05 | 5.89 | 5.70 | 195.8 |
| gan | +AdamW fused | 32 | 465.5 | 68.7 | ×1.06 | 6.01 | 5.74 | 194.4 |
| gan | +torch.compile | 32 | falló (inductor) | | | | | |
| gan | +torch.compile (NCHW) | 32 | 385.3 | 83.0 | ×1.28 | 4.20 | 6.94 | 160.9 |

### Batch (configuración final)

| Modelo | B | img/s | VRAM GB |
|---|---|---|---|
| ldm | 16 | 221.7 | 1.69 |
| ldm | 32 | 307.2 | 2.05 |
| ldm | 64 | 347.5 | 2.76 |
| ldm | 128 | 367.5 | 4.18 |
| flow | 16 | 233.8 | 1.70 |
| flow | 32 | 311.1 | 2.05 |
| flow | 64 | 349.7 | 2.77 |
| flow | 128 | 369.2 | 4.18 |
| dit | 16 | 378.9 | 1.35 |
| dit | 32 | 416.3 | 2.07 |
| dit | 64 | 431.1 | 3.49 |
| dit | 128 | 398.6 | 6.38 |
| gan | 16 | 74.1 | 2.44 |
| gan | 32 | 80.8 | 4.39 |
| gan | 64 | OOM | – |
| gan | 128 | OOM | – |

### Ejecuciones reales (de los logs de entrenamiento)

| Run | terminado | pasos | GPU-h | img/s mediana | VRAM pico GB | imágenes vistas | épocas (únicas / ×8) |
|---|---|---|---|---|---|---|---|
| ldm | True | 17417 | 2.50 | 255.9 | 5.26 | 2,229,376 | 166.8 / 20.9 |
| flow | True | 17722 | 2.57 | 258.1 | 5.26 | 2,268,416 | 169.7 / 21.2 |
| dit_s2 | True | 21912 | 2.50 | 313.9 | 5.19 | 2,804,736 | 209.9 / 26.2 |
| gan | True | 18822 | 2.50 | 67.7 | 5.89 | 601,600.0 | 45.0 / 5.6 |
- gan: peldaño '+torch.compile' falló (AssertionError: expected size 2048==2048, stride 16==1 at dim=1; expected size 4==4, stride 4==8192 at dim=2; expected size 4==4, stride 1==2048 at dim=3)
- re-medido 2026-11-22 20:07: gan (--merge; resto de modelos conservados de la ejecución anterior)

## Profiler — muestreo (top-5 por tiempo device (self))

- **ldm**: aten::cudnn_convolution 15.97%; aten::copy_ 15.69%; _ZN17cutlass__5x_cudnn6KernelI73cutlass_tensorop_bf16_s16816fprop_optimized_bf16_128x128_32x3_nhwc_align8EEvNT_6ParamsE 7.23%; aten::native_group_norm 6.48%; _ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE5_clEvEUlfE_EEvS4_RKT_EUliE_EEviT1_ 4.46%
- **flow**: aten::cudnn_convolution 15.86%; aten::copy_ 15.36%; _ZN17cutlass__5x_cudnn6KernelI73cutlass_tensorop_bf16_s16816fprop_optimized_bf16_128x128_32x3_nhwc_align8EEvNT_6ParamsE 7.17%; aten::native_group_norm 6.36%; _ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE5_clEvEUlfE_EEvS4_RKT_EUliE_EEviT1_ 4.37%
- **dit**: aten::addmm 18.73%; ampere_bf16_s1688gemm_bf16_128x128_ldg8_relu_f2f_stages_32x1_tn 18.61%; aten::add 8.44%; _ZN2at6native18elementwise_kernelILi128ELi4EZNS0_15gpu_kernel_implINS0_15CUDAFunctor_addIfEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_ 8.4%; aten::copy_ 6.79%
- **gan**: aten::native_batch_norm 15.25%; _ZN2at6native47batch_norm_transform_input_channels_last_kernelIN3c108BFloat16EfS3_Li4EEEvPKT_S6_PKT0_S9_PKT1_SC_PS4_iib 15.25%; aten::cudnn_convolution 13.36%; _ZN17cutlass__5x_cudnn6KernelI73cutlass_tensorop_bf16_s16816fprop_optimized_bf16_128x128_32x3_nhwc_align8EEvNT_6ParamsE 7.18%; aten::upsample_nearest2d 7.1%

## Profiler — entrenamiento (top-5 por tiempo device (self))

- **ldm**: aten::convolution_backward 16.79%; aten::cudnn_convolution 7.81%; _ZN17cutlass__5x_cudnn6KernelI86cutlass_tensorop_bf16_s16816dgrad_optimized_bf16_128x128_32x3_nhwc_unity_stride_align8EEvNT_6ParamsE 4.03%; sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize128x128x32_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn 3.17%; Optimizer.step#AdamW.step 2.66%
- **flow**: aten::convolution_backward 16.62%; aten::cudnn_convolution 7.69%; _ZN17cutlass__5x_cudnn6KernelI86cutlass_tensorop_bf16_s16816dgrad_optimized_bf16_128x128_32x3_nhwc_unity_stride_align8EEvNT_6ParamsE 3.95%; sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize128x128x32_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn 3.28%; aten::copy_ 2.67%
- **dit**: aten::mm 14.94%; aten::_efficient_attention_backward 9.66%; _Z52fmha_cutlassB_bf16_aligned_64x64_k64_seqaligned_sm80N22PyTorchMemEffAttention23AttentionBackwardKernelIN7cutlass4arch4Sm80ENS1_10bfloat16_tELb1ELb0ELb1ELi64ELi64ELi64ELb1EE6ParamsE 9.66%; ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn 7.45%; ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nt 7.36%
- **gan**: aten::cudnn_convolution 8.85%; aten::convolution_backward 8.69%; aten::copy_ 5.45%; aten::mul 4.76%; aten::native_batch_norm 3.46%
