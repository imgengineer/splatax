[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax v0.1.5`** (`SPLATAX_BACKEND=pallas`, fast default non-deterministic mode `deterministic=False`, i.e., the standalone Pallas Mosaic GPU backend) and the comparison baseline **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) plus `v0.1.1`, `v0.1.2`, `v0.1.3`, and `v0.1.4` (same PNG protocol) are retained alongside for continuity.

- **Total pure training time (63 valid 30k runs, 9×7)**: `gsplat 1.6.0` **6.52 h (391.0 min)** vs. `splatax v0.1.5` **1.43 h (86.1 min)** → **4.54× overall speedup** (**2.9 min** / `-3.2%` faster than `v0.1.4`'s 1.48 h; all 70 `splatax` runs finish in **1.65 h / 99.0 min**, **5.1 min** / `-4.9%` faster than `v0.1.4`).
- **Quality, rendering & VRAM**: `splatax` **matches or exceeds `gsplat 1.6.0`'s PSNR on 5 of 9 valid configurations** (up to **+0.05 dB**; `mcmc (3 mill)` reaches `29.96 dB / 0.895 SSIM` and unregularized 2DGS rises to `29.02 dB`), **matches or exceeds its SSIM on 8 of 9**, and lowers peak GPU memory by **2.8%–34.1%** on every configuration. Validation render latency drops across **all 10 configurations** vs. `v0.1.4` (`4.7%–13.4%` on 3DGS; `24.6%–25.0%` on 2DGS, breaking `< 1.0 ms/img`).

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.1.5-7k`** *(RTX 5090, PNG)* | 27.23 | 0.839 | 0.195 | **2.20** *(-37.7%)* | **0m22s *(22.3 s, 3.24×)*** | 2.04 | **0.75** |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.1.5-30k`** *(RTX 5090, PNG)* | 29.16 | 0.878 | 0.130 | **3.11** *(-32.5%)* | **1m17s *(77.3 s, 5.16×)*** | 2.76 | **0.90** *(7.25×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax v0.1.5` trains **5.16× faster** than `gsplat 1.6.0` at 30k (`1m17s` vs. `6m39s`), uses **32.5% less peak GPU memory** (`3.11 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **7.25× faster** (**0.90 ms/img** / 1,113 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,675 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.16 | **29.25** | 0.878 | **0.879** | 0.130 | **0.124** | 2,762,512 | 3,079,870 | **3.11** | 4.61 | **1.29** | 6.66 | **5.16×** |
| **absgrad** | 29.15 | **29.27** | **0.884** | 0.883 | 0.117 | **0.115** | 2,295,757 | 2,312,919 | **2.44** | 3.50 | **1.18** | 6.03 | **5.12×** |
| **antialiased** | 29.22 | **29.28** | 0.878 | 0.878 | 0.132 | **0.126** | 3,043,727 | 3,237,670 | **3.19** | 4.84 | **1.24** | 6.64 | **5.37×** |
| **mcmc (1 mill)** | **29.47** | 29.44 | **0.884** | 0.881 | 0.130 | 0.130 | 1,000,000 | 1,000,000 | **1.23** | 1.33 | **1.03** | 4.34 | **4.23×** |
| **mcmc (2 mill)** | **29.82** | 29.77 | **0.892** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **2.31** | 2.55 | **1.59** | 6.22 | **3.92×** |
| **mcmc (3 mill)** | **29.96** | 29.92 | **0.895** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **3.68** | 3.79 | **2.11** | 8.10 | **3.84×** |
| **absgrad & antialiased** | **29.27** | 29.25 | **0.886** | 0.884 | 0.116 | **0.115** | 2,477,366 | 2,396,249 | **2.71** | 3.62 | **1.19** | 6.08 | **5.09×** |
| **mcmc & antialiased** | 29.46 | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.25** | 1.34 | **1.04** | 4.36 | **4.21×** |

Across all 8 3DGS configurations, `splatax v0.1.5` trains **3.84×–5.37× faster** than `gsplat 1.6.0` on the same GPU (with `default`, `absgrad`, `antialiased`, and `absgrad & antialiased` all exceeding **5×**) while cutting peak VRAM by **2.8%–34.1%**; it matches or exceeds PSNR on **5 of 8** (`mcmc (2 mill)` reaches **29.82 dB** / **+0.05 dB**, and `mcmc (3 mill)` reaches **29.96 dB / 0.895 SSIM** / **+0.04 dB**) and matches or exceeds SSIM on **7 of 8** (`default` within 0.001).

### Training Memory & Time (3DGS Default)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **2.93** | **1.42** | **1.25** | **3.41** | **1.75** | **1.35** | **3.31** | **2.20** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **4.93** | **1.82** | **1.40** | **5.01** | **1.94** | **1.63** | **5.05** | **3.11** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **26.4** | **15.4** | **13.9** | **32.0** | **23.4** | **17.1** | **28.0** | **22.3** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **100.3** | **51.7** | **56.9** | **111.2** | **87.0** | **54.0** | **80.3** | **77.3** |

### Reproduction Metrics (3DGS Default, Same RTX 5090, PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **24.04** | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | 24.01 | 29.34 | 27.24 | 26.28 | 28.85 | 29.04 | 25.83 | 27.23 |
| `gsplat 1.6.0-30k` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | **31.65** | 26.86 | **29.25** |
| **`splatax-30k`** | **25.62** | 32.04 | 29.10 | 27.58 | 31.43 | 31.48 | 26.86 | 29.16 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | **0.928** | 0.887 | **0.838** | 0.910 | **0.903** | **0.737** | **0.841** |
| **`splatax-7k`** | 0.680 | 0.922 | **0.889** | 0.835 | **0.911** | 0.902 | 0.732 | 0.839 |
| `gsplat 1.6.0-30k` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | **0.928** | 0.782 | **0.879** |
| **`splatax-30k`** | 0.774 | 0.943 | **0.917** | **0.872** | 0.934 | 0.927 | 0.782 | 0.878 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | **0.191** | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.317 | 0.154 | 0.192 | 0.125 | 0.118 | 0.208 | 0.251 | 0.195 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.174 | 0.121 | 0.144 | 0.075 | 0.086 | 0.161 | 0.154 | 0.130 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 2.98 | 1.22 | 0.96 | 3.28 | 1.56 | 1.00 | 3.30 | 2.04 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.95 | 1.36 | 1.16 | 4.33 | 1.73 | 1.38 | 4.42 | 2.76 |

> **Protocol & provenance**: Both libraries ran on the same idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `packed=False`, `cache_images=False`, `num_workers=4`, `seed=42`, and lossless `PIL.Image.BICUBIC` `images_{f}_png` (4× outdoor / 2× indoor), using `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, and `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` ran on PyTorch `2.15.0+cu132` with `fused-ssim==1.0.0` compiled locally for `sm_120` (720p SSIM reduced from `1.23 ms` to `0.226 ms`) and `torch.optim.Adam(..., fused=True)`. All 70 `splatax v0.1.5` runs (8 3DGS + 2 2DGS configs) come from a single default `float32` full-suite run (`shN_moment_dtype='float32'`, all optional opt-in speedups disabled) with `SPLATAX_BACKEND=pallas` (fast default non-deterministic mode `deterministic=False`), adding NCU/nsys evidence-driven (NVlabs/kda) P0+P1 optimizations on top of `v0.1.4`: warp-per-Gaussian split emit for large Gaussians, analytic 4×4 affine cofactor inversion and fused `fused_2dgs_geom_loss_pallas` (single-graph execution, removing 14 `cuSOLVER` calls and graph breaks), persistent fixed-grid OneSweep radix sort, 16B-aligned `float4` AoS vectorized `fused_l1_ssim_loss`, 3DGS backward SMEM warp-slot rotation (`-37×` STS conflicts), 2DGS backward `scalar_back` / deferred `g_den_3d` / `s_cof` `LDS.128` (`109 → 92` regs), and fused `infer_proj_sh`+`count_tiles`+`inline_meta`+`packed_aos` zero-SoA-write inference. Metrics were cross-checked on CPU against `torchmetrics` (PSNR diff `< 6e-6 dB`, AlexNet LPIPS diff `< 1e-8`, SSIM diff `+0.002`).
>
> **Optional opt-in speedup presets**: The official baselines above keep default `float32` throughout. Measured earlier in the `v0.1.4` cycle on commit `391e692` under the same 7-scene 30k `default` protocol (the `v0.1.5` default `float32` baseline itself now reaches `77.3 s`), adding `--resolution-schedule 4000:4,10000:2 --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015` with `--shN-moment-dtype rmsprop_row` / `bfloat16_row` further lowers peak VRAM to **1.77–2.02 GB** (`-56%` to `-62%`); see [`docs/source_en/examples/colmap.rst`](source_en/examples/colmap.rst).
>
> **Run-to-run variance**: Each cell is a single run (`seed=42`); parallel GPU atomic accumulation is not bitwise deterministic.

---

## 2DGS

Evaluated with `prune_opa=0.05`, `near_plane=0.2`, and `far_plane=200.0`; the regularized setting enables `normal_loss_weight=0.05` after step 7,000 and `dist_loss_weight=0.01` after step 3,000.

### No Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s *(1336 s)* | 1.93 | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 28.76 | 0.867 | 0.145 | 3.70 | 15m44s *(944 s)* | 1.90 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.04** | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* | 1.85 | — |
| **`splatax v0.1.5-30k`** *(RTX 5090, PNG)* | 29.02 | **0.875** | 0.135 | **2.64** *(-23.3%)* | **1m38s *(98.2 s, 4.54×)*** | 2.10 | **0.99** |

### With Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 8.54* | 0.022* | 0.976* | 1.61* | 4m29s* *(268.6 s)* | 0.85* | — |
| **`splatax v0.1.5-30k`** *(RTX 5090, PNG)* | **28.71** | **0.871** | **0.138** | **2.77** | **1m51s *(110.8 s)*** | 2.18 | **0.98** |

> \* In `gsplat 1.6.0`, `simple_trainer_2dgs.py` with `--normal_loss --dist_loss` diverged on all 7 scenes to `5.70–11.41 dB` between steps 1,000 and 2,000 (while both loss weights were still `0.0`); `2dgs_noreg` converged normally in the same environment (`29.04 dB` mean).

### 2DGS No-Regularization Per-Scene Breakdown (Same RTX 5090)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **5.28** | **1.45** | **1.29** | **3.32** | **1.36** | **1.49** | **4.29** | **2.64** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **142.8** | **73.3** | **71.0** | **123.2** | **84.7** | **76.1** | **116.6** | **98.2** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | **32.11** | **28.91** | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| **`splatax-30k`** | **25.47** | 32.06 | 28.90 | 27.35 | 31.24 | 31.37 | 26.73 | 29.02 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| **`splatax-30k`** | **0.768** | 0.945 | **0.911** | **0.863** | **0.930** | **0.927** | **0.776** | **0.875** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | **0.171** | 0.122 | 0.152 | **0.081** | 0.092 | 0.161 | 0.163 | 0.135 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 4.48 | 1.00 | 0.72 | 2.98 | 0.85 | 0.97 | 3.71 | 2.10 |

### 2DGS Normal + Distortion Regularization Per-Scene Breakdown (Same RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.33 | 31.56 | 28.67 | 27.17 | 30.78 | 30.84 | 26.60 | 28.71 |
| **`splatax` SSIM ↑** | 0.765 | 0.943 | 0.909 | 0.860 | 0.927 | 0.924 | 0.772 | 0.871 |
| **`splatax` LPIPS ↓** | 0.174 | 0.125 | 0.156 | 0.083 | 0.095 | 0.167 | 0.169 | 0.138 |
| **`splatax` Time (s) ↓** | 161.4 | 82.4 | 79.8 | 137.8 | 97.0 | 86.0 | 131.1 | 110.8 |
| **`splatax` Render (ms/img) ↓** | 1.46 | 0.75 | 0.74 | 1.21 | 0.84 | 0.77 | 1.12 | 0.98 |
| **`splatax` Mem (GB) ↓** | 5.52 | 1.58 | 1.35 | 3.45 | 1.47 | 1.59 | 4.40 | 2.77 |
| **`splatax` #GS (M)** | 4.68 | 1.05 | 0.73 | 2.91 | 0.89 | 0.97 | 4.05 | 2.18 |
| `gsplat 1.6.0` PSNR\* | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |

---

## All 10 Configurations Per-Scene Summary (30k, Same RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | **31.65** | 26.86 | **29.25** |
| `default settings` | **`splatax`** | **25.62** | 32.04 | 29.10 | 27.58 | 31.43 | 31.48 | 26.86 | 29.16 |
| `absgrad` | `gsplat 1.6` | 25.70 | **31.81** | 29.12 | **27.83** | **31.56** | **31.74** | 27.09 | **29.27** |
| `absgrad` | **`splatax`** | **25.86** | 31.61 | **29.18** | 27.75 | 31.16 | 31.37 | 27.09 | 29.15 |
| `antialiased` | `gsplat 1.6` | 25.63 | **32.33** | **29.25** | **27.62** | **31.49** | **31.80** | **26.84** | **29.28** |
| `antialiased` | **`splatax`** | **25.64** | 32.16 | 29.23 | 27.57 | 31.37 | 31.75 | 26.80 | 29.22 |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | **32.74** | 29.50 | **27.31** | **31.69** | 32.33 | 26.96 | 29.44 |
| `mcmc (1 mill)` | **`splatax`** | **25.67** | 32.72 | **29.55** | 27.21 | 31.59 | **32.53** | **27.06** | **29.47** |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | 32.15 | 32.54 | 27.21 | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.91** | **33.16** | **29.78** | 27.61 | **32.25** | **32.81** | **27.22** | **29.82** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | 33.38 | 29.84 | **27.95** | 32.40 | 32.69 | 27.30 | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.03** | 33.38 | **29.88** | 27.87 | **32.45** | **32.78** | **27.31** | **29.96** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | 31.96 | **29.24** | **27.72** | 31.31 | **31.72** | 27.03 | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.92** | **32.25** | 28.92 | 27.53 | **31.72** | 31.41 | **27.12** | **29.27** |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | 32.89 | 29.59 | **27.21** | **31.82** | 32.35 | **26.82** | 29.46 |
| `mcmc & antialiased` | **`splatax`** | **25.56** | **32.90** | **29.65** | 27.08 | 31.73 | **32.54** | 26.77 | 29.46 |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | **32.11** | **28.91** | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| `2DGS (no reg.)` | **`splatax`** | **25.47** | 32.06 | 28.90 | 27.35 | 31.24 | 31.37 | 26.73 | 29.02 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.33** | **31.56** | **28.67** | **27.17** | **30.78** | **30.84** | **26.60** | **28.71** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | **0.928** | 0.782 | **0.879** |
| `default settings` | **`splatax`** | 0.774 | 0.943 | **0.917** | **0.872** | 0.934 | 0.927 | 0.782 | 0.878 |
| `absgrad` | `gsplat 1.6` | 0.790 | **0.943** | 0.917 | 0.874 | **0.933** | 0.931 | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.798** | 0.936 | **0.918** | **0.877** | 0.928 | **0.932** | **0.797** | **0.884** |
| `antialiased` | `gsplat 1.6` | **0.774** | 0.944 | 0.916 | 0.868 | 0.933 | 0.928 | **0.782** | 0.878 |
| `antialiased` | **`splatax`** | 0.772 | **0.946** | **0.917** | **0.869** | **0.934** | 0.928 | 0.780 | 0.878 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | 0.855 | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.780** | **0.954** | **0.925** | **0.857** | **0.937** | **0.940** | **0.793** | **0.884** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | 0.870 | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.797** | 0.957 | **0.929** | **0.871** | **0.941** | **0.942** | **0.804** | **0.892** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.804** | **0.959** | **0.930** | **0.877** | **0.942** | **0.943** | **0.809** | **0.895** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | 0.949 | **0.917** | 0.873 | 0.934 | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.799** | 0.949 | 0.915 | **0.875** | **0.936** | 0.932 | **0.798** | **0.886** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | 0.853 | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.779** | 0.954 | **0.926** | **0.855** | **0.937** | **0.940** | **0.790** | **0.883** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.768** | 0.945 | **0.911** | **0.863** | **0.930** | **0.927** | **0.776** | **0.875** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.004* | 0.033* | 0.029* | 0.003* | 0.016* | 0.066* | 0.008* | 0.022* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.765** | **0.943** | **0.909** | **0.860** | **0.927** | **0.924** | **0.772** | **0.871** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.174 | 0.121 | 0.144 | 0.075 | 0.086 | 0.161 | 0.154 | 0.130 |
| `absgrad` | `gsplat 1.6` | **0.130** | **0.112** | 0.138 | **0.069** | **0.084** | **0.140** | 0.128 | **0.115** |
| `absgrad` | **`splatax`** | 0.132 | 0.121 | **0.137** | 0.070 | 0.086 | 0.147 | 0.128 | 0.117 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | 0.085 | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.183 | 0.119 | 0.142 | 0.080 | 0.085 | 0.160 | 0.155 | 0.132 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | **0.106** | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | 0.130 |
| `mcmc (1 mill)` | **`splatax`** | 0.187 | 0.107 | **0.129** | 0.105 | **0.086** | 0.133 | 0.165 | 0.130 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | **0.099** | 0.121 | **0.085** | 0.081 | **0.125** | 0.139 | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.156 | 0.100 | **0.120** | 0.087 | **0.079** | 0.127 | 0.139 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | **0.141** | **0.096** | 0.117 | **0.078** | 0.078 | **0.124** | **0.128** | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.142 | 0.097 | **0.116** | 0.079 | **0.077** | 0.125 | 0.129 | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | **0.136** | **0.072** | 0.083 | **0.139** | 0.129 | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.135 | 0.111 | 0.137 | 0.073 | **0.082** | 0.144 | **0.128** | 0.116 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | 0.129 | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.194 | 0.107 | 0.129 | 0.111 | **0.086** | 0.134 | 0.171 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | **0.171** | 0.122 | 0.152 | **0.081** | 0.092 | 0.161 | 0.163 | 0.135 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.999* | 0.913* | 0.981* | 1.052* | 1.014* | 0.895* | 0.975* | 0.976* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.174** | **0.125** | **0.156** | **0.083** | **0.095** | **0.167** | **0.169** | **0.138** |

### Peak Train Memory (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **4.93** | **1.82** | **1.40** | **5.01** | **1.94** | **1.63** | **5.05** | **3.11** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **4.94** | **1.25** | **1.26** | **2.97** | **1.58** | **1.63** | **3.43** | **2.44** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **5.65** | **1.68** | **1.43** | **5.04** | **1.94** | **1.68** | **4.91** | **3.19** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | 1.36 | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **1.21** | **1.27** | **1.23** | **1.23** | **1.24** | **1.25** | **1.22** | **1.23** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **2.13** | **2.54** | **2.54** | **2.15** | **2.15** | **2.54** | **2.13** | **2.31** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | **3.80** | **3.99** | 3.66 | 3.84 | **3.86** | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **3.23** | 4.26 | 4.27 | **3.26** | **3.25** | 4.31 | **3.22** | **3.68** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **5.78** | **1.29** | **1.32** | **3.49** | **1.61** | **1.66** | **3.81** | **2.71** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **1.22** | **1.24** | **1.24** | **1.21** | **1.24** | **1.36** | **1.21** | **1.25** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **5.28** | **1.45** | **1.29** | **3.32** | **1.36** | **1.49** | **4.29** | **2.64** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.85* | 1.82* | 1.68* | 3.13* | 1.89* | 1.59* | 0.32* | 1.61* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **5.52** | **1.58** | **1.35** | **3.45** | **1.47** | **1.59** | **4.40** | **2.77** |

### Pure Train Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **100.3** | **51.7** | **56.9** | **111.2** | **87.0** | **54.0** | **80.3** | **77.3** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **98.4** | **46.9** | **52.2** | **88.2** | **80.5** | **55.9** | **72.6** | **70.7** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **99.2** | **51.6** | **55.5** | **99.7** | **83.2** | **51.7** | **78.4** | **74.2** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **46.9** | **67.7** | **79.8** | **48.5** | **76.8** | **62.7** | **48.7** | **61.6** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **69.0** | **108.8** | **125.3** | **74.6** | **122.5** | **94.2** | **72.8** | **95.3** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **90.5** | **146.6** | **165.6** | **100.2** | **166.5** | **122.4** | **94.8** | **126.6** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **101.5** | **46.8** | **52.1** | **89.8** | **79.2** | **55.7** | **76.1** | **71.6** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **47.4** | **68.4** | **80.7** | **48.5** | **77.9** | **63.7** | **49.0** | **62.2** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **142.8** | **73.3** | **71.0** | **123.2** | **84.7** | **76.1** | **116.6** | **98.2** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 179.3* | 294.9* | 305.2* | 322.7* | 299.1* | 287.8* | 191.1* | 268.6* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **161.4** | **82.4** | **79.8** | **137.8** | **97.0** | **86.0** | **131.1** | **110.8** |

---

## Same-Protocol Version Progression (PNG: `v0.1.1` → `v0.1.2` → `v0.1.3` → `v0.1.4` → `v0.1.5`)

| Config | `v0.1.4` PSNR / SSIM / LPIPS | `v0.1.5` PSNR / SSIM / LPIPS | Δ PSNR | `v0.1.4` Mem | `v0.1.5` Mem | `v0.1.1` Time (s) | `v0.1.2` Time (s) | `v0.1.3` Time (s) | `v0.1.4` Time (s) | `v0.1.5` Time (s) | vs. `v0.1.4` | Eval Render `v0.1.4 → v0.1.5` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.17 / 0.879 / 0.130 | 29.16 / 0.878 / 0.130 | -0.01 | 3.03 GB | 3.11 GB | 151.6 | 149.1 | 115.2 | 81.3 | **77.3** | 1.05× | 0.98 → **0.90** (-8.3%) |
| **absgrad** | 29.17 / 0.885 / 0.117 | 29.15 / 0.884 / 0.117 | -0.02 | 2.48 GB | 2.44 GB | 139.9 | 137.4 | 105.2 | 75.5 | **70.7** | 1.07× | 0.85 → **0.80** (-6.4%) |
| **antialiased** | 29.29 / 0.878 / 0.132 | 29.22 / 0.878 / 0.132 | -0.07 | 3.18 GB | 3.19 GB | 146.5 | 144.6 | 108.9 | 74.1 | **74.2** | 1.00× | 0.95 → **0.88** (-7.8%) |
| **mcmc (1 mill)** | 29.46 / 0.884 / 0.130 | 29.47 / 0.884 / 0.130 | +0.01 | 1.25 GB | 1.23 GB | 112.0 | 112.0 | 83.6 | 64.4 | **61.6** | 1.05× | 0.82 → **0.71** (-13.0%) |
| **mcmc (2 mill)** | 29.82 / 0.892 / 0.115 | 29.82 / 0.892 / 0.115 | 0.00 | 2.31 GB | 2.31 GB | 156.1 | 156.4 | 134.7 | 97.4 | **95.3** | 1.02× | 1.19 → **1.06** (-10.6%) |
| **mcmc (3 mill)** | 29.96 / 0.895 / 0.109 | 29.96 / 0.895 / 0.109 | 0.00 | 3.54 GB | 3.68 GB | 210.2 | 210.4 | 187.7 | 127.6 | **126.6** | 1.01× | 1.54 → **1.42** (-8.0%) |
| **absgrad & antialiased** | 29.35 / 0.886 / 0.116 | 29.27 / 0.886 / 0.116 | -0.08 | 2.61 GB | 2.71 GB | 139.3 | 139.3 | 105.6 | 70.9 | **71.6** | 0.99× | 0.85 → **0.81** (-4.2%) |
| **mcmc & antialiased** | 29.49 / 0.883 / 0.133 | 29.46 / 0.883 / 0.133 | -0.03 | 1.25 GB | 1.25 GB | 112.3 | 111.5 | 84.2 | 64.6 | **62.2** | 1.04× | 0.84 → **0.73** (-12.6%) |
| **2DGS (no reg.)** | 28.98 / 0.874 / 0.135 | 29.02 / 0.875 / 0.135 | +0.04 | 2.64 GB | 2.64 GB | 184.5 | 162.3 | 131.4 | 106.5 | **98.2** | 1.08× | 1.32 → **0.99** (-25.2%) |
| **2DGS (normal + dist. reg.)** | 28.73 / 0.871 / 0.138 | 28.71 / 0.871 / 0.138 | -0.02 | 2.73 GB | 2.77 GB | 191.8 | 169.7 | 151.0 | 130.1 | **110.8** | 1.17× | 1.30 → **0.98** (-24.4%) |

> Relative to `v0.1.4` under the identical streaming lossless PNG default `float32` protocol, `v0.1.5` lowers the 63 valid runs total pure training time to **`1.43 h` (`86.1 min`, `4.54×` overall vs. `gsplat 1.6.0`)** and all 70 runs to **`1.65 h` (`99.0 min`, `-5.1 min`)**, led by `default settings` (`81.3 → 77.3 s`, **5.16×** vs. `gsplat 1.6.0`), `absgrad` (`75.5 → 70.7 s`, **5.12×**), `mcmc (1 mill)` (`64.4 → 61.6 s`, **4.23×**), `2DGS (no reg.)` (`106.5 → 98.2 s`, `-7.8%`, **4.54×** vs. `gsplat 1.6.0`, with PSNR improving to `29.02 dB`), and `2DGS (normal + dist. reg.)` (`130.1 → 110.8 s`, `-14.8%` / **1.17×**). Validation render latency drops across all 10 configurations (`4.7%–13.4%` on 3DGS and `24.6%–25.0%` on 2DGS, breaking `< 1.0 ms/img`). Per-scene speedups over `gsplat 1.6.0` span **3.84×–5.85×** for default 3DGS and **3.93×–5.10×** for 2DGS (no reg.).

---

## Reproducing These Results

All tables above can be reproduced with [`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py):

```bash
# 1. Run 3DGS Default (7k & 30k across all 7 Mip-NeRF 360 scenes; pass --no-prefer-png for legacy JPEG)
XLA_PYTHON_CLIENT_PREALLOCATE=false SPLATAX_BACKEND=pallas uv run python examples/benchmarks/eval_m360.py \
  --mode run-configs --configs default \
  --data-root /path/to/MipNerf360 --out-dir results/m360_eval

# 2. Run the entire 70-run suite (3DGS Default + 7 Feature Ablations + 2DGS No-Reg & Reg)
XLA_PYTHON_CLIENT_PREALLOCATE=false SPLATAX_BACKEND=pallas uv run python examples/benchmarks/eval_m360.py \
  --mode run-configs --skip-existing \
  --data-root /path/to/MipNerf360 --out-dir results/m360_eval

# 3. Print / regenerate Markdown tables from saved JSON stats
uv run python examples/benchmarks/eval_m360.py \
  --mode report --out-dir results/m360_eval
```
