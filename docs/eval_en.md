[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax v0.1.4`** (`SPLATAX_BACKEND=pallas`, fast default non-deterministic mode `deterministic=False`, i.e., the standalone Pallas Mosaic GPU backend) and the comparison baseline **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) plus `v0.1.1`, `v0.1.2`, and `v0.1.3` (same PNG protocol) are retained alongside for continuity.

- **Total pure training time (63 valid 30k runs, 9×7)**: `gsplat 1.6.0` **6.52 h (391.0 min)** vs. `splatax v0.1.4` **1.48 h (88.9 min)** → **4.40× overall speedup** (**34.3 min** / `-27.8%` / `1.39×` faster than `v0.1.3`'s 2.05 h; all 70 `splatax` runs finish in **1.74 h / 104.1 min**, **36.8 min** / `-26.1%` faster than `v0.1.3`).
- **Quality & VRAM**: `splatax` **strictly exceeds `gsplat 1.6.0`'s PSNR on 6 of 9 valid configurations** (up to **+0.10 dB**; remaining 3 configs within `0.06–0.10 dB`), **matches or exceeds its SSIM on all 9 of 9**, and lowers peak GPU memory by **5.9%–34.3%** on every configuration.

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.1.4-7k`** *(RTX 5090, PNG)* | 27.24 | 0.839 | 0.196 | **2.17** *(-38.9%)* | **0m21s *(21.5 s, 3.37×)*** | 2.05 | **0.83** |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | 0.879 | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.1.4-30k`** *(RTX 5090, PNG)* | 29.17 | 0.879 | 0.130 | **3.03** *(-34.2%)* | **1m21s *(81.3 s, 4.91×)*** | 2.78 | **0.98** *(6.67×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax v0.1.4` trains **4.91× faster** than `gsplat 1.6.0` at 30k (`1m21s` vs. `6m39s`), uses **34.2% less peak GPU memory** (`3.03 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **6.67× faster** (**0.98 ms/img** / 1,023 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,621 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.17 | **29.25** | 0.879 | 0.879 | 0.130 | **0.124** | 2,782,742 | 3,079,870 | **3.03** | 4.61 | **1.35** | 6.66 | **4.91×** |
| **absgrad** | 29.17 | **29.27** | **0.885** | 0.883 | 0.117 | **0.115** | 2,275,768 | 2,312,919 | **2.48** | 3.50 | **1.26** | 6.03 | **4.79×** |
| **antialiased** | **29.29** | 29.28 | 0.878 | 0.878 | 0.132 | **0.126** | 3,060,473 | 3,237,670 | **3.18** | 4.84 | **1.23** | 6.64 | **5.38×** |
| **mcmc (1 mill)** | **29.46** | 29.44 | **0.884** | 0.881 | 0.130 | 0.130 | 1,000,000 | 1,000,000 | **1.25** | 1.33 | **1.07** | 4.34 | **4.04×** |
| **mcmc (2 mill)** | **29.82** | 29.77 | **0.892** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **2.31** | 2.55 | **1.62** | 6.22 | **3.83×** |
| **mcmc (3 mill)** | **29.96** | 29.92 | **0.895** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **3.54** | 3.79 | **2.13** | 8.10 | **3.81×** |
| **absgrad & antialiased** | **29.35** | 29.25 | **0.886** | 0.884 | 0.116 | **0.115** | 2,457,861 | 2,396,249 | **2.61** | 3.62 | **1.18** | 6.08 | **5.14×** |
| **mcmc & antialiased** | **29.49** | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.25** | 1.34 | **1.08** | 4.36 | **4.05×** |

Across all 8 3DGS configurations, `splatax v0.1.4` trains **3.81×–5.38× faster** than `gsplat 1.6.0` on the same GPU while cutting peak VRAM by **5.9%–34.3%**; it strictly exceeds PSNR on **6 of 8** (`absgrad & antialiased` is **+0.10 dB** ahead, `mcmc (2 mill)` reaches **29.82 dB** / **+0.05 dB**, and `mcmc (3 mill)` reaches **29.96 dB / 0.895 SSIM** / **+0.04 dB**) and matches or exceeds SSIM on **all 8 of 8**.

### Training Memory & Time (3DGS Default)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **2.85** | **1.39** | **1.26** | **3.46** | **1.58** | **1.20** | **3.42** | **2.17** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **4.94** | **1.61** | **1.40** | **4.86** | **1.94** | **1.61** | **4.88** | **3.03** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **25.6** | **15.1** | **13.1** | **31.3** | **21.7** | **13.8** | **29.6** | **21.5** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **99.4** | **51.1** | **56.2** | **110.0** | **85.6** | **64.9** | **101.9** | **81.3** |

### Reproduction Metrics (3DGS Default, Same RTX 5090, PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 24.04 | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | **24.06** | 29.16 | 27.26 | 26.30 | 29.06 | 29.07 | 25.79 | 27.24 |
| `gsplat 1.6.0-30k` | 25.61 | **32.24** | 29.14 | **27.73** | **31.49** | **31.65** | 26.86 | **29.25** |
| **`splatax-30k`** | **25.71** | 31.97 | **29.15** | 27.64 | 31.44 | 31.42 | **26.88** | 29.17 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | **0.928** | 0.887 | **0.838** | 0.910 | 0.903 | **0.737** | **0.841** |
| **`splatax-7k`** | 0.681 | 0.920 | **0.889** | 0.835 | **0.911** | **0.904** | 0.731 | 0.839 |
| `gsplat 1.6.0-30k` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | **0.928** | 0.782 | 0.879 |
| **`splatax-30k`** | **0.776** | 0.945 | **0.917** | **0.872** | 0.934 | 0.927 | 0.782 | 0.879 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | **0.191** | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.317 | 0.157 | 0.192 | 0.126 | 0.118 | 0.207 | 0.252 | 0.196 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.174 | 0.120 | 0.143 | 0.075 | 0.086 | 0.160 | 0.153 | 0.130 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 2.97 | 1.23 | 0.96 | 3.26 | 1.56 | 0.99 | 3.41 | 2.05 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.96 | 1.38 | 1.17 | 4.29 | 1.73 | 1.36 | 4.59 | 2.78 |

> **Protocol & provenance**: Both libraries ran on the same idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `packed=False`, `cache_images=False`, `num_workers=4`, `seed=42`, and lossless `PIL.Image.BICUBIC` `images_{f}_png` (4× outdoor / 2× indoor), using `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, and `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` ran on PyTorch `2.15.0+cu132` with `fused-ssim==1.0.0` compiled locally for `sm_120` (720p SSIM reduced from `1.23 ms` to `0.226 ms`) and `torch.optim.Adam(..., fused=True)`. All 70 `splatax v0.1.4` runs (8 3DGS + 2 2DGS configs) come from a single default `float32` full-suite run (`shN_moment_dtype='float32'`, all new opt-in algorithmic speedups disabled) with `SPLATAX_BACKEND=pallas` (fast default non-deterministic mode `deterministic=False`), adding GPU Morton reordering, fused in-kernel MCMC noise (`Philox4x32-10`), tail-first LPT Split-K dispatch, extended 2DGS Split-K forward, exact zero-cotangent early exit in 3DGS/2DGS backward, consistent bucket device sharding, a single-graph compiled training step with inline `3×3` tile intersection and fast `absgrad`/MCMC/antialiased paths, `4×4` half-warp 3DGS forward and Top/Bot `8×4` 3DGS backward rasterizers, fused 3DGS projection + `count_tiles`, register-diet depth sort and 2DGS forward/backward kernels, and migration to stable `jax.pallas` on top of `v0.1.3`. Metrics were cross-checked on CPU against `torchmetrics` (PSNR diff `< 6e-6 dB`, AlexNet LPIPS diff `< 1e-8`, SSIM diff `+0.002`).
>
> **Optional opt-in speedup presets**: The official baselines above keep default `float32` throughout. Measured earlier in the `v0.1.4` cycle on commit `391e692` under the same 7-scene 30k `default` protocol (subsequent `v0.1.4` kernel optimizations lowered the default `float32` baseline itself to `81.3 s`), adding `--resolution-schedule 4000:4,10000:2 --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015` with `--shN-moment-dtype rmsprop_row` lowered means to **77.5 s** (**5.16×** vs. `gsplat 1.6.0`), **1.77 GB** (`-61.6%`), **2.25M Gaussians**, and **0.85 ms/img** (1,183 FPS) at `29.18 PSNR / 0.881 SSIM / 0.126 LPIPS`; with `--shN-moment-dtype bfloat16_row` it reached **79.3 s** (**5.04×**), **2.02 GB** (`-56.1%`), **2.22M Gaussians**, and **0.85 ms/img** (1,179 FPS) at `29.07 PSNR / 0.880 SSIM / 0.128 LPIPS` (single-run); see [`docs/source_en/examples/colmap.rst`](source_en/examples/colmap.rst).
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
| **`splatax v0.1.4-30k`** *(RTX 5090, PNG)* | 28.98 | **0.874** | 0.135 | **2.64** *(-23.5%)* | **1m47s *(106.5 s, 4.19×)*** | 2.12 | **1.32** |

### With Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 8.54* | 0.022* | 0.976* | 1.61* | 4m29s* *(268.6 s)* | 0.85* | — |
| **`splatax v0.1.4-30k`** *(RTX 5090, PNG)* | **28.73** | **0.871** | **0.138** | **2.73** | **2m10s *(130.1 s)*** | 2.13 | **1.30** |

> \* In `gsplat 1.6.0`, `simple_trainer_2dgs.py` with `--normal_loss --dist_loss` diverged on all 7 scenes to `5.70–11.41 dB` between steps 1,000 and 2,000 (while both loss weights were still `0.0`); `2dgs_noreg` converged normally in the same environment (`29.04 dB` mean).

### 2DGS No-Regularization Per-Scene Breakdown (Same RTX 5090)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **5.36** | **1.45** | **1.27** | **3.37** | **1.34** | **1.43** | **4.22** | **2.64** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **150.1** | **87.3** | **79.2** | **128.5** | **92.2** | **83.9** | **124.6** | **106.5** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | 32.11 | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| **`splatax-30k`** | **25.45** | **32.12** | **28.95** | 27.36 | 31.09 | 31.20 | 26.71 | 28.98 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| **`splatax-30k`** | **0.767** | **0.946** | **0.912** | **0.863** | **0.930** | **0.927** | **0.776** | **0.874** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | **0.173** | 0.122 | 0.152 | **0.081** | 0.093 | 0.161 | 0.164 | 0.135 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 4.54 | 1.01 | 0.72 | 2.97 | 0.85 | 1.02 | 3.76 | 2.12 |

### 2DGS Normal + Distortion Reg. Per-Scene Breakdown (Same RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.35 | 31.61 | 28.65 | 27.18 | 30.70 | 31.02 | 26.58 | 28.73 |
| **`splatax` SSIM ↑** | 0.765 | 0.943 | 0.909 | 0.860 | 0.927 | 0.924 | 0.772 | 0.871 |
| **`splatax` LPIPS ↓** | 0.173 | 0.126 | 0.155 | 0.083 | 0.095 | 0.166 | 0.169 | 0.138 |
| **`splatax` Time (s) ↓** | 178.5 | 108.3 | 99.9 | 154.1 | 117.3 | 105.1 | 147.4 | 130.1 |
| **`splatax` Render (ms/img) ↓** | 1.75 | 1.24 | 1.06 | 1.43 | 1.14 | 1.00 | 1.45 | 1.30 |
| **`splatax` Mem (GB) ↓** | 5.34 | 1.59 | 1.41 | 3.46 | 1.48 | 1.48 | 4.36 | 2.73 |
| **`splatax` #GS (M)** | 4.42 | 1.04 | 0.74 | 2.89 | 0.89 | 0.97 | 3.95 | 2.13 |
| `gsplat 1.6.0` PSNR\* | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |

---

## Per-Scene Summary for All 10 Configurations (30k, Same RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | **32.24** | 29.14 | **27.73** | **31.49** | **31.65** | 26.86 | **29.25** |
| `default settings` | **`splatax`** | **25.71** | 31.97 | **29.15** | 27.64 | 31.44 | 31.42 | **26.88** | 29.17 |
| `absgrad` | `gsplat 1.6` | 25.70 | 31.81 | 29.12 | **27.83** | **31.56** | **31.74** | 27.09 | **29.27** |
| `absgrad` | **`splatax`** | **25.82** | **32.11** | **29.15** | 27.52 | 31.00 | 31.43 | **27.15** | 29.17 |
| `antialiased` | `gsplat 1.6` | 25.63 | 32.33 | 29.25 | **27.62** | 31.49 | **31.80** | **26.84** | 29.28 |
| `antialiased` | **`splatax`** | 25.63 | **32.45** | **29.27** | 27.52 | **31.61** | 31.74 | 26.79 | **29.29** |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | 32.74 | 29.50 | **27.31** | **31.69** | 32.33 | 26.96 | 29.44 |
| `mcmc (1 mill)` | **`splatax`** | **25.63** | 32.74 | **29.51** | 27.20 | 31.54 | **32.59** | **26.99** | **29.46** |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | 32.15 | 32.54 | 27.21 | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.92** | **33.20** | **29.81** | 27.66 | **32.27** | **32.60** | **27.25** | **29.82** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | 33.38 | 29.84 | **27.95** | **32.40** | 32.69 | 27.30 | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.04** | **33.43** | **29.90** | 27.90 | 32.25 | **32.73** | **27.45** | **29.96** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | 31.96 | 29.24 | **27.72** | 31.31 | **31.72** | **27.03** | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.89** | **32.22** | **29.33** | 27.64 | **31.75** | 31.62 | 26.99 | **29.35** |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | 32.89 | 29.59 | **27.21** | **31.82** | 32.35 | **26.82** | 29.46 |
| `mcmc & antialiased` | **`splatax`** | **25.61** | **32.92** | **29.60** | 27.11 | 31.76 | **32.63** | 26.80 | **29.49** |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | 32.11 | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| `2DGS (no reg.)` | **`splatax`** | **25.45** | **32.12** | **28.95** | 27.36 | 31.09 | 31.20 | 26.71 | 28.98 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.35** | **31.61** | **28.65** | **27.18** | **30.70** | **31.02** | **26.58** | **28.73** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | **0.928** | 0.782 | 0.879 |
| `default settings` | **`splatax`** | **0.776** | 0.945 | **0.917** | **0.872** | 0.934 | 0.927 | 0.782 | 0.879 |
| `absgrad` | `gsplat 1.6` | 0.790 | 0.943 | 0.917 | 0.874 | **0.933** | 0.931 | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.798** | **0.948** | 0.917 | **0.876** | 0.925 | **0.932** | **0.796** | **0.885** |
| `antialiased` | `gsplat 1.6` | **0.774** | 0.944 | 0.916 | 0.868 | 0.933 | 0.928 | **0.782** | 0.878 |
| `antialiased` | **`splatax`** | 0.773 | **0.948** | **0.917** | **0.869** | **0.934** | 0.928 | 0.780 | 0.878 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | 0.855 | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.780** | **0.954** | **0.925** | **0.857** | **0.937** | **0.940** | **0.792** | **0.884** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | 0.870 | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.797** | **0.958** | **0.929** | **0.871** | **0.941** | **0.942** | **0.805** | **0.892** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.804** | **0.959** | **0.930** | **0.877** | **0.942** | **0.943** | **0.811** | **0.895** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | **0.949** | 0.917 | 0.873 | 0.934 | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.798** | 0.945 | **0.919** | **0.875** | **0.936** | **0.933** | **0.796** | **0.886** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | 0.853 | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.780** | 0.954 | **0.926** | **0.855** | **0.937** | **0.940** | **0.792** | **0.883** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.767** | **0.946** | **0.912** | **0.863** | **0.930** | **0.927** | **0.776** | **0.874** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.004* | 0.033* | 0.029* | 0.003* | 0.016* | 0.066* | 0.008* | 0.022* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.765** | **0.943** | **0.909** | **0.860** | **0.927** | **0.924** | **0.772** | **0.871** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.174 | 0.120 | 0.143 | 0.075 | 0.086 | 0.160 | 0.153 | 0.130 |
| `absgrad` | `gsplat 1.6` | **0.130** | 0.112 | 0.138 | **0.069** | **0.084** | **0.140** | 0.128 | **0.115** |
| `absgrad` | **`splatax`** | 0.133 | 0.112 | **0.137** | 0.071 | 0.089 | 0.146 | 0.128 | 0.117 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | 0.085 | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.183 | 0.118 | 0.142 | 0.081 | 0.085 | 0.159 | 0.156 | 0.132 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | 0.106 | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | 0.130 |
| `mcmc (1 mill)` | **`splatax`** | 0.188 | 0.106 | **0.129** | 0.105 | **0.085** | 0.133 | 0.166 | 0.130 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | 0.099 | 0.121 | **0.085** | 0.081 | **0.125** | 0.139 | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.155 | 0.099 | **0.120** | 0.087 | **0.079** | 0.127 | 0.139 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.141 | 0.096 | 0.117 | **0.078** | 0.078 | **0.124** | 0.128 | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.141 | 0.096 | **0.116** | 0.079 | **0.077** | 0.125 | 0.128 | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | 0.136 | **0.072** | 0.083 | **0.139** | **0.129** | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.137 | 0.113 | 0.136 | 0.073 | **0.082** | 0.143 | 0.130 | 0.116 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | 0.129 | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.193 | 0.107 | 0.129 | 0.111 | **0.086** | 0.134 | 0.171 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | **0.173** | 0.122 | 0.152 | **0.081** | 0.093 | 0.161 | 0.164 | 0.135 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.999* | 0.913* | 0.981* | 1.052* | 1.014* | 0.895* | 0.975* | 0.976* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.173** | **0.126** | **0.155** | **0.083** | **0.095** | **0.166** | **0.169** | **0.138** |

### Peak Training Memory (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **4.94** | **1.61** | **1.40** | **4.86** | **1.94** | **1.61** | **4.88** | **3.03** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **4.92** | **1.29** | **1.27** | **2.96** | **1.64** | **1.72** | **3.56** | **2.48** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **5.73** | **1.64** | **1.39** | **4.96** | **1.92** | **1.70** | **4.90** | **3.18** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | 1.36 | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **1.23** | **1.27** | **1.24** | **1.22** | **1.23** | **1.35** | **1.23** | **1.25** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **2.15** | **2.52** | **2.56** | **2.12** | **2.13** | **2.52** | **2.17** | **2.31** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | **3.80** | 3.99 | 3.66 | 3.84 | **3.86** | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **3.21** | 4.25 | **3.30** | **3.23** | **3.28** | 4.27 | **3.20** | **3.54** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **4.97** | **1.30** | **1.26** | **3.47** | **1.62** | **1.83** | **3.79** | **2.61** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **1.22** | **1.27** | **1.23** | **1.22** | **1.24** | **1.37** | **1.23** | **1.25** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **5.36** | **1.45** | **1.27** | **3.37** | **1.34** | **1.43** | **4.22** | **2.64** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.85* | 1.82* | 1.68* | 3.13* | 1.89* | 1.59* | 0.32* | 1.61* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **5.34** | **1.59** | **1.41** | **3.46** | **1.48** | **1.48** | **4.36** | **2.73** |

### Pure Training Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **99.4** | **51.1** | **56.2** | **110.0** | **85.6** | **64.9** | **101.9** | **81.3** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **127.7** | **52.1** | **52.1** | **88.2** | **80.4** | **55.5** | **72.7** | **75.5** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **99.1** | **51.3** | **55.5** | **99.4** | **83.0** | **51.5** | **78.5** | **74.1** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **48.1** | **70.6** | **84.3** | **49.1** | **81.2** | **67.6** | **49.6** | **64.4** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **69.8** | **110.4** | **129.4** | **75.4** | **126.5** | **97.1** | **73.1** | **97.4** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **90.8** | **147.4** | **166.4** | **100.2** | **168.5** | **124.9** | **95.2** | **127.6** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **97.8** | **46.8** | **52.0** | **89.4** | **79.1** | **55.6** | **75.7** | **70.9** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **48.6** | **69.4** | **84.9** | **49.3** | **81.5** | **68.9** | **49.9** | **64.6** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **150.1** | **87.3** | **79.2** | **128.5** | **92.2** | **83.9** | **124.6** | **106.5** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 179.3* | 294.9* | 305.2* | 322.7* | 299.1* | 287.8* | 191.1* | 268.6* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **178.5** | **108.3** | **99.9** | **154.1** | **117.3** | **105.1** | **147.4** | **130.1** |

---

## Same-Protocol Version Progression (PNG: `v0.1.1` → `v0.1.2` → `v0.1.3` → `v0.1.4`)

| Config | `v0.1.3` PSNR / SSIM / LPIPS | `v0.1.4` PSNR / SSIM / LPIPS | Δ PSNR | `v0.1.3` Mem | `v0.1.4` Mem | `v0.1.1` Time (s) | `v0.1.2` Time (s) | `v0.1.3` Time (s) | `v0.1.4` Time (s) | vs. `v0.1.3` | Eval Render `v0.1.3 → v0.1.4` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.10 / 0.878 / 0.130 | 29.17 / 0.879 / 0.130 | +0.07 | 3.05 GB | 3.03 GB | 151.6 | 149.1 | 115.2 | **81.3** | 1.42× | 1.10 → **0.98** (-11.3%) |
| **absgrad** | 29.22 / 0.885 / 0.117 | 29.17 / 0.885 / 0.117 | -0.05 | 2.48 GB | 2.48 GB | 139.9 | 137.4 | 105.2 | **75.5** | 1.39× | 0.95 → **0.85** (-9.9%) |
| **antialiased** | 29.17 / 0.877 / 0.133 | 29.29 / 0.878 / 0.132 | +0.12 | 3.17 GB | 3.18 GB | 146.5 | 144.6 | 108.9 | **74.1** | 1.47× | 1.07 → **0.95** (-11.7%) |
| **mcmc (1 mill)** | 29.43 / 0.883 / 0.131 | 29.46 / 0.884 / 0.130 | +0.03 | 1.21 GB | 1.25 GB | 112.0 | 112.0 | 83.6 | **64.4** | 1.30× | 0.86 → **0.82** (-4.7%) |
| **mcmc (2 mill)** | 29.84 / 0.892 / 0.115 | 29.82 / 0.892 / 0.115 | -0.02 | 2.32 GB | 2.31 GB | 156.1 | 156.4 | 134.7 | **97.4** | 1.38× | 1.33 → **1.19** (-10.4%) |
| **mcmc (3 mill)** | 29.97 / 0.895 / 0.109 | 29.96 / 0.895 / 0.109 | -0.01 | 3.56 GB | 3.54 GB | 210.2 | 210.4 | 187.7 | **127.6** | 1.47× | 1.81 → **1.54** (-14.8%) |
| **absgrad & antialiased** | 29.25 / 0.885 / 0.116 | 29.35 / 0.886 / 0.116 | +0.10 | 2.59 GB | 2.61 GB | 139.3 | 139.3 | 105.6 | **70.9** | 1.49× | 0.97 → **0.85** (-12.3%) |
| **mcmc & antialiased** | 29.45 / 0.883 / 0.133 | 29.49 / 0.883 / 0.133 | +0.04 | 1.23 GB | 1.25 GB | 112.3 | 111.5 | 84.2 | **64.6** | 1.30× | 0.88 → **0.84** (-5.0%) |
| **2DGS (no reg.)** | 29.05 / 0.875 / 0.134 | 28.98 / 0.874 / 0.135 | -0.07 | 2.67 GB | 2.64 GB | 184.5 | 162.3 | 131.4 | **106.5** | 1.23× | 1.49 → **1.32** (-11.7%) |
| **2DGS (normal + dist. reg.)** | 28.75 / 0.871 / 0.138 | 28.73 / 0.871 / 0.138 | -0.02 | 2.76 GB | 2.73 GB | 191.8 | 169.7 | 151.0 | **130.1** | 1.16× | 1.49 → **1.30** (-12.7%) |

> Relative to `v0.1.3` under the identical streaming lossless PNG default `float32` protocol, `v0.1.4` speeds up all 10 configurations substantially (63 valid runs: `2.05 h → 1.48 h`, `-27.8%` / `1.39×`; all 70 runs: `2.35 h → 1.74 h`, `-26.1%`), including `default settings` (`115.2 → 81.3 s`, `-29.4%`), `antialiased` (`108.9 → 74.1 s`, `-32.0%`), `absgrad & antialiased` (`105.6 → 70.9 s`, `-32.8%`), `mcmc (3 mill)` (`187.7 → 127.6 s`, `-32.0%`), and `2DGS (no reg.)` (`131.4 → 106.5 s`, `-18.9%`). Validation render latency also decreases across every configuration (`4.7%–14.8%` on 3DGS and `11.7%–12.7%` on 2DGS). Per-scene speedups over `gsplat 1.6.0` span **3.90×–5.78×** for default 3DGS and **3.77×–4.57×** for 2DGS (no reg.).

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
