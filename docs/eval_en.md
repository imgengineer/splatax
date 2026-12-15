[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax v0.1.6`** (`SPLATAX_BACKEND=auto`, which selects the standalone Pallas Mosaic GPU backend on this GPU, fast default non-deterministic mode `deterministic=False`, and the persistent JAX compilation cache that `eval_m360.py` enables by default since `v0.1.6`) and the comparison baseline **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) plus `v0.1.1` to `v0.1.5` (same PNG protocol, without a compilation cache) are retained alongside for continuity.

- **Total pure training time (63 comparable 30k runs, 9×7)**: `gsplat 1.6.0` **6.52 h (391.0 min)** vs. `splatax v0.1.6` **1.30 h (77.8 min)** → **5.03× overall speedup** (**8.3 min** / `-9.6%` less than `v0.1.5`'s 1.43 h, which compiled every kernel in every run; all 70 `splatax` runs finish in **1.47 h / 87.9 min**, **11.1 min** / `-11.2%` less than `v0.1.5`). The `2DGS (normal + dist. reg.)` runs are left out of the total because the `gsplat` re-runs for that row are not timed comparably (see the 2DGS section).
- **Quality, rendering & VRAM**: `splatax` **matches or exceeds `gsplat 1.6.0`'s PSNR on 6 of 9 comparable configurations** (up to **+0.11 dB** on `absgrad & antialiased`; `mcmc (3 mill)` reaches `29.99 dB / 0.895 SSIM`, and unregularized 2DGS ties at `29.04 dB`), **matches or exceeds its SSIM on all 9**, and lowers peak GPU memory by **6.7%–33.9%** on every configuration. Validation render latency drops across **all 10 configurations** vs. `v0.1.5` (`1.3%–11.0%` on 3DGS, `3.3%–3.4%` on 2DGS).

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.1.6-7k`** *(RTX 5090, PNG)* | 27.29 | 0.839 | 0.195 | **2.21** *(-37.5%)* | **0m18s *(17.8 s, 4.06×)*** | 2.06 | **0.69** |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | 0.879 | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.1.6-30k`** *(RTX 5090, PNG)* | 29.18 | 0.879 | 0.130 | **3.05** *(-33.9%)* | **1m10s *(70.0 s, 5.71×)*** | 2.80 | **0.81** *(8.10×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax v0.1.6` trains **5.71× faster** than `gsplat 1.6.0` at 30k (`1m10s` vs. `6m39s`), uses **33.9% less peak GPU memory** (`3.05 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **8.10× faster** (**0.81 ms/img** / 1,241 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,850 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.18 | **29.25** | 0.879 | 0.879 | 0.130 | **0.124** | 2,797,808 | 3,079,870 | **3.05** | 4.61 | **1.17** | 6.66 | **5.71×** |
| **absgrad** | 29.21 | **29.27** | **0.884** | 0.883 | 0.118 | **0.115** | 2,270,153 | 2,312,919 | **2.51** | 3.50 | **1.06** | 6.03 | **5.68×** |
| **antialiased** | 29.14 | **29.28** | 0.878 | 0.878 | 0.132 | **0.126** | 3,060,553 | 3,237,670 | **3.20** | 4.84 | **1.10** | 6.64 | **6.05×** |
| **mcmc (1 mill)** | **29.49** | 29.44 | **0.884** | 0.881 | 0.131 | **0.130** | 1,000,000 | 1,000,000 | **1.17** | 1.33 | **0.95** | 4.34 | **4.54×** |
| **mcmc (2 mill)** | **29.79** | 29.77 | **0.892** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **2.25** | 2.55 | **1.47** | 6.22 | **4.23×** |
| **mcmc (3 mill)** | **29.99** | 29.92 | **0.895** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **3.54** | 3.79 | **1.96** | 8.10 | **4.13×** |
| **absgrad & antialiased** | **29.36** | 29.25 | **0.886** | 0.884 | 0.116 | **0.115** | 2,475,966 | 2,396,249 | **2.62** | 3.62 | **1.06** | 6.08 | **5.73×** |
| **mcmc & antialiased** | **29.48** | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.14** | 1.34 | **0.95** | 4.36 | **4.59×** |

Across all 8 3DGS configurations, `splatax v0.1.6` trains **4.13×–6.05× faster** than `gsplat 1.6.0` on the same GPU (with `default`, `absgrad`, `antialiased`, and `absgrad & antialiased` all above **5.6×**) while cutting peak VRAM by **6.7%–33.9%**; it matches or exceeds PSNR on **5 of 8** (`absgrad & antialiased` reaches **29.36 dB** / **+0.11 dB**, and `mcmc (3 mill)` reaches **29.99 dB / 0.895 SSIM** / **+0.07 dB**) and matches or exceeds SSIM on **all 8**.

### Training Memory & Time (3DGS Default)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **3.04** | **1.50** | **1.21** | **3.45** | **1.63** | **1.20** | **3.47** | **2.21** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **4.84** | **1.67** | **1.48** | **4.81** | **1.94** | **1.68** | **4.92** | **3.05** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **25.3** | **13.5** | **12.2** | **24.1** | **18.5** | **11.7** | **19.6** | **17.8** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **95.4** | **48.6** | **52.6** | **98.1** | **79.4** | **47.6** | **68.2** | **70.0** |

### Reproduction Metrics (3DGS Default, Same RTX 5090, PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 24.04 | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | 24.04 | 29.42 | 27.21 | 26.28 | 29.06 | 29.20 | 25.82 | 27.29 |
| `gsplat 1.6.0-30k` | 25.61 | **32.24** | **29.14** | **27.73** | 31.49 | **31.65** | 26.86 | **29.25** |
| **`splatax-30k`** | **25.65** | 32.07 | 29.11 | 27.54 | **31.60** | 31.37 | **26.91** | 29.18 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | **0.928** | 0.887 | **0.838** | 0.910 | 0.903 | **0.737** | **0.841** |
| **`splatax-7k`** | 0.679 | 0.921 | **0.889** | 0.835 | **0.911** | **0.906** | 0.732 | 0.839 |
| `gsplat 1.6.0-30k` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | **0.928** | 0.782 | 0.879 |
| **`splatax-30k`** | 0.774 | 0.943 | **0.917** | **0.872** | **0.935** | 0.927 | **0.783** | 0.879 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | **0.191** | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.319 | 0.153 | 0.192 | 0.125 | 0.118 | 0.206 | 0.251 | 0.195 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | 0.142 | **0.071** | 0.085 | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.175 | 0.120 | 0.142 | 0.075 | 0.085 | 0.162 | 0.153 | 0.130 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 3.02 | 1.23 | 0.96 | 3.26 | 1.57 | 0.99 | 3.41 | 2.06 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.99 | 1.38 | 1.16 | 4.29 | 1.74 | 1.37 | 4.63 | 2.80 |

> **Protocol & provenance**: Both libraries ran on the same idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `packed=False`, `cache_images=False`, `num_workers=4`, `seed=42`, and lossless `PIL.Image.BICUBIC` `images_{f}_png` (4× outdoor / 2× indoor), using `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, and `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` ran on PyTorch `2.15.0+cu132` with `fused-ssim==1.0.0` compiled locally for `sm_120` (720p SSIM reduced from `1.23 ms` to `0.226 ms`) and `torch.optim.Adam(..., fused=True)`. All 70 `splatax v0.1.6` runs (8 3DGS + 2 2DGS configs) come from a single default `float32` full-suite run at commit `001de37` (`shN_moment_dtype='float32'`, all optional opt-in speedups disabled) on the Pallas backend (`SPLATAX_BACKEND=auto`, fast default non-deterministic mode `deterministic=False`) with the persistent JAX compilation cache that `eval_m360.py` enables by default since `v0.1.6`. The cache was empty at the start of the suite, so the first run of each compiled shape includes its compilation, whereas `v0.1.5` and earlier compiled every kernel in every run (pass `--no-compilation-cache` for that behavior). On top of `v0.1.5`, `v0.1.6` merges the Blackwell G4 kernel work (compaction thresholds lowered to 131,072 so that 128k–524k buckets stay in a single CUDA graph, a deterministic single-CTA loss reduction, a 3DGS forward register diet, and a split tile emitter, persistent radix sort, and LPT scheduling for 3DGS and Eval3D), replaces three 3DGS radii reads with per-warp visibility words, makes the 2DGS training projection write only visible surfels, passes the 2DGS depth channel to the rasterizer separately, uses 256-row 2DGS Split-K segments, and restores the `v0.1.5` 2DGS rasterizer optimizations that the `g4` merge had dropped. Metrics were cross-checked on CPU against `torchmetrics` (PSNR diff `< 6e-6 dB`, AlexNet LPIPS diff `< 1e-8`, SSIM diff `+0.002`).
>
> **Optional opt-in speedup presets**: The official baselines above keep default `float32` throughout. Measured earlier in the `v0.1.4` cycle on commit `391e692` under the same 7-scene 30k `default` protocol (the `v0.1.6` default `float32` baseline itself now reaches `70.0 s` with the compilation cache), adding `--resolution-schedule 4000:4,10000:2 --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015` with `--shN-moment-dtype rmsprop_row` / `bfloat16_row` further lowers peak VRAM to **1.77–2.02 GB** (`-56%` to `-62%`); see [`docs/source_en/examples/colmap.rst`](source_en/examples/colmap.rst).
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
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | 29.04 | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* | 1.85 | — |
| **`splatax v0.1.6-30k`** *(RTX 5090, PNG)* | 29.04 | **0.875** | 0.135 | **2.63** *(-23.7%)* | **1m24s *(83.6 s, 5.34×)*** | 2.13 | **0.96** |

### With Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 28.09* | 0.853* | 0.174* | 3.47* | — | 1.92* | — |
| **`splatax v0.1.6-30k`** *(RTX 5090, PNG)* | **28.61** | **0.871** | **0.139** | **2.80** | 1m27s *(86.9 s)* | 2.16 | **0.95** |

> \* As released, `gsplat 1.6.0`'s `simple_trainer_2dgs.py` with `--normal_loss --dist_loss` diverges on all 7 scenes (`5.70–11.41 dB`): the backward pass of its fused C++ depth-to-normal operator returns NaN where the unnormalized normal has zero length (next to empty pixels), and the trainer adds the normal term as `0.0 * term` before step 7,000, so the NaN reaches the parameters early. The `gsplat` values in this row and in the per-scene tables come from re-runs in which the trainer uses `gsplat`'s own Python `depth_to_normal` (the same math with NaN-safe normalization and a bitwise-equal forward pass). That adds a second depth-normal pass, so no `gsplat` time is given.

### 2DGS No-Regularization Per-Scene Breakdown (Same RTX 5090)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **5.27** | **1.49** | **1.27** | **3.36** | **1.37** | **1.29** | **4.33** | **2.63** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **120.7** | **62.6** | **64.9** | **103.2** | **77.7** | **64.7** | **91.3** | **83.6** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | 31.48 | 26.74 | 29.04 |
| **`splatax-30k`** | **25.49** | 32.05 | 28.91 | 27.33 | 31.24 | 31.48 | **26.82** | 29.04 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| **`splatax-30k`** | **0.768** | **0.946** | **0.911** | **0.863** | **0.930** | **0.927** | **0.779** | **0.875** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | **0.171** | 0.121 | 0.153 | **0.081** | 0.093 | 0.161 | 0.161 | 0.135 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 4.53 | 1.01 | 0.72 | 2.95 | 0.86 | 0.98 | 3.86 | 2.13 |

### 2DGS Normal + Distortion Regularization Per-Scene Breakdown (Same RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.33 | 31.50 | 28.36 | 27.22 | 30.48 | 30.87 | 26.54 | 28.61 |
| **`splatax` SSIM ↑** | 0.764 | 0.943 | 0.908 | 0.860 | 0.926 | 0.924 | 0.770 | 0.871 |
| **`splatax` LPIPS ↓** | 0.174 | 0.126 | 0.156 | 0.083 | 0.096 | 0.165 | 0.171 | 0.139 |
| **`splatax` Time (s) ↓** | 118.1 | 67.8 | 71.8 | 104.2 | 87.2 | 71.1 | 88.1 | 86.9 |
| **`splatax` Render (ms/img) ↓** | 1.42 | 0.78 | 0.70 | 1.15 | 0.81 | 0.72 | 1.07 | 0.95 |
| **`splatax` Mem (GB) ↓** | 5.48 | 1.71 | 1.36 | 3.62 | 1.48 | 1.54 | 4.44 | 2.80 |
| **`splatax` #GS (M)** | 4.66 | 1.05 | 0.74 | 2.93 | 0.89 | 0.96 | 3.90 | 2.16 |
| `gsplat 1.6.0` PSNR\* | 25.10* | 30.52* | 27.79* | 27.06* | 29.78* | 30.16* | 26.22* | 28.09* |

---

## All 10 Configurations Per-Scene Summary (30k, Same RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | **32.24** | **29.14** | **27.73** | 31.49 | **31.65** | 26.86 | **29.25** |
| `default settings` | **`splatax`** | **25.65** | 32.07 | 29.11 | 27.54 | **31.60** | 31.37 | **26.91** | 29.18 |
| `absgrad` | `gsplat 1.6` | 25.70 | **31.81** | 29.12 | **27.83** | 31.56 | **31.74** | 27.09 | **29.27** |
| `absgrad` | **`splatax`** | **25.83** | 31.53 | **29.25** | 27.54 | **31.75** | 31.39 | **27.21** | 29.21 |
| `antialiased` | `gsplat 1.6` | 25.63 | **32.33** | 29.25 | **27.62** | **31.49** | **31.80** | **26.84** | **29.28** |
| `antialiased` | **`splatax`** | **25.68** | 31.84 | **29.28** | 27.52 | 31.26 | 31.66 | 26.76 | 29.14 |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | **32.74** | 29.50 | **27.31** | 31.69 | 32.33 | 26.96 | 29.44 |
| `mcmc (1 mill)` | **`splatax`** | **25.65** | 32.69 | **29.54** | 27.19 | **31.79** | **32.57** | **26.97** | **29.49** |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | **32.15** | 32.54 | **27.21** | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.93** | **33.18** | **29.81** | 27.59 | 32.14 | **32.69** | 27.16 | **29.79** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | 33.38 | 29.84 | **27.95** | 32.40 | 32.69 | 27.30 | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.05** | 33.38 | **29.89** | 27.88 | **32.55** | **32.84** | **27.33** | **29.99** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | 31.96 | 29.24 | **27.72** | 31.31 | 31.72 | 27.03 | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.92** | **32.30** | **29.30** | 27.26 | **31.80** | **31.82** | **27.14** | **29.36** |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | 32.89 | 29.59 | **27.21** | **31.82** | 32.35 | **26.82** | 29.46 |
| `mcmc & antialiased` | **`splatax`** | **25.64** | **32.91** | **29.62** | 27.07 | 31.78 | **32.59** | 26.74 | **29.48** |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | 31.48 | 26.74 | 29.04 |
| `2DGS (no reg.)` | **`splatax`** | **25.49** | 32.05 | 28.91 | 27.33 | 31.24 | 31.48 | **26.82** | 29.04 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 25.10* | 30.52* | 27.79* | 27.06* | 29.78* | 30.16* | 26.22* | 28.09* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.33** | **31.50** | **28.36** | **27.22** | **30.48** | **30.87** | **26.54** | **28.61** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | **0.928** | 0.782 | 0.879 |
| `default settings` | **`splatax`** | 0.774 | 0.943 | **0.917** | **0.872** | **0.935** | 0.927 | **0.783** | 0.879 |
| `absgrad` | `gsplat 1.6` | 0.790 | **0.943** | 0.917 | 0.874 | 0.933 | 0.931 | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.797** | 0.935 | **0.918** | **0.876** | **0.935** | **0.932** | **0.797** | **0.884** |
| `antialiased` | `gsplat 1.6` | **0.774** | 0.944 | 0.916 | 0.868 | 0.933 | 0.928 | **0.782** | 0.878 |
| `antialiased` | **`splatax`** | 0.773 | 0.944 | **0.917** | **0.869** | **0.934** | 0.928 | 0.781 | 0.878 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | 0.855 | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.780** | **0.954** | **0.925** | **0.857** | **0.937** | **0.940** | **0.792** | **0.884** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | 0.870 | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.797** | 0.957 | **0.929** | **0.871** | **0.941** | **0.942** | **0.804** | **0.892** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.804** | **0.959** | **0.930** | **0.877** | **0.942** | **0.943** | **0.810** | **0.895** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | **0.949** | 0.917 | **0.873** | 0.934 | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.799** | 0.948 | **0.919** | 0.872 | **0.935** | **0.934** | **0.797** | **0.886** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | 0.853 | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.780** | 0.954 | **0.926** | **0.855** | **0.937** | **0.940** | 0.789 | **0.883** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.768** | **0.946** | **0.911** | **0.863** | **0.930** | **0.927** | **0.779** | **0.875** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.744* | 0.924* | 0.888* | 0.846* | 0.906* | 0.904* | 0.757* | 0.853* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.764** | **0.943** | **0.908** | **0.860** | **0.926** | **0.924** | **0.770** | **0.871** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | 0.142 | **0.071** | 0.085 | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.175 | 0.120 | 0.142 | 0.075 | 0.085 | 0.162 | 0.153 | 0.130 |
| `absgrad` | `gsplat 1.6` | **0.130** | **0.112** | 0.138 | **0.069** | 0.084 | **0.140** | 0.128 | **0.115** |
| `absgrad` | **`splatax`** | 0.133 | 0.130 | **0.137** | 0.071 | **0.083** | 0.146 | 0.128 | 0.118 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | **0.085** | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.181 | 0.120 | 0.142 | 0.080 | 0.086 | 0.160 | 0.155 | 0.132 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | **0.106** | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | **0.130** |
| `mcmc (1 mill)` | **`splatax`** | 0.188 | 0.107 | 0.130 | 0.105 | **0.085** | 0.133 | 0.166 | 0.131 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | 0.099 | 0.121 | **0.085** | 0.081 | **0.125** | 0.139 | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.155 | 0.099 | **0.120** | 0.087 | **0.080** | 0.127 | 0.139 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | **0.141** | **0.096** | 0.117 | **0.078** | 0.078 | 0.124 | 0.128 | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.142 | 0.097 | **0.116** | 0.079 | **0.077** | 0.124 | **0.127** | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | 0.136 | **0.072** | 0.083 | **0.139** | 0.129 | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.136 | 0.112 | **0.135** | 0.078 | 0.083 | 0.143 | **0.128** | 0.116 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | **0.129** | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.193 | 0.107 | 0.130 | 0.111 | **0.086** | 0.134 | 0.171 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | **0.171** | 0.121 | 0.153 | **0.081** | 0.093 | 0.161 | 0.161 | 0.135 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.205* | 0.176* | 0.199* | 0.100* | 0.132* | 0.210* | 0.196* | 0.174* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.174** | **0.126** | **0.156** | **0.083** | **0.096** | **0.165** | **0.171** | **0.139** |

### Peak Train Memory (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **4.84** | **1.67** | **1.48** | **4.81** | **1.94** | **1.68** | **4.92** | **3.05** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **4.87** | **1.29** | **1.34** | **3.03** | **1.74** | **1.74** | **3.57** | **2.51** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **5.81** | **1.74** | **1.50** | **4.88** | **1.88** | **1.70** | **4.88** | **3.20** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | **1.36** | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **1.15** | **1.12** | **1.09** | **1.16** | **1.14** | 1.39 | **1.14** | **1.17** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **2.09** | **2.52** | **2.51** | **2.03** | **2.03** | **2.53** | **2.03** | **2.25** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | **3.80** | 3.99 | 3.66 | 3.84 | **3.86** | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **3.28** | 4.24 | **3.24** | **3.18** | **3.32** | 4.23 | **3.27** | **3.54** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **4.88** | **1.28** | **1.30** | **3.44** | **1.74** | **1.70** | **3.97** | **2.62** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **1.15** | **1.12** | **1.11** | **1.08** | **1.14** | **1.26** | **1.08** | **1.14** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **5.27** | **1.49** | **1.27** | **3.36** | **1.37** | **1.29** | **4.33** | **2.63** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 6.59* | 1.92* | 1.65* | 4.25* | 1.87* | 2.12* | 5.90* | 3.47* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **5.48** | **1.71** | **1.36** | **3.62** | **1.48** | **1.54** | **4.44** | **2.80** |

### Pure Train Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **95.4** | **48.6** | **52.6** | **98.1** | **79.4** | **47.6** | **68.2** | **70.0** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **84.8** | **46.1** | **49.3** | **78.2** | **74.7** | **50.5** | **62.5** | **63.7** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **85.5** | **48.6** | **51.5** | **86.0** | **76.3** | **47.7** | **65.7** | **65.9** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **44.9** | **62.9** | **74.9** | **43.3** | **71.8** | **59.2** | **44.1** | **57.3** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **65.2** | **101.2** | **116.2** | **68.8** | **114.3** | **87.1** | **65.6** | **88.3** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **85.7** | **136.0** | **153.2** | **92.9** | **156.8** | **112.4** | **85.8** | **117.5** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **83.8** | **46.3** | **49.0** | **78.0** | **73.3** | **50.6** | **64.2** | **63.6** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **42.6** | **63.3** | **74.5** | **43.4** | **72.4** | **58.6** | **43.9** | **57.0** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **120.7** | **62.6** | **64.9** | **103.2** | **77.7** | **64.7** | **91.3** | **83.6** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | — | — | — | — | — | — | — | — |
| `2DGS (normal + dist. reg.)` | **`splatax`** | 118.1 | 67.8 | 71.8 | 104.2 | 87.2 | 71.1 | 88.1 | 86.9 |

---

## Same-Protocol Version Progression (PNG: `v0.1.1` → `v0.1.2` → `v0.1.3` → `v0.1.4` → `v0.1.5` → `v0.1.6`)

| Config | `v0.1.5` PSNR / SSIM / LPIPS | `v0.1.6` PSNR / SSIM / LPIPS | Δ PSNR | `v0.1.5` Mem | `v0.1.6` Mem | `v0.1.1` Time (s) | `v0.1.2` Time (s) | `v0.1.3` Time (s) | `v0.1.4` Time (s) | `v0.1.5` Time (s) | `v0.1.6` Time (s)† | vs. `v0.1.5` | Eval Render `v0.1.5 → v0.1.6` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.16 / 0.878 / 0.130 | 29.18 / 0.879 / 0.130 | +0.02 | 3.11 GB | 3.05 GB | 151.6 | 149.1 | 115.2 | 81.3 | 77.3 | **70.0** | 1.11× | 0.90 → **0.81** (-10.4%) |
| **absgrad** | 29.15 / 0.884 / 0.117 | 29.21 / 0.884 / 0.118 | +0.06 | 2.44 GB | 2.51 GB | 139.9 | 137.4 | 105.2 | 75.5 | 70.7 | **63.7** | 1.11× | 0.80 → **0.74** (-6.5%) |
| **antialiased** | 29.22 / 0.878 / 0.132 | 29.14 / 0.878 / 0.132 | -0.08 | 3.19 GB | 3.20 GB | 146.5 | 144.6 | 108.9 | 74.1 | 74.2 | **65.9** | 1.13× | 0.88 → **0.79** (-10.2%) |
| **mcmc (1 mill)** | 29.47 / 0.884 / 0.130 | 29.49 / 0.884 / 0.131 | +0.02 | 1.23 GB | 1.17 GB | 112.0 | 112.0 | 83.6 | 64.4 | 61.6 | **57.3** | 1.07× | 0.71 → **0.70** (-1.3%) |
| **mcmc (2 mill)** | 29.82 / 0.892 / 0.115 | 29.79 / 0.892 / 0.115 | -0.03 | 2.31 GB | 2.25 GB | 156.1 | 156.4 | 134.7 | 97.4 | 95.3 | **88.3** | 1.08× | 1.06 → **1.01** (-5.3%) |
| **mcmc (3 mill)** | 29.96 / 0.895 / 0.109 | 29.99 / 0.895 / 0.109 | +0.03 | 3.68 GB | 3.54 GB | 210.2 | 210.4 | 187.7 | 127.6 | 126.6 | **117.5** | 1.08× | 1.42 → **1.31** (-7.6%) |
| **absgrad & antialiased** | 29.27 / 0.886 / 0.116 | 29.36 / 0.886 / 0.116 | +0.09 | 2.71 GB | 2.62 GB | 139.3 | 139.3 | 105.6 | 70.9 | 71.6 | **63.6** | 1.13× | 0.81 → **0.72** (-11.0%) |
| **mcmc & antialiased** | 29.46 / 0.883 / 0.133 | 29.48 / 0.883 / 0.133 | +0.02 | 1.25 GB | 1.14 GB | 112.3 | 111.5 | 84.2 | 64.6 | 62.2 | **57.0** | 1.09× | 0.73 → **0.69** (-5.4%) |
| **2DGS (no reg.)** | 29.02 / 0.875 / 0.135 | 29.04 / 0.875 / 0.135 | +0.02 | 2.64 GB | 2.63 GB | 184.5 | 162.3 | 131.4 | 106.5 | 98.2 | **83.6** | 1.18× | 0.99 → **0.96** (-3.3%) |
| **2DGS (normal + dist. reg.)** | 28.71 / 0.871 / 0.138 | 28.61 / 0.871 / 0.139 | -0.10 | 2.77 GB | 2.80 GB | 191.8 | 169.7 | 151.0 | 130.1 | 110.8 | **86.9** | 1.27× | 0.98 → **0.95** (-3.4%) |

> † `v0.1.6` times use the persistent compilation cache (empty at the start of the suite), while `v0.1.1`–`v0.1.5` compiled every kernel in every run, so part of the reduction comes from compilation. Relative to `v0.1.5` under the same streaming lossless PNG default `float32` protocol, `v0.1.6` lowers the total pure training time of the 63 comparable runs to **`1.30 h` (`77.8 min`, `5.03×` overall vs. `gsplat 1.6.0`)** and of all 70 runs to **`1.47 h` (`87.9 min`, `-11.1 min`)**, led by `2DGS (normal + dist. reg.)` (`110.8 → 86.9 s`, `-21.5%` / **1.27×**), `2DGS (no reg.)` (`98.2 → 83.6 s`, `-14.9%`, **5.34×** vs. `gsplat 1.6.0`), `antialiased` (`74.2 → 65.9 s`, **6.05×**), and `default settings` (`77.3 → 70.0 s`, **5.71×**). Validation render latency drops across all 10 configurations (`1.3%–11.0%` on 3DGS, `3.3%–3.4%` on 2DGS). Per-scene speedups over `gsplat 1.6.0` span **4.21×–6.89×** for default 3DGS and **4.69×–5.82×** for 2DGS (no reg.). PSNR changes by `-0.10` to `+0.09 dB` per configuration (single runs). The `2DGS (normal + dist. reg.)` mean moves by `-0.10 dB`, mostly from `counter` (`-0.31 dB`; a second `v0.1.6` run gives `28.66 dB`, as in `v0.1.5`) and `kitchen` (`-0.30 dB`; two `v0.1.6` runs give `30.48 dB`, two `v0.1.5` runs `30.79` and `30.63 dB`).

---

## Reproducing These Results

All tables above can be reproduced with [`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py). Since `v0.1.6` the script keeps compiled kernels in a persistent JAX cache (`$XDG_CACHE_HOME/splatax/jax` or `~/.cache/splatax/jax`); pass `--no-compilation-cache` to compile every kernel in every run, as earlier versions did:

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
