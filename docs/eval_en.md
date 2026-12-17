[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax main`** (commit `c5a4cca`, `SPLATAX_BACKEND=auto`, which selects the standalone Pallas Mosaic GPU backend on this GPU, fast default non-deterministic mode `deterministic=False`, and the default **warm** persistent JAX compilation cache at `~/.cache/splatax/jax`) and the comparison baseline **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) plus `v0.1.1` through `v0.1.6` are retained alongside for continuity.

- **Total pure training time (all 70 30k runs, 10×7, including native NaN-fixed `gsplat` `2dgs_reg`)**: `gsplat 1.6.0` **7.49 h (449.3 min)** vs. `splatax main` (warm default cache) **1.35 h (80.8 min)** → **5.56× overall speedup** (**7.2 min** / `-8.2%` less than `v0.1.6`'s 1.47 h / 87.9 min, and **5.9 min** / `-6.9%` less than the cold empty-cache run at `c5a4cca` of 1.45 h / 86.7 min). On the historical 63-run subset (excluding `2dgs_reg`), `splatax main` takes **1.20 h (71.8 min) vs. 6.52 h (391.0 min) → 5.44×** (`v0.1.6`: 1.30 h / `5.03×`; `c5a4cca` cold-start: 1.29 h / `5.06×`).
- **Quality, rendering & VRAM**: Across all 10 configurations, `splatax` **matches or exceeds `gsplat 1.6.0`'s PSNR on 6 of 10** (`2DGS (normal + dist. reg.)` reaches `28.69 dB`, **+0.66 dB**; `mcmc (3 mill)` reaches `29.93 dB / 0.895 SSIM`), **matches or exceeds its SSIM on all 10**, and lowers peak GPU memory by **6.3%–33.4%** on every configuration. Validation render latency drops further on 2DGS vs. `v0.1.6` (**`-7.8%` to `-9.1%`**, `0.87–0.88 ms/img`), and 7-scene `GaussianInferenceRenderer` fused inference averages **1,912–2,062 FPS**.

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax main-7k`** *(RTX 5090, PNG)* | 27.29 | 0.840 | 0.194 | **2.23** *(-37.0%)* | **0m13s *(13.0 s, 5.56×)*** | 2.03 | **0.68** |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | 0.879 | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax main-30k`** *(RTX 5090, PNG)* | 29.16 | 0.879 | 0.130 | **3.09** *(-33.0%)* | **1m03s *(62.7 s, 6.37×)*** | 2.76 | **0.81** *(8.06×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax main` (warm default cache) trains **6.37× faster** than `gsplat 1.6.0` at 30k (`1m03s` vs. `6m39s`) and **5.57× faster** at 7k (`13.0 s` vs. `72.4 s`), uses **33.0% less peak GPU memory** (`3.09 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **8.06× faster** (**0.81 ms/img** / 1,236 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,945 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.16 | **29.25** | 0.879 | 0.879 | 0.130 | **0.124** | 2,763,773 | 3,079,870 | **3.09** | 4.61 | **1.05** | 6.66 | **6.37×** |
| **absgrad** | 29.21 | **29.27** | **0.884** | 0.883 | 0.116 | **0.115** | 2,272,375 | 2,312,919 | **2.48** | 3.50 | **0.99** | 6.03 | **6.11×** |
| **antialiased** | 29.27 | **29.28** | 0.878 | 0.878 | 0.132 | **0.126** | 3,047,012 | 3,237,670 | **3.22** | 4.84 | **1.00** | 6.64 | **6.65×** |
| **mcmc (1 mill)** | **29.47** | 29.44 | **0.884** | 0.881 | 0.130 | 0.130 | 1,000,000 | 1,000,000 | **1.16** | 1.33 | **0.91** | 4.34 | **4.78×** |
| **mcmc (2 mill)** | **29.81** | 29.77 | **0.892** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **2.24** | 2.55 | **1.42** | 6.22 | **4.37×** |
| **mcmc (3 mill)** | **29.93** | 29.92 | **0.895** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **3.55** | 3.79 | **1.90** | 8.10 | **4.27×** |
| **absgrad & antialiased** | 29.25 | 29.25 | **0.885** | 0.884 | 0.117 | **0.115** | 2,469,938 | 2,396,249 | **2.62** | 3.62 | **0.98** | 6.08 | **6.18×** |
| **mcmc & antialiased** | **29.48** | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.16** | 1.34 | **0.91** | 4.36 | **4.80×** |

Across all 8 3DGS configurations, `splatax main` (warm default cache) trains **4.27×–6.65× faster** than `gsplat 1.6.0` on the same GPU (with `default`, `absgrad`, `antialiased`, and `absgrad & antialiased` all exceeding **6.1×**, and five 30k configurations finishing in **under 1 minute**) while cutting peak VRAM by **6.3%–33.4%**; it matches or exceeds PSNR on **5 of 8** (`mcmc (3 mill)` reaches **29.93 dB / 0.895 SSIM**) and matches or exceeds SSIM on **all 8**.

### Training Memory & Time (3DGS Default)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **2.97** | **1.71** | **1.29** | **3.53** | **1.64** | **1.15** | **3.32** | **2.23** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **4.85** | **1.71** | **1.56** | **5.01** | **1.98** | **1.68** | **4.82** | **3.09** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **12.7** | **11.9** | **11.2** | **16.4** | **15.7** | **10.8** | **12.5** | **13.0** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **76.8** | **45.2** | **50.0** | **88.8** | **74.7** | **44.5** | **59.1** | **62.7** |

### Reproduction Metrics (3DGS Default, Same RTX 5090, PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 24.04 | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | **24.05** | 29.65 | 27.20 | 26.27 | 28.96 | 29.09 | 25.81 | 27.29 |
| `gsplat 1.6.0-30k` | 25.61 | 32.24 | **29.14** | **27.73** | **31.49** | **31.65** | 26.86 | **29.25** |
| **`splatax-30k`** | **25.66** | **32.26** | 29.08 | 27.62 | 31.12 | 31.50 | **26.89** | 29.16 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | **0.928** | 0.887 | **0.838** | 0.910 | 0.903 | **0.737** | **0.841** |
| **`splatax-7k`** | 0.680 | 0.926 | **0.889** | 0.835 | **0.911** | **0.904** | 0.732 | 0.840 |
| `gsplat 1.6.0-30k` | 0.774 | **0.948** | 0.916 | 0.871 | **0.934** | 0.928 | **0.782** | 0.879 |
| **`splatax-30k`** | **0.775** | 0.947 | **0.917** | **0.872** | 0.932 | 0.928 | 0.781 | 0.879 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | **0.191** | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.318 | 0.152 | 0.192 | 0.124 | 0.118 | 0.206 | 0.251 | 0.194 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.174 | 0.118 | 0.143 | 0.074 | 0.088 | 0.159 | 0.154 | 0.130 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 2.91 | 1.23 | 0.96 | 3.29 | 1.55 | 0.99 | 3.30 | 2.03 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.87 | 1.38 | 1.17 | 4.34 | 1.73 | 1.38 | 4.49 | 2.76 |

> **Protocol & provenance**: Both libraries ran on the same idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `packed=False`, `cache_images=False`, `num_workers=4`, `seed=42`, and lossless `PIL.Image.BICUBIC` `images_{f}_png` (4× outdoor / 2× indoor), using `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, and `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` ran on PyTorch `2.15.0+cu132` with `fused-ssim==1.0.0` compiled locally for `sm_120` (720p SSIM reduced from `1.23 ms` to `0.226 ms`) and `torch.optim.Adam(..., fused=True)`. All 70 `splatax main` runs (8 3DGS + 2 2DGS configs) come from a single default `float32` full-suite run at commit `c5a4cca` (`shN_moment_dtype='float32'`, all optional opt-in speedups disabled) on the Pallas backend (`SPLATAX_BACKEND=auto`, fast default non-deterministic mode `deterministic=False`) with the pre-warmed default persistent JAX compilation cache (`~/.cache/splatax/jax`). A cold empty-cache control suite at the same commit (matching the `v0.1.6` start condition) finishes all 70 runs in `86.7 min` (63-run subset `77.3 min` / `5.06×`; `2dgs_noreg` `77.8 s`, `2dgs_reg` `80.8 s`); `v0.1.5` and earlier compiled every kernel in every run (pass `--no-compilation-cache` for that behavior). On top of `v0.1.6`, `c5a4cca` merges two phases of KDA-driven Pallas Mosaic GPU optimizations (64-register rolled shift-register OneSweep radix sort, 0-barrier trainer-tail Phase 0, single-wave streaming `32×112` `single_pass_fused_loss`, 2DGS fused SH3 `pack_aos` / inline AccuTile counting & activations / in-place projection-backward Adam / high-res surgical `forward_2dgs` Split-K, plus unified 256-thread 39-register Split-K inference rasterization and cached block-128 frustum culling). Metrics were cross-checked on CPU against `torchmetrics` (PSNR diff `< 6e-6 dB`, AlexNet LPIPS diff `< 1e-8`, SSIM diff `+0.002`).
>
> **Optional opt-in speedup presets**: The official baselines above keep default `float32` throughout. Measured earlier in the `v0.1.4` cycle on commit `391e692` under the same 7-scene 30k `default` protocol (the `main` default `float32` warm-cache baseline itself now reaches `62.7 s`), adding `--resolution-schedule 4000:4,10000:2 --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015` with `--shN-moment-dtype rmsprop_row` / `bfloat16_row` further lowers peak VRAM to **1.77–2.02 GB** (`-56%` to `-62%`); see [`docs/source_en/examples/colmap.rst`](source_en/examples/colmap.rst).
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
| **`splatax main-30k`** *(RTX 5090, PNG)* | 29.03 | **0.874** | 0.135 | **2.57** *(-25.3%)* | **1m07s *(66.9 s, 6.67×)*** | 2.14 | **0.87** |

### With Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 28.03* | 0.853* | 0.174* | 3.49* | 8m19s *(499.4 s)*\* | 1.92* | — |
| **`splatax main-30k`** *(RTX 5090, PNG)* | **28.69** | **0.871** | **0.139** | **2.72** *(-22.1%)* | **1m16s *(76.4 s, 6.54×)*** | 2.14 | **0.88** |

> \* As released, `gsplat 1.6.0`'s `simple_trainer_2dgs.py` with `--normal_loss --dist_loss` diverges on all 7 scenes (`5.70–11.41 dB`): the backward pass of its fused C++ depth-to-normal operator returns NaN where the unnormalized normal has zero length (next to empty pixels), and the trainer adds the normal term as `0.0 * term` before step 7,000, so the NaN reaches the parameters early. The `gsplat` values in this row and in the per-scene tables come from a native rebuild applying a 1-line C++ NaN fix in `gsplat/cuda/csrc/Rendering.cpp` (`sqrt(sum.clamp_min(1e-24))` instead of `sqrt(sum).clamp_min(1e-12)`, preserving identical forward values with zero extra passes), so the training times (mean `499.4 s`) are directly comparable.

### 2DGS No-Regularization Per-Scene Breakdown (Same RTX 5090)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **5.21** | **1.45** | **1.19** | **3.25** | **1.30** | **1.41** | **4.21** | **2.57** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **87.5** | **52.1** | **58.0** | **83.4** | **69.1** | **53.7** | **64.8** | **66.9** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | 31.48 | 26.74 | **29.04** |
| **`splatax-30k`** | **25.47** | 32.08 | **28.95** | 27.37 | 31.07 | **31.51** | **26.76** | 29.03 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| **`splatax-30k`** | **0.767** | 0.945 | **0.911** | **0.863** | **0.930** | **0.927** | **0.777** | **0.874** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | **0.172** | 0.122 | 0.153 | **0.081** | 0.093 | 0.161 | 0.164 | 0.135 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 4.51 | 1.00 | 0.73 | 3.01 | 0.87 | 0.98 | 3.84 | 2.14 |

### 2DGS Normal + Distortion Regularization Per-Scene Breakdown (Same RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.36 | 31.51 | 28.65 | 27.16 | 30.60 | 31.01 | 26.55 | 28.69 |
| **`splatax` SSIM ↑** | 0.765 | 0.942 | 0.909 | 0.860 | 0.926 | 0.924 | 0.770 | 0.871 |
| **`splatax` LPIPS ↓** | 0.173 | 0.127 | 0.155 | 0.083 | 0.096 | 0.166 | 0.171 | 0.139 |
| **`splatax` Time (s) ↓** | 96.9 | 59.9 | 66.4 | 91.8 | 81.0 | 66.6 | 72.2 | 76.4 |
| **`splatax` Render (ms/img) ↓** | 1.29 | 0.67 | 0.67 | 1.07 | 0.74 | 0.67 | 1.02 | 0.88 |
| **`splatax` Mem (GB) ↓** | 5.30 | 1.55 | 1.35 | 3.41 | 1.53 | 1.54 | 4.35 | 2.72 |
| **`splatax` #GS (M)** | 4.39 | 1.04 | 0.73 | 2.89 | 0.89 | 1.00 | 4.05 | 2.14 |
| `gsplat 1.6.0` PSNR\* | 25.06* | 30.43* | 27.78* | 27.05* | 29.68* | 29.94* | 26.27* | 28.03* |

---

## All 10 Configurations Per-Scene Summary (30k, Same RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | 32.24 | **29.14** | **27.73** | **31.49** | **31.65** | 26.86 | **29.25** |
| `default settings` | **`splatax`** | **25.66** | **32.26** | 29.08 | 27.62 | 31.12 | 31.50 | **26.89** | 29.16 |
| `absgrad` | `gsplat 1.6` | 25.70 | 31.81 | 29.12 | **27.83** | **31.56** | **31.74** | 27.09 | **29.27** |
| `absgrad` | **`splatax`** | **25.79** | **31.83** | **29.13** | 27.57 | 31.39 | 31.62 | **27.15** | 29.21 |
| `antialiased` | `gsplat 1.6` | 25.63 | 32.33 | **29.25** | **27.62** | 31.49 | 31.80 | **26.84** | **29.28** |
| `antialiased` | **`splatax`** | **25.69** | **32.45** | 29.20 | 27.54 | 31.49 | 31.80 | 26.75 | 29.27 |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | **32.74** | 29.50 | **27.31** | 31.69 | 32.33 | **26.96** | 29.44 |
| `mcmc (1 mill)` | **`splatax`** | **25.68** | 32.69 | **29.55** | 27.21 | **31.74** | **32.48** | 26.93 | **29.47** |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | 32.15 | 32.54 | **27.21** | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.89** | **33.21** | **29.74** | 27.63 | **32.24** | **32.77** | 27.20 | **29.81** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | **33.38** | 29.84 | **27.95** | 32.40 | 32.69 | **27.30** | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.00** | 33.35 | **29.92** | 27.84 | **32.42** | **32.72** | 27.28 | **29.93** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | 31.96 | 29.24 | **27.72** | 31.31 | **31.72** | 27.03 | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.86** | **31.98** | **29.28** | 27.19 | **31.72** | 31.56 | **27.15** | 29.25 |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | **32.89** | 29.59 | **27.21** | **31.82** | 32.35 | **26.82** | 29.46 |
| `mcmc & antialiased` | **`splatax`** | **25.66** | 32.83 | **29.61** | 27.10 | 31.75 | **32.62** | 26.77 | **29.48** |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | 31.48 | 26.74 | **29.04** |
| `2DGS (no reg.)` | **`splatax`** | **25.47** | 32.08 | **28.95** | 27.37 | 31.07 | **31.51** | **26.76** | 29.03 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 25.06* | 30.43* | 27.78* | 27.05* | 29.68* | 29.94* | 26.27* | 28.03* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.36** | **31.51** | **28.65** | **27.16** | **30.60** | **31.01** | **26.55** | **28.69** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 0.774 | **0.948** | 0.916 | 0.871 | **0.934** | 0.928 | **0.782** | 0.879 |
| `default settings` | **`splatax`** | **0.775** | 0.947 | **0.917** | **0.872** | 0.932 | 0.928 | 0.781 | 0.879 |
| `absgrad` | `gsplat 1.6` | 0.790 | **0.943** | 0.917 | 0.874 | 0.933 | 0.931 | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.798** | 0.935 | **0.918** | **0.876** | **0.935** | **0.933** | **0.797** | **0.884** |
| `antialiased` | `gsplat 1.6` | **0.774** | 0.944 | 0.916 | 0.868 | 0.933 | 0.928 | **0.782** | 0.878 |
| `antialiased` | **`splatax`** | 0.773 | **0.948** | **0.917** | **0.869** | **0.934** | 0.928 | 0.779 | 0.878 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | 0.855 | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.780** | **0.954** | **0.925** | **0.857** | **0.937** | **0.940** | **0.791** | **0.884** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | 0.870 | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.797** | 0.957 | **0.929** | **0.871** | **0.941** | **0.942** | **0.804** | **0.892** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.803** | **0.959** | **0.930** | **0.877** | **0.942** | **0.943** | **0.808** | **0.895** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | **0.949** | 0.917 | **0.873** | 0.934 | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.798** | 0.941 | **0.918** | 0.871 | **0.935** | **0.933** | **0.798** | **0.885** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | 0.853 | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.780** | 0.954 | **0.926** | **0.855** | **0.937** | **0.940** | **0.790** | **0.883** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.767** | 0.945 | **0.911** | **0.863** | **0.930** | **0.927** | **0.777** | **0.874** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.743* | 0.924* | 0.888* | 0.846* | 0.906* | 0.904* | 0.758* | 0.853* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.765** | **0.942** | **0.909** | **0.860** | **0.926** | **0.924** | **0.770** | **0.871** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.174 | 0.118 | 0.143 | 0.074 | 0.088 | 0.159 | 0.154 | 0.130 |
| `absgrad` | `gsplat 1.6` | **0.130** | **0.112** | 0.138 | **0.069** | 0.084 | **0.140** | **0.128** | **0.115** |
| `absgrad` | **`splatax`** | 0.133 | 0.119 | **0.137** | 0.071 | 0.084 | 0.144 | 0.129 | 0.116 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | **0.085** | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.182 | 0.118 | 0.142 | 0.080 | 0.086 | 0.159 | 0.155 | 0.132 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | **0.106** | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | 0.130 |
| `mcmc (1 mill)` | **`splatax`** | 0.188 | 0.107 | 0.130 | 0.105 | **0.086** | 0.133 | 0.166 | 0.130 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | 0.099 | 0.121 | **0.085** | 0.081 | **0.125** | **0.139** | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.156 | 0.099 | 0.121 | 0.087 | **0.080** | 0.127 | 0.140 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | **0.141** | **0.096** | 0.117 | **0.078** | 0.078 | **0.124** | **0.128** | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.142 | 0.097 | **0.116** | 0.079 | **0.077** | 0.125 | 0.130 | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | 0.136 | **0.072** | 0.083 | **0.139** | 0.129 | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.137 | 0.114 | 0.136 | 0.079 | 0.083 | 0.144 | **0.128** | 0.117 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | 0.129 | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.193 | 0.107 | 0.129 | 0.111 | **0.086** | 0.134 | 0.172 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | **0.172** | 0.122 | 0.153 | **0.081** | 0.093 | 0.161 | 0.164 | 0.135 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.205* | 0.176* | 0.199* | 0.099* | 0.131* | 0.212* | 0.196* | 0.174* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.173** | **0.127** | **0.155** | **0.083** | **0.096** | **0.166** | **0.171** | **0.139** |

### Peak Train Memory (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **4.85** | **1.71** | **1.56** | **5.01** | **1.98** | **1.68** | **4.82** | **3.09** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **4.83** | **1.24** | **1.34** | **3.04** | **1.78** | **1.56** | **3.55** | **2.48** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **5.79** | **1.72** | **1.48** | **4.91** | **1.93** | **1.77** | **4.93** | **3.22** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | 1.36 | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **1.13** | **1.12** | **1.20** | **1.14** | **1.14** | **1.25** | **1.14** | **1.16** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **2.04** | **2.51** | **2.49** | **2.04** | **2.05** | **2.54** | **2.01** | **2.24** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | **3.80** | 3.99 | 3.66 | 3.84 | **3.86** | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **3.28** | 4.29 | **3.31** | **3.21** | **3.28** | 4.22 | **3.28** | **3.55** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **4.91** | **1.29** | **1.30** | **3.42** | **1.80** | **1.72** | **3.93** | **2.62** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **1.16** | **1.12** | **1.11** | **1.08** | **1.14** | **1.36** | **1.15** | **1.16** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **5.21** | **1.45** | **1.19** | **3.25** | **1.30** | **1.41** | **4.21** | **2.57** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 6.73* | 1.91* | 1.65* | 4.25* | 1.89* | 2.10* | 5.89* | 3.49* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **5.30** | **1.55** | **1.35** | **3.41** | **1.53** | **1.54** | **4.35** | **2.72** |

### Pure Train Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **76.8** | **45.2** | **50.0** | **88.8** | **74.7** | **44.5** | **59.1** | **62.7** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **75.9** | **44.2** | **48.0** | **71.9** | **71.6** | **47.4** | **55.5** | **59.2** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **74.3** | **45.0** | **49.3** | **77.3** | **72.5** | **44.5** | **56.7** | **59.9** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **39.6** | **60.4** | **71.5** | **40.9** | **69.5** | **57.0** | **41.7** | **54.4** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **59.5** | **97.7** | **113.7** | **66.1** | **112.0** | **84.9** | **63.2** | **85.3** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **78.5** | **132.5** | **150.7** | **89.7** | **153.6** | **109.3** | **83.1** | **113.9** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **75.4** | **44.2** | **47.8** | **71.1** | **70.8** | **47.4** | **56.2** | **59.0** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **40.2** | **60.8** | **72.2** | **41.1** | **69.2** | **56.5** | **41.5** | **54.5** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **87.5** | **52.1** | **58.0** | **83.4** | **69.1** | **53.7** | **64.8** | **66.9** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 667.1* | 433.8* | 406.3* | 516.0* | 464.7* | 437.1* | 571.1* | 499.4* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **96.9** | **59.9** | **66.4** | **91.8** | **81.0** | **66.6** | **72.2** | **76.4** |

---

## Same-Protocol Version Progression (PNG: `v0.1.1` → `v0.1.2` → `v0.1.3` → `v0.1.4` → `v0.1.5` → `v0.1.6` → `main`)

| Config | `v0.1.6` PSNR / SSIM / LPIPS | `main` PSNR / SSIM / LPIPS | Δ PSNR | `v0.1.6` Mem | `main` Mem | `v0.1.1` Time (s) | `v0.1.2` Time (s) | `v0.1.3` Time (s) | `v0.1.4` Time (s) | `v0.1.5` Time (s) | `v0.1.6` Time (s)† | `main` Time (s)‡ | vs. `v0.1.6` | Eval Render `v0.1.6 → main` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.18 / 0.879 / 0.130 | 29.16 / 0.879 / 0.130 | -0.02 | 3.05 GB | 3.09 GB | 151.6 | 149.1 | 115.2 | 81.3 | 77.3 | 70.0 | **62.7** | 1.12× | 0.81 → **0.81** (+0.4%) |
| **absgrad** | 29.21 / 0.884 / 0.118 | 29.21 / 0.884 / 0.116 | 0.00 | 2.51 GB | 2.48 GB | 139.9 | 137.4 | 105.2 | 75.5 | 70.7 | 63.7 | **59.2** | 1.08× | 0.74 → **0.71** (-3.9%) |
| **antialiased** | 29.14 / 0.878 / 0.132 | 29.27 / 0.878 / 0.132 | +0.13 | 3.20 GB | 3.22 GB | 146.5 | 144.6 | 108.9 | 74.1 | 74.2 | 65.9 | **59.9** | 1.10× | 0.79 → **0.77** (-1.5%) |
| **mcmc (1 mill)** | 29.49 / 0.884 / 0.131 | 29.47 / 0.884 / 0.130 | -0.02 | 1.17 GB | 1.16 GB | 112.0 | 112.0 | 83.6 | 64.4 | 61.6 | 57.3 | **54.4** | 1.05× | 0.70 → **0.69** (-1.5%) |
| **mcmc (2 mill)** | 29.79 / 0.892 / 0.115 | 29.81 / 0.892 / 0.115 | +0.02 | 2.25 GB | 2.24 GB | 156.1 | 156.4 | 134.7 | 97.4 | 95.3 | 88.3 | **85.3** | 1.04× | 1.01 → **1.00** (-0.5%) |
| **mcmc (3 mill)** | 29.99 / 0.895 / 0.109 | 29.93 / 0.895 / 0.109 | -0.06 | 3.54 GB | 3.55 GB | 210.2 | 210.4 | 187.7 | 127.6 | 126.6 | 117.5 | **113.9** | 1.03× | 1.31 → **1.30** (-1.0%) |
| **absgrad & antialiased** | 29.36 / 0.886 / 0.116 | 29.25 / 0.885 / 0.117 | -0.11 | 2.62 GB | 2.62 GB | 139.3 | 139.3 | 105.6 | 70.9 | 71.6 | 63.6 | **59.0** | 1.08× | 0.72 → **0.72** (-0.8%) |
| **mcmc & antialiased** | 29.48 / 0.883 / 0.133 | 29.48 / 0.883 / 0.133 | 0.00 | 1.14 GB | 1.16 GB | 112.3 | 111.5 | 84.2 | 64.6 | 62.2 | 57.0 | **54.5** | 1.05× | 0.69 → **0.69** (-0.8%) |
| **2DGS (no reg.)** | 29.04 / 0.875 / 0.135 | 29.03 / 0.874 / 0.135 | -0.01 | 2.63 GB | 2.57 GB | 184.5 | 162.3 | 131.4 | 106.5 | 98.2 | 83.6 | **66.9** | 1.25× | 0.96 → **0.87** (-9.1%) |
| **2DGS (normal + dist. reg.)** | 28.61 / 0.871 / 0.139 | 28.69 / 0.871 / 0.139 | +0.08 | 2.80 GB | 2.72 GB | 191.8 | 169.7 | 151.0 | 130.1 | 110.8 | 86.9 | **76.4** | 1.14× | 0.95 → **0.88** (-7.8%) |

> † `v0.1.6` (`001de37`) enabled the persistent compilation cache starting empty; ‡ `main` (`c5a4cca`) uses the pre-warmed default persistent compilation cache (`~/.cache/splatax/jax`, reflecting default repeat-run behavior; the cold empty-cache control run at `c5a4cca` takes `86.7 min` across all 70 runs and `77.3 min` / `5.06×` across 63 runs, with `2dgs_noreg` `77.8 s` and `2dgs_reg` `80.8 s`); `v0.1.1`–`v0.1.5` compiled every kernel in every run. Relative to `v0.1.6`, `main` (warm default cache) lowers total pure training time across all 70 runs to **`1.35 h` (`80.8 min`, `5.56×` overall vs. `gsplat 1.6.0`'s `7.49 h`)** and across the 63-run subset (excluding `2dgs_reg`) to **`1.20 h` (`71.8 min`, `5.44×` vs. `gsplat 1.6.0`)**, led by `2DGS (no reg.)` (`83.6 → 66.9 s`, `-19.9%` / **1.25×**, **6.67×** vs. `gsplat`), `2DGS (normal + dist. reg.)` (`86.9 → 76.4 s`, `-12.1%` / **1.14×**, **6.54×** vs. native NaN-fixed `gsplat`), `default settings` (`70.0 → 62.7 s`, `-10.4%`, **6.37×**), and `antialiased` (`65.9 → 59.9 s`, **6.65×**). Validation render latency improves or holds steady on 9 of 10 configurations (2DGS drops `7.8%–9.1%` to `0.87–0.88 ms/img`). Per-scene speedups over `gsplat 1.6.0` span **4.47×–7.96×** for default 3DGS, **5.71×–8.20×** for 2DGS (no reg.), and **5.62×–7.91×** for 2DGS (normal + dist. reg.). Per-configuration PSNR moves by `-0.11` to `+0.13 dB` (within normal single-run variance).

---

## 7-Scene 3DGS Fused Inference (`GaussianInferenceRenderer`, Pallas vs. CuTe)

Measured across all validation cameras of all 7 Mip-NeRF 360 scenes using the `c5a4cca` `default` 30k checkpoints on the same RTX 5090 (balanced alternating `pallas, cute, cute, pallas` trials; 15-pass per-view median averaged over each scene's validation split):

| Config | Pallas (ms/frame) ↓ | Pallas FPS ↑ | CuTe (ms/frame) ↓ | CuTe FPS ↑ | Pallas vs. CuTe | Val PSNR (Pallas / CuTe) | Min Cross-Backend PSNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `none/ts16` | **0.523** | **1,912** | 0.616 | 1,622 | **1.18×** | 29.21 / 29.21 dB | 76.98 dB |
| `none/ts8` | **0.524** | **1,908** | 0.699 | 1,431 | **1.33×** | 29.21 / 29.21 dB | 76.98 dB |
| `32b/ts16` | **0.502** | **1,993** | 0.583 | 1,716 | **1.16×** | 29.19 / 29.19 dB | 77.03 dB |
| `32b/ts8` | **0.501** | **1,998** | 0.666 | 1,502 | **1.33×** | 29.19 / 29.19 dB | 77.03 dB |
| `16b/ts16` | **0.485** | **2,060** | 0.573 | 1,746 | **1.18×** | 28.59 / 28.59 dB | 77.40 dB |
| `16b/ts8` | **0.485** | **2,062** | 0.656 | 1,525 | **1.35×** | 28.59 / 28.59 dB | 77.40 dB |

> Per scene under `16b/ts16` / `16b/ts8`, Pallas reaches **`0.361 ms` (`2,770 FPS`)** on `bonsai` (1.38M GS @ `1559×1039`), **`0.408 ms` (`2,451 FPS`)** on `room`, **`0.559–0.565 ms` (`1,770–1,789 FPS`)** on `garden` (4.31M GS @ `1297×840`), and **`0.622 ms` (`1,608 FPS`)** on `bicycle` (4.92M GS @ `1236×822`, **`1.62×`** faster than CuTe's `1.009 ms` at `ts8`).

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
