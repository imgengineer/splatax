[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax v0.1.7`** (`SPLATAX_BACKEND=auto`, which selects the standalone Pallas Mosaic GPU backend on this GPU, fast default non-deterministic mode `deterministic=False`, and the default **warm** persistent JAX compilation cache at `~/.cache/splatax/jax`) and the comparison baseline **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) plus `v0.1.1` through `v0.1.6` are retained alongside for continuity.

- **Total pure training time (all 70 30k runs, 10×7, including native NaN-fixed `gsplat` `2dgs_reg`)**: `gsplat 1.6.0` **7.49 h (449.3 min)** vs. `splatax v0.1.7` (warm default cache) **1.35 h (80.8 min)** → **5.56× overall speedup** (**7.2 min** / `-8.2%` less than `v0.1.6`'s 1.47 h / 87.9 min). On the historical 63-run subset (excluding `2dgs_reg`), `splatax v0.1.7` takes **1.20 h (71.9 min) vs. 6.52 h (391.0 min) → 5.44×** (`v0.1.6`: 1.30 h / `5.03×`).
- **Quality, rendering & VRAM**: Across all 10 configurations, `splatax` **exceeds `gsplat 1.6.0`'s PSNR on 6 of 10** (`2DGS (normal + dist. reg.)` reaches `28.72 dB`, **+0.69 dB**; `mcmc (3 mill)` reaches `29.97 dB / 0.895 SSIM`), **matches or exceeds its SSIM on 9 of 10**, and lowers peak GPU memory by **6.4%–34.1%** on every configuration. Validation render latency drops further on 2DGS vs. `v0.1.6` (**`-8.2%`**, `0.87–0.88 ms/img`), and all 6 configurations of 7-scene `GaussianInferenceRenderer` fused inference exceed **2,000 FPS** (**2,000–2,168 FPS** mean, **1.23×–1.42×** faster than CuTe).

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.1.7-7k`** *(RTX 5090, PNG)* | 27.31 | 0.839 | 0.195 | **2.17** *(-38.7%)* | **0m13s *(13.1 s, 5.55×)*** | 2.05 | **0.69** |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.1.7-30k`** *(RTX 5090, PNG)* | 29.17 | 0.878 | 0.131 | **3.05** *(-33.9%)* | **1m02s *(62.4 s, 6.40×)*** | 2.77 | **0.81** *(8.02×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax v0.1.7` (warm default cache) trains **6.40× faster** than `gsplat 1.6.0` at 30k (`1m02s` vs. `6m39s`) and **5.55× faster** at 7k (`13.1 s` vs. `72.4 s`), uses **33.9% less peak GPU memory** (`3.05 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **8.02× faster** (**0.81 ms/img** / 1,229 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,903 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.17 | **29.25** | 0.878 | **0.879** | 0.131 | **0.124** | 2,773,246 | 3,079,870 | **3.05** | 4.61 | **1.04** | 6.66 | **6.40×** |
| **absgrad** | 29.26 | **29.27** | **0.886** | 0.883 | 0.116 | **0.115** | 2,277,066 | 2,312,919 | **2.51** | 3.50 | **0.99** | 6.03 | **6.11×** |
| **antialiased** | 29.15 | **29.28** | 0.878 | 0.878 | 0.133 | **0.126** | 3,048,553 | 3,237,670 | **3.18** | 4.84 | **1.00** | 6.64 | **6.67×** |
| **mcmc (1 mill)** | **29.46** | 29.44 | **0.883** | 0.881 | 0.130 | 0.130 | 1,000,000 | 1,000,000 | **1.17** | 1.33 | **0.90** | 4.34 | **4.83×** |
| **mcmc (2 mill)** | **29.82** | 29.77 | **0.892** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **2.23** | 2.55 | **1.42** | 6.22 | **4.38×** |
| **mcmc (3 mill)** | **29.97** | 29.92 | **0.895** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **3.55** | 3.79 | **1.92** | 8.10 | **4.21×** |
| **absgrad & antialiased** | **29.34** | 29.25 | **0.885** | 0.884 | 0.117 | **0.115** | 2,464,607 | 2,396,249 | **2.61** | 3.62 | **0.98** | 6.08 | **6.18×** |
| **mcmc & antialiased** | **29.48** | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.15** | 1.34 | **0.91** | 4.36 | **4.79×** |

Across all 8 3DGS configurations, `splatax v0.1.7` (warm default cache) trains **4.21×–6.67× faster** than `gsplat 1.6.0` on the same GPU (with `default`, `absgrad`, `antialiased`, and `absgrad & antialiased` all exceeding **6.1×**, and five 30k configurations finishing in **under 1 minute**) while cutting peak VRAM by **6.4%–34.1%**; it exceeds PSNR on **5 of 8** (`mcmc (3 mill)` reaches **29.97 dB / 0.895 SSIM**; `absgrad & antialiased` reaches **29.34 dB**) and matches or exceeds SSIM on **7 of 8**.

### Training Memory & Time (3DGS Default)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **2.92** | **1.45** | **1.26** | **3.43** | **1.51** | **1.20** | **3.43** | **2.17** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **4.91** | **1.76** | **1.48** | **4.77** | **1.90** | **1.66** | **4.84** | **3.05** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **12.8** | **11.5** | **11.3** | **16.5** | **15.6** | **10.9** | **12.7** | **13.1** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **76.4** | **45.3** | **49.9** | **87.3** | **74.5** | **44.5** | **59.0** | **62.4** |

### Reproduction Metrics (3DGS Default, Same RTX 5090, PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **24.04** | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | 24.03 | 29.51 | 27.21 | 26.31 | 29.07 | 29.20 | 25.82 | 27.31 |
| `gsplat 1.6.0-30k` | 25.61 | **32.24** | **29.14** | **27.73** | 31.49 | **31.65** | **26.86** | **29.25** |
| **`splatax-30k`** | **25.64** | 32.11 | 29.13 | 27.60 | **31.55** | 31.37 | 26.83 | 29.17 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | **0.928** | 0.887 | **0.838** | 0.910 | 0.903 | **0.737** | **0.841** |
| **`splatax-7k`** | 0.679 | 0.920 | **0.889** | 0.835 | **0.912** | **0.905** | 0.732 | 0.839 |
| `gsplat 1.6.0-30k` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | **0.928** | **0.782** | **0.879** |
| **`splatax-30k`** | 0.774 | 0.943 | **0.917** | **0.872** | **0.935** | 0.927 | 0.781 | 0.878 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | **0.191** | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.320 | 0.154 | 0.192 | 0.125 | 0.118 | 0.207 | 0.250 | 0.195 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | **0.142** | **0.071** | 0.085 | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.175 | 0.121 | 0.143 | 0.075 | 0.085 | 0.162 | 0.154 | 0.131 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 2.96 | 1.23 | 0.95 | 3.28 | 1.56 | 0.98 | 3.36 | 2.05 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.96 | 1.38 | 1.16 | 4.31 | 1.73 | 1.36 | 4.51 | 2.77 |

> **Protocol & provenance**: Both libraries ran on the same idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `packed=False`, `cache_images=False`, `num_workers=4`, `seed=42`, and lossless `PIL.Image.BICUBIC` `images_{f}_png` (4× outdoor / 2× indoor), using `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, and `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` ran on PyTorch `2.15.0+cu132` with `fused-ssim==1.0.0` compiled locally for `sm_120` (720p SSIM reduced from `1.23 ms` to `0.226 ms`) and `torch.optim.Adam(..., fused=True)`. All 70 `splatax v0.1.7` runs (8 3DGS + 2 2DGS configs) come from a single default `float32` full-suite run (`shN_moment_dtype='float32'`, all optional opt-in speedups disabled) on the Pallas backend (`SPLATAX_BACKEND=auto`, fast default non-deterministic mode `deterministic=False`) with the pre-warmed default persistent JAX compilation cache (`~/.cache/splatax/jax`); `v0.1.5` and earlier compiled every kernel in every run (pass `--no-compilation-cache` for that behavior). On top of `v0.1.6`, `v0.1.7` merges three phases of KDA-driven Pallas Mosaic GPU optimizations (64-register rolled shift-register OneSweep radix sort, 0-barrier trainer-tail Phase 0, single-wave streaming `32×112` `single_pass_fused_loss`, 3DGS surgical outlier forward Split-K and pre-scaled AoS conics, 2DGS fused SH3 `pack_aos` / inline AccuTile counting & activations / inline `3×3` coalesced tile emit / in-place projection-backward Adam / high-res surgical `forward_2dgs` Split-K, MCMC noise-injection tuning, plus unified 256-thread 40-register Split-K pre-scaled Horner inference rasterization and cached block-128 frustum culling). Metrics were cross-checked on CPU against `torchmetrics` (PSNR diff `< 6e-6 dB`, AlexNet LPIPS diff `< 1e-8`, SSIM diff `+0.002`). The SSIM values on this page were measured with the SSIM of `v0.1.7`, which pads each image with zeros, as the SSIM term of the 3DGS training loss does. After `v0.1.7`, `splatax.metrics.ssim` computes SSIM as `torchmetrics` `StructuralSimilarityIndexMeasure(data_range=1.0)` does: an `11×11` Gaussian window with `σ = 1.5`, images padded by reflection, local variances clamped at zero, and the mean over all pixels. `gsplat` reports this SSIM, so the change makes the SSIM of the two libraries directly comparable. On these validation views the zero-padded SSIM reads `0.0004`–`0.004` higher, about as large as most SSIM differences between `splatax` and `gsplat`. The SSIM term of the training loss is unchanged.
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
| **`splatax v0.1.7-30k`** *(RTX 5090, PNG)* | 29.02 | **0.874** | 0.135 | **2.56** *(-25.7%)* | **1m07s *(66.6 s, 6.70×)*** | 2.13 | **0.88** |

### With Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 28.03* | 0.853* | 0.174* | 3.49* | 8m19s *(499.4 s)*\* | 1.92* | — |
| **`splatax v0.1.7-30k`** *(RTX 5090, PNG)* | **28.72** | **0.871** | **0.139** | **2.75** *(-21.2%)* | **1m16s *(76.1 s, 6.56×)*** | 2.17 | **0.87** |

> \* As released, `gsplat 1.6.0`'s `simple_trainer_2dgs.py` with `--normal_loss --dist_loss` diverges on all 7 scenes (`5.70–11.41 dB`): the backward pass of its fused C++ depth-to-normal operator returns NaN where the unnormalized normal has zero length (next to empty pixels), and the trainer adds the normal term as `0.0 * term` before step 7,000, so the NaN reaches the parameters early. The `gsplat` values in this row and in the per-scene tables come from a native rebuild applying a 1-line C++ NaN fix in `gsplat/cuda/csrc/Rendering.cpp` (`sqrt(sum.clamp_min(1e-24))` instead of `sqrt(sum).clamp_min(1e-12)`, preserving identical forward values with zero extra passes), so the training times (mean `499.4 s`) are directly comparable.

### 2DGS No-Regularization Per-Scene Breakdown (Same RTX 5090)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **5.17** | **1.43** | **1.14** | **3.23** | **1.34** | **1.38** | **4.23** | **2.56** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **86.1** | **52.1** | **58.0** | **81.9** | **69.2** | **54.2** | **64.7** | **66.6** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| **`splatax-30k`** | **25.51** | 32.04 | **28.94** | 27.32 | 31.19 | 31.40 | 26.73 | 29.02 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| **`splatax-30k`** | **0.769** | **0.946** | **0.912** | **0.863** | **0.930** | **0.927** | 0.775 | **0.874** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | **0.170** | 0.121 | 0.152 | **0.081** | 0.093 | 0.161 | 0.164 | 0.135 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 4.47 | 1.01 | 0.72 | 2.97 | 0.86 | 1.00 | 3.85 | 2.13 |

### 2DGS Normal + Distortion Regularization Per-Scene Breakdown (Same RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.37 | 31.55 | 28.64 | 27.20 | 30.71 | 31.07 | 26.50 | 28.72 |
| **`splatax` SSIM ↑** | 0.765 | 0.943 | 0.909 | 0.860 | 0.926 | 0.924 | 0.769 | 0.871 |
| **`splatax` LPIPS ↓** | 0.173 | 0.126 | 0.156 | 0.083 | 0.096 | 0.165 | 0.172 | 0.139 |
| **`splatax` Time (s) ↓** | 98.1 | 60.3 | 66.3 | 91.7 | 81.3 | 62.8 | 72.1 | 76.1 |
| **`splatax` Render (ms/img) ↓** | 1.31 | 0.66 | 0.62 | 1.09 | 0.73 | 0.66 | 1.03 | 0.87 |
| **`splatax` Mem (GB) ↓** | 5.22 | 1.84 | 1.29 | 3.42 | 1.49 | 1.59 | 4.39 | 2.75 |
| **`splatax` #GS (M)** | 4.58 | 1.06 | 0.73 | 2.91 | 0.90 | 1.01 | 4.00 | 2.17 |
| `gsplat 1.6.0` PSNR\* | 25.06* | 30.43* | 27.78* | 27.05* | 29.68* | 29.94* | 26.27* | 28.03* |

---

## All 10 Configurations Per-Scene Summary (30k, Same RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | **32.24** | **29.14** | **27.73** | 31.49 | **31.65** | **26.86** | **29.25** |
| `default settings` | **`splatax`** | **25.64** | 32.11 | 29.13 | 27.60 | **31.55** | 31.37 | 26.83 | 29.17 |
| `absgrad` | `gsplat 1.6` | 25.70 | 31.81 | 29.12 | **27.83** | 31.56 | **31.74** | 27.09 | **29.27** |
| `absgrad` | **`splatax`** | **25.86** | **32.12** | **29.14** | 27.74 | **31.63** | 31.18 | **27.14** | 29.26 |
| `antialiased` | `gsplat 1.6` | 25.63 | 32.33 | 29.25 | **27.62** | **31.49** | **31.80** | **26.84** | **29.28** |
| `antialiased` | **`splatax`** | 25.63 | 32.33 | **29.26** | 27.52 | 31.05 | 31.54 | 26.69 | 29.15 |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | 32.74 | 29.50 | **27.31** | 31.69 | 32.33 | **26.96** | 29.44 |
| `mcmc (1 mill)` | **`splatax`** | **25.65** | 32.74 | **29.54** | 27.20 | **31.72** | **32.49** | 26.90 | **29.46** |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | 32.15 | 32.54 | 27.21 | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.96** | **33.17** | **29.82** | 27.62 | **32.28** | **32.69** | **27.23** | **29.82** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | **33.38** | 29.84 | **27.95** | 32.40 | 32.69 | 27.30 | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.06** | 33.33 | **29.89** | 27.84 | **32.56** | **32.82** | **27.31** | **29.97** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | 31.96 | 29.24 | **27.72** | 31.31 | **31.72** | 27.03 | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.81** | **32.02** | **29.35** | 27.67 | **31.74** | 31.70 | **27.07** | **29.34** |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | **32.89** | 29.59 | **27.21** | **31.82** | 32.35 | **26.82** | 29.46 |
| `mcmc & antialiased` | **`splatax`** | **25.68** | 32.88 | **29.61** | 27.07 | 31.72 | **32.63** | 26.80 | **29.48** |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| `2DGS (no reg.)` | **`splatax`** | **25.51** | 32.04 | **28.94** | 27.32 | 31.19 | 31.40 | 26.73 | 29.02 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 25.06* | 30.43* | 27.78* | 27.05* | 29.68* | 29.94* | 26.27* | 28.03* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.37** | **31.55** | **28.64** | **27.20** | **30.71** | **31.07** | **26.50** | **28.72** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | **0.928** | **0.782** | **0.879** |
| `default settings` | **`splatax`** | 0.774 | 0.943 | **0.917** | **0.872** | **0.935** | 0.927 | 0.781 | 0.878 |
| `absgrad` | `gsplat 1.6` | 0.790 | 0.943 | 0.917 | 0.874 | 0.933 | **0.931** | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.798** | **0.945** | **0.918** | **0.877** | **0.936** | 0.930 | **0.796** | **0.886** |
| `antialiased` | `gsplat 1.6` | **0.774** | 0.944 | 0.916 | 0.868 | **0.933** | 0.928 | **0.782** | 0.878 |
| `antialiased` | **`splatax`** | 0.772 | **0.947** | **0.917** | **0.869** | 0.931 | 0.928 | 0.779 | 0.878 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | 0.855 | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.780** | **0.954** | **0.925** | **0.856** | **0.937** | **0.940** | **0.790** | **0.883** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | 0.870 | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.798** | 0.957 | **0.929** | **0.871** | **0.941** | **0.942** | **0.805** | **0.892** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.804** | **0.959** | **0.930** | **0.877** | **0.942** | **0.943** | **0.809** | **0.895** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | **0.949** | 0.917 | 0.873 | 0.934 | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.798** | 0.942 | **0.919** | **0.875** | **0.936** | **0.933** | **0.797** | **0.885** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | 0.853 | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.780** | 0.954 | **0.926** | **0.855** | **0.937** | **0.940** | **0.791** | **0.883** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.769** | **0.946** | **0.912** | **0.863** | **0.930** | **0.927** | 0.775 | **0.874** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.743* | 0.924* | 0.888* | 0.846* | 0.906* | 0.904* | 0.758* | 0.853* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.765** | **0.943** | **0.909** | **0.860** | **0.926** | **0.924** | **0.769** | **0.871** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | **0.142** | **0.071** | 0.085 | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.175 | 0.121 | 0.143 | 0.075 | 0.085 | 0.162 | 0.154 | 0.131 |
| `absgrad` | `gsplat 1.6` | **0.130** | **0.112** | 0.138 | **0.069** | 0.084 | **0.140** | **0.128** | **0.115** |
| `absgrad` | **`splatax`** | 0.133 | 0.113 | **0.137** | 0.071 | **0.083** | 0.147 | 0.129 | 0.116 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | **0.085** | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.183 | 0.119 | 0.143 | 0.080 | 0.088 | 0.161 | 0.157 | 0.133 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | 0.106 | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | 0.130 |
| `mcmc (1 mill)` | **`splatax`** | 0.188 | 0.106 | **0.129** | 0.105 | **0.085** | 0.133 | 0.166 | 0.130 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | **0.099** | 0.121 | **0.085** | 0.081 | **0.125** | **0.139** | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.155 | 0.100 | **0.120** | 0.087 | **0.079** | 0.127 | 0.140 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.141 | **0.096** | 0.117 | **0.078** | 0.078 | **0.124** | 0.128 | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.141 | 0.097 | **0.116** | 0.079 | **0.077** | 0.125 | 0.128 | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | 0.136 | **0.072** | 0.083 | **0.139** | 0.129 | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.136 | 0.115 | 0.136 | 0.074 | 0.083 | 0.144 | 0.129 | 0.117 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | 0.129 | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.193 | 0.107 | 0.129 | 0.111 | **0.086** | 0.134 | 0.170 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | **0.170** | 0.121 | 0.152 | **0.081** | 0.093 | 0.161 | 0.164 | 0.135 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.205* | 0.176* | 0.199* | 0.099* | 0.131* | 0.212* | 0.196* | 0.174* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.173** | **0.126** | **0.156** | **0.083** | **0.096** | **0.165** | **0.172** | **0.139** |

### Peak Train Memory (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **4.91** | **1.76** | **1.48** | **4.77** | **1.90** | **1.66** | **4.84** | **3.05** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **4.88** | **1.26** | **1.35** | **3.11** | **1.77** | **1.72** | **3.50** | **2.51** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **5.84** | **1.67** | **1.49** | **4.88** | **1.85** | **1.69** | **4.88** | **3.18** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | **1.36** | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **1.14** | **1.12** | **1.09** | **1.15** | **1.14** | 1.39 | **1.17** | **1.17** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **2.04** | **2.49** | **2.52** | **2.04** | **2.05** | **2.49** | **2.00** | **2.23** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | **3.80** | 3.99 | 3.66 | 3.84 | **3.86** | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **3.28** | 4.26 | **3.29** | **3.22** | **3.31** | 4.24 | **3.25** | **3.55** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **4.86** | **1.23** | **1.33** | **3.43** | **1.72** | **1.72** | **3.94** | **2.61** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **1.13** | **1.12** | **1.20** | **1.07** | **1.14** | **1.27** | **1.13** | **1.15** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **5.17** | **1.43** | **1.14** | **3.23** | **1.34** | **1.38** | **4.23** | **2.56** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 6.73* | 1.91* | 1.65* | 4.25* | 1.89* | 2.10* | 5.89* | 3.49* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **5.22** | **1.84** | **1.29** | **3.42** | **1.49** | **1.59** | **4.39** | **2.75** |

### Pure Train Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **76.4** | **45.3** | **49.9** | **87.3** | **74.5** | **44.5** | **59.0** | **62.4** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **75.5** | **44.5** | **48.0** | **71.6** | **71.6** | **47.7** | **55.4** | **59.2** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **73.4** | **45.5** | **49.0** | **76.7** | **72.3** | **44.5** | **56.7** | **59.7** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **39.4** | **60.0** | **71.0** | **41.0** | **68.8** | **55.7** | **41.4** | **53.9** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **59.6** | **97.6** | **113.6** | **65.7** | **112.2** | **84.1** | **63.6** | **85.2** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **78.0** | **141.6** | **151.6** | **89.4** | **154.2** | **108.4** | **84.0** | **115.3** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **75.0** | **44.5** | **47.9** | **71.2** | **70.9** | **47.5** | **56.4** | **59.0** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **40.0** | **60.6** | **72.3** | **41.1** | **69.6** | **57.4** | **41.3** | **54.6** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **86.1** | **52.1** | **58.0** | **81.9** | **69.2** | **54.2** | **64.7** | **66.6** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 667.1* | 433.8* | 406.3* | 516.0* | 464.7* | 437.1* | 571.1* | 499.4* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **98.1** | **60.3** | **66.3** | **91.7** | **81.3** | **62.8** | **72.1** | **76.1** |

---

## Same-Protocol Version Progression (PNG: `v0.1.1` → `v0.1.2` → `v0.1.3` → `v0.1.4` → `v0.1.5` → `v0.1.6` → `v0.1.7`)

| Config | `v0.1.6` PSNR / SSIM / LPIPS | `v0.1.7` PSNR / SSIM / LPIPS | Δ PSNR | `v0.1.6` Mem | `v0.1.7` Mem | `v0.1.1` Time (s) | `v0.1.2` Time (s) | `v0.1.3` Time (s) | `v0.1.4` Time (s) | `v0.1.5` Time (s) | `v0.1.6` Time (s)† | `v0.1.7` Time (s)‡ | vs. `v0.1.6` | Eval Render `v0.1.6 → v0.1.7` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.18 / 0.879 / 0.130 | 29.17 / 0.878 / 0.131 | -0.01 | 3.05 GB | 3.05 GB | 151.6 | 149.1 | 115.2 | 81.3 | 77.3 | 70.0 | **62.4** | 1.12× | 0.81 → **0.81** (+1.0%) |
| **absgrad** | 29.21 / 0.884 / 0.118 | 29.26 / 0.886 / 0.116 | +0.05 | 2.51 GB | 2.51 GB | 139.9 | 137.4 | 105.2 | 75.5 | 70.7 | 63.7 | **59.2** | 1.08× | 0.74 → **0.72** (-3.2%) |
| **antialiased** | 29.14 / 0.878 / 0.132 | 29.15 / 0.878 / 0.133 | +0.01 | 3.20 GB | 3.18 GB | 146.5 | 144.6 | 108.9 | 74.1 | 74.2 | 65.9 | **59.7** | 1.10× | 0.79 → **0.79** (-0.2%) |
| **mcmc (1 mill)** | 29.49 / 0.884 / 0.131 | 29.46 / 0.883 / 0.130 | -0.03 | 1.17 GB | 1.17 GB | 112.0 | 112.0 | 83.6 | 64.4 | 61.6 | 57.3 | **53.9** | 1.06× | 0.70 → **0.71** (+0.2%) |
| **mcmc (2 mill)** | 29.79 / 0.892 / 0.115 | 29.82 / 0.892 / 0.115 | +0.03 | 2.25 GB | 2.23 GB | 156.1 | 156.4 | 134.7 | 97.4 | 95.3 | 88.3 | **85.2** | 1.04× | 1.01 → **1.02** (+1.0%) |
| **mcmc (3 mill)** | 29.99 / 0.895 / 0.109 | 29.97 / 0.895 / 0.109 | -0.02 | 3.54 GB | 3.55 GB | 210.2 | 210.4 | 187.7 | 127.6 | 126.6 | 117.5 | **115.3** | 1.02× | 1.31 → **1.32** (+0.8%) |
| **absgrad & antialiased** | 29.36 / 0.886 / 0.116 | 29.34 / 0.885 / 0.117 | -0.02 | 2.62 GB | 2.61 GB | 139.3 | 139.3 | 105.6 | 70.9 | 71.6 | 63.6 | **59.0** | 1.08× | 0.72 → **0.73** (+0.9%) |
| **mcmc & antialiased** | 29.48 / 0.883 / 0.133 | 29.48 / 0.883 / 0.133 | 0.00 | 1.14 GB | 1.15 GB | 112.3 | 111.5 | 84.2 | 64.6 | 62.2 | 57.0 | **54.6** | 1.04× | 0.69 → **0.72** (+3.4%) |
| **2DGS (no reg.)** | 29.04 / 0.875 / 0.135 | 29.02 / 0.874 / 0.135 | -0.02 | 2.63 GB | 2.56 GB | 184.5 | 162.3 | 131.4 | 106.5 | 98.2 | 83.6 | **66.6** | 1.25× | 0.96 → **0.88** (-8.2%) |
| **2DGS (normal + dist. reg.)** | 28.61 / 0.871 / 0.139 | 28.72 / 0.871 / 0.139 | +0.11 | 2.80 GB | 2.75 GB | 191.8 | 169.7 | 151.0 | 130.1 | 110.8 | 86.9 | **76.1** | 1.14× | 0.95 → **0.87** (-8.2%) |

> † `v0.1.6` (`001de37`) enabled the persistent compilation cache starting empty; ‡ `v0.1.7` uses the pre-warmed default persistent compilation cache (`~/.cache/splatax/jax`, reflecting default repeat-run behavior); `v0.1.1`–`v0.1.5` compiled every kernel in every run. Relative to `v0.1.6`, `v0.1.7` (warm default cache) lowers total pure training time across all 70 runs to **`1.35 h` (`80.8 min`, `5.56×` overall vs. `gsplat 1.6.0`'s `7.49 h`)** and across the 63-run subset (excluding `2dgs_reg`) to **`1.20 h` (`71.9 min`, `5.44×` vs. `gsplat 1.6.0`)**, led by `2DGS (no reg.)` (`83.6 → 66.6 s`, `-20.3%` / **1.25×**, **6.70×** vs. `gsplat`), `2DGS (normal + dist. reg.)` (`86.9 → 76.1 s`, `-12.5%` / **1.14×**, **6.56×** vs. native NaN-fixed `gsplat`), `default settings` (`70.0 → 62.4 s`, `-10.8%`, **6.40×**), and `antialiased` (`65.9 → 59.7 s`, `-9.3%`, **6.67×**). Validation render latency drops by **8.2%** on 2DGS vs. `v0.1.6` (`0.87–0.88 ms/img`) and stays at `0.71–1.32 ms/img` on 3DGS (`absgrad` `-3.2%`). Per-scene speedups over `gsplat 1.6.0` span **4.48×–7.97×** for default 3DGS, **5.70×–8.21×** for 2DGS (no reg.), and **5.63×–7.92×** for 2DGS (normal + dist. reg.). Per-configuration PSNR moves by `-0.03` to `+0.11 dB` (within normal single-run variance).

---

## 7-Scene 3DGS Fused Inference (`GaussianInferenceRenderer`, Pallas vs. CuTe)

Measured across all validation cameras of all 7 Mip-NeRF 360 scenes using the `v0.1.7` `default` 30k checkpoints on the same RTX 5090 (balanced alternating `pallas, cute, cute, pallas` trials; 15-pass per-view median averaged over each scene's validation split):

| Config | Pallas (ms/frame) ↓ | Pallas FPS ↑ | CuTe (ms/frame) ↓ | CuTe FPS ↑ | Pallas vs. CuTe | Val PSNR (Pallas / CuTe) | Min Cross-Backend PSNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `none/ts16` | **0.500** | **2,001** | 0.614 | 1,628 | **1.23×** | 29.18 / 29.18 dB | 75.33 dB |
| `none/ts8` | **0.500** | **2,000** | 0.695 | 1,440 | **1.39×** | 29.18 / 29.18 dB | 75.33 dB |
| `32b/ts16` | **0.477** | **2,094** | 0.585 | 1,708 | **1.23×** | 29.16 / 29.16 dB | 75.25 dB |
| `32b/ts8` | **0.477** | **2,096** | 0.664 | 1,505 | **1.39×** | 29.16 / 29.16 dB | 75.25 dB |
| `16b/ts16` | **0.461** | **2,168** | 0.573 | 1,745 | **1.24×** | 28.55 / 28.55 dB | 75.26 dB |
| `16b/ts8` | **0.461** | **2,168** | 0.653 | 1,530 | **1.42×** | 28.55 / 28.55 dB | 75.26 dB |

> Per scene under `16b/ts16` / `16b/ts8`, Pallas reaches **`0.342–0.343 ms` (`2,914–2,925 FPS`)** on `bonsai` (1.38M GS @ `1559×1039`), **`0.387–0.389 ms` (`2,573–2,583 FPS`)** on `room`, **`0.535 ms` (`1,867–1,869 FPS`)** on `garden` (4.31M GS @ `1297×840`), and **`0.591 ms` (`1,692 FPS`)** on `bicycle` (4.96M GS @ `1236×822`, **`1.70×`** faster than CuTe's `1.007 ms` at `ts8`).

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
