[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax v0.2.1`** (`SPLATAX_BACKEND=auto`, which selects the standalone Pallas Mosaic GPU backend on this GPU, fast default non-deterministic mode `deterministic=False`, and the default **warm** persistent JAX compilation cache at `~/.cache/splatax/jax`) and the comparison baseline **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) plus `v0.1.1` through `v0.1.8` are retained alongside for continuity. The render times of validation views in all tables are those of `v0.2.3`, whose training kernels are the same as those of `v0.2.1` and take the same time within 0.3% with JAX 0.12.2.

- **Total pure training time (all 70 30k runs, 10×7, including native NaN-fixed `gsplat` `2dgs_reg`)**: `gsplat 1.6.0` **7.49 h (449.3 min)** vs. `splatax v0.2.1` (warm default cache) **0.73 h (44.1 min)** → **10.20× overall speedup** (`v0.1.8`: 1.34 h / 80.6 min / `5.58×`). On the historical 63-run subset (excluding `2dgs_reg`), `splatax v0.2.1` takes **0.65 h (39.1 min) vs. 6.52 h (391.0 min) → 10.00×** (`v0.1.8`: 1.19 h / `5.48×`).
- **Quality, rendering & VRAM**: Across all 10 configurations, `splatax` **exceeds `gsplat 1.6.0`'s PSNR on 6 of 10** (`mcmc (3 mill)` reaches `29.96 dB / 0.894 SSIM`), **matches or exceeds its SSIM on 8 of 10**, and lowers peak GPU memory by **54.8%–61.9%** on every configuration. 2DGS renders a validation view in `0.57–0.68 ms`, and all 6 configurations of 7-scene `splatax.inference` fused inference exceed **2,000 FPS** with `v0.1.7` (**2,000–2,168 FPS** mean, **1.23×–1.42×** faster than CuTe).

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.2.1-7k`** *(RTX 5090, PNG)* | 27.20 | 0.837 | 0.194 | **1.39** *(-60.8%)* | **0m07s *(6.7 s, 10.79×)*** | 2.07 | **0.61** |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | 29.09 | 0.877 | 0.130 | **1.77** *(-61.7%)* | **0m32s *(31.7 s, 12.60×)*** | 2.80 | **0.66** *(9.81×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax v0.2.1` (warm default cache) trains **12.60× faster** than `gsplat 1.6.0` at 30k (`0m32s` vs. `6m39s`) and **10.79× faster** at 7k (`6.7 s` vs. `72.4 s`), uses **61.7% less peak GPU memory** (`1.77 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **9.81× faster** (**0.66 ms/img** / 1,505 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,998 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.09 | **29.25** | 0.877 | **0.879** | 0.130 | **0.124** | 2,797,890 | 3,079,870 | **1.77** | 4.61 | **0.53** | 6.66 | **12.60×** |
| **absgrad** | 29.25 | **29.27** | **0.884** | 0.883 | 0.116 | **0.115** | 2,275,299 | 2,312,919 | **1.47** | 3.50 | **0.52** | 6.03 | **11.58×** |
| **antialiased** | 29.25 | **29.28** | 0.877 | **0.878** | 0.133 | **0.126** | 3,075,578 | 3,237,670 | **1.84** | 4.84 | **0.51** | 6.64 | **12.92×** |
| **mcmc (1 mill)** | **29.49** | 29.44 | **0.882** | 0.881 | 0.130 | 0.130 | 1,000,000 | 1,000,000 | **0.60** | 1.33 | **0.51** | 4.34 | **8.52×** |
| **mcmc (2 mill)** | **29.85** | 29.77 | **0.890** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **1.09** | 2.55 | **0.81** | 6.22 | **7.69×** |
| **mcmc (3 mill)** | **29.96** | 29.92 | **0.894** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **1.57** | 3.79 | **1.10** | 8.10 | **7.40×** |
| **absgrad & antialiased** | **29.31** | 29.25 | **0.885** | 0.884 | 0.116 | **0.115** | 2,454,961 | 2,396,249 | **1.52** | 3.62 | **0.52** | 6.08 | **11.71×** |
| **mcmc & antialiased** | **29.48** | 29.46 | **0.882** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **0.60** | 1.34 | **0.51** | 4.36 | **8.49×** |

Across all 8 3DGS configurations, `splatax v0.2.1` (warm default cache) trains **7.40×–12.92× faster** than `gsplat 1.6.0` on the same GPU while cutting peak VRAM by **54.8%–61.9%**; 7 of the 8 configurations finish 30k steps in **under 1 minute** on average. It exceeds PSNR on **5 of 8** (`mcmc (3 mill)` reaches **29.96 dB / 0.894 SSIM**; `absgrad` reaches **29.25 dB**) and matches or exceeds SSIM on **6 of 8**.

### Training Memory & Time (3DGS Default)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **1.95** | **1.10** | **0.71** | **2.02** | **1.06** | **0.71** | **2.19** | **1.39** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **2.71** | **1.10** | **0.90** | **2.66** | **1.20** | **1.13** | **2.67** | **1.77** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **7.0** | **5.8** | **5.7** | **8.1** | **8.8** | **5.5** | **6.0** | **6.7** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **38.5** | **22.8** | **26.1** | **41.8** | **39.3** | **24.7** | **28.6** | **31.7** |

### Reproduction Metrics (3DGS Default, Same RTX 5090, PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 24.04 | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | **24.07** | 29.67 | 27.31 | 26.25 | 28.43 | 28.85 | 25.83 | 27.20 |
| `gsplat 1.6.0-30k` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | **31.65** | **26.86** | **29.25** |
| **`splatax-30k`** | **25.71** | 32.23 | 29.10 | 27.61 | 30.64 | 31.56 | 26.78 | 29.09 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | **0.928** | 0.887 | **0.838** | **0.910** | **0.903** | **0.737** | **0.841** |
| **`splatax-7k`** | 0.676 | 0.925 | **0.888** | 0.832 | 0.907 | 0.900 | 0.729 | 0.837 |
| `gsplat 1.6.0-30k` | **0.774** | **0.948** | 0.916 | **0.871** | **0.934** | **0.928** | **0.782** | **0.879** |
| **`splatax-30k`** | 0.773 | 0.947 | 0.916 | 0.870 | 0.927 | 0.926 | 0.780 | 0.877 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | **0.191** | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.317 | 0.152 | 0.192 | 0.125 | 0.119 | 0.208 | 0.249 | 0.194 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.172 | 0.119 | 0.143 | 0.075 | 0.091 | 0.160 | 0.152 | 0.130 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 2.96 | 1.23 | 0.95 | 3.28 | 1.56 | 1.00 | 3.48 | 2.07 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.89 | 1.39 | 1.16 | 4.33 | 1.72 | 1.38 | 4.72 | 2.80 |

> **Protocol & provenance**: Both libraries ran on the same idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `num_workers=4`, `seed=42`, and lossless `PIL.Image.BICUBIC` `images_{f}_png` (4× outdoor / 2× indoor), using `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, and `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` ran on PyTorch `2.15.0+cu132` with `packed=False`, `cache_images=False`, `fused-ssim==1.0.0` compiled locally for `sm_120` (720p SSIM reduced from `1.23 ms` to `0.226 ms`), and `torch.optim.Adam(..., fused=True)`. The `splatax` runs use the defaults of `v0.2.1` on the Pallas backend (`SPLATAX_BACKEND=auto`, fast default non-deterministic mode `deterministic=False`). Among them are `storage="compact"`, which keeps the parameters and moments in shorter types between the steps, `shN_update_every=10`, which applies the updates of the higher spherical harmonics every 10 steps, and `cache_images="auto"`, which decodes each training image once and keeps it in the memory of the host. The persistent JAX compilation cache (`~/.cache/splatax/jax`) was filled before the timed runs; pass `--no-compilation-cache` to compile every kernel in every run. The metrics of `splatax` were cross-checked against `torchmetrics` (largest differences per image: PSNR `4e-6 dB`, SSIM `6e-6`, AlexNet LPIPS `1e-4`). The SSIM of both libraries is that of `torchmetrics` `StructuralSimilarityIndexMeasure(data_range=1.0)`, which `gsplat`'s trainers report: an `11×11` Gaussian window with `σ = 1.5`, images padded by reflection, local variances clamped at zero, and the mean over all pixels. The SSIM term of the training loss pads with zeros, as in 3DGS.
>
> **Settings for less memory**: `--resolution-schedule`, `--post-prune-*`, `--shn-active-ratio`, and `--tile-bwd-keep-ratio` are off in all runs above. See [`docs/source_en/examples/colmap.rst`](source_en/examples/colmap.rst).
>
> **Run-to-run variance**: Each cell is a single run (`seed=42`); parallel GPU atomic accumulation is not bitwise deterministic. A floater can cover a held-out view in one run and not in the next. In the default run of `kitchen` with `v0.2.1`, floaters lower two of the 35 views by about 15 dB, which costs the scene 0.8 dB and the 7-scene mean 0.1 dB. Nine more runs reached 31.01 to 31.52 dB, 31.30 dB on average.

---

## 2DGS

Evaluated with `prune_opa=0.05`, `near_plane=0.2`, and `far_plane=200.0`; the regularized setting enables `normal_loss_weight=0.05` after step 7,000 and `dist_loss_weight=0.01` after step 3,000.

### No Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s *(1336 s)* | 1.93 | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 28.76 | 0.867 | 0.145 | 3.70 | 15m44s *(944 s)* | 1.90 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.04** | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* | 1.85 | — |
| **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | 28.95 | 0.871 | 0.137 | **1.43** *(-58.5%)* | **0m35s *(34.8 s, 12.83×)*** | 1.87 | **0.57** |

### With Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 28.03* | 0.853* | 0.174* | 3.49* | 8m19s *(499.4 s)*\* | 1.92* | — |
| **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | **28.13** | **0.855** | **0.172** | **1.55** *(-55.6%)* | **0m42s *(42.3 s, 11.81×)*** | 1.91 | **0.68** |

> \* As released, `gsplat 1.6.0`'s `simple_trainer_2dgs.py` with `--normal_loss --dist_loss` diverges on all 7 scenes (`5.70–11.41 dB`): the backward pass of its fused C++ depth-to-normal operator returns NaN where the unnormalized normal has zero length (next to empty pixels), and the trainer adds the normal term as `0.0 * term` before step 7,000, so the NaN reaches the parameters early. The `gsplat` values in this row and in the per-scene tables come from a native rebuild applying a 1-line C++ NaN fix in `gsplat/cuda/csrc/Rendering.cpp` (`sqrt(sum.clamp_min(1e-24))` instead of `sqrt(sum).clamp_min(1e-12)`, preserving identical forward values with zero extra passes), so the training times (mean `499.4 s`) are directly comparable.
>
> `v0.1.8` trains 2DGS as `gsplat` does. Up to `v0.1.7.1`, the screen-space gradient that drives densification was larger than that of `gsplat`, so training added more Gaussians. The normal consistency loss took the depth normals from the expected depth and passed no gradient to the depth map. `gsplat` uses the accumulated depth and propagates the gradient through it, and so does the regularized configuration of `eval_m360.py` now (`normal_loss_depth="accumulated"`). With `v0.1.7`, the two configurations reached 29.00 dB with 2.14M Gaussians in 66.7 s and 28.70 dB with 2.17M Gaussians in 76.2 s.

### 2DGS No-Regularization Per-Scene Breakdown (Same RTX 5090)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **2.50** | **0.97** | **0.66** | **1.74** | **0.90** | **0.90** | **2.35** | **1.43** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **40.3** | **30.9** | **34.0** | **35.9** | **38.6** | **33.3** | **30.4** | **34.8** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| **`splatax-30k`** | **25.44** | 32.09 | **28.92** | 27.23 | 30.95 | 31.30 | 26.73 | 28.95 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | **0.858** | **0.929** | 0.925 | **0.775** | 0.871 |
| **`splatax-30k`** | **0.761** | 0.945 | 0.910 | 0.857 | 0.928 | **0.926** | 0.773 | 0.871 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | **0.174** | **0.118** | **0.150** | **0.084** | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | 0.178 | 0.121 | 0.153 | 0.085 | 0.093 | 0.162 | 0.164 | 0.137 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 3.88 | 0.99 | 0.71 | 2.38 | 0.83 | 0.97 | 3.32 | 1.87 |

### 2DGS Normal + Distortion Regularization Per-Scene Breakdown (Same RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.13 | 30.74 | 27.85 | 26.99 | 29.63 | 30.12 | 26.42 | 28.13 |
| **`splatax` SSIM ↑** | 0.749 | 0.926 | 0.889 | 0.849 | 0.906 | 0.908 | 0.760 | 0.855 |
| **`splatax` LPIPS ↓** | 0.202 | 0.170 | 0.198 | 0.097 | 0.131 | 0.208 | 0.198 | 0.172 |
| **`splatax` Time (s) ↓** | 45.4 | 39.8 | 40.6 | 43.2 | 49.2 | 43.1 | 34.6 | 42.3 |
| **`splatax` Render (ms/img) ↓** | 0.79 | 0.61 | 0.60 | 0.72 | 0.69 | 0.63 | 0.70 | 0.68 |
| **`splatax` Mem (GB) ↓** | 2.46 | 1.10 | 0.96 | 1.86 | 0.99 | 0.99 | 2.49 | 1.55 |
| **`splatax` #GS (M)** | 3.67 | 1.06 | 0.78 | 2.48 | 0.92 | 1.05 | 3.38 | 1.91 |
| `gsplat 1.6.0` PSNR\* | 25.06* | 30.43* | 27.78* | 27.05* | 29.68* | 29.94* | 26.27* | 28.03* |

---

## All 10 Configurations Per-Scene Summary (30k, Same RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | **31.65** | **26.86** | **29.25** |
| `default settings` | **`splatax`** | **25.71** | 32.23 | 29.10 | 27.61 | 30.64 | 31.56 | 26.78 | 29.09 |
| `absgrad` | `gsplat 1.6` | 25.70 | 31.81 | 29.12 | **27.83** | 31.56 | **31.74** | 27.09 | **29.27** |
| `absgrad` | **`splatax`** | **25.83** | **31.84** | **29.15** | 27.64 | **31.60** | 31.50 | **27.18** | 29.25 |
| `antialiased` | `gsplat 1.6` | 25.63 | **32.33** | **29.25** | **27.62** | 31.49 | 31.80 | **26.84** | **29.28** |
| `antialiased` | **`splatax`** | **25.68** | 32.16 | 29.19 | 27.55 | **31.62** | **31.81** | 26.70 | 29.25 |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | **32.74** | 29.50 | **27.31** | 31.69 | 32.33 | 26.96 | 29.44 |
| `mcmc (1 mill)` | **`splatax`** | **25.65** | 32.69 | **29.53** | 27.21 | **31.74** | **32.58** | **27.04** | **29.49** |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | 32.15 | 32.54 | 27.21 | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.93** | **33.24** | **29.76** | 27.67 | **32.26** | **32.82** | **27.24** | **29.85** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | **33.38** | 29.84 | **27.95** | 32.40 | 32.69 | 27.30 | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.02** | 33.29 | **29.88** | 27.86 | **32.52** | **32.78** | **27.38** | **29.96** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | 31.96 | 29.24 | **27.72** | 31.31 | **31.72** | **27.03** | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.86** | **32.29** | **29.31** | 27.59 | **31.56** | 31.58 | 27.00 | **29.31** |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | **32.89** | 29.59 | **27.21** | **31.82** | 32.35 | 26.82 | 29.46 |
| `mcmc & antialiased` | **`splatax`** | **25.59** | 32.86 | **29.66** | 27.06 | 31.71 | **32.59** | **26.88** | **29.48** |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| `2DGS (no reg.)` | **`splatax`** | **25.44** | 32.09 | **28.92** | 27.23 | 30.95 | 31.30 | 26.73 | 28.95 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 25.06* | 30.43* | 27.78* | **27.05*** | **29.68*** | 29.94* | 26.27* | 28.03* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.13** | **30.74** | **27.85** | 26.99 | 29.63 | **30.12** | **26.42** | **28.13** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.774** | **0.948** | 0.916 | **0.871** | **0.934** | **0.928** | **0.782** | **0.879** |
| `default settings` | **`splatax`** | 0.773 | 0.947 | 0.916 | 0.870 | 0.927 | 0.926 | 0.780 | 0.877 |
| `absgrad` | `gsplat 1.6` | 0.790 | 0.943 | 0.917 | 0.874 | 0.933 | 0.931 | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.794** | 0.943 | 0.917 | 0.874 | **0.935** | 0.931 | **0.795** | **0.884** |
| `antialiased` | `gsplat 1.6` | **0.774** | 0.944 | 0.916 | **0.868** | 0.933 | 0.928 | **0.782** | **0.878** |
| `antialiased` | **`splatax`** | 0.770 | 0.944 | **0.917** | 0.867 | **0.934** | 0.928 | 0.777 | 0.877 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | **0.855** | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.777** | **0.954** | **0.925** | 0.854 | **0.936** | **0.939** | **0.790** | **0.882** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | **0.870** | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.794** | 0.957 | 0.928 | 0.869 | **0.940** | **0.942** | **0.802** | **0.890** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.801** | 0.958 | **0.930** | 0.875 | **0.942** | **0.943** | **0.808** | **0.894** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | **0.949** | 0.917 | 0.873 | 0.934 | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.795** | 0.945 | **0.918** | 0.873 | **0.935** | 0.932 | **0.794** | **0.885** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | **0.853** | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.776** | 0.954 | 0.925 | 0.852 | 0.936 | **0.940** | 0.789 | **0.882** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | **0.858** | **0.929** | 0.925 | **0.775** | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.761** | 0.945 | 0.910 | 0.857 | 0.928 | **0.926** | 0.773 | 0.871 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.743* | 0.924* | 0.888* | 0.846* | 0.906* | 0.904* | 0.758* | 0.853* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.749** | **0.926** | **0.889** | **0.849** | 0.906 | **0.908** | **0.760** | **0.855** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.172 | 0.119 | 0.143 | 0.075 | 0.091 | 0.160 | 0.152 | 0.130 |
| `absgrad` | `gsplat 1.6` | **0.130** | **0.112** | 0.138 | **0.069** | 0.084 | **0.140** | 0.128 | **0.115** |
| `absgrad` | **`splatax`** | 0.133 | 0.114 | **0.137** | 0.070 | 0.084 | 0.145 | 0.128 | 0.116 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | 0.085 | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.182 | 0.121 | 0.142 | 0.080 | 0.085 | 0.159 | 0.157 | 0.133 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | 0.106 | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | 0.130 |
| `mcmc (1 mill)` | **`splatax`** | 0.187 | 0.106 | **0.129** | 0.105 | **0.085** | 0.133 | 0.165 | 0.130 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | 0.099 | 0.121 | **0.085** | 0.081 | **0.125** | 0.139 | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.155 | 0.099 | **0.120** | 0.087 | **0.080** | 0.127 | 0.139 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | **0.141** | **0.096** | 0.117 | **0.078** | 0.078 | **0.124** | 0.128 | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.142 | 0.097 | **0.116** | 0.079 | **0.077** | 0.125 | **0.126** | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | 0.136 | **0.072** | 0.083 | **0.139** | **0.129** | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.136 | 0.111 | **0.135** | 0.073 | 0.083 | 0.143 | 0.130 | 0.116 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | 0.129 | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.193 | 0.107 | **0.128** | 0.111 | **0.086** | 0.134 | 0.170 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | **0.174** | **0.118** | **0.150** | **0.084** | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | 0.178 | 0.121 | 0.153 | 0.085 | 0.093 | 0.162 | 0.164 | 0.137 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.205* | 0.176* | 0.199* | 0.099* | 0.131* | 0.212* | **0.196*** | 0.174* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.202** | **0.170** | **0.198** | **0.097** | 0.131 | **0.208** | 0.198 | **0.172** |

### Peak Train Memory (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **2.71** | **1.10** | **0.90** | **2.66** | **1.20** | **1.13** | **2.67** | **1.77** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **2.69** | **0.71** | **0.72** | **1.84** | **1.13** | **1.10** | **2.14** | **1.47** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **3.12** | **1.11** | **0.92** | **2.72** | **1.23** | **1.10** | **2.71** | **1.84** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | 1.36 | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **0.63** | **0.59** | **0.60** | **0.57** | **0.60** | **0.63** | **0.58** | **0.60** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **1.13** | **1.07** | **1.10** | **1.06** | **1.06** | **1.11** | **1.13** | **1.09** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | 3.80 | 3.99 | 3.66 | 3.84 | 3.86 | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **1.60** | **1.52** | **1.60** | **1.51** | **1.52** | **1.60** | **1.61** | **1.57** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **2.71** | **0.74** | **0.72** | **2.01** | **1.12** | **1.10** | **2.24** | **1.52** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **0.63** | **0.59** | **0.60** | **0.57** | **0.60** | **0.60** | **0.58** | **0.60** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **2.50** | **0.97** | **0.66** | **1.74** | **0.90** | **0.90** | **2.35** | **1.43** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 6.73* | 1.91* | 1.65* | 4.25* | 1.89* | 2.10* | 5.89* | 3.49* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **2.46** | **1.10** | **0.96** | **1.86** | **0.99** | **0.99** | **2.49** | **1.55** |

### Pure Train Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **38.5** | **22.8** | **26.1** | **41.8** | **39.3** | **24.7** | **28.6** | **31.7** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **38.9** | **21.3** | **27.1** | **36.6** | **38.6** | **28.0** | **28.5** | **31.3** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **37.3** | **22.8** | **26.7** | **37.8** | **38.0** | **24.8** | **28.5** | **30.8** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **24.3** | **31.9** | **41.4** | **20.5** | **36.6** | **33.8** | **25.3** | **30.5** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **35.6** | **52.6** | **64.2** | **33.7** | **59.6** | **57.3** | **36.8** | **48.5** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **46.8** | **71.5** | **90.4** | **49.8** | **81.3** | **72.2** | **47.9** | **65.7** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **39.0** | **21.1** | **27.0** | **36.2** | **38.1** | **27.9** | **28.6** | **31.2** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **24.5** | **32.8** | **41.8** | **20.6** | **37.2** | **34.0** | **25.0** | **30.8** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **40.3** | **30.9** | **34.0** | **35.9** | **38.6** | **33.3** | **30.4** | **34.8** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 667.1* | 433.8* | 406.3* | 516.0* | 464.7* | 437.1* | 571.1* | 499.4* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **45.4** | **39.8** | **40.6** | **43.2** | **49.2** | **43.1** | **34.6** | **42.3** |

---

## Same-Protocol Version Progression (PNG: `v0.1.1` → `v0.1.2` → `v0.1.3` → `v0.1.4` → `v0.1.5` → `v0.1.6` → `v0.1.8` → `v0.2.1`)

| Config | `v0.1.8` PSNR / SSIM / LPIPS‡ | `v0.2.1` PSNR / SSIM / LPIPS | Δ PSNR | `v0.1.8` Mem | `v0.2.1` Mem | `v0.1.1` Time (s) | `v0.1.2` Time (s) | `v0.1.3` Time (s) | `v0.1.4` Time (s) | `v0.1.5` Time (s) | `v0.1.6` Time (s)† | `v0.1.8` Time (s)‡ | `v0.2.1` Time (s) | vs. `v0.1.8` | Eval Render `v0.1.8 → v0.2.1 → v0.2.2 → v0.2.3` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.21 / 0.878 / 0.130 | 29.09 / 0.877 / 0.130 | -0.12 | 3.07 GB | **1.77 GB** | 151.6 | 149.1 | 115.2 | 81.3 | 77.3 | 70.0 | 62.4 | **31.7** | 1.97× | 0.81 → 0.95 → 0.82 → **0.66** |
| **absgrad** | 29.32 / 0.885 / 0.116 | 29.25 / 0.884 / 0.116 | -0.07 | 2.52 GB | **1.47 GB** | 139.9 | 137.4 | 105.2 | 75.5 | 70.7 | 63.7 | 59.2 | **31.3** | 1.89× | 0.71 → 0.90 → 0.77 → **0.63** |
| **antialiased** | 29.19 / 0.876 / 0.132 | 29.25 / 0.877 / 0.133 | +0.06 | 3.19 GB | **1.84 GB** | 146.5 | 144.6 | 108.9 | 74.1 | 74.2 | 65.9 | 59.9 | **30.8** | 1.94× | 0.82 → 1.00 → 0.79 → **0.75** |
| **mcmc (1 mill)** | 29.45 / 0.882 / 0.131 | 29.49 / 0.882 / 0.130 | +0.04 | 1.14 GB | **0.60 GB** | 112.0 | 112.0 | 83.6 | 64.4 | 61.6 | 57.3 | 53.9 | **30.5** | 1.76× | 0.70 → 0.82 → 0.80 → **0.64** |
| **mcmc (2 mill)** | 29.80 / 0.890 / 0.115 | 29.85 / 0.890 / 0.115 | +0.05 | 2.24 GB | **1.09 GB** | 156.1 | 156.4 | 134.7 | 97.4 | 95.3 | 88.3 | 85.0 | **48.5** | 1.75× | 1.02 → 1.15 → 1.06 → **0.90** |
| **mcmc (3 mill)** | 29.97 / 0.894 / 0.109 | 29.96 / 0.894 / 0.109 | -0.01 | 3.55 GB | **1.57 GB** | 210.2 | 210.4 | 187.7 | 127.6 | 126.6 | 117.5 | 115.1 | **65.7** | 1.75× | 1.30 → 1.49 → 1.28 → **1.13** |
| **absgrad & antialiased** | 29.31 / 0.884 / 0.116 | 29.31 / 0.885 / 0.116 | 0.00 | 2.59 GB | **1.52 GB** | 139.3 | 139.3 | 105.6 | 70.9 | 71.6 | 63.6 | 59.0 | **31.2** | 1.89× | 0.71 → 0.95 → 0.74 → **0.62** |
| **mcmc & antialiased** | 29.49 / 0.882 / 0.133 | 29.48 / 0.882 / 0.133 | -0.01 | 1.18 GB | **0.60 GB** | 112.3 | 111.5 | 84.2 | 64.6 | 62.2 | 57.0 | 54.2 | **30.8** | 1.76× | 0.71 → 0.83 → 0.79 → **0.64** |
| **2DGS (no reg.)** | 28.97 / 0.871 / 0.137 | 28.95 / 0.871 / 0.137 | -0.02 | 2.29 GB | **1.43 GB** | 184.5 | 162.3 | 131.4 | 106.5 | 98.2 | 83.6 | 63.3 | **34.8** | 1.82× | 0.89 → 0.91 → 0.71 → **0.57** |
| **2DGS (normal + dist. reg.)** | 28.14 / 0.855 / 0.172 | 28.13 / 0.855 / 0.172 | -0.01 | 2.44 GB | **1.55 GB** | 191.8 | 169.7 | 151.0 | 130.1 | 110.8 | 86.9 | 78.6 | **42.3** | 1.86× | 1.02 → 1.01 → 0.81 → **0.68** |

> † `v0.1.6` (`001de37`) enabled the persistent compilation cache starting empty, and `v0.1.1`–`v0.1.5` compiled every kernel in every run. ‡ The 3DGS rows of `v0.1.8` were measured with `v0.1.7`, whose 3DGS kernels are the same. `v0.1.8` and `v0.2.1` use the pre-warmed default compilation cache (`~/.cache/splatax/jax`). `v0.2.1` lowers the total pure training time of all 70 runs from `80.6 min` to **`44.1 min`** (**1.83×** faster than `v0.1.8`, **10.20×** faster than `gsplat 1.6.0`) and the peak memory of every configuration by 37% to 56%. Per-scene speedups over `gsplat 1.6.0` span **8.50×–16.41×** for default 3DGS, **10.23×–17.48×** for 2DGS (no reg.), and **9.45×–16.50×** for 2DGS (normal + dist. reg.). Per-configuration PSNR moves by `-0.12` to `+0.06 dB`. The SSIM is that of TorchMetrics, as in the tables above. The render time of `v0.2` is that of the public `render` with the stored parameters, which activates the scales and opacities in every frame. The script of `v0.1` had activated them beforehand. In `v0.2.2`, one kernel does the activations, the projection, and the spherical harmonics colors. `v0.2.3` learns whether the reserved memory was enough before the image is ready, and no longer waits for this flag and its copy. The times of both were measured with the same script on the same idle GPU: with the models of `v0.2.1` in this table for the default settings and 2DGS, and with models trained again with the same settings for the others, which had not been kept. Each view is rendered only once, so a single measurement varies: at the same time as `v0.2.3`, `v0.2.2` took 0.85 ms with the default settings (0.82 ms at its release), 0.71 ms with 2DGS (0.71 ms at its release), 0.81 ms with regularized 2DGS (0.81 ms at its release). The Room scene of `antialiased` took 1.36 ms while other programs raised the load of the CPU from 2 to 7; the other six scenes take 0.65 ms on average, and 0.81 ms with `v0.2.2`.

---

## 7-Scene 3DGS Fused Inference (`splatax.inference`, Pallas vs. CuTe)

Measured across all validation cameras of all 7 Mip-NeRF 360 scenes using the `v0.1.7` `default` 30k checkpoints on the same RTX 5090 (balanced alternating `pallas, cute, cute, pallas` trials; 15-pass per-view median averaged over each scene's validation split):

| Config | Pallas (ms/frame) ↓ | Pallas FPS ↑ | CuTe (ms/frame) ↓ | CuTe FPS ↑ | Pallas vs. CuTe | Val PSNR (Pallas / CuTe) | Min Cross-Backend PSNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `none/ts16` | **0.500** | **2,001** | 0.614 | 1,628 | **1.23×** | 29.18 / 29.18 dB | 75.33 dB |
| `none/ts8` | **0.500** | **2,000** | 0.695 | 1,440 | **1.39×** | 29.18 / 29.18 dB | 75.33 dB |
| `32b/ts16` | **0.477** | **2,094** | 0.585 | 1,708 | **1.23×** | 29.16 / 29.16 dB | 75.25 dB |
| `32b/ts8` | **0.477** | **2,096** | 0.664 | 1,505 | **1.39×** | 29.16 / 29.16 dB | 75.25 dB |
| `16b/ts16` | **0.461** | **2,168** | 0.573 | 1,745 | **1.24×** | 28.55 / 28.55 dB | 75.26 dB |
| `16b/ts8` | **0.461** | **2,168** | 0.653 | 1,530 | **1.42×** | 28.55 / 28.55 dB | 75.26 dB |

> Per scene under `16b/ts16` / `16b/ts8`, Pallas reaches **`0.342–0.343 ms` (`2,914–2,925 FPS`)** on `bonsai` (1.38M GS @ `1559×1039`), **`0.387–0.389 ms` (`2,573–2,583 FPS`)** on `room`, **`0.535 ms` (`1,867–1,869 FPS`)** on `garden` (4.31M GS @ `1297×840`), and **`0.591 ms` (`1,692 FPS`)** on `bicycle` (4.96M GS @ `1236×822`, **`1.70×`** faster than CuTe's `1.007 ms` at `ts8`). `v0.1.8` also checks in every frame whether the intersection buffer was large enough, which adds about 0.01 ms per frame in the microbenchmarks.

---

## Reproducing These Results

[`examples/benchmarks/eval_m360.py`](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/eval_m360.py) trains and evaluates the `splatax` rows of the 3DGS, feature-ablation, 2DGS, and per-scene tables above. The other numbers have other sources:

- **`gsplat 1.6.0` on the RTX 5090**: `gsplat`'s own trainers at commit `512d366`, with `--data_factor 4` for the outdoor and `--data_factor 2` for the indoor scenes. The 3DGS configurations use `examples/simple_trainer.py default` or `mcmc --strategy.cap-max N`, plus `--strategy.absgrad --strategy.grow-grad2d 0.0006` and `--antialiased` where the name says so. The 2DGS configurations use `examples/simple_trainer_2dgs.py --model_type 2dgs`; the regularized one adds `--normal_loss --dist_loss` and needs the one-line fix described below its table. This repository contains neither the fix nor the script that started these runs.
- **TITAN RTX and RTX 4090**: results published by `gsplat`.
- **Earlier `splatax` versions**: `eval_m360.py` of the release tag in question.
- **Inference table**: a separate script that is not part of this repository. [`bench_throughput.py`](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/bench_throughput.py) measures the same renderer on synthetic scenes.

LPIPS uses the pretrained AlexNet weights of the `lpips` package, which have to be exported once. The export needs PyTorch, which `--with lpips` provides for this one command:

```bash
uv run --with lpips python -c "from splatax.metrics import export_torch_lpips_weights as export; print(export('alex'))"
```

The weights are stored in `~/.cache/splatax/lpips_alex.npz` (or `$XDG_CACHE_HOME/splatax/lpips_alex.npz`); `SPLATAX_LPIPS_ALEX_WEIGHTS` can name another file. `eval_m360.py --mode run-configs` stops before the first training run if they are missing. `--lpips-backend gabor` works without them, but its values are not comparable with those in the tables.

Since `v0.1.6` the script keeps compiled kernels in a persistent JAX cache (`$XDG_CACHE_HOME/splatax/jax` or `~/.cache/splatax/jax`); pass `--no-compilation-cache` to compile every kernel in every run, as earlier versions did.

The training times above were measured with a compilation cache that was filled beforehand. The warm-up script, [`examples/benchmarks/warm_cache.py`](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/warm_cache.py), trains each configuration and scene with the same settings until 500 steps after densification ends, so the timed runs that follow compile very little. With an empty cache, other threads compile most of the programs while the training goes on:

```bash
# 0. Fill the compilation cache (affects only the training times; can be skipped)
XLA_PYTHON_CLIENT_PREALLOCATE=false SPLATAX_BACKEND=pallas uv run python examples/benchmarks/warm_cache.py \
  --data-root /path/to/MipNerf360

# 1. Run 3DGS Default (7k & 30k across all 7 Mip-NeRF 360 scenes; pass --no-prefer-png for legacy JPEG)
XLA_PYTHON_CLIENT_PREALLOCATE=false SPLATAX_BACKEND=pallas uv run python examples/benchmarks/eval_m360.py \
  --mode run-configs --configs default \
  --data-root /path/to/MipNerf360 --out-dir results/m360_eval

# 2. Run the entire 70-run suite (3DGS Default + 7 Feature Ablations + 2DGS No-Reg & Reg)
XLA_PYTHON_CLIENT_PREALLOCATE=false SPLATAX_BACKEND=pallas uv run python examples/benchmarks/eval_m360.py \
  --mode run-configs --skip-existing \
  --data-root /path/to/MipNerf360 --out-dir results/m360_eval

# 3. Print the tables again from the saved JSON stats, next to the results published by gsplat
uv run python examples/benchmarks/eval_m360.py \
  --mode report --out-dir results/m360_eval
```
