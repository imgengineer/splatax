[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax v0.1.2` (`SPLATAX_BACKEND=pallas`, fast default non-deterministic mode `deterministic=False`, i.e., the standalone Pallas Mosaic GPU backend)** and the comparison baseline **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) and `v0.1.1` (same PNG protocol) are retained alongside for continuity.

- **Total pure training time (63 valid 30k runs, 9×7)**: `gsplat 1.6.0` **6.52 h (391.0 min)** vs. `splatax v0.1.2` **2.57 h (154.4 min)** → **2.53× overall speedup** (all 70 `splatax` runs finish in **2.90 h / 174.2 min**, **6.0 min** faster than `v0.1.1`).
- **Quality & VRAM**: `splatax` **achieves higher PSNR than `gsplat 1.6.0` on 5 of 9 valid configurations** (up to **+0.07 dB**), **matches or exceeds its SSIM on 8 of 9**, and lowers peak GPU memory by **6.0%–35.4%** on every configuration.

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.1.2-7k`** *(RTX 5090, PNG)* | 27.21 | 0.837 | 0.197 | **2.12** *(-40.2%)* | **0m37s *(37.0 s, 1.96×)*** | 2.04 | — |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.1.2-30k`** *(RTX 5090, PNG)* | 29.21 | **0.879** | 0.130 | **2.99** *(-35.1%)* | **2m29s *(149.1 s, 2.68×)*** | 2.76 | **1.73** *(3.77×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax v0.1.2` trains **2.68× faster** than `gsplat 1.6.0` at 30k (`2m29s` vs. `6m39s`), uses **35.1% less peak GPU memory** (`2.99 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **3.77× faster** (**1.73 ms/img** / 579 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,016 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.21 | **29.25** | **0.879** | 0.879 | 0.130 | **0.124** | 2,759,723 | 3,079,870 | **2.99** | 4.61 | **2.48** | 6.66 | **2.68×** |
| **absgrad** | 29.19 | **29.27** | **0.885** | 0.883 | 0.116 | **0.115** | 2,274,008 | 2,312,919 | **2.40** | 3.50 | **2.29** | 6.03 | **2.63×** |
| **antialiased** | 29.14 | **29.28** | 0.877 | **0.878** | 0.133 | **0.126** | 3,083,463 | 3,237,670 | **3.12** | 4.84 | **2.41** | 6.64 | **2.76×** |
| **mcmc (1 mill)** | **29.46** | 29.44 | **0.884** | 0.881 | **0.130** | 0.130 | 1,000,000 | 1,000,000 | **1.23** | 1.33 | **1.87** | 4.34 | **2.32×** |
| **mcmc (2 mill)** | **29.80** | 29.77 | **0.892** | 0.889 | **0.115** | 0.115 | 2,000,000 | 2,000,000 | **2.32** | 2.55 | **2.61** | 6.22 | **2.39×** |
| **mcmc (3 mill)** | **29.99** | 29.92 | **0.895** | 0.892 | **0.109** | 0.109 | 3,000,000 | 3,000,000 | **3.56** | 3.79 | **3.51** | 8.10 | **2.31×** |
| **absgrad & antialiased** | **29.27** | 29.25 | **0.886** | 0.884 | 0.117 | **0.115** | 2,491,819 | 2,396,249 | **2.65** | 3.62 | **2.32** | 6.08 | **2.62×** |
| **mcmc & antialiased** | **29.47** | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.24** | 1.34 | **1.86** | 4.36 | **2.35×** |

Across all 8 3DGS configs on the same RTX 5090, `splatax v0.1.2` trains **2.31×–2.76× faster** and uses **6.0%–35.4% less peak VRAM** than `gsplat 1.6.0`, **exceeding PSNR on 5 of 8 configs** (`mcmc (3 mill)` reaches **29.99 dB / 0.895 SSIM**, **+0.07 dB**) and **matching or exceeding SSIM on 7 of 8**.

### Training Memory and Time (3DGS Default)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **2.88** | **1.34** | **1.14** | **3.37** | **1.49** | **1.31** | **3.32** | **2.12** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **4.86** | **1.55** | **1.33** | **4.91** | **1.87** | **1.49** | **4.92** | **2.99** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **38.3** | **33.8** | **33.1** | **44.6** | **36.2** | **33.2** | **39.5** | **37.0** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **187.7** | **129.1** | **132.3** | **195.1** | **129.4** | **124.3** | **145.7** | **149.1** |

### Per-Scene Metrics (3DGS Default, Same-GPU RTX 5090, PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 24.04 | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | **24.07** | 29.23 | 27.18 | 26.28 | 28.74 | 29.07 | 25.87 | 27.21 |
| `gsplat 1.6.0-30k` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | 31.65 | **26.86** | **29.25** |
| **`splatax-30k`** | **25.68** | 32.07 | 29.12 | 27.63 | 31.41 | **31.70** | 26.85 | 29.21 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | **0.928** | 0.887 | **0.838** | **0.910** | 0.903 | **0.737** | **0.841** |
| **`splatax-7k`** | 0.681 | 0.920 | **0.889** | 0.835 | 0.901 | **0.904** | 0.732 | 0.837 |
| `gsplat 1.6.0-30k` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | 0.928 | 0.782 | 0.879 |
| **`splatax-30k`** | **0.775** | 0.945 | **0.917** | **0.872** | 0.934 | 0.928 | 0.782 | 0.879 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | **0.191** | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.316 | 0.159 | 0.193 | 0.125 | 0.133 | 0.206 | 0.250 | 0.197 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.174 | 0.119 | 0.143 | 0.075 | 0.086 | 0.159 | 0.152 | 0.130 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 2.96 | 1.22 | 0.96 | 3.29 | 1.56 | 1.00 | 3.26 | 2.04 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.95 | 1.37 | 1.17 | 4.33 | 1.73 | 1.38 | 4.39 | 2.76 |

> **Protocol Note**: Both libraries run on an idle single **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `packed=False`, `cache_images=False`, `num_workers=4`, `seed=42`, outdoor `factor=4` / indoor `factor=2` lossless `PIL.Image.BICUBIC` `images_{f}_png`, `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` uses PyTorch `2.15.0+cu132`, `fused-ssim==1.0.0` compiled locally for `sm_120` (reducing 720p SSIM from `1.23 ms` to `0.226 ms`), and `torch.optim.Adam(..., fused=True)`; `splatax v0.1.2` uses `SPLATAX_BACKEND=pallas` (fast default non-deterministic mode `deterministic=False`). Metrics are cross-checked on CPU against `torchmetrics` (`ΔPSNR < 6e-6 dB`, `ΔLPIPS_alex < 1e-8`, `ΔSSIM = +0.002`).
>
> **Run-to-run variance**: Each table cell is a single run (`seed=42`); parallel GPU float atomic accumulation is not bitwise deterministic.

---

## 2DGS

Evaluated with `prune_opa=0.05`, `near_plane=0.2`, `far_plane=200.0`; the regularized mode enables `normal_loss_weight=0.05` after iteration 7,000 and `dist_loss_weight=0.01` after iteration 3,000.

### No Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s *(1336 s)* | 1.93 |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 28.76 | 0.867 | 0.145 | 3.70 | 15m44s *(944 s)* | 1.90 |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.04** | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* | 1.85 |
| **`splatax v0.1.2-30k`** *(RTX 5090, PNG)* | 29.02 | **0.874** | 0.135 | **2.52** *(-26.8%)* | **2m42s *(162.3 s, 2.75×)*** | 2.12 |

### Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 8.54* | 0.022* | 0.976* | 1.61* | 4m29s* *(268.6 s)* | 0.85* |
| **`splatax v0.1.2-30k`** *(RTX 5090, PNG)* | **28.70** | **0.872** | **0.138** | **2.58** | **2m50s *(169.7 s)*** | 2.13 |

> \* With `--normal_loss --dist_loss` passed to `simple_trainer_2dgs.py`, `gsplat 1.6.0` diverged to `5.70–11.41 dB` on all 7 scenes between steps 1,000 and 2,000 (while both `normal_lambda` and `dist_lambda` were still `0.0`); `2dgs_noreg` converged normally in the same environment (7-scene mean `29.04 dB`).

### 2DGS No-Regularization Per-Scene Breakdown (Same-GPU RTX 5090)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **5.28** | **1.31** | **1.20** | **3.27** | **1.23** | **1.31** | **4.05** | **2.52** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **247.2** | **132.2** | **137.4** | **181.2** | **136.5** | **132.8** | **168.9** | **162.3** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| **`splatax-30k`** | **25.50** | 32.04 | **28.92** | 27.36 | 31.24 | 31.39 | 26.70 | 29.02 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| **`splatax-30k`** | **0.769** | **0.946** | **0.911** | **0.863** | **0.930** | **0.927** | 0.775 | **0.874** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | **0.171** | 0.122 | 0.153 | **0.081** | 0.092 | 0.161 | 0.164 | 0.135 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 4.44 | 1.00 | 0.73 | 3.07 | 0.87 | 0.97 | 3.76 | 2.12 |

### 2DGS Normal + Distortion Reg. Per-Scene Breakdown (Same-GPU RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.32 | 31.48 | 28.64 | 27.17 | 30.79 | 30.81 | 26.68 | 28.70 |
| **`splatax` SSIM ↑** | 0.765 | 0.942 | 0.909 | 0.860 | 0.927 | 0.924 | 0.774 | 0.872 |
| **`splatax` LPIPS ↓** | 0.174 | 0.126 | 0.155 | 0.083 | 0.095 | 0.166 | 0.168 | 0.138 |
| **`splatax` Time (s) ↓** | 257.1 | 138.0 | 137.9 | 195.2 | 136.4 | 134.5 | 188.8 | 169.7 |
| **`splatax` Mem (GB) ↓** | 5.30 | 1.35 | 1.21 | 3.28 | 1.28 | 1.36 | 4.31 | 2.58 |
| **`splatax` #GS (M)** | 4.38 | 1.04 | 0.74 | 2.92 | 0.90 | 1.01 | 3.96 | 2.13 |
| `gsplat 1.6.0` PSNR\* | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |

---

## All 10 Configurations Per-Scene Summary (30k, Same-GPU RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | 31.65 | **26.86** | **29.25** |
| `default settings` | **`splatax`** | **25.68** | 32.07 | 29.12 | 27.63 | 31.41 | **31.70** | 26.85 | 29.21 |
| `absgrad` | `gsplat 1.6` | 25.70 | **31.81** | 29.12 | **27.83** | **31.56** | 31.74 | 27.09 | **29.27** |
| `absgrad` | **`splatax`** | **25.88** | 31.40 | **29.18** | 27.81 | 31.06 | **31.76** | **27.20** | 29.19 |
| `antialiased` | `gsplat 1.6` | 25.63 | **32.33** | **29.25** | **27.62** | 31.49 | **31.80** | **26.84** | **29.28** |
| `antialiased` | **`splatax`** | **25.66** | 32.31 | 28.91 | 27.15 | **31.60** | 31.59 | 26.77 | 29.14 |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | **32.74** | 29.50 | **27.31** | **31.69** | 32.33 | 26.96 | 29.44 |
| `mcmc (1 mill)` | **`splatax`** | **25.63** | 32.69 | **29.61** | 27.20 | 31.56 | **32.50** | **27.04** | **29.46** |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | **32.15** | 32.54 | **27.21** | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.92** | **33.20** | **29.82** | 27.67 | 32.13 | **32.73** | 27.13 | **29.80** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | **33.38** | 29.84 | **27.95** | 32.40 | 32.69 | 27.30 | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.05** | 33.33 | **29.87** | 27.89 | **32.50** | **32.91** | **27.35** | **29.99** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | **31.96** | 29.24 | 27.72 | 31.31 | **31.72** | 27.03 | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.92** | 31.81 | **29.35** | 27.72 | **31.50** | 31.55 | **27.05** | **29.27** |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | **32.89** | 29.59 | **27.21** | **31.82** | 32.35 | **26.82** | 29.46 |
| `mcmc & antialiased` | **`splatax`** | **25.61** | 32.87 | **29.67** | 27.04 | 31.65 | **32.67** | 26.76 | **29.47** |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| `2DGS (no reg.)` | **`splatax`** | **25.50** | 32.04 | **28.92** | 27.36 | 31.24 | 31.39 | 26.70 | 29.02 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.32** | **31.48** | **28.64** | **27.17** | **30.79** | **30.81** | **26.68** | **28.70** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | 0.928 | 0.782 | 0.879 |
| `default settings` | **`splatax`** | **0.775** | 0.945 | **0.917** | **0.872** | 0.934 | 0.928 | 0.782 | 0.879 |
| `absgrad` | `gsplat 1.6` | 0.790 | **0.943** | 0.917 | 0.874 | **0.933** | 0.931 | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.798** | 0.942 | **0.918** | **0.877** | 0.931 | **0.933** | **0.798** | **0.885** |
| `antialiased` | `gsplat 1.6` | **0.774** | 0.944 | **0.916** | **0.868** | 0.933 | 0.928 | **0.782** | **0.878** |
| `antialiased` | **`splatax`** | 0.773 | **0.946** | 0.912 | 0.866 | **0.935** | 0.928 | 0.780 | 0.877 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | 0.855 | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.780** | **0.954** | **0.926** | **0.857** | **0.937** | **0.940** | **0.793** | **0.884** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | 0.870 | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.797** | 0.957 | **0.929** | **0.871** | **0.941** | **0.942** | **0.804** | **0.892** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.804** | **0.959** | **0.930** | **0.877** | **0.942** | **0.943** | **0.810** | **0.895** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | **0.949** | 0.917 | 0.873 | 0.934 | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.799** | 0.945 | **0.919** | **0.876** | **0.935** | 0.932 | **0.796** | **0.886** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | 0.853 | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.779** | 0.954 | **0.926** | **0.855** | **0.937** | **0.940** | **0.790** | **0.883** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.769** | **0.946** | **0.911** | **0.863** | **0.930** | **0.927** | 0.775 | **0.874** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.004* | 0.033* | 0.029* | 0.003* | 0.016* | 0.066* | 0.008* | 0.022* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.765** | **0.942** | **0.909** | **0.860** | **0.927** | **0.924** | **0.774** | **0.872** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.174 | 0.119 | 0.143 | 0.075 | 0.086 | 0.159 | 0.152 | 0.130 |
| `absgrad` | `gsplat 1.6` | **0.130** | **0.112** | 0.138 | **0.069** | 0.084 | **0.140** | 0.128 | **0.115** |
| `absgrad` | **`splatax`** | 0.132 | 0.115 | **0.137** | 0.070 | 0.084 | 0.143 | **0.127** | 0.116 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | 0.085 | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.182 | 0.119 | 0.144 | 0.084 | 0.085 | 0.160 | 0.155 | 0.133 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | **0.106** | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | 0.130 |
| `mcmc (1 mill)` | **`splatax`** | 0.188 | 0.107 | 0.130 | 0.105 | **0.086** | 0.133 | 0.165 | 0.130 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | **0.099** | 0.121 | **0.085** | 0.081 | **0.125** | 0.139 | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.155 | 0.100 | **0.120** | 0.087 | **0.079** | 0.127 | 0.139 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.141 | **0.096** | 0.117 | **0.078** | 0.078 | **0.124** | 0.128 | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.141 | 0.097 | **0.116** | 0.079 | **0.077** | 0.125 | 0.128 | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | 0.136 | **0.072** | 0.083 | **0.139** | 0.129 | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.136 | 0.115 | 0.136 | 0.073 | 0.083 | 0.145 | 0.129 | 0.117 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | 0.129 | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.194 | 0.107 | 0.129 | 0.112 | **0.086** | 0.134 | 0.170 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | **0.171** | 0.122 | 0.153 | **0.081** | 0.092 | 0.161 | 0.164 | 0.135 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.999* | 0.913* | 0.981* | 1.052* | 1.014* | 0.895* | 0.975* | 0.976* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.174** | **0.126** | **0.155** | **0.083** | **0.095** | **0.166** | **0.168** | **0.138** |

### Peak Training Memory (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **4.86** | **1.55** | **1.33** | **4.91** | **1.87** | **1.49** | **4.92** | **2.99** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **4.99** | **1.25** | **1.14** | **2.99** | **1.54** | **1.50** | **3.42** | **2.40** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **5.80** | **1.46** | **1.32** | **4.91** | **1.86** | **1.48** | **5.04** | **3.12** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | 1.36 | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **1.22** | **1.21** | **1.24** | **1.20** | **1.21** | 1.36 | **1.21** | **1.23** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **2.16** | **2.55** | **2.56** | **2.16** | **2.13** | **2.52** | **2.16** | **2.32** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | **3.80** | 3.99 | 3.66 | 3.84 | **3.86** | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **3.28** | 4.23 | **3.28** | **3.27** | **3.26** | 4.31 | **3.29** | **3.56** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **5.64** | **1.21** | **1.14** | **3.47** | **1.68** | **1.56** | **3.86** | **2.65** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **1.22** | **1.20** | **1.21** | **1.22** | **1.23** | 1.38 | **1.21** | **1.24** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **5.28** | **1.31** | **1.20** | **3.27** | **1.23** | **1.31** | **4.05** | **2.52** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.85* | 1.82* | 1.68* | 3.13* | 1.89* | 1.59* | 0.32* | 1.61* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **5.30** | **1.35** | **1.21** | **3.28** | **1.28** | **1.36** | **4.31** | **2.58** |

### Pure Training Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **187.7** | **129.1** | **132.3** | **195.1** | **129.4** | **124.3** | **145.7** | **149.1** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **180.8** | **125.2** | **128.2** | **144.0** | **131.8** | **124.4** | **127.3** | **137.4** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **184.1** | **130.5** | **133.2** | **168.4** | **128.1** | **124.1** | **144.2** | **144.6** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **83.3** | **128.8** | **133.9** | **95.5** | **131.6** | **124.6** | **86.5** | **112.0** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **126.0** | **180.9** | **195.6** | **124.2** | **184.6** | **152.6** | **130.9** | **156.4** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **167.9** | **242.3** | **258.2** | **173.3** | **258.7** | **197.5** | **174.7** | **210.4** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **185.9** | **125.4** | **130.1** | **144.1** | **131.4** | **123.7** | **134.4** | **139.3** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **84.5** | **128.6** | **131.1** | **95.4** | **130.1** | **123.9** | **86.8** | **111.5** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **247.2** | **132.2** | **137.4** | **181.2** | **136.5** | **132.8** | **168.9** | **162.3** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 179.3* | 294.9* | 305.2* | 322.7* | 299.1* | 287.8* | 191.1* | 268.6* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **257.1** | **138.0** | **137.9** | **195.2** | **136.4** | **134.5** | **188.8** | **169.7** |

---

## Same-Protocol Comparison with `v0.1.1` (PNG: `v0.1.1` → `v0.1.2`)

| Config | `v0.1.1` PSNR / SSIM / LPIPS | `v0.1.2` PSNR / SSIM / LPIPS | Δ PSNR | `v0.1.1` Mem | `v0.1.2` Mem | `v0.1.1` Time (s) | `v0.1.2` Time (s) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.20 / 0.879 / 0.130 | 29.21 / 0.879 / 0.130 | +0.01 | 3.00 GB | **2.99** GB | 151.6 | **149.1** | 1.02× |
| **absgrad** | 29.30 / 0.886 / 0.116 | 29.19 / 0.885 / 0.116 | -0.11 | 2.44 GB | **2.40** GB | 139.9 | **137.4** | 1.02× |
| **antialiased** | 29.18 / 0.878 / 0.132 | 29.14 / 0.877 / 0.133 | -0.04 | **3.11** GB | 3.12 GB | 146.5 | **144.6** | 1.01× |
| **mcmc (1 mill)** | 29.46 / 0.883 / 0.131 | 29.46 / 0.884 / 0.130 | +0.00 | 1.23 GB | 1.23 GB | 112.0 | 112.0 | 1.00× |
| **mcmc (2 mill)** | 29.83 / 0.892 / 0.115 | 29.80 / 0.892 / 0.115 | -0.03 | **2.31** GB | 2.32 GB | **156.1** | 156.4 | 1.00× |
| **mcmc (3 mill)** | 29.97 / 0.895 / 0.109 | 29.99 / 0.895 / 0.109 | +0.02 | **3.55** GB | 3.56 GB | **210.2** | 210.4 | 1.00× |
| **absgrad & antialiased** | 29.37 / 0.887 / 0.116 | 29.27 / 0.886 / 0.117 | -0.10 | **2.53** GB | 2.65 GB | 139.3 | 139.3 | 1.00× |
| **mcmc & antialiased** | 29.51 / 0.883 / 0.133 | 29.47 / 0.883 / 0.133 | -0.04 | 1.24 GB | 1.24 GB | 112.3 | **111.5** | 1.01× |
| **2DGS (no reg.)** | 29.02 / 0.874 / 0.135 | 29.02 / 0.874 / 0.135 | -0.00 | 2.54 GB | **2.52** GB | 184.5 | **162.3** | 1.14× |
| **2DGS (normal + dist. reg.)** | 28.71 / 0.871 / 0.138 | 28.70 / 0.872 / 0.138 | -0.02 | 2.61 GB | **2.58** GB | 191.8 | **169.7** | 1.13× |

> Under the identical streaming lossless PNG protocol (`cache_images=False`, `num_workers=4`, `deterministic=False`), small indoor 3DGS scenes are mostly limited by host-side PNG decoding and remain flat or slightly faster; **2DGS (no reg.) speeds up by `1.14×` (`184.5 → 162.3 s`, with `bicycle` dropping `327.9 → 247.2 s`, `-24.6%`), and 2DGS (normal + dist. reg.) speeds up by `1.13×` (`191.8 → 169.7 s`)**. Per-scene speedups over `gsplat 1.6.0` span **2.26×–3.23×** for default 3DGS and **2.54×–3.15×** for 2DGS (no reg.). Small per-config PSNR differences reflect normal single-run non-deterministic variance.

---

## Reproducing These Results

All `splatax v0.1.2` tables above can be reproduced with [`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py):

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
