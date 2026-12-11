[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax main` (post-`v0.1.2` development tip; `SPLATAX_BACKEND=pallas`, fast default non-deterministic mode `deterministic=False`, i.e., the standalone Pallas Mosaic GPU backend; latest tagged release remains `v0.1.2`)** and the comparison baseline **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) plus `v0.1.1` and `v0.1.2` (same PNG protocol) are retained alongside for continuity.

- **Total pure training time (63 valid 30k runs, 9×7)**: `gsplat 1.6.0` **6.52 h (391.0 min)** vs. `splatax main` **2.05 h (123.3 min)** → **3.17× overall speedup** (**31.1 min** / `-20.1%` faster than `v0.1.2`'s 2.57 h; all 70 `splatax` runs finish in **2.35 h / 140.9 min**, **33.3 min** faster than `v0.1.2`).
- **Quality & VRAM**: `splatax` **matches or exceeds `gsplat 1.6.0`'s PSNR on 4 of 9 valid configurations** (3 strictly higher, up to **+0.07 dB**; remaining configs within `0.01–0.15 dB`), **matches or exceeds its SSIM on 7 of 9**, and lowers peak GPU memory by **6.1%–34.5%** on every configuration.

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax main-7k`** *(RTX 5090, PNG)* | 27.24 | 0.839 | 0.194 | **2.15** *(-39.3%)* | **0m27s *(27.2 s, 2.67×)*** | 2.07 | **0.90** |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax main-30k`** *(RTX 5090, PNG)* | 29.10 | 0.878 | 0.130 | **3.05** *(-33.8%)* | **1m55s *(115.2 s, 3.47×)*** | 2.80 | **1.10** *(5.91×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax main` trains **3.47× faster** than `gsplat 1.6.0` at 30k (`1m55s` vs. `6m39s`), uses **33.8% less peak GPU memory** (`3.05 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **5.91× faster** (**1.10 ms/img** / 907 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,423 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.10 | **29.25** | 0.878 | **0.879** | 0.130 | **0.124** | 2,799,235 | 3,079,870 | **3.05** | 4.61 | **1.92** | 6.66 | **3.47×** |
| **absgrad** | 29.22 | **29.27** | **0.885** | 0.883 | 0.117 | **0.115** | 2,283,301 | 2,312,919 | **2.48** | 3.50 | **1.75** | 6.03 | **3.44×** |
| **antialiased** | 29.17 | **29.28** | 0.877 | **0.878** | 0.133 | **0.126** | 3,072,174 | 3,237,670 | **3.17** | 4.84 | **1.82** | 6.64 | **3.66×** |
| **mcmc (1 mill)** | 29.43 | **29.44** | **0.883** | 0.881 | 0.131 | **0.130** | 1,000,000 | 1,000,000 | **1.21** | 1.33 | **1.39** | 4.34 | **3.11×** |
| **mcmc (2 mill)** | **29.84** | 29.77 | **0.892** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **2.32** | 2.55 | **2.25** | 6.22 | **2.77×** |
| **mcmc (3 mill)** | **29.97** | 29.92 | **0.895** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **3.56** | 3.79 | **3.13** | 8.10 | **2.59×** |
| **absgrad & antialiased** | 29.25 | 29.25 | **0.885** | 0.884 | 0.116 | **0.115** | 2,463,433 | 2,396,249 | **2.59** | 3.62 | **1.76** | 6.08 | **3.45×** |
| **mcmc & antialiased** | 29.45 | **29.46** | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.23** | 1.34 | **1.40** | 4.36 | **3.11×** |

Across all 8 3DGS configurations, `splatax main` trains **2.59×–3.66× faster** than `gsplat 1.6.0` on the same GPU while cutting peak VRAM by **6.1%–34.5%**; it matches or exceeds PSNR on **3 of 8** (2 strictly higher; `mcmc (3 mill)` reaches **29.97 dB / 0.895 SSIM**, **+0.05 dB** ahead) and matches or exceeds SSIM on **6 of 8**.

### Training Memory & Time (3DGS Default)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **2.84** | **1.43** | **1.19** | **3.36** | **1.52** | **1.36** | **3.35** | **2.15** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **4.93** | **1.60** | **1.41** | **4.90** | **1.91** | **1.63** | **4.96** | **3.05** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **32.9** | **19.8** | **16.9** | **40.4** | **27.9** | **18.3** | **34.1** | **27.2** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **166.4** | **72.3** | **76.9** | **177.4** | **113.6** | **72.8** | **126.9** | **115.2** |

### Reproduction Metrics (3DGS Default, Same RTX 5090, PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **24.04** | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | 24.03 | 29.37 | 27.29 | 26.29 | 28.82 | 29.04 | 25.84 | 27.24 |
| `gsplat 1.6.0-30k` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | 31.65 | 26.86 | **29.25** |
| **`splatax-30k`** | **25.64** | 31.30 | 29.13 | 27.61 | 31.43 | **31.70** | **26.88** | 29.10 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | **0.928** | 0.887 | **0.838** | 0.910 | 0.903 | **0.737** | **0.841** |
| **`splatax-7k`** | 0.681 | 0.924 | **0.889** | 0.835 | **0.911** | 0.903 | 0.732 | 0.839 |
| `gsplat 1.6.0-30k` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | 0.928 | 0.782 | **0.879** |
| **`splatax-30k`** | **0.775** | 0.936 | **0.917** | **0.872** | 0.934 | 0.928 | 0.782 | 0.878 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | 0.191 | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.317 | 0.152 | 0.191 | 0.125 | 0.118 | 0.207 | 0.249 | 0.194 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.173 | 0.124 | 0.143 | 0.075 | 0.086 | 0.160 | 0.152 | 0.130 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 2.94 | 1.23 | 0.96 | 3.30 | 1.56 | 1.01 | 3.48 | 2.07 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.88 | 1.39 | 1.16 | 4.34 | 1.73 | 1.39 | 4.70 | 2.80 |

> **Protocol & provenance**: Both libraries ran on the same idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `packed=False`, `cache_images=False`, `num_workers=4`, `seed=42`, and lossless `PIL.Image.BICUBIC` `images_{f}_png` (4× outdoor / 2× indoor), using `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, and `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` ran on PyTorch `2.15.0+cu132` with `fused-ssim==1.0.0` compiled locally for `sm_120` (720p SSIM reduced from `1.23 ms` to `0.226 ms`) and `torch.optim.Adam(..., fused=True)`. All 70 `splatax main` runs (8 3DGS + 2 2DGS configs) come from a single unified post-`v0.1.2` full-suite archive with `SPLATAX_BACKEND=pallas` (fast default non-deterministic mode `deterministic=False`), incorporating sub-tile/ellipse culling, OneSweep radix sort, 32-bucket LPT tile scheduling, checkpointed Split-K backward, lazy tail masking with `compact_vis` for 2DGS/3DGS inference, and zero-copy `libpng16` streaming PNG decoding with default Grain prefetching (`num_threads=4`, `prefetch_buffer_size=12`). Metrics were cross-checked on CPU against `torchmetrics` (PSNR diff `< 6e-6 dB`, AlexNet LPIPS diff `< 1e-8`, SSIM diff `+0.002`).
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
| **`splatax main-30k`** *(RTX 5090, PNG)* | **29.05** | **0.875** | 0.134 | **2.67** *(-22.5%)* | **2m11s *(131.4 s, 3.39×)*** | 2.14 | **1.49** |

### With Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 8.54* | 0.022* | 0.976* | 1.61* | 4m29s* *(268.6 s)* | 0.85* | — |
| **`splatax main-30k`** *(RTX 5090, PNG)* | **28.75** | **0.871** | **0.138** | **2.76** | **2m31s *(151.0 s)*** | 2.14 | **1.49** |

> \* In `gsplat 1.6.0`, `simple_trainer_2dgs.py` with `--normal_loss --dist_loss` diverged on all 7 scenes to `5.70–11.41 dB` between steps 1,000 and 2,000 (while both loss weights were still `0.0`); `2dgs_noreg` converged normally in the same environment (`29.04 dB` mean).

### 2DGS No-Regularization Per-Scene Breakdown (Same RTX 5090)

#### Training Memory (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **5.47** | **1.40** | **1.27** | **3.38** | **1.34** | **1.43** | **4.39** | **2.67** |

#### Training Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **214.4** | **99.5** | **91.0** | **159.2** | **105.6** | **96.3** | **154.2** | **131.4** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | 32.11 | **28.91** | **27.43** | **31.32** | **31.48** | 26.74 | 29.04 |
| **`splatax-30k`** | **25.49** | 32.11 | 28.88 | 27.33 | 31.31 | 31.44 | **26.78** | **29.05** |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| **`splatax-30k`** | **0.768** | **0.946** | **0.911** | **0.863** | **0.930** | **0.927** | **0.778** | **0.875** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | **0.171** | 0.121 | 0.152 | **0.081** | 0.092 | 0.161 | 0.161 | 0.134 |

#### #GS (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 4.63 | 1.00 | 0.73 | 2.96 | 0.86 | 0.97 | 3.85 | 2.14 |

### 2DGS Normal + Distortion Reg. Per-Scene Breakdown (Same RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.35 | 31.52 | 28.66 | 27.17 | 30.90 | 31.03 | 26.60 | 28.75 |
| **`splatax` SSIM ↑** | 0.765 | 0.943 | 0.909 | 0.859 | 0.927 | 0.925 | 0.772 | 0.871 |
| **`splatax` LPIPS ↓** | 0.173 | 0.126 | 0.156 | 0.084 | 0.094 | 0.165 | 0.170 | 0.138 |
| **`splatax` Time (s) ↓** | 224.4 | 117.7 | 110.5 | 182.9 | 128.3 | 117.9 | 175.4 | 151.0 |
| **`splatax` Render (ms/img) ↓** | 2.11 | 1.28 | 1.16 | 1.71 | 1.22 | 1.25 | 1.65 | 1.49 |
| **`splatax` Mem (GB) ↓** | 5.54 | 1.54 | 1.36 | 3.46 | 1.48 | 1.52 | 4.41 | 2.76 |
| **`splatax` #GS (M)** | 4.36 | 1.05 | 0.74 | 2.89 | 0.89 | 1.04 | 3.98 | 2.14 |
| `gsplat 1.6.0` PSNR\* | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |

---

## Per-Scene Summary for All 10 Configurations (30k, Same RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | 31.65 | 26.86 | **29.25** |
| `default settings` | **`splatax`** | **25.64** | 31.30 | 29.13 | 27.61 | 31.43 | **31.70** | **26.88** | 29.10 |
| `absgrad` | `gsplat 1.6` | 25.70 | 31.81 | **29.12** | **27.83** | 31.56 | **31.74** | 27.09 | **29.27** |
| `absgrad` | **`splatax`** | **25.86** | **31.84** | 28.87 | 27.40 | **31.76** | 31.58 | **27.21** | 29.22 |
| `antialiased` | `gsplat 1.6` | 25.63 | **32.33** | **29.25** | **27.62** | **31.49** | **31.80** | **26.84** | **29.28** |
| `antialiased` | **`splatax`** | **25.65** | 31.78 | 29.24 | 27.54 | 31.46 | 31.78 | 26.72 | 29.17 |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | **32.74** | 29.50 | **27.31** | **31.69** | 32.33 | 26.96 | **29.44** |
| `mcmc (1 mill)` | **`splatax`** | **25.65** | 32.71 | **29.55** | 27.18 | 31.51 | **32.41** | **27.00** | 29.43 |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | 32.15 | 32.54 | 27.21 | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.93** | **33.18** | **29.82** | 27.64 | **32.31** | **32.74** | **27.24** | **29.84** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | 33.38 | 29.84 | **27.95** | **32.40** | 32.69 | 27.30 | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.04** | 33.38 | **29.93** | 27.85 | 32.31 | **32.91** | **27.37** | **29.97** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | 31.96 | 29.24 | **27.72** | **31.31** | 31.72 | 27.03 | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.81** | **32.04** | **29.25** | 27.65 | 31.10 | **31.80** | **27.13** | 29.25 |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | 32.89 | 29.59 | **27.21** | **31.82** | 32.35 | **26.82** | **29.46** |
| `mcmc & antialiased` | **`splatax`** | **25.61** | 32.89 | 29.59 | 27.11 | 31.74 | **32.49** | 26.71 | 29.45 |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | 32.11 | **28.91** | **27.43** | **31.32** | **31.48** | 26.74 | 29.04 |
| `2DGS (no reg.)` | **`splatax`** | **25.49** | 32.11 | 28.88 | 27.33 | 31.31 | 31.44 | **26.78** | **29.05** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.35** | **31.52** | **28.66** | **27.17** | **30.90** | **31.03** | **26.60** | **28.75** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | 0.928 | 0.782 | **0.879** |
| `default settings` | **`splatax`** | **0.775** | 0.936 | **0.917** | **0.872** | 0.934 | 0.928 | 0.782 | 0.878 |
| `absgrad` | `gsplat 1.6` | 0.790 | 0.943 | **0.917** | **0.874** | 0.933 | 0.931 | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.797** | 0.943 | 0.916 | 0.872 | **0.936** | **0.933** | **0.798** | **0.885** |
| `antialiased` | `gsplat 1.6` | **0.774** | **0.944** | 0.916 | 0.868 | 0.933 | 0.928 | **0.782** | **0.878** |
| `antialiased` | **`splatax`** | 0.773 | 0.937 | **0.917** | **0.869** | **0.934** | **0.929** | 0.779 | 0.877 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | 0.855 | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.780** | **0.954** | **0.925** | **0.857** | **0.936** | **0.940** | **0.792** | **0.883** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | 0.870 | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.797** | 0.957 | **0.929** | **0.871** | **0.941** | **0.942** | **0.805** | **0.892** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.804** | **0.959** | **0.930** | **0.877** | **0.942** | **0.943** | **0.809** | **0.895** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | **0.949** | 0.917 | 0.873 | **0.934** | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.798** | 0.944 | **0.918** | **0.876** | 0.929 | **0.933** | **0.797** | **0.885** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | 0.853 | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.780** | 0.954 | **0.926** | **0.855** | **0.937** | **0.940** | 0.789 | **0.883** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.768** | **0.946** | **0.911** | **0.863** | **0.930** | **0.927** | **0.778** | **0.875** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.004* | 0.033* | 0.029* | 0.003* | 0.016* | 0.066* | 0.008* | 0.022* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.765** | **0.943** | **0.909** | **0.859** | **0.927** | **0.925** | **0.772** | **0.871** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.173 | 0.124 | 0.143 | 0.075 | 0.086 | 0.160 | 0.152 | 0.130 |
| `absgrad` | `gsplat 1.6` | **0.130** | **0.112** | 0.138 | **0.069** | 0.084 | **0.140** | 0.128 | **0.115** |
| `absgrad` | **`splatax`** | 0.134 | 0.116 | 0.138 | 0.078 | **0.083** | 0.145 | 0.128 | 0.117 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | **0.085** | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.182 | 0.125 | 0.142 | 0.081 | 0.086 | 0.159 | 0.157 | 0.133 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | **0.106** | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | **0.130** |
| `mcmc (1 mill)` | **`splatax`** | 0.188 | 0.107 | **0.129** | 0.105 | **0.086** | 0.133 | 0.166 | 0.131 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | 0.099 | 0.121 | **0.085** | 0.081 | **0.125** | 0.139 | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.155 | 0.099 | **0.119** | 0.087 | **0.079** | 0.127 | 0.139 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | **0.141** | **0.096** | 0.117 | **0.078** | 0.078 | **0.124** | 0.128 | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.142 | 0.097 | **0.115** | 0.079 | **0.077** | 0.125 | 0.128 | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | 0.136 | **0.072** | **0.083** | **0.139** | 0.129 | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.137 | 0.113 | **0.135** | 0.073 | 0.085 | 0.143 | 0.129 | 0.116 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | 0.129 | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.193 | 0.107 | 0.129 | 0.111 | **0.086** | 0.134 | 0.171 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | **0.171** | 0.121 | 0.152 | **0.081** | 0.092 | 0.161 | 0.161 | 0.134 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.999* | 0.913* | 0.981* | 1.052* | 1.014* | 0.895* | 0.975* | 0.976* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.173** | **0.126** | **0.156** | **0.084** | **0.094** | **0.165** | **0.170** | **0.138** |

### Peak Training Memory (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **4.93** | **1.60** | **1.41** | **4.90** | **1.91** | **1.63** | **4.96** | **3.05** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **5.00** | **1.28** | **1.21** | **3.05** | **1.67** | **1.66** | **3.51** | **2.48** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **5.71** | **1.64** | **1.39** | **4.91** | **1.94** | **1.63** | **4.94** | **3.17** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | 1.36 | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **1.22** | **1.20** | **1.21** | **1.20** | **1.21** | **1.22** | **1.20** | **1.21** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **2.15** | **2.53** | **2.56** | **2.18** | **2.11** | **2.55** | **2.16** | **2.32** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | **3.80** | 3.99 | 3.66 | 3.84 | **3.86** | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **3.28** | 4.23 | **3.28** | **3.27** | **3.27** | 4.27 | **3.31** | **3.56** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **4.98** | **1.28** | **1.21** | **3.53** | **1.77** | **1.61** | **3.74** | **2.59** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **1.22** | **1.22** | **1.21** | **1.19** | **1.21** | **1.37** | **1.22** | **1.23** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **5.47** | **1.40** | **1.27** | **3.38** | **1.34** | **1.43** | **4.39** | **2.67** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.85* | 1.82* | 1.68* | 3.13* | 1.89* | 1.59* | 0.32* | 1.61* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **5.54** | **1.54** | **1.36** | **3.46** | **1.48** | **1.52** | **4.41** | **2.76** |

### Pure Training Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **166.4** | **72.3** | **76.9** | **177.4** | **113.6** | **72.8** | **126.9** | **115.2** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **170.4** | **58.2** | **70.6** | **136.9** | **105.5** | **78.1** | **116.4** | **105.2** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **156.6** | **72.2** | **76.5** | **148.6** | **111.6** | **73.1** | **124.0** | **108.9** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **64.9** | **90.2** | **107.6** | **66.6** | **103.8** | **86.0** | **65.9** | **83.6** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **106.6** | **151.2** | **167.2** | **108.8** | **166.1** | **131.7** | **111.5** | **134.7** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **149.1** | **210.7** | **230.0** | **158.6** | **237.9** | **172.0** | **155.8** | **187.7** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **165.7** | **58.5** | **71.2** | **136.2** | **105.2** | **79.3** | **122.9** | **105.6** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **65.6** | **92.0** | **106.9** | **66.7** | **105.2** | **86.9** | **66.1** | **84.2** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **214.4** | **99.5** | **91.0** | **159.2** | **105.6** | **96.3** | **154.2** | **131.4** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 179.3* | 294.9* | 305.2* | 322.7* | 299.1* | 287.8* | 191.1* | 268.6* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **224.4** | **117.7** | **110.5** | **182.9** | **128.3** | **117.9** | **175.4** | **151.0** |

---

## Same-Protocol Version Progression (PNG: `v0.1.1` → `v0.1.2` → `main`)

| Config | `v0.1.2` PSNR / SSIM / LPIPS | `main` PSNR / SSIM / LPIPS | Δ PSNR | `v0.1.2` Mem | `main` Mem | `v0.1.1` Time (s) | `v0.1.2` Time (s) | `main` Time (s) | vs. `v0.1.2` | Eval Render `v0.1.2 → main` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.21 / 0.879 / 0.130 | 29.10 / 0.878 / 0.130 | -0.11 | 2.99 GB | 3.05 GB | 151.6 | 149.1 | **115.2** | 1.29× | 1.73 → **1.10** (-36.2%) |
| **absgrad** | 29.19 / 0.885 / 0.116 | 29.22 / 0.885 / 0.117 | +0.03 | 2.40 GB | 2.48 GB | 139.9 | 137.4 | **105.2** | 1.31× | 1.46 → **0.95** (-35.2%) |
| **antialiased** | 29.14 / 0.877 / 0.133 | 29.17 / 0.877 / 0.133 | +0.03 | 3.12 GB | 3.17 GB | 146.5 | 144.6 | **108.9** | 1.33× | 1.79 → **1.07** (-40.2%) |
| **mcmc (1 mill)** | 29.46 / 0.884 / 0.130 | 29.43 / 0.883 / 0.131 | -0.03 | 1.23 GB | 1.21 GB | 112.0 | 112.0 | **83.6** | 1.34× | 1.09 → **0.86** (-20.4%) |
| **mcmc (2 mill)** | 29.80 / 0.892 / 0.115 | 29.84 / 0.892 / 0.115 | +0.04 | 2.32 GB | 2.32 GB | 156.1 | 156.4 | **134.7** | 1.16× | 1.80 → **1.33** (-26.1%) |
| **mcmc (3 mill)** | 29.99 / 0.895 / 0.109 | 29.97 / 0.895 / 0.109 | -0.02 | 3.56 GB | 3.56 GB | 210.2 | 210.4 | **187.7** | 1.12× | 2.50 → **1.81** (-27.7%) |
| **absgrad & antialiased** | 29.27 / 0.886 / 0.117 | 29.25 / 0.885 / 0.116 | -0.02 | 2.65 GB | 2.59 GB | 139.3 | 139.3 | **105.6** | 1.32× | 1.54 → **0.97** (-36.8%) |
| **mcmc & antialiased** | 29.47 / 0.883 / 0.133 | 29.45 / 0.883 / 0.133 | -0.02 | 1.24 GB | 1.23 GB | 112.3 | 111.5 | **84.2** | 1.32× | 1.10 → **0.88** (-19.5%) |
| **2DGS (no reg.)** | 29.02 / 0.874 / 0.135 | 29.05 / 0.875 / 0.134 | +0.03 | 2.52 GB | 2.67 GB | 184.5 | 162.3 | **131.4** | 1.23× | 1.97 → **1.49** (-24.3%) |
| **2DGS (normal + dist. reg.)** | 28.70 / 0.872 / 0.138 | 28.75 / 0.871 / 0.138 | +0.05 | 2.58 GB | 2.76 GB | 191.8 | 169.7 | **151.0** | 1.12× | 1.94 → **1.49** (-23.6%) |

> Relative to `v0.1.2` under the identical streaming lossless PNG protocol, `main` speeds up all 10 configurations substantially (63 valid runs: `2.57 h → 2.05 h`, `-20.1%` / `1.25×`; all 70 runs: `2.90 h → 2.35 h`, `-19.1%`), including `default settings` (`149.1 → 115.2 s`, `-22.7%`), `antialiased` (`144.6 → 108.9 s`, `-24.7%`), `mcmc (1 mill)` (`112.0 → 83.6 s`, `-25.4%`), and `2DGS (no reg.)` (`162.3 → 131.4 s`, `-19.0%`). Validation render latency drops across every config (`19.5%–40.2%` on 3DGS and `23.6%–24.3%` on 2DGS). 2DGS peak VRAM increases by `0.15–0.17 GB` over `v0.1.2` for Split-K backward checkpoints (`2DGS (no reg.)` is `2.67 GB`, still `22.5%` below `gsplat 1.6.0`'s `3.44 GB`). Per-scene speedups over `gsplat 1.6.0` span **2.94×–4.06×** for default 3DGS and **2.93×–3.98×** for 2DGS (no reg.).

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
