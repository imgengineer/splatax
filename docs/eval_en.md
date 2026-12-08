[简体中文](eval.md) | **English**

<!-- sphinx-start -->
# Evaluation

This page reports the complete **140-run (70 runs per library)** controlled **same-GPU** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) comparison between **`splatax v0.1.1`** (measured at commit `c9c1c82`; tag `v0.1.1` points to commit `5057c42`; default `SPLATAX_BACKEND=auto`, i.e., the standalone **Pallas Mosaic GPU** backend) and the comparison baseline **`gsplat 1.6.0`** (`main` commit `512d366`, PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`) on an identical idle **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** under identical lossless `images_{f}_png` downscaling. Historical published reference baselines (TITAN RTX / RTX 4090, JPEG) are retained alongside for continuity.

- **Total pure training time (63 valid 30k runs, 9×7)**: `gsplat 1.6.0` **6.52 h (391.0 min)** vs. `splatax v0.1.1` **2.63 h (157.8 min)** → **2.48× overall speedup** (all 70 `splatax` runs finish in **3.00 h / 180.2 min**).
- **Quality & VRAM**: `splatax` **achieves higher PSNR than `gsplat 1.6.0` on 6 of 9 valid configurations** (up to **+0.12 dB**), **matches or exceeds its SSIM on all 9**, and lowers peak GPU memory by **6.3%–35.6%** on every configuration.

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval Render (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 | — |
| `gsplat-7k` *(TITAN RTX, hist. JPG)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.1.1-7k` *(RTX 5090, PNG)*** | 27.28 | 0.840 | 0.195 | **2.20** *(-37.9%)* | **0m39s *(38.5 s, 1.88×)*** | 2.06 | — |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 | — |
| `gsplat-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | 29.20 | **0.879** | 0.130 | **3.00** *(-35.0%)* | **2m32s *(151.6 s, 2.63×)*** | 2.79 | **1.66** *(3.93×)* |

This repository includes a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) defaulting to lossless `PIL.Image.BICUBIC` `images_{f}_png` (pass `--no-prefer-png` for legacy JPEG runs). On the same RTX 5090, `splatax v0.1.1` trains **2.63× faster** than `gsplat 1.6.0` at 30k (`2m32s` vs. `6m39s`), uses **35.0% less peak GPU memory** (`3.00 GB` vs. `4.61 GB`, lower on all 7 scenes), and renders validation frames **3.93× faster** (**1.66 ms/img** / 602 FPS mean vs. `6.52 ms/img` / 153 FPS mean; up to 1,042 FPS on `bonsai`).

### Feature Ablation (Same-GPU RTX 5090 vs. `gsplat 1.6.0`)

Evaluation of all 8 3DGS configurations on Mip-NeRF 360 (30k steps, 7-scene mean, identical lossless `images_{f}_png`), covering default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`):

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.20 | **29.25** | **0.879** | 0.879 | 0.130 | **0.124** | 2,794,662 | 3,079,870 | **3.00** | 4.61 | **2.53** | 6.66 | **2.63×** |
| **absgrad** | **29.30** | 29.27 | **0.886** | 0.883 | 0.116 | **0.115** | 2,294,221 | 2,312,919 | **2.44** | 3.50 | **2.33** | 6.03 | **2.59×** |
| **antialiased** | 29.18 | **29.28** | **0.878** | 0.878 | 0.132 | **0.126** | 3,070,830 | 3,237,670 | **3.11** | 4.84 | **2.44** | 6.64 | **2.72×** |
| **mcmc (1 mill)** | **29.46** | 29.44 | **0.883** | 0.881 | 0.131 | **0.130** | 1,000,000 | 1,000,000 | **1.23** | 1.33 | **1.87** | 4.34 | **2.32×** |
| **mcmc (2 mill)** | **29.83** | 29.77 | **0.892** | 0.889 | **0.115** | 0.115 | 2,000,000 | 2,000,000 | **2.31** | 2.55 | **2.60** | 6.22 | **2.39×** |
| **mcmc (3 mill)** | **29.97** | 29.92 | **0.895** | 0.892 | **0.109** | 0.109 | 3,000,000 | 3,000,000 | **3.55** | 3.79 | **3.50** | 8.10 | **2.31×** |
| **absgrad & antialiased** | **29.37** | 29.25 | **0.887** | 0.884 | 0.116 | **0.115** | 2,459,603 | 2,396,249 | **2.53** | 3.62 | **2.32** | 6.08 | **2.62×** |
| **mcmc & antialiased** | **29.51** | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.24** | 1.34 | **1.87** | 4.36 | **2.33×** |

Across all 8 3DGS configs on the same RTX 5090, `splatax v0.1.1` trains **2.31×–2.72× faster** and uses **6.3%–35.6% less peak VRAM** than `gsplat 1.6.0`, **exceeding PSNR on 6 of 8 configs** (`mcmc (3 mill)` reaches **29.97 dB / 0.895 SSIM**; `absgrad & antialiased` gains **+0.12 dB**) and **matching or exceeding SSIM on all 8**.

### Training Memory and Time (3DGS Default)

#### Train Mem (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 5.41 | 1.95 | 1.66 | 5.91 | 2.54 | 1.79 | 5.56 | 3.54 |
| **`splatax-7k` *(RTX 5090)*** | **3.00** | **1.65** | **1.14** | **3.34** | **1.56** | **1.29** | **3.40** | **2.20** |
| `inria-30k` *(TITAN RTX)* | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| **`splatax-30k` *(RTX 5090)*** | **4.89** | **1.69** | **1.31** | **4.79** | **1.89** | **1.52** | **4.88** | **3.00** |

#### Train Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat 1.6.0-7k` *(RTX 5090)* | 68.8 | 70.9 | 72.2 | 81.8 | 75.4 | 69.5 | 68.1 | 72.4 |
| **`splatax-7k` *(RTX 5090)*** | **40.0** | **36.9** | **33.4** | **46.7** | **37.0** | **33.8** | **41.8** | **38.5** |
| `inria-30k` *(TITAN RTX)* | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat 1.6.0-30k` *(RTX 5090)* | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| **`splatax-30k` *(RTX 5090)*** | **191.4** | **131.1** | **133.2** | **196.1** | **132.0** | **125.6** | **151.6** | **151.6** |

### Reproduced Metrics (3DGS Default, Same-GPU RTX 5090 PNG)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **24.04** | **29.68** | **27.32** | **26.64** | **29.27** | **29.44** | **26.00** | **27.48** |
| **`splatax-7k`** | 24.02 | 29.64 | 27.26 | 26.32 | 28.89 | 29.03 | 25.81 | 27.28 |
| `gsplat 1.6.0-30k` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | **31.65** | 26.86 | **29.25** |
| **`splatax-30k`** | **25.67** | 32.14 | 29.13 | 27.62 | 31.38 | 31.55 | **26.88** | 29.20 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.682** | 0.928 | 0.887 | **0.838** | 0.910 | 0.903 | **0.737** | **0.841** |
| **`splatax-7k`** | 0.679 | 0.928 | **0.889** | 0.835 | **0.911** | 0.903 | 0.732 | 0.840 |
| `gsplat 1.6.0-30k` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | 0.928 | 0.782 | 0.879 |
| **`splatax-30k`** | **0.776** | 0.947 | **0.917** | **0.872** | 0.934 | 0.928 | 0.782 | 0.879 |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | **0.300** | **0.144** | **0.191** | **0.118** | **0.116** | **0.200** | **0.235** | **0.186** |
| **`splatax-7k`** | 0.319 | 0.151 | 0.192 | 0.124 | 0.118 | 0.207 | 0.251 | 0.195 |
| `gsplat 1.6.0-30k` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| **`splatax-30k`** | 0.173 | 0.119 | 0.143 | 0.075 | 0.086 | 0.160 | 0.152 | 0.130 |

#### Number of GSs (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-7k` | 3.67 | 1.16 | 1.01 | 4.00 | 1.65 | 1.11 | 3.77 | 2.34 |
| **`splatax-7k`** | 2.95 | 1.24 | 0.96 | 3.29 | 1.55 | 1.00 | 3.44 | 2.06 |
| `gsplat 1.6.0-30k` | 6.05 | 1.22 | 1.18 | 5.01 | 1.77 | 1.56 | 4.75 | 3.08 |
| **`splatax-30k`** | 4.94 | 1.39 | 1.16 | 4.33 | 1.72 | 1.38 | 4.63 | 2.79 |

> **Protocol Note**: Both libraries run on an idle single **NVIDIA GeForce RTX 5090 (32 GB, `sm_120a`)** with `packed=False`, `cache_images=False`, `num_workers=4`, `seed=42`, outdoor `factor=4` / indoor `factor=2` lossless `PIL.Image.BICUBIC` `images_{f}_png`, `normalize=True`, `test_every=8`, `sh_degree=3`, `sh_degree_interval=1000`, `means_lr=1.6e-4 -> 1.6e-6`. `gsplat 1.6.0` (commit `512d366`) uses PyTorch `2.15.0+cu132`, `fused-ssim==1.0.0` compiled locally for `sm_120` (commit `a7c48d6d`, reducing 720p SSIM from `1.23 ms` to `0.226 ms`), and `torch.optim.Adam(..., fused=True)`; `splatax v0.1.1` (commit `c9c1c82`) uses default `SPLATAX_BACKEND=auto` (standalone Pallas Mosaic GPU). Metrics are cross-checked on CPU against `torchmetrics` (`ΔPSNR < 6e-6 dB`, `ΔLPIPS_alex < 1e-8`, `ΔSSIM = +0.002`).
>
> **Run-to-Run Variation**: Every cell is a single run (`seed=42`); GPU atomic accumulation is not bit-deterministic.

---

## 2DGS

Evaluated with `prune_opa=0.05`, `near_plane=0.2`, `far_plane=200.0`; regularized mode enables `normal_loss_weight=0.05` after step 7,000 and `dist_loss_weight=0.01` after step 3,000.

### No Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s *(1336 s)* | 1.93 |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 28.76 | 0.867 | 0.145 | 3.70 | 15m44s *(944 s)* | 1.90 |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.04** | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* | 1.85 |
| **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | 29.02 | **0.874** | 0.135 | **2.54** *(-26.2%)* | **3m05s *(184.5 s, 2.42×)*** | 2.16 |

### With Normal Consistency and Distortion Regularization (7-Scene Mean, 30k Steps)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — |
| `gsplat-30k` *(RTX 4090, hist. JPG)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 8.54\* | 0.022\* | 0.976\* | 1.61\* | 4m29s\* *(268.6 s)* | 0.85\* |
| **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | **28.71** | **0.871** | **0.138** | **2.61** | **3m12s *(191.8 s)*** | 2.18 |

> \* In `gsplat 1.6.0` (`512d366`), `simple_trainer_2dgs.py` exhibits a defect when `--normal_loss --dist_loss` is passed: all 7 scenes diverged to `5.70–11.41 dB` between steps 1,000–2,000 even while both `normal_lambda` and `dist_lambda` were still gated to `0.0`. Unregularized `2dgs_noreg` in the exact same environment converged normally on every scene (7-scene mean `29.04 dB`).

### 2DGS No-Regularization Per-Scene Breakdown (Same-GPU RTX 5090)

#### Train Mem (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| **`splatax-30k`** | **5.38** | **1.32** | **1.17** | **3.20** | **1.23** | **1.29** | **4.22** | **2.54** |

#### Train Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| **`splatax-30k`** | **327.9** | **141.6** | **138.1** | **208.0** | **140.1** | **139.5** | **196.4** | **184.5** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| **`splatax-30k`** | **25.47** | 32.05 | **28.95** | 27.33 | 31.20 | 31.43 | 26.72 | 29.02 |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| **`splatax-30k`** | **0.768** | **0.946** | **0.912** | **0.863** | **0.930** | **0.927** | **0.776** | **0.874** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| **`splatax-30k`** | **0.171** | 0.121 | 0.152 | **0.081** | 0.093 | 0.160 | 0.163 | 0.135 |

#### Number of GSs (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat 1.6.0-30k` | 3.77 | 0.93 | 0.73 | 2.34 | 0.87 | 1.02 | 3.27 | 1.85 |
| **`splatax-30k`** | 4.70 | 0.99 | 0.72 | 3.02 | 0.86 | 1.00 | 3.80 | 2.16 |

### 2DGS Normal + Distortion Regularization Per-Scene Breakdown (Same-GPU RTX 5090)

| Metric | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splatax` PSNR ↑** | 25.36 | 31.54 | 28.69 | 27.19 | 30.73 | 30.92 | 26.57 | 28.71 |
| **`splatax` SSIM ↑** | 0.765 | 0.943 | 0.909 | 0.860 | 0.927 | 0.924 | 0.771 | 0.871 |
| **`splatax` LPIPS ↓** | 0.173 | 0.126 | 0.155 | 0.083 | 0.095 | 0.166 | 0.171 | 0.138 |
| **`splatax` Time (s) ↓** | 306.9 | 149.4 | 143.4 | 215.6 | 156.6 | 153.5 | 217.0 | 191.8 |
| **`splatax` Mem (GB) ↓** | 5.21 | 1.51 | 1.22 | 3.41 | 1.29 | 1.38 | 4.26 | 2.61 |
| **`splatax` #GS (M)** | 4.54 | 1.06 | 0.74 | 2.92 | 0.91 | 0.99 | 4.10 | 2.18 |
| `gsplat 1.6.0` PSNR\* | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |

---

## All 10 Configurations — Per-Scene Summary (30k, Same-GPU RTX 5090)

### PSNR (dB) ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 25.61 | **32.24** | **29.14** | **27.73** | **31.49** | **31.65** | 26.86 | **29.25** |
| `default settings` | **`splatax`** | **25.67** | 32.14 | 29.13 | 27.62 | 31.38 | 31.55 | **26.88** | 29.20 |
| `absgrad` | `gsplat 1.6` | 25.70 | **31.81** | 29.12 | **27.83** | 31.56 | 31.74 | 27.09 | 29.27 |
| `absgrad` | **`splatax`** | **25.86** | 31.78 | **29.16** | 27.78 | 31.56 | **31.76** | **27.18** | **29.30** |
| `antialiased` | `gsplat 1.6` | 25.63 | **32.33** | **29.25** | **27.62** | 31.49 | **31.80** | **26.84** | **29.28** |
| `antialiased` | **`splatax`** | **25.65** | 32.06 | 29.21 | 27.51 | **31.52** | 31.57 | 26.73 | 29.18 |
| `mcmc (1 mill)` | `gsplat 1.6` | 25.56 | **32.74** | 29.50 | **27.31** | 31.69 | 32.33 | 26.96 | 29.44 |
| `mcmc (1 mill)` | **`splatax`** | **25.65** | 32.70 | **29.51** | 27.16 | 31.69 | **32.51** | **26.98** | **29.46** |
| `mcmc (2 mill)` | `gsplat 1.6` | 25.83 | 33.14 | 29.73 | **27.79** | 32.15 | 32.54 | 27.21 | 29.77 |
| `mcmc (2 mill)` | **`splatax`** | **25.92** | **33.17** | **29.81** | 27.67 | **32.16** | **32.82** | **27.26** | **29.83** |
| `mcmc (3 mill)` | `gsplat 1.6` | 25.87 | **33.38** | 29.84 | **27.95** | 32.40 | 32.69 | 27.30 | 29.92 |
| `mcmc (3 mill)` | **`splatax`** | **26.00** | 33.33 | **29.89** | 27.87 | **32.50** | **32.79** | **27.38** | **29.97** |
| `absgrad & antialiased` | `gsplat 1.6` | 25.76 | 31.96 | **29.24** | 27.72 | 31.31 | 31.72 | 27.03 | 29.25 |
| `absgrad & antialiased` | **`splatax`** | **25.78** | **32.35** | 29.16 | 27.72 | **31.68** | **31.78** | **27.10** | **29.37** |
| `mcmc & antialiased` | `gsplat 1.6` | 25.53 | 32.89 | 29.59 | **27.21** | 31.82 | 32.35 | **26.82** | 29.46 |
| `mcmc & antialiased` | **`splatax`** | **25.60** | **32.91** | **29.68** | 27.07 | **31.86** | **32.63** | 26.81 | **29.51** |
| `2DGS (no reg.)` | `gsplat 1.6` | 25.32 | **32.11** | 28.91 | **27.43** | **31.32** | **31.48** | **26.74** | **29.04** |
| `2DGS (no reg.)` | **`splatax`** | **25.47** | 32.05 | **28.95** | 27.33 | 31.20 | 31.43 | 26.72 | 29.02 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 9.33* | 9.32* | 8.59* | 6.82* | 5.70* | 8.65* | 11.41* | 8.54* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **25.36** | **31.54** | **28.69** | **27.19** | **30.73** | **30.92** | **26.57** | **28.71** |

### SSIM ↑

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 0.774 | **0.948** | 0.916 | 0.871 | 0.934 | 0.928 | 0.782 | 0.879 |
| `default settings` | **`splatax`** | **0.776** | 0.947 | **0.917** | **0.872** | 0.934 | 0.928 | 0.782 | 0.879 |
| `absgrad` | `gsplat 1.6` | 0.790 | **0.943** | 0.917 | 0.874 | 0.933 | 0.931 | 0.793 | 0.883 |
| `absgrad` | **`splatax`** | **0.798** | 0.942 | **0.918** | **0.877** | **0.936** | **0.933** | **0.796** | **0.886** |
| `antialiased` | `gsplat 1.6` | **0.774** | 0.944 | 0.916 | 0.868 | 0.933 | **0.928** | **0.782** | 0.878 |
| `antialiased` | **`splatax`** | 0.772 | **0.945** | **0.917** | 0.868 | **0.935** | 0.927 | 0.780 | 0.878 |
| `mcmc (1 mill)` | `gsplat 1.6` | 0.773 | 0.953 | 0.924 | 0.855 | 0.935 | 0.938 | 0.789 | 0.881 |
| `mcmc (1 mill)` | **`splatax`** | **0.780** | **0.954** | **0.925** | **0.857** | **0.937** | **0.940** | **0.792** | **0.883** |
| `mcmc (2 mill)` | `gsplat 1.6` | 0.790 | 0.957 | 0.928 | 0.870 | 0.939 | 0.940 | 0.801 | 0.889 |
| `mcmc (2 mill)` | **`splatax`** | **0.797** | 0.957 | **0.929** | **0.871** | **0.941** | **0.943** | **0.805** | **0.892** |
| `mcmc (3 mill)` | `gsplat 1.6` | 0.795 | 0.958 | 0.929 | 0.875 | 0.941 | 0.941 | 0.805 | 0.892 |
| `mcmc (3 mill)` | **`splatax`** | **0.804** | **0.959** | **0.930** | **0.877** | **0.942** | **0.943** | **0.811** | **0.895** |
| `absgrad & antialiased` | `gsplat 1.6` | 0.791 | 0.949 | 0.917 | 0.873 | 0.934 | 0.932 | 0.793 | 0.884 |
| `absgrad & antialiased` | **`splatax`** | **0.798** | 0.949 | **0.918** | **0.876** | **0.935** | **0.933** | **0.798** | **0.887** |
| `mcmc & antialiased` | `gsplat 1.6` | 0.773 | 0.954 | 0.925 | 0.853 | 0.936 | 0.938 | 0.789 | 0.881 |
| `mcmc & antialiased` | **`splatax`** | **0.779** | 0.954 | **0.926** | **0.855** | **0.937** | **0.940** | **0.791** | **0.883** |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.757 | 0.945 | 0.910 | 0.858 | 0.929 | 0.925 | 0.775 | 0.871 |
| `2DGS (no reg.)` | **`splatax`** | **0.768** | **0.946** | **0.912** | **0.863** | **0.930** | **0.927** | **0.776** | **0.874** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.004* | 0.033* | 0.029* | 0.003* | 0.016* | 0.066* | 0.008* | 0.022* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.765** | **0.943** | **0.909** | **0.860** | **0.927** | **0.924** | **0.771** | **0.871** |

### LPIPS (alex) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | **0.159** | **0.116** | **0.142** | **0.071** | **0.085** | **0.151** | **0.145** | **0.124** |
| `default settings` | **`splatax`** | 0.173 | 0.119 | 0.143 | 0.075 | 0.086 | 0.160 | 0.152 | 0.130 |
| `absgrad` | `gsplat 1.6` | **0.130** | **0.112** | 0.138 | **0.069** | 0.084 | **0.140** | 0.128 | **0.115** |
| `absgrad` | **`splatax`** | 0.133 | 0.115 | 0.138 | 0.070 | **0.083** | 0.144 | 0.128 | 0.116 |
| `antialiased` | `gsplat 1.6` | **0.165** | **0.117** | **0.141** | **0.077** | 0.085 | **0.151** | **0.145** | **0.126** |
| `antialiased` | **`splatax`** | 0.182 | 0.120 | 0.143 | 0.081 | 0.085 | 0.160 | 0.155 | 0.132 |
| `mcmc (1 mill)` | `gsplat 1.6` | **0.184** | **0.106** | 0.130 | **0.104** | 0.087 | 0.133 | **0.163** | **0.130** |
| `mcmc (1 mill)` | **`splatax`** | 0.188 | 0.107 | 0.130 | 0.106 | **0.085** | 0.133 | 0.166 | 0.131 |
| `mcmc (2 mill)` | `gsplat 1.6` | **0.154** | 0.099 | 0.121 | **0.085** | 0.081 | **0.125** | 0.139 | 0.115 |
| `mcmc (2 mill)` | **`splatax`** | 0.156 | 0.099 | **0.120** | 0.087 | **0.079** | 0.127 | 0.139 | 0.115 |
| `mcmc (3 mill)` | `gsplat 1.6` | **0.141** | **0.096** | 0.117 | **0.078** | 0.078 | **0.124** | 0.128 | 0.109 |
| `mcmc (3 mill)` | **`splatax`** | 0.142 | 0.097 | **0.116** | 0.079 | **0.077** | 0.125 | **0.127** | 0.109 |
| `absgrad & antialiased` | `gsplat 1.6` | **0.134** | **0.110** | 0.136 | **0.072** | 0.083 | **0.139** | 0.129 | **0.115** |
| `absgrad & antialiased` | **`splatax`** | 0.138 | 0.112 | 0.136 | 0.073 | 0.083 | 0.143 | **0.128** | 0.116 |
| `mcmc & antialiased` | `gsplat 1.6` | **0.190** | **0.106** | 0.129 | **0.110** | 0.087 | **0.133** | **0.166** | **0.132** |
| `mcmc & antialiased` | **`splatax`** | 0.194 | 0.107 | 0.129 | 0.111 | **0.086** | 0.134 | 0.170 | 0.133 |
| `2DGS (no reg.)` | `gsplat 1.6` | 0.174 | **0.118** | **0.150** | 0.084 | **0.091** | **0.155** | **0.156** | **0.133** |
| `2DGS (no reg.)` | **`splatax`** | **0.171** | 0.121 | 0.152 | **0.081** | 0.093 | 0.160 | 0.163 | 0.135 |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.999* | 0.913* | 0.981* | 1.052* | 1.014* | 0.895* | 0.975* | 0.976* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **0.173** | **0.126** | **0.155** | **0.083** | **0.095** | **0.166** | **0.171** | **0.138** |

### Peak Training Mem (GB) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 8.92 | 1.98 | 1.87 | 7.41 | 2.72 | 2.37 | 7.00 | 4.61 |
| `default settings` | **`splatax`** | **4.89** | **1.69** | **1.31** | **4.79** | **1.89** | **1.52** | **4.88** | **3.00** |
| `absgrad` | `gsplat 1.6` | 7.29 | 1.37 | 1.43 | 4.75 | 2.22 | 2.15 | 5.30 | 3.50 |
| `absgrad` | **`splatax`** | **4.94** | **1.21** | **1.15** | **2.94** | **1.66** | **1.56** | **3.63** | **2.44** |
| `antialiased` | `gsplat 1.6` | 9.60 | 1.97 | 1.85 | 7.55 | 2.67 | 2.35 | 7.87 | 4.84 |
| `antialiased` | **`splatax`** | **5.66** | **1.54** | **1.30** | **4.95** | **1.88** | **1.54** | **4.93** | **3.11** |
| `mcmc (1 mill)` | `gsplat 1.6` | 1.29 | 1.35 | 1.40 | 1.27 | 1.36 | 1.36 | 1.29 | 1.33 |
| `mcmc (1 mill)` | **`splatax`** | **1.22** | **1.21** | **1.20** | **1.21** | **1.21** | **1.34** | **1.22** | **1.23** |
| `mcmc (2 mill)` | `gsplat 1.6` | 2.48 | 2.56 | 2.60 | 2.47 | 2.62 | 2.69 | 2.44 | 2.55 |
| `mcmc (2 mill)` | **`splatax`** | **2.16** | **2.53** | **2.56** | **2.16** | **2.11** | **2.53** | **2.14** | **2.31** |
| `mcmc (3 mill)` | `gsplat 1.6` | 3.69 | **3.80** | 3.99 | 3.66 | 3.84 | **3.86** | 3.68 | 3.79 |
| `mcmc (3 mill)` | **`splatax`** | **3.28** | 4.23 | **3.28** | **3.27** | **3.26** | 4.27 | **3.28** | **3.55** |
| `absgrad & antialiased` | `gsplat 1.6` | 7.83 | 1.38 | 1.44 | 4.72 | 2.20 | 2.11 | 5.67 | 3.62 |
| `absgrad & antialiased` | **`splatax`** | **4.99** | **1.23** | **1.14** | **3.47** | **1.49** | **1.55** | **3.83** | **2.53** |
| `mcmc & antialiased` | `gsplat 1.6` | 1.29 | 1.35 | 1.42 | 1.28 | 1.37 | 1.38 | 1.29 | 1.34 |
| `mcmc & antialiased` | **`splatax`** | **1.22** | **1.20** | **1.22** | **1.22** | **1.21** | **1.37** | **1.22** | **1.24** |
| `2DGS (no reg.)` | `gsplat 1.6` | 6.67 | 1.92 | 1.63 | 4.21 | 1.88 | 2.02 | 5.78 | 3.44 |
| `2DGS (no reg.)` | **`splatax`** | **5.38** | **1.32** | **1.17** | **3.20** | **1.23** | **1.29** | **4.22** | **2.54** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 0.85* | 1.82* | 1.68* | 3.13* | 1.89* | 1.59* | 0.32* | 1.61* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **5.21** | **1.51** | **1.22** | **3.41** | **1.29** | **1.38** | **4.26** | **2.61** |

### Pure Training Time (s) ↓

| Config | Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default settings` | `gsplat 1.6` | 575.1 | 293.6 | 298.5 | 532.2 | 334.0 | 291.9 | 470.0 | 399.3 |
| `default settings` | **`splatax`** | **191.4** | **131.1** | **133.2** | **196.1** | **132.0** | **125.6** | **151.6** | **151.6** |
| `absgrad` | `gsplat 1.6` | 528.5 | 292.9 | 297.2 | 402.8 | 315.3 | 293.7 | 403.4 | 362.0 |
| `absgrad` | **`splatax`** | **185.7** | **126.5** | **130.5** | **145.1** | **132.2** | **125.5** | **133.6** | **139.9** |
| `antialiased` | `gsplat 1.6` | 592.3 | 291.3 | 297.6 | 502.5 | 323.3 | 291.1 | 492.3 | 398.6 |
| `antialiased` | **`splatax`** | **187.3** | **128.0** | **134.7** | **167.9** | **134.0** | **125.7** | **147.6** | **146.5** |
| `mcmc (1 mill)` | `gsplat 1.6` | 206.2 | 295.5 | 317.5 | 210.2 | 291.5 | 292.4 | 207.7 | 260.2 |
| `mcmc (1 mill)` | **`splatax`** | **84.4** | **129.0** | **131.7** | **96.0** | **130.7** | **124.9** | **87.4** | **112.0** |
| `mcmc (2 mill)` | `gsplat 1.6` | 304.6 | 415.0 | 460.1 | 297.3 | 419.3 | 412.5 | 303.4 | 373.2 |
| `mcmc (2 mill)` | **`splatax`** | **127.2** | **179.5** | **190.8** | **126.7** | **182.2** | **154.7** | **131.5** | **156.1** |
| `mcmc (3 mill)` | `gsplat 1.6` | 391.9 | 548.6 | 594.4 | 392.3 | 555.0 | 530.3 | 389.2 | 485.9 |
| `mcmc (3 mill)` | **`splatax`** | **170.4** | **239.5** | **255.4** | **176.3** | **256.0** | **197.5** | **176.3** | **210.2** |
| `absgrad & antialiased` | `gsplat 1.6` | 543.2 | 293.3 | 298.2 | 397.1 | 311.5 | 293.2 | 416.4 | 364.7 |
| `absgrad & antialiased` | **`splatax`** | **180.7** | **127.7** | **128.4** | **144.6** | **131.7** | **125.5** | **136.7** | **139.3** |
| `mcmc & antialiased` | `gsplat 1.6` | 210.6 | 295.2 | 318.3 | 209.9 | 292.6 | 295.6 | 209.8 | 261.7 |
| `mcmc & antialiased` | **`splatax`** | **85.9** | **129.0** | **132.2** | **95.4** | **131.5** | **124.8** | **87.6** | **112.3** |
| `2DGS (no reg.)` | `gsplat 1.6` | 628.1 | 355.6 | 362.0 | 484.2 | 394.9 | 367.5 | 531.4 | 446.2 |
| `2DGS (no reg.)` | **`splatax`** | **327.9** | **141.6** | **138.1** | **208.0** | **140.1** | **139.5** | **196.4** | **184.5** |
| `2DGS (normal + dist. reg.)` | `gsplat 1.6` | 179.3* | 294.9* | 305.2* | 322.7* | 299.1* | 287.8* | 191.1* | 268.6* |
| `2DGS (normal + dist. reg.)` | **`splatax`** | **306.9** | **149.4** | **143.4** | **215.6** | **156.6** | **153.5** | **217.0** | **191.8** |

---

## Comparison with the Prior Baseline (`21cc8b2` JPG → `v0.1.1` PNG + Parity Fixes)

| Config | `21cc8b2` (JPG) PSNR / SSIM / LPIPS | **`v0.1.1` (PNG) PSNR / SSIM / LPIPS** | Δ PSNR | `21cc8b2` Mem | **`v0.1.1` Mem** | `21cc8b2` Time (s) | **`v0.1.1` Time (s)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 28.96 / 0.870 / 0.141 | **29.20 / 0.879 / 0.130** | **+0.24** | 3.15 GB | **3.00 GB** | 141.3 | 151.6 |
| **absgrad** | 29.10 / 0.878 / 0.126 | **29.30 / 0.886 / 0.116** | **+0.20** | 2.67 GB | **2.44 GB** | 128.9 | 139.9 |
| **antialiased** | 28.95 / 0.869 / 0.145 | **29.18 / 0.878 / 0.132** | **+0.23** | 3.52 GB | **3.11 GB** | 134.7 | 146.5 |
| **mcmc (1 mill)** | 28.89 / 0.862 / 0.158 | **29.46 / 0.883 / 0.131** | **+0.56** | 1.21 GB | **1.23 GB** | 81.9 | 112.0 |
| **mcmc (2 mill)** | 29.29 / 0.873 / 0.139 | **29.83 / 0.892 / 0.115** | **+0.54** | 2.13 GB | **2.31 GB** | 129.4 | 156.1 |
| **mcmc (3 mill)** | 29.42 / 0.877 / 0.132 | **29.97 / 0.895 / 0.109** | **+0.54** | 3.24 GB | **3.55 GB** | 173.8 | 210.2 |
| **absgrad & antialiased** | 29.14 / 0.878 / 0.127 | **29.37 / 0.887 / 0.116** | **+0.22** | 2.99 GB | **2.53 GB** | 130.0 | 139.3 |
| **mcmc & antialiased** | 28.79 / 0.859 / 0.165 | **29.51 / 0.883 / 0.133** | **+0.72** | 1.21 GB | **1.24 GB** | 78.0 | 112.3 |
| **2DGS (no reg.)** | 28.80 / 0.864 / 0.148 | **29.02 / 0.874 / 0.135** | **+0.22** | 3.37 GB | **2.54 GB** | 212.1 | 184.5 |
| **2DGS (normal + dist. reg.)** | 28.48 / 0.861 / 0.152 | **28.71 / 0.871 / 0.138** | **+0.24** | 2.90 GB | **2.61 GB** | 216.2 | 191.8 |

> With `cache_images=False` (`num_workers=4`), CPU-side decoding of lossless indoor `images_2_png` adds ~30–40 s compared with JPEG; heavy outdoor scenes (`bicycle` `207.5 -> 191.4 s`, `garden` `218.6 -> 196.1 s`) and 2DGS (`212.1 -> 184.5 s`) have lower absolute training times in `v0.1.1`, and under the same PNG protocol every scene runs **2.2×–3.1×** faster than with `gsplat 1.6.0` in the default configuration and **1.9×–2.8×** faster in 2DGS (no regularization).

---

## Reproducing These Results

All `splatax` tables above can be reproduced with [`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py) (`v0.1.1`):

```bash
# 1. Run 3DGS Default (7k & 30k across all 7 Mip-NeRF 360 scenes; pass --no-prefer-png for legacy JPEG)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python examples/benchmarks/eval_m360.py \
  --mode run-configs --configs default \
  --data-root /path/to/MipNerf360 --out-dir results/m360_eval

# 2. Run the entire 70-run suite (3DGS Default + 7 Feature Ablations + 2DGS No-Reg & Reg)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python examples/benchmarks/eval_m360.py \
  --mode run-configs --skip-existing \
  --data-root /path/to/MipNerf360 --out-dir results/m360_eval

# 3. Print / regenerate Markdown tables from saved JSON stats
uv run python examples/benchmarks/eval_m360.py \
  --mode report --out-dir results/m360_eval
```
