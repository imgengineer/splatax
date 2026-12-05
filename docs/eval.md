# Evaluation

## 3DGS

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (averaged over 7 scenes: `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 |
| `gsplat-7k` *(TITAN RTX)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 |
| **`splatax-7k` *(RTX 5090, 1 GPU)*** | **27.11** | **0.830** | **0.209** | **2.34** | **0m31s *(30.9 s)*** | **2.24** |
| `inria-30k` *(TITAN RTX)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 |
| `gsplat-30k (1 GPU)` *(TITAN RTX)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 |
| **`splatax-30k (1 GPU)` *(RTX 5090)*** | **28.96** | **0.870** | **0.141** | **3.15** | **2m21s *(141.3 s)*** | **3.02** |

This repo comes with a standalone script ([`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py)) that reproduces [Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) and upstream [`gsplat`](https://docs.gsplat.studio/main/tests/eval.html) with matching PSNR, SSIM, LPIPS, and converged Gaussian counts. Powered by `splatax`'s standalone Pallas Mosaic GPU kernels, zero-copy `donate_argnums` steps, and on-device bucketed densification, 30k training uses **44% less peak GPU memory** than `gsplat-30k` (`3.15 GB` vs `5.58 GB`, beating `gsplat` on all 7 scenes at both 7k and 30k) and **65% less** than `inria-30k`, while finishing in **2m21s** (`141.3 s`) with **1.98 ms/img** (310–939 FPS) validation rendering.

### Feature Ablation

Evaluation of features provided in `splatax` on Mip-NeRF 360 (30k steps, averaged over 7 scenes). We ablate default settings, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`). Upstream `gsplat` numbers were obtained on an NVIDIA A100; `splatax` numbers were obtained on an NVIDIA GeForce RTX 5090 (`SPLATAX_BACKEND=auto`, Pallas Mosaic GPU).

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (A100 min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | **28.96** | 29.00 | **0.870** | 0.87 | **0.141** | 0.14 | **3,018,111** | 3,237,318 | **3.15** | 5.62 | **2.35** | 19.39 |
| **absgrad** | **29.10** | 29.11 | **0.878** | 0.88 | **0.126** | 0.12 | **2,534,872** | 2,465,986 | **2.67** | 4.40 | **2.15** | 18.10 |
| **antialiased** | **28.95** | 29.03 | **0.869** | 0.87 | **0.145** | 0.14 | **3,425,394** | 3,377,807 | **3.52** | 5.87 | **2.24** | 19.52 |
| **mcmc (1 mill)** | **28.89** | 29.18 | **0.862** | 0.87 | **0.158** | 0.14 | **1,000,000** | 1,000,000 | **1.21** | 1.98 | **1.36** | 15.42 |
| **mcmc (2 mill)** | **29.29** | 29.53 | **0.873** | 0.88 | **0.139** | 0.13 | **2,000,000** | 2,000,000 | **2.13** | 3.43 | **2.16** | 21.79 |
| **mcmc (3 mill)** | **29.42** | 29.65 | **0.877** | 0.89 | **0.132** | 0.12 | **3,000,000** | 3,000,000 | **3.24** | 4.99 | **2.90** | 27.63 |
| **absgrad & antialiased** | **29.14** | 29.14 | **0.878** | 0.88 | **0.127** | 0.13 | **2,824,633** | 2,563,156 | **2.99** | 4.57 | **2.17** | 18.43 |
| **mcmc & antialiased** | **28.79** | 29.23 | **0.859** | 0.87 | **0.165** | 0.14 | **1,000,000** | 1,000,000 | **1.21** | 2.00 | **1.30** | 15.75 |

Across all 8 rows, `splatax` uses **35–44% less peak GPU memory** than `gsplat` and trains **8.2–12.1× faster** than the A100 baseline. On `mcmc`, the fused `Trainer` uses visibility-gated `SelectiveAdam` by default, so `opacity_reg` / `scale_reg` decay applies only to Gaussians visible in the current camera frustum rather than all Gaussians as in dense `torch.optim.Adam`; this slightly slows background relocation on 360° outdoor captures (`-0.23` to `-0.29 dB` on 7-scene mean; indoor `bonsai` at 2M reaches `32.88 dB`).

### Trains Faster with Less GPU Memory

#### Train Mem (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat-7k` | 6.10 | 2.20 | 1.93 | 7.57 | 2.89 | 2.04 | 6.25 | 4.14 |
| **`splatax-7k`** | **3.28** | **1.53** | **1.14** | **3.79** | **1.88** | **1.41** | **3.36** | **2.34** |
| `inria-30k` | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat-30k` | 10.58 | 2.29 | 2.23 | 9.88 | 3.17 | 2.79 | 8.10 | 5.58 |
| **`splatax-30k`** | **5.54** | **1.57** | **1.35** | **4.94** | **2.05** | **1.68** | **4.93** | **3.15** |

#### Train Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat-7k` | 319 | 299 | 318 | 415 | 389 | 301 | 304 | 335.0 |
| **`splatax-7k`** | **37.9** | **23.8** | **20.0** | **45.5** | **33.0** | **20.7** | **35.2** | **30.9** |
| `inria-30k` | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat-30k` | 2964 | 1422 | 1621 | 3013 | 2020 | 1708 | 2299 | 2149.6 |
| **`splatax-30k`** | **207.5** | **83.9** | **96.5** | **218.6** | **138.5** | **91.1** | **153.0** | **141.3** |

### Reproduced Metrics

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 23.59 | 29.75 | 27.21 | 26.13 | 29.02 | 29.26 | 25.64 | 27.23 |
| `gsplat-7k` | 23.71 | 29.66 | 27.14 | 26.30 | 28.86 | 29.21 | 25.62 | 27.21 |
| **`splatax-7k`** | 23.63 | 29.70 | 27.16 | 25.99 | 28.71 | 28.94 | 25.67 | **27.11** |
| `inria-30k` | 25.19 | 32.21 | 29.02 | 27.29 | 31.07 | 31.31 | 26.56 | 28.95 |
| `gsplat-30k` | 25.22 | 32.06 | 29.02 | 27.32 | 31.16 | 31.36 | 26.53 | 28.95 |
| **`splatax-30k`** | 25.24 | 32.06 | 29.04 | 27.19 | 31.16 | 31.52 | 26.51 | **28.96** |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 0.662 | 0.921 | 0.877 | 0.824 | 0.902 | 0.893 | 0.721 | 0.829 |
| `gsplat-7k` | 0.668 | 0.922 | 0.878 | 0.833 | 0.902 | 0.893 | 0.720 | 0.831 |
| **`splatax-7k`** | 0.662 | 0.922 | 0.879 | 0.828 | 0.901 | 0.893 | 0.724 | **0.830** |
| `inria-30k` | 0.763 | 0.941 | 0.906 | 0.863 | 0.925 | 0.918 | 0.771 | 0.870 |
| `gsplat-30k` | 0.764 | 0.941 | 0.907 | 0.865 | 0.926 | 0.918 | 0.768 | 0.870 |
| **`splatax-30k`** | 0.762 | 0.942 | 0.909 | 0.865 | 0.927 | 0.919 | 0.770 | **0.870** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 0.329 | 0.164 | 0.207 | 0.130 | 0.125 | 0.219 | 0.254 | 0.204 |
| `gsplat-7k` | 0.324 | 0.162 | 0.206 | 0.123 | 0.127 | 0.217 | 0.253 | 0.202 |
| **`splatax-7k`** | 0.335 | 0.167 | 0.209 | 0.131 | 0.139 | 0.225 | 0.253 | **0.209** |
| `inria-30k` | 0.177 | 0.133 | 0.157 | 0.078 | 0.096 | 0.168 | 0.155 | 0.138 |
| `gsplat-30k` | 0.172 | 0.132 | 0.154 | 0.075 | 0.094 | 0.164 | 0.153 | 0.135 |
| **`splatax-30k`** | 0.186 | 0.136 | 0.156 | 0.080 | 0.097 | 0.176 | 0.160 | **0.141** |

#### Number of GSs (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 3.57 | 1.16 | 1.01 | 4.33 | 1.63 | 1.11 | 3.75 | 2.37 |
| `gsplat-7k` | 3.62 | 1.17 | 1.02 | 4.48 | 1.63 | 1.11 | 3.71 | 2.39 |
| **`splatax-7k`** | 3.17 | 1.29 | 1.01 | 3.84 | 1.71 | 1.08 | 3.55 | **2.24** |
| `inria-30k` | 6.06 | 1.24 | 1.19 | 5.71 | 1.78 | 1.55 | 4.82 | 3.19 |
| `gsplat-30k` | 6.26 | 1.25 | 1.21 | 5.84 | 1.79 | 1.59 | 4.81 | 3.25 |
| **`splatax-30k`** | 5.26 | 1.43 | 1.24 | 5.10 | 1.86 | 1.48 | 4.75 | **3.02** |

> **Note**: Evaluations for `splatax` are conducted on a single **NVIDIA GeForce RTX 5090 (32 GB)** at commit `21cc8b2` using the default `SPLATAX_BACKEND=auto` (**Pallas Mosaic GPU** standalone backend on `sm_120a`, `use_jit=True`, `use_bucketing=True`, `adaptive_max_isects=True`). Dataset protocol matches upstream `gsplat/examples/benchmarks/basic.sh` and `mcmc.sh`: outdoor scenes (`bicycle`, `garden`, `stump`) at `factor=4`, indoor scenes (`bonsai`, `counter`, `kitchen`, `room`) at `factor=2`, `normalize=True`, `test_every=8`, `scene_scale = parser.scene_scale * 1.1`, `sh_degree=3`, `sh_degree_interval=1000`, `means_lr=1.6e-4 -> 1.6e-6`. Every scene runs in isolated `--mode train` and `--mode eval` subprocesses so `Train Mem` (`memory_stats()["peak_bytes_in_use"]`) and `Train Time` exclude validation and LPIPS overhead. LPIPS is evaluated with standard pretrained AlexNet weights (`LPIPS(net="alex", backend="pretrained")`, verified within `5.8e-5` of `torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)`). Upstream `inria-*` and `gsplat-*` baselines are copied verbatim from [`gsplat` `eval.rst`](https://docs.gsplat.studio/main/tests/eval.html) (3DGS measured on TITAN RTX; Feature Ablation measured on A100).
>
> **Run-to-Run Variation**: Every cell is a single run (`seed=42`), and GPU training is not bit-reproducible. Repeated runs show tight repeatability on some scenes (`default` / `garden`: `27.24`–`27.31 dB` over 7 runs) and wider spread on others (`default` / `kitchen`: `30.31`–`31.41 dB` over 21 runs, median `31.14`; `absgrad` / `bonsai`: `31.07`–`32.08 dB` over 25 runs, median `31.75`). The `kitchen` value in the table above (`31.16 dB`) matches both `gsplat-30k` and the repeated-run median.

---

## 2DGS

Matches upstream `simple_trainer_2dgs.py` (`prune_opa=0.05`, `near_plane=0.2`, `far_plane=200.0`; regularized mode enables `normal_loss_weight=0.05` after step 7,000 and `dist_loss_weight=0.01` after step 3,000).

### No Regularization

Performance on [Mip-NeRF 360 Captures](https://jonbarron.info/mipnerf360/) (30k steps, averaged over 7 scenes):

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s *(1336 s)* | 1.93 |
| `gsplat-30k` *(RTX 4090)* | 28.76 | 0.867 *(0.864 per-scene avg)* | 0.145 | 3.70 | 15m44s *(944 s)* | 1.90 |
| **`splatax-30k` *(RTX 5090)*** | **28.80** | **0.864** | **0.148** | **3.37** | **3m32s *(212.1 s)*** | **2.50** |

### With Normal Consistency and Distortion Regularization

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — |
| `gsplat-30k` *(RTX 4090)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — |
| **`splatax-30k` *(RTX 5090)*** | **28.48** | **0.861** | **0.152** | **2.90** | **3m36s *(216.2 s)*** | **2.38** |

### Runtime and GPU Memory

#### Train Mem (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 6.74 | 2.27 | 2.06 | 4.79 | 2.25 | 2.40 | 5.58 | 3.73 |
| `gsplat-30k` | 6.89 | 2.19 | 1.93 | 4.48 | 2.14 | 2.30 | 6.00 | 3.70 |
| **`splatax-30k`** | **6.16** | 2.81 | **1.24** | **4.19** | 2.58 | **1.40** | **5.17** | **3.37** |

#### Train Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 1463 | 1237 | 1318 | 1298 | 1422 | 1314 | 1252 | 1329.1 |
| `gsplat-30k` | 1231 | 788 | 803 | 985 | 828 | 789 | 1057 | 925.9 |
| **`splatax-30k`** | **463.2** | **125.5** | **126.6** | **279.9** | **148.9** | **133.5** | **207.1** | **212.1** |

### Reproduced Metrics (2DGS No Regularization)

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 24.92 | 31.87 | 28.78 | 26.88 | 31.08 | 31.21 | 26.36 | 28.73 |
| `gsplat-30k` | 24.97 | 31.94 | 28.76 | 26.95 | 31.08 | 31.27 | 26.37 | 28.76 |
| **`splatax-30k`** | 25.03 | 31.90 | 28.75 | 26.96 | 31.11 | 31.40 | 26.47 | **28.80** |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 0.741 | 0.937 | 0.899 | 0.847 | 0.921 | 0.914 | 0.760 | 0.860 |
| `gsplat-30k` | 0.764 | 0.937 | 0.899 | 0.849 | 0.921 | 0.915 | 0.761 | 0.864 |
| **`splatax-30k`** | 0.752 | 0.939 | 0.901 | 0.853 | 0.922 | 0.918 | 0.765 | **0.864** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 0.199 | 0.136 | 0.164 | 0.093 | 0.101 | 0.172 | 0.168 | 0.148 |
| `gsplat-30k` | 0.189 | 0.134 | 0.162 | 0.091 | 0.101 | 0.169 | 0.166 | 0.145 |
| **`splatax-30k`** | 0.187 | 0.139 | 0.170 | 0.089 | 0.108 | 0.176 | 0.169 | **0.148** |

#### Number of GSs (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 3.97 | 0.91 | 0.72 | 2.79 | 0.85 | 1.01 | 3.27 | 1.93 |
| `gsplat-30k` | 3.88 | 0.92 | 0.73 | 2.49 | 0.87 | 1.03 | 3.40 | 1.90 |
| **`splatax-30k`** | 5.90 | 1.02 | 0.74 | 3.68 | 0.90 | 1.03 | 4.22 | **2.50** |

> **Note**: Upstream `inria-30k` and `gsplat-30k` 2DGS baselines were evaluated on an NVIDIA RTX 4090. `splatax-30k` 2DGS evaluations were conducted on an NVIDIA RTX 5090 at commit `21cc8b2` (`SPLATAX_BACKEND=auto`, Pallas Mosaic GPU); the complete 70-run suite across all 10 configurations takes **2.77 h** (`9,983 s`) of training time in total.

---

## Reproducing These Results

All tables above can be reproduced directly with [`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py) (commit `21cc8b2`):

```bash
# 1. Run 3DGS Default (7k & 30k across all 7 Mip-NeRF 360 scenes)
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
