# Mip-NeRF 360 Evaluation (`splatax` v0.1.0)

Full reproduction of the upstream [gsplat Evaluation](https://docs.gsplat.studio/main/tests/eval.html) benchmark suite across all 7 standard [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes (`bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`) — covering **3DGS Default (7k & 30k)**, **Feature Ablation (8 configurations)**, and **2DGS (No Regularization & With Normal Consistency + Distortion Regularization)** (70 full 30,000-step runs in total).

## Protocol & Hardware

- **Hardware & Backend**: Single **NVIDIA GeForce RTX 5090 (32 GB)**, `splatax` v0.1.0 default **CuTe DSL** backend (`SPLATAX_BACKEND=auto`, `use_jit=True`, `use_bucketing=True`, `adaptive_max_isects=True`).
- **Dataset Protocol**: Matches upstream `gsplat/examples/benchmarks/basic.sh`, `mcmc.sh`, and `basic_2dgs.sh` — outdoor scenes (`bicycle`, `garden`, `stump`) at `factor=4`, indoor scenes (`bonsai`, `counter`, `kitchen`, `room`) at `factor=2`, `normalize=True`, `test_every=8`, `scene_scale = parser.scene_scale * 1.1`, `sh_degree=3`, `sh_degree_interval=1000`, `means_lr=1.6e-4 → 1.6e-6`.
- **Clean Train / Eval Isolation**: Every scene runs in two isolated subprocesses (`--mode train` followed by `--mode eval`) so peak `Train Mem` (`memory_stats()["peak_bytes_in_use"]`) and `Train Time` are never polluted by validation rendering or LPIPS convolutions.
- **LPIPS Weights**: Evaluated with standard pretrained Zhang et al. AlexNet weights (`LPIPS(net="alex", backend="pretrained")`), cross-verified to within `5.8e-5` against `torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)`.
- **Baselines**: `inria-*` and `gsplat-*` reference numbers are copied verbatim from upstream [`gsplat` `eval.rst`](https://docs.gsplat.studio/main/tests/eval.html) (3DGS measured on TITAN RTX; Feature Ablation measured on A100; 2DGS measured on RTX 4090).

---

## 1. 3DGS Default

### Summary (Averaged Over 7 Scenes)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 |
| `gsplat-7k` *(TITAN RTX)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 |
| **`splatax-7k` *(RTX 5090, 1 GPU)*** | **27.09** | **0.830** | **0.208** | **2.49** | **1m09s *(69.2 s)*** | **2.21** |
| `inria-30k` *(TITAN RTX)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 |
| `gsplat-30k (1 GPU)` *(TITAN RTX)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 |
| **`splatax-30k (1 GPU)` *(RTX 5090)*** | **29.03** | **0.871** | **0.141** | **3.17** | **3m52s *(232.4 s)*** | **2.99** |

> `splatax-30k` achieves **-43% lower peak GPU memory** than `gsplat-30k` (`3.17 GB` vs `5.58 GB`, beating `gsplat` on all 7 scenes at both 7k and 30k) and **-65% lower memory** than `inria-30k`, while matching or exceeding PSNR (`29.03` vs `28.95`) and SSIM (`0.871` vs `0.870`) with fewer Gaussians (`2.99 M` vs `3.25 M`). Mean 30k validation rendering speed is **2.29 ms/img** (260–806 FPS).

### Per-Scene Breakdown (3DGS Default)

#### Train Mem (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat-7k` | 6.10 | 2.20 | 1.93 | 7.57 | 2.89 | 2.04 | 6.25 | 4.14 |
| **`splatax-7k`** | **3.32** | **1.68** | **1.35** | **4.00** | **2.07** | **1.51** | **3.47** | **2.49** |
| `inria-30k` | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat-30k` | 10.58 | 2.29 | 2.23 | 9.88 | 3.17 | 2.79 | 8.10 | 5.58 |
| **`splatax-30k`** | **4.89** | **1.82** | **1.63** | **5.00** | **2.17** | **1.66** | **5.02** | **3.17** |

#### Train Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat-7k` | 319 | 299 | 318 | 415 | 389 | 301 | 304 | 335.0 |
| **`splatax-7k`** | 85.9 | 55.3 | 52.2 | 88.8 | 63.9 | 56.1 | 82.0 | **69.2** |
| `inria-30k` | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat-30k` | 2964 | 1422 | 1621 | 3013 | 2020 | 1708 | 2299 | 2149.6 |
| **`splatax-30k`** | 345.2 | 144.5 | 156.7 | 346.8 | 205.1 | 155.7 | 272.9 | **232.4** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 23.59 | 29.75 | 27.21 | 26.13 | 29.02 | 29.26 | 25.64 | 27.23 |
| `gsplat-7k` | 23.71 | 29.66 | 27.14 | 26.30 | 28.86 | 29.21 | 25.62 | 27.21 |
| **`splatax-7k`** | 23.76 | 29.64 | 27.09 | 25.96 | 28.60 | 28.84 | 25.71 | **27.09** |
| `inria-30k` | 25.19 | 32.21 | 29.02 | 27.29 | 31.07 | 31.31 | 26.56 | 28.95 |
| `gsplat-30k` | 25.22 | 32.06 | 29.02 | 27.32 | 31.16 | 31.36 | 26.53 | 28.95 |
| **`splatax-30k`** | 25.23 | 32.19 | 28.98 | 27.39 | 31.36 | 31.52 | 26.57 | **29.03** |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 0.662 | 0.921 | 0.877 | 0.824 | 0.902 | 0.893 | 0.721 | 0.829 |
| `gsplat-7k` | 0.668 | 0.922 | 0.878 | 0.833 | 0.902 | 0.893 | 0.720 | 0.831 |
| **`splatax-7k`** | 0.666 | 0.922 | 0.879 | 0.825 | 0.899 | 0.893 | 0.727 | **0.830** |
| `inria-30k` | 0.763 | 0.941 | 0.906 | 0.863 | 0.925 | 0.918 | 0.771 | 0.870 |
| `gsplat-30k` | 0.764 | 0.941 | 0.907 | 0.865 | 0.926 | 0.918 | 0.768 | 0.870 |
| **`splatax-30k`** | 0.761 | 0.942 | 0.908 | 0.866 | 0.927 | 0.918 | 0.771 | **0.871** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 0.329 | 0.164 | 0.207 | 0.130 | 0.125 | 0.219 | 0.254 | 0.204 |
| `gsplat-7k` | 0.324 | 0.162 | 0.206 | 0.123 | 0.127 | 0.217 | 0.253 | 0.202 |
| **`splatax-7k`** | 0.333 | 0.167 | 0.209 | 0.132 | 0.138 | 0.224 | 0.256 | **0.208** |
| `inria-30k` | 0.177 | 0.133 | 0.157 | 0.078 | 0.096 | 0.168 | 0.155 | 0.138 |
| `gsplat-30k` | 0.172 | 0.132 | 0.154 | 0.075 | 0.094 | 0.164 | 0.153 | 0.135 |
| **`splatax-30k`** | 0.185 | 0.135 | 0.158 | 0.080 | 0.098 | 0.175 | 0.158 | **0.141** |

#### Number of GSs (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 3.57 | 1.16 | 1.01 | 4.33 | 1.63 | 1.11 | 3.75 | 2.37 |
| `gsplat-7k` | 3.62 | 1.17 | 1.02 | 4.48 | 1.63 | 1.11 | 3.71 | 2.39 |
| **`splatax-7k`** | 3.15 | 1.27 | 1.02 | 3.83 | 1.68 | 1.08 | 3.46 | **2.21** |
| `inria-30k` | 6.06 | 1.24 | 1.19 | 5.71 | 1.78 | 1.55 | 4.82 | 3.19 |
| `gsplat-30k` | 6.26 | 1.25 | 1.21 | 5.84 | 1.79 | 1.59 | 4.81 | 3.25 |
| **`splatax-30k`** | 5.22 | 1.42 | 1.22 | 5.10 | 1.84 | 1.48 | 4.62 | **2.99** |

---

## 2. Feature Ablation (30k, Averaged Over 7 Scenes)

Ablation across `default`, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`). Upstream `gsplat` reference values were obtained on an NVIDIA A100; `splatax` values were obtained on an NVIDIA RTX 5090.

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (A100 min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | **29.03** | 29.00 | **0.871** | 0.87 | **0.141** | 0.14 | **2,985,266** | 3,237,318 | **3.17** | 5.62 | **3.87** | 19.39 |
| **absgrad** | **29.05** | 29.11 | **0.877** | 0.88 | **0.127** | 0.12 | **2,519,587** | 2,465,986 | **2.79** | 4.40 | **3.52** | 18.10 |
| **antialiased** | **28.92** | 29.03 | **0.869** | 0.87 | **0.146** | 0.14 | **3,365,932** | 3,377,807 | **3.60** | 5.87 | **3.78** | 19.52 |
| **mcmc (1 mill)** | **28.88** | 29.18 | **0.862** | 0.87 | **0.158** | 0.14 | **1,000,000** | 1,000,000 | **1.35** | 1.98 | **2.15** | 15.42 |
| **mcmc (2 mill)** | **29.28** | 29.53 | **0.873** | 0.88 | **0.139** | 0.13 | **2,000,000** | 2,000,000 | **2.24** | 3.43 | **3.33** | 21.79 |
| **mcmc (3 mill)** | **29.43** | 29.65 | **0.878** | 0.89 | **0.131** | 0.12 | **3,000,000** | 3,000,000 | **3.16** | 4.99 | **4.39** | 27.63 |
| **absgrad & antialiased** | **29.13** | 29.14 | **0.878** | 0.88 | **0.128** | 0.13 | **2,825,278** | 2,563,156 | **3.14** | 4.57 | **3.58** | 18.43 |
| **mcmc & antialiased** | **28.81** | 29.23 | **0.859** | 0.87 | **0.165** | 0.14 | **1,000,000** | 1,000,000 | **1.34** | 2.00 | **2.08** | 15.75 |

> **Note on MCMC regularization**: Across all 8 rows, `splatax` uses **31–44% less peak GPU memory** than `gsplat` and trains **5.0–7.6× faster** than the A100 baseline. On `mcmc`, the fused `Trainer` uses visibility-gated `SelectiveAdam` by default, so `opacity_reg` / `scale_reg` decay applies only to Gaussians visible in the current camera frustum (rather than all Gaussians as in dense `torch.optim.Adam`), which slightly slows background relocation on 360° outdoor scenes (`-0.22` to `-0.30 dB` vs dense Adam; indoor `bonsai` at 2M reaches `32.87 dB`).

---

## 3. 2DGS (30k, Averaged Over 7 Scenes)

Matches upstream `simple_trainer_2dgs.py` (`prune_opa=0.05`, `near_plane=0.2`, `far_plane=200.0`; regularized mode uses `normal_loss_weight=0.05` starting after step 7,000 and `dist_loss_weight=0.01` starting after step 3,000). Upstream `inria-30k` and `gsplat-30k` reference numbers were measured on an RTX 4090.

### No Regularization

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s *(1336 s)* | 1.93 |
| `gsplat-30k` *(RTX 4090)* | 28.76 | 0.867 *(0.864 per-scene avg)* | 0.145 | 3.70 | 15m44s *(944 s)* | 1.90 |
| **`splatax-30k` *(RTX 5090)*** | **28.77** | **0.864** | **0.149** | **2.96** | **4m26s *(265.7 s)*** | **2.36** |

### With Normal Consistency and Distortion Regularization

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — |
| `gsplat-30k` *(RTX 4090)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — |
| **`splatax-30k` *(RTX 5090)*** | **28.50** | **0.861** | **0.152** | **3.14** | **4m42s *(282.2 s)*** | **2.39** |

### Per-Scene Breakdown (2DGS No Regularization, 30k)

#### Train Mem (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 6.74 | 2.27 | 2.06 | 4.79 | 2.25 | 2.40 | 5.58 | 3.73 |
| `gsplat-30k` | 6.89 | 2.19 | 1.93 | 4.48 | 2.14 | 2.30 | 6.00 | 3.70 |
| **`splatax-30k`** | **6.34** | **1.73** | **1.29** | **4.08** | **1.44** | **1.41** | **4.40** | **2.96** |

#### Train Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 1463 | 1237 | 1318 | 1298 | 1422 | 1314 | 1252 | 1329.1 |
| `gsplat-30k` | 1231 | 788 | 803 | 985 | 828 | 789 | 1057 | 925.9 |
| **`splatax-30k`** | 544.3 | 166.7 | 168.0 | 323.2 | 190.5 | 180.7 | 286.7 | **265.7** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 24.92 | 31.87 | 28.78 | 26.88 | 31.08 | 31.21 | 26.36 | 28.73 |
| `gsplat-30k` | 24.97 | 31.94 | 28.76 | 26.95 | 31.08 | 31.27 | 26.37 | 28.76 |
| **`splatax-30k`** | 25.02 | 31.86 | 28.73 | 27.06 | 30.90 | 31.38 | 26.42 | **28.77** |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 0.741 | 0.937 | 0.899 | 0.847 | 0.921 | 0.914 | 0.760 | 0.860 |
| `gsplat-30k` | 0.764 | 0.937 | 0.899 | 0.849 | 0.921 | 0.915 | 0.761 | 0.864 |
| **`splatax-30k`** | 0.753 | 0.939 | 0.901 | 0.855 | 0.920 | 0.917 | 0.763 | **0.864** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 0.199 | 0.136 | 0.164 | 0.093 | 0.101 | 0.172 | 0.168 | 0.148 |
| `gsplat-30k` | 0.189 | 0.134 | 0.162 | 0.091 | 0.101 | 0.169 | 0.166 | 0.145 |
| **`splatax-30k`** | 0.186 | 0.139 | 0.169 | 0.088 | 0.110 | 0.176 | 0.171 | **0.149** |

#### Number of GSs (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 3.97 | 0.91 | 0.72 | 2.79 | 0.85 | 1.01 | 3.27 | 1.93 |
| `gsplat-30k` | 3.88 | 0.92 | 0.73 | 2.49 | 0.87 | 1.03 | 3.40 | 1.90 |
| **`splatax-30k`** | 5.58 | 1.02 | 0.74 | 3.43 | 0.89 | 1.01 | 3.87 | **2.36** |

---

## Reproducing These Results

All tables above are generated directly by [`examples/benchmarks/eval_m360.py`](../examples/benchmarks/eval_m360.py):

```bash
# 1. Export pretrained AlexNet LPIPS weights once (requires PyTorch/torchmetrics in a helper env)
#    or set SPLATAX_LPIPS_ALEX_WEIGHTS=/path/to/lpips_alex.npz

# 2. Run Table 1 (3DGS Default 7k & 30k across all 7 Mip-NeRF 360 scenes)
uv run python examples/benchmarks/eval_m360.py \
  --mode run-configs --configs default \
  --data-root /path/to/MipNerf360 --out-dir results/m360_eval

# 3. Run the entire suite (3DGS Default + 7 Feature Ablations + 2DGS No-Reg & Reg)
uv run python examples/benchmarks/eval_m360.py \
  --mode run-configs --skip-existing \
  --data-root /path/to/MipNerf360 --out-dir results/m360_eval

# 4. Print / regenerate Markdown tables from saved JSON stats
uv run python examples/benchmarks/eval_m360.py \
  --mode report --out-dir results/m360_eval
```
