# Mip-NeRF 360 Evaluation (`splatax` `main` @ `e09678b`)

Full reproduction of the upstream [gsplat Evaluation](https://docs.gsplat.studio/main/tests/eval.html) benchmark suite across all 7 standard [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes (`bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`) — covering **3DGS Default (7k & 30k)**, **Feature Ablation (8 configurations)**, and **2DGS (No Regularization & With Normal Consistency + Distortion Regularization)** (70 full 30,000-step runs in total).

## Protocol & Hardware

- **Hardware & Backend**: Single **NVIDIA GeForce RTX 5090 (32 GB)**, `splatax` at commit `e09678b` (after v0.1.0) with the default **CuTe DSL** backend (`SPLATAX_BACKEND=auto`, `use_jit=True`, `use_bucketing=True`, `adaptive_max_isects=True`).
- **Dataset Protocol**: Matches upstream `gsplat/examples/benchmarks/basic.sh`, `mcmc.sh`, and `basic_2dgs.sh` — outdoor scenes (`bicycle`, `garden`, `stump`) at `factor=4`, indoor scenes (`bonsai`, `counter`, `kitchen`, `room`) at `factor=2`, `normalize=True`, `test_every=8`, `scene_scale = parser.scene_scale * 1.1`, `sh_degree=3`, `sh_degree_interval=1000`, `means_lr=1.6e-4 → 1.6e-6`.
- **Clean Train / Eval Isolation**: Every scene runs in two isolated subprocesses (`--mode train` followed by `--mode eval`) so peak `Train Mem` (`memory_stats()["peak_bytes_in_use"]`) and `Train Time` are never polluted by validation rendering or LPIPS convolutions.
- **LPIPS Weights**: Evaluated with standard pretrained Zhang et al. AlexNet weights (`LPIPS(net="alex", backend="pretrained")`), cross-verified to within `5.8e-5` against `torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)`.
- **Baselines**: `inria-*` and `gsplat-*` reference numbers are copied verbatim from upstream [`gsplat` `eval.rst`](https://docs.gsplat.studio/main/tests/eval.html) (3DGS measured on TITAN RTX; Feature Ablation measured on A100; 2DGS measured on RTX 4090).
- **Run-to-Run Variation**: Every cell is a single run (`seed=42`), and training on the GPU is not bit-reproducible. Repeated runs at this commit and the two before it show that some cells repeat closely (`default` / `garden`: `27.24`–`27.31 dB` PSNR at 30k over 7 runs) and others do not: `30.31`–`31.41 dB` for `default` / `kitchen` (21 runs, median `31.14`) and `31.07`–`32.08 dB` for `absgrad` / `bonsai` (25 runs, median `31.75`). In 5 of the 16 `kitchen` runs with per-view metrics, one to three of the 35 validation views fall 5–16 dB below their median over the runs; in the checkpoints inspected, those views are covered by opaque Gaussians close to the camera or by oversized ones, which the training views do not constrain. The `kitchen` value of the 3DGS default tables below (`30.54 dB`) is the third lowest of the 21.

---

## 1. 3DGS Default

### Summary (Averaged Over 7 Scenes)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s *(366 s)* | 2.37 |
| `gsplat-7k` *(TITAN RTX)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s *(335 s)* | 2.39 |
| **`splatax-7k` *(RTX 5090, 1 GPU)*** | **27.07** | **0.829** | **0.209** | **2.37** | **0m38s *(37.6 s)*** | **2.23** |
| `inria-30k` *(TITAN RTX)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s *(2233 s)* | 3.19 |
| `gsplat-30k (1 GPU)` *(TITAN RTX)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s *(2150 s)* | 3.25 |
| **`splatax-30k (1 GPU)` *(RTX 5090)*** | **28.82** | **0.869** | **0.144** | **3.11** | **2m46s *(166.3 s)*** | **3.01** |

> `splatax-30k` achieves **-44% lower peak GPU memory** than `gsplat-30k` (`3.11 GB` vs `5.58 GB`, beating `gsplat` on all 7 scenes at both 7k and 30k) and **-65% lower memory** than `inria-30k`, with fewer Gaussians (`3.01 M` vs `3.25 M`). In this run PSNR is `0.13 dB` and SSIM `0.001` below `gsplat-30k` (`28.82` vs `28.95`, `0.869` vs `0.870`); two thirds of the PSNR gap come from `kitchen` (see *Run-to-Run Variation* above). Mean 30k validation rendering speed is **2.09 ms/img** (289–880 FPS).

### Per-Scene Breakdown (3DGS Default)

#### Train Mem (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 7.86 | 7.61 | 6.47 | 8.99 | 8.08 | 7.88 | 7.23 | 7.73 |
| `gsplat-7k` | 6.10 | 2.20 | 1.93 | 7.57 | 2.89 | 2.04 | 6.25 | 4.14 |
| **`splatax-7k`** | **3.18** | **1.60** | **1.24** | **3.79** | **1.89** | **1.41** | **3.48** | **2.37** |
| `inria-30k` | 11.56 | 7.70 | 6.73 | 11.04 | 8.33 | 8.50 | 8.82 | 8.95 |
| `gsplat-30k` | 10.58 | 2.29 | 2.23 | 9.88 | 3.17 | 2.79 | 8.10 | 5.58 |
| **`splatax-30k`** | **4.87** | **1.79** | **1.55** | **4.80** | **2.19** | **1.67** | **4.88** | **3.11** |

#### Train Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 336 | 340 | 364 | 427 | 436 | 336 | 321 | 365.7 |
| `gsplat-7k` | 319 | 299 | 318 | 415 | 389 | 301 | 304 | 335.0 |
| **`splatax-7k`** | 46.7 | 29.6 | 23.2 | 55.2 | 39.3 | 24.6 | 44.5 | **37.6** |
| `inria-30k` | 2980 | 1552 | 1725 | 3092 | 2144 | 1773 | 2366 | 2233.1 |
| `gsplat-30k` | 2964 | 1422 | 1621 | 3013 | 2020 | 1708 | 2299 | 2149.6 |
| **`splatax-30k`** | 250.6 | 99.0 | 111.1 | 255.4 | 154.2 | 106.1 | 187.8 | **166.3** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 23.59 | 29.75 | 27.21 | 26.13 | 29.02 | 29.26 | 25.64 | 27.23 |
| `gsplat-7k` | 23.71 | 29.66 | 27.14 | 26.30 | 28.86 | 29.21 | 25.62 | 27.21 |
| **`splatax-7k`** | 23.65 | 29.38 | 27.14 | 26.05 | 28.55 | 29.02 | 25.68 | **27.07** |
| `inria-30k` | 25.19 | 32.21 | 29.02 | 27.29 | 31.07 | 31.31 | 26.56 | 28.95 |
| `gsplat-30k` | 25.22 | 32.06 | 29.02 | 27.32 | 31.16 | 31.36 | 26.53 | 28.95 |
| **`splatax-30k`** | 25.22 | 31.89 | 28.80 | 27.29 | 30.54 | 31.40 | 26.62 | **28.82** |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 0.662 | 0.921 | 0.877 | 0.824 | 0.902 | 0.893 | 0.721 | 0.829 |
| `gsplat-7k` | 0.668 | 0.922 | 0.878 | 0.833 | 0.902 | 0.893 | 0.720 | 0.831 |
| **`splatax-7k`** | 0.663 | 0.920 | 0.878 | 0.828 | 0.900 | 0.893 | 0.724 | **0.829** |
| `inria-30k` | 0.763 | 0.941 | 0.906 | 0.863 | 0.925 | 0.918 | 0.771 | 0.870 |
| `gsplat-30k` | 0.764 | 0.941 | 0.907 | 0.865 | 0.926 | 0.918 | 0.768 | 0.870 |
| **`splatax-30k`** | 0.762 | 0.941 | 0.907 | 0.865 | 0.916 | 0.918 | 0.772 | **0.869** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 0.329 | 0.164 | 0.207 | 0.130 | 0.125 | 0.219 | 0.254 | 0.204 |
| `gsplat-7k` | 0.324 | 0.162 | 0.206 | 0.123 | 0.127 | 0.217 | 0.253 | 0.202 |
| **`splatax-7k`** | 0.336 | 0.167 | 0.209 | 0.132 | 0.139 | 0.226 | 0.253 | **0.209** |
| `inria-30k` | 0.177 | 0.133 | 0.157 | 0.078 | 0.096 | 0.168 | 0.155 | 0.138 |
| `gsplat-30k` | 0.172 | 0.132 | 0.154 | 0.075 | 0.094 | 0.164 | 0.153 | 0.135 |
| **`splatax-30k`** | 0.186 | 0.136 | 0.158 | 0.080 | 0.112 | 0.176 | 0.157 | **0.144** |

#### Number of GSs (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` | 3.57 | 1.16 | 1.01 | 4.33 | 1.63 | 1.11 | 3.75 | 2.37 |
| `gsplat-7k` | 3.62 | 1.17 | 1.02 | 4.48 | 1.63 | 1.11 | 3.71 | 2.39 |
| **`splatax-7k`** | 3.15 | 1.29 | 1.02 | 3.85 | 1.71 | 1.09 | 3.52 | **2.23** |
| `inria-30k` | 6.06 | 1.24 | 1.19 | 5.71 | 1.78 | 1.55 | 4.82 | 3.19 |
| `gsplat-30k` | 6.26 | 1.25 | 1.21 | 5.84 | 1.79 | 1.59 | 4.81 | 3.25 |
| **`splatax-30k`** | 5.23 | 1.44 | 1.24 | 5.11 | 1.87 | 1.50 | 4.71 | **3.01** |

---

## 2. Feature Ablation (30k, Averaged Over 7 Scenes)

Ablation across `default`, `absgrad` (`grow_grad2d=0.0006`), `antialiased`, and `mcmc` (`init_opacity=0.5`, `init_scale=0.1`, `opacity_reg=0.01`, `scale_reg=0.01`). Upstream `gsplat` reference values were obtained on an NVIDIA A100; `splatax` values were obtained on an NVIDIA RTX 5090.

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (A100 min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | **28.82** | 29.00 | **0.869** | 0.87 | **0.144** | 0.14 | **3,014,242** | 3,237,318 | **3.11** | 5.62 | **2.77** | 19.39 |
| **absgrad** | **28.91** | 29.11 | **0.875** | 0.88 | **0.129** | 0.12 | **2,520,882** | 2,465,986 | **2.67** | 4.40 | **2.52** | 18.10 |
| **antialiased** | **28.94** | 29.03 | **0.869** | 0.87 | **0.145** | 0.14 | **3,414,697** | 3,377,807 | **3.52** | 5.87 | **2.68** | 19.52 |
| **mcmc (1 mill)** | **28.95** | 29.18 | **0.862** | 0.87 | **0.158** | 0.14 | **1,000,000** | 1,000,000 | **1.22** | 1.98 | **1.56** | 15.42 |
| **mcmc (2 mill)** | **29.29** | 29.53 | **0.873** | 0.88 | **0.139** | 0.13 | **2,000,000** | 2,000,000 | **2.15** | 3.43 | **2.47** | 21.79 |
| **mcmc (3 mill)** | **29.45** | 29.65 | **0.877** | 0.89 | **0.131** | 0.12 | **3,000,000** | 3,000,000 | **3.06** | 4.99 | **3.35** | 27.63 |
| **absgrad & antialiased** | **29.05** | 29.14 | **0.877** | 0.88 | **0.128** | 0.13 | **2,835,786** | 2,563,156 | **3.08** | 4.57 | **2.55** | 18.43 |
| **mcmc & antialiased** | **28.81** | 29.23 | **0.859** | 0.87 | **0.165** | 0.14 | **1,000,000** | 1,000,000 | **1.25** | 2.00 | **1.49** | 15.75 |

> **Note on MCMC regularization**: Across all 8 rows, `splatax` uses **33–45% less peak GPU memory** than `gsplat` and trains **7.0–10.6× faster** than the A100 baseline. On `mcmc`, the fused `Trainer` uses visibility-gated `SelectiveAdam` by default, so `opacity_reg` / `scale_reg` decay applies only to Gaussians visible in the current camera frustum (rather than all Gaussians as in dense `torch.optim.Adam`), which slightly slows background relocation on 360° outdoor scenes (`-0.20` to `-0.24 dB` vs dense Adam; indoor `bonsai` at 2M reaches `32.90 dB`).

---

## 3. 2DGS (30k, Averaged Over 7 Scenes)

Matches upstream `simple_trainer_2dgs.py` (`prune_opa=0.05`, `near_plane=0.2`, `far_plane=200.0`; regularized mode uses `normal_loss_weight=0.05` starting after step 7,000 and `dist_loss_weight=0.01` starting after step 3,000). Upstream `inria-30k` and `gsplat-30k` reference numbers were measured on an RTX 4090.

### No Regularization

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s *(1336 s)* | 1.93 |
| `gsplat-30k` *(RTX 4090)* | 28.76 | 0.867 *(0.864 per-scene avg)* | 0.145 | 3.70 | 15m44s *(944 s)* | 1.90 |
| **`splatax-30k` *(RTX 5090)*** | **28.76** | **0.864** | **0.148** | **2.66** | **3m21s *(201.4 s)*** | **2.35** |

### With Normal Consistency and Distortion Regularization

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` *(RTX 4090)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — |
| `gsplat-30k` *(RTX 4090)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | — |
| **`splatax-30k` *(RTX 5090)*** | **28.49** | **0.861** | **0.152** | **2.86** | **3m44s *(224.0 s)*** | **2.39** |

### Per-Scene Breakdown (2DGS No Regularization, 30k)

#### Train Mem (GB) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 6.74 | 2.27 | 2.06 | 4.79 | 2.25 | 2.40 | 5.58 | 3.73 |
| `gsplat-30k` | 6.89 | 2.19 | 1.93 | 4.48 | 2.14 | 2.30 | 6.00 | 3.70 |
| **`splatax-30k`** | **5.32** | **1.42** | **1.11** | **3.81** | **1.32** | **1.33** | **4.31** | **2.66** |

#### Train Time (s) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 1463 | 1237 | 1318 | 1298 | 1422 | 1314 | 1252 | 1329.1 |
| `gsplat-30k` | 1231 | 788 | 803 | 985 | 828 | 789 | 1057 | 925.9 |
| **`splatax-30k`** | 370.4 | 133.5 | 131.6 | 260.7 | 150.1 | 141.8 | 222.0 | **201.4** |

#### PSNR ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 24.92 | 31.87 | 28.78 | 26.88 | 31.08 | 31.21 | 26.36 | 28.73 |
| `gsplat-30k` | 24.97 | 31.94 | 28.76 | 26.95 | 31.08 | 31.27 | 26.37 | 28.76 |
| **`splatax-30k`** | 25.06 | 31.85 | 28.80 | 27.00 | 30.83 | 31.27 | 26.50 | **28.76** |

#### SSIM ↑

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 0.741 | 0.937 | 0.899 | 0.847 | 0.921 | 0.914 | 0.760 | 0.860 |
| `gsplat-30k` | 0.764 | 0.937 | 0.899 | 0.849 | 0.921 | 0.915 | 0.761 | 0.864 |
| **`splatax-30k`** | 0.753 | 0.939 | 0.901 | 0.854 | 0.921 | 0.918 | 0.766 | **0.864** |

#### LPIPS (alex) ↓

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 0.199 | 0.136 | 0.164 | 0.093 | 0.101 | 0.172 | 0.168 | 0.148 |
| `gsplat-30k` | 0.189 | 0.134 | 0.162 | 0.091 | 0.101 | 0.169 | 0.166 | 0.145 |
| **`splatax-30k`** | 0.186 | 0.140 | 0.170 | 0.088 | 0.108 | 0.177 | 0.169 | **0.148** |

#### Number of GSs (M)

| Method | Bicycle | Bonsai | Counter | Garden | Kitchen | Room | Stump | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-30k` | 3.97 | 0.91 | 0.72 | 2.79 | 0.85 | 1.01 | 3.27 | 1.93 |
| `gsplat-30k` | 3.88 | 0.92 | 0.73 | 2.49 | 0.87 | 1.03 | 3.40 | 1.90 |
| **`splatax-30k`** | 5.21 | 1.01 | 0.74 | 3.41 | 0.88 | 1.02 | 4.14 | **2.35** |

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
