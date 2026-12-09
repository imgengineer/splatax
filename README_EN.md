<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo.svg">
  <img alt="splatax" src="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo.svg" width="380">
</picture>

**An open-source JAX, Flax NNX, Pallas Mosaic GPU, and NVIDIA CUTLASS CuTe DSL library for differentiable Gaussian splatting.**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX 0.12.1+" src="https://img.shields.io/badge/JAX-0.12.1%2B-334155?style=flat-square&labelColor=0F172A">
  <img alt="CuTe DSL 4.9+" src="https://img.shields.io/badge/CuTe%20DSL-4.9%2B%20(CUDA%2013)-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A">
</p>

[简体中文](https://github.com/imgengineer/splatax/blob/main/README.md) | **English** | [Mip-NeRF 360 Eval](https://github.com/imgengineer/splatax/blob/main/docs/eval_en.md) | [Changelog](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md)

</div>

---

`splatax` is a high-performance library for differentiable Gaussian Splatting in the JAX ecosystem. It implements the method introduced in the SIGGRAPH 2023 paper [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) together with its subsequent extensions. The implementation of `splatax` is fully independent; its public API is modeled on [gsplat](https://github.com/nerfstudio-project/gsplat) and is compatible with the functional and training interfaces of `gsplat 1.6.0`. The library supports five modalities: **2DGS**, **3DGS**, **3DGUT / Eval3D**, **dynamic 4DGS**, and **spinning LiDAR**. Every operator runs under `@jax.jit` and is implemented by three mutually independent backends: **Pallas Mosaic GPU → CuTe DSL → Pure JAX**.

## News

### v0.1.1

- **Backend-Level Mutually Exclusive Dispatch & Complete Pallas Operator Coverage**: Under `SPLATAX_BACKEND=auto`, Hopper/Blackwell GPUs (`sm_90+`) use the Pallas Mosaic GPU backend for all operators, pre-Hopper NVIDIA GPUs (`sm_8x`) use the CuTe DSL backend, and CPU or `float64` workloads use Pure JAX. Both GPU backends cover the full operator set, and no per-operator fallback occurs between them.
- **Hopper / Blackwell Hardware Optimizations & On-Device Densification**: The Pallas Mosaic GPU kernels use 32-bit shared-memory addressing, Blackwell 256-bit `v8` global loads/stores, `v2/v4` vectorized global atomic reductions, packed `f32x2` arithmetic, `ex2.approx.f16x2`, 1D TMA double buffering, and `st.bulk` zeroing; densification in `DefaultStrategy` and `MCMCStrategy` now runs entirely on the device (**29.2×–38.5×** speedup). On an RTX 5090, steady-state training steps are **3.55×–4.39×** faster than with `gsplat 1.6.0`.
- **3DGS / MCMC Training Quality Aligned with `gsplat 1.6.0`**: Lossless `images_{f}_png` downscaling is enabled by default; when opacity or scale regularization is active, `opacities` / `scales` are updated for all active rows; and `adam_bias_correction=True` is the default. In the 70-run Mip-NeRF 360 evaluation on a single RTX 5090, the 9 valid configurations (63 runs) take **2.63 h of pure training time, compared with 6.52 h for `gsplat 1.6.0` (2.48× speedup)**, with up to **35.6%** lower peak GPU memory. PSNR is higher than that of `gsplat 1.6.0` in 6 of the 9 configurations (`mcmc_3m`: **29.97 dB**; `mcmc_antialiased`: **29.51 dB**, 0.72 dB above commit `21cc8b2`), and `2dgs_reg` converges stably on all 7 scenes (**28.71 dB**).
- **Stability & Bilingual Documentation**: Fixed silent `max_isects` truncation under `jax.jit`, redundant device copies of the training state under capacity bucketing, and out-of-bounds memory accesses in CuTe AccuTile caused by a 1-ULP disagreement at tile boundaries; added a bilingual Sphinx documentation site with Simplified Chinese as the default language, and redesigned the SVG logo. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for the complete list of changes.

### v0.1.0

The first public release, providing a complete Gaussian Splatting stack for JAX / XLA and CUDA 13:

- **NCore v4 Dataset Loading & Autonomous-Driving Trainer**: `NCoreParser`, `NCoreDataset`, and `load_ncore_lidar_gt` in `splatax.io_manager`, implemented with NumPy/JAX and `grain`, support F-Theta, fisheye, and pinhole multi-camera rigs, ego-vehicle and dynamic-object masks, and LiDAR point clouds. [examples/simple_trainer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py) accepts `--data_type ncore`, and the new training script [examples/av_trainer.py](https://github.com/imgengineer/splatax/blob/main/examples/av_trainer.py) supports multiple cameras, native rolling-shutter LiDAR rendering supervision, and PandaSet NPZ data (install the optional dependencies with `uv sync --extra ncore`).
- **Zero-Unpack Compressed Inference Rendering (HiGS-style)**: `GaussianInferenceScene` (with a cache of compressed bitstreams) and `GaussianInferenceRenderer` (with an LRU JIT cache keyed by backend and precision) in `splatax.experimental` render native FP16 / `32b` / `16b` YCoCg SH3 bitstreams in registers without unpacking. With `tile_size=8`, a two-level `16×16` macro-tile → `4×(8×8)` sub-tile rasterizer is used, and FP16 RGBT frames are produced. See [Inference Rendering](#inference-rendering) for details.
- **Three-Tier Execution Backends (`CuTe DSL → Pallas Mosaic GPU → Pure JAX`)**:
  - **CuTe DSL (`splatax.kernels`)**: Priority-1 GPU backend with AoS attribute packing, double-buffered `cp.async` prefetching, `2×2` quad multi-pixel rasterizers with `half2` warp reductions, coalesced 32-row split SH (degrees 0–4, FP16/BF16 coefficients), AccuTile conservative ellipse culling, 128-bit vectorized radix pair sort, 80-register streaming fused L1+SSIM, and 6-tensor fused `SelectiveAdam`.
  - **Pallas Mosaic GPU (`splatax.pallas`)**: Priority-2 GPU backend, used when CuTe DSL is unavailable, with complete forward and analytical backward kernels.
  - **Pure JAX (`splatax._impl`)**: Portable reference backend supporting CPU execution and `float64`.
  - Since v0.1.1, dispatch selects either Pallas Mosaic GPU or CuTe DSL exclusively according to the GPU architecture; see the v0.1.1 notes above and the [Installation](#installation) section.
- **Rendering Modalities & Sensor Support**:
  - **2DGS**: `rasterization_2dgs` with surface normals, median depth, and distortion loss.
  - **3DGS**: Dense and sparse active-tile rasterization, Gaussian ID / per-pixel count / top-contributor queries, and `distributed=True` multi-GPU / multi-process rendering (differentiable variable-length `all_to_all_tensor_list`, multi-process `cli`, and `cutlass_call` `vmap`/`shard_map` support).
  - **3DGUT / Eval3D**: Pinhole, orthographic, fisheye, F-Theta, external windshield distortion, rolling shutter, per-ray gradients, and ray-normal outputs.
  - **Dynamic 4DGS (G-SHARP)**: `HexPlaneField`, `DeformNetwork`, and `DynamicStrategy` in `splatax.contrib.dynamic`, together with a dynamic surgical-scene reconstruction example.
  - **Spinning LiDAR**: Native `camera_model="lidar"` rolling-shutter rendering, `RGB-Ed` / hit-distance modes, and `lidar_distance_loss`.
- **Zero-Copy `@jax.jit` Training, Evaluation & Tooling**: Flax NNX `Trainer` (`donate_argnums` with `ENTRY_copy=0`, bounded LRU JIT cache, async `grain` prefetch & non-blocking logging, exponential `means_lr` decay, SE(3) `pose_opt`, `BilateralGrid` / `PPISP` appearance compensation, sparse depth supervision, validation PSNR/SSIM/LPIPS evaluation, and `orbax-checkpoint` save/resume), quarter-octave capacity bucketing (`BucketedSplats`; `DefaultStrategy` and `MCMCStrategy` densify inside the bucket with a single GPU gather, without XLA recompilation or doubling of peak GPU memory), adaptive `max_isects` intersection buffers, O(N log N) host-side `cKDTree` scale initialization that uses no GPU memory, full-model COLMAP (`SIMPLE_RADIAL`/`RADIAL`/`OPENCV`/`OPENCV_FISHEYE`/`FULL_OPENCV` undistortion, scene normalization, train/val split & sparse depth) and EndoNeRF loaders, `SelectiveAdam`, fused SE(3) geometry ops, PLY/SPLAT/PNG compression & export, interactive Viser viewer, `splatax.profile`, and a reproducible Mip-NeRF 360 benchmark suite ([docs/eval_en.md](https://github.com/imgengineer/splatax/blob/main/docs/eval_en.md), [examples/benchmarks/](https://github.com/imgengineer/splatax/tree/main/examples/benchmarks)).

## Installation

**Requirements**:
- **Python**: `>= 3.12`
- **Default GPU Stack (Linux + CUDA 13)**: Installs `jax[cuda13]>=0.12.1` and `nvidia-cutlass-dsl[cu13]>=4.9.0` by default (enabling both CuTe DSL and Pallas Mosaic GPU backends), alongside `flax>=0.12.12`, `grain>=0.2.19`, and `orbax-checkpoint>=0.12.12`
- **Environments without a GPU (CPU / macOS)**: On macOS, the CPU build of `jax` is installed automatically and the Pure JAX backend is used; Linux hosts without an NVIDIA GPU can install without the CUDA wheels as described below, or force CPU execution with `JAX_PLATFORMS=cpu`

Installing from source with [uv](https://docs.astral.sh/uv/) is recommended:

```bash
git clone https://github.com/imgengineer/splatax.git
cd splatax

# Default install (CUDA 13 + CuTe DSL + Pallas Mosaic GPU)
uv sync

# Optional: include NVIDIA NCore v4 dataset support and dev tools
uv sync --extra ncore --group dev
```

Alternatively, install in editable mode with `pip`:

```bash
pip install -e .           # Default install (CUDA 13 + CuTe DSL + Pallas Mosaic GPU)
pip install -e ".[ncore]"  # With NVIDIA NCore v4 support
```

> **Linux without a GPU**: To skip the CUDA 13 dependencies, install only the CPU core dependencies:
> `pip install chex flax grain jax optax orbax-checkpoint pillow plyfile scipy viser && pip install --no-deps -e .`

The runtime backend is controlled by the `SPLATAX_BACKEND` environment variable. Pallas Mosaic GPU and CuTe DSL each implement the complete operator set; `auto` selects exactly one of them according to the device architecture and never falls back from one GPU backend to the other on a per-operator basis:
- `auto` *(default)*: uses Pallas Mosaic GPU on Hopper/Blackwell (`sm_90+`) and newer GPUs, CuTe DSL on earlier NVIDIA GPUs (for example Ampere/Ada, `sm_8x`), and Pure JAX on CPU, for `float64` inputs, and for parameter combinations that the GPU kernels do not support (for example `tile_size > 16`).
- `pallas`: forces Pallas Mosaic GPU kernels.
- `cute`: forces CuTe DSL GPU kernels.
- `jax`: forces the Pure JAX reference implementation everywhere.

## Evaluation & Benchmarks

The rendering output of `splatax` matches that of `gsplat 1.6.0` numerically: at 300k Gaussians and 720p, the forward **RGB MAE is `6.3e-8`** and the **alpha MAE is `1.1e-9`**. The Pallas Mosaic GPU, CuTe DSL, and Pure JAX backends are also cross-validated against one another.

All results below were measured on the **same idle NVIDIA GeForce RTX 5090 (`sm_120a`)** under identical protocols, comparing **`splatax v0.1.1`** (measured at commit `c9c1c82`; the release tag `v0.1.1` points to commit `5057c42`; `Python 3.12`, `jax[cuda13] >= 0.12.1`, `flax >= 0.12.12`, `nvidia-cutlass-dsl[cu13] >= 4.9.0`, default `SPLATAX_BACKEND=auto`, i.e. the **Pallas Mosaic GPU** backend) with **`gsplat 1.6.0`** (`main` commit `512d366`; PyTorch `2.15.0+cu132`, CUDA `fused-ssim==1.0.0`, `Adam(..., fused=True)`, `packed=False`, `cache_images=False`, `num_workers=4`, lossless `images_{f}_png`):

### Mip-NeRF 360 End-to-End Evaluation (7-Scene Mean, Same RTX 5090)

The evaluation uses the standalone script [examples/benchmarks/eval_m360.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/eval_m360.py) on all 7 standard Mip-NeRF 360 scenes (`bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`; LPIPS with pretrained AlexNet; training and evaluation run in separate processes), with 70 runs per library and **140 runs** in total. Over the 63 valid 30k-step runs, the total pure training time is **`2.63 h`, compared with `6.52 h` for `gsplat 1.6.0` (2.48× overall speedup)** (all 70 `splatax` runs take `3.00 h`). For default 3DGS at 30k steps, peak GPU memory is **35.0% lower** than with `gsplat 1.6.0` and **66% lower** than with Inria 3DGS. Per-scene results for all 10 configurations and the full protocol are given in **[docs/eval_en.md](https://github.com/imgengineer/splatax/blob/main/docs/eval_en.md)**.

#### 3DGS Default (7k & 30k)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s | 2.37 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.1.1-7k` *(RTX 5090, PNG)*** | 27.28 | 0.840 | 0.195 | **2.20** *(-37.9%)* | **0m39s *(1.88×)*** | 2.06 | — |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s | 3.19 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | 29.20 | **0.879** | 0.130 | **3.00** *(-35.0%)* | **2m32s *(2.63×)*** | 2.79 | **1.66** *(3.93×)* |

#### Feature Ablation (30k, Same RTX 5090, vs. `gsplat 1.6.0`)

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.20 | **29.25** | **0.879** | **0.879** | 0.130 | **0.124** | 2,794,662 | 3,079,870 | **3.00** | 4.61 | **2.53** | 6.66 | **2.63×** |
| **absgrad** | **29.30** | 29.27 | **0.886** | 0.883 | 0.116 | **0.115** | 2,294,221 | 2,312,919 | **2.44** | 3.50 | **2.33** | 6.03 | **2.59×** |
| **antialiased** | 29.18 | **29.28** | **0.878** | **0.878** | 0.132 | **0.126** | 3,070,830 | 3,237,670 | **3.11** | 4.84 | **2.44** | 6.64 | **2.72×** |
| **mcmc (1 mill)** | **29.46** | 29.44 | **0.883** | 0.881 | 0.131 | **0.130** | 1,000,000 | 1,000,000 | **1.23** | 1.33 | **1.87** | 4.34 | **2.32×** |
| **mcmc (2 mill)** | **29.83** | 29.77 | **0.892** | 0.889 | **0.115** | **0.115** | 2,000,000 | 2,000,000 | **2.31** | 2.55 | **2.60** | 6.22 | **2.39×** |
| **mcmc (3 mill)** | **29.97** | 29.92 | **0.895** | 0.892 | **0.109** | **0.109** | 3,000,000 | 3,000,000 | **3.55** | 3.79 | **3.50** | 8.10 | **2.31×** |
| **absgrad & antialiased** | **29.37** | 29.25 | **0.887** | 0.884 | 0.116 | **0.115** | 2,459,603 | 2,396,249 | **2.53** | 3.62 | **2.32** | 6.08 | **2.62×** |
| **mcmc & antialiased** | **29.51** | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.24** | 1.34 | **1.87** | 4.36 | **2.33×** |

#### 2DGS (30k, Same RTX 5090, vs. `gsplat 1.6.0`)

| Configuration | Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| No Regularization | `inria-30k` *(RTX 4090, hist. JPG)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s |
| No Regularization | `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.04** | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* |
| **No Regularization** | **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | 29.02 | **0.874** | 0.135 | **2.54** *(-26.2%)* | **3m05s *(2.42×)*** |
| Normal + Distortion Reg | `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s |
| Normal + Distortion Reg | `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 8.54\* | 0.022\* | 0.976\* | 1.61\* | 4m29s\* |
| **Normal + Distortion Reg** | **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | **28.71** | **0.871** | **0.138** | **2.61** | **3m12s *(191.8 s)*** |

> \* With `--normal_loss --dist_loss` enabled, `gsplat 1.6.0` (`512d366`) diverged to `5.70–11.41 dB` on all 7 scenes between steps 1,000 and 2,000 (while both loss weights were still `0.0`); `2dgs_noreg` converged normally in the same environment.

### End-to-End `Trainer` Step Time (1280×720, Same RTX 5090)

| Mode & Scene | Step | `gsplat 1.6.0` (`med`) | Pallas `v0.1.1` (`min / med`) | CuTe `v0.1.1` (`med`) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `2dgs` (100k Gaussians) | `step=6` (SH0)\* | `8.571 ms` (117/s) | **`2.812 / 3.029 ms`** (330/s) | `3.182 ms` (314/s) | **2.83×** |
| `2dgs` (100k Gaussians) | `step=3001` (SH3) | `8.559 ms` (117/s) | **`1.864 / 1.949 ms`** (513/s) | `2.076 ms` (482/s) | **4.39×** |
| `3dgs` (300k Gaussians) | `step=6` (SH0)\* | `5.295 ms` (189/s) | **`1.667 / 1.741 ms`** (574/s) | `1.879 ms` (532/s) | **3.04×** |
| `3dgs` (300k Gaussians) | `step=3001` (SH3) | `5.328 ms` (188/s) | **`1.449 / 1.499 ms`** (667/s) | `1.549 ms` (646/s) | **3.55×** |
| `3dgut / Eval3D` (100k) | `step=6` (SH0)\* | `7.362 ms` (136/s) | **`3.288 / 3.405 ms`** (294/s) | `3.688 ms` (271/s) | **2.16×** |
| `3dgut / Eval3D` (100k) | `step=3001` (SH3) | `7.379 ms` (136/s) | **`1.927 / 2.069 ms`** (483/s) | `2.308 ms` (433/s) | **3.57×** |

> \* At `step=6`, `adam_bias_correction=True` (`t=7`) scales the early effective learning rate by about `0.16×`, so the Gaussians of the synthetic scene shrink more slowly during warm-up and retain more intersections; the steady-state result at `step=3001` matches commit `fd76720` (3DGS: `1.499 ms` vs. `1.490 ms`).

### Core Kernel Microbenchmarks (300k Gaussians, 720p, `4.17M` Pairs, Same RTX 5090)

| Kernel & Workload | `gsplat 1.6.0` | Pallas `v0.1.1` | CuTe `v0.1.1` | vs `gsplat 1.6` |
| :--- | ---: | ---: | ---: | ---: |
| `SH3` (`300k`) · fwd / fwd+bwd | **`0.025 / 0.150 ms`** | `0.065 / 0.154 ms` | `0.066 / 0.156 ms` | `0.39× / 0.97×` |
| `3DGS Rasterizer` (`c=3`) · fwd / fwd+bwd | `0.204 / 1.141 ms` | **`0.150 / 0.397 ms`** | `0.179 / 0.428 ms` | **1.37× / 2.88×** |
| `3DGS Rasterizer` (`c=4`) · fwd / fwd+bwd | `0.215 / 1.232 ms` | **`0.151 / 0.414 ms`** | `0.186 / 0.455 ms` | **1.43× / 2.98×** |
| `isect_tiles` (`4.17M` pairs) · med | `0.361 ms` | `0.196 ms` | **`0.194 ms`** | **1.84×** |
| `Fused L1+SSIM` (`720p`, `f32 / u8`) · med | `0.280 ms` / — | `0.111 / 0.110 ms` | **`0.106 / 0.103 ms`** | **2.53×** |
| `Fused L1+SSIM` (`1080p`, `f32 / u8`) · med | `0.657 ms` / — | `0.194 / 0.197 ms` | **`0.190 / 0.188 ms`** | **3.38×** |

Training, the reproducible benchmarks, and the built-in profiler are run as follows:

```bash
# Train on a COLMAP capture (scene normalization, validation split, exponential learning-rate decay, Orbax checkpoints, and PLY export)
uv run splatax-train /path/to/colmap --mode 3dgs --strategy mcmc --normalize --test-every 8 \
  --means-lr-final 1.6e-6 --checkpoint-dir results/ckpts --output splats.ply

# Reproducible throughput / inference benchmarks and the full Mip-NeRF 360 evaluation suite
uv run python examples/benchmarks/bench_throughput.py --quick
uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
uv run python examples/benchmarks/eval_m360.py --mode run-configs --configs default --data-root /path/to/MipNerf360

# Show the options of the built-in profiler
uv run splatax-profile --help
```

## Quickstart

### Differentiable Rendering (`@jax.jit`)

```python
import jax
from splatax import rasterization, rasterization_2dgs

@jax.jit
def render_3dgs(means, quats, scales, opacities, colors, viewmats, Ks):
    return rasterization(
        means=means,          # [N, 3]
        quats=quats,          # [N, 4] wxyz
        scales=scales,        # [N, 3]
        opacities=opacities,  # [N]
        colors=colors,        # [N, 3], [N, K, 3], or (sh0, shN)
        viewmats=viewmats,    # [C, 4, 4]
        Ks=Ks,                # [C, 3, 3]
        width=1280,
        height=720,
        sh_degree=3,
        packed=False,
        render_mode="RGB+ED",
    )
# For 2DGS call `rasterization_2dgs(...)`; for 3DGUT pass `with_ut=True, with_eval3d=True`.
```

### Zero-Copy End-to-End Training (`Trainer`)

```python
from splatax.training import TrainConfig, Trainer, create_splats_from_points

scene = create_splats_from_points(points, colors, sh_degree=3)
config = TrainConfig(mode="3dgs", sh_degree=3, max_steps=30_000, use_bucketing=True)
trainer = Trainer(scene, config=config)

stats = trainer.train_step(step=0, viewmats=viewmats, Ks=Ks, target_rgb=target_rgb)
```

## Examples

The [`examples/`](https://github.com/imgengineer/splatax/tree/main/examples) directory contains the following self-contained scripts. Each script supports real datasets and uses a synthetic scene when no dataset path is given:

- **[Train 3DGS / 3DGUT on a COLMAP capture](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py)**: Supports the full-model `ColmapParser`, Bilateral Grid appearance compensation, exponential learning-rate decay, resuming from Orbax checkpoints, `DefaultStrategy` / `MCMCStrategy`, and PNG compression export.
- **[Train 2DGS surfels for surface reconstruction](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer_2dgs.py)**: 2DGS training for geometric surface reconstruction, with normal consistency loss and depth distortion regularization enabled by default.
- **[Train on NCore v4 & Autonomous-Driving Captures](https://github.com/imgengineer/splatax/blob/main/examples/av_trainer.py)**: Multi-camera F-Theta 3DGUT, native rolling-shutter LiDAR rendering supervision (`--lidar-render`), sky and dynamic-object masking, MCMC, PandaSet NPZ support, and checkpoint evaluation (`--ckpt`). NCore v4 captures can also be loaded in [examples/simple_trainer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py) with `--data_type ncore`.
- **[Fit a 2D image with 3D/2D Gaussians](https://github.com/imgengineer/splatax/blob/main/examples/image_fitting.py)**: Fits a single 2D image with 3DGS or 2DGS.
- **[Reconstruct dynamic 4DGS surgical scenes (G-SHARP)](https://github.com/imgengineer/splatax/blob/main/examples/dynamic_surgical_trainer.py)**: Two-stage coarse-to-fine training of a spatio-temporal deformation field; supports real EndoNeRF captures (`--data_dir`) and uses synthetic data otherwise.
- **[Reproducible throughput & dataset benchmarks](https://github.com/imgengineer/splatax/tree/main/examples/benchmarks)**: [bench_throughput.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/bench_throughput.py) (kernel / Trainer / compressed inference microbenchmarks), [bench_dataset.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/bench_dataset.py) (single-scene / multi-scene COLMAP and Orbax checkpoint benchmarks), and [eval_m360.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/eval_m360.py) (reproduces all 70 Mip-NeRF 360 3DGS / feature-ablation / 2DGS evaluation tables in [docs/eval_en.md](https://github.com/imgengineer/splatax/blob/main/docs/eval_en.md)).
- **[Render with zero-unpack compressed inference](https://github.com/imgengineer/splatax/blob/main/examples/sample_inference.py)**: Multi-view inference rendering with `Stage`, `GaussianInferenceScene`, and `GaussianInferenceRenderer`; the SH3 compression mode (`none`, `32b`, or `16b`) is selected with `--sh_compression`.
- **[Inspect scenes interactively with Viser](https://github.com/imgengineer/splatax/blob/main/examples/simple_viewer.py)**: Real-time viewer supporting the `3dgs`, `2dgs`, `3dgut`, and `inference` rendering modes.

```bash
# COLMAP 3DGS with Bilateral Grid
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid

# 2DGS training & 2D image fitting
uv run python examples/simple_trainer_2dgs.py --max_steps 500
uv run python examples/image_fitting.py --model_type 3dgs

# NCore v4 multi-camera training with native LiDAR rendering supervision and MCMC
uv run python examples/av_trainer.py \
  --scene /path/to/ncore_scene/meta.json \
  --downscale 4 --max-steps 30000 \
  --mcmc --cap-max 1000000 \
  --lidar-render --lidar-render-subsample 16 --lidar-render-weight 0.5 \
  --result-dir results/av_ncore

# Train an NCore v4 scene with simple_trainer.py
uv run python examples/simple_trainer.py \
  --data_type ncore --data_dir /path/to/ncore_scene/meta.json \
  --ncore_camera_ids camera_front --with_ut --with_eval3d

# Dynamic 4DGS and interactive viewers
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode 3dgs
uv run splatax-view /path/to/splats.ply --scene /path/to/colmap
```

## Inference Rendering

`splatax` provides a low-latency, inference-only rendering path in `splatax.experimental` whose design follows [HiGS (Hierarchically Tiled Gaussian Splatting)](https://research.nvidia.com/labs/sil/projects/higs/). The pipeline packs the scene into planar FP32 means, compact FP16 `(quat, scale, opacity)` attributes, and cacheable native FP16 / `32b` / `16b` YCoCg SH3 bitstreams. The Pallas Mosaic GPU and CuTe DSL kernels evaluate these bitstreams in registers without unpacking and skip SH loads for Gaussians that lie outside the view frustum or carry low weight. With `tile_size=8`, two-level `16×16` macro-tile → `4×(8×8)` sub-tile exact convex quadratic culling with per-warp early termination is enabled automatically, and the rasterizer writes FP16 RGBT frames:

```python
from splatax.scene import GaussianInferenceScene
from splatax.experimental.render import GaussianInferenceRenderer

inf_scene = GaussianInferenceScene.from_gaussian_tensors(
    means=means, quats=quats, scales=scales, opacities=opacities,
    colors=sh_coeffs, sh_degree=3, sh_compression="32b", id="scene",
)

with GaussianInferenceRenderer(inf_scene, tile_size=16) as renderer:
    frame = renderer.render(viewmat=viewmat, K=K, width=1280, height=720).frame  # [1, H, W, 4] fp16 RGBT
```

Run [examples/sample_inference.py](https://github.com/imgengineer/splatax/blob/main/examples/sample_inference.py) to render multiple views with the compression mode selected by `--sh_compression`, or start [examples/simple_viewer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_viewer.py) with `--mode inference --sh_compression 32b` for interactive viewing:

```bash
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode inference --sh_compression 32b
```

| Scene & Resolution (RTX 5090) | Backend | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | :--- | ---: | ---: | ---: |
| `300k` · 1280×720 (`ts=16`) | `pallas` | **0.315 ms (3,171 FPS)** | **0.310 ms (3,226 FPS)** | **0.305 ms (3,278 FPS)** |
| `300k` · 1280×720 (`ts=16`) | `cute` | 0.360 ms (2,778 FPS) | 0.347 ms (2,879 FPS) | 0.344 ms (2,907 FPS) |
| `300k` · 1280×720 (`ts=16`) | `gsplat 1.6` | 0.347 ms (2,883 FPS) | 0.345 ms (2,899 FPS) | 0.342 ms (2,925 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `pallas` | 0.454 ms (2,205 FPS) | 0.443 ms (2,256 FPS) | 0.440 ms (2,274 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `cute` | 0.507 ms (1,971 FPS) | 0.493 ms (2,028 FPS) | 0.497 ms (2,012 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `gsplat 1.6` | **0.395 ms (2,529 FPS)** | **0.393 ms (2,547 FPS)** | **0.391 ms (2,558 FPS)** |
| `1M` · 1280×720 (`ts=16`) | `pallas` | **0.609 ms (1,643 FPS)** | **0.572 ms (1,749 FPS)** | **0.560 ms (1,785 FPS)** |
| `1M` · 1280×720 (`ts=16`) | `cute` | 0.647 ms (1,545 FPS) | 0.605 ms (1,653 FPS) | 0.603 ms (1,659 FPS) |
| `1M` · 1280×720 (`ts=16`) | `gsplat 1.6` | 0.817 ms (1,224 FPS) | 0.783 ms (1,277 FPS) | 0.763 ms (1,311 FPS) |
| `1M` · 1280×720 (`ts=8`) | `pallas` | **0.584 ms (1,712 FPS)** | **0.555 ms (1,802 FPS)** | **0.542 ms (1,844 FPS)** |
| `1M` · 1280×720 (`ts=8`) | `cute` | 0.624 ms (1,601 FPS) | 0.590 ms (1,696 FPS) | 0.577 ms (1,732 FPS) |
| `1M` · 1280×720 (`ts=8`) | `gsplat 1.6` | 0.626 ms (1,598 FPS) | 0.580 ms (1,726 FPS) | 0.557 ms (1,794 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `pallas` | 0.984 ms (1,016 FPS) | 0.930 ms (1,075 FPS) | 0.967 ms (1,034 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `cute` | 1.077 ms (929 FPS) | 1.003 ms (998 FPS) | 1.041 ms (960 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `gsplat 1.6` | **0.898 ms (1,114 FPS)** | **0.856 ms (1,168 FPS)** | **0.843 ms (1,186 FPS)** |

> Results for all 8 resolution / `tile_size` combinations, together with the `gsplat 1.6.0` `rasterization()` baseline (`269 FPS` at `1M@1080p`; `splatax` is **3.77×** faster), are given in [docs/source_en/tests/profile.rst](https://github.com/imgengineer/splatax/blob/main/docs/source_en/tests/profile.rst).

## Architecture & Testing

| Layer | Modules | Key Capabilities |
| :--- | :--- | :--- |
| **Core Rendering & Reference** | `splatax.rendering`, `splatax._ops`, `splatax._impl`, `splatax.cuda` | 2DGS, 3DGS, 3DGUT / Eval3D, spinning LiDAR, multi-GPU `distributed=True`, sparse tile & contributing-Gaussian ID queries, and the `splatax.cuda` module, which is interface-compatible with `gsplat.cuda` |
| **Pallas Mosaic GPU Kernels** | `splatax.pallas` | Default backend on Hopper / Blackwell (`sm_90+`) GPUs, built on `jax.experimental.pallas.mosaic_gpu` and implementing every operator: dense / `packed` 2DGS/3DGS and all-camera UT projection, FP32/FP16/BF16 SH, AccuTile and radix sort, 3DGS/2DGS/Eval3D/LiDAR/sparse-tile rasterization and contributing-Gaussian ID queries, fused L1+SSIM, `SelectiveAdam` with fused SH backward, and HiGS-style zero-unpack compressed inference |
| **CuTe DSL GPU Kernels** | `splatax.kernels` | Default backend on pre-Hopper NVIDIA GPUs, with the same operator coverage as the Pallas backend: dense / `packed` 2DGS/3DGS and all-camera UT fused projection, FP32/FP16/BF16 split SH (degrees 0–4), AccuTile and vectorized radix pair sort, 3DGS/2DGS/Eval3D/LiDAR/sparse-tile and contributing-Gaussian ID kernels, fused L1+SSIM, 6-tensor fused `SelectiveAdam`, and HiGS-style two-level zero-unpack compressed inference |
| **Training, Optimization & I/O** | `splatax.training`, `splatax.strategy`, `splatax.optimizers`, `splatax.losses`, `splatax.metrics`, `splatax.io_manager` | Flax NNX zero-copy `Trainer` (LRU JIT cache, asynchronous `grain` data loading, `means_lr` decay, `pose_opt`, `BilateralGrid` / `PPISP`, PSNR/SSIM/LPIPS evaluation, Orbax checkpoints), capacity bucketing (`BucketedSplats`), and full-model COLMAP / EndoNeRF / NVIDIA NCore v4 loaders |
| **Scene, Sensors & Extensions** | `splatax.scene`, `splatax.stage`, `splatax.sensors`, `splatax.geometry`, `splatax.experimental`, `splatax.contrib.dynamic`, `splatax.viewer`, `splatax.profile` | `GaussianScene` / `Stage`, `GaussianInferenceRenderer`, SE(3) geometry & camera/LiDAR models, PLY/SPLAT/PNG export & compression, Viser viewer, dynamic 4DGS (G-SHARP), and profiling |

```bash
# Full test suite (408 tests, including GPU, CuTe DSL, and Pallas Mosaic GPU tests, multi-step convergence, end-to-end example smoke tests, and distributed / vmap / shard_map regression tests)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q

# CPU test subset (215 tests, run by GitHub Actions CI on Linux with Python 3.12 and 3.13; the 21 GPU kernel regression tests among them are skipped automatically on CPU)
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

# Statement and branch coverage of the full test suite (the same options apply to the CPU test subset)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch

# Static analysis and formatting check
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

Test coverage is measured with `pytest-cov`; the total follows coverage.py and combines statements and branches. At commit `844437a`, the full test suite passes on an RTX 5090 with a total coverage of 82.46% (statements 85.09%, branches 68.29%), and the CPU test subset reaches a total of 32.95% (statements 33.07%, branches 32.29%). The gap comes mainly from `splatax.pallas` and `splatax.kernels`: these two packages hold about 60% of all statements, and their kernels run only on a GPU. Every [GitHub Actions CI](https://github.com/imgengineer/splatax/actions/workflows/ci.yml) run writes the coverage of the CPU test subset to the job summary and uploads `coverage.xml` and an HTML report as an artifact.
