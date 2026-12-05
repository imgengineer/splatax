<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo.svg">
  <img alt="splatax" src="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo.svg" width="520">
</picture>

**An open-source JAX, Flax NNX, NVIDIA CUTLASS CuTe DSL, and Pallas Mosaic GPU library for Gaussian splatting with drop-in [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.6.0) API parity.**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX 0.12.1+" src="https://img.shields.io/badge/JAX-0.12.1%2B-334155?style=flat-square&labelColor=0F172A">
  <img alt="CuTe DSL 4.8+" src="https://img.shields.io/badge/CuTe%20DSL-4.8%2B%20(CUDA%2013)-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A">
</p>

[简体中文](https://github.com/imgengineer/splatax/blob/main/README.md) | **English** | [Mip-NeRF 360 Eval](https://github.com/imgengineer/splatax/blob/main/docs/eval.md) | [Changelog](https://github.com/imgengineer/splatax/blob/main/CHANGELOG.md)

</div>

---

`splatax` is an open-source library for accelerated differentiable rasterization of Gaussians in JAX. Inspired by the SIGGRAPH paper [3D Gaussian Splatting for Real-Time Rendering of Radiance Fields](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) and upstream [gsplat](https://github.com/nerfstudio-project/gsplat), it provides drop-in `gsplat 1.6.0` API parity across **2DGS**, **3DGS**, **3DGUT / Eval3D**, **dynamic 4DGS**, and **spinning LiDAR** — dispatching seamlessly under `@jax.jit` across a three-tier **Pallas Mosaic GPU → CuTe DSL → Pure JAX** backend stack.

## News

### v0.1.0

Full feature parity with upstream `gsplat 1.6.0`, engineered for JAX / XLA and CUDA 13:

- **NCore v4 Capture Loading & Autonomous-Driving Trainer**: Pure NumPy/JAX + `grain` `NCoreParser`, `NCoreDataset`, and `load_ncore_lidar_gt` in `splatax.io_manager` supporting F-Theta, fisheye, and pinhole multi-camera rigs, ego/dynamic masks, and LiDAR point clouds. Integrated into [examples/simple_trainer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py) via `--data_type ncore`, alongside the new multi-camera + native rolling-shutter LiDAR rendering + PandaSet NPZ trainer [examples/av_trainer.py](https://github.com/imgengineer/splatax/blob/main/examples/av_trainer.py) (optional extras via `uv sync --extra ncore`).
- **Zero-Unpack Compressed Inference Rendering (HiGS-style)**: `GaussianInferenceScene` (with cached SH3 compression) and `GaussianInferenceRenderer` (with backend/precision-aware LRU JIT cache) under `splatax.experimental` decode native FP16 / `32b` / `16b` YCoCg SH3 bitstreams directly in registers, support a two-level `16×16` macro-tile → `4×(8×8)` sub-tile rasterizer for `tile_size=8`, and emit FP16 RGBT frames. See [Inference Rendering](#inference-rendering) for details.
- **3-Tier Standalone Backend Dispatch (`Pallas Mosaic GPU → CuTe DSL → Pure JAX`)**: Pallas Mosaic GPU and CuTe DSL are each **100% complete, standalone** GPU backends selected mutually exclusively by GPU architecture under `auto` (zero cross-GPU per-op fallback):
  - **Pallas Mosaic GPU (`splatax.pallas`)**: Priority-1 complete GPU backend on Hopper (`sm_90a`) / Blackwell (`sm_100a`, `sm_120a`) and newer GPUs via `jax.experimental.pallas.mosaic_gpu`, natively covering every operator: dense & 2-pass `packed=True` 3DGS/2DGS projection, general all-camera 3DGUT UT projection (OpenCV/ortho/fisheye/F-Theta/external windshield/rolling shutter), FP32/FP16/BF16 split & packed SH (deg 0–4, rolling shutter), AccuTile conservative culling + radix sort, 3DGS/2DGS/Eval3D (`tile_size <= 16`, `cdim <= 64`) & spinning LiDAR forward/backward rasterizers, sparse active-tile & contributing-Gaussian count/ID/Top-K/index-range kernels, fused L1+SSIM, 6-tensor fused `SelectiveAdam` (with fused SH backward), and two-level HiGS zero-unpack compressed inference.
  - **CuTe DSL (`splatax.kernels`)**: Priority-2 complete GPU backend supporting broader/older NVIDIA GPU architectures (Ampere/Ada) with 100% operator parity: AoS attribute packing, double-buffered `cp.async` prefetching, 4-warp `8×8` rasterizers with `half2` warp reductions, coalesced 32-row split-SH (deg 0–4, native FP16/BF16 coefficients), 2-pass `packed=True` 3DGS/2DGS projection, general all-camera 3DGUT UT projection, native spinning LiDAR, Eval3D camera/ray analytical backward, sparse/contributing-ID/Top-K/index-range kernels, AccuTile culling + radix sort, 80-register streaming fused L1+SSIM, 6-tensor fused `SelectiveAdam`, and zero-unpack compressed inference.
  - **Pure JAX (`splatax._impl`)**: Portable exact reference backend supporting CPU execution and `float64`.
- **Full Modality & Sensor Coverage**:
  - **2DGS**: `rasterization_2dgs` with surface normals, median depth, and distortion loss.
  - **3DGS**: Dense and sparse active-tile rasterization, Gaussian ID / per-pixel count / top-contributor queries, and `distributed=True` multi-GPU / multi-process rendering (differentiable variable-length `all_to_all_tensor_list`, multi-process `cli`, and `cutlass_call` `vmap`/`shard_map` support).
  - **3DGUT / Eval3D**: Pinhole, orthographic, fisheye, F-Theta, external windshield distortion, rolling shutter, per-ray gradients, and ray-normal outputs.
  - **Dynamic 4DGS (G-SHARP)**: `HexPlaneField`, `DeformNetwork`, `DynamicStrategy`, and dynamic surgical-scene reconstruction under `splatax.contrib.dynamic`.
  - **Spinning LiDAR**: Native `camera_model="lidar"` rolling-shutter rendering, `RGB-Ed` / hit-distance modes, and `lidar_distance_loss`.
- **Zero-Copy `@jax.jit` Training, Evaluation & Tooling**: Flax NNX `Trainer` (`donate_argnums` with `ENTRY_copy=0`, bounded LRU JIT cache, async `grain` prefetch & non-blocking logging, exponential `means_lr` decay, SE(3) `pose_opt`, `BilateralGrid` / `PPISP` appearance compensation, sparse depth supervision, validation PSNR/SSIM/LPIPS evaluation, and `orbax-checkpoint` save/resume), quarter-octave capacity bucketing (`BucketedSplats` with in-bucket single-pass GPU gather densification for both `DefaultStrategy` and `MCMCStrategy` — zero XLA recompilation and zero VRAM doubling), adaptive `max_isects` intersection buffers, O(N log N) host `cKDTree` zero-GPU-spike scale initialization, full-model COLMAP (`SIMPLE_RADIAL`/`RADIAL`/`OPENCV`/`OPENCV_FISHEYE`/`FULL_OPENCV` undistortion, scene normalization, train/val split & sparse depth) and EndoNeRF loaders, `SelectiveAdam`, fused SE(3) geometry ops, PLY/SPLAT/PNG compression & export, interactive Viser viewer, `splatax.profile`, and full reproducible Mip-NeRF 360 benchmark suite ([docs/eval.md](https://github.com/imgengineer/splatax/blob/main/docs/eval.md), [examples/benchmarks/](https://github.com/imgengineer/splatax/tree/main/examples/benchmarks)).

## Installation

**Requirements**:
- **Python**: `>= 3.12`
- **Default GPU Stack (Linux + CUDA 13)**: Installs `jax[cuda13]>=0.12.1` and `nvidia-cutlass-dsl[cu13]>=4.9.0` by default (enabling both CuTe DSL and Pallas Mosaic GPU backends), alongside `flax>=0.12.12`, `grain>=0.2.19`, and `orbax-checkpoint>=0.12.12`
- **CPU / Non-Linux Fallback**: macOS automatically resolves CPU `jax` (Pure JAX backend); CPU-only Linux machines without an NVIDIA GPU can either run with `JAX_PLATFORMS=cpu` or install without CUDA wheels as noted below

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
pip install -e .           # Default install (CUDA 13 + CuTe DSL)
pip install -e ".[ncore]"  # With NVIDIA NCore v4 support
```

> **CPU-only Linux (special install)**: To skip CUDA 13 wheels on CPU-only Linux machines:
> `pip install chex flax grain jax optax orbax-checkpoint pillow plyfile scipy viser && pip install --no-deps -e .`

Control the active execution backend at runtime via `SPLATAX_BACKEND` (Pallas Mosaic GPU and CuTe DSL each provide the complete operator set; `auto` selects one GPU backend exclusively without per-op cross-GPU fallback):
- `auto` *(default)*: uses Pallas Mosaic GPU exclusively on Hopper/Blackwell (`sm_90+`) GPUs, CuTe DSL exclusively on pre-Hopper NVIDIA GPUs (`sm_8x`), and Pure JAX on CPU or `float64`.
- `pallas`: forces Pallas Mosaic GPU kernels.
- `cute`: forces CuTe DSL GPU kernels.
- `jax`: forces the Pure JAX reference implementation everywhere.

## Evaluation & Benchmarks

`splatax` maintains strict numerical parity with upstream `gsplat 1.6.0`: **`6.3e-8` forward RGB MAE** and **`1.1e-9` alpha MAE** (300k Gaussians @ 720p), cross-verified across CuTe DSL, Pallas Mosaic GPU, and Pure JAX.

Measured on an idle **NVIDIA RTX 5090 (`sm_120a`)** (`Python 3.12`, `jax[cuda13] >= 0.12.1`, `flax >= 0.12.12`, `nvidia-cutlass-dsl[cu13] >= 4.8.0`, `tile_size=16`, `SH degree=3`):

### Mip-NeRF 360 End-to-End Evaluation (7-Scene Mean, Matching [gsplat eval.html](https://docs.gsplat.studio/main/tests/eval.html))

Full reproduction across all 7 standard Mip-NeRF 360 scenes (`bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`; pretrained AlexNet LPIPS, isolated train and eval processes). See **[docs/eval.md](https://github.com/imgengineer/splatax/blob/main/docs/eval.md)** for all **12 per-scene breakdown tables** and protocol details.

#### 3DGS Default (7k & 30k)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s | 2.37 |
| `gsplat-7k` *(TITAN RTX)* | 27.21 | 0.831 | 0.202 | 4.14 | 5m35s | 2.39 |
| **`splatax-7k` *(RTX 5090)*** | **27.13** | **0.830** | **0.209** | **2.40** | **0m36s** | **2.24** |
| `inria-30k` *(TITAN RTX)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s | 3.19 |
| `gsplat-30k (1 GPU)` *(TITAN RTX)* | 28.95 | 0.870 | 0.135 | 5.58 | 35m50s | 3.25 |
| **`splatax-30k (1 GPU)` *(RTX 5090)*** | **28.96** | **0.871** | **0.141** | **3.09** | **2m24s** | **3.02** |

#### Feature Ablation (30k, vs. Upstream A100 Baseline)

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (A100) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | **28.96** | 29.00 | **0.871** | 0.87 | **0.141** | 0.14 | 3,022,100 | **3.09** | 5.62 | **2.40** | 19.39 |
| **absgrad** | **28.99** | 29.11 | **0.878** | 0.88 | **0.127** | 0.12 | 2,532,949 | **2.71** | 4.40 | **2.17** | 18.10 |
| **antialiased** | **29.00** | 29.03 | **0.870** | 0.87 | **0.144** | 0.14 | 3,421,939 | **3.56** | 5.87 | **2.31** | 19.52 |
| **mcmc (1 mill)** | **28.90** | 29.18 | **0.862** | 0.87 | **0.158** | 0.14 | 1,000,000 | **1.24** | 1.98 | **1.36** | 15.42 |
| **mcmc (2 mill)** | **29.26** | 29.53 | **0.873** | 0.88 | **0.139** | 0.13 | 2,000,000 | **2.17** | 3.43 | **2.15** | 21.79 |
| **mcmc (3 mill)** | **29.45** | 29.65 | **0.877** | 0.89 | **0.131** | 0.12 | 3,000,000 | **3.07** | 4.99 | **2.91** | 27.63 |
| **absgrad & antialiased** | **29.06** | 29.14 | **0.878** | 0.88 | **0.128** | 0.13 | 2,824,832 | **3.08** | 4.57 | **2.19** | 18.43 |
| **mcmc & antialiased** | **28.78** | 29.23 | **0.859** | 0.87 | **0.165** | 0.14 | 1,000,000 | **1.25** | 2.00 | **1.29** | 15.75 |

#### 2DGS (30k, vs. Upstream RTX 4090 Baseline)

| Configuration | Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| No Regularization | `inria-30k` *(RTX 4090)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s |
| No Regularization | `gsplat-30k` *(RTX 4090)* | 28.76 | 0.867 | 0.145 | 3.70 | 15m44s |
| **No Regularization** | **`splatax-30k` *(RTX 5090)*** | **28.74** | **0.864** | **0.149** | **2.79** | **3m30s** |
| Normal + Distortion Reg | `inria-30k` *(RTX 4090)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s |
| Normal + Distortion Reg | `gsplat-30k` *(RTX 4090)* | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s |
| **Normal + Distortion Reg** | **`splatax-30k` *(RTX 5090)*** | **28.52** | **0.861** | **0.152** | **2.92** | **3m57s** |

### End-to-End `Trainer` Single Step (L1 + SSIM + Fused 6-Tensor `SelectiveAdam` + Strategy Stats, 1280×720)

| Mode & Scene | Step | CuTe DSL (`min / med`) | Pallas Mosaic GPU (`min / med`) | CuTe Throughput (`med`) |
| :--- | :--- | ---: | ---: | ---: |
| `2dgs` (100k Gaussians) | `step=6` (SH0) | `2.728 / 2.801 ms` | `3.377 / 3.457 ms` | **357 step/s** |
| `2dgs` (100k Gaussians) | `step=3001` (SH3) | `2.800 / 2.878 ms` | `3.219 / 3.311 ms` | **348 step/s** |
| `3dgs` (300k Gaussians) | `step=6` (SH0) | `1.699 / 1.737 ms` | `1.915 / 2.060 ms` | **576 step/s** |
| `3dgs` (300k Gaussians) | `step=3001` (SH3) | **`1.547 / 1.602 ms`** | `1.677 / 1.777 ms` | **624 step/s** |
| `3dgut / Eval3D` (100k Gaussians) | `step=6` (SH0) | `2.550 / 2.616 ms` | `3.525 / 3.652 ms` | **382 step/s** |
| `3dgut / Eval3D` (100k Gaussians) | `step=3001` (SH3) | **`2.333 / 2.431 ms`** | `3.185 / 3.325 ms` | **411 step/s** |

### Core Kernel Microbenchmarks (RTX 5090, Idle)

| Kernel & Workload | CuTe DSL | Pallas Mosaic GPU | Notes |
| :--- | ---: | ---: | :--- |
| `SH3` (`300k`) · fwd / fwd+bwd | `0.062 / 0.116 ms` | `0.050 / 0.204 ms` | Coalesced 32-row SMEM (`skip_shN=0.072 ms`) |
| `3DGS Rasterizer` (`300k` @ 720p, `c=3`) · fwd / fwd+bwd | `0.205 / 0.532 ms` | `0.224 / 0.628 ms` | 4.28M intersections, 2×2 quad + `half2` |
| `3DGS Rasterizer` (`300k` @ 720p, `c=4`) · fwd / fwd+bwd | `0.207 / 0.546 ms` | `0.228 / 0.677 ms` | 4-channel RGBA path |
| `Radix Pair Sort` (`720p`, `4.28M / 4.5M`) · unif / clust8 | `0.105 / 0.089 ms` | — | 128-bit `v4` loads + 48-reg fused scatter |
| `Fused L1+SSIM` (`720p`, `f32 / u8`) · med | `0.107 / 0.111 ms` | `0.136 / 0.151 ms` | 80 regs, 0 spill, streaming SMEM |
| `Fused L1+SSIM` (`1080p`, `f32 / u8`) · med | `0.207 / 0.208 ms` | `0.277 / 0.292 ms` | In-kernel `uint8` normalization |

Run standalone training evaluation, reproducible benchmarks, or built-in kernel profiling:

```bash
# Train on a COLMAP capture (scene normalization, val split, LR decay, Orbax ckpt & PLY export)
uv run splatax-train /path/to/colmap --mode 3dgs --strategy mcmc --normalize --test-every 8 \
  --means-lr-final 1.6e-6 --checkpoint-dir results/ckpts --output splats.ply

# Reproducible throughput / inference benchmarks & full Mip-NeRF 360 evaluation suite
uv run python examples/benchmarks/bench_throughput.py --quick
uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
uv run python examples/benchmarks/eval_m360.py --mode run-configs --configs default --data-root /path/to/MipNerf360

# Inspect built-in profiler CLI options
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

We provide a collection of self-contained scripts under [`examples/`](https://github.com/imgengineer/splatax/tree/main/examples) (each supports real datasets and includes a zero-setup synthetic fallback when no dataset path is provided):

- **[Train 3DGS / 3DGUT on a COLMAP capture](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py)**: Supports `DefaultStrategy` / `MCMCStrategy`, Bilateral Grid appearance compensation, Orbax checkpoints, and PNG compression export.
- **[Train 2DGS surfels for surface reconstruction](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer_2dgs.py)**: 2D Gaussian splatting with normal consistency and distortion regularization.
- **[Train on NCore v4 & Autonomous-Driving Captures](https://github.com/imgengineer/splatax/blob/main/examples/av_trainer.py)**: Multi-camera F-Theta 3DGUT, native rolling-shutter LiDAR rendering supervision (`--lidar-render`), sky and dynamic-object masking, MCMC, PandaSet NPZ support, and checkpoint evaluation (`--ckpt`). NCore v4 captures are also supported directly in [examples/simple_trainer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py) via `--data_type ncore`.
- **[Fit a 2D image with 3D/2D Gaussians](https://github.com/imgengineer/splatax/blob/main/examples/image_fitting.py)**: Fast single-image Gaussian fitting demo.
- **[Reconstruct dynamic 4DGS surgical scenes (G-SHARP)](https://github.com/imgengineer/splatax/blob/main/examples/dynamic_surgical_trainer.py)**: Two-stage coarse-to-fine deformable Gaussian training supporting real EndoNeRF (`--data_dir`) captures and synthetic fallback.
- **[Reproducible throughput & dataset benchmarks](https://github.com/imgengineer/splatax/tree/main/examples/benchmarks)**: [bench_throughput.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/bench_throughput.py) (kernel / Trainer / compressed inference microbenchmarks), [bench_dataset.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/bench_dataset.py) (single/multi-scene COLMAP & Orbax checkpoint runner), and [eval_m360.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/eval_m360.py) (one-command reproduction of all 70 Mip-NeRF 360 3DGS / Feature Ablation / 2DGS benchmark tables in [docs/eval.md](https://github.com/imgengineer/splatax/blob/main/docs/eval.md)).
- **[Render with zero-unpack compressed inference](https://github.com/imgengineer/splatax/blob/main/examples/sample_inference.py)**: Multi-view inference demo comparing `none`, `32b`, and `16b` SH3 compression via `Stage` + `GaussianInferenceRenderer`.
- **[Inspect scenes interactively with Viser](https://github.com/imgengineer/splatax/blob/main/examples/simple_viewer.py)**: Unified real-time viewer supporting `3dgs`, `2dgs`, `3dgut`, and `inference` modes.

```bash
# COLMAP 3DGS with Bilateral Grid
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid

# 2DGS training & 2D image fitting
uv run python examples/simple_trainer_2dgs.py --max_steps 500
uv run python examples/image_fitting.py --model_type 3dgs

# NCore v4 multi-camera + native LiDAR rendering supervision + MCMC
uv run python examples/av_trainer.py \
  --scene /path/to/ncore_scene/meta.json \
  --downscale 4 --max-steps 30000 \
  --mcmc --cap-max 1000000 \
  --lidar-render --lidar-render-subsample 16 --lidar-render-weight 0.5 \
  --result-dir results/av_ncore

# NCore v4 via simple_trainer.py
uv run python examples/simple_trainer.py \
  --data_type ncore --data_dir /path/to/ncore_scene/meta.json \
  --ncore_camera_ids camera_front --with_ut --with_eval3d

# Dynamic 4DGS & interactive viewer
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode 3dgs
uv run splatax-view /path/to/splats.ply --scene /path/to/colmap
```

## Inference Rendering

`splatax` includes a low-latency inference-only rendering path under `splatax.experimental`, inspired by [HiGS (Hierarchically Tiled Gaussian Splatting)](https://research.nvidia.com/labs/sil/projects/higs/). Scene attributes are packed into planar FP32 means, compact FP16 `(quat, scale, opacity)`, and cached native FP16 / `32b` / `16b` YCoCg SH3 bitstreams decoded directly in registers inside the CuTe DSL kernels (skipping SH loads for culled Gaussians, activating two-level `16×16` macro-tile → `4×(8×8)` sub-tile exact convex quadratic culling with per-warp early exit for `tile_size=8`, and emitting FP16 RGBT directly):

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

Run [examples/sample_inference.py](https://github.com/imgengineer/splatax/blob/main/examples/sample_inference.py) for multi-view benchmarks, or launch [examples/simple_viewer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_viewer.py) in inference mode with `--mode inference --sh_compression 32b`:

```bash
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode inference --sh_compression 32b
```

| Scene & Resolution (RTX 5090, `tile_size=16`) | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | ---: | ---: | ---: |
| `300k` · 1280×720 | 0.392 ms (2,553 FPS) | 0.379 ms (2,637 FPS) | **0.378 ms (2,643 FPS)** |
| `300k` · 1920×1080 | 0.590 ms (1,696 FPS) | 0.581 ms (1,722 FPS) | **0.578 ms (1,729 FPS)** |
| `1M` · 1920×1080 | 1.009 ms (991 FPS) | 0.971 ms (1,030 FPS) | **0.964 ms (1,037 FPS)** |

## Architecture & Testing

| Layer | Modules | Key Capabilities |
| :--- | :--- | :--- |
| **Core Rendering & Reference** | `splatax.rendering`, `splatax._ops`, `splatax._impl`, `splatax.cuda` | 2DGS, 3DGS, 3DGUT / Eval3D, spinning LiDAR, multi-GPU `distributed=True`, sparse tile & Gaussian ID queries, `gsplat.cuda` compatibility shim |
| **Pallas Mosaic GPU Kernels** | `splatax.pallas` | Priority-1 complete GPU backend (Hopper / Blackwell `sm_90+`) on `jax.experimental.pallas.mosaic_gpu`: full standalone coverage across dense/`packed` 2DGS/3DGS & all-camera UT projection, FP32/FP16/BF16 SH, AccuTile + radix sort, 3DGS/2DGS/Eval3D/LiDAR/sparse & contributing-ID kernels, fused L1+SSIM, fused SH-bwd `SelectiveAdam`, and two-level HiGS zero-unpack inference |
| **CuTe DSL GPU Kernels** | `splatax.kernels` | Priority-2 complete GPU backend (broader/older NVIDIA GPUs): 100% operator parity across dense/`packed` 2DGS/3DGS & all-camera UT projection, FP32/FP16/BF16 split-SH (deg 0–4), AccuTile + vectorized radix pair sort, 3DGS/2DGS/Eval3D/LiDAR/sparse & contributing-ID kernels, fused L1+SSIM, fused 6-tensor `SelectiveAdam`, and two-level HiGS zero-unpack inference |
| **Training, Optimization & I/O** | `splatax.training`, `splatax.strategy`, `splatax.optimizers`, `splatax.losses`, `splatax.metrics`, `splatax.io_manager` | Flax NNX zero-copy `Trainer` (LRU JIT cache, async `grain`, `means_lr` decay, `pose_opt`, `BilateralGrid`/`PPISP`, PSNR/SSIM/LPIPS eval, Orbax ckpts), `BucketedSplats`, full-model COLMAP / EndoNeRF / NVIDIA NCore v4 loaders |
| **Scene, Sensors & Ecosystem** | `splatax.scene`, `splatax.stage`, `splatax.sensors`, `splatax.geometry`, `splatax.experimental`, `splatax.contrib.dynamic`, `splatax.viewer`, `splatax.profile` | `GaussianScene` / `Stage`, `GaussianInferenceRenderer`, SE(3) geometry & camera/LiDAR models, PLY/SPLAT/PNG export & compression, Viser viewer, 4DGS (G-SHARP), and profiler |

```bash
# Full GPU + CuTe DSL + Pallas Mosaic GPU test suite (262 tests, incl. convergence, example smoke & distributed/vmap/shard_map)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q

# CPU fallback test subset (127 tests, 0 skipped, run by GitHub Actions CI)
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

# Lint & formatting check
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

## Development, Citation & License

We welcome contributions of any kind — bug reports, feature requests, benchmarks, and pull requests are all appreciated.

If you find `splatax` useful in your research or projects, please also consider citing upstream `gsplat`:

```bibtex
@article{ye2025gsplat,
  title={gsplat: An open-source library for Gaussian splatting},
  author={Ye, Vickie and Li, Ruilong and Kerr, Justin and Turkulainen, Matias and Yi, Brent and Pan, Zhuoyang and Seiskari, Otto and Ye, Jianbo and Hu, Jeffrey and Tancik, Matthew and Angjoo Kanazawa},
  journal={Journal of Machine Learning Research},
  volume={26},
  number={34},
  pages={1--17},
  year={2025}
}
```

Licensed under **[Apache-2.0](https://github.com/imgengineer/splatax/blob/main/LICENSE)**. Incorporates portions derived from upstream [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0) and LiteGS `fused_ssim` (MIT).
