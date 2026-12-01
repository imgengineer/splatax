<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/splatax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/splatax-logo.svg">
  <img alt="splatax" src="assets/splatax-logo.svg" width="520">
</picture>

**A high-performance JAX, Flax NNX, NVIDIA CUTLASS CuTe DSL, and Pallas Mosaic GPU implementation of [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.6.0).**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX 0.12.1+" src="https://img.shields.io/badge/JAX-0.12.1%2B-334155?style=flat-square&labelColor=0F172A">
  <img alt="CuTe DSL 4.8+" src="https://img.shields.io/badge/CuTe%20DSL-4.8%2B%20(CUDA%2013)-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A">
</p>

[简体中文](README.md) | **English**

</div>

---

`splatax` provides drop-in API parity with `gsplat 1.6.0` across **2DGS**, **3DGS**, **3DGUT / Eval3D**, **dynamic 4DGS**, and **spinning LiDAR**, with native support for **distributed multi-GPU rendering** and **zero-unpack compressed inference** — powered by custom **CuTe DSL** and **Pallas Mosaic GPU** kernels under `@jax.jit`, with exact pure-JAX fallbacks for CPU and portable execution.

---

## Key Features

- **Drop-in `gsplat 1.6.0` API Parity** — `rasterization`, `rasterization_2dgs`, `fully_fused_projection*`, `spherical_harmonics`, `isect_tiles`, `DefaultStrategy`, `MCMCStrategy`, `SelectiveAdam`, `Stage`, `GaussianScene`, `GaussianInferenceRenderer`, `splatax.profile`, and a `splatax.cuda` compatibility shim.
- **3-Tier Backend Dispatch (`CuTe DSL → Pallas Mosaic GPU → Pure JAX`)** — Configurable via `SPLATAX_BACKEND=auto|cute|pallas|jax`:
  - **Priority 1 — CuTe DSL (`splatax.kernels`, `nvidia-cutlass-dsl >= 4.8.0`)**: AoS attribute packing, double-buffered `cp.async`, multi-pixel (`2×2` quad / 2-pix-per-lane) rasterizers with `half2` warp reductions and parallel SMEM gradient flush, 32-row coalesced SH evaluation, 128-bit vectorized radix pair sort, 80-register streaming L1+SSIM loss, 6-tensor fused `SelectiveAdam` trainer tail, and zero-unpack FP16/32B/16B inference.
  - **Priority 2 — Pallas Mosaic GPU (`splatax.pallas`, `jax.experimental.pallas.mosaic_gpu`)**: Complete forward and analytical backward GPU fallback suite covering projection, SH, AccuTile intersection/sorting, chunked-prefetch 2DGS/3DGS/Eval3D rasterizers, fused L1+SSIM, and fused `SelectiveAdam`.
  - **Priority 3 — Pure JAX (`splatax._impl`)**: Exact portable reference implementation for CPU execution, `float64`, and non-CUDA targets.
- **Zero-Copy `@jax.jit` Training Loop** — `Trainer` uses `donate_argnums` for in-place optimizer and state updates (`ENTRY_copy=0`), capacity bucketing (`use_bucketing=True`), and visibility-gated SH / optimizer execution.
- **Strict Numerical Parity** — `6.3e-8` RGB MAE and `1.1e-9` alpha MAE vs. upstream `gsplat 1.6.0` (300k Gaussians @ 720p), cross-verified across CuTe DSL, Pallas Mosaic GPU, and pure JAX.

---

## Benchmarks (NVIDIA RTX 5090, `sm_120a`)

Measured on an idle RTX 5090 (`Python 3.12`, `jax[cuda13] >= 0.12.1`, `flax >= 0.12.12`, `nvidia-cutlass-dsl[cu13] >= 4.8.0`, `tile_size=16`, `SH degree=3`):

### End-to-End `Trainer` (L1 + SSIM + Fused 6-Tensor `SelectiveAdam` + Strategy Stats, 1280×720)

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

### Zero-Unpack Compressed Inference (`GaussianInferenceRenderer` → FP16 RGBT)

Reads planar FP32 means, packed FP16 `(quat, scale, opacity)`, and native FP16 / 32B / 16B YCoCg SH3 bitstreams directly in registers (skipping SH loads for culled Gaussians and writing FP16 RGBT directly from the rasterizer):

| Scene & Resolution | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | ---: | ---: | ---: |
| `300k` · 1280×720 (`tile_size=16`) | 0.392 ms (2,553 FPS) | 0.379 ms (2,637 FPS) | **0.378 ms (2,643 FPS)** |
| `300k` · 1920×1080 (`tile_size=16`) | 0.590 ms (1,696 FPS) | 0.581 ms (1,722 FPS) | **0.578 ms (1,729 FPS)** |
| `1M` · 1920×1080 (`tile_size=16`) | 1.009 ms (991 FPS) | 0.971 ms (1,030 FPS) | **0.964 ms (1,037 FPS)** |

---

## Architecture Overview

| Layer | Modules | Key Capabilities |
| :--- | :--- | :--- |
| **Core Rendering & Reference** | `splatax.rendering`, `splatax._ops`, `splatax._impl`, `splatax.cuda` | 2DGS (normals, median depth, distortion loss), 3DGS, 3DGUT / Eval3D (pinhole, ortho, fisheye, F-Theta, windshield distortion, rolling shutter), spinning LiDAR, multi-GPU `distributed=True`, sparse & contributing-Gaussian queries |
| **CuTe DSL GPU Kernels** | `splatax.kernels` | Priority-1 GPU backend: fused 2DGS/3DGS/UT projection, split-SH (deg 0–4), AccuTile + vectorized radix pair sort, tiled 2DGS/3DGS/Eval3D rasterizers, fused L1+SSIM, fused 6-tensor `SelectiveAdam`, zero-unpack inference |
| **Pallas Mosaic GPU Fallback** | `splatax.pallas` (`_mgpu.py`) | Priority-2 GPU fallback built on `jax.experimental.pallas.mosaic_gpu`: full forward & analytical backward kernels for projection, SH, AccuTile intersection/sorting, chunked-prefetch 2DGS/3DGS/Eval3D rasterizers, fused L1+SSIM, and `SelectiveAdam` |
| **Training & Optimization Stack** | `splatax.training`, `splatax.strategy`, `splatax.optimizers`, `splatax.losses` | Flax NNX `Trainer` with zero-copy fused `SelectiveAdam` & capacity bucketing (`BucketedSplats`), `DefaultStrategy`, `MCMCStrategy`, Optax/stateful `SelectiveAdam`, `orbax-checkpoint` & `grain` data loading, regularizers, schedulers |
| **Scene, Sensors & Ecosystem** | `splatax.scene`, `splatax.stage`, `splatax.sensors`, `splatax.geometry`, `splatax.experimental`, `splatax.contrib.dynamic`, `splatax.viewer`, `splatax.profile` | `GaussianScene` & `Stage`, `GaussianInferenceScene` / `GaussianInferenceRenderer` (32B & 16B YCoCg SH3), SE(3) geometry & camera/LiDAR sensors, PLY/SPLAT/PNG export & compression, Viser interactive viewer, 4DGS (`HexPlaneField`, `DeformNetwork`, `DynamicStrategy`) |

---

## Requirements & Installation

- **Python**: `>= 3.12`
- **GPU Stack**: CUDA 13 with `jax[cuda13]>=0.12.1`, `flax>=0.12.12`, `grain>=0.2.19`, `orbax-checkpoint>=0.12.12`, and `nvidia-cutlass-dsl[cu13]>=4.8.0`
- **CPU-Only Execution**: Supported via `JAX_PLATFORMS=cpu` (uses the pure-JAX reference backend)

```bash
git clone https://github.com/imgengineer/splatax.git
cd splatax

# Install runtime dependencies
uv sync

# Or include dev tools (pytest, pytest-cov, ruff)
uv sync --group dev
```

---

## Quickstart

### 1. Differentiable Rendering (`@jax.jit`)

```python
import jax
import jax.numpy as jnp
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
# For 2DGS pass `rasterization_2dgs(...)`; for 3DGUT pass `with_ut=True, with_eval3d=True`.
```

### 2. End-to-End Training (`Trainer`)

```python
from splatax.training import TrainConfig, Trainer, create_splats_from_points

scene = create_splats_from_points(points, colors, sh_degree=3)
config = TrainConfig(mode="3dgs", sh_degree=3, max_steps=30_000, use_bucketing=True)
trainer = Trainer(scene, config=config)

stats = trainer.train_step(step=0, viewmats=viewmats, Ks=Ks, target_rgb=target_rgb)
```

### 3. Zero-Unpack Compressed Inference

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

### 4. CLI Tools & Examples

```bash
# Built-in CLI tools
uv run splatax-train /path/to/colmap --mode 3dgs --strategy default --output splats.ply
uv run splatax-view splats.ply --scene /path/to/colmap
uv run splatax-profile --help

# Self-contained examples (work with synthetic fallbacks or real COLMAP/PLY datasets)
uv run python examples/image_fitting.py --model_type 3dgs
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid
uv run python examples/simple_trainer_2dgs.py --max_steps 500
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/simple_viewer.py --ply /path/to/splats.ply
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
```

---

## Backend Selection, Testing & Code Quality

Control the active execution backend via `SPLATAX_BACKEND`:
- `auto` *(default)*: uses CuTe DSL GPU kernels on CUDA when available, automatically falls back to Pallas Mosaic GPU kernels when CUTLASS is unavailable, and uses pure JAX otherwise (CPU, `float64`, or specialized modes).
- `cute`: forces CuTe DSL kernels (errors if CUDA / CUTLASS is unavailable).
- `pallas`: forces Pallas Mosaic GPU kernels (errors if Mosaic GPU is unavailable).
- `jax`: forces the pure-JAX reference implementation everywhere.

```bash
# Full GPU + CuTe + Pallas Mosaic GPU test suite (129 tests)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q

# Portable CPU test suite (67 tests)
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

# Lint & formatting check
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

---

## License & Acknowledgments

Licensed under **[Apache-2.0](LICENSE)**. Incorporates portions derived from upstream [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0) and LiteGS `fused_ssim` (MIT).
