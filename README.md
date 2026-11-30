# splatax

**A high-performance JAX, Flax NNX, and NVIDIA CUTLASS CuTe DSL implementation of [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.6.0).**

`splatax` provides drop-in API parity with `gsplat` across **3DGS**, **2DGS**, **3DGUT / Eval3D**, **spinning LiDAR**, **distributed multi-GPU rendering**, **compressed inference**, and **dynamic 4DGS** — powered by custom CuTe DSL GPU kernels under `@jax.jit` with exact pure-JAX fallbacks for CPU and portable execution.

---

## Highlights

- **Drop-in `gsplat 1.6.0` API** — `rasterization`, `rasterization_2dgs`, `fully_fused_projection*`, `spherical_harmonics`, `isect_tiles`, `DefaultStrategy`, `MCMCStrategy`, `SelectiveAdam`, `Stage`, `GaussianScene`, `GaussianInferenceRenderer`, and a `splatax.cuda` compatibility shim.
- **Custom CuTe DSL GPU Kernel Suite** — Hand-tuned forward & analytical backward kernels for 3DGS/2DGS/UT projection, tiled rasterization, Eval3D inline-ray rendering, split-SH evaluation, AccuTile intersection + radix sorting, fused L1+SSIM loss, 6-tensor fused `SelectiveAdam`, and zero-unpack FP16/32B/16B inference.
- **Strict Numerical Parity** — `6.3e-8` RGB MAE and `1.1e-9` alpha MAE vs. upstream `gsplat 1.6.0` (300k Gaussians @ 720p), with all parameter gradients matching within `~1e-5` relative error.
- **3-Tier Backend Dispatch (`CuTe → Pallas → Pure JAX`)** — Prioritize CuTe DSL on CUDA, automatically fall back to Pallas-Triton GPU kernels when CUTLASS is unavailable, and run pure JAX anywhere (`SPLATAX_BACKEND=auto|cute|pallas|jax`).

---

## Performance (RTX 5090)

Measured on identical scenes (`SH degree=3`, `tile_size=16`, steady-state wall time) comparing upstream **`gsplat 1.6.0`** (PyTorch 2.15 + CUDA 13.2) against **`splatax`** (`@jax.jit` with Priority-1 **CuTe DSL** and Priority-2 **Pallas-Triton** backends):

### Rendering & Training

| Benchmark | `gsplat 1.6.0` (unpacked) | `splatax` (`Pallas`) | `splatax` (`CuTe`) | CuTe vs. `gsplat` |
| :--- | ---: | ---: | ---: | ---: |
| `100k` 800×600 · 3DGS fwd / fwd+bwd | 2.63 / 3.30 ms | 0.32 / 1.70 ms | **0.25 / 0.65 ms** | **10.5× / 5.1×** |
| `100k` 800×600 · 2DGS fwd / fwd+bwd | 5.04 / 5.96 ms | 0.48 / 2.64 ms | **0.36 / 0.99 ms** | **14.0× / 6.0×** |
| `100k` 800×600 · 3DGUT+Eval3D fwd / fwd+bwd | 2.74 / 5.93 ms | 0.95 / 3.60 ms | **0.53 / 1.44 ms** | **5.2× / 4.1×** |
| `300k` 1280×720 · 3DGS fwd / fwd+bwd | 2.84 / 4.06 ms | 0.50 / 2.55 ms | **0.41 / 1.02 ms** | **6.9× / 4.0×** |
| `300k` 1280×720 · Full `Trainer` (L1 + SSIM + Strategy) | 6.95 ms *(L1 only)* | 3.60 ms (278 step/s) | **1.57 ms** (637 step/s) | **4.4×** |
| `1M` 1920×1080 · 3DGS fwd / fwd+bwd | 4.27 / 11.65 ms | 1.74 / 4.98 ms | **1.09 / 2.16 ms** | **3.9× / 5.4×** |

### Zero-Unpack Compressed Inference (`GaussianInferenceRenderer` → FP16 RGBT)

Reads planar FP32 means, packed FP16 `(quat, scale, opacity)`, and native FP16 / 32B / 16B YCoCg SH3 bitstreams directly in registers (skipping SH loads for culled Gaussians and writing FP16 RGBT straight from the rasterizer):

| Scene & Resolution | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | ---: | ---: | ---: |
| `300k` · 1280×720 (`tile_size=16`) | 0.392 ms (2,553 FPS) | 0.379 ms (2,637 FPS) | **0.378 ms (2,643 FPS)** |
| `300k` · 1920×1080 (`tile_size=16`) | 0.590 ms (1,696 FPS) | 0.581 ms (1,722 FPS) | **0.578 ms (1,729 FPS)** |
| `1M` · 1920×1080 (`tile_size=16`) | 1.009 ms (991 FPS) | 0.971 ms (1,030 FPS) | **0.964 ms (1,037 FPS)** |

---

## Architecture Overview

| Layer | Modules | Key Capabilities |
| :--- | :--- | :--- |
| **Core Rendering** | `splatax.rendering`, `splatax._ops`, `splatax.cuda` | 3DGS, 2DGS (normals, median depth, distortion loss), 3DGUT / Eval3D (pinhole, ortho, fisheye, F-Theta, windshield distortion, rolling shutter), spinning LiDAR, multi-GPU `distributed=True`, sparse & contributing-Gaussian queries |
| **CuTe GPU Kernels** | `splatax.kernels` | Priority-1 GPU backend: fused 3DGS/2DGS/UT projection, split-SH (deg 0–4), AccuTile + radix pair sort, tiled 3DGS/2DGS/Eval3D rasterizers, fused L1+SSIM, fused 6-tensor `SelectiveAdam`, zero-unpack inference |
| **Pallas GPU Fallback** | `splatax.pallas` | Priority-2 GPU fallback (auto-selected when CuTe is unavailable or `SPLATAX_BACKEND=pallas`): full Pallas-Triton forward & analytical backward suite covering projection, SH, AccuTile intersection, 3DGS/2DGS/Eval3D rasterization, fused L1+SSIM, and `SelectiveAdam` |
| **Training Stack** | `splatax.training`, `splatax.strategy`, `splatax.optimizers`, `splatax.losses` | Flax NNX `Trainer` with zero-copy fused `SelectiveAdam` & capacity bucketing (`BucketedSplats`), `DefaultStrategy`, `MCMCStrategy`, Optax/stateful `SelectiveAdam`, losses, regularizers, schedulers |
| **Modular Scene & Ecosystem** | `splatax.scene`, `splatax.stage`, `splatax.sensors`, `splatax.geometry`, `splatax.experimental`, `splatax.contrib.dynamic` | `GaussianScene` & `Stage`, `GaussianInferenceScene` / `GaussianInferenceRenderer` (32B & 16B YCoCg SH3), SE(3) geometry & camera/LiDAR sensors, PLY/SPLAT/PNG export & compression, Viser viewer, 4DGS (`HexPlaneField`, `DeformNetwork`, `DynamicStrategy`) |

---

## Installation

Requires **Python 3.12+** and **CUDA 13** (for GPU CuTe kernels; CPU-only execution works via `JAX_PLATFORMS=cpu`).

```bash
git clone https://github.com/imgengineer/splatax.git
cd splatax
uv sync --group dev
```

---

## Quickstart

### 1. Differentiable Rendering (`@jax.jit`)

```python
import jax
import jax.numpy as jnp
from splatax import rasterization

@jax.jit
def render(means, quats, scales, opacities, colors, viewmats, Ks):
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
```

### 2. Zero-Unpack Compressed Inference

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

### 3. Training, Viewer & Examples

```bash
# Built-in CLI tools
uv run splatax-train /path/to/colmap --mode 3dgs --strategy default --output splats.ply
uv run splatax-view splats.ply --scene /path/to/colmap

# Self-contained examples (work with synthetic fallbacks or real COLMAP/PLY datasets)
uv run python examples/image_fitting.py --model_type 3dgs
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid
uv run python examples/simple_trainer_2dgs.py --max_steps 500
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
```

---

## Backend Selection & Testing

Control execution backend via `SPLATAX_BACKEND`:
- `auto` *(default)*: uses CuTe DSL GPU kernels on CUDA when available, automatically falls back to Pallas GPU kernels when CUTLASS is unavailable, and uses pure JAX otherwise (CPU, float64, or specialized modes).
- `cute`: forces CuTe DSL kernels (errors if CUDA/CUTLASS is unavailable).
- `pallas`: forces Pallas-Triton GPU kernels (errors if Pallas GPU is unavailable).
- `jax`: forces the pure-JAX reference implementation everywhere.

```bash
# Full GPU + CuTe + Pallas test suite (92 tests)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -v

# Portable CPU test suite (67 tests)
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -v

# Lint & format check
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

## License

Apache-2.0
