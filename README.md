# jaxgs

**A high-performance JAX, Flax NNX, and NVIDIA CUTLASS CuTe DSL implementation of [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.6.0).**

`jaxgs` provides drop-in API parity with `gsplat` across **3DGS**, **2DGS**, **3DGUT / Eval3D**, **spinning LiDAR**, **distributed multi-GPU rendering**, **compressed inference**, and **dynamic 4DGS** — powered by custom CuTe DSL GPU kernels under `@jax.jit` with exact pure-JAX fallbacks for CPU and portable execution.

---

## Highlights

- **Drop-in `gsplat 1.6.0` API** — `rasterization`, `rasterization_2dgs`, `fully_fused_projection*`, `spherical_harmonics`, `isect_tiles`, `DefaultStrategy`, `MCMCStrategy`, `SelectiveAdam`, `Stage`, `GaussianScene`, `GaussianInferenceRenderer`, and a `jaxgs.cuda` compatibility shim.
- **Custom CuTe DSL GPU Kernel Suite** — Hand-tuned forward & analytical backward kernels for 3DGS/2DGS/UT projection, tiled rasterization, Eval3D inline-ray rendering, split-SH evaluation, AccuTile intersection + radix sorting, fused L1+SSIM loss, 6-tensor fused `SelectiveAdam`, and zero-unpack FP16/32B/16B inference.
- **Strict Numerical Parity** — `6.3e-8` RGB MAE and `1.1e-9` alpha MAE vs. upstream `gsplat 1.6.0` (300k Gaussians @ 720p), with all parameter gradients matching within `~1e-5` relative error.
- **Full `@jax.jit` & Pure-JAX Portability** — Switch backends transparently via `JAXGS_BACKEND=auto|cute|jax`; every primitive runs on both CUDA GPUs and CPUs.

---

## Performance (RTX 5090)

Measured on identical scenes (`SH degree=3`, `tile_size=16`, steady-state wall time) comparing upstream **`gsplat 1.6.0`** (PyTorch 2.15 + CUDA 13.2) against **`jaxgs`** (`@jax.jit` + CuTe DSL):

### Rendering & Training

| Benchmark | `gsplat 1.6.0` (unpacked) | `gsplat 1.6.0` (packed) | `jaxgs` (`@jax.jit`) | Speedup vs. `gsplat` |
| :--- | ---: | ---: | ---: | ---: |
| `100k` 800×600 · 3DGS fwd / fwd+bwd | 2.63 / 3.30 ms | 4.94 / 5.73 ms | **0.27 / 0.97 ms** | **9.7× / 3.4×** |
| `100k` 800×600 · 2DGS fwd / fwd+bwd | 5.04 / 5.96 ms | — | **0.38 / 1.30 ms** | **13.2× / 4.6×** |
| `100k` 800×600 · 3DGUT+Eval3D fwd / fwd+bwd | 2.74 / 5.93 ms | — | **0.68 / 1.80 ms** | **4.1× / 3.3×** |
| `300k` 1280×720 · 3DGS fwd / fwd+bwd | 2.84 / 4.06 ms | 5.19 / 6.62 ms | **0.47 / 1.61 ms** | **6.1× / 2.5×** |
| `300k` 1280×720 · Train Step (L1 + SelectiveAdam) | 6.95 ms | 9.49 ms | **2.18 ms** (459 step/s) | **3.2×** |
| `1M` 1920×1080 · 3DGS fwd / fwd+bwd | 4.27 / 11.65 ms | 6.86 / 14.84 ms | **1.23 / 3.37 ms** | **3.5× / 3.5×** |

### Zero-Unpack Compressed Inference (`GaussianInferenceRenderer` → FP16 RGBT)

Reads planar FP32 means, packed FP16 `(quat, scale, opacity)`, and native FP16 / 32B / 16B YCoCg SH3 bitstreams directly in registers (skipping SH loads for culled Gaussians and writing FP16 RGBT straight from the rasterizer):

| Scene & Resolution | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | ---: | ---: | ---: |
| `300k` · 1280×720 (`tile_size=16`) | 0.425 ms (2,353 FPS) | 0.414 ms (2,417 FPS) | **0.412 ms (2,426 FPS)** |
| `300k` · 1920×1080 (`tile_size=16`) | 0.619 ms (1,616 FPS) | 0.610 ms (1,639 FPS) | **0.607 ms (1,649 FPS)** |
| `1M` · 1920×1080 (`tile_size=16`) | 1.142 ms (876 FPS) | 1.116 ms (896 FPS) | **1.101 ms (908 FPS)** |

---

## Architecture Overview

| Layer | Modules | Key Capabilities |
| :--- | :--- | :--- |
| **Core Rendering** | `jaxgs.rendering`, `jaxgs._ops`, `jaxgs.cuda` | 3DGS, 2DGS (normals, median depth, distortion loss), 3DGUT / Eval3D (pinhole, ortho, fisheye, F-Theta, windshield distortion, rolling shutter), spinning LiDAR, multi-GPU `distributed=True`, sparse & contributing-Gaussian queries |
| **CuTe GPU Kernels** | `jaxgs.kernels` | Fused 3DGS/2DGS/UT projection, split-SH (deg 0–4), AccuTile + radix pair sort, tiled 3DGS/2DGS/Eval3D rasterizers, fused L1+SSIM, fused 6-tensor `SelectiveAdam`, zero-unpack inference |
| **Training Stack** | `jaxgs.training`, `jaxgs.strategy`, `jaxgs.optimizers`, `jaxgs.losses` | Flax NNX `Trainer` with buffer donation & capacity bucketing (`BucketedSplats`), `DefaultStrategy`, `MCMCStrategy`, Optax/stateful `SelectiveAdam`, losses, regularizers, schedulers |
| **Modular Scene & Ecosystem** | `jaxgs.scene`, `jaxgs.stage`, `jaxgs.sensors`, `jaxgs.geometry`, `jaxgs.experimental`, `jaxgs.contrib.dynamic` | `GaussianScene` & `Stage`, `GaussianInferenceScene` / `GaussianInferenceRenderer` (32B & 16B YCoCg SH3), SE(3) geometry & camera/LiDAR sensors, PLY/SPLAT/PNG export & compression, Viser viewer, 4DGS (`HexPlaneField`, `DeformNetwork`, `DynamicStrategy`) |

---

## Installation

Requires **Python 3.12+** and **CUDA 13** (for GPU CuTe kernels; CPU-only execution works via `JAX_PLATFORMS=cpu`).

```bash
git clone https://github.com/imgengineer/jax-gs.git
cd jax-gs
uv sync --group dev
```

---

## Quickstart

### 1. Differentiable Rendering (`@jax.jit`)

```python
import jax
import jax.numpy as jnp
from jaxgs import rasterization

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
from jaxgs.scene import GaussianInferenceScene
from jaxgs.experimental.render import GaussianInferenceRenderer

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
uv run jaxgs-train /path/to/colmap --mode 3dgs --strategy default --output splats.ply
uv run jaxgs-view splats.ply --scene /path/to/colmap

# Self-contained examples (work with synthetic fallbacks or real COLMAP/PLY datasets)
uv run python examples/image_fitting.py --model_type 3dgs
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid
uv run python examples/simple_trainer_2dgs.py --max_steps 500
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
```

---

## Backend Selection & Testing

Control execution backend via `JAXGS_BACKEND`:
- `auto` *(default)*: uses CuTe DSL GPU kernels on CUDA for float32/inference workloads and pure JAX otherwise.
- `cute`: forces CuTe DSL kernels (errors if CUDA/CUTLASS is unavailable).
- `jax`: forces the pure-JAX reference implementation everywhere.

```bash
# Full GPU + CuTe test suite (75 tests)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -v

# Portable CPU test suite (66 tests)
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -v

# Lint & format check
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

## License

Apache-2.0
