# Changelog

All notable changes to `splatax` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-02

Initial public release of `splatax` with drop-in [`gsplat 1.6.0`](https://github.com/nerfstudio-project/gsplat) API parity engineered for JAX, Flax NNX, NVIDIA CUTLASS CuTe DSL (CUDA 13), and Pallas Mosaic GPU.

### Core Rendering & Modalities
- **3DGS**: Dense and sparse active-tile rasterization, `packed=True` 2-pass projection, Gaussian ID / per-pixel count / Top-K contributor / `rasterize_to_indices_in_range` queries, and `distributed=True` multi-GPU / multi-process rendering.
- **2DGS**: `rasterization_2dgs` with surface normals, median depth, distortion loss, and `packed=True` CuTe projection.
- **3DGUT / Eval3D**: General all-camera unscented transform (UT) projection and Eval3D rasterization supporting pinhole, OpenCV radial/tangential/thin-prism distortion, orthographic, fisheye, F-Theta, external windshield distortion, rolling shutter, per-ray & camera analytical backward gradients, and `tile_size=8` single-warp AoS rasterization.
- **Spinning LiDAR**: Native `camera_model="lidar"` rolling-shutter tile intersection (`isect_tiles_lidar`), Eval3D LiDAR rasterization (`rasterize_eval3d_lidar`), `RGB-Ed` / hit-distance modes, and `lidar_distance_loss`.
- **Dynamic 4DGS (G-SHARP)**: `HexPlaneField`, `DeformNetwork`, `DeformationTable`, and `DynamicStrategy` under `splatax.contrib.dynamic`.
- **Zero-Unpack Compressed Inference (HiGS-style)**: `GaussianInferenceScene` (cached native FP16 / `32b` / `16b` YCoCg SH3 bitstreams) and `GaussianInferenceRenderer` (backend/precision-aware LRU JIT cache, two-level `16×16` macro-tile → `4×(8×8)` sub-tile culling for `tile_size=8`, FP16 RGBT frame output).

### Three-Tier Execution Stack (`CuTe DSL → Pallas Mosaic GPU → Pure JAX`)
- **CuTe DSL (`splatax.kernels`)**: Priority-1 CUDA 13 backend with AoS packing, double-buffered `cp.async` prefetch, `2×2` quad multi-pixel rasterizers with `half2` warp reductions, coalesced 32-row split-SH (degrees 0–4, native FP16/BF16 coefficients), AccuTile conservative ellipse culling, 128-bit vectorized radix pair sort, 80-register streaming fused L1+SSIM, and 6-tensor fused `SelectiveAdam`.
- **JAX Transform Integration**: Registered `vmap` and `shard_map(check_vma=True)` VMA propagation rules on `cutlass_call_inner_p`, plus differentiable variable-length `all_to_all_tensor_list` and multi-process `cli` launcher in `splatax.distributed`.
- **Pallas Mosaic GPU (`splatax.pallas`)**: Priority-2 GPU fallback with complete forward and analytical backward kernels.
- **Pure JAX (`splatax._impl`)**: Portable exact reference backend supporting CPU execution and `float64`.

### Training, Data Loaders, Metrics & Checkpointing
- **Flax NNX `Trainer` & `splatax-train` CLI**: Zero-copy `donate_argnums` step updates, bounded LRU JIT cache, async `grain` data prefetch and non-blocking logging, exponential `means_lr` decay, SE(3) `CameraOptModule` (`pose_opt`), `BilateralGrid` and `PPISP` appearance compensation, sparse depth supervision, validation evaluation, and `orbax-checkpoint` save/resume persistence.
- **Training Memory & Densification Optimizations**:
  - Quarter-octave `BucketedSplats` capacity growth above 64k Gaussians, paired with in-bucket single-pass GPU gather densification for both `DefaultStrategy` and `MCMCStrategy` (eliminating XLA recompilation and peak VRAM doubling during refinement).
  - Adaptive `max_isects` intersection buffer sizing replacing static worst-case preallocation.
  - O(N log N) host `scipy.spatial.cKDTree` `knn_scale_init` eliminating multi-gigabyte GPU initialization memory spikes.
  - Upstream-aligned 2DGS trainer defaults (`near_plane=0.2`, `far_plane=200.0`, delayed `normal_start_iter`/`dist_start_iter` schedules, detached alpha weighting).
- **Dataset Loaders (`splatax.io_manager`)**: Full-model COLMAP `.txt`/`.bin` parser (`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `OPENCV_FISHEYE`, `FULL_OPENCV`) with pure-NumPy undistortion, scene normalization, train/val split, and sparse depth maps; `EndoNeRFParser`/`EndoNeRFDataset`; and NVIDIA NCore v4 (`NCoreParser`, `NCoreDataset`, `load_ncore_lidar_gt`).
- **Evaluation Metrics (`splatax.metrics`)**: Pure-JAX `psnr`, `ssim`, `compute_image_metrics`, and `LPIPS` supporting standard Zhang et al. 5-stage AlexNet/VGG16 pretrained weights with explicit fallback notification for offline Gabor mode.
- **Export, Compression & Tooling**: PLY (uncompressed & compressed decode via `load_ply_to_splats`), SPLAT, memory-bounded `PngCompression`, interactive Viser viewer (`splatax-view`), `splatax-profile`, and reproducible benchmark scripts (`examples/benchmarks/`).
- **Mip-NeRF 360 End-to-End Evaluation (`docs/eval.md`, `examples/benchmarks/eval_m360.py`)**: Full 70-run reproduction of upstream `gsplat` `eval.html` tables (3DGS Default 7k/30k, 8-config Feature Ablation, and 2DGS No-Reg + Normal/Distortion Reg across all 7 scenes) with per-scene breakdowns and isolated train/eval scripts.

### Packaging & CI
- Default Linux CUDA 13 + CuTe DSL dependency stack (`uv sync` / `pip install splatax`), automatic CPU `jax` fallback on non-Linux platforms, and optional `[ncore]` extra.
- Clean zero-XLA-init `import splatax` compatible with `jax.distributed.initialize()`.
- GitHub Actions CI (Ruff lint/format, `uv lock --check`, CPU fallback test suite, wheel/sdist build check) and OIDC Trusted Publishing release workflow.
