# Changelog

All notable changes to `splatax` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Silent truncation under `jax.jit`**: when a traced `rasterization` / `rasterization_2dgs` call needed more tile-Gaussian intersections than the static `max_isects` arena holds, the excess was dropped without any signal. `meta` now carries `isect_overflow` (bool) and `max_isects_required` (the `max_isects` that fits the input) on every backend, for dense and LiDAR tiling.
- **`Trainer`**: arena growth is driven by the unclamped requirement, is no longer capped at the static default, also covers small scenes (`<= 8192` Gaussians), `adaptive_max_isects=False` and the pose / appearance / depth step, and emits a `RuntimeWarning` when an overflow is observed.
- **`splatax-view`**: a view that overflows the arena is re-rendered with a larger one instead of dropping Gaussians.
- **`packed=True` under tracing**: the pure-JAX and Pallas backends now raise the same actionable `ValueError` as CuTe (`pass packed=False inside @jax.jit`) instead of a `ConcretizationTypeError`.
- **`Trainer` with `use_bucketing=True`, second copy of the state on the device**: training runs on a capacity bucket, and the arrays that the scene, the optimizers and the strategy hold themselves stayed on the device next to it: the initial ones from the first step on, and after a `sync_bucket()`, `evaluate()`, `save_checkpoint()`, `export()` or read of a parameter during training a full copy of every parameter and Adam moment, for the rest of the run. The training step that follows now drops them. On Mip-NeRF 360 garden (RTX 5090) with one sync after 7,000 steps, the memory in use after the next step goes from 1.44 GB to 0.76 GB for `mcmc_1m` and from 5.47 GB to 3.16 GB for `default`, and the peak of the `default` run from 7.44 GB to 6.32 GB. Reading is unchanged: `get_value()`, indexing, the optimizer states and `strategy_state` still synchronize first and return current values, and arrays obtained earlier stay valid. Only `Variable.get_raw_value()`, which skips the synchronization, now returns an empty array during training instead of an outdated one.

### Performance
- **Default densification on the host**: the host-side refine (`refine_default_host_arrays`, `DefaultStrategy`) took each Gaussian's largest scale with `np.max(np.exp(scales), axis=-1)`, which NumPy reduces at about 20 ns per row over a short trailing axis (roughly 200 ms per refine at 4.6M Gaussians). The trailing axis is now folded column by column with bit-identical results.
- **`examples/benchmarks/eval_m360.py`**: MCMC runs start one capacity bucket below the one that holds `cap_max`, and 3DGS default-strategy runs start at `2**20`, which skips the early bucket changes (each recompiles the CuTe kernels, about 2.5 s) without changing the final bucket.
- **`Trainer` with `use_bucketing=True`, exactly full bucket**: when the Gaussian count exactly filled its capacity bucket (MCMC with `cap_max` equal to a bucket size such as `2**20`, or `bucket_min_size == cap_max`), the trainer dropped the persistent bucket and every refine went through the strategy's host path. The bucket is now kept whenever bucketing is on. An MCMC refine step at 1M Gaussians goes from 174 ms to 32 ms; with `cap_max = 2**20` on Mip-NeRF 360 garden (RTX 5090), 30k training goes from 116 s to 86 s and peak memory from 1.79 GB to 1.36 GB, with unchanged quality metrics.
- **`Trainer` with `use_bucketing=True`, refine planning on device**: an in-bucket refine used to copy the bucket's means, scales, quaternions, opacities and densification statistics to the host and plan the refine there in NumPy. For `DefaultStrategy` the per-Gaussian decisions, the gather index and the split children are now computed on device; the host reads back one byte per Gaussian (for the counts and the scene hooks) and draws the split noise from the same NumPy stream as before. For `MCMCStrategy` the host still draws the relocation and growth samples from the opacities, so the same Gaussians are picked, and the scales, opacities and gather index are updated on device. A refine step takes 43 ms instead of 342 ms at 5M Gaussians (`default`) and 16 ms instead of 34 ms at 1M (`mcmc`). With the benchmark bucket policy above, Mip-NeRF 360 garden on an RTX 5090 goes from 81 s to 60 s at 7k and from 334 s to 277 s at 30k for `default`, and from 96 s to 82 s for `mcmc_1m`, with quality metrics and peak memory within run-to-run variation. The result is the host plan's up to float32 rounding: a value within one ulp of a threshold can be decided the other way. The internal `plan_default_refine_host` and `plan_mcmc_refine_host` of `splatax.strategy.ops` are replaced by `plan_default_refine_device` and `plan_mcmc_refine_device`.
- **CuTe 3DGS forward rasterizer, per-warp culling**: on the training path (AoS staging, `tile_size=16`) each warp shades an 8x4 block of a tile's pixels. A warp now tests every staged Gaussian against its block, using the bounding box of the region where the Gaussian's alpha can reach the blend threshold, and its pixels visit only the Gaussians that pass. The test is conservative in float32, so the image is bit-identical. The forward kernel executes 38% fewer instructions at 1M Gaussians and 52% fewer at 5M and takes 23% and 31% less time. On Mip-NeRF 360 garden (RTX 5090), 30k training goes from 81.6 s to 79.5 s for `mcmc_1m` and from 276 s to 269 s for `default`, with quality metrics and peak memory within run-to-run variation.

### Documentation
- Documented the `jax.jit` contract of the functional API (`packed=False`, static `max_isects`, overflow reporting) and corrected the migration guide, which claimed the default call works inside `@jax.jit`.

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
