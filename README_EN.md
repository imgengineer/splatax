<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo.svg">
  <img alt="splatax" src="https://raw.githubusercontent.com/imgengineer/splatax/main/assets/splatax-logo.svg" width="380">
</picture>

**An open-source JAX, Flax NNX, Pallas Mosaic GPU, and NVIDIA CUTLASS CuTe DSL library for differentiable Gaussian splatting.**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX 0.12.2" src="https://img.shields.io/badge/JAX-0.12.2-334155?style=flat-square&labelColor=0F172A">
  <img alt="CuTe DSL 4.9+" src="https://img.shields.io/badge/CuTe%20DSL-4.9%2B%20(CUDA%2013)-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <a href="https://github.com/imgengineer/splatax/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/imgengineer/splatax/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/imgengineer/splatax/actions/workflows/docs.yml"><img alt="Docs" src="https://github.com/imgengineer/splatax/actions/workflows/docs.yml/badge.svg"></a>
  <a href="https://github.com/imgengineer/splatax/blob/main/LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A"></a>
</p>

[简体中文](https://github.com/imgengineer/splatax/blob/main/README.md) | **English** | [Documentation](https://imgengineer.github.io/splatax/en/) | [Mip-NeRF 360 Eval](https://github.com/imgengineer/splatax/blob/main/docs/eval_en.md) | [Changelog](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) | [Contributing](https://github.com/imgengineer/splatax/blob/main/CONTRIBUTING.md) | [Issues](https://github.com/imgengineer/splatax/issues)

</div>

---

`splatax` is a high-performance library for differentiable Gaussian Splatting in the JAX ecosystem. It implements the method introduced in the SIGGRAPH 2023 paper [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) together with its subsequent extensions: **3DGS**, **2DGS**, **3DGUT** with distorted and rolling-shutter cameras, **dynamic 4DGS**, and **spinning LiDAR**. Gaussians and cameras are immutable pytrees, rendering is a pure function, and a training step maps one state to the next, so `jax.jit`, `jax.grad`, and Optax apply as in any other JAX program. Three independent backends implement every operator: **Pallas Mosaic GPU**, **CuTe DSL**, and **Pure JAX**.

`splatax` began as a port of [gsplat](https://github.com/nerfstudio-project/gsplat). Since `v0.2.0`, its API follows JAX and Flax instead, and the old names are gone. [Migrate from splatax v0.1](https://imgengineer.github.io/splatax/en/migration/migration_v02.html) lists what replaces them; code that still needs them can stay with `v0.1.11`.

## News

### v0.2.3

- **Faster Rendering**: With the Pallas backend, `render` knows whether the reserved memory was enough before the image is ready, and no longer waits for this flag and its copy. The validation views of the seven Mip-NeRF 360 scenes take 0.66 ms on average instead of 0.82 ms, and 0.57 ms instead of 0.71 ms with 2DGS. Of several views in a row, the next one can start while the GPU still renders this one. Use `jax.block_until_ready` to measure times.
- **JAX 0.12.2**: The requirement is now `jax[cuda13]>=0.12.2,<0.12.3`. For the time being, flax is installed from a fixed commit of its main branch, which needs `git`.

Everything else is the same as in `v0.2.2`. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for all changes.

### v0.2.2

- **Faster Rendering**: On a GPU, one kernel of `render` now activates and projects the Gaussians and shades only the visible ones, unless gradients are needed. The validation views of the seven Mip-NeRF 360 scenes take 0.82 ms on average instead of 0.95 ms, and 0.71 ms instead of 0.91 ms with 2DGS, and need less memory. Evaluations during a training and `splatax-view` get faster as well.

Everything else is the same as in `v0.2.1`. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for all changes.

### v0.2.1

- **Corrected an Out-of-Bounds Write**: On a GPU, `train_step` wrote beyond the end of an array if one step was repeated with `state.replace(step=...)`, which could damage data or crash. Normal trainings were not affected.
- **The Benchmark of Training Steps Works Again**: `examples/benchmarks/bench_throughput.py` crashed for this reason. It now times ten consecutive steps, so that its result also contains the updates of the higher spherical harmonics, which happen in every tenth step.

Everything else is the same as in `v0.2.0`. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for all changes.

### v0.2.0

- **Before You Upgrade**: The API follows JAX and Flax instead of `gsplat`, and the old names are gone. [Migrate from splatax v0.1](https://imgengineer.github.io/splatax/en/migration/migration_v02.html) lists what replaces them. Programs that need them can stay on `v0.1.11`. PLY files and the checkpoints and options of `splatax-train` still work, except for `--shN-moment-dtype`, which is now `--storage`. An existing installation needs `uv sync` again.
- **Pytrees and Pure Functions**: Gaussians, cameras, and the state of a training are immutable pytrees, and `render`, `create_state`, `train_step`, and `evaluate` map them to new ones. The optimizer is an Optax transformation, the learned modules are Flax NNX modules, and `splatax.densify` brings densification to training loops of your own.
- **Training in Half the Time with 40% Less Memory**: On an RTX 5090 with an empty compilation cache, 30,000 steps on the seven Mip-NeRF 360 scenes take 35 s on average instead of 76 s, and the peak memory is 1.8 GB instead of 3.0 GB. PSNR, SSIM, and LPIPS differ by no more than between two runs with the same settings. `--deterministic` adds only 9 to 13% to the time of the kernels in a step.
- **Much Faster Rendering Outside `jax.jit`**: `render` now runs a compiled function. A view of Counter (1.2M Gaussians) takes 3 ms instead of 28 ms, and 7 ms instead of 48 ms with its gradient.
- **Corrected Results**: 2DGS no longer leaves out some of the surfels that are seen almost edge-on. The camera gradient of 2DGS no longer starts from whatever was in memory in trainings with `pose_opt`. The gradient of the 3DGUT depth image contains the depths of the Gaussians.

The Mip-NeRF 360 tables below were measured with `v0.2.1`, which trains in the same way, their render times with `v0.2.3`, and the microbenchmarks with `v0.1.8`. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for all changes.

### v0.1.11

- **Corrected 2DGS Rendering**: On a GPU, `v0.1.1` to `v0.1.10` drew some surfels next to the camera over large parts of the image or left them out. With the default `near_plane` of 0.01, trained Mip-NeRF 360 models had wrong pixels in 28% of the views. The PSNR of their test views is now 28.7 dB on average instead of 26.6 dB. We recommend this update to everyone who renders 2DGS models.

The evaluation tables show the results of earlier releases. They use a near plane of 0.2, with which the results do not change. 3DGS and 3DGUT are the same as in `v0.1.10`. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for all changes.

### v0.1.10

- **Before You Upgrade**: `splatax-train` uses capacity buckets by default, so the model of a `--deterministic` run differs from that of `v0.1.9`. `--no-use-bucketing` restores the old behavior. `--absgrad` in the two COLMAP examples uses a densification threshold of 0.0006, and `examples/simple_trainer_2dgs.py` undistorts images with lens distortion first.
- **Far Less Recompilation by Default**: Without a compilation cache, compiling takes 21 s instead of 209 s in the first 15,000 steps on Room.
- **Less Memory with Buckets**: The trainer no longer holds the model twice while evaluating, saving a checkpoint, or exporting. With 2.1M Gaussians on Garden, the peak memory of the whole run is 2.67 GiB, and 3.29 GiB without buckets.
- **Corrected Training and Resuming**: Pixels of undistorted images that the photo does not show are no longer trained as black. A resumed run goes on with the scene scale of its checkpoint. Checkpoints saved on a GPU can be loaded on a computer without one.
- **Two Compiled Examples**: A training step of `examples/simple_trainer_2dgs.py` and `examples/dynamic_surgical_trainer.py` takes 10 to 16 ms instead of 600 to 1,020 ms.

The evaluation tables show the results of earlier releases. Training steps do not take longer than in `v0.1.9`, and without buckets, 3DGS training in deterministic mode is bitwise equal to it. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for all changes.

### v0.1.9

- **Before You Upgrade**: `splatax-train --mode 2dgs` now removes Gaussians with an opacity below 0.05 instead of 0.005, so models have about a third fewer Gaussians. The scene scale of COLMAP data is now 1.1 times the largest distance of a camera from the mean camera position. Both are as in `gsplat`. Some inputs that used to pass without notice now raise an error, for example a misspelled `render_mode`, `backgrounds` with a wrong number of channels, and SH coefficients without `sh_degree`.
- **Corrected Results That Were Wrong Without Notice**: The depth-only modes took the background color for a depth. With several cameras per batch, `depth_loss` used only the depth map of the first one. LiDAR sensors that cover less than 360 degrees of azimuth lost some rays. `Trainer.evaluate()` ignored the vignetting and the response curve learned by PPISP.
- **Larger Inputs**: Three kinds of GPU kernels failed to launch with very many tiles or Gaussians and now run. With arrays of 2^31 or more elements, the GPU kernels read and wrote wrong addresses. They now use 64-bit offsets or raise an error.
- **Less Memory for Loading, Faster Depth Supervision**: The images of a camera share their undistortion maps, so 200 images of 2000×1500 pixels take 0.38 GiB instead of 5.85 GiB. `--depth-loss` no longer compiles a training step for every number of sparse points, so the first 60 steps on Room take about 9 s instead of 50 s.
- **More Command-Line Options**: `splatax-train` has 11 new options, including `--seed`, `--sh-degree`, `--antialiased`, and `--absgrad`.

The evaluation tables show the results of earlier releases. Renders of 10 trained models are bitwise equal to those of `v0.1.8`, and training steps do not take longer. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for all changes.

### v0.1.8

- **2DGS Training Matches `gsplat`**: Densification uses the same screen-space gradient as `gsplat 1.6.0`, and the gradient of the normal consistency loss also reaches the depth map. On Mip-NeRF 360, 2DGS reaches 28.97 dB with 1.85M Gaussians (`gsplat`: 29.04 dB with 1.85M), and 28.14 dB with normal and distortion regularization (`gsplat`: 28.03 dB). New tests check 2DGS and 3DGUT against values computed with `gsplat`.
- **Corrected 3DGUT Projection**: With `with_ut=True`, Gaussians at the image border were misplaced, and some of them got radii of thousands of pixels.
- **Safer Rendering and Training**: A view that needs more tile-Gaussian intersections than the buffer holds is rendered again instead of losing Gaussians. A failed training step no longer loses the model, and a checkpoint replaces the previous one only after it is complete.
- **Better Command-Line Defaults**: `splatax-train --strategy mcmc` uses the settings of 3DGS-MCMC, the learning rate of the positions decays as in `gsplat`, and a checkpoint is also saved after 7,000 steps.

See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for all changes.

### v0.1.7.1

- **`nvidia-cutlass-dsl` Is Now Optional**: The default install no longer includes it (proprietary NVIDIA license). Install the `cute` extra for the CuTe DSL backend (`uv sync --extra cute`).
- **Fixed Fresh Installs That Could Not Be Imported**: `flax 0.12.12`, the latest release, cannot be imported with JAX 0.12.2, so the JAX requirement is now `>=0.12.1,<0.12.2`.
- **Evaluation SSIM Matches `gsplat`**: `splatax.metrics.ssim` now computes SSIM as TorchMetrics does, and the benchmark numbers come from a complete 70-run suite of the `v0.1.7` tag.
- **Modular Source Tree**: Large modules are split into smaller files. The public API is unchanged, and every benchmark configuration compiles to the same GPU code as in `v0.1.7`.

### v0.1.7

- **Three-Phase Pallas Mosaic GPU Kernel Optimization Campaign (3DGS / 2DGS / MCMC / Fused Inference)**:
  - **2DGS Full-Pipeline Fusion & Balanced Tile Emission**: Fused SH3 into zero-barrier `pack_aos_2dgs` (`1,519 GB/s`), fused `exp/sigmoid` + AccuTile counting into `proj_2dgs_fwd`, and fused in-place `quats/scales` Adam into `proj_2dgs_bwd`; added inline `3×3` ellipse+lowpass union bitmasks with `split_big` in 2DGS tile emission (`emit_tiles` `62.7 → 35.5 μs`, `1.77×`, `3.46×` less DRAM read); enabled surgical high-res 2DGS forward Split-K and precomputed `s_cof[9]` in backward; eliminated 7 auxiliary XLA kernels.
  - **3DGS Surgical Forward Split-K, Streaming Fused Loss, 64-Reg Radix Sort & Pre-Scaled AoS**: Rewrote `single_pass_fused_loss_pallas` as a 16-row sliding-register vertical-strip streaming kernel (`-21.7%` warp insts, `-7.8` to `-11.2 μs` net); cut OneSweep radix-sort scatter to 64 regs with 1D TMA key prefetch (doubling occupancy to `66.7%`, `-22.4%` 6-pass sort); added surgical outlier forward Split-K for 3DGS (`bit-31` dual-stride backward checkpoints `fwd=256/bwd=128` + head-scheduled trailing `2×` checkpoints, cutting forward `242.1 → 197.4 μs`) plus pre-scaled AoS conics and shared-`rcp` sub-tile culling; upgraded the `SelectiveAdam` trainer tail (`vis_words + fns.b32` 0-barrier) and `mcmc_inject_noise_pallas` (CTA early exit, logit-space skip, hardware `sin/cos.approx.ftz.f32`; `30 regs` at `99.5%` GDDR7 roofline).
  - **Zero-Unpack Compressed Inference Breaks 2,000 FPS Across All 7 Real Scenes**: Added lazily cached per-128-Gaussian world-space AABB frustum early exit on `GaussianInferenceScene` (`51.8%–64.3%` blocks culled, zero false culls), unified `ts=8` and `ts=16` into one 256-thread `4×4` half-warp kernel with single-CTA surgical Split-K, pre-scaled `(-0.5*LOG2E, -LOG2E, -0.5*LOG2E)` AoS conics, and 5-op Horner + 1-op `ex2.approx.ftz.f32` (`40 regs`, full occupancy). Across all 7 real Mip-NeRF 360 `default` 30k checkpoints on RTX 5090, Pallas averages **`2,000–2,168 FPS`** across all 6 configurations (`0.461–0.500 ms/frame`, **`1.23×–1.42×`** faster than CuTe; up to **`2,925 FPS`** on `bonsai`; cross-backend min PSNR `≥ 75.25 dB`).
- **Full-Pipeline CuTe DSL Kernel Optimization Campaign (SM80+ Compatible)**: Overhauled CuTe 3DGS, 2DGS, MCMC, and fused inference kernels (half-warp sub-tile culling, LPT tile ordering, 40-reg 3DGS forward & butterfly Split-K backward, visible-only packing/zero-fill, fused projection + AccuTile + `vis_words` + `quats/scales` Adam, `split_big` 2DGS emission & `fused_2dgs_geom_loss_cute`, persistent radix pair sort, and LPT fused inference), delivering **`1.23×`** (3DGS), **`1.47×`** (2DGS), **`1.26×`** (MCMC 3M), and **`1.66×–2.24×`** (fused inference) step/frame speedups on garden 30k.
- **`v0.1.7` RTX 5090 Full 70-Run Warm-Cache Default Benchmarks**: With the default pre-warmed persistent compilation cache (`~/.cache/splatax/jax`), all 70 30k runs (including native NaN-fixed `gsplat` `2dgs_reg`) finish in **`1.34 h` (`80.7 min`) vs. `7.49 h` for `gsplat 1.6.0` (`5.57×` overall speedup)** and **`-8.3%`** faster than `v0.1.6` (`1.47 h`; **`1.20 h` vs. `6.52 h`**, **`5.45×`** across the 63-run subset). Default 3DGS drops to **`1m02s` (`62.4 s`, `6.40×`)** at `3.07 GB` (`-33.3%` vs. `gsplat`, `-65.7%` vs. Inria) and `29.21 dB`, with five 30k configurations finishing in **under 1 minute**; unregularized 2DGS drops to **`1m07s` (`66.7 s`, `-20.2%` vs. `v0.1.6`, `6.69×`)**, and regularized 2DGS drops to **`1m16s` (`76.2 s`, `-12.4%` vs. `v0.1.6`, `6.56×`, `28.70 dB`, `+0.67 dB` over `gsplat`)**. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for the complete list of changes.

### v0.1.6

- **2DGS Training Speedups**: The 2DGS training projection writes only visible surfels and emits per-warp visibility words that the backward zero fill, the projection backward, and the Adam tail read instead of radii; color and depth reach the rasterizer without a concatenated feature array; Split-K segments shrink to 256 rows; and the `v0.1.5` 2DGS rasterizer optimizations that the `g4` merge had dropped are restored. The `2dgs_reg` training step at the garden 30k state drops from `3.58` to `3.02 ms`.
- **Blackwell G4 Kernel Work & Visibility Words**: Merged the `g4` branch (a deterministic single-CTA loss reduction, a 3DGS forward register diet, and a split tile emitter, persistent radix sort, and LPT scheduling for 3DGS and Eval3D) and replaced three 3DGS radii reads with per-warp visibility words.
- **Persistent JAX Compilation Cache**: `splatax-train` and `examples/benchmarks/eval_m360.py` reuse compiled kernels across runs by default (`splatax.utils.enable_compilation_cache`; `--no-compilation-cache` or `SPLATAX_COMPILATION_CACHE=0` turns it off). Garden `default` training drops from `106.5` to `89.4 s` on a warm cache.
- **`v0.1.6` RTX 5090 Full 70-Run Default `float32` Benchmarks**: With the compilation cache, the 63 comparable 30k runs take **`1.30 h` (`77.8 min`) vs. `6.52 h` for `gsplat 1.6.0` (5.03× overall speedup)** (`1.43 h` in `v0.1.5`, which compiled every kernel in every run; all 70 `splatax` runs finish in **`1.47 h`**). Default 3DGS reaches `29.18 dB / 0.879 SSIM` in **`1m10s` (`70.0 s`, 5.71×)** at `3.05 GB` (`-33.9%`); `splatax` matches or exceeds `gsplat`'s PSNR on 6 of 9 comparable configurations and its SSIM on all 9, with `6.7%–33.9%` less peak memory on every configuration. `gsplat 1.6.0`'s regularized 2DGS trainer diverges because the backward pass of its fused depth-to-normal operator returns NaN; re-runs with its NaN-safe Python `depth_to_normal` reach `28.09 dB` (`splatax`: `28.61 dB`). See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for the complete list of changes.

### v0.1.5

- **NCU/nsys Evidence-Driven Pallas Mosaic GPU Kernel & Graph Optimizations (P0 + P1)**:
  - **2DGS Emit Load-Balancing, Single-Graph Geometry Loss & Backward Register Diet**: Split large Gaussians (`cnt >= 32`) in `_emit_tiles_pallas` into a dedicated warp-per-Gaussian pass (cutting 2DGS emit SM imbalance from `10.86×` to `1.01×`, `365 → 55 μs`); replaced `jnp.linalg.inv(viewmats)` with an analytic 4×4 affine cofactor inverse (eliminating 14 `cuSOLVER` launches and CUDA Graph breaks), added exact FP32 camera-space `depth_to_normal_cam`, and fused 2DGS normal + distortion loss & gradients into `fused_2dgs_geom_loss_pallas` (`19.8 μs`, collapsing regularized 2DGS steps into a `55/55` single CUDA Graph); reduced 2DGS backward registers from `109` to `92` (`5 CTAs/SM`, `1.24×` faster kernel, `2dgs_bonsai` breaking `< 2.0 ms/step`) via scalar back-dot folding, deferred `g_den_3d`, and `LDS.128/STS.128` `s_cof` packing.
  - **Conflict-Free 3DGS Backward SMEM, 16B-Vectorized Fused Loss & Persistent Radix Sort**: Rotated warp slots `(warp+1)&3` in `_store_rgb_warp_grads` (preserving exact reduction order while cutting SMEM store bank conflicts by `37×`: `4.80M → 0.13M`); packed `fused_l1_ssim_loss` SMEM into 16B-aligned `float4` AoS planes (`5.2×` fewer bank conflicts, FMA `35.7% → 41.4%`); converted OneSweep radix-sort scatter to a persistent fixed grid (`4×SM` CTAs with `mbarrier` invalidation, cutting 2-pass sort from `194.9` to `81.2 μs`).
  - **Fused Zero-Unpack Compressed Inference Pipeline & LPT Scheduling**: Added LPT tile ordering and split 16B SMEM planes to `infer_rasterize_macro16_pallas` and `infer_rasterize_rgbt_f16_pallas` (occupancy `88.6% → 97.8%`); fused AccuTile `tile_count_spec` + `inline_meta` into `infer_proj_sh_pallas`, skipping culled and redundant SoA/radii writes when `return_aos=True` and evaluating SH3 bases on demand (`infer_proj_sh` DRAM writes down `5.57×`: `251.7 → 45.2 MB`, `_count_tiles` eliminated). On real Mip-NeRF 360 scenes on RTX 5090 (32B YCoCg, `ts=16`), `garden` (4.32M GS @ `1297×840`) speeds up from `1.16 ms` to **`0.69 ms/frame` (`1,448 FPS`, 1.68×)** and `bonsai` (1.38M GS @ `1559×1039`) speeds up from `0.54 ms` to **`0.39 ms/frame` (`2,598 FPS`, 1.37×)**.
- **`v0.1.5` RTX 5090 Full 70-Run Default `float32` Benchmarks**: In the unified 140-run same-GPU Mip-NeRF 360 evaluation on RTX 5090, the 63 valid 30k runs drop from `1.48 h` in `v0.1.4` to **`1.43 h` (`86.1 min`) vs. `6.52 h` for `gsplat 1.6.0` (4.54× overall speedup)** (all 70 `splatax` runs finish in **`1.65 h` / `99.0 min`**, `-4.9%` vs. `v0.1.4`). Default 3DGS drops to **`1m17s` (`77.3 s`, 5.16×)** / `3.11 GB` (`-32.5%`) / **`0.90 ms/img` eval rendering (`1,113 FPS`, 7.25×; `1,675 FPS` on `bonsai`)**, with four 3DGS configurations exceeding **5×**; unregularized 2DGS drops to **`98.2 s` (`1m38s`, 4.54× vs. `gsplat 1.6.0`, `29.02 dB`)**, and regularized 2DGS drops from `130.1 s` to **`110.8 s` (`1m51s`, 1.17× vs. `v0.1.4`)**. Validation render latency drops across all 10 configurations (`24.6%–25.0%` on 2DGS, breaking `< 1.0 ms/img`).
- **CI Fixes**: Added the `_use_pallas(jnp.float32)` device guard for `fused_2dgs_geom_loss_pallas` in `_step.py` to fix CPU fallback tests, and fixed conditional import typing in `gaussian_inference.py` for `mypy`. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for the complete list of changes.

### v0.1.4

- **Pallas Mosaic GPU Rasterizers, Fused Projection & Single-Graph Training Step**: Rewrote 3DGS forward rasterization with a `4×4` half-warp layout and backward rasterization with a Top/Bot `8×4` layout plus exact zero-cotangent early exit; fused 3DGS projection with `count_tiles` (eliminating redundant `radii` traffic), added an inline `3×3` tile-intersection fast path, applied register diets to depth sorting and 2DGS forward/backward kernels, extended adaptive Split-K forward to 2DGS aux/eval, added tail-first LPT Split-K dispatch, GPU Morton reordering, and fused in-kernel MCMC noise (`Philox4x32-10`); consolidated the compiled training step into a single graph with fast `absgrad`/MCMC/antialiased paths and preserved bucket device `sharding` to eliminate redundant `pxla` recompilations.
- **Opt-In Speed & Memory Training Presets (All Off by Default)**: Exposed opt-in `shN` optimizer moment compression (`--shN-moment-dtype bfloat16|bfloat16_row|rmsprop_row`), `v_row` Fisher-gated dynamic diffuse/glossy SH skipping (`--shn-active-ratio`), tile backward sampling (`--tile-bwd-keep-ratio`), discrete box-downsampled resolution schedules (`--resolution-schedule`), top-k growth caps (`--grow-budget-max`), and post-densification pruning (`--post-prune-*`) across `TrainConfig`, `splatax-train`, and `examples/benchmarks/eval_m360.py`, and JIT-cached `Trainer.evaluate`.
- **`v0.1.4` RTX 5090 Full 70-Run Default `float32` Benchmarks**: In the unified 140-run same-GPU Mip-NeRF 360 evaluation on RTX 5090, the 63 valid 30k runs drop from `2.05 h` in `v0.1.3` to **`1.48 h` (`88.9 min`) vs. `6.52 h` for `gsplat 1.6.0` (4.40× overall speedup; `-27.8%` / `1.39×` vs. `v0.1.3`)** (all 70 `splatax` runs finish in **`1.74 h`**). Default 3DGS drops to `1m21s` (`81.3 s`, **4.91×**) / `3.03 GB` (`-34.2%`) / `0.98 ms/img` eval rendering (`1,023 FPS`, **6.67×**; `1,621 FPS` on `bonsai`), `antialiased` and `absgrad & antialiased` reach **5.38×** and **5.14×**, and unregularized 2DGS drops to `106.5 s` (**4.19×** vs. `gsplat 1.6.0`). PSNR strictly exceeds `gsplat 1.6.0` on **6 of 9** valid configurations (up to `+0.10 dB`; `mcmc (3 mill)` reaches `29.96 dB / 0.895 SSIM`), and SSIM matches or exceeds on **all 9 of 9**.
- **Migration to Stable `jax.pallas` & Codebase Cleanup**: Migrated all Pallas kernel modules and dispatch to the stable `jax.pallas` (`jax.pallas.mosaic_gpu`) API, isolated private low-level primitives into `_mgpu.py`, deduplicated shared `_mlir_math.py` and SH constants, tightened Ruff rules, and split the monolithic Pallas fallback test file into domain-focused modules. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for the complete list of changes.

### v0.1.3

- **Pallas Mosaic GPU Culling, Sorting, Scheduling & Split-K Backward**: Tightened 2D Gaussian visibility bounding boxes and frustum/AccuTile culling; added contiguous visible-primitive compaction (`compact_vis`), fused 2DGS conics, 2-edge sub-tile ellipse culling for 3DGS, and exact disjoint two-span `E_3d ∪ D_2d` AccuTile union with projective-quad 4-edge sub-tile refinement for 2DGS. Added gated OneSweep radix sorting, 32-bucket LPT tile scheduling, and checkpointed Split-K backward rasterization across 3DGS (including a fused `tile_size=8` path), 2DGS, and Eval3D with shared Split-K MLIR helpers.
- **Lazy Tail Masking for 2DGS/3DGS Inference & Zero-Copy `libpng16` Streaming Decode**: Enabled lazy tail masking, `uint16` tile sort keys, and `compact_vis` on default/inference Pallas `rasterization()` and `rasterization_2dgs()` calls (preserving explicit tail masking when `with_lidar` is active and restoring the standard `meta` contract on access), plus a 96 MB L2 `radii`-skip threshold on Blackwell GPUs. Added a lazily cached `ctypes` binding to system `libpng16` in `splatax.data` for GIL-releasing, zero-copy decoding of plain non-interlaced 8-bit RGB PNGs (with automatic Pillow fallback) and raised default Grain streaming prefetch settings to `num_threads=4`, `prefetch_buffer_size=12`.
- **`v0.1.3` RTX 5090 Full 70-Run Benchmarks**: In the unified 140-run same-GPU Mip-NeRF 360 evaluation on RTX 5090, the 63 valid 30k runs drop from `2.57 h` in `v0.1.2` to **`2.05 h` vs. `6.52 h` for `gsplat 1.6.0` (3.17× overall speedup; `-20.1%` / `1.25×` vs. `v0.1.2`)** (all 70 `splatax` runs finish in **`2.35 h`**). Default 3DGS drops to `1m55s` (**3.47×**) / `3.05 GB` (`-33.8%`) / `1.10 ms/img` eval rendering (**5.91×**), and unregularized 2DGS drops to `131.4 s` (**3.39×** vs. `gsplat 1.6.0`, `29.05 dB`). In microbenchmarks, Pallas `3dgs` `step=3001` drops to `1.407 ms` (`711/s`, **3.79×**), and `1M @ 1080p` (`ts=16`) compressed inference exceeds `1,000+ FPS` across all tiers (`0.935–0.982 ms`).
- **Fix, Tests & CI**: Fixed the swapped `sig0` argument order in the SoA branch of `infer_rasterize_macro16_pallas` (`tile_size=8`), expanded branch-coverage tests across core/scene/data/training, removed unused internal helpers, modernized Python 3.12 lint/typing rules, and added `mypy` checking to CI. See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for the complete list of changes.

### v0.1.2

- **Bitwise-Reproducible 3DGS Gradients (`deterministic=True`)**: Added deterministic execution to `rasterization()`, `rasterize_to_pixels()`, `TrainConfig`, `splatax-train`, and `examples/simple_trainer.py`. The Pallas rasterizer backward replaces floating-point atomics with segmented buffers and fixed-order reductions (~8% step-time overhead for 300k Gaussians @ 720p on an RTX 5090), covering multi-camera rendering, `pose_opt`, `ppisp`, `absgrad`, and depth loss (with XLA deterministic ops). Camera gradients and the fused L1+SSIM loss are now also independent of atomic addition order in the default mode.
- **Pallas Mosaic GPU Kernel & Post-Processing Optimizations**: Added Hopper / Blackwell planar-snake tile scheduling, programmatic dependent launch (PDL), Blackwell `v8` vectorized accesses, `cp.async` gather and `sh0` prefetching in SH forward, per-warp culling in the fused 2DGS / Eval3D rasterizers, and fused `bilateral_grid` and `ppisp` post-processing kernels in `splatax.pallas.post_process` (**2.28×** and **1.22×** faster end-to-end `Trainer` steps at 300k @ 720p).
- **Compile-Time Fixes & JIT-Compiled Training Paths**: Eliminated exponential XLA tree-fusion blowup in `_fixed_order_sum` (bit-identical, with `optimization_barrier` every three levels), added a bounded eager LRU cache in `mgpu_call`, JIT-cached `SelectiveAdam.step` per shape, switched `_radix_sort_pairs_pallas` to zero-copy `fori_loop` ping-pong reuse, routed auxiliary `Trainer` steps into the compiled step, added geometric `nnz` capacity bucketing for JIT-compiled Pallas `packed=True` steps, and added an 8-entry shape-cached JIT for the unpacked path of `examples/simple_trainer.py` (**10.66×** faster cold `--max_steps 100`).
- **`v0.1.2` RTX 5090 Benchmarks & Compatibility Fixes**: Fixed `jax.vmap` / `shard_map(check_vma=True)` compatibility across all three backends and multiple edge-case bugs. In the 140-run Mip-NeRF 360 evaluation on the same RTX 5090, the 63 valid 30k runs finish in **2.57 h vs. 6.52 h for `gsplat 1.6.0` (2.53× overall speedup)**: default 3DGS achieves `2m29s` / `2.99 GB` (`-35.1%`) / `29.21 dB`, `mcmc (3 mill)` reaches **29.99 dB**, and unregularized 2DGS drops to `162.3 s` (**2.75×** vs. `gsplat 1.6.0`, **1.14×** faster than `v0.1.1`). See [CHANGELOG_EN.md](https://github.com/imgengineer/splatax/blob/main/CHANGELOG_EN.md) for the full list of changes and repository documentation updates.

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
- **Default GPU Stack (Linux + CUDA 13)**: Installs `jax[cuda13]>=0.12.2,<0.12.3` (enabling the Pallas Mosaic GPU backend), `grain>=0.2.19`, and `orbax-checkpoint>=0.12.12`, with no `flax` or `git` required. CUDA 13 needs NVIDIA driver 580 or newer. The GPU tests and benchmarks run on an RTX 5090
- **CuTe DSL Backend (Optional)**: The `cute` extra installs `nvidia-cutlass-dsl[cu13]>=4.9.0`, which has a proprietary NVIDIA license. GPUs older than `sm_90` need it, as does `SPLATAX_BACKEND=cute`
- **Flax NNX Modules (Optional)**: Pure-JAX functions in `splatax.nn` (`apply_ppisp`, `apply_bilateral_grid`, `correct_poses`, etc.) and `splatax.train` do not require `flax`; install the `nn` extra only when using the Flax NNX module wrappers (`BilateralGrid`, `PoseCorrection`, `PPISP`, `HexPlaneField`, `DeformNetwork`)
- **Environments without a GPU (CPU / macOS)**: On macOS, the CPU build of `jax` is installed automatically and the Pure JAX backend is used; Linux hosts without an NVIDIA GPU can install without the CUDA wheels as described below, or force CPU execution with `JAX_PLATFORMS=cpu`

Installing from source with [uv](https://docs.astral.sh/uv/) is recommended:

```bash
git clone https://github.com/imgengineer/splatax.git
cd splatax

# Default install (CUDA 13 + Pallas Mosaic GPU)
uv sync

# Optional: include the CuTe DSL backend
uv sync --extra cute

# Optional: include the CuTe DSL backend, NVIDIA NCore v4 dataset support, and dev tools
uv sync --extra cute --extra ncore --group dev
```

Alternatively, install in editable mode with `pip`:

```bash
pip install -e .           # Default install (CUDA 13 + Pallas Mosaic GPU)
pip install -e ".[cute]"   # With the CuTe DSL backend
pip install -e ".[nn]"     # With optional Flax NNX modules
pip install -e ".[ncore]"  # With NVIDIA NCore v4 support
```

> **Linux without a GPU**: To skip the CUDA 13 dependencies, install only the CPU core dependencies:
> `pip install chex grain "jax>=0.12.2,<0.12.3" optax orbax-checkpoint pillow plyfile scipy viser && pip install --no-deps -e .`

> **Optional `flax` note**: Because `flax 0.12.12` on PyPI cannot yet be imported with JAX 0.12.2, `[tool.uv.sources]` temporarily resolves the optional/dev `flax` dependency from a fixed upstream commit (`uv sync --extra nn` handles this automatically with `git`); the core package needs neither `flax` nor `git`.

The runtime backend is controlled by the `SPLATAX_BACKEND` environment variable. Pallas Mosaic GPU and CuTe DSL each implement the complete operator set; `auto` selects exactly one of them according to the device architecture and never falls back from one GPU backend to the other on a per-operator basis:
- `auto` *(default)*: uses Pallas Mosaic GPU on Hopper/Blackwell (`sm_90+`) and newer GPUs, CuTe DSL on Ampere/Ada GPUs (`sm_8x`; without the `cute` extra it warns and uses Pure JAX), and Pure JAX on older GPUs, on CPU, for `float64` inputs, and for parameter combinations that the GPU kernels do not support (for example `tile_size > 16`).
- `pallas`: forces Pallas Mosaic GPU kernels.
- `cute`: forces CuTe DSL GPU kernels.
- `jax`: forces the Pure JAX reference implementation everywhere.

## Evaluation & Benchmarks

The rendering output of `splatax` matches that of `gsplat 1.6.0` numerically: at 300k Gaussians and 720p, the forward **RGB MAE is `6.3e-8`** and the **alpha MAE is `1.1e-9`**. The Pallas Mosaic GPU, CuTe DSL, and Pure JAX backends are also cross-validated against one another.

The Mip-NeRF 360 end-to-end results below were measured on the **same idle NVIDIA GeForce RTX 5090 (`sm_120a`)** under identical protocols, comparing **`splatax v0.2.1`** (`Python 3.12`, `jax[cuda13] >= 0.12.1`, `flax >= 0.12.12`, `nvidia-cutlass-dsl[cu13] >= 4.9.0`, `SPLATAX_BACKEND=auto`, which selects the standalone **Pallas Mosaic GPU** backend on this GPU, fast default non-deterministic mode `deterministic=False`, and the default **warm** persistent JAX compilation cache at `~/.cache/splatax/jax`) with **`gsplat 1.6.0`** (PyTorch `2.15.0+cu132`, CUDA `fused-ssim==1.0.0`, `Adam(..., fused=True)`, `packed=False`, `cache_images=False`, `num_workers=4`, lossless `images_{f}_png`):

### Mip-NeRF 360 End-to-End Evaluation (7-Scene Mean, Same RTX 5090)

The evaluation runs `splatax` with the standalone script [examples/benchmarks/eval_m360.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/eval_m360.py) and `gsplat 1.6.0` with its own trainers, on all 7 standard Mip-NeRF 360 scenes (`bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`; LPIPS with pretrained AlexNet; training and evaluation run in separate processes), with 70 runs per library and **140 runs** in total. Over all 70 30k-step runs (including native NaN-fixed `gsplat` `2dgs_reg`), total pure training time is **`0.73 h` (`44.1 min`), compared with `7.49 h` (`449.3 min`) for `gsplat 1.6.0` (10.20× overall speedup)** (`0.65 h` vs. `6.52 h`, **10.00×** across the 63-run subset). For default 3DGS at 30k steps, training finishes in **`0m32s` (`31.7 s`, 12.60×)** with **61.7% less** peak GPU memory than `gsplat 1.6.0` and **80.3% less** than Inria 3DGS, while 2DGS takes **`0m35s` (12.83×)** unregularized and **`0m42s` (11.81×)** regularized. The render times of validation views (Eval) below are those of `v0.2.3`, whose training kernels are the same as those of `v0.2.1` and take the same time within 0.3% with JAX 0.12.2. Per-scene results for all 10 configurations, the progression from `v0.1.1` to `v0.2.3`, and 7-scene fused inference benchmarks with `v0.1.7` (**`2,000–2,168 FPS`**, up to **`2,925 FPS`**) are given in **[docs/eval_en.md](https://github.com/imgengineer/splatax/blob/main/docs/eval_en.md)**.

#### 3DGS Default (7k & 30k)

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, hist. JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s | 2.37 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.2.1-7k`** *(RTX 5090, PNG)* | 27.20 | 0.837 | 0.194 | **1.39** *(-60.8%)* | **0m07s *(10.79×)*** | 2.07 | **0.61** |
| `inria-30k` *(TITAN RTX, hist. JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s | 3.19 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | 29.09 | 0.877 | 0.130 | **1.77** *(-61.7%)* | **0m32s *(12.60×)*** | 2.80 | **0.66** *(9.81×)* |

#### Feature Ablation (30k, Same RTX 5090, vs. `gsplat 1.6.0`)

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.09 | **29.25** | 0.877 | **0.879** | 0.130 | **0.124** | 2,797,890 | 3,079,870 | **1.77** | 4.61 | **0.53** | 6.66 | **12.60×** |
| **absgrad** | 29.25 | **29.27** | **0.884** | 0.883 | 0.116 | **0.115** | 2,275,299 | 2,312,919 | **1.47** | 3.50 | **0.52** | 6.03 | **11.58×** |
| **antialiased** | 29.25 | **29.28** | 0.877 | **0.878** | 0.133 | **0.126** | 3,075,578 | 3,237,670 | **1.84** | 4.84 | **0.51** | 6.64 | **12.92×** |
| **mcmc (1 mill)** | **29.49** | 29.44 | **0.882** | 0.881 | 0.130 | 0.130 | 1,000,000 | 1,000,000 | **0.60** | 1.33 | **0.51** | 4.34 | **8.52×** |
| **mcmc (2 mill)** | **29.85** | 29.77 | **0.890** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **1.09** | 2.55 | **0.81** | 6.22 | **7.69×** |
| **mcmc (3 mill)** | **29.96** | 29.92 | **0.894** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **1.57** | 3.79 | **1.10** | 8.10 | **7.40×** |
| **absgrad & antialiased** | **29.31** | 29.25 | **0.885** | 0.884 | 0.116 | **0.115** | 2,454,961 | 2,396,249 | **1.52** | 3.62 | **0.52** | 6.08 | **11.71×** |
| **mcmc & antialiased** | **29.48** | 29.46 | **0.882** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **0.60** | 1.34 | **0.51** | 4.36 | **8.49×** |

#### 2DGS (30k, Same RTX 5090, vs. `gsplat 1.6.0`)

| Configuration | Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | Eval (ms/img) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| No Regularization | `inria-30k` *(RTX 4090, hist. JPG)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s | — |
| No Regularization | `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.04** | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* | — |
| **No Regularization** | **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | 28.95 | 0.871 | 0.137 | **1.43** *(-58.5%)* | **0m35s *(12.83×)*** | **0.57** |
| Normal + Distortion Reg | `inria-30k` *(RTX 4090, hist. JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — |
| Normal + Distortion Reg | `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 28.03\* | 0.853\* | 0.174\* | 3.49\* | 8m19s *(499.4 s)*\* | — |
| **Normal + Distortion Reg** | **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | **28.13** | **0.855** | **0.172** | **1.55** *(-55.6%)* | **0m42s *(11.81×)*** | **0.68** |

> \* As released, `gsplat 1.6.0` with `--normal_loss --dist_loss` diverges on all 7 scenes (`5.70–11.41 dB`) because the backward pass of its fused C++ depth-to-normal operator returns NaN for zero-length normals. The row shows a native rebuild with a 1-line C++ NaN fix in `gsplat/cuda/csrc/Rendering.cpp` (`sqrt(sum.clamp_min(1e-24))`, preserving identical forward values with zero extra passes), so the training times are directly comparable (see the [Mip-NeRF 360 evaluation](https://github.com/imgengineer/splatax/blob/main/docs/eval_en.md)).

### Training Step Time (1280×720, Same RTX 5090)

| Mode & Scene | Step | `gsplat 1.6.0` (`med`) | Pallas v0.1.8 (`min / med`) | CuTe v0.1.8 (`med`) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `2dgs` (100k Gaussians) | `step=6` (SH0)\* | `8.571 ms` (117/s) | **`1.755 / 1.807 ms`** (553/s) | `2.052 ms` (487/s) | **4.74×** |
| `2dgs` (100k Gaussians) | `step=3001` (SH3) | `8.559 ms` (117/s) | **`1.341 / 1.378 ms`** (726/s) | `1.616 ms` (619/s) | **6.21×** |
| `3dgs` (300k Gaussians) | `step=6` (SH0)\* | `5.295 ms` (189/s) | **`1.351 / 1.380 ms`** (724/s) | `1.544 ms` (648/s) | **3.84×** |
| `3dgs` (300k Gaussians) | `step=3001` (SH3) | `5.328 ms` (188/s) | **`1.144 / 1.179 ms`** (848/s) | `1.344 ms` (744/s) | **4.52×** |
| `3dgut` (100k) | `step=6` (SH0)\* | `7.362 ms` (136/s) | **`1.938 / 2.004 ms`** (499/s) | `2.747 ms` (364/s) | **3.67×** |
| `3dgut` (100k) | `step=3001` (SH3) | `7.379 ms` (136/s) | **`1.456 / 1.518 ms`** (659/s) | `2.020 ms` (495/s) | **4.86×** |

> \* At `step=6`, `adam_bias_correction=True` (`t=7`) scales the early effective learning rate by about `0.16×`, so the Gaussians of the synthetic scene shrink more slowly during warm-up and retain more intersections.

### Core Kernel Microbenchmarks (300k Gaussians, 720p, `4.17M` Pairs, Same RTX 5090)

| Kernel & Workload | `gsplat 1.6.0` | Pallas v0.1.8 | CuTe v0.1.8 | vs `gsplat 1.6` |
| :--- | ---: | ---: | ---: | ---: |
| `SH3` (`300k`) · fwd / fwd+bwd | **`0.025`** / `0.150 ms` | `0.046` / **`0.123 ms`** | `0.069 / 0.154 ms` | `0.55×` / **1.21×** |
| `3DGS Rasterizer` (`c=3`) · fwd / fwd+bwd | `0.204 / 1.141 ms` | **`0.146`** / `0.354 ms` | `0.148` / **`0.344 ms`** | **1.40× / 3.22×** |
| `3DGS Rasterizer` (`c=4`) · fwd / fwd+bwd | `0.215 / 1.232 ms` | **`0.145 / 0.372 ms`** | `0.150 / 0.376 ms` | **1.48× / 3.32×** |
| `isect_tiles` (`4.17M` pairs) · med | `0.361 ms` | `0.207 ms` | **`0.203 ms`** | **1.75×** |
| `Fused L1+SSIM` (`720p`, `f32 / u8`) · med | `0.280 ms` / — | **`0.107 / 0.106 ms`** | `0.119 / 0.112 ms` | **2.63×** |
| `Fused L1+SSIM` (`1080p`, `f32 / u8`) · med | `0.657 ms` / — | **`0.182 / 0.180 ms`** | `0.201 / 0.198 ms` | **3.61×** |

Training, the reproducible benchmarks, and the built-in profiler are run as follows:

```bash
# Train on a COLMAP capture (scene normalization, validation split, exponential learning-rate decay, Orbax checkpoints, and PLY export)
uv run splatax-train /path/to/colmap --mode 3dgs --strategy mcmc --normalize --test-every 8 \
  --means-lr-final 1.6e-6 --checkpoint-dir results/ckpts --output splats.ply

# Extend training and densification for a larger scene. This runs 60,000 steps.
uv run splatax-train /path/to/colmap --steps 30000 --steps-scaler 2 --output results/large.ply

# Train a smaller model in 1,000 steps. Omit --fewer-gaussians for the original fast settings.
uv run splatax-train /path/to/MipNerf360/garden --factor 4 --test-every 8 \
  --strategy fast --fewer-gaussians --output results/garden.ply

# Reproducible throughput / inference benchmarks and the Mip-NeRF 360 evaluation suite (eval_m360.py needs the LPIPS weights, see docs/eval_en.md)
uv run python examples/benchmarks/bench_throughput.py --quick
uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
uv run python examples/benchmarks/eval_m360.py --mode run-configs --configs default --data-root /path/to/MipNerf360

# Show the options of the built-in profiler
uv run splatax-profile --help
```

## Quickstart

### Rendering

```python
import jax
import jax.numpy as jnp
from splatax import Cameras, Gaussians, RenderConfig, render

gaussians = Gaussians.from_points(points, rgb, sh_degree=3)  # (N, 3) and (N, 3) in [0, 1]
cameras = Cameras(viewmats, Ks, width=1280, height=720)  # (C, 4, 4) world-to-camera, (C, 3, 3)

out = render(gaussians, cameras, RenderConfig(depth="expected"))
out.rgb, out.alpha, out.depth  # (C, 720, 1280, 3), (C, 720, 1280, 1), (C, 720, 1280, 1)

# Gradients have the structure of the Gaussians.
grads = jax.grad(lambda g: jnp.mean(jnp.abs(render(g, cameras).rgb - images)))(gaussians)
```

`RenderConfig(method="2dgs")` renders surfels, and `method="3dgut"` renders distorted cameras, rolling shutters, and LiDARs. The documentation explains [the use inside `jax.jit`](https://imgengineer.github.io/splatax/en/apis/rendering.html#compilation-and-memory).

### Training

```python
from splatax import io, train

config = train.TrainConfig(sh_degree=3, max_steps=30_000, means_lr_final=1.6e-6)
state = train.create_state(gaussians, config, scene_scale=scene_scale)
for cameras, images in batches:
    state, metrics = train.train_step(state, train.Batch(cameras, images))
io.save("splats.ply", state.gaussians)
```

The step contains rendering, loss, gradients, and the optimizer in one compiled program, and densifies the Gaussians between two steps. See the [API reference](https://imgengineer.github.io/splatax/en/apis/training.html), or [examples/simple_trainer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py) for a training loop of your own with Optax.

## Examples

The [`examples/`](https://github.com/imgengineer/splatax/tree/main/examples) directory contains the following self-contained scripts. The scripts support real datasets and use a synthetic scene when no dataset path is given, with three exceptions: `av_trainer.py` needs `--scene`, `eval_m360.py` needs the Mip-NeRF 360 data, and `bench_dataset.py` uses its synthetic scene only with `--synthetic`:

- **[Train 3DGS, 2DGS, or 3DGUT on a COLMAP capture](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py)**: A training loop with `render`, Optax, and `splatax.densify` to change as needed. `--method 2dgs` adds the normal and distortion losses of surface reconstruction. It supports all COLMAP camera models, a bilateral grid for appearance, checkpoints, and export as PNG files.
- **[Train on NCore v4 & Autonomous-Driving Captures](https://github.com/imgengineer/splatax/blob/main/examples/av_trainer.py)**: Multi-camera F-Theta 3DGUT, native rolling-shutter LiDAR rendering supervision (`--lidar-render`), sky and dynamic-object masking, MCMC, PandaSet NPZ support, and checkpoint evaluation (`--ckpt`). NCore v4 captures can also be loaded in [examples/simple_trainer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_trainer.py) with `--data_type ncore`.
- **[Fit a 2D image with 3D/2D Gaussians](https://github.com/imgengineer/splatax/blob/main/examples/image_fitting.py)**: Fits a single 2D image with 3DGS or 2DGS.
- **[Reconstruct dynamic 4DGS surgical scenes (G-SHARP)](https://github.com/imgengineer/splatax/blob/main/examples/dynamic_surgical_trainer.py)**: Two-stage coarse-to-fine training of a spatio-temporal deformation field; supports real EndoNeRF captures (`--data_dir`) and uses synthetic data otherwise.
- **[Reproducible throughput & dataset benchmarks](https://github.com/imgengineer/splatax/tree/main/examples/benchmarks)**: [bench_throughput.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/bench_throughput.py) (microbenchmarks of kernels, training steps, and compressed inference), [bench_dataset.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/bench_dataset.py) (trains and evaluates one or several COLMAP scenes), and [eval_m360.py](https://github.com/imgengineer/splatax/blob/main/examples/benchmarks/eval_m360.py) (repeats the 70 `splatax` runs behind the Mip-NeRF 360 3DGS / feature-ablation / 2DGS tables in [docs/eval_en.md](https://github.com/imgengineer/splatax/blob/main/docs/eval_en.md), which also names the sources of the other rows).
- **[Render with zero-unpack compressed inference](https://github.com/imgengineer/splatax/blob/main/examples/sample_inference.py)**: Renders several views with `splatax.inference`; `--sh_compression` selects the compression of the spherical harmonics (`none`, `32b`, or `16b`).
- **[Inspect scenes interactively with Viser](https://github.com/imgengineer/splatax/blob/main/examples/simple_viewer.py)**: Real-time viewer supporting the `3dgs`, `2dgs`, `3dgut`, and `inference` rendering modes.

```bash
# COLMAP 3DGS with Bilateral Grid
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid

# 2DGS training & 2D image fitting
uv run python examples/simple_trainer.py --method 2dgs --max_steps 500 --normal_start_iter 50 --dist_start_iter 50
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
  --ncore_camera_ids camera_front --method 3dgut

# Dynamic 4DGS and interactive viewers
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode 3dgs
uv run splatax-view /path/to/splats.ply --scene /path/to/colmap --normalize
```

## Inference Rendering

`splatax.inference` renders without gradients at low latency. Its design follows [HiGS (Hierarchically Tiled Gaussian Splatting)](https://research.nvidia.com/labs/sil/projects/higs/). The pipeline packs the scene into planar FP32 means, compact FP16 `(quat, scale, opacity)` attributes, and cacheable native FP16 / `32b` / `16b` YCoCg SH3 bitstreams. The Pallas Mosaic GPU and CuTe DSL kernels evaluate these bitstreams in registers without unpacking and skip SH loads for Gaussians that lie outside the view frustum or carry low weight. With `tile_size=8`, two-level `16×16` macro-tile → `4×(8×8)` sub-tile exact convex quadratic culling with per-warp early termination is enabled automatically, and the rasterizer writes FP16 RGBT frames:

```python
from splatax import RenderConfig, inference

packed = inference.pack(gaussians, sh_compression="32b")
out = inference.render(packed, cameras, RenderConfig(tile_size=16))  # one camera
out.rgbt  # (1, 720, 1280, 4), float16: colors and transmittance
```

Run [examples/sample_inference.py](https://github.com/imgengineer/splatax/blob/main/examples/sample_inference.py) to render multiple views with the compression mode selected by `--sh_compression`, or start [examples/simple_viewer.py](https://github.com/imgengineer/splatax/blob/main/examples/simple_viewer.py) with `--mode inference --sh_compression 32b` for interactive viewing:

```bash
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode inference --sh_compression 32b
```

| Scene & Resolution (RTX 5090) | Backend | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | :--- | ---: | ---: | ---: |
| `300k` · 1280×720 (`ts=16`) | `pallas` | **0.323 ms (3,101 FPS)** | **0.318 ms (3,145 FPS)** | **0.322 ms (3,110 FPS)** |
| `300k` · 1280×720 (`ts=16`) | `cute` | 0.369 ms (2,713 FPS) | 0.366 ms (2,730 FPS) | 0.367 ms (2,725 FPS) |
| `300k` · 1280×720 (`ts=16`) | `gsplat 1.6` | 0.347 ms (2,883 FPS) | 0.345 ms (2,899 FPS) | 0.342 ms (2,925 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `pallas` | 0.464 ms (2,156 FPS) | 0.460 ms (2,175 FPS) | 0.449 ms (2,229 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `cute` | 0.549 ms (1,822 FPS) | 0.538 ms (1,859 FPS) | 0.540 ms (1,853 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `gsplat 1.6` | **0.395 ms (2,529 FPS)** | **0.393 ms (2,547 FPS)** | **0.391 ms (2,558 FPS)** |
| `1M` · 1280×720 (`ts=16`) | `pallas` | **0.666 ms (1,502 FPS)** | **0.637 ms (1,570 FPS)** | **0.622 ms (1,607 FPS)** |
| `1M` · 1280×720 (`ts=16`) | `cute` | 0.735 ms (1,361 FPS) | 0.700 ms (1,429 FPS) | 0.690 ms (1,450 FPS) |
| `1M` · 1280×720 (`ts=16`) | `gsplat 1.6` | 0.817 ms (1,224 FPS) | 0.783 ms (1,277 FPS) | 0.763 ms (1,311 FPS) |
| `1M` · 1280×720 (`ts=8`) | `pallas` | 0.662 ms (1,511 FPS) | 0.637 ms (1,569 FPS) | 0.623 ms (1,606 FPS) |
| `1M` · 1280×720 (`ts=8`) | `cute` | 0.719 ms (1,391 FPS) | 0.693 ms (1,442 FPS) | 0.683 ms (1,464 FPS) |
| `1M` · 1280×720 (`ts=8`) | `gsplat 1.6` | **0.626 ms (1,598 FPS)** | **0.580 ms (1,726 FPS)** | **0.557 ms (1,794 FPS)** |
| `1M` · 1920×1080 (`ts=8`) | `pallas` | 0.970 ms (1,031 FPS) | 0.955 ms (1,047 FPS) | 0.955 ms (1,047 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `cute` | 1.248 ms (802 FPS) | 1.235 ms (809 FPS) | 1.218 ms (821 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `gsplat 1.6` | **0.898 ms (1,114 FPS)** | **0.856 ms (1,168 FPS)** | **0.843 ms (1,186 FPS)** |

> Measured with `v0.1.8`. Results for all 8 resolution / `tile_size` combinations (including `1M@1080p` `ts=16`, where Pallas reaches `1,005–1,056 FPS` and leads `gsplat 1.6.0` on all three tiers), together with the `gsplat 1.6.0` `rasterization()` baseline (`269 FPS` at `1M@1080p`; `splatax` `ts=8` is up to **3.90×** faster), are given in [docs/source_en/tests/profile.rst](https://github.com/imgengineer/splatax/blob/main/docs/source_en/tests/profile.rst).

## Architecture & Testing

| Package | Content |
| :--- | :--- |
| `splatax` | `render`, its settings `RenderConfig`, and the pytrees `Gaussians` and `Cameras` for 3DGS, 2DGS, 3DGUT, and spinning LiDARs, on one GPU or on several inside `jax.shard_map` |
| `splatax.train`, `splatax.densify`, `splatax.optim` | The compiled training step, its state, checkpoints, evaluation, and `splatax-train`; the densification strategies of 3DGS and 3DGS-MCMC; an Optax optimizer that updates only the visible Gaussians |
| `splatax.inference` | Compressed Gaussians and their rendering without gradients |
| `splatax.ops` | The steps of rendering as separate functions, and queries of the Gaussians behind a pixel |
| `splatax.losses`, `splatax.metrics`, `splatax.nn` | L1, SSIM, depth, and regularization losses; PSNR, SSIM, and LPIPS; Flax NNX modules for poses, appearance, and dynamic scenes |
| `splatax.data`, `splatax.io` | Loaders for COLMAP, EndoNeRF, and NVIDIA NCore v4; PLY, SPLAT, and PNG files |
| `splatax.geometry`, `splatax.sensors` | Quaternions, rigid transforms, and the projections of cameras and spinning LiDARs |
| `splatax._src` | The three backends: `pallas` (default on `sm_90+` GPUs), `cute` (default on older NVIDIA GPUs), and `pure_jax` (CPU and `float64`, the reference for the other two) |

```bash
# Install the full test dependencies (CuTe and cross-backend comparisons need the cute extra)
uv sync --extra cute --group dev

# Full test suite (1230 tests in v0.2.3, including GPU, CuTe DSL, and Pallas Mosaic GPU tests, multi-step convergence, end-to-end example smoke tests, and distributed / vmap / shard_map regression tests)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q

# CPU test subset (549 tests in v0.2.3, run by GitHub Actions CI on Linux with Python 3.12 and 3.13; 19 of them, mostly GPU kernel regression tests, are skipped automatically on CPU)
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

# Statement and branch coverage of the full test suite (the same options apply to the CPU test subset)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch

# Static analysis and formatting check
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

Test coverage is measured with `pytest-cov`; the total follows coverage.py and combines statements and branches. For `v0.2.3`, the full test suite (1230 tests: 1223 passed, 7 skipped) passes on an RTX 5090 with a total coverage of 94.16% (statements 95.71%, branches 85.08%), and the CPU test subset (549 tests: 530 passed, 19 skipped automatically on CPU) reaches a total of 31.42% (statements 31.41%, branches 31.49%). The gap comes mainly from `splatax._src.pallas` and `splatax._src.cute`: these two packages hold about 67.6% of all statements, and their kernels run only on a GPU. Every [GitHub Actions CI](https://github.com/imgengineer/splatax/actions/workflows/ci.yml) run writes the coverage of the CPU test subset to the job summary and uploads `coverage.xml` and an HTML report as an artifact.

## Documentation, Contributing & License

- **Hosted Documentation**: Tutorials, examples, data conventions, the architecture and developer guide, benchmark reports, and the full Python API reference are hosted at [imgengineer.github.io/splatax/en/](https://imgengineer.github.io/splatax/en/) ([简体中文](https://imgengineer.github.io/splatax/)). To build locally with Sphinx:
  ```bash
  uv sync --group docs
  JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source_en docs/_build/html/en -W --keep-going
  ```
- **Contributing & Issue Tracking**: Bug reports and feature requests are tracked via [GitHub Issues](https://github.com/imgengineer/splatax/issues). See [CONTRIBUTING.md](https://github.com/imgengineer/splatax/blob/main/CONTRIBUTING.md) and the [Developer Guide](https://imgengineer.github.io/splatax/en/developer.html) for environment setup, extending backends, tests, and the pull request workflow. Participation is governed by the [Code of Conduct](https://github.com/imgengineer/splatax/blob/main/CODE_OF_CONDUCT.md).
- **Platforms & Dependency Transparency**: `splatax` and all core Python dependencies are open source, and the Pure JAX backend (`SPLATAX_BACKEND=jax`) runs on Linux and macOS CPUs with no proprietary GPU dependencies. GPU acceleration on Linux uses the NVIDIA driver and CUDA 13 runtime (`jax[cuda13]`). The optional CuTe DSL backend also needs `nvidia-cutlass-dsl[cu13]` (the `cute` extra), which has a proprietary NVIDIA license.
- **License**: Released under the [Apache License 2.0](https://github.com/imgengineer/splatax/blob/main/LICENSE), with SPDX copyright and license headers in every tracked Python source file.
- **Citation**: Machine-readable citation metadata (Citation File Format 1.2.0) is available in [CITATION.cff](https://github.com/imgengineer/splatax/blob/main/CITATION.cff).
