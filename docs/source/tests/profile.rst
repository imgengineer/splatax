.. _profiling:

Profiling
=========

.. currentmodule:: splatax

``splatax`` is developed with efficiency in mind and exposes runtime options that trade off
compilation time, memory footprint, and throughput without changing numerical results:

- **``SPLATAX_BACKEND``**: Selects the execution backend (``auto`` | ``pallas`` | ``cute`` | ``jax``).
  Both **Pallas Mosaic GPU** (``splatax.pallas``, default on Hopper/Blackwell ``sm_90+``) and
  **CuTe DSL** (``splatax.kernels``, default on pre-Hopper NVIDIA GPUs) implement the complete
  operator set with strict backend-level mutual exclusion under ``auto`` (no per-op cross-GPU fallback).
- **``packed``**: If ``True``, intermediate projected tensors are compacted to visible
  camera-Gaussian pairs, reducing memory on large multi-camera scenes at the cost of a small
  two-pass overhead. Inside ``@jax.jit``, pass ``packed=False`` so all array shapes remain static.
- **``use_bucketing``**: Enables quarter-octave capacity bucketing in :class:`splatax.training.Trainer`
  with on-device GPU densification, eliminating per-refine XLA recompilation and peak VRAM spikes.
- **``sh_compression``**: In :class:`splatax.scene.GaussianInferenceScene`, chooses between
  uncompressed FP16 SH3 (``"none"``), 32-byte YCoCg (``"32b"``), and 16-byte YCoCg (``"16b"``)
  decoded directly in GPU registers on both Pallas Mosaic GPU and CuTe DSL.

All profiling numbers below were measured on an idle **NVIDIA GeForce RTX 5090 (32 GB, ``sm_120a``)**
at commit ``21cc8b2`` (``Python 3.12``, ``jax[cuda13] >= 0.12.1``, ``nvidia-cutlass-dsl[cu13] >= 4.9.0``,
``SH degree=3``).

End-to-End ``Trainer`` Step (1280×720)
--------------------------------------

Full compiled training step (projection, SH, AccuTile intersection & radix sort, forward + backward
rasterization, fused L1+SSIM loss, fused 6-tensor ``SelectiveAdam`` with inline SH backward, and
strategy statistics) with ``tile_size=16`` and ``use_bucketing=True``.

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites trainer

.. list-table::
   :header-rows: 1
   :widths: 28 16 20 20 16

   * - Mode & Scene
     - Step
     - Pallas Mosaic GPU (min / med)
     - CuTe DSL (min / med)
     - Throughput (Pallas / CuTe)
   * - ``2dgs`` (100k Gaussians)
     - ``step=6`` (SH0)
     - ``2.001 / 2.169 ms``
     - ``1.802 / 1.962 ms``
     - 461 / **510** step/s
   * - ``2dgs`` (100k Gaussians)
     - ``step=3001`` (SH3)
     - ``2.079 / 2.145 ms``
     - ``1.859 / 2.030 ms``
     - 466 / **493** step/s
   * - ``3dgs`` (300k Gaussians)
     - ``step=6`` (SH0)
     - ``1.506 / 1.576 ms``
     - ``1.453 / 1.493 ms``
     - 634 / **670** step/s
   * - ``3dgs`` (300k Gaussians)
     - ``step=3001`` (SH3)
     - ``1.651 / 1.692 ms``
     - ``1.574 / 1.615 ms``
     - 591 / **619** step/s
   * - ``3dgut / Eval3D`` (100k Gaussians)
     - ``step=6`` (SH0)
     - ``2.086 / 2.260 ms``
     - ``2.091 / 2.288 ms``
     - **442** / 437 step/s
   * - ``3dgut / Eval3D`` (100k Gaussians)
     - ``step=3001`` (SH3)
     - ``2.156 / 2.346 ms``
     - ``2.172 / 2.306 ms``
     - 426 / **434** step/s

Core Kernel Microbenchmarks
---------------------------

Median latency at 300k Gaussians @ 1280×720 (4.17M tile-Gaussian intersections, ``tile_size=16``):

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites kernels

.. list-table::
   :header-rows: 1
   :widths: 36 18 18 28

   * - Kernel & Workload
     - Pallas Mosaic GPU
     - CuTe DSL
     - Notes
   * - ``SH3`` (300k) · fwd / fwd+bwd
     - **0.069 / 0.146 ms**
     - ``0.069 / 0.157 ms``
     - Coalesced 32-row SMEM, split ``(sh0, shN)``
   * - ``3DGS Rasterizer`` (300k @ 720p, c=3) · fwd / fwd+bwd
     - **0.172** / ``0.455 ms``
     - ``0.187`` / **0.436 ms**
     - 4.17M pairs, per-warp culling + ``8x8`` quad bwd
   * - ``3DGS Rasterizer`` (300k @ 720p, c=4) · fwd / fwd+bwd
     - **0.172 / 0.460 ms**
     - ``0.195 / 0.463 ms``
     - 4-channel RGBA / RGB+D path
   * - ``isect_tiles`` (300k @ 720p, 4.17M pairs) · med
     - ``0.265 ms``
     - **0.200 ms**
     - AccuTile ellipse culling + radix pair sort
   * - ``Fused L1+SSIM`` (720p, f32 / u8) · med
     - ``0.115 / 0.116 ms``
     - **0.113 / 0.111 ms**
     - Streaming SMEM, in-kernel ``uint8`` normalization
   * - ``Fused L1+SSIM`` (1080p, f32 / u8) · med
     - ``0.204 / 0.204 ms``
     - **0.197 / 0.195 ms**
     - Forward + analytical backward in one pass

Zero-Unpack Compressed Inference (FP16 RGBT)
--------------------------------------------

End-to-end ``GaussianInferenceRenderer.render`` latency and throughput (median over 25 iterations)
across ``none`` (FP16 SH3), ``32b`` (32 B/Gaussian YCoCg), and ``16b`` (16 B/Gaussian YCoCg):

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites inference

.. list-table::
   :header-rows: 1
   :widths: 28 12 20 20 20

   * - Scene & Resolution
     - Backend
     - ``none`` (FP16 SH3)
     - ``32b`` (32 B/GS)
     - ``16b`` (16 B/GS)
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``pallas``
     - ``0.405 ms`` (2,472 FPS)
     - ``0.394 ms`` (2,537 FPS)
     - ``0.391 ms`` (2,556 FPS)
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.370 ms`` (2,701 FPS)
     - ``0.351 ms`` (2,849 FPS)
     - **0.350 ms (2,857 FPS)**
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.590 ms`` (1,695 FPS)
     - ``0.581 ms`` (1,722 FPS)
     - ``0.579 ms`` (1,727 FPS)
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.516 ms`` (1,937 FPS)
     - ``0.506 ms`` (1,975 FPS)
     - **0.497 ms (2,012 FPS)**
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - ``0.851 ms`` (1,175 FPS)
     - ``0.816 ms`` (1,225 FPS)
     - ``0.806 ms`` (1,241 FPS)
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.658 ms`` (1,519 FPS)
     - ``0.603 ms`` (1,657 FPS)
     - **0.591 ms (1,692 FPS)**
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.840 ms`` (1,191 FPS)
     - ``0.794 ms`` (1,259 FPS)
     - ``0.782 ms`` (1,279 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.622 ms`` (1,608 FPS)
     - ``0.592 ms`` (1,690 FPS)
     - **0.578 ms (1,731 FPS)**
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``1.311 ms`` (763 FPS)
     - ``1.281 ms`` (781 FPS)
     - ``1.279 ms`` (782 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.048 ms`` (954 FPS)
     - ``1.017 ms`` (983 FPS)
     - **0.997 ms (1,003 FPS)**

Built-In Profiler & Runners
---------------------------

.. code-block:: bash

   # Built-in kernel and step profiler
   uv run splatax-profile --help
   uv run splatax-profile --backend pallas

   # Quick throughput sanity benchmark (~10s)
   uv run python examples/benchmarks/bench_throughput.py --quick

   # Synthetic or COLMAP dataset end-to-end benchmark
   uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
