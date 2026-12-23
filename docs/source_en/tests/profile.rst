.. _profiling:

Profiling
=========

.. currentmodule:: splatax

``splatax`` is developed with efficiency in mind and exposes runtime options that trade off
compilation time, memory footprint, and throughput. Apart from the quantized ``sh_compression``
modes (``"32b"`` / ``"16b"``), these options do not change numerical results:

- ``SPLATAX_BACKEND``: Selects the execution backend (``auto`` | ``pallas`` | ``cute`` | ``jax``).
  Both **Pallas Mosaic GPU** (``splatax.pallas``, default on Hopper/Blackwell ``sm_90+``) and
  **CuTe DSL** (``splatax.kernels``, default on pre-Hopper NVIDIA GPUs) implement the complete
  operator set with strict backend-level mutual exclusion under ``auto`` (no per-op cross-GPU fallback).
- ``packed``: If ``True``, intermediate projected tensors are compacted to visible
  camera-Gaussian pairs, reducing memory on large multi-camera scenes at the cost of a small
  two-pass overhead. When calling ``rasterization()`` directly inside ``@jax.jit``, pass
  ``packed=False`` so all array shapes remain static; in :class:`splatax.training.Trainer`
  (``use_jit=True``, Pallas backend), ``nnz`` capacity is automatically bucketed to reuse compiled
  training steps.
- ``use_bucketing``: Enables quarter-octave capacity bucketing in :class:`splatax.training.Trainer`
  with on-device GPU densification, eliminating per-refine XLA recompilation and peak VRAM spikes.
- ``sh_compression``: In :class:`splatax.scene.GaussianInferenceScene`, chooses between
  uncompressed FP16 SH3 (``"none"``), 32-byte YCoCg (``"32b"``), and 16-byte YCoCg (``"16b"``)
  decoded directly in GPU registers on both Pallas Mosaic GPU and CuTe DSL.

All profiling numbers below were measured on the **same idle NVIDIA GeForce RTX 5090** (32 GB,
``sm_120a``) using identical NumPy RNG seeds (``7/11/19/23``; ``4,172,895`` tile-Gaussian
intersections; 5 warmup + median of 25 synchronized iterations), comparing ``splatax v0.1.8``
(``Python 3.12``, ``jax[cuda13] >= 0.12.1``, ``nvidia-cutlass-dsl[cu13] >= 4.9.0``) against
``gsplat 1.6.0`` (PyTorch ``2.15.0+cu132``, ``fused-ssim==1.0.0``, ``Adam(..., fused=True)``,
``packed=False``).

Performance regression checks
------------------------------

Use the same idle GPU, benchmark script and JAX version for both runs. Save the baseline
with the first command and run the second command after changing the code.

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --quick --warmup 5 --iters 50 --output-json before.json
   uv run python examples/benchmarks/bench_throughput.py --quick --warmup 5 --iters 50 --baseline before.json --output-json after.json

A new JAX trace after warmup fails the run. The script measures fixed and alternating
views separately. It exits with a nonzero status if any median latency or the process-wide
JAX allocator peak grows by more than 5%. Use ``--max-regression-pct`` to adjust the limit.
On devices without memory statistics the comparison covers latency only.

End-to-End ``Trainer`` Step (1280×720)
--------------------------------------

Full compiled training step (projection, SH, AccuTile intersection and radix sort,
forward + backward rasterization, fused L1+SSIM loss, fused 6-tensor ``SelectiveAdam``
with inline SH backward, and strategy statistics update) with ``tile_size=16`` and
``use_bucketing=True``:

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites trainer

.. list-table::
   :header-rows: 1
   :widths: 22 14 19 19 16 10

   * - Mode & Scene
     - Step
     - ``gsplat 1.6.0`` (med)
     - Pallas v0.1.8 (min / med)
     - CuTe v0.1.8 (med)
     - Pallas Speedup
   * - ``2dgs`` (100k)
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **1.755 / 1.807 ms** (553/s)
     - ``2.052 ms`` (487/s)
     - **4.74×**
   * - ``2dgs`` (100k)
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.341 / 1.378 ms** (726/s)
     - ``1.616 ms`` (619/s)
     - **6.21×**
   * - ``3dgs`` (300k)
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.351 / 1.380 ms** (724/s)
     - ``1.544 ms`` (648/s)
     - **3.84×**
   * - ``3dgs`` (300k)
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.144 / 1.179 ms** (848/s)
     - ``1.344 ms`` (744/s)
     - **4.52×**
   * - ``3dgut`` (100k)
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **1.938 / 2.004 ms** (499/s)
     - ``2.747 ms`` (364/s)
     - **3.67×**
   * - ``3dgut`` (100k)
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.456 / 1.518 ms** (659/s)
     - ``2.020 ms`` (495/s)
     - **4.86×**

.. note::

   At ``step=6`` (SH0), default Adam bias correction (``t=7``) scales the early effective
   learning rate by about ``0.16×``, so synthetic Gaussians shrink more slowly during the
   5-step warmup and retain more tile intersections. Pallas beats both CuTe DSL and
   ``gsplat 1.6.0`` across all six step configurations.

Core Kernel Microbenchmarks
---------------------------

Median latency at 300k Gaussians @ 1280×720 (4.17M tile-Gaussian pairs, ``tile_size=16``):

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites kernels

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 15 10 15

   * - Kernel & Workload
     - ``gsplat 1.6.0``
     - Pallas v0.1.8
     - CuTe v0.1.8
     - vs ``1.6``
     - Notes
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.046 ms``
     - ``0.069 ms``
     - 0.55×
     - 32-row coalesced SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - ``0.150 ms``
     - **0.123 ms**
     - ``0.154 ms``
     - **1.21×**
     - Split ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.146 ms**
     - ``0.148 ms``
     - **1.40×**
     - Warp + 2-edge cull
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - ``0.354 ms``
     - **0.344 ms**
     - **3.22×**
     - ``8x8`` quad bwd
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.145 ms**
     - ``0.150 ms``
     - **1.48×**
     - 4-ch RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.372 ms**
     - ``0.376 ms``
     - **3.32×**
     - 4-ch fwd+bwd
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - ``0.207 ms``
     - **0.203 ms**
     - **1.75×**
     - AccuTile + radix sort
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - **0.107 / 0.106 ms**
     - ``0.119 / 0.112 ms``
     - **2.63×**
     - In-kernel ``uint8`` norm
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - **0.182 / 0.180 ms**
     - ``0.201 / 0.198 ms``
     - **3.61×**
     - Single-pass fwd+bwd

Zero-Unpack Compressed Inference (FP16 RGBT)
--------------------------------------------

End-to-end ``GaussianInferenceRenderer.render`` latency and frame rate (median of 25
synchronized iterations) across ``none`` (FP16 SH3), ``32b`` (32 B/Gaussian YCoCg), and
``16b`` (16 B/Gaussian YCoCg), alongside ``gsplat 1.6.0`` ``GaussianInferenceRenderer``
(JIT-compiled ``gsplat_scene_cuda``) and standard ``rasterization()`` baselines:

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites inference

.. list-table::
   :header-rows: 1
   :widths: 22 12 17 17 17 15

   * - Scene & Resolution
     - Backend
     - ``none`` (FP16 SH3)
     - ``32b`` (32 B/GS)
     - ``16b`` (16 B/GS)
     - ``gsp rast()``
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.323 ms (3,101 FPS)**
     - **0.318 ms (3,145 FPS)**
     - **0.322 ms (3,110 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.369 ms`` (2,713 FPS)
     - ``0.366 ms`` (2,730 FPS)
     - ``0.367 ms`` (2,725 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.347 ms`` (2,883 FPS)
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.320 ms`` (3,124 FPS)
     - ``0.319 ms`` (3,133 FPS)
     - ``0.309 ms`` (3,236 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.358 ms`` (2,795 FPS)
     - ``0.358 ms`` (2,796 FPS)
     - ``0.354 ms`` (2,822 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.240 ms (4,169 FPS)**
     - **0.239 ms (4,188 FPS)**
     - **0.239 ms (4,188 FPS)**
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.464 ms`` (2,156 FPS)
     - ``0.460 ms`` (2,175 FPS)
     - ``0.449 ms`` (2,229 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.549 ms`` (1,822 FPS)
     - ``0.538 ms`` (1,859 FPS)
     - ``0.540 ms`` (1,853 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.465 ms`` (2,150 FPS)
     - ``0.455 ms`` (2,196 FPS)
     - ``0.451 ms`` (2,215 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.521 ms`` (1,919 FPS)
     - ``0.507 ms`` (1,972 FPS)
     - ``0.509 ms`` (1,963 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.666 ms (1,502 FPS)**
     - **0.637 ms (1,570 FPS)**
     - **0.622 ms (1,607 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.735 ms`` (1,361 FPS)
     - ``0.700 ms`` (1,429 FPS)
     - ``0.690 ms`` (1,450 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.662 ms`` (1,511 FPS)
     - ``0.637 ms`` (1,569 FPS)
     - ``0.623 ms`` (1,606 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.719 ms`` (1,391 FPS)
     - ``0.693 ms`` (1,442 FPS)
     - ``0.683 ms`` (1,464 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.626 ms (1,598 FPS)**
     - **0.580 ms (1,726 FPS)**
     - **0.557 ms (1,794 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - **0.995 ms (1,005 FPS)**
     - **0.967 ms (1,034 FPS)**
     - **0.947 ms (1,056 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.266 ms`` (790 FPS)
     - ``1.254 ms`` (798 FPS)
     - ``1.240 ms`` (806 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - ``1.043 ms`` (959 FPS)
     - ``1.001 ms`` (999 FPS)
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.970 ms`` (1,031 FPS)
     - ``0.955 ms`` (1,047 FPS)
     - ``0.955 ms`` (1,047 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.248 ms`` (802 FPS)
     - ``1.235 ms`` (809 FPS)
     - ``1.218 ms`` (821 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.898 ms (1,114 FPS)**
     - **0.856 ms (1,168 FPS)**
     - **0.843 ms (1,186 FPS)**
     - —

Built-In Profiler & Runners
---------------------------

.. code-block:: bash

   # Built-in replay profiler. First save the inputs of a script's first rasterization() call
   # (GSPLAT_INPUT_CAPTURE_RASTERIZATION_2DGS does the same for rasterization_2dgs()). Calls
   # inside jax.jit, such as those of the Trainer, have no values to save and are skipped.
   GSPLAT_INPUT_CAPTURE_RASTERIZATION=/path/to/capture:1 uv run python render.py
   # Then re-run the call on the backend selected by SPLATAX_BACKEND (--2dgs for 2DGS captures)
   SPLATAX_BACKEND=pallas uv run splatax-profile --input /path/to/capture_p*_000000.pkl

   # Quick throughput sanity benchmark (~10s)
   uv run python examples/benchmarks/bench_throughput.py --quick

   # Synthetic or COLMAP dataset end-to-end benchmark
   uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
