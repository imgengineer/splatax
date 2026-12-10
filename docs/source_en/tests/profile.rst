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
intersections; 5 warmup + median of 25 synchronized iterations), comparing ``splatax v0.1.2``
(``Python 3.12``, ``jax[cuda13] >= 0.12.1``, ``nvidia-cutlass-dsl[cu13] >= 4.9.0``) against the
same-GPU baseline ``gsplat 1.6.0`` (PyTorch ``2.15.0+cu132``, ``fused-ssim==1.0.0``,
``Adam(..., fused=True)``, ``packed=False``).

End-to-End ``Trainer`` Step (1280×720)
--------------------------------------

Full compiled training step (projection, SH, AccuTile intersection & radix sort, forward + backward
rasterization, fused L1+SSIM loss, fused 6-tensor ``SelectiveAdam`` with inline SH backward, and
strategy statistics) with ``tile_size=16`` and ``use_bucketing=True``.

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites trainer

.. list-table::
   :header-rows: 1
   :widths: 22 14 19 19 16 10

   * - Mode & Scene
     - Step
     - ``gsplat 1.6.0`` (med)
     - Pallas v0.1.2 (min / med)
     - CuTe v0.1.2 (med)
     - Speedup
   * - ``2dgs`` (100k)
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **2.069 / 2.156 ms** (464/s)
     - ``3.109 ms`` (322/s)
     - **3.98×**
   * - ``2dgs`` (100k)
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.485 / 1.539 ms** (650/s)
     - ``2.045 ms`` (489/s)
     - **5.56×**
   * - ``3dgs`` (300k)
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.660 / 1.705 ms** (587/s)
     - ``1.887 ms`` (530/s)
     - **3.11×**
   * - ``3dgs`` (300k)
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.431 / 1.461 ms** (685/s)
     - ``1.602 ms`` (624/s)
     - **3.65×**
   * - ``3dgut`` (100k)
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **2.234 / 2.375 ms** (421/s)
     - ``3.712 ms`` (269/s)
     - **3.10×**
   * - ``3dgut`` (100k)
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.518 / 1.673 ms** (598/s)
     - ``2.268 ms`` (441/s)
     - **4.41×**

.. note::

   At ``step=6`` (SH0), the Adam bias correction enabled by default (``t=7``) scales the early
   effective learning rate by ``~0.16×``, so synthetic Gaussians shrink more slowly during the 5
   warmup steps and retain more tile intersections. Relative to ``v0.1.1``, Pallas
   Mosaic GPU improves across all six training-step rows—``2dgs`` (``3.029 → 2.156 ms`` /
   ``1.949 → 1.539 ms``), ``3dgut`` (``3.405 → 2.375 ms`` / ``2.069 → 1.673 ms``), and ``3dgs``
   (``1.741 → 1.705 ms`` / ``1.499 → 1.461 ms``)—**and is faster than both CuTe DSL and
   gsplat 1.6.0 in every configuration above**. Auxiliary training paths as well as
   ``bilateral_grid`` and ``ppisp`` post-processing also run inside the compiled training step with
   fused Pallas kernels.

Core Kernel Microbenchmarks
---------------------------

Median latency at 300k Gaussians @ 1280×720 (4.17M tile-Gaussian intersections, ``tile_size=16``):

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites kernels

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 15 10 15

   * - Kernel & Workload
     - ``gsplat 1.6.0``
     - Pallas v0.1.2
     - CuTe v0.1.2
     - vs ``1.6``
     - Notes
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.041 ms``
     - ``0.071 ms``
     - 0.61×
     - 32-row SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - ``0.150 ms``
     - **0.123 ms**
     - ``0.154 ms``
     - **1.22×**
     - Split ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.143 ms**
     - ``0.193 ms``
     - **1.42×**
     - Per-warp culling
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - **0.378 ms**
     - ``0.437 ms``
     - **3.02×**
     - ``8x8`` quad bwd
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.146 ms**
     - ``0.198 ms``
     - **1.47×**
     - 4-ch RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.398 ms**
     - ``0.467 ms``
     - **3.09×**
     - 4-ch fwd+bwd
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - **0.195 ms**
     - ``0.198 ms``
     - **1.85×**
     - AccuTile + sort
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - **0.111** / ``0.124 ms``
     - ``0.114`` / **0.115 ms**
     - **2.53×**
     - In-kernel ``uint8``
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - ``0.198 / 0.200 ms``
     - **0.189 / 0.187 ms**
     - **3.32×**
     - Single-pass fb

Zero-Unpack Compressed Inference (FP16 RGBT)
--------------------------------------------

End-to-end ``GaussianInferenceRenderer.render`` latency and throughput (median of 25 synchronized
iterations) across ``none`` (FP16 SH3), ``32b`` (32 B/Gaussian YCoCg), and ``16b`` (16 B/Gaussian
YCoCg), alongside two ``gsplat 1.6.0`` baselines, ``GaussianInferenceRenderer`` (JIT-compiled
``gsplat_scene_cuda``) and the reference ``rasterization()``:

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
     - **0.333 ms (3,006 FPS)**
     - **0.333 ms (3,001 FPS)**
     - **0.328 ms (3,053 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.358 ms`` (2,795 FPS)
     - ``0.347 ms`` (2,880 FPS)
     - ``0.345 ms`` (2,896 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.347 ms`` (2,883 FPS)
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.320 ms`` (3,129 FPS)
     - ``0.316 ms`` (3,163 FPS)
     - ``0.310 ms`` (3,230 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.342 ms`` (2,924 FPS)
     - ``0.330 ms`` (3,027 FPS)
     - ``0.328 ms`` (3,050 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.240 ms (4,169 FPS)**
     - **0.239 ms (4,188 FPS)**
     - **0.239 ms (4,188 FPS)**
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.472 ms`` (2,119 FPS)
     - ``0.461 ms`` (2,167 FPS)
     - ``0.458 ms`` (2,183 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.512 ms`` (1,955 FPS)
     - ``0.496 ms`` (2,015 FPS)
     - ``0.496 ms`` (2,015 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.438 ms`` (2,281 FPS)
     - ``0.443 ms`` (2,257 FPS)
     - ``0.423 ms`` (2,362 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.487 ms`` (2,055 FPS)
     - ``0.477 ms`` (2,095 FPS)
     - ``0.466 ms`` (2,145 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.632 ms (1,583 FPS)**
     - **0.601 ms (1,665 FPS)**
     - **0.590 ms (1,696 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.652 ms`` (1,534 FPS)
     - ``0.607 ms`` (1,647 FPS)
     - ``0.600 ms`` (1,666 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - **0.619 ms (1,615 FPS)**
     - ``0.583 ms`` (1,714 FPS)
     - ``0.569 ms`` (1,759 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.636 ms`` (1,571 FPS)
     - ``0.600 ms`` (1,666 FPS)
     - ``0.591 ms`` (1,691 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - ``0.626 ms`` (1,598 FPS)
     - **0.580 ms (1,726 FPS)**
     - **0.557 ms (1,794 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - **1.019 ms (981 FPS)**
     - ``1.003 ms`` (997 FPS)
     - **0.995 ms (1,005 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.108 ms`` (903 FPS)
     - ``1.026 ms`` (975 FPS)
     - ``1.055 ms`` (948 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - ``1.043 ms`` (959 FPS)
     - **1.001 ms (999 FPS)**
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.987 ms`` (1,013 FPS)
     - ``0.975 ms`` (1,025 FPS)
     - ``0.938 ms`` (1,066 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.081 ms`` (925 FPS)
     - ``1.000 ms`` (1,000 FPS)
     - ``0.987 ms`` (1,014 FPS)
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

   # Built-in replay profiler: re-runs captured rasterization() inputs on the backend selected by
   # SPLATAX_BACKEND; --input is a .pkl written by rasterization() when
   # GSPLAT_INPUT_CAPTURE_RASTERIZATION is set
   uv run splatax-profile --help
   SPLATAX_BACKEND=pallas uv run splatax-profile --input /path/to/capture.pkl

   # Quick throughput sanity benchmark (~10s)
   uv run python examples/benchmarks/bench_throughput.py --quick

   # Synthetic or COLMAP dataset end-to-end benchmark
   uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
