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
intersections; 5 warmup + median of 25 synchronized iterations), comparing ``splatax v0.1.3``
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
     - Pallas v0.1.3 (min / med)
     - CuTe v0.1.3 (med)
     - Pallas Speedup
   * - ``2dgs`` (100k)
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **2.040 / 2.111 ms** (474/s)
     - ``3.120 ms`` (321/s)
     - **4.06×**
   * - ``2dgs`` (100k)
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.594 / 1.669 ms** (599/s)
     - ``2.073 ms`` (482/s)
     - **5.13×**
   * - ``3dgs`` (300k)
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.641 / 1.708 ms** (585/s)
     - ``1.943 ms`` (515/s)
     - **3.10×**
   * - ``3dgs`` (300k)
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.374 / 1.407 ms** (711/s)
     - ``1.593 ms`` (628/s)
     - **3.79×**
   * - ``3dgut`` (100k)
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **2.175 / 2.255 ms** (443/s)
     - ``3.748 ms`` (267/s)
     - **3.26×**
   * - ``3dgut`` (100k)
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.622 / 1.679 ms** (596/s)
     - ``2.278 ms`` (439/s)
     - **4.39×**

.. note::

   At ``step=6`` (SH0), default Adam bias correction (``t=7``) scales the early effective
   learning rate by about ``0.16×``, so synthetic Gaussians shrink more slowly during the
   5-step warmup and retain more tile intersections. Relative to ``v0.1.2``, Pallas Mosaic GPU
   improves further on ``3dgs`` ``step=3001`` (``1.461 → 1.407 ms``), ``2dgs`` ``step=6``
   (``2.156 → 2.111 ms``), and ``3dgut`` ``step=6`` (``2.375 → 2.255 ms``). On the uniform
   100k synthetic scene, ``2dgs`` ``step=3001`` measures ``1.669 ms`` (vs. ``1.539 ms`` in
   ``v0.1.2``) due to exact union/sub-tile culling and Split-K overhead, while remaining
   **5.13×** faster than ``gsplat 1.6.0`` and dropping from ``162.3 s`` to ``131.4 s`` on
   real Mip-NeRF 360 scenes (see :doc:`eval`). Pallas beats both CuTe DSL and ``gsplat 1.6.0``
   across all six step configurations.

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
     - Pallas v0.1.3
     - CuTe v0.1.3
     - vs ``1.6``
     - Notes
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.040 ms``
     - ``0.066 ms``
     - 0.63×
     - 32-row coalesced SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - ``0.150 ms``
     - **0.124 ms**
     - ``0.153 ms``
     - **1.21×**
     - Split ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.134 ms**
     - ``0.182 ms``
     - **1.52×**
     - Warp + 2-edge cull
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - **0.378 ms**
     - ``0.429 ms``
     - **3.02×**
     - ``8x8`` quad bwd
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.135 ms**
     - ``0.185 ms``
     - **1.60×**
     - 4-ch RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.405 ms**
     - ``0.455 ms``
     - **3.04×**
     - 4-ch fwd+bwd
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - ``0.200 ms``
     - **0.194 ms**
     - **1.80×**
     - AccuTile + radix sort
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - **0.110 / 0.110 ms**
     - ``0.118 / 0.112 ms``
     - **2.53×**
     - In-kernel ``uint8`` norm
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - **0.197 / 0.200 ms**
     - ``0.214 / 0.203 ms``
     - **3.34×**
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
     - **0.342 ms (2,926 FPS)**
     - **0.329 ms (3,036 FPS)**
     - **0.329 ms (3,039 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.366 ms`` (2,731 FPS)
     - ``0.352 ms`` (2,843 FPS)
     - ``0.359 ms`` (2,784 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.347 ms`` (2,883 FPS)
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.315 ms`` (3,172 FPS)
     - ``0.313 ms`` (3,199 FPS)
     - ``0.313 ms`` (3,191 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.349 ms`` (2,868 FPS)
     - ``0.331 ms`` (3,022 FPS)
     - ``0.329 ms`` (3,043 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.240 ms (4,169 FPS)**
     - **0.239 ms (4,188 FPS)**
     - **0.239 ms (4,188 FPS)**
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.471 ms`` (2,124 FPS)
     - ``0.456 ms`` (2,191 FPS)
     - ``0.454 ms`` (2,202 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.514 ms`` (1,947 FPS)
     - ``0.497 ms`` (2,011 FPS)
     - ``0.494 ms`` (2,025 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.439 ms`` (2,276 FPS)
     - ``0.425 ms`` (2,350 FPS)
     - ``0.427 ms`` (2,341 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.488 ms`` (2,050 FPS)
     - ``0.475 ms`` (2,107 FPS)
     - ``0.468 ms`` (2,136 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.622 ms (1,607 FPS)**
     - **0.597 ms (1,676 FPS)**
     - **0.588 ms (1,702 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.640 ms`` (1,562 FPS)
     - ``0.604 ms`` (1,657 FPS)
     - ``0.597 ms`` (1,675 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - **0.617 ms (1,622 FPS)**
     - ``0.581 ms`` (1,721 FPS)
     - ``0.574 ms`` (1,741 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.629 ms`` (1,590 FPS)
     - ``0.594 ms`` (1,683 FPS)
     - ``0.582 ms`` (1,718 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - ``0.626 ms`` (1,598 FPS)
     - **0.580 ms (1,726 FPS)**
     - **0.557 ms (1,794 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - **0.982 ms (1,018 FPS)**
     - **0.935 ms (1,069 FPS)**
     - **0.937 ms (1,067 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.111 ms`` (900 FPS)
     - ``1.018 ms`` (983 FPS)
     - ``1.031 ms`` (970 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - ``1.043 ms`` (959 FPS)
     - ``1.001 ms`` (999 FPS)
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.926 ms`` (1,080 FPS)
     - ``0.900 ms`` (1,111 FPS)
     - ``0.889 ms`` (1,125 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.037 ms`` (964 FPS)
     - ``1.031 ms`` (970 FPS)
     - ``0.992 ms`` (1,008 FPS)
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
