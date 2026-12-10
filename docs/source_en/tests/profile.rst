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
``sm_120a``) using identical NumPy RNG seeds (``7/11/19/23``; ``4,172,895`` vs. ``4,172,899``
tile-Gaussian intersections; 5 warmup + median of 25 synchronized iterations), with ``splatax``
recorded at commit ``7f8f1ab`` (post-``v0.1.1`` ``main``, ``Python 3.12``, ``jax[cuda13] >= 0.12.1``,
``nvidia-cutlass-dsl[cu13] >= 4.9.0``) against the same-GPU baseline ``gsplat 1.6.0`` (commit
``512d366``, PyTorch ``2.15.0+cu132``, ``fused-ssim==1.0.0``, ``Adam(..., fused=True)``,
``packed=False``).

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
     - Pallas (min / med)
     - CuTe (med)
     - Speedup
   * - ``2dgs`` (100k)
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **2.057 / 2.138 ms** (468/s)
     - ``3.156 ms`` (317/s)
     - **4.01×**
   * - ``2dgs`` (100k)
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.477 / 1.537 ms** (651/s)
     - ``2.087 ms`` (479/s)
     - **5.57×**
   * - ``3dgs`` (300k)
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.669 / 1.716 ms** (583/s)
     - ``1.931 ms`` (518/s)
     - **3.09×**
   * - ``3dgs`` (300k)
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.509 / 1.543 ms** (648/s)
     - ``1.628 ms`` (614/s)
     - **3.45×**
   * - ``3dgut`` (100k)
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **2.242 / 2.340 ms** (427/s)
     - ``3.723 ms`` (269/s)
     - **3.15×**
   * - ``3dgut`` (100k)
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.559 / 1.647 ms** (607/s)
     - ``2.323 ms`` (430/s)
     - **4.48×**

.. note::

   At ``step=6`` (SH0), the Adam bias correction enabled by default (``t=7``) scales the early
   effective learning rate by ``~0.16×``, so synthetic Gaussians shrink more slowly during the 5
   warmup steps and retain more tile intersections. Relative to ``v0.1.1`` (``c9c1c82``), Pallas
   Mosaic GPU delivers large gains on ``2dgs`` (``step=6`` ``3.029 → 2.138 ms``, ``step=3001``
   ``1.949 → 1.537 ms``) and ``3dgut`` (``step=6`` ``3.405 → 2.340 ms``, ``step=3001``
   ``2.069 → 1.647 ms``), **and is faster than both CuTe DSL and gsplat 1.6.0 in every
   training-step configuration in the table above**. Auxiliary training paths as well as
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
     - Pallas
     - CuTe
     - vs ``1.6``
     - Notes
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.046 ms``
     - ``0.068 ms``
     - 0.55×
     - 32-row SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - ``0.150 ms``
     - **0.129 ms**
     - ``0.159 ms``
     - **1.16×**
     - Split ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.155 ms**
     - ``0.188 ms``
     - **1.32×**
     - Per-warp culling
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - **0.399 ms**
     - ``0.440 ms``
     - **2.86×**
     - ``8x8`` quad bwd
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.159 ms**
     - ``0.194 ms``
     - **1.35×**
     - 4-ch RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.411 ms**
     - ``0.467 ms``
     - **3.00×**
     - 4-ch fwd+bwd
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - **0.201 ms**
     - ``0.211 ms``
     - **1.80×**
     - AccuTile + sort
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - **0.114 / 0.114 ms**
     - ``0.124 / 0.122 ms``
     - **2.45×**
     - In-kernel ``uint8``
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - ``0.202`` / **0.206 ms**
     - **0.201** / ``0.210 ms``
     - **3.26×**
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
     - ``0.350 ms`` (2,856 FPS)
     - **0.342 ms (2,927 FPS)**
     - **0.333 ms (3,004 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.363 ms`` (2,757 FPS)
     - ``0.351 ms`` (2,846 FPS)
     - ``0.352 ms`` (2,842 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - **0.347 ms (2,883 FPS)**
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.327 ms`` (3,058 FPS)
     - ``0.320 ms`` (3,128 FPS)
     - ``0.330 ms`` (3,026 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.354 ms`` (2,824 FPS)
     - ``0.340 ms`` (2,941 FPS)
     - ``0.334 ms`` (2,992 FPS)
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
     - ``0.462 ms`` (2,163 FPS)
     - ``0.464 ms`` (2,156 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.522 ms`` (1,915 FPS)
     - ``0.497 ms`` (2,011 FPS)
     - ``0.504 ms`` (1,986 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.437 ms`` (2,288 FPS)
     - ``0.439 ms`` (2,276 FPS)
     - ``0.439 ms`` (2,278 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.493 ms`` (2,030 FPS)
     - ``0.473 ms`` (2,113 FPS)
     - ``0.470 ms`` (2,128 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.627 ms (1,596 FPS)**
     - ``0.607 ms`` (1,648 FPS)
     - **0.588 ms (1,700 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.641 ms`` (1,560 FPS)
     - **0.606 ms (1,651 FPS)**
     - ``0.615 ms`` (1,627 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - **0.620 ms (1,614 FPS)**
     - ``0.592 ms`` (1,690 FPS)
     - ``0.577 ms`` (1,733 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.628 ms`` (1,592 FPS)
     - ``0.596 ms`` (1,679 FPS)
     - ``0.583 ms`` (1,715 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - ``0.626 ms`` (1,598 FPS)
     - **0.580 ms (1,726 FPS)**
     - **0.557 ms (1,794 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``1.061 ms`` (942 FPS)
     - **0.983 ms (1,017 FPS)**
     - **0.972 ms (1,029 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.104 ms`` (906 FPS)
     - ``1.065 ms`` (939 FPS)
     - ``1.064 ms`` (940 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **1.043 ms (959 FPS)**
     - ``1.001 ms`` (999 FPS)
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``1.013 ms`` (987 FPS)
     - ``1.003 ms`` (997 FPS)
     - ``0.993 ms`` (1,007 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.053 ms`` (949 FPS)
     - ``1.016 ms`` (984 FPS)
     - ``1.039 ms`` (963 FPS)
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
