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
  two-pass overhead. Inside ``@jax.jit``, pass ``packed=False`` so all array shapes remain static.
- ``use_bucketing``: Enables quarter-octave capacity bucketing in :class:`splatax.training.Trainer`
  with on-device GPU densification, eliminating per-refine XLA recompilation and peak VRAM spikes.
- ``sh_compression``: In :class:`splatax.scene.GaussianInferenceScene`, chooses between
  uncompressed FP16 SH3 (``"none"``), 32-byte YCoCg (``"32b"``), and 16-byte YCoCg (``"16b"``)
  decoded directly in GPU registers on both Pallas Mosaic GPU and CuTe DSL.

All profiling numbers below were measured on the **same idle NVIDIA GeForce RTX 5090** (32 GB,
``sm_120a``) using identical NumPy RNG seeds (``7/11/19/23``; ``4,172,895`` vs. ``4,172,899``
tile-Gaussian intersections; 5 warmup + median of 25 synchronized iterations), comparing
``splatax v0.1.1`` (commit ``c9c1c82``, ``Python 3.12``, ``jax[cuda13] >= 0.12.1``,
``nvidia-cutlass-dsl[cu13] >= 4.9.0``) against the baseline ``gsplat 1.6.0`` (commit ``512d366``,
PyTorch ``2.15.0+cu132``, ``fused-ssim==1.0.0``, ``Adam(..., fused=True)``, ``packed=False``).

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
     - Pallas ``v0.1.1`` (min / med)
     - CuTe ``v0.1.1`` (med)
     - Speedup
   * - ``2dgs`` (100k)
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **2.812 / 3.029 ms** (330/s)
     - ``3.182 ms`` (314/s)
     - **2.83×**
   * - ``2dgs`` (100k)
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.864 / 1.949 ms** (513/s)
     - ``2.076 ms`` (482/s)
     - **4.39×**
   * - ``3dgs`` (300k)
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.667 / 1.741 ms** (574/s)
     - ``1.879 ms`` (532/s)
     - **3.04×**
   * - ``3dgs`` (300k)
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.449 / 1.499 ms** (667/s)
     - ``1.549 ms`` (646/s)
     - **3.55×**
   * - ``3dgut`` (100k)
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **3.288 / 3.405 ms** (294/s)
     - ``3.688 ms`` (271/s)
     - **2.16×**
   * - ``3dgut`` (100k)
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.927 / 2.069 ms** (483/s)
     - ``2.308 ms`` (433/s)
     - **3.57×**

.. note::

   At ``step=6`` (SH0), the Adam bias correction enabled by default in ``v0.1.1`` (``t=7``) scales
   the early effective learning rate by ``~0.16×``, so synthetic Gaussians shrink more slowly during
   the 5 warmup steps and retain more tile intersections. Steady-state ``step=3001`` (SH3) matches
   ``fd76720`` (3DGS ``1.499`` vs. ``1.490 ms``). After the Hopper/Blackwell kernel optimizations,
   **Pallas Mosaic GPU is faster than both CuTe DSL and gsplat 1.6.0 in every training-step
   configuration in the table above**.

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
     - Pallas ``v0.1.1``
     - CuTe ``v0.1.1``
     - vs ``1.6``
     - Notes
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.065 ms``
     - ``0.066 ms``
     - 0.39×
     - 32-row SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - **0.150 ms**
     - ``0.154 ms``
     - ``0.156 ms``
     - 0.97×
     - Split ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.150 ms**
     - ``0.179 ms``
     - **1.37×**
     - Per-warp culling
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - **0.397 ms**
     - ``0.428 ms``
     - **2.88×**
     - ``8x8`` quad bwd
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.151 ms**
     - ``0.186 ms``
     - **1.43×**
     - 4-ch RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.414 ms**
     - ``0.455 ms``
     - **2.98×**
     - 4-ch fwd+bwd
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - ``0.196 ms``
     - **0.194 ms**
     - **1.84×**
     - AccuTile + sort
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - ``0.111 / 0.110 ms``
     - **0.106 / 0.103 ms**
     - **2.53×**
     - In-kernel ``uint8``
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - ``0.194 / 0.197 ms``
     - **0.190 / 0.188 ms**
     - **3.38×**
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
     - **0.315 ms (3,171 FPS)**
     - **0.310 ms (3,226 FPS)**
     - **0.305 ms (3,278 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.360 ms`` (2,778 FPS)
     - ``0.347 ms`` (2,879 FPS)
     - ``0.344 ms`` (2,907 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.347 ms`` (2,883 FPS)
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.303 ms`` (3,302 FPS)
     - ``0.293 ms`` (3,408 FPS)
     - ``0.288 ms`` (3,467 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.343 ms`` (2,912 FPS)
     - ``0.331 ms`` (3,017 FPS)
     - ``0.330 ms`` (3,028 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.240 ms (4,169 FPS)**
     - **0.239 ms (4,188 FPS)**
     - **0.239 ms (4,188 FPS)**
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.454 ms`` (2,205 FPS)
     - ``0.443 ms`` (2,256 FPS)
     - ``0.440 ms`` (2,274 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.507 ms`` (1,971 FPS)
     - ``0.493 ms`` (2,028 FPS)
     - ``0.497 ms`` (2,012 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.422 ms`` (2,372 FPS)
     - ``0.413 ms`` (2,420 FPS)
     - ``0.414 ms`` (2,418 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.487 ms`` (2,052 FPS)
     - ``0.473 ms`` (2,113 FPS)
     - ``0.469 ms`` (2,131 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.609 ms (1,643 FPS)**
     - **0.572 ms (1,749 FPS)**
     - **0.560 ms (1,785 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.647 ms`` (1,545 FPS)
     - ``0.605 ms`` (1,653 FPS)
     - ``0.603 ms`` (1,659 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - **0.584 ms (1,712 FPS)**
     - **0.555 ms (1,802 FPS)**
     - **0.542 ms (1,844 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.624 ms`` (1,601 FPS)
     - ``0.590 ms`` (1,696 FPS)
     - ``0.577 ms`` (1,732 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - ``0.626 ms`` (1,598 FPS)
     - ``0.580 ms`` (1,726 FPS)
     - ``0.557 ms`` (1,794 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - **1.020 ms (981 FPS)**
     - **0.973 ms (1,028 FPS)**
     - **0.987 ms (1,014 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.062 ms`` (942 FPS)
     - ``1.089 ms`` (918 FPS)
     - ``1.054 ms`` (949 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - ``1.043 ms`` (959 FPS)
     - ``1.001 ms`` (999 FPS)
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.984 ms`` (1,016 FPS)
     - ``0.930 ms`` (1,075 FPS)
     - ``0.967 ms`` (1,034 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.077 ms`` (929 FPS)
     - ``1.003 ms`` (998 FPS)
     - ``1.041 ms`` (960 FPS)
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
