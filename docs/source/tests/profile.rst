Profiling & Throughput Benchmarks
=================================

``splatax`` includes both a built-in CLI profiler (``splatax-profile``) and reproducible
benchmark runners under ``examples/benchmarks/`` to measure CuTe DSL, Pallas Mosaic GPU,
and Pure JAX kernel latencies, end-to-end ``Trainer`` step times, and compressed
inference FPS.

Built-In Profiler CLI
---------------------

.. code-block:: bash

   # Inspect all profiler options
   uv run splatax-profile --help

   # Profile forward/backward rasterization or training workloads
   uv run splatax-profile --backend cute

Reproducible Microbenchmarks
----------------------------

.. code-block:: bash

   # Quick kernel, Trainer step, and compressed inference throughput suite
   uv run python examples/benchmarks/bench_throughput.py --quick

   # Compare CuTe DSL vs. Pallas Mosaic GPU
   SPLATAX_BACKEND=cute   uv run python examples/benchmarks/bench_throughput.py --quick
   SPLATAX_BACKEND=pallas uv run python examples/benchmarks/bench_throughput.py --quick

   # Synthetic or COLMAP dataset end-to-end benchmark
   uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200

Reference Numbers (NVIDIA RTX 5090, Idle)
-----------------------------------------

Measured on an idle **NVIDIA RTX 5090 (``sm_120a``)**, ``Python 3.12``,
``jax[cuda13] >= 0.12.1``, ``nvidia-cutlass-dsl[cu13] >= 4.9.0``, ``tile_size=16``,
``SH degree=3``:

End-to-End ``Trainer`` Step (1280×720, L1 + SSIM + Fused 6-Tensor ``SelectiveAdam``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 16 20 20 14

   * - Mode & Scene
     - Step
     - CuTe DSL (min / med)
     - Pallas Mosaic GPU (min / med)
     - Throughput (med)
   * - ``2dgs`` (100k Gaussians)
     - ``step=6`` (SH0)
     - ``2.728 / 2.801 ms``
     - ``3.377 / 3.457 ms``
     - **357 step/s**
   * - ``2dgs`` (100k Gaussians)
     - ``step=3001`` (SH3)
     - ``2.800 / 2.878 ms``
     - ``3.219 / 3.311 ms``
     - **348 step/s**
   * - ``3dgs`` (300k Gaussians)
     - ``step=6`` (SH0)
     - ``1.699 / 1.737 ms``
     - ``1.915 / 2.060 ms``
     - **576 step/s**
   * - ``3dgs`` (300k Gaussians)
     - ``step=3001`` (SH3)
     - **1.547 / 1.602 ms**
     - ``1.677 / 1.777 ms``
     - **624 step/s**
   * - ``3dgut / Eval3D`` (100k Gaussians)
     - ``step=6`` (SH0)
     - ``2.550 / 2.616 ms``
     - ``3.525 / 3.652 ms``
     - **382 step/s**
   * - ``3dgut / Eval3D`` (100k Gaussians)
     - ``step=3001`` (SH3)
     - **2.333 / 2.431 ms**
     - ``3.185 / 3.325 ms``
     - **411 step/s**

Core Kernel & Compressed Inference Microbenchmarks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 36 18 18 28

   * - Kernel & Workload
     - CuTe DSL
     - Pallas Mosaic GPU
     - Notes
   * - ``SH3`` (300k) · fwd / fwd+bwd
     - ``0.062 / 0.116 ms``
     - ``0.050 / 0.204 ms``
     - Coalesced 32-row SMEM
   * - ``3DGS Rasterizer`` (300k @ 720p, c=3) · fwd / fwd+bwd
     - ``0.205 / 0.532 ms``
     - ``0.224 / 0.628 ms``
     - 4.28M isects, 2×2 quad + ``half2``
   * - ``Radix Pair Sort`` (720p, 4.28M / 4.5M) · unif / clust8
     - ``0.105 / 0.089 ms``
     - —
     - 128-bit ``v4`` loads + 48-reg scatter
   * - ``Fused L1+SSIM`` (720p, f32 / u8) · med
     - ``0.107 / 0.111 ms``
     - ``0.136 / 0.151 ms``
     - 80 regs, 0 spill, streaming SMEM
   * - ``Inference 1M @ 720p`` (32b SH3) · ``tile=16 / tile=8``
     - **1,004 / 1,080 FPS**
     - —
     - Zero-unpack FP16 RGBT output
