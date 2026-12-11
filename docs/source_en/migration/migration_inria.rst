Migrate from ``diff-gaussian-rasterization``
============================================

.. currentmodule:: splatax

``splatax`` provides compatibility wrappers matching the conventions of the original
Inria `diff-gaussian-rasterization <https://github.com/graphdeco-inria/diff-gaussian-rasterization>`_
backend, allowing existing research codebases to switch to JAX, Pallas Mosaic GPU, and
CuTe DSL with minimal changes.

Inria Compatibility Wrappers
----------------------------

* :func:`rasterization_inria_wrapper` — Accepts standard 3DGS inputs and aligns with the
  ``diff-gaussian-rasterization`` projection and shading conventions while dispatching to
  ``splatax``'s accelerated backend.
* :func:`rasterization_2dgs_inria_wrapper` — Matching wrapper for 2D Gaussian Splatting
  :cite:p:`huang20242dgs`.

Benefits of Migrating to ``splatax``
------------------------------------

* **Up to 65.9% Lower Peak GPU Memory**: On the Mip-NeRF 360 30k default-settings benchmark,
  the mean peak GPU memory of ``splatax v0.1.3`` is **3.05 GB**, **33.8% lower** than
  ``gsplat 1.6.0`` on the same GPU (4.61 GB) and **65.9% lower** than Inria 3DGS (8.95 GB;
  see :doc:`../tests/eval`).
* **Pure Python + JAX End-to-End**: No C++/NVCC extension compilation is required; both
  Pallas Mosaic GPU (selected automatically on Hopper/Blackwell ``sm_90+``) and NVIDIA
  CUTLASS CuTe DSL (selected automatically on pre-Hopper NVIDIA GPUs) provide complete,
  standalone operator suites alongside the Pure JAX CPU/``float64`` reference backend.
* **Extended Feature Set**: Native support for batched multi-camera rendering, packed
  sparse intersections, N-D feature rendering, 3DGS-MCMC, AbsGS, Mip-Splatting
  anti-aliasing, 3DGUT distorted/rolling-shutter cameras, spinning LiDAR, and multi-GPU
  distributed rendering.
