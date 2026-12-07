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

* **Up to 66% Lower Peak GPU Memory**: On Mip-NeRF 360 30k default settings, ``splatax v0.1.1``
  peaks at **3.00 GB** mean VRAM—**35.0% less** than same-GPU ``gsplat 1.6.0`` (4.61 GB) and
  **66% less** than Inria 3DGS (8.95 GB; see :doc:`../tests/eval`).
* **Pure Python + JAX End-to-End**: No C++/NVCC wheel compilation required; both
  Pallas Mosaic GPU (selected on Hopper/Blackwell ``sm_90+``) and NVIDIA CUTLASS CuTe DSL
  (selected on pre-Hopper GPUs) provide complete, standalone operator suites alongside
  the Pure JAX CPU/``float64`` reference backend.
* **Extended Feature Set**: Native support for batched multi-camera rendering, packed
  sparse intersections, N-D feature rendering, 3DGS-MCMC, AbsGS, Mip-Splatting
  anti-aliasing, 3DGUT distorted/rolling-shutter cameras, spinning LiDAR, and multi-GPU
  distributed rendering.
