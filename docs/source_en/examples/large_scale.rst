Large-Scene & High-FPS Inference
================================

.. currentmodule:: splatax

``splatax`` provides a dedicated low-latency inference rendering stack under
:mod:`splatax.experimental` and :mod:`splatax.scene`, inspired by
`HiGS (Hierarchically Tiled Gaussian Splatting) <https://research.nvidia.com/labs/sil/projects/higs/>`_.

Architecture Highlights
-----------------------

* **Compact Planar + FP16 Packing**: :class:`splatax.scene.GaussianInferenceScene` packs
  Gaussian attributes into planar FP32 ``means``, compact FP16 ``(quat, scale, opacity)``,
  and cached SH3 bitstreams (``"none"`` FP16, ``"32b"``, or ``"16b"`` YCoCg).
* **Zero-Unpack Register Decoding**: Both Pallas Mosaic GPU (``splatax.pallas.inference_fused``)
  and CuTe DSL (``splatax.kernels.inference_fused``) decode compressed SH3 bitstreams directly
  in GPU registers, skipping SH loads completely for frustum-culled Gaussians.
* **Two-Level Hierarchical Culling**: With ``tile_size=8``, ``splatax`` activates a
  two-level ``16x16`` macro-tile → ``4x(8x8)`` sub-tile exact convex quadratic culler
  with per-warp early exit and emits FP16 RGBT frames directly.
* **1,740+ FPS Throughput**: On an NVIDIA RTX 5090 at 1M Gaussians @ 720p (``32b`` / ``16b``
  SH3), ``GaussianInferenceRenderer`` reaches **1,676 / 1,702 FPS** (``tile_size=16``) and
  **1,721 / 1,741 FPS** (``tile_size=8``) on Pallas Mosaic GPU—well ahead of same-GPU
  ``gsplat 1.6.0`` ``GaussianInferenceRenderer`` at ``tile_size=16`` (1,277 / 1,311 FPS) and close
  to parity at ``tile_size=8`` (1,726 / 1,794 FPS). See
  :doc:`../tests/profile` for the full resolution and compression breakdown.

Python API Example
------------------

.. code-block:: python

   from splatax.scene import GaussianInferenceScene
   from splatax.experimental.render import GaussianInferenceRenderer

   inf_scene = GaussianInferenceScene.from_gaussian_tensors(
       means=means,
       quats=quats,
       scales=scales,
       opacities=opacities,
       colors=sh_coeffs,
       sh_degree=3,
       sh_compression="32b",  # "none" | "32b" | "16b"
       id="scene",
   )

   with GaussianInferenceRenderer(inf_scene, tile_size=16) as renderer:
       ret = renderer.render(viewmat=viewmat, K=K, width=1280, height=720)
       frame_rgbt_fp16 = ret.frame  # [1, H, W, 4] float16 RGBT

Running the Inference Demo & Real-Time Viewer
---------------------------------------------

.. code-block:: bash

   # Compare none / 32b / 16b SH3 compression quality and throughput
   uv run python examples/sample_inference.py --sh_compression 32b

   # Launch the interactive Viser viewer in compressed inference mode
   uv run python examples/simple_viewer.py \
       --ply /path/to/splats.ply --mode inference --sh_compression 32b

Multi-GPU Distributed Rendering
-------------------------------

For scenes with tens of millions of Gaussians exceeding single-GPU memory, pass
``distributed=True`` to :func:`rasterization` (see :mod:`splatax.distributed`) to shard
Gaussians across JAX devices / processes with differentiable variable-length
``all_to_all_tensor_list`` communication and ``radius_clip`` culling for distant splats.
