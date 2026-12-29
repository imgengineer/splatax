Large-Scene & High-FPS Inference
================================

.. currentmodule:: splatax

:mod:`splatax.inference` renders one camera without gradients, inspired by
`HiGS (Hierarchically Tiled Gaussian Splatting) <https://research.nvidia.com/labs/sil/projects/higs/>`_.

How It Works
------------

* **Compact Gaussians**: :func:`splatax.inference.pack` stores positions in ``float32``, rotations,
  scales and opacities in ``float16``, and spherical harmonics in ``float16`` or, for degree 3, in
  32 or 16 bytes for each Gaussian (``sh_compression="32b"`` or ``"16b"``, YCoCg).
* **Decoding in Registers**: The kernels of both GPU backends decode the coefficients in registers,
  and do not load them for Gaussians outside the image.
* **Two-Level Culling**: The kernels test Gaussians against 16×16 tiles first, and then against
  smaller parts of them: blocks of 4×4 pixels with the Pallas backend, and parts of 8×8 pixels with
  the CuTe backend and ``tile_size=8``. They write ``float16`` images directly.
* **1,600+ FPS Throughput**: On an NVIDIA RTX 5090 at 1M Gaussians @ 720p (``32b`` / ``16b``
  SH3), the Pallas backend reaches **1,570 / 1,607 FPS** (``tile_size=16``) and
  **1,569 / 1,606 FPS** (``tile_size=8``). On the same GPU, the
  ``GaussianInferenceRenderer`` of ``gsplat 1.6.0`` reaches 1,277 / 1,311 FPS at ``tile_size=16``
  and 1,726 / 1,794 FPS at ``tile_size=8``. See
  :doc:`../tests/profile` for the full resolution and compression breakdown.

Python API Example
------------------

.. code-block:: python

   from splatax import Cameras, RenderConfig, inference, io

   packed = inference.pack(io.load_ply("splats.ply"), sh_compression="32b")
   cameras = Cameras(viewmat[None], K[None], width=1280, height=720)
   out = inference.render(packed, cameras, RenderConfig(tile_size=16))
   out.rgbt  # (1, 720, 1280, 4), float16: colors and transmittance

Running the Inference Demo & Real-Time Viewer
---------------------------------------------

.. code-block:: bash

   # Compare none / 32b / 16b SH3 compression quality and throughput
   uv run python examples/sample_inference.py --sh_compression 32b

   # Launch the interactive Viser viewer in compressed inference mode
   uv run python examples/simple_viewer.py \
       --ply /path/to/splats.ply --mode inference --sh_compression 32b

Rendering on Several GPUs
-------------------------

A scene that does not fit on one GPU can be spread over several: with
``RenderConfig(axis_name=...)`` inside ``jax.shard_map``, each device holds some of the Gaussians and
renders its own cameras. The devices exchange only the Gaussians that their cameras see, and
``radius_clip`` leaves out those that are too small in the image. :doc:`../apis/rendering` has an
example.
