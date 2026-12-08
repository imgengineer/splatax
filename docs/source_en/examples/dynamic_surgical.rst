Dynamic Surgical 4DGS (EndoNeRF)
================================

.. currentmodule:: splatax

``examples/dynamic_surgical_trainer.py`` and :mod:`splatax.contrib.dynamic` implement
two-stage coarse-to-fine deformable 4D Gaussian Splatting (G-SHARP style) for monocular
dynamic surgical scene reconstruction from EndoNeRF captures.

Key Components
--------------

* **EndoNeRF Loader** (:class:`splatax.io_manager.EndoNeRFParser`,
  :class:`splatax.io_manager.EndoNeRFDataset`): Loads LLFF ``poses_bounds.npy``, RGB
  frames, stereo depth maps, and binary surgical-tool occlusion masks.
* **Spatiotemporal Deformation Field** (:class:`splatax.contrib.dynamic.HexPlaneField`,
  :class:`splatax.contrib.dynamic.DeformNetwork`): Multi-resolution HexPlane encoding
  predicting per-timestamp offsets for ``means``, ``quats``, and ``opacities``.
* **Dynamic Strategy & Regularizers** (:class:`splatax.contrib.dynamic.DynamicStrategy`,
  :func:`splatax.contrib.dynamic.hexplane_regularization`,
  :func:`splatax.contrib.dynamic.plane_smoothness`,
  :func:`splatax.contrib.dynamic.time_smoothness`).

Running the Example
-------------------

.. code-block:: bash

   # Synthetic-scene smoke test (no external dataset required)
   uv run python examples/dynamic_surgical_trainer.py \
       --coarse_steps 50 --fine_steps 200

   # Real EndoNeRF surgical capture
   uv run python examples/dynamic_surgical_trainer.py \
       --data_dir /path/to/endonerf_scene \
       --coarse_steps 3000 --fine_steps 15000
