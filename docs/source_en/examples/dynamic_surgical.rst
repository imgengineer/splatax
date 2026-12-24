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
       --coarse_steps 3000 --fine_steps 15000 --init_max_points 50000 \
       --save_ckpt --save_gif --result_dir results/endonerf

The script starts from at most 512 Gaussians by default, which is enough only for the synthetic
scene. gsplat starts from 50,000. The HexPlane field and the deformation network are also smaller
than those of gsplat. The fields ``hex_*`` and ``deform_*`` of ``Config`` in the script set their
sizes.

Every eighth frame of a capture is left out of the training (``--test_every``). At the end, the
script prints the mean PSNR of these frames without the pixels of the surgical tools.
``--save_gif`` renders all frames to ``preview.gif`` in the result directory. ``--save_ckpt``
saves the Gaussians, the HexPlane field, and the deformation network to its folder ``ckpt``, which
:func:`splatax.training.load_checkpoint` reads:

.. code-block:: python

   from splatax.training import load_checkpoint

   checkpoint = load_checkpoint("results/endonerf/ckpt")
   means = checkpoint["splats"]["means"]
   hexplane_params = checkpoint["aux"]["hexplane"]["params"]
   deform_net_params = checkpoint["aux"]["deform_net"]["params"]
