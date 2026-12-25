Dynamic Surgical 4DGS (EndoNeRF)
================================

``examples/dynamic_surgical_trainer.py`` reconstructs deforming tissue from the video of a stereo
endoscope, as G-SHARP does. A HexPlane field and a small network map the position of a Gaussian and
the time to its motion, and are trained together with the Gaussians.

Components
----------

* :class:`splatax.data.EndoNeRFParser` and :class:`splatax.data.EndoNeRFDataset` load the poses, the
  frames, the depth maps of the stereo camera and the masks of the surgical tools.
  :func:`splatax.data.multi_frame_depth_unprojection` makes the initial Gaussians from the depths.
* :class:`splatax.nn.HexPlaneField` and :class:`splatax.nn.DeformNetwork`, two Flax NNX modules,
  predict offsets of ``means``, ``quats`` and opacities. :func:`splatax.nn.plane_smoothness`,
  :func:`splatax.nn.time_smoothness` and :func:`splatax.nn.time_l1` regularize the field.
* :class:`splatax.train.TwoStageScheduler` first fits the first frame without motion, and then all
  frames.
* :class:`splatax.densify.DefaultStrategy` refines the Gaussians between the compiled steps.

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
``--save_gif`` renders all frames to ``preview.gif`` in the result directory. ``--save_ckpt`` saves the
Gaussians, the HexPlane field, and the deformation network to ``model.msgpack``. The function
``load_model`` of the script reads this file.
