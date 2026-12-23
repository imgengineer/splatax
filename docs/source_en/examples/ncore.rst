Autonomous Driving: NCore v4 & Spinning LiDAR
=============================================

.. currentmodule:: splatax

``splatax`` natively supports multi-camera autonomous driving captures with non-pinhole
lenses (F-Theta, fisheye, OpenCV distortion), rolling shutter compensation, and spinning
LiDAR supervision using **3DGUT / Eval3D** :cite:p:`wu20253dgut`.

Installing Optional NCore Dependencies
--------------------------------------

.. code-block:: bash

   uv sync --extra ncore
   # or: pip install -e ".[ncore]"

Training with ``examples/av_trainer.py``
----------------------------------------

``examples/av_trainer.py`` trains multi-camera F-Theta 3DGUT scenes jointly with native
rolling-shutter LiDAR rendering supervision (``--lidar-render``), sky and dynamic-object
masking, 3DGS-MCMC, and PandaSet NPZ support:

.. code-block:: bash

   # NCore v4 sequence with multi-camera F-Theta + spinning LiDAR supervision + MCMC
   uv run python examples/av_trainer.py \
       --scene /path/to/ncore_scene/meta.json \
       --downscale 4 --max-steps 30000 \
       --mcmc --cap-max 1000000 \
       --lidar-render --lidar-render-subsample 16 --lidar-render-weight 0.5 \
       --result-dir results/av_ncore

   # Evaluate a saved checkpoint (--ckpt currently supports PandaSet NPZ scenes only)
   uv run python examples/av_trainer.py \
       --scene /path/to/pandaset_scene.npz \
       --ckpt results/av_pandaset/ckpts/ckpt_30000.npz

Training NCore v4 with ``examples/simple_trainer.py``
-----------------------------------------------------

``examples/simple_trainer.py`` also accepts ``--data_type ncore`` (automatically enabling
3DGUT / Eval3D for F-Theta and distorted cameras):

.. code-block:: bash

   uv run python examples/simple_trainer.py \
       --data_type ncore \
       --data_dir /path/to/ncore_scene/meta.json \
       --ncore_camera_ids camera_front \
       --with_ut --with_eval3d \
       --ncore_rolling_shutter \
       --max_steps 30000

Native Spinning LiDAR Rendering API
-----------------------------------

``splatax`` renders row-offset structured spinning LiDAR scans directly via
:func:`rasterization` with ``camera_model="lidar"`` and
:class:`RowOffsetStructuredSpinningLidarModelParametersExt`:

.. code-block:: python

   from splatax import (
       FOV,
       RowOffsetStructuredSpinningLidarModelParameters,
       RowOffsetStructuredSpinningLidarModelParametersExt,
       SpinningDirection,
       compute_lidar_tiling,
       rasterization,
   )
   from splatax.losses import lidar_distance_loss

   renders, alphas, info = rasterization(
       means=means,
       quats=quats,
       scales=scales,
       opacities=opacities,
       colors=colors,
       viewmats=viewmats,
       Ks=Ks,
       width=lidar_width,
       height=lidar_height,
       camera_model="lidar",
       lidar_coeffs=lidar_params_ext,
       with_ut=True,
       with_eval3d=True,
       packed=False,
       render_mode="RGB-Ed",  # distance along the ray, for lidar_distance_loss
   )
