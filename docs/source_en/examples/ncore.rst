Autonomous Driving: NCore v4 & Spinning LiDAR
=============================================

.. currentmodule:: splatax

``splatax`` trains on the recordings of a car with several cameras and LiDARs. F-Theta, fisheye and
distorted cameras, rolling shutters and spinning LiDARs are rendered with **3DGUT**
:cite:p:`wu20253dgut`.

Installing Optional NCore Dependencies
--------------------------------------

.. code-block:: bash

   uv sync --extra ncore
   # or: pip install -e ".[ncore]"

Training with ``examples/av_trainer.py``
----------------------------------------

``examples/av_trainer.py`` trains on NCore v4 sequences with several cameras, or on PandaSet scenes as
``.npz`` files. The distances of a spinning LiDAR can supervise the training (``--lidar-render``).
Masks leave out the sky and moving objects:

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

``examples/simple_trainer.py`` also accepts ``--data_type ncore``. It selects ``--method 3dgut`` for
cameras with distortion or a rolling shutter:

.. code-block:: bash

   uv run python examples/simple_trainer.py \
       --data_type ncore \
       --data_dir /path/to/ncore_scene/meta.json \
       --ncore_camera_ids camera_front \
       --ncore_rolling_shutter \
       --max_steps 30000

Rendering a Spinning LiDAR
--------------------------

:meth:`Cameras.from_lidar` makes a camera of a spinning LiDAR, with one image row for each laser and
one column for each firing. A pose at the start and one at the end of the sweep give the motion of the
car:

.. code-block:: python

   from splatax import Cameras, RenderConfig, render
   from splatax.cameras import ShutterType, SpinningDirection, SpinningLidar
   from splatax.losses import lidar_distance_loss

   lidar = SpinningLidar.create(
       row_elevations_rad, column_azimuths_rad, row_azimuth_offsets_rad, SpinningDirection.CLOCKWISE
   )
   cameras = Cameras.from_lidar(
       viewmats, lidar, shutter=ShutterType.ROLLING_LEFT_TO_RIGHT, viewmats_end=viewmats_end
   )
   config = RenderConfig(method="3dgut", depth="expected", ray_depth=True)

   out = render(gaussians, cameras, config)
   loss = lidar_distance_loss(out.depth[..., 0], distances, valid)  # (C, rows, columns)

:func:`splatax.data.load_ncore_lidar_gt` returns such cameras and distances for an NCore sequence, and
:mod:`splatax.sensors` has the rays and angles of the elements.
