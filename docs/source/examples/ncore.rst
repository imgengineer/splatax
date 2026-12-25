自动驾驶：NCore v4 与旋转式激光雷达
===================================

.. currentmodule:: splatax

``splatax`` 可以用车载多相机与激光雷达的采集数据训练。F-Theta、鱼眼与带畸变的相机、卷帘快门以及旋转式激光雷达都用 **3DGUT** :cite:p:`wu20253dgut` 渲染。

安装可选的 NCore 依赖
---------------------

.. code-block:: bash

   uv sync --extra ncore
   # 或者：pip install -e ".[ncore]"

使用 ``examples/av_trainer.py`` 训练
------------------------------------

``examples/av_trainer.py`` 在 NCore v4 多相机序列或 ``.npz`` 格式的 PandaSet 场景上训练，可以用旋转式激光雷达的距离作监督（``--lidar-render``），并用掩码排除天空与移动物体：

.. code-block:: bash

   # NCore v4 序列：多相机 F-Theta + 旋转式激光雷达监督 + MCMC
   uv run python examples/av_trainer.py \
       --scene /path/to/ncore_scene/meta.json \
       --downscale 4 --max-steps 30000 \
       --mcmc --cap-max 1000000 \
       --lidar-render --lidar-render-subsample 16 --lidar-render-weight 0.5 \
       --result-dir results/av_ncore

   # 评估保存的检查点（--ckpt 目前仅支持 PandaSet NPZ 场景）
   uv run python examples/av_trainer.py \
       --scene /path/to/pandaset_scene.npz \
       --ckpt results/av_pandaset/ckpts/ckpt_30000.npz

使用 ``examples/simple_trainer.py`` 训练 NCore v4 场景
------------------------------------------------------

``examples/simple_trainer.py`` 也支持 ``--data_type ncore``，遇到带畸变或卷帘快门的相机时会选择 ``--method 3dgut``：

.. code-block:: bash

   uv run python examples/simple_trainer.py \
       --data_type ncore \
       --data_dir /path/to/ncore_scene/meta.json \
       --ncore_camera_ids camera_front \
       --ncore_rolling_shutter \
       --max_steps 30000

渲染旋转式激光雷达
------------------

:meth:`Cameras.from_lidar` 由旋转式激光雷达构造一个相机，图像的每一行对应一束激光，每一列对应一次发射。扫描开始与结束时的两个位姿给出车辆的运动：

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

:func:`splatax.data.load_ncore_lidar_gt` 为 NCore 序列返回这样的相机与距离，:mod:`splatax.sensors` 提供各测量单元的射线与角度。
