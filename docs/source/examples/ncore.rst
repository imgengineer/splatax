自动驾驶：NCore v4 与旋转式激光雷达
===================================

.. currentmodule:: splatax

``splatax`` 基于 **3DGUT / Eval3D** :cite:p:`wu20253dgut` 原生支持多相机自动驾驶采集数据，涵盖非针孔镜头（F-Theta、鱼眼、OpenCV 畸变）、卷帘快门补偿以及旋转式激光雷达（Spinning LiDAR）监督训练。

安装可选 NCore 依赖
-------------------

.. code-block:: bash

   uv sync --extra ncore
   # 或：pip install -e ".[ncore]"

使用 ``examples/av_trainer.py`` 训练
------------------------------------

``examples/av_trainer.py`` 支持多相机 F-Theta 3DGUT 与原生卷帘快门激光雷达渲染联合监督（``--lidar-render``）、天空与动态目标掩码、3DGS-MCMC 以及 PandaSet NPZ 数据格式：

.. code-block:: bash

   # NCore v4 序列：多相机 F-Theta + 旋转式激光雷达渲染监督 + MCMC
   uv run python examples/av_trainer.py \
       --scene /path/to/ncore_scene/meta.json \
       --downscale 4 --max-steps 30000 \
       --mcmc --cap-max 1000000 \
       --lidar-render --lidar-render-subsample 16 --lidar-render-weight 0.5 \
       --result-dir results/av_ncore

   # 评估已保存的检查点（--ckpt 目前仅支持 PandaSet NPZ 场景）
   uv run python examples/av_trainer.py \
       --scene /path/to/pandaset_scene.npz \
       --ckpt results/av_pandaset/ckpts/ckpt_30000.npz

使用 ``examples/simple_trainer.py`` 训练 NCore v4
-------------------------------------------------

``examples/simple_trainer.py`` 同样支持 ``--data_type ncore``\ （对 F-Theta 与畸变相机自动启用 3DGUT / Eval3D）：

.. code-block:: bash

   uv run python examples/simple_trainer.py \
       --data_type ncore \
       --data_dir /path/to/ncore_scene/meta.json \
       --ncore_camera_ids camera_front \
       --with_ut --with_eval3d \
       --ncore_rolling_shutter \
       --max_steps 30000

原生旋转式激光雷达渲染 API
--------------------------

在 :func:`rasterization` 中指定 ``camera_model="lidar"`` 并传入 :class:`RowOffsetStructuredSpinningLidarModelParametersExt`，即可渲染行偏移结构化旋转式激光雷达扫描：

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
       render_mode="RGB-Ed",  # 沿光线的距离，用于 lidar_distance_loss
   )
