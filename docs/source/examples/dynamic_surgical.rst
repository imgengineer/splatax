动态手术场景 4DGS（EndoNeRF）
=============================

.. currentmodule:: splatax

``examples/dynamic_surgical_trainer.py`` 与 :mod:`splatax.contrib.dynamic` 实现了两阶段由粗到精的可变形 4D 高斯泼溅（G-SHARP 风格），面向 EndoNeRF 单目动态手术场景重建。

核心组件
--------

* **EndoNeRF 数据加载器**\ （:class:`splatax.io_manager.EndoNeRFParser`、:class:`splatax.io_manager.EndoNeRFDataset`）：读取 LLFF ``poses_bounds.npy``、RGB 帧、双目深度图以及二值手术器械遮挡掩码。
* **时空形变场**\ （:class:`splatax.contrib.dynamic.HexPlaneField`、:class:`splatax.contrib.dynamic.DeformNetwork`）：多分辨率 HexPlane 编码，逐时间戳预测 ``means``、``quats`` 与 ``opacities`` 偏移量。
* **动态致密化策略与正则项**\ （:class:`splatax.contrib.dynamic.DynamicStrategy`、:func:`splatax.contrib.dynamic.hexplane_regularization`、:func:`splatax.contrib.dynamic.plane_smoothness`、:func:`splatax.contrib.dynamic.time_smoothness`）。

运行示例
--------

.. code-block:: bash

   # 合成场景冒烟测试（无需外部数据集）
   uv run python examples/dynamic_surgical_trainer.py \
       --coarse_steps 50 --fine_steps 200

   # 真实 EndoNeRF 手术采集数据
   uv run python examples/dynamic_surgical_trainer.py \
       --data_dir /path/to/endonerf_scene \
       --coarse_steps 3000 --fine_steps 15000
