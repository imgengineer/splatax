动态手术场景 4DGS（EndoNeRF）
=============================

``examples/dynamic_surgical_trainer.py`` 与 G-SHARP 一样，从立体内窥镜视频重建形变的组织。HexPlane 场与一个小网络把高斯的位置和时间映射为它的运动，并与高斯一起训练。

组成部分
--------

* :class:`splatax.data.EndoNeRFParser` 与 :class:`splatax.data.EndoNeRFDataset` 读取位姿、图像帧、立体相机的深度图与手术器械的掩码。:func:`splatax.data.multi_frame_depth_unprojection` 由深度生成初始高斯。
* :class:`splatax.nn.HexPlaneField` 与 :class:`splatax.nn.DeformNetwork` 是两个 Flax NNX 模块，预测 ``means``、``quats`` 与不透明度的偏移量。:func:`splatax.nn.plane_smoothness`、:func:`splatax.nn.time_smoothness` 与 :func:`splatax.nn.time_l1` 对该场做正则化。
* :class:`splatax.train.TwoStageScheduler` 先拟合不含运动的第一帧，再拟合所有帧。
* :class:`splatax.densify.DefaultStrategy` 在编译好的训练步之间增删高斯。

运行示例
--------

.. code-block:: bash

   # 在合成场景上快速试跑（无需外部数据集）
   uv run python examples/dynamic_surgical_trainer.py \
       --coarse_steps 50 --fine_steps 200

   # 真实的 EndoNeRF 手术数据
   uv run python examples/dynamic_surgical_trainer.py \
       --data_dir /path/to/endonerf_scene \
       --coarse_steps 3000 --fine_steps 15000 --init_max_points 50000 \
       --save_ckpt --save_gif --result_dir results/endonerf

脚本默认最多从 512 个高斯开始，只够合成场景使用；gsplat 从 50,000 个开始。HexPlane 场与形变网络也比 gsplat 的小，大小由脚本中 ``Config`` 的 ``hex_*`` 与 ``deform_*`` 字段设置。

每 8 帧留出一帧不参与训练（``--test_every``）。训练结束时，脚本打印这些帧的平均 PSNR，其中不计手术器械的像素。``--save_gif`` 把所有帧渲染成结果目录中的 ``preview.gif``。``--save_ckpt`` 把高斯、HexPlane 场与形变网络保存到 ``model.msgpack``，用脚本中的函数 ``load_model`` 读取。
