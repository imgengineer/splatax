训练
====

.. py:module:: splatax.train

:mod:`splatax.train` 用带位姿的图像训练高斯。训练状态是不可变的 pytree，一个训练步就是从一个状态到下一个状态的函数。渲染、损失、梯度、优化器和统计量都在同一个编译好的程序中完成，其中的 GPU 核函数会合并重复的工作。

.. code-block:: python

   from splatax import Cameras, Gaussians, io, train

   config = train.TrainConfig(max_steps=30_000, means_lr_final=1.6e-6)
   state = train.create_state(
       Gaussians.from_points(points, rgb, sh_degree=config.sh_degree),
       config,
       scene_scale=scene_scale,
   )
   for viewmats, Ks, images in batches:  # (C, 4, 4), (C, 3, 3), (C, H, W, 3)
       cameras = Cameras(viewmats, Ks, width=images.shape[2], height=images.shape[1])
       state, metrics = train.train_step(state, train.Batch(cameras, images))

   io.save("splats.ply", state.gaussians)

.. warning::

   ``train_step`` 会接管旧状态的显存，这样大场景只需占用一份。调用之后，旧状态的数组不能再使用。请用返回的新状态继续；需要保留某个时刻的结果时，用 ``state.gaussians`` 或 :func:`save_checkpoint`。

:func:`train_and_evaluate` 是命令 ``splatax-train`` 所用的训练循环，包含图像加载、检查点和评估。不用这个模块、自己编写训练循环的方法见 :doc:`densify`。

状态与训练步
------------

.. autofunction:: create_state

.. autofunction:: train_step

.. autoclass:: TrainState
   :members: gaussians

.. autoclass:: Batch

.. autoclass:: Metrics

.. autoclass:: AuxState

.. autoclass:: PairBuffer

.. autoclass:: PendingUpdates

设置
----

.. autoclass:: TrainConfig
   :members: fast, scaled_steps

.. autofunction:: parse_resolution_schedule_arg

.. autofunction:: parse_batch_schedule_arg

评估与检查点
------------

.. autofunction:: evaluate

.. autofunction:: save_checkpoint

.. autofunction:: load_checkpoint

在数据集上训练
--------------

.. autofunction:: train_and_evaluate

.. autofunction:: enable_compilation_cache

.. autofunction:: main

两阶段调度
----------

.. autoclass:: TwoStageScheduler
   :members:

.. autoclass:: TwoStageScheduleStep
