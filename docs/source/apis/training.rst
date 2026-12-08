训练框架、数据集与 Grain 数据加载
=================================

本页列出高层 Flax NNX 训练栈（:mod:`splatax.training`）、场景容器（:mod:`splatax.scene`）、数据集解析器（:mod:`splatax.io_manager`）以及统一的 ``grain.samplers.IndexSampler`` + ``grain.DataLoader`` 数据流管线（:mod:`splatax.data`）。

Trainer 与辅助模块
------------------

.. currentmodule:: splatax.training

.. autoclass:: TrainConfig
   :members:

.. autoclass:: Trainer
   :members: train_step, evaluate, save_checkpoint, load_checkpoint, export, sync_bucket

.. autofunction:: train

.. autofunction:: create_splats_from_points

.. autoclass:: BucketedSplats
   :members:

.. autofunction:: bucket_capacity

.. autoclass:: BilateralGrid
   :members:

.. autoclass:: PPISP
   :members:

.. autoclass:: PPISPConfig
   :members:

.. autoclass:: CameraOptModule
   :members:

.. autofunction:: exponential_lr_decay

.. autofunction:: save_checkpoint

.. autofunction:: load_checkpoint

场景容器
--------

.. currentmodule:: splatax.scene

.. autoclass:: GaussianScene
   :members:

.. autoclass:: GaussianInferenceScene
   :members:

Grain 数据加载与显存传输
------------------------

.. currentmodule:: splatax.data

``splatax.data`` 将 ``grain.samplers.IndexSampler``\ （通过 :class:`OffsetIndexSampler` 支持任意训练步数以及从检查点精确恢复训练）与 ``grain.DataLoader`` 整合为统一数据管线。默认配置（``cache_images=False``、``worker_count=4``）下由 4 个独立工作进程通过零拷贝共享内存从磁盘流式解码图像；传入 ``cache_images=True`` 或 ``"auto"`` 时可将紧凑 ``uint8`` 缓冲预解码至 CUDA ``pinned_host`` 内存（零 GPU 显存占用）供进程内零拷贝读取。

.. autoclass:: ColmapCamera
   :members:

.. autoclass:: Frame
   :members:

.. autoclass:: OffsetIndexSampler
   :members:

.. autofunction:: build_index_sampler

.. autofunction:: training_frame_dataloader

.. autofunction:: image_dataset

.. autofunction:: preload_frames_rgb

.. autofunction:: make_u8_to_f32_transfer

.. autofunction:: prefetch_to_device

.. autofunction:: pinned_host_sharding

.. autofunction:: resolve_cache_images

.. autofunction:: parse_cache_images_arg

数据集解析器与加载器
--------------------

.. currentmodule:: splatax.io_manager

COLMAP
^^^^^^

.. autoclass:: ColmapParser
   :members:

.. autoclass:: ColmapDataset
   :members: estimate_cache_bytes, preload_images, to_frames, to_grain_dataloader, to_grain_dataset

.. autofunction:: load_colmap

NVIDIA NCore v4
^^^^^^^^^^^^^^^

.. autoclass:: NCoreParser
   :members:

.. autoclass:: NCoreDataset
   :members:

.. autofunction:: load_ncore_lidar_gt

EndoNeRF（动态手术 4DGS）
^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: EndoNeRFParser
   :members:

.. autoclass:: EndoNeRFDataset
   :members:
