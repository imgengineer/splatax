训练框架、数据集与 Grain 数据加载
=================================

本页列出高层 Flax NNX 训练栈（:mod:`splatax.training`）、高斯初始化（:mod:`splatax.init_utils`）、场景容器（:mod:`splatax.scene`、:mod:`splatax.stage`）、数据集解析器（:mod:`splatax.io_manager`）以及统一的 ``grain.samplers.IndexSampler`` + ``grain.DataLoader`` 数据流管线（:mod:`splatax.data`）。

Trainer 与辅助模块
------------------

.. py:module:: splatax.training

.. autoclass:: TrainConfig
   :members:

.. autoclass:: Trainer
   :members: train_step, evaluate, save_checkpoint, load_checkpoint, export, sync_bucket

.. autofunction:: train

.. autofunction:: splatax.training.trainer.main

.. autofunction:: create_splats_from_points

.. autoclass:: BucketedSplats
   :members:

.. autofunction:: bucket_capacity

.. autofunction:: pad_splats_to_bucket

.. autofunction:: unpad_grads_from_bucket

.. autoclass:: BilateralGrid
   :members:

.. autofunction:: apply_bilateral_grid

.. autoclass:: PPISP
   :members:

.. autoclass:: PPISPConfig
   :members:

.. autofunction:: apply_ppisp

.. autofunction:: ppisp_regularization_loss

.. autoclass:: CameraOptModule
   :members:

.. autofunction:: apply_pose_deltas_to_camtoworlds

.. autofunction:: apply_pose_deltas_to_viewmats

.. autofunction:: rotation_6d_to_matrix

.. autofunction:: exponential_lr_decay

.. autoclass:: TwoStageScheduler
   :members:

.. autoclass:: TwoStageScheduleStep

.. autofunction:: save_checkpoint

.. autofunction:: load_checkpoint

高斯初始化
----------

.. py:module:: splatax.init_utils

.. autofunction:: multi_frame_depth_unprojection

.. autofunction:: knn_scale_init

场景容器
--------

.. py:module:: splatax.scene

.. autoclass:: Scene
   :members:

.. autoclass:: GaussianScene
   :members:

.. autoclass:: GaussianInferenceScene
   :members:

.. autoclass:: SHCompressionMode
   :members:

.. autodata:: splatax.scene.sh_compression.SH_COMPRESSION_MAP

.. autodata:: splatax.scene.sh_compression.SH_COMPRESSION_MODE_VALUES

.. py:module:: splatax.scene.functional

.. autofunction:: pack_gaussian_inference_scene

.. py:module:: splatax.stage

.. autoclass:: Stage
   :members:

Grain 数据加载与显存传输
------------------------

.. py:module:: splatax.data

``splatax.data`` 将 ``grain.samplers.IndexSampler``\ （通过 :class:`OffsetIndexSampler` 支持任意训练步数以及从检查点精确恢复训练）与 ``grain.DataLoader`` 整合为统一数据管线。默认配置（``cache_images=False``、``worker_count=4``）下由 4 个独立工作进程通过零拷贝共享内存从磁盘流式解码图像；传入 ``cache_images=True`` 或 ``"auto"`` 时可将紧凑 ``uint8`` 缓冲预解码至 CUDA ``pinned_host`` 内存（零 GPU 显存占用）供进程内零拷贝读取。

.. autoclass:: ColmapCamera
   :members:

.. autoclass:: Camera

.. autoclass:: Frame
   :members:

.. autoclass:: OffsetIndexSampler
   :members:

.. autofunction:: build_index_sampler

.. autofunction:: training_frame_dataloader

.. autofunction:: close_dataloader_iterator

.. autofunction:: image_dataset

.. autofunction:: preload_frames_rgb

.. autofunction:: make_u8_to_f32_transfer

.. autofunction:: prefetch_to_device

.. autofunction:: pinned_host_sharding

.. autofunction:: resolve_cache_images

.. autofunction:: parse_cache_images_arg

.. autofunction:: estimate_frames_cache_bytes

.. autodata:: DEFAULT_NUM_WORKERS

.. autodata:: DEFAULT_AUTO_CACHE_MAX_BYTES

.. autofunction:: remap_image_bilinear

数据集解析器与加载器
--------------------

.. py:module:: splatax.io_manager

COLMAP
^^^^^^

.. autoclass:: ColmapParser
   :members:

.. autoclass:: ColmapDataset
   :members: estimate_cache_bytes, preload_images, to_frames, to_grain_dataloader, to_grain_dataset

.. autofunction:: load_colmap

.. autofunction:: load_colmap_binary

.. autofunction:: load_colmap_text

.. autofunction:: load_colmap_images

.. autofunction:: load_colmap_points

.. autofunction:: compute_undistort_maps

NVIDIA NCore v4
^^^^^^^^^^^^^^^

.. autoclass:: NCoreParser
   :members:

.. autoclass:: NCoreDataset
   :members:

.. autofunction:: load_ncore_lidar_gt

.. autofunction:: load_ncore_sequence

.. autofunction:: build_ncore_lidar_model_ext

.. autoclass:: CameraRenderData
   :members:

.. autoclass:: LidarGroundTruth

.. autoclass:: RigidDynamicTrack

.. autoclass:: FrameConversion
   :members:

EndoNeRF（动态手术 4DGS）
^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: EndoNeRFParser
   :members:

.. autoclass:: EndoNeRFDataset
   :members:

.. autodata:: splatax.io_manager.endonerf.DatasetType

场景归一化
^^^^^^^^^^

.. autofunction:: normalize

.. autofunction:: similarity_from_cameras

.. autofunction:: align_principal_axes

.. autofunction:: transform_cameras

.. autofunction:: transform_points
