Training, Datasets & Grain Data Loading
=======================================

This page documents the high-level Flax NNX training stack (:mod:`splatax.training`),
Gaussian initialization (:mod:`splatax.init_utils`), scene containers (:mod:`splatax.scene`,
:mod:`splatax.stage`), dataset parsers (:mod:`splatax.io_manager`), and the unified
``grain.samplers.IndexSampler`` + ``grain.DataLoader`` pipeline (:mod:`splatax.data`).

Trainer & Auxiliary Modules
---------------------------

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

Gaussian Initialization
-----------------------

.. py:module:: splatax.init_utils

.. autofunction:: multi_frame_depth_unprojection

.. autofunction:: knn_scale_init

Scene Containers
----------------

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

Grain Data Loading & Memory Transfer
------------------------------------

.. py:module:: splatax.data

``splatax.data`` provides a unified Grain data pipeline combining
``grain.samplers.IndexSampler`` (wrapped in :class:`OffsetIndexSampler` for arbitrary
step counts and exact checkpoint resume) with ``grain.DataLoader``. By default
(``cache_images=False``, ``worker_count=4``), images stream from disk across 4 worker
processes via zero-copy shared memory; passing ``cache_images=True`` or ``"auto"``
decodes compact ``uint8`` buffers into CUDA ``pinned_host`` memory (zero GPU VRAM) for
in-process zero-copy access.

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

Dataset Parsers & Loaders
-------------------------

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

EndoNeRF (Surgical 4DGS)
^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: EndoNeRFParser
   :members:

.. autoclass:: EndoNeRFDataset
   :members:

.. autodata:: splatax.io_manager.endonerf.DatasetType

Scene Normalization
^^^^^^^^^^^^^^^^^^^

.. autofunction:: normalize

.. autofunction:: similarity_from_cameras

.. autofunction:: align_principal_axes

.. autofunction:: transform_cameras

.. autofunction:: transform_points
