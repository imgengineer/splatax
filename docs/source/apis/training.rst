Training, Datasets & Grain Data Loading
=======================================

This page documents the high-level Flax NNX training stack (:mod:`splatax.training`),
scene containers (:mod:`splatax.scene`), dataset parsers (:mod:`splatax.io_manager`),
and the unified ``grain.samplers.IndexSampler`` + ``grain.DataLoader`` pipeline
(:mod:`splatax.data`).

Trainer & Auxiliary Modules
---------------------------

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

Scene Containers
----------------

.. currentmodule:: splatax.scene

.. autoclass:: GaussianScene
   :members:

.. autoclass:: GaussianInferenceScene
   :members:

Grain Data Loading & Memory Transfer
------------------------------------

.. currentmodule:: splatax.data

``splatax.data`` provides a unified Grain data pipeline combining
``grain.samplers.IndexSampler`` (wrapped in :class:`OffsetIndexSampler` for arbitrary
step counts and exact checkpoint resume) with ``grain.DataLoader``. By default
(``cache_images=False``, ``worker_count=4``), images stream from disk across 4 worker
processes via zero-copy shared memory; passing ``cache_images=True`` or ``"auto"``
decodes compact ``uint8`` buffers into CUDA ``pinned_host`` memory (zero GPU VRAM) for
in-process zero-copy access.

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

Dataset Parsers & Loaders
-------------------------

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

EndoNeRF (Surgical 4DGS)
^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: EndoNeRFParser
   :members:

.. autoclass:: EndoNeRFDataset
   :members:
