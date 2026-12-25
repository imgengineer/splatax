数据集
======

.. py:module:: splatax.data

:mod:`splatax.data` 读取拍摄数据，并把图像流式传到 GPU。每张图像由一个 :class:`Frame` 描述，其中的 :class:`Camera` 保存 NumPy 数组。``frame.camera.to_cameras()`` 返回 :func:`splatax.render` 所用的 :class:`~splatax.Cameras`。

.. code-block:: python

   from splatax import data, train

   parser = data.ColmapParser("/path/to/360_v2/garden", factor=4, normalize=True, test_every=8)
   frames = data.ColmapDataset(parser, "train").to_frames()
   val_frames = data.ColmapDataset(parser, "val").to_frames()

   state, evaluations = train.train_and_evaluate(
       frames, parser.points, parser.points_rgb / 255.0, val_frames=val_frames, eval_steps=[30_000]
   )

COLMAP
------

.. autoclass:: ColmapParser
   :members:

.. autoclass:: ColmapDataset
   :members: estimate_cache_bytes, preload_images, to_frames, to_grain_dataloader, to_grain_dataset

.. autofunction:: load_colmap

.. autofunction:: load_colmap_binary

.. autofunction:: load_colmap_text

.. autofunction:: load_colmap_images

.. autofunction:: load_colmap_points

.. autoclass:: Frame
   :members:

.. autoclass:: ColmapCamera
   :members:

.. autoclass:: Camera

.. autofunction:: compute_undistort_maps

.. autofunction:: remap_image_bilinear

NVIDIA NCore v4
---------------

.. autoclass:: NCoreParser
   :members:

.. autoclass:: NCoreDataset
   :members:

.. autofunction:: load_ncore_sequence

.. autofunction:: load_ncore_lidar_gt

.. autoclass:: LidarGroundTruth
   :members: cameras

.. autofunction:: ncore_spinning_lidar

.. autoclass:: RigidDynamicTrack

.. autoclass:: FrameConversion
   :members:

EndoNeRF
--------

.. autoclass:: EndoNeRFParser
   :members:

.. autoclass:: EndoNeRFDataset
   :members:

.. autodata:: DatasetType

图像加载
--------

加载器由 ``grain.samplers.IndexSampler``\ （外面包一层 :class:`OffsetIndexSampler`，支持任意步数和精确续训）与 ``grain.DataLoader`` 组成。默认设置（``cache_images=False``、``worker_count=4``）下，4 个工作进程解码图像，并通过共享内存传递。工作进程会重新导入主模块，因此使用它们的脚本要把代码放在 ``if __name__ == "__main__":`` 之下。``cache_images=True`` 或 ``"auto"`` 会一次性把图像解码成 ``uint8`` 数组，存放在 CUDA ``pinned_host`` 内存中，不占用显存。

.. autofunction:: training_frame_dataloader

.. autofunction:: image_dataset

.. autoclass:: OffsetIndexSampler
   :members:

.. autofunction:: build_index_sampler

.. autofunction:: close_dataloader_iterator

.. autofunction:: preload_frames_rgb

.. autofunction:: make_u8_to_f32_transfer

.. autofunction:: prefetch_to_device

.. autofunction:: pinned_host_sharding

.. autofunction:: resolve_cache_images

.. autofunction:: parse_cache_images_arg

.. autofunction:: estimate_frames_cache_bytes

.. autodata:: DEFAULT_NUM_WORKERS

.. autodata:: DEFAULT_AUTO_CACHE_MAX_BYTES

初始点
------

.. autofunction:: multi_frame_depth_unprojection

.. autofunction:: knn_scale_init

场景归一化
----------

.. autofunction:: normalize

.. autofunction:: similarity_from_cameras

.. autofunction:: align_principal_axes

.. autofunction:: transform_cameras

.. autofunction:: transform_points
