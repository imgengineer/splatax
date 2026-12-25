Data Sets
=========

.. py:module:: splatax.data

:mod:`splatax.data` reads captures and streams their images to the GPU. Each image is described by a
:class:`Frame`, whose :class:`Camera` holds NumPy arrays. ``frame.camera.to_cameras()`` returns the
:class:`~splatax.Cameras` that :func:`splatax.render` takes.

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

Loading Images
--------------

The loaders combine ``grain.samplers.IndexSampler``, wrapped in :class:`OffsetIndexSampler` for
arbitrary numbers of steps and exact resumption, with ``grain.DataLoader``. By default
(``cache_images=False``, ``worker_count=4``), four worker processes decode the images and pass them on
through shared memory. The workers import the main module again, so a script that uses them needs
its code under ``if __name__ == "__main__":``. ``cache_images=True`` or ``"auto"`` decodes the images
once to ``uint8`` arrays in CUDA ``pinned_host`` memory, which takes no GPU memory.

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

Initial Points
--------------

.. autofunction:: multi_frame_depth_unprojection

.. autofunction:: knn_scale_init

Scene Normalization
-------------------

.. autofunction:: normalize

.. autofunction:: similarity_from_cameras

.. autofunction:: align_principal_axes

.. autofunction:: transform_cameras

.. autofunction:: transform_points
