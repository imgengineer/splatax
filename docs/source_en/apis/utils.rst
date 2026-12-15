Low-Level Operators & Utils
===========================

Below are the low-level differentiable primitives underlying :func:`splatax.rasterization`
and :func:`splatax.rasterization_2dgs`, dispatching across standalone
``Pallas Mosaic GPU (sm_90+) → CuTe DSL → Pure JAX`` backends under ``@jax.jit``.

3DGS Primitives
---------------

.. currentmodule:: splatax

.. autofunction:: spherical_harmonics

.. autofunction:: spherical_harmonics_l0

.. autofunction:: spherical_harmonics_l1_plus

.. autofunction:: quat_scale_to_covar_preci

.. autofunction:: proj

.. autofunction:: fully_fused_projection

.. autofunction:: isect_tiles

.. autofunction:: isect_offset_encode

.. autofunction:: world_to_cam

.. autofunction:: rasterize_to_pixels

.. autofunction:: rasterize_num_contributing_gaussians

.. autofunction:: rasterize_contributing_gaussian_ids

.. autofunction:: rasterize_top_contributing_gaussian_ids

.. autofunction:: rasterize_to_indices_in_range

.. autofunction:: accumulate

.. autofunction:: rasterization_inria_wrapper

2DGS Primitives
---------------

.. autofunction:: fully_fused_projection_2dgs

.. autofunction:: rasterize_to_pixels_2dgs

.. autofunction:: rasterize_to_indices_in_range_2dgs

.. autofunction:: accumulate_2dgs

.. autofunction:: rasterization_2dgs_inria_wrapper

3DGUT / Eval3D, Sparse & LiDAR Primitives
-----------------------------------------

.. autofunction:: fully_fused_projection_with_ut

.. autofunction:: rasterize_to_pixels_eval3d

.. autofunction:: build_sparse_tile_layout

.. autofunction:: isect_tiles_sparse

.. autofunction:: rasterize_to_pixels_sparse

.. autofunction:: rasterize_num_contributing_gaussians_sparse

.. autofunction:: rasterize_contributing_gaussian_ids_sparse

.. autofunction:: rasterize_top_contributing_gaussian_ids_sparse

.. autofunction:: isect_tiles_lidar

Geometry & Utility Helpers
--------------------------

.. py:module:: splatax.utils

.. autofunction:: normalized_quat_to_rotmat

.. autofunction:: log_transform

.. autofunction:: inverse_log_transform

.. autofunction:: depth_to_points

.. autofunction:: depth_to_normal

.. autofunction:: get_projection_matrix

.. autofunction:: save_ply

.. autofunction:: enable_compilation_cache

Package Version & Feature Flags
-------------------------------

.. currentmodule:: splatax

``__version__`` holds the version string of the installed package. The ``has_*`` functions are
feature availability flags kept for compatibility with the ``gsplat 1.6.0`` API; each returns
``True``.

.. autodata:: splatax.version.__version__

.. autofunction:: has_2dgs

.. autofunction:: has_3dgs

.. autofunction:: has_3dgut

.. autofunction:: has_adam

.. autofunction:: has_camera_wrappers

.. autofunction:: has_losses

.. autofunction:: has_reloc

Profiling & Tracing
-------------------

:mod:`splatax.profile` provides timing helpers, input capture, and the replay profiler behind the
``splatax-profile`` command. :mod:`splatax.trace` marks code regions for profilers:
:func:`~splatax.trace.trace_range` and :func:`~splatax.trace.trace_function` open a
``jax.named_scope`` together with an NVTX range, while :func:`~splatax.trace.trace_push` and
:func:`~splatax.trace.trace_pop` only open and close an NVTX range. NVTX ranges are emitted only
when the ``nvtx`` package is installed and enabled.

.. py:module:: splatax.profile

.. autoclass:: ProfileWorkload

.. autoclass:: timeit

.. autodata:: profiler

.. autofunction:: capture_inputs

.. autofunction:: main

.. py:module:: splatax.trace

.. autofunction:: trace_push

.. autofunction:: trace_pop

.. autofunction:: trace_range

.. autofunction:: trace_function
