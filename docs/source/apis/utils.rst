底层算子与几何工具
==================

以下为支撑 :func:`splatax.rasterization` 与 :func:`splatax.rasterization_2dgs` 的底层可微原语，在 ``@jax.jit`` 下按 ``Pallas Mosaic GPU (sm_90+) → CuTe DSL → 纯 JAX`` 三层独立后端自动调度。

3DGS 底层原语
-------------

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

2DGS 底层原语
-------------

.. autofunction:: fully_fused_projection_2dgs

.. autofunction:: rasterize_to_pixels_2dgs

.. autofunction:: rasterize_to_indices_in_range_2dgs

.. autofunction:: accumulate_2dgs

.. autofunction:: rasterization_2dgs_inria_wrapper

3DGUT / Eval3D、稀疏与激光雷达原语
----------------------------------

.. autofunction:: fully_fused_projection_with_ut

.. autofunction:: rasterize_to_pixels_eval3d

.. autofunction:: build_sparse_tile_layout

.. autofunction:: isect_tiles_sparse

.. autofunction:: rasterize_to_pixels_sparse

.. autofunction:: rasterize_num_contributing_gaussians_sparse

.. autofunction:: rasterize_contributing_gaussian_ids_sparse

.. autofunction:: rasterize_top_contributing_gaussian_ids_sparse

.. autofunction:: isect_tiles_lidar

几何与导出辅助函数
------------------

.. py:module:: splatax.utils

.. autofunction:: normalized_quat_to_rotmat

.. autofunction:: log_transform

.. autofunction:: inverse_log_transform

.. autofunction:: depth_to_points

.. autofunction:: depth_to_normal

.. autofunction:: get_projection_matrix

.. autofunction:: save_ply

.. autofunction:: enable_compilation_cache

包版本与功能标志
----------------

.. currentmodule:: splatax

``__version__`` 为已安装包的版本字符串。``has_*`` 系列函数是为兼容 ``gsplat 1.6.0`` API 而保留的功能可用性标志，均返回 ``True``。

.. autodata:: splatax.version.__version__

.. autofunction:: has_2dgs

.. autofunction:: has_3dgs

.. autofunction:: has_3dgut

.. autofunction:: has_adam

.. autofunction:: has_camera_wrappers

.. autofunction:: has_losses

.. autofunction:: has_reloc

性能剖析与追踪
--------------

:mod:`splatax.profile` 提供计时工具、输入捕获以及 ``splatax-profile`` 命令所使用的回放剖析器。:mod:`splatax.trace` 为剖析工具标记代码区间：:func:`~splatax.trace.trace_range` 与 :func:`~splatax.trace.trace_function` 同时开启 ``jax.named_scope`` 与一个 NVTX 区间，:func:`~splatax.trace.trace_push` 与 :func:`~splatax.trace.trace_pop` 仅开启或关闭一个 NVTX 区间。仅当已安装并启用 ``nvtx`` 包时才会产生 NVTX 区间。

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
