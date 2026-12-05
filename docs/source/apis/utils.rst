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

.. currentmodule:: splatax.utils

.. autofunction:: normalized_quat_to_rotmat

.. autofunction:: depth_to_points

.. autofunction:: depth_to_normal

.. autofunction:: get_projection_matrix

.. autofunction:: save_ply
