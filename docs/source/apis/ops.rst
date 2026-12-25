算子
====

.. py:module:: splatax.ops

:mod:`splatax.ops` 以独立函数的形式提供渲染的各个步骤，便于搭建自己的流程：先投影高斯，再列出每个瓦片中的高斯，最后合成。所有函数都接受前导维度为 ``(..., C)`` 的数组，即一批场景及其相机；它们在\ :ref:`选定的后端 <backends>`\ 上运行，除了结果数量取决于数据的查询之外，都可以在 ``jax.jit`` 中使用。下面就是 :func:`splatax.render` 在 ``method="3dgs"`` 时所做的事，只是没有用到其中的优化：

.. code-block:: python

   from splatax import Cameras, ops

   cameras = Cameras(viewmats, Ks, width=1280, height=720)
   g = gaussians  # 一个 splatax.Gaussians

   projected = ops.project_3dgs(g.means, g.quats, g.scales, cameras)
   colors = ops.spherical_harmonics((g.sh0, g.shN), g.means, cameras, rgb=True)
   opacities = jnp.broadcast_to(g.opacities, projected.depths.shape)

   tiles = ops.intersect_tiles(
       projected.means2d,
       projected.radii,
       projected.depths,
       cameras.width,
       cameras.height,
       max_intersections=1 << 22,
   )
   rgb, alpha = ops.rasterize_3dgs(projected.means2d, projected.conics, colors, opacities, tiles)

.. important::

   （瓦片，高斯）相交对的数量取决于具体数值。在 ``jax.jit`` 之外，:func:`intersect_tiles` 会先计数，无需给出 ``max_intersections``。在 ``jax.jit`` 之内，放不下的相交对会被丢弃，由 ``tiles.overflow`` 和 ``tiles.required`` 报告。见 :ref:`jit-contract`。

投影
----

.. autofunction:: project_3dgs

.. autofunction:: project_3dgut

.. autofunction:: project_2dgs

.. autoclass:: Projection3D

.. autoclass:: Projection2D

.. autofunction:: covariances

.. autofunction:: world_to_camera

.. autofunction:: project_covariances

.. autofunction:: spherical_harmonics

瓦片
----

.. autofunction:: intersect_tiles

.. autoclass:: TileIntersections

.. autofunction:: intersect_tiles_sparse

.. autoclass:: PixelSubset
   :members: create

.. autoclass:: SparseTileIntersections

合成
----

.. autofunction:: rasterize_3dgs

.. autofunction:: rasterize_3dgut

.. autoclass:: RasterizedRays

.. autofunction:: rasterize_2dgs

.. autoclass:: RasterizedSurfels

像素背后的高斯
--------------

这些函数列出对每个像素有贡献的高斯，可用于选取或分割。前三个函数的输出大小固定。

.. autofunction:: count_contributing

.. autofunction:: contributing_gaussians

.. autofunction:: top_contributing_gaussians

.. autofunction:: contributions_3dgs

.. autofunction:: composite_3dgs

.. autofunction:: contributions_2dgs

.. autofunction:: composite_2dgs

深度图
------

.. autofunction:: depth_to_points

.. autofunction:: depth_to_normals
