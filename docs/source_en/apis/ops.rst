Operators
=========

.. py:module:: splatax.ops

:mod:`splatax.ops` has the steps of rendering as separate functions, for pipelines of your own.
Gaussians are projected, listed for each tile, and composited. All functions work on arrays with the
leading dimensions ``(..., C)`` for batches of scenes and their cameras, run on the
:ref:`selected backend <backends>`, and work inside ``jax.jit``, except for the queries whose number
of results depends on the data. This is what :func:`splatax.render` does for ``method="3dgs"``,
without its shortcuts:

.. code-block:: python

   from splatax import Cameras, ops

   cameras = Cameras(viewmats, Ks, width=1280, height=720)
   g = gaussians  # a splatax.Gaussians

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

   The number of (tile, Gaussian) pairs depends on the values. Outside ``jax.jit``,
   :func:`intersect_tiles` counts them, and ``max_intersections`` is not needed. Inside, pairs that
   do not fit are dropped, and ``tiles.overflow`` and ``tiles.required`` tell. See
   :ref:`jit-contract`.

Projection
----------

.. autofunction:: project_3dgs

.. autofunction:: project_3dgut

.. autofunction:: project_2dgs

.. autoclass:: Projection3D

.. autoclass:: Projection2D

.. autofunction:: covariances

.. autofunction:: world_to_camera

.. autofunction:: project_covariances

.. autofunction:: spherical_harmonics

Tiles
-----

.. autofunction:: intersect_tiles

.. autoclass:: TileIntersections

.. autofunction:: intersect_tiles_sparse

.. autoclass:: PixelSubset
   :members: create

.. autoclass:: SparseTileIntersections

Compositing
-----------

.. autofunction:: rasterize_3dgs

.. autofunction:: rasterize_3dgut

.. autoclass:: RasterizedRays

.. autofunction:: rasterize_2dgs

.. autoclass:: RasterizedSurfels

Gaussians Behind a Pixel
------------------------

These functions list the Gaussians that contribute to each pixel, for example to select or segment
them. The first three have a fixed output size.

.. autofunction:: count_contributing

.. autofunction:: contributing_gaussians

.. autofunction:: top_contributing_gaussians

.. autofunction:: contributions_3dgs

.. autofunction:: composite_3dgs

.. autofunction:: contributions_2dgs

.. autofunction:: composite_2dgs

Depth Images
------------

.. autofunction:: depth_to_points

.. autofunction:: depth_to_normals
