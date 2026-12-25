Migrate from ``diff-gaussian-rasterization``
============================================

.. currentmodule:: splatax

Models trained with the `original 3DGS code <https://github.com/graphdeco-inria/gaussian-splatting>`_
and its rasterizer
`diff-gaussian-rasterization <https://github.com/graphdeco-inria/diff-gaussian-rasterization>`_ load
directly:

.. code-block:: python

   from splatax import Cameras, RenderConfig, io, render

   gaussians = io.load_ply("output/garden/point_cloud/iteration_30000/point_cloud.ply")

``GaussianRasterizationSettings`` corresponds to :class:`Cameras`. The matrices of the original code
are transposed, and it gives the focal lengths by the fields of view:

.. code-block:: python

   import jax.numpy as jnp

   viewmat = settings.viewmatrix.T  # world_view_transform of the original code
   fx = settings.image_width / (2 * settings.tanfovx)
   fy = settings.image_height / (2 * settings.tanfovy)
   K = jnp.array([[fx, 0, settings.image_width / 2], [0, fy, settings.image_height / 2], [0, 0, 1]])

   cameras = Cameras(viewmat[None], K[None], settings.image_width, settings.image_height)
   out = render(gaussians, cameras, RenderConfig(sh_degree=settings.sh_degree), background=settings.bg)
   image = out.rgb[0]  # (H, W, 3) instead of (3, H, W)

What the original rasterizer returns besides the image is in ``out.info`` with
``RenderConfig(info=True)``: ``out.info.radii`` are the radii in pixels, and a Gaussian is visible if
its radii are positive. The gradient of ``viewspace_points`` is that of ``means2d_perturbation``, see
:doc:`migration_gsplat`.

On the Mip-NeRF 360 benchmark, the mean peak GPU memory of ``splatax v0.1.7`` with default settings is
**3.07 GB**, **65.7% lower** than that of Inria 3DGS (8.95 GB), see :doc:`../tests/eval`.
