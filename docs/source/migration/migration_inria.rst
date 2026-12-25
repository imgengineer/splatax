从 ``diff-gaussian-rasterization`` 迁移
=======================================

.. currentmodule:: splatax

用 `3DGS 原始代码 <https://github.com/graphdeco-inria/gaussian-splatting>`_ 及其光栅化器 `diff-gaussian-rasterization <https://github.com/graphdeco-inria/diff-gaussian-rasterization>`_ 训练的模型可以直接读取：

.. code-block:: python

   from splatax import Cameras, RenderConfig, io, render

   gaussians = io.load_ply("output/garden/point_cloud/iteration_30000/point_cloud.ply")

``GaussianRasterizationSettings`` 对应 :class:`Cameras`。原始代码中的矩阵是转置的，焦距则由视场角给出：

.. code-block:: python

   import jax.numpy as jnp

   viewmat = settings.viewmatrix.T  # 原始代码中的 world_view_transform
   fx = settings.image_width / (2 * settings.tanfovx)
   fy = settings.image_height / (2 * settings.tanfovy)
   K = jnp.array([[fx, 0, settings.image_width / 2], [0, fy, settings.image_height / 2], [0, 0, 1]])

   cameras = Cameras(viewmat[None], K[None], settings.image_width, settings.image_height)
   out = render(gaussians, cameras, RenderConfig(sh_degree=settings.sh_degree), background=settings.bg)
   image = out.rgb[0]  # (H, W, 3)，而不是 (3, H, W)

原始光栅化器除图像之外返回的内容，在使用 ``RenderConfig(info=True)`` 时位于 ``out.info``：``out.info.radii`` 是以像素为单位的半径，半径为正的高斯即为可见。``viewspace_points`` 的梯度就是 ``means2d_perturbation`` 的梯度，见 :doc:`migration_gsplat`。

在 Mip-NeRF 360 基准上，``splatax v0.1.7`` 默认设置的平均显存峰值为 **3.07 GB**，比 Inria 3DGS（8.95 GB）\ **低 65.7%**，见 :doc:`../tests/eval`。
