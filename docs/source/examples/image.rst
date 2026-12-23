拟合单张图像
============

.. currentmodule:: splatax

``examples/image_fitting.py`` 展示了 ``splatax`` 最精简的端到端可微渲染与优化循环：通过一组 3D 或 2D 高斯拟合单张二维目标图像。

运行示例
--------

.. code-block:: bash

   # 使用 3DGS 拟合合成目标图像
   uv run python examples/image_fitting.py --model_type 3dgs --iterations 1000 --save_imgs

   # 使用 2DGS 面元拟合
   uv run python examples/image_fitting.py --model_type 2dgs --iterations 1000 --save_imgs

   # 拟合自定义本地图像
   uv run python examples/image_fitting.py \
       --img_path /path/to/image.png --num_points 50000 --iterations 1000

示例要点
--------

* 以 JAX 数组构造高斯参数（``means``、``quats``、``scales``、``opacities``、``rgbs``）。
* 在 ``@jax.jit`` 与 ``jax.value_and_grad`` 中调用 :func:`rasterization` 或 :func:`rasterization_2dgs`。
* 使用 ``optax.adam`` 优化参数，并保存渲染快照或动图。

最小代码模式
------------

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import optax
   from splatax import rasterization

   @jax.jit
   def step(params, opt_state, viewmat, K, gt_image):
       def loss_fn(p):
           renders, _, _ = rasterization(
               means=p["means"],
               quats=p["quats"],
               scales=jnp.exp(p["scales"]),
               opacities=jax.nn.sigmoid(p["opacities"]),
               colors=jax.nn.sigmoid(p["rgbs"]),
               viewmats=viewmat[None],
               Ks=K[None],
               width=gt_image.shape[1],
               height=gt_image.shape[0],
               packed=False,
           )
           return jnp.mean((renders[0] - gt_image) ** 2)

       loss, grads = jax.value_and_grad(loss_fn)(params)
       updates, opt_state = optimizer.update(grads, opt_state, params)
       return optax.apply_updates(params, updates), opt_state, loss
