拟合单张图像
============

.. currentmodule:: splatax

``examples/image_fitting.py`` 用随机的三维或二维高斯拟合一张图像，是使用 ``splatax`` 的最小完整优化程序。

运行示例
--------

.. code-block:: bash

   # 用 3DGS 拟合合成的目标图像
   uv run python examples/image_fitting.py --model_type 3dgs --iterations 1000 --save_imgs

   # 用 2DGS 面元拟合
   uv run python examples/image_fitting.py --model_type 2dgs --iterations 1000 --save_imgs

   # 拟合自己的图像文件
   uv run python examples/image_fitting.py \
       --img_path /path/to/image.png --num_points 50000 --iterations 1000

程序的核心
----------

只需要 :class:`Gaussians` 和 Optax：梯度、更新量和优化器状态都是结构相同的 pytree。

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import optax
   from splatax import Cameras, RenderConfig, render

   optimizer = optax.adam(1e-2)
   config = RenderConfig(max_intersections=1 << 20)

   @jax.jit
   def step(gaussians, opt_state, cameras, image):
       def loss_fn(gaussians):
           out = render(gaussians, cameras, config)
           return jnp.mean((out.rgb[0] - image) ** 2), out.overflow

       (loss, overflow), grads = jax.value_and_grad(loss_fn, has_aux=True)(gaussians)
       updates, opt_state = optimizer.update(grads, opt_state)
       return optax.apply_updates(gaussians, updates), opt_state, loss, overflow

   cameras = Cameras(viewmat[None], K[None], image.shape[1], image.shape[0])
   opt_state = optimizer.init(gaussians)
   for _ in range(1000):
       gaussians, opt_state, loss, overflow = step(gaussians, opt_state, cameras, image)

如果 ``overflow`` 为真，说明这张图像需要更大的 ``max_intersections``，见 :ref:`jit-contract`。不用 ``jax.jit`` 包住训练步时，:func:`render` 会自行编译并确定大小。
