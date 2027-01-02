神经网络模块
============

.. py:module:: splatax.nn

:mod:`splatax.nn` 提供与高斯一起训练的可选 `Flax NNX <https://flax.readthedocs.io>`_ 模块（需安装附加依赖 ``splatax[nn]``）。:func:`correct_poses`、:func:`apply_bilateral_grid` 与 :func:`apply_ppisp` 等纯 JAX 函数对普通数组执行相同的运算，不依赖 ``flax``，适合把所有参数放在一个 pytree 中的训练循环。

与高斯一起训练网络
------------------

网络是 NNX 模块，而 :class:`~splatax.Gaussians` 仍是普通的 pytree，因为细化会改变高斯的数量。训练步把两者都作为参数：``nnx.Optimizer`` 就地更新网络，Optax 优化器返回新的高斯：

.. code-block:: python

   import jax.numpy as jnp
   import optax
   from flax import nnx
   from splatax import RenderConfig, render

   rngs = nnx.Rngs(0)
   network = nnx.Sequential(nnx.Linear(4, 64, rngs=rngs), nnx.relu, nnx.Linear(64, 3, rngs=rngs))
   network_optimizer = nnx.Optimizer(network, optax.adam(1e-3), wrt=nnx.Param)
   optimizer = optax.adam(1e-3)
   opt_state = optimizer.init(gaussians)
   config = RenderConfig(max_intersections=1 << 22)

   @nnx.jit
   def train_step(network, network_optimizer, gaussians, opt_state, time, cameras, images):
       def loss_fn(network, gaussians):
           times = jnp.full((gaussians.num_gaussians, 1), time)
           offsets = network(jnp.concatenate([gaussians.means, times], axis=-1))
           out = render(gaussians.replace(means=gaussians.means + offsets), cameras, config)
           return jnp.mean(jnp.abs(out.rgb - images))

       loss, (network_grads, grads) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(
           network, gaussians
       )
       network_optimizer.update(network, network_grads)
       updates, opt_state = optimizer.update(grads, opt_state, gaussians)
       return optax.apply_updates(gaussians, updates), opt_state, loss

高斯和 ``opt_state`` 可以直接交给 :mod:`splatax.densify` 的函数，与没有网络时相同。:doc:`densify` 介绍这种循环的其余部分。

校正位姿与颜色
--------------

照片的位姿并不精确，曝光也各不相同。这些模块为每个视图学习一个校正量。:class:`splatax.train.TrainConfig` 用 ``pose_opt`` 和 ``post_processing`` 启用它们。在自己写的训练循环中，渲染之前校正位姿，渲染之后校正颜色：

.. code-block:: python

   from splatax.nn import PPISP, PoseCorrection

   poses = PoseCorrection(num_views=200)
   ppisp = PPISP(num_cameras=1, num_views=200)

   out = render(gaussians, poses(cameras, view_ids))
   rgb = ppisp(out.rgb, view_ids, camera_ids)
   regularization = 1e-6 * poses.regularization_loss() + ppisp.regularization_loss()

.. autoclass:: PoseCorrection
   :members:

.. autofunction:: correct_poses

.. autofunction:: rotation_6d_to_matrix

.. autoclass:: BilateralGrid
   :members:

.. autofunction:: apply_bilateral_grid

.. autoclass:: PPISP
   :members:

.. autoclass:: PPISPConfig
   :members:

.. autofunction:: apply_ppisp

.. autofunction:: ppisp_regularization_loss

动态场景
--------

场给出一个点在某一时刻的特征，网络再把特征变成该处高斯的运动：

.. code-block:: python

   from splatax.nn import DeformNetwork, HexPlaneField

   rngs = nnx.Rngs(0)
   field = HexPlaneField(bounds=2.0, rngs=rngs)
   network = DeformNetwork(field.out_features, rngs=rngs)

   moved = network(gaussians, field(gaussians.means, t=0.5))
   out = render(moved, cameras)

:doc:`../examples/dynamic_surgical` 把两者与形变场景的高斯一起训练。

.. autoclass:: HexPlaneField
   :members:

.. autoclass:: DeformNetwork
   :members:
