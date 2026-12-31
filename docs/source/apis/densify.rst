致密化与优化器
==============

.. py:module:: splatax.densify

:mod:`splatax.densify` 在训练过程中增删高斯。策略是一组不可变的参数，它的函数接收高斯、Optax 优化器的状态和最近若干步的统计量，并返回新的一份。:func:`splatax.train.train_step` 会调用它们。本页说明如何编写自己的训练循环。

训练循环
--------

编译好的训练步负责计算梯度、更新高斯并累加统计量。``refine`` 会改变数组形状，因此在两个训练步之间、``jax.jit`` 之外执行；未到致密化的步数时，它原样返回参数。

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import optax
   from splatax import Gaussians, RenderConfig, render
   from splatax.densify import DefaultStrategy
   from splatax.optim import selective_adam

   strategy = DefaultStrategy()
   optimizer = selective_adam(
       Gaussians(  # 每个参数一个学习率
           means=optax.exponential_decay(1.6e-4 * scene_scale, 30_000, 0.01),
           quats=1e-3,
           log_scales=5e-3,
           logit_opacities=5e-2,
           sh0=2.5e-3,
           shN=1.25e-4,
       )
   )
   config = RenderConfig(info=True, max_intersections=1 << 22)

   @jax.jit
   def train_step(gaussians, opt_state, stats, cameras, images):
       def loss_fn(gaussians, means2d_perturbation):
           out = render(gaussians, cameras, config, means2d_perturbation=means2d_perturbation)
           return jnp.mean(jnp.abs(out.rgb - images)), out

       # 对这些零求得的梯度就是投影均值的梯度，策略需要它
       zeros = jnp.zeros((cameras.num_cameras, gaussians.num_gaussians, 2))
       (loss, out), (grads, means2d_grad) = jax.value_and_grad(
           loss_fn, argnums=(0, 1), has_aux=True
       )(gaussians, zeros)

       radii = out.info.radii
       visible = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
       updates, opt_state = optimizer.update(grads, opt_state, visibility=visible)
       gaussians = optax.apply_updates(gaussians, updates)
       stats = strategy.accumulate(
           stats, means2d_grad, radii, width=cameras.width, height=cameras.height
       )
       return gaussians, opt_state, stats, loss

   opt_state, stats = optimizer.init(gaussians), strategy.init(gaussians)
   for step, (cameras, images) in enumerate(batches):
       gaussians, opt_state, stats, loss = train_step(gaussians, opt_state, stats, cameras, images)
       gaussians, opt_state, stats, parents = strategy.refine(
           step, gaussians, opt_state, stats, jax.random.fold_in(key, step), scene_scale=scene_scale
       )

每当高斯数量变化，这个循环就要重新编译训练步，而且它不检查 ``max_intersections`` 是否足够（见 :ref:`jit-contract`）。``examples/simple_trainer.py`` 演示了这两点的做法：用 :func:`pad` 把数组填充到若干高斯数量共用的容量，并重做相交对显存不足的训练步。

每个高斯的其他数据（例如特征或标签）可以和高斯一起训练、一起增删：凡是接收 :class:`~splatax.Gaussians` 的地方，这些函数也接收包含它和其他数组的 pytree，每个数组中每个高斯占一行。新的高斯会得到其来源高斯那一行的副本。对于存放在别处的数组，``parents`` 给出每个高斯原来的下标。

策略
----

.. autoclass:: DefaultStrategy
   :members:

.. autoclass:: DefaultStats

.. autoclass:: MCMCStrategy
   :members:

.. autoclass:: FastStrategy
   :members:

算子
----

策略由下列函数组成。

.. autofunction:: duplicate

.. autofunction:: split

.. autofunction:: remove

.. autofunction:: reset_opacities

.. autofunction:: relocate

.. autofunction:: sample_add

.. autofunction:: add_noise

.. autofunction:: compute_relocation

填充
----

.. autofunction:: bucket_capacity

.. autofunction:: pad

.. autofunction:: unpad

优化器
------

.. py:module:: splatax.optim

高斯是 pytree，因此 `Optax <https://optax.readthedocs.io>`_ 的所有优化器都能直接使用。:func:`selective_adam` 不改动本步中没有任何相机看到的高斯。

.. autofunction:: selective_adam

.. autoclass:: SelectiveAdamState
