致密化策略与优化器
==================

.. py:module:: splatax.strategy

.. py:module:: splatax.optimizers

.. py:module:: splatax.relocation

.. currentmodule:: splatax

在 ``splatax`` 中，高斯的致密化（复制 / 分裂）、剪枝与 MCMC 重定位统一封装在 :class:`Strategy` 对象内，原生适配 **Flax NNX** ``nnx.Param`` 字典与可见性门控优化器 :class:`SelectiveAdam`。

训练循环调用模式
----------------

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from splatax import DefaultStrategy, SelectiveAdam, rasterization
   from splatax.training import create_splats_from_points

   scene = create_splats_from_points(points, colors, sh_degree=3)
   splats = scene.splats  # dict[str, nnx.Param]
   optimizers = {k: SelectiveAdam([p], lr=1e-3, eps=1e-15) for k, p in splats.items()}

   strategy = DefaultStrategy(absgrad=False)
   strategy.check_sanity(splats, optimizers)
   strategy_state = strategy.initialize_state(scene_scale=scene_scale)

   for step in range(30_000):
       # 使用 means2d 梯度载体执行前向与反向计算
       raw_params = {k: v.get_value() for k, v in splats.items()}
       carrier = jnp.zeros((1, scene.num_gaussians(), 2), dtype=jnp.float32)

       def loss_fn(p_dict, c_m2d):
           renders, _, info = rasterization(
               means=p_dict["means"],
               quats=p_dict["quats"],
               scales=jnp.exp(p_dict["scales"]),
               opacities=jax.nn.sigmoid(p_dict["opacities"]),
               colors=(p_dict["sh0"], p_dict["shN"]),
               viewmats=viewmats,
               Ks=Ks,
               width=width,
               height=height,
               sh_degree=3,
               packed=False,
               means2d_grad_carrier=c_m2d,
           )
           return jnp.mean(jnp.abs(renders - target_rgb)), info

       (loss, info), (grads, m2d_grad) = jax.value_and_grad(
           loss_fn, argnums=(0, 1), has_aux=True
       )(raw_params, carrier)
       info["means2d_grad"] = m2d_grad

       strategy.step_pre_backward(splats, optimizers, strategy_state, step, info)
       vis = jnp.any(jnp.all(info["radii"] > 0, axis=-1), axis=0)
       for name, opt in optimizers.items():
           opt.step(visibility=vis, grads=grads[name])
       strategy.step_post_backward(splats, optimizers, strategy_state, step, info, scene=scene)

.. note::

   若追求最高 GPU 训练吞吐（零拷贝 ``donate_argnums`` + 四分之一倍频容量分桶 + 桶内单遍 GPU 聚集致密化 + 融合 6 张量 ``SelectiveAdam``），建议使用 :doc:`training` 中介绍的 :class:`splatax.training.Trainer`。

致密化策略
----------

.. autoclass:: Strategy
   :members:

.. autoclass:: DefaultStrategy
   :members:

.. autoclass:: MCMCStrategy
   :members:

Selective Adam 与 MCMC 重定位
-----------------------------

.. autoclass:: SelectiveAdam
   :members:

.. autoclass:: splatax.optimizers.selective_adam.SelectiveAdamState

.. autofunction:: selective_adam

.. autofunction:: adam

.. autofunction:: compute_relocation

致密化算子
----------

.. py:module:: splatax.strategy.ops

:mod:`splatax.strategy.ops` 包含 :class:`~splatax.DefaultStrategy` 与 :class:`~splatax.MCMCStrategy` 用于新增、删除和修改高斯及其优化器状态与策略状态的算子。

.. autodata:: DEFAULT_MCMC_OPACITY_T

.. autodata:: DEFAULT_MCMC_OPACITY_K

.. autofunction:: duplicate

.. autofunction:: split

.. autofunction:: remove

.. autofunction:: reset_opa

.. autofunction:: refine_default_host_arrays

.. autofunction:: relocate

.. autofunction:: sample_add

.. autofunction:: inject_noise_to_position
