Densification & Optimizers
==========================

.. py:module:: splatax.strategy

.. py:module:: splatax.optimizers

.. py:module:: splatax.relocation

.. currentmodule:: splatax

In ``splatax``, Gaussian densification, pruning, and MCMC relocation are encapsulated in
:class:`Strategy` objects wired for **Flax NNX** ``nnx.Param`` dictionaries and
visibility-gated :class:`SelectiveAdam`.

Training Loop Pattern
---------------------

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
       # Forward + backward with means2d gradient carrier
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

   For maximum throughput on GPU (zero-copy ``donate_argnums`` + quarter-octave capacity
   bucketing + in-bucket single-pass GPU gather densification + fused 6-tensor
   ``SelectiveAdam``), prefer :class:`splatax.training.Trainer` documented in
   :doc:`training`.

Strategies
----------

.. autoclass:: Strategy
   :members:

.. autoclass:: DefaultStrategy
   :members:

.. autoclass:: MCMCStrategy
   :members:

Selective Adam & MCMC Relocation
--------------------------------

.. autoclass:: SelectiveAdam
   :members:

.. autoclass:: splatax.optimizers.selective_adam.SelectiveAdamState

.. autofunction:: selective_adam

.. autofunction:: adam

.. autofunction:: compute_relocation

Densification Operators
-----------------------

.. py:module:: splatax.strategy.ops

:mod:`splatax.strategy.ops` contains the operators that :class:`~splatax.DefaultStrategy` and
:class:`~splatax.MCMCStrategy` use to add, remove, and modify Gaussians together with their
optimizer and strategy states.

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
