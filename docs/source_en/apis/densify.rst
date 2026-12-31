Densification and Optimizers
============================

.. py:module:: splatax.densify

:mod:`splatax.densify` changes the number of Gaussians during training. A strategy is an immutable
set of parameters with functions that take the Gaussians, the state of an Optax optimizer and the
statistics of the last steps, and return new ones. :func:`splatax.train.train_step` calls them. This
page is about training loops of your own.

A Training Loop
---------------

The compiled step computes the gradients, updates the Gaussians, and adds to the statistics.
``refine`` runs between two steps, outside ``jax.jit``, because it changes the shapes. It returns
its arguments unless a refinement is due.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import optax
   from splatax import Gaussians, RenderConfig, render
   from splatax.densify import DefaultStrategy
   from splatax.optim import selective_adam

   strategy = DefaultStrategy()
   optimizer = selective_adam(
       Gaussians(  # one learning rate for each parameter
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

       # The gradient of these zeros is that of the projected means, which the strategy needs.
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

This loop compiles its step again whenever the number of Gaussians changes, and it does not check
whether ``max_intersections`` is large enough (see :ref:`jit-contract`). ``examples/simple_trainer.py``
shows both: it pads the arrays with :func:`pad` to a capacity that many numbers of Gaussians share,
and repeats a step that ran out of memory for the pairs.

Further data for each Gaussian, such as features or labels, can be trained and refined together with
the Gaussians: wherever these functions take :class:`~splatax.Gaussians`, they also take a pytree
that contains them and other arrays with one row per Gaussian. A new Gaussian gets a copy of the row
of the one it comes from. For arrays that are kept elsewhere, ``parents`` has the former index of
each Gaussian.

Strategies
----------

.. autoclass:: DefaultStrategy
   :members:

.. autoclass:: DefaultStats

.. autoclass:: MCMCStrategy
   :members:

.. autoclass:: FastStrategy
   :members:

Operators
---------

The strategies consist of these functions.

.. autofunction:: duplicate

.. autofunction:: split

.. autofunction:: remove

.. autofunction:: reset_opacities

.. autofunction:: relocate

.. autofunction:: sample_add

.. autofunction:: add_noise

.. autofunction:: compute_relocation

Padding
-------

.. autofunction:: bucket_capacity

.. autofunction:: pad

.. autofunction:: unpad

Optimizers
----------

.. py:module:: splatax.optim

Gaussians are pytrees, so every optimizer of `Optax <https://optax.readthedocs.io>`_ works with
them. :func:`selective_adam` leaves the Gaussians that no camera of a step sees as they are.

.. autofunction:: selective_adam

.. autoclass:: SelectiveAdamState
