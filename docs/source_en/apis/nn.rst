Neural Modules
==============

.. py:module:: splatax.nn

:mod:`splatax.nn` provides optional `Flax NNX <https://flax.readthedocs.io>`_ modules (via the
``splatax[nn]`` extra) trained together with Gaussians. Pure-JAX functions such as
:func:`correct_poses`, :func:`apply_bilateral_grid`, and :func:`apply_ppisp` perform the same
operations on plain arrays without requiring ``flax``, for training loops that keep all parameters
in a pytree.

Training a Network with Gaussians
---------------------------------

A network is an NNX module, but :class:`~splatax.Gaussians` stay a plain pytree, because the
refinements change their number. A step takes both as arguments. ``nnx.Optimizer`` updates the
network in place, and an Optax optimizer returns the new Gaussians:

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

The Gaussians and ``opt_state`` go through the functions of :mod:`splatax.densify` as in a loop
without a network. :doc:`densify` describes the rest of such a loop.

Corrections of Poses and Colors
-------------------------------

The poses of photos are not exact, and their exposure differs. These modules learn a correction for
each view. :class:`splatax.train.TrainConfig` enables them with ``pose_opt`` and
``post_processing``. In other training loops, the poses are corrected before the rendering, and the
colors after it:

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

Dynamic Scenes
--------------

A field gives the features of a point at a time, and a network turns them into a motion of the
Gaussian at this point:

.. code-block:: python

   from splatax.nn import DeformNetwork, HexPlaneField

   rngs = nnx.Rngs(0)
   field = HexPlaneField(bounds=2.0, rngs=rngs)
   network = DeformNetwork(field.out_features, rngs=rngs)

   moved = network(gaussians, field(gaussians.means, t=0.5))
   out = render(moved, cameras)

:doc:`../examples/dynamic_surgical` trains both together with the Gaussians of a deforming scene.

.. autoclass:: HexPlaneField
   :members:

.. autoclass:: DeformNetwork
   :members:
