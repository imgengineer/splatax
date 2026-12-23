Fit a Single Image
==================

.. currentmodule:: splatax

``examples/image_fitting.py`` demonstrates the minimal end-to-end differentiable rendering
and optimization loop in ``splatax`` by fitting a set of 3D or 2D Gaussians to a single
2D target image.

Running the Example
-------------------

.. code-block:: bash

   # Fit a synthetic target image using 3DGS
   uv run python examples/image_fitting.py --model_type 3dgs --iterations 1000 --save_imgs

   # Fit with 2DGS surfels
   uv run python examples/image_fitting.py --model_type 2dgs --iterations 1000 --save_imgs

   # Fit a custom image file
   uv run python examples/image_fitting.py \
       --img_path /path/to/image.png --num_points 50000 --iterations 1000

What It Demonstrates
--------------------

* Constructing Gaussian parameters (``means``, ``quats``, ``scales``, ``opacities``,
  ``rgbs``) as JAX arrays.
* Calling :func:`rasterization` (or :func:`rasterization_2dgs`) inside ``@jax.jit`` +
  ``jax.value_and_grad``.
* Optimizing with ``optax.adam`` and saving rendered snapshots / animated GIFs.

Minimal Code Pattern
--------------------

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
