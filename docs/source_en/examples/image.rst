Fit a Single Image
==================

.. currentmodule:: splatax

``examples/image_fitting.py`` fits random 3D or 2D Gaussians to an image. It is the smallest complete
optimization with ``splatax``.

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

The Core of the Program
-----------------------

:class:`Gaussians` and Optax are all that is needed: gradients, updates and the state of the
optimizer are pytrees of the same structure.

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

If ``overflow`` is true, the image needs a larger ``max_intersections``, see :ref:`jit-contract`.
Without ``jax.jit`` around the step, :func:`render` compiles itself and finds the size.
