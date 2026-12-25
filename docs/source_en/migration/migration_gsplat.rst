Migrate from PyTorch ``gsplat``
===============================

.. currentmodule:: splatax

``splatax`` is an independent implementation of the methods in
`gsplat <https://github.com/nerfstudio-project/gsplat>`_ :cite:p:`ye2025gsplat`. It covers the
features of ``gsplat 1.6.0`` with an API that follows JAX and Flax: functions of immutable pytrees
instead of tensors that are changed in place.

What Corresponds to What
------------------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - ``gsplat``
     - ``splatax``
   * - ``rasterization(means, quats, scales, ...)``
     - ``render(gaussians, cameras, config)``, see :func:`render`
   * - ``rasterization_2dgs(...)``
     - ``RenderConfig(method="2dgs")``
   * - ``with_ut=True, with_eval3d=True``
     - ``RenderConfig(method="3dgut")``
   * - ``render_mode="RGB+ED"``, ``"RGB+D"``
     - ``depth="expected"``, ``depth="accumulated"``
   * - ``packed=True``
     - Not needed: projecting all Gaussians is faster here and takes less memory.
   * - ``distributed=True``
     - ``RenderConfig(axis_name=...)`` inside ``jax.shard_map``
   * - ``torch.nn.ParameterDict`` with ``means``, ``scales``, …
     - :class:`Gaussians`, with the same activations. ``log_scales`` and ``logit_opacities`` tell
       that the values are not activated yet.
   * - ``DefaultStrategy``, ``MCMCStrategy``
     - :class:`splatax.densify.DefaultStrategy`, :class:`splatax.densify.MCMCStrategy`
   * - ``SelectiveAdam``, ``torch.optim.Adam`` per parameter
     - :func:`splatax.optim.selective_adam`, or any Optax optimizer
   * - ``examples/simple_trainer.py``
     - ``splatax-train``, :mod:`splatax.train`, or ``examples/simple_trainer.py`` for a loop to
       change
   * - ``GaussianInferenceScene``, ``GaussianInferenceRenderer``
     - :func:`splatax.inference.pack`, :func:`splatax.inference.render`
   * - ``PngCompression``, ``export_splats``
     - :func:`splatax.io.save_png`, :func:`splatax.io.save`
   * - ``fully_fused_projection``, ``isect_tiles``, ``rasterize_to_pixels``
     - :func:`splatax.ops.project_3dgs`, :func:`splatax.ops.intersect_tiles`,
       :func:`splatax.ops.rasterize_3dgs`

What Works Differently
----------------------

**Gradients of the projected centers.** Densification needs the gradient of the projected centers.
PyTorch keeps it with ``info["means2d"].retain_grad()``. In JAX, add zeros to the projected centers
and differentiate with respect to these:

.. code-block:: python

   def loss_fn(gaussians, means2d_perturbation):
       out = render(gaussians, cameras, config, means2d_perturbation=means2d_perturbation)
       return jnp.mean(jnp.abs(out.rgb - images))

   zeros = jnp.zeros((num_cameras, num_gaussians, 2))
   grads, means2d_grad = jax.grad(loss_fn, argnums=(0, 1))(gaussians, zeros)

**Changing the number of Gaussians.** ``refine`` returns new Gaussians, optimizer state and
statistics. JAX compiles a function again for each new shape, so :mod:`splatax.train` pads the arrays
to a capacity that grows in steps of a quarter of a power of two. :func:`splatax.densify.pad` does the
same for other loops.

**The number of tiles that a Gaussian covers.** Its sum has to be bounded inside ``jax.jit``, see
:ref:`jit-contract`. Outside, :func:`render` finds it out itself.

**Seeds and results.** Random numbers come from explicit JAX keys. Trainings reach the same quality
as those of ``gsplat`` (:doc:`../tests/eval`), but not the same Gaussians.

**LiDARs.** Elements are ``(row, column)`` pairs and angles ``(azimuth, elevation)`` pairs.
