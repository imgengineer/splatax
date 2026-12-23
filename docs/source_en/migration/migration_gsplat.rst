Migrate from PyTorch ``gsplat``
===============================

``splatax`` is an independent implementation built on JAX, Flax NNX, Orbax, and Grain.
Its public API is modeled on PyTorch `gsplat <https://github.com/nerfstudio-project/gsplat>`_
:cite:p:`ye2025gsplat` and is compatible with ``gsplat 1.6.0``. Because the two libraries
are API-compatible, high-level call patterns remain largely unchanged during migration; the
main changes consist of replacing PyTorch-specific idioms with their JAX counterparts.

API Mapping at a Glance
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 35 35 30

   * - PyTorch ``gsplat``
     - JAX ``splatax``
     - Notes
   * - ``gsplat.rasterization(...)``
     - :func:`splatax.rasterization`
     - Compatible signature; pass ``packed=False`` inside ``@jax.jit`` /
       ``jax.value_and_grad`` (see :ref:`jit-contract`)
   * - ``gsplat.rasterization_2dgs(...)``
     - :func:`splatax.rasterization_2dgs`
     - Full 2DGS surfels, normals, median depth, distortion loss
   * - ``torch.nn.ParameterDict``
     - ``GaussianScene.splats`` (``dict[str, nnx.Param]``)
     - Updated in-place by strategies & ``Trainer``
   * - ``gsplat.DefaultStrategy`` / ``MCMCStrategy``
     - :class:`splatax.DefaultStrategy` / :class:`splatax.MCMCStrategy`
     - Pass ``means2d_grad_carrier`` to capture screen-space gradients under JAX autodiff
   * - ``gsplat.optimizers.SelectiveAdam``
     - :class:`splatax.SelectiveAdam`
     - Visibility-gated sparse Adam (fused 6-tensor Pallas / CuTe kernel in ``Trainer``)
   * - ``torch.utils.data.DataLoader(num_workers=4)``
     - :meth:`splatax.io_manager.ColmapDataset.to_grain_dataloader`
     - ``grain.samplers.IndexSampler`` + ``grain.DataLoader(worker_count=4)`` with optional ``cache_images=True/"auto"`` (``pinned_host``)
   * - ``torch.save`` / ``torch.load``
     - :func:`splatax.training.save_checkpoint` / :func:`splatax.training.load_checkpoint`
     - Orbax checkpoints with full optimizer and strategy state
   * - ``gsplat.PngCompression``
     - :class:`splatax.PngCompression`
     - Compatible PNG codebook compression & decompression

Arguments That Differ
---------------------

- LiDAR elements are ``(row, column)`` pairs; in ``gsplat`` they are ``(column, row)`` pairs.
  ``create_elements()`` returns them with shape ``[n_rows, n_columns, 2]`` instead of
  ``[n_rows * n_columns, 2]``.
- The dense contributor queries, such as
  :func:`splatax.rasterize_num_contributing_gaussians`, take ``image_width``,
  ``image_height`` and ``tile_size`` before ``tile_offsets`` and ``flatten_ids``. With keyword
  arguments, the same call works in both libraries.
- ``distributed=True`` needs a call inside ``jax.shard_map`` or ``jax.pmap``. Pass the name of
  the mapped axis as ``distributed_axis_name``.

Capturing ``means2d`` Gradients in JAX
--------------------------------------

Unlike PyTorch's ``tensor.retain_grad()``, JAX computes gradients functionally via
``jax.value_and_grad``. To expose per-Gaussian 2D screen-space gradients for
densification strategies, pass a zero-initialized ``means2d_grad_carrier`` (shape
``[C, N, 2]``) to :func:`splatax.rasterization` and differentiate with respect to it:

.. code-block:: python

   carrier = jnp.zeros((C, N, 2), dtype=jnp.float32)

   def loss_fn(params, c_m2d):
       renders, _, info = rasterization(
           ...,
           means2d_grad_carrier=c_m2d,
       )
       return compute_loss(renders, target), info

   (loss, info), (param_grads, means2d_grad) = jax.value_and_grad(
       loss_fn, argnums=(0, 1), has_aux=True
   )(params, carrier)
   info["means2d_grad"] = means2d_grad

When :class:`splatax.training.Trainer` is used, the gradient carrier, ``donate_argnums``
zero-copy buffer donation, quarter-octave capacity bucketing, and in-bucket single-pass GPU
gather densification are all handled automatically.
