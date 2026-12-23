从 PyTorch ``gsplat`` 迁移
===========================

``splatax`` 是基于 JAX、Flax NNX、Orbax 与 Grain 构建的独立实现，其公开 API 参照 PyTorch `gsplat <https://github.com/nerfstudio-project/gsplat>`_ :cite:p:`ye2025gsplat` 设计，与 ``gsplat 1.6.0`` 兼容。由于两者 API 兼容，迁移时高层调用方式基本保持不变，主要改动在于将 PyTorch 特有的用法替换为对应的 JAX 写法。

核心 API 对照表
---------------

.. list-table::
   :header-rows: 1
   :widths: 35 35 30

   * - PyTorch ``gsplat``
     - JAX ``splatax``
     - 说明
   * - ``gsplat.rasterization(...)``
     - :func:`splatax.rasterization`
     - 签名兼容；在 ``@jax.jit`` / ``jax.value_and_grad`` 内传入 ``packed=False``\ （见 :ref:`jit-contract`）
   * - ``gsplat.rasterization_2dgs(...)``
     - :func:`splatax.rasterization_2dgs`
     - 完整支持 2DGS 面元、法线、中值深度与畸变正则损失
   * - ``torch.nn.ParameterDict``
     - ``GaussianScene.splats`` (``dict[str, nnx.Param]``)
     - 由策略类与 ``Trainer`` 就地更新
   * - ``gsplat.DefaultStrategy`` / ``MCMCStrategy``
     - :class:`splatax.DefaultStrategy` / :class:`splatax.MCMCStrategy`
     - 传入 ``means2d_grad_carrier``，以便在 JAX 自动微分下提取屏幕空间梯度
   * - ``gsplat.optimizers.SelectiveAdam``
     - :class:`splatax.SelectiveAdam`
     - 可见性门控稀疏 Adam（``Trainer`` 内使用融合 6 张量 Pallas / CuTe 核函数）
   * - ``torch.utils.data.DataLoader(num_workers=4)``
     - :meth:`splatax.io_manager.ColmapDataset.to_grain_dataloader`
     - ``grain.samplers.IndexSampler`` + ``grain.DataLoader(worker_count=4)``，可选 ``cache_images=True/"auto"``\ （``pinned_host``）
   * - ``torch.save`` / ``torch.load``
     - :func:`splatax.training.save_checkpoint` / :func:`splatax.training.load_checkpoint`
     - 基于 Orbax 的检查点，完整保存优化器与策略状态
   * - ``gsplat.PngCompression``
     - :class:`splatax.PngCompression`
     - 兼容的 PNG 码本压缩与解压

参数上的差异
------------

- 激光雷达单元用 ``(行, 列)`` 表示，``gsplat`` 中是 ``(列, 行)``。``create_elements()`` 返回的形状是 ``[n_rows, n_columns, 2]``，而不是 ``[n_rows * n_columns, 2]``。
- 稠密的贡献查询函数（如 :func:`splatax.rasterize_num_contributing_gaussians`）把 ``image_width``、``image_height``、``tile_size`` 放在 ``tile_offsets``、``flatten_ids`` 之前。使用关键字参数时，同一调用在两个库中都有效。
- ``distributed=True`` 需要在 ``jax.shard_map`` 或 ``jax.pmap`` 内调用，并用 ``distributed_axis_name`` 传入映射轴的名称。

在 JAX 中捕获 ``means2d`` 梯度
------------------------------

与 PyTorch 的 ``tensor.retain_grad()`` 不同，JAX 通过函数式 ``jax.value_and_grad`` 计算梯度。为向致密化策略暴露每个高斯的二维屏幕空间梯度，仅需向 :func:`splatax.rasterization` 传入全零 ``means2d_grad_carrier``\ （形状 ``[C, N, 2]``）并对其求导：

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

若使用 :class:`splatax.training.Trainer`，上述梯度载体、``donate_argnums`` 零拷贝缓冲区捐赠、四分之一倍频容量分桶与桶内单遍 GPU 聚集致密化均由其自动完成。
