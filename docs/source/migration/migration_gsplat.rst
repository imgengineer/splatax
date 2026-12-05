从 PyTorch ``gsplat`` 迁移
===========================

``splatax`` 保持与 PyTorch `gsplat <https://github.com/nerfstudio-project/gsplat>`_ (v1.6.0) :cite:p:`ye2025gsplat` 高度一致的高层调用习惯，同时全面采用原生的 JAX、Flax NNX、Orbax 与 Grain 基础设施。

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
     - 传入 ``means2d_grad_carrier`` 以在 JAX 自动微分下无痛提取屏幕空间梯度
   * - ``gsplat.optimizers.SelectiveAdam``
     - :class:`splatax.SelectiveAdam`
     - 可见性门控稀疏 Adam（``Trainer`` 内使用融合 6 张量 Pallas / CuTe 算子）
   * - ``torch.utils.data.DataLoader(num_workers=4)``
     - :meth:`splatax.io_manager.ColmapDataset.to_grain_dataloader`
     - ``grain.samplers.IndexSampler`` + ``grain.DataLoader(worker_count=4)``，可选 ``cache_images=True/"auto"``\ （``pinned_host``）
   * - ``torch.save`` / ``torch.load``
     - :func:`splatax.training.save_checkpoint` / :func:`splatax.training.load_checkpoint`
     - 异步 Orbax 检查点，完整保存优化器与策略状态
   * - ``gsplat.PngCompression``
     - :class:`splatax.PngCompression`
     - 兼容的 PNG 码本压缩与解压

在 JAX 中捕获 ``means2d`` 梯度
------------------------------

与 PyTorch 的 ``tensor.retain_grad()`` 不同，JAX 通过函数式 ``jax.value_and_grad`` 计算梯度。为向致密化策略暴露每个高斯的二维屏幕空间梯度，只需向 :func:`splatax.rasterization` 传入全零 ``means2d_grad_carrier``\ （形状 ``[C, N, 2]``）并对其求导：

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

若直接使用 :class:`splatax.training.Trainer`，上述梯度载体、``donate_argnums`` 零拷贝缓冲区捐赠、四分之一倍频容量分桶与桶内单遍 GPU 致密化均会自动完成。
