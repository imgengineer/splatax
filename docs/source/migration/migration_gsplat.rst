从 PyTorch ``gsplat`` 迁移
==========================

.. currentmodule:: splatax

``splatax`` 独立实现了 `gsplat <https://github.com/nerfstudio-project/gsplat>`_ :cite:p:`ye2025gsplat` 中的方法。它覆盖 ``gsplat 1.6.0`` 的功能，API 则遵循 JAX 与 Flax 的习惯：使用作用于不可变 pytree 的函数，而不是就地修改的张量。

对应关系
--------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - ``gsplat``
     - ``splatax``
   * - ``rasterization(means, quats, scales, ...)``
     - ``render(gaussians, cameras, config)``，见 :func:`render`
   * - ``rasterization_2dgs(...)``
     - ``RenderConfig(method="2dgs")``
   * - ``with_ut=True, with_eval3d=True``
     - ``RenderConfig(method="3dgut")``
   * - ``render_mode="RGB+ED"``, ``"RGB+D"``
     - ``depth="expected"``, ``depth="accumulated"``
   * - ``packed=True``
     - 不需要：这里投影全部高斯更快，也更省显存。
   * - ``distributed=True``
     - 在 ``jax.shard_map`` 中使用 ``RenderConfig(axis_name=...)``
   * - 含 ``means``、``scales`` 等的 ``torch.nn.ParameterDict``
     - :class:`Gaussians`，激活函数相同。``log_scales`` 与 ``logit_opacities`` 的名称表明其中的值尚未激活。
   * - ``DefaultStrategy``, ``MCMCStrategy``
     - :class:`splatax.densify.DefaultStrategy`, :class:`splatax.densify.MCMCStrategy`
   * - ``SelectiveAdam``、每个参数一个 ``torch.optim.Adam``
     - :func:`splatax.optim.selective_adam`，或任意 Optax 优化器
   * - ``examples/simple_trainer.py``
     - ``splatax-train``、:mod:`splatax.train`，或便于修改的 ``examples/simple_trainer.py``
   * - ``GaussianInferenceScene``, ``GaussianInferenceRenderer``
     - :func:`splatax.inference.pack`, :func:`splatax.inference.render`
   * - ``PngCompression``, ``export_splats``
     - :func:`splatax.io.save_png`, :func:`splatax.io.save`
   * - ``fully_fused_projection``, ``isect_tiles``, ``rasterize_to_pixels``
     - :func:`splatax.ops.project_3dgs`, :func:`splatax.ops.intersect_tiles`,
       :func:`splatax.ops.rasterize_3dgs`

不同之处
--------

**投影中心的梯度。** 致密化需要投影中心的梯度。PyTorch 用 ``info["means2d"].retain_grad()`` 保留它；在 JAX 中，给投影中心加上一组零，再对这组零求导：

.. code-block:: python

   def loss_fn(gaussians, means2d_perturbation):
       out = render(gaussians, cameras, config, means2d_perturbation=means2d_perturbation)
       return jnp.mean(jnp.abs(out.rgb - images))

   zeros = jnp.zeros((num_cameras, num_gaussians, 2))
   grads, means2d_grad = jax.grad(loss_fn, argnums=(0, 1))(gaussians, zeros)

**改变高斯数量。** ``refine`` 返回新的高斯、优化器状态与统计量。每遇到新的形状，JAX 就要重新编译函数，因此 :mod:`splatax.train` 把数组填充到固定的容量，容量以 2 的幂的四分之一为步长增长。其他训练循环可以用 :func:`splatax.densify.pad` 做同样的事。

**高斯覆盖的瓦片数。** 在 ``jax.jit`` 之内，必须事先给出其总数的上限，见 :ref:`jit-contract`；在 ``jax.jit`` 之外，:func:`render` 会自行确定。

**随机种子与结果。** 随机数来自显式的 JAX key。训练达到的画质与 ``gsplat`` 相同（:doc:`../tests/eval`），但得到的高斯并不相同。

**激光雷达。** 测量单元用 ``(row, column)``\ （行，列）表示，角度用 ``(azimuth, elevation)``\ （方位角，俯仰角）表示。
