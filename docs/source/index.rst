splatax
=======

.. image:: assets/splatax-logo.svg
   :class: only-light
   :width: 380
   :align: center
   :alt: splatax

.. image:: assets/splatax-logo-dark.svg
   :class: only-dark
   :width: 380
   :align: center
   :alt: splatax

概述
----

*splatax* 在 **JAX** 中渲染和训练高斯。高斯与相机是不可变的 pytree，渲染是纯函数，训练步把一个状态变成下一个状态，因此 ``jax.jit``、``jax.grad`` 与 Optax 的用法和其他 JAX 程序完全相同：

.. code-block:: python

   out = splatax.render(gaussians, cameras, RenderConfig(sh_degree=3))
   state, metrics = train.train_step(state, train.Batch(cameras, images))

支持 **3DGS**、**2DGS**、可用于畸变与卷帘快门相机的 **3DGUT**、**动态 4DGS** 与 **旋转式激光雷达（Spinning LiDAR）**。*splatax* 是 *3D Gaussian Splatting for Real-Time Radiance Field Rendering* :cite:p:`kerbl3Dgaussians` 所提方法的独立实现。它最初移植自 *gsplat* :cite:p:`ye2025gsplat`，从 v0.2.0 起 API 改为遵循 JAX 与 Flax 的惯例，旧名称的替代写法见 :doc:`migration/migration_v02`。主要特性如下：

* **每代 GPU 使用专门的核函数**：Hopper 与 Blackwell（``sm_90+``）使用 **Pallas Mosaic GPU** 核函数，更早的 NVIDIA GPU 使用 **CuTe DSL** 核函数，CPU 与 ``float64`` 使用纯 JAX 实现。两个 GPU 后端都包含全部算子，见 :ref:`backends`。

* **显存与训练效率**：在同一台 NVIDIA RTX 5090（Mip-NeRF 360，7 场景 30k 步、无损 PNG）上，``splatax v0.2.1``\ （Pallas 后端，默认热编译缓存）相对 ``gsplat 1.6.0``\ （启用 ``fused-ssim`` 与 fused Adam）的 **总体加速比为 10.20×**\ （全部 70 组纯训练耗时 **0.73 h vs 7.49 h**；63 组不含 ``2dgs_reg`` 为 **0.65 h vs 6.52 h** / **10.00×**），默认 3DGS 达到 **29.09 dB PSNR / 0.877 SSIM**、耗时 **0m32s**\ （**12.60×**）、峰值显存 **1.77 GB**\ （较 ``gsplat 1.6.0`` 的 4.61 GB 降低 **61.7%**，较 Inria 3DGS 的 8.95 GB 降低 **80.3%**），2DGS 无正则化与带正则化分别为 **0m35s**\ （**12.83×**）与 **0m42s**\ （**11.81×**，**28.13 dB**），``mcmc (3M)`` 达到 **29.96 dB / 0.894 SSIM**。完整的 140 组同一 GPU 对比见 :doc:`tests/eval`。

* **压缩推理（2,000–2,168 FPS，7 场景均值）**：:func:`splatax.inference.render` 在 GPU 寄存器中解码 ``float16`` 高斯，球谐系数可以压缩为 32 或 16 字节。在 RTX 5090 上，用 Mip-NeRF 360 全部 7 个真实场景的 30k 检查点测试，``v0.1.7`` 的 Pallas 后端在 6 种配置下均超过 **2,000 FPS**\ （均值 **2,000–2,168 FPS**；``bonsai`` 最高 **2,925 FPS**；比 CuTe 快 **1.23×–1.42×**）。详见 :doc:`tests/eval`、:doc:`examples/large_scale` 与 :doc:`tests/profile`。

* **方法与传感器**：**3DGS** :cite:p:`kerbl3Dgaussians`、**2DGS** 面元 :cite:p:`huang20242dgs`、**AbsGS** :cite:p:`ye2024absgs`、**Mip-Splatting** 抗锯齿 :cite:p:`yu2024mipsplatting`、**3DGS-MCMC** :cite:p:`kheradmand2024mcmc`、可用于畸变与卷帘快门相机的 **3DGUT** :cite:p:`wu20253dgut`、**旋转式激光雷达**、**动态 4DGS**，以及在 ``jax.shard_map`` 中用多块 GPU 渲染。

安装
----

*splatax* 需要 **Python >= 3.12**。在配置 CUDA 13 的 Linux 环境中，使用 `uv <https://docs.astral.sh/uv/>`_ 会自动安装 ``jax[cuda13]>=0.12.2,<0.12.3``、``grain>=0.2.19`` 与 ``orbax-checkpoint>=0.12.12`` 等核心依赖，默认安装无需 ``flax`` 或 ``git``。CUDA 13 需要 580 或更新版本的 NVIDIA 驱动；GPU 测试与评测均在 RTX 5090 上进行。

CuTe DSL 后端是可选的，由 ``cute`` 附加依赖安装 ``nvidia-cutlass-dsl[cu13]>=4.9.0``\ （NVIDIA 专有许可）。早于 ``sm_90`` 的 GPU 以及 ``SPLATAX_BACKEND=cute`` 需要它。:mod:`splatax.nn` 中的 Flax NNX 模块也是可选的，由 ``nn`` 附加依赖安装 ``flax``\ （纯 JAX 函数与 :mod:`splatax.train` 均不依赖 ``flax``）。

安装命令如下：

.. code-block:: bash

   git clone https://github.com/imgengineer/splatax.git
   cd splatax

   # 默认安装（CUDA 13 + Pallas Mosaic GPU）
   uv sync

   # 可选：附加 CuTe DSL 后端
   uv sync --extra cute

   # 可选：附加 CuTe DSL 后端、NVIDIA NCore v4 数据集支持与开发工具
   uv sync --extra cute --extra ncore --group dev

也可使用 ``pip`` 以可编辑模式安装：

.. code-block:: bash

   pip install -e .           # 默认安装（CUDA 13 + Pallas Mosaic GPU）
   pip install -e ".[cute]"   # 包含 CuTe DSL 后端
   pip install -e ".[nn]"     # 包含可选的 Flax NNX 模块
   pip install -e ".[ncore]"  # 包含 NVIDIA NCore v4 支持

.. note::

   **无 GPU 的 Linux 环境**：macOS 会自动解析 CPU 版 ``jax``；无 NVIDIA GPU 的 Linux 机器可跳过 CUDA 依赖，并在运行时通过 ``JAX_PLATFORMS=cpu`` 强制使用 CPU：

   .. code-block:: bash

      pip install chex grain "jax>=0.12.2,<0.12.3" optax orbax-checkpoint pillow plyfile scipy viser
      pip install --no-deps -e .

   **可选 flax 提示**：由于 PyPI 上的 ``flax 0.12.12`` 在 JAX 0.12.2 下尚无法导入，仓库在 ``[tool.uv.sources]`` 中暂将可选/开发用的 ``flax`` 指向已修复的上游提交（使用 ``uv sync --extra nn`` 时自动解析，需要 ``git``）；核心安装无需 ``flax`` 或 ``git``。

快速上手
--------

渲染
^^^^

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from splatax import Cameras, Gaussians, RenderConfig, render

   gaussians = Gaussians.from_points(points, rgb, sh_degree=3)  # (N, 3) 与 [0, 1] 内的 (N, 3)
   cameras = Cameras(viewmats, Ks, width=1280, height=720)  # (C, 4, 4) 世界到相机，(C, 3, 3)

   out = render(gaussians, cameras, RenderConfig(depth="expected"))
   out.rgb, out.alpha, out.depth  # (C, 720, 1280, 3)、(C, 720, 1280, 1)、(C, 720, 1280, 1)

   # 梯度的结构与高斯相同
   grads = jax.grad(lambda g: jnp.mean(jnp.abs(render(g, cameras).rgb - images)))(gaussians)

``RenderConfig(method="2dgs")`` 渲染面元，``method="3dgut"`` 渲染畸变相机、卷帘快门与激光雷达。在 ``jax.jit`` 中使用的方法见 :doc:`apis/rendering`。

训练
^^^^

.. code-block:: python

   from splatax import io, train

   config = train.TrainConfig(sh_degree=3, max_steps=30_000, means_lr_final=1.6e-6)
   state = train.create_state(gaussians, config, scene_scale=scene_scale)
   for cameras, images in batches:
       state, metrics = train.train_step(state, train.Batch(cameras, images))
   io.save("splats.ply", state.gaussians)

训练步把渲染、损失、梯度和优化器放在一个编译好的程序中，并在两步之间对高斯做致密化。详细说明见 :doc:`apis/training`；用 Optax 自己编写训练循环见 :doc:`apis/densify`；命令 ``splatax-train`` 直接用 COLMAP 场景训练（:doc:`examples/colmap`）。

目录
----

.. toctree::
   :maxdepth: 1
   :caption: 使用示例

   examples/colmap
   examples/image
   examples/large_scale
   examples/ncore
   examples/dynamic_surgical

.. toctree::
   :maxdepth: 1
   :caption: 约定

   conventions/data_conventions

.. toctree::
   :maxdepth: 1
   :caption: Python API 参考

   apis/rendering
   apis/inference
   apis/ops
   apis/training
   apis/densify
   apis/losses
   apis/nn
   apis/data
   apis/io
   apis/sensors
   apis/geometry
   apis/tools

.. toctree::
   :maxdepth: 1
   :caption: 评测与基准测试

   tests/eval
   tests/profile
   tests/tests

.. toctree::
   :maxdepth: 1
   :caption: 迁移指南

   migration/migration_v02
   migration/migration_gsplat
   migration/migration_inria

.. toctree::
   :maxdepth: 1
   :caption: 开发与贡献

   developer

参考文献
--------

.. bibliography::
   :style: unsrt
