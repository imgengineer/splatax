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

*splatax* 是一个基于 **JAX**、**Flax NNX**、**Pallas Mosaic GPU** 与 **NVIDIA CUTLASS CuTe DSL** 构建的开源可微高斯光栅化库，原生支持 **3DGS**、**2DGS**、**3DGUT / Eval3D**、**动态 4DGS** 与 **旋转式激光雷达（Spinning LiDAR）**。

*splatax* 实现了 *3D Gaussian Splatting for Real-Time Radiance Field Rendering* :cite:p:`kerbl3Dgaussians` 提出的方法，是一套基于 XLA / JAX 与 CUDA 13 的独立实现；其公开 API 参照 *gsplat* :cite:p:`ye2025gsplat` 设计，与 ``gsplat 1.6.0`` 兼容。主要特性如下：

* **三层独立后端调度**\ （``@jax.jit``）：按 GPU 架构自动选择单一完整后端，不进行跨 GPU 后端的逐算子回退——**Pallas Mosaic GPU**\ （``splatax.pallas``，Hopper / Blackwell ``sm_90+`` 完整算子集）→ **CuTe DSL**\ （``splatax.kernels``，Hopper 之前 NVIDIA GPU 完整算子集）→ **纯 JAX**\ （``splatax._impl``，CPU 与 ``float64`` 参考实现）。运行时可通过环境变量 ``SPLATAX_BACKEND=auto|pallas|cute|jax`` 显式指定。

* **显存与训练效率**：在同一台 NVIDIA RTX 5090（Mip-NeRF 360，7 场景 30k 步、无损 PNG）上，``splatax v0.1.8``\ （Pallas 后端，默认热编译缓存）相对 ``gsplat 1.6.0``\ （启用 ``fused-ssim`` 与 fused Adam）的 **总体加速比为 5.58×**\ （全部 70 组纯训练耗时 **1.34 h vs 7.49 h**；63 组不含 ``2dgs_reg`` 为 **1.19 h vs 6.52 h** / **5.48×**），默认 3DGS 达到 **29.21 dB PSNR / 0.878 SSIM**、耗时 **1m02s**\ （**6.40×**）、峰值显存 **3.07 GB**\ （较 ``gsplat 1.6.0`` 的 4.61 GB 降低 **33.3%**，较 Inria 3DGS 的 8.95 GB 降低 **65.7%**），2DGS 无正则化与带正则化分别为 **1m03s**\ （**7.05×**）与 **1m19s**\ （**6.35×**，**28.14 dB**），``mcmc (3M)`` 达到 **29.97 dB / 0.894 SSIM**。完整的 140 组同一 GPU 对比见 :doc:`tests/eval`。

* **零解包压缩推理（2,000–2,168 FPS 真实场景均值）**：``GaussianInferenceScene`` 与 ``GaussianInferenceRenderer`` 在 Pallas Mosaic GPU 与 CuTe DSL 上均可在 GPU 寄存器内解码 FP16 / ``32b`` / ``16b`` YCoCg SH3 比特流；在 RTX 5090 上 Mip-NeRF 360 全部 7 个真实场景 30k 检查点上，``v0.1.7`` 的 Pallas 全部 6 组推理配置均值达 **2,000–2,168 FPS**\ （单场景 ``bonsai`` 最高达 **2,925 FPS**，较 CuTe 加速 **1.23×–1.42×**）。详见 :doc:`tests/eval`、:doc:`examples/large_scale` 与 :doc:`tests/profile`。

* **模态与传感器覆盖**：支持 **3DGS** :cite:p:`kerbl3Dgaussians`、**2DGS** 面元 :cite:p:`huang20242dgs`、**AbsGS** :cite:p:`ye2024absgs`、**Mip-Splatting** 抗锯齿 :cite:p:`yu2024mipsplatting`、**3DGS-MCMC** :cite:p:`kheradmand2024mcmc`、**3DGUT / Eval3D** 畸变与卷帘快门相机 :cite:p:`wu20253dgut`、**旋转式激光雷达**、**动态 4DGS** 以及多卡 ``distributed=True`` 分布式渲染。

安装
----

*splatax* 需要 **Python >= 3.12**。在配置 CUDA 13 的 Linux 环境中，使用 `uv <https://docs.astral.sh/uv/>`_ 会自动安装 ``jax[cuda13]>=0.12.1,<0.12.2``、``flax>=0.12.12``、``grain>=0.2.19`` 与 ``orbax-checkpoint>=0.12.12``。CUDA 13 需要 580 或更新版本的 NVIDIA 驱动；GPU 测试与评测均在 RTX 5090 上进行。

CuTe DSL 后端是可选的，由 ``cute`` 附加依赖安装 ``nvidia-cutlass-dsl[cu13]>=4.9.0``\ （NVIDIA 专有许可）。早于 ``sm_90`` 的 GPU 以及 ``SPLATAX_BACKEND=cute`` 需要它。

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
   pip install -e ".[ncore]"  # 包含 NVIDIA NCore v4 支持

.. note::

   **无 GPU 的 Linux 环境**：macOS 会自动解析 CPU 版 ``jax``；无 NVIDIA GPU 的 Linux 机器可跳过 CUDA 依赖，并在运行时通过 ``JAX_PLATFORMS=cpu`` 强制使用 CPU：

   .. code-block:: bash

      pip install chex flax grain "jax>=0.12.1,<0.12.2" optax orbax-checkpoint pillow plyfile scipy viser
      pip install --no-deps -e .

   **JAX 版本**：暂不支持 JAX 0.12.2。目前最新的 ``flax 0.12.12`` 在 JAX 0.12.2 下无法导入。

快速上手
--------

在 ``@jax.jit`` 中调用可微光栅化
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import jax
   from splatax import rasterization, rasterization_2dgs

   @jax.jit
   def render_3dgs(means, quats, scales, opacities, colors, viewmats, Ks):
       return rasterization(
           means=means,          # [N, 3]
           quats=quats,          # [N, 4] wxyz
           scales=scales,        # [N, 3]
           opacities=opacities,  # [N]
           colors=colors,        # [N, 3]、[N, K, 3] 或 (sh0, shN)
           viewmats=viewmats,    # [C, 4, 4] world-to-camera
           Ks=Ks,                # [C, 3, 3]
           width=1280,
           height=720,
           sh_degree=3,
           packed=False,
           render_mode="RGB+ED",
       )

   # 2DGS 面元渲染可调用 `rasterization_2dgs(...)`；
   # 3DGUT 畸变 / 卷帘快门相机可传入 `with_ut=True, with_eval3d=True`。

使用 ``Trainer`` 进行零拷贝端到端训练
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from splatax.training import TrainConfig, Trainer, create_splats_from_points

   scene = create_splats_from_points(points, colors, sh_degree=3)
   config = TrainConfig(
       mode="3dgs",
       strategy="default",
       sh_degree=3,
       max_steps=30_000,
       means_lr_final=1.6e-6,  # 位置学习率指数衰减到该值
       use_bucketing=True,
       cache_images=False,  # 默认使用 4 进程 Grain DataLoader 流式加载
       num_workers=4,
   )
   trainer = Trainer(scene, config=config)
   metrics = trainer.train_step(step=0, viewmats=viewmats, Ks=Ks, target_rgb=target_rgb)

命令行入口
^^^^^^^^^^

安装 ``splatax`` 后即提供三个内置 CLI 命令：

* ``splatax-train`` —— 端到端 COLMAP 训练器（支持 3DGS / 2DGS / 3DGUT、Default / MCMC、Orbax 检查点、PLY 导出、Grain 4 进程数据流）。
* ``splatax-view`` —— 基于 Viser 的交互式实时可视化工具，用于浏览 3DGS ``.ply`` 模型（提供 RGB、期望深度（Expected Depth）与 Alpha 三种显示模式）；``3dgs``、``2dgs``、``3dgut`` 及压缩 ``inference`` 模式由 ``examples/simple_viewer.py`` 提供。
* ``splatax-profile`` —— 光栅化性能剖析工具：回放已捕获的 ``rasterization()`` / ``rasterization_2dgs()`` 输入并报告平均延迟（默认包含反向传播）。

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
   :caption: 数据与架构约定

   conventions/data_conventions

.. toctree::
   :maxdepth: 1
   :caption: Python API 参考

   apis/rasterization
   apis/strategy
   apis/training
   apis/compression
   apis/contrib
   apis/utils
   apis/sensors
   apis/geometry

.. toctree::
   :maxdepth: 1
   :caption: 评测与基准测试

   tests/eval
   tests/profile
   tests/tests

.. toctree::
   :maxdepth: 1
   :caption: 迁移指南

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
