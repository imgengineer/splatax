.. _profiling:

性能分析与微基准
================

.. currentmodule:: splatax

``splatax`` 以高效执行为核心设计目标，并提供若干运行时选项，在不改变数值结果的前提下灵活权衡编译耗时、显存占用与吞吐量：

- ``SPLATAX_BACKEND``：选择执行后端（``auto`` | ``pallas`` | ``cute`` | ``jax``）。**Pallas Mosaic GPU**\ （``splatax.pallas``，Hopper / Blackwell ``sm_90+`` 默认）与 **CuTe DSL**\ （``splatax.kernels``，Hopper 之前 NVIDIA GPU 默认）各自实现完整算子集，``auto`` 模式下按架构严格二选一（不做跨 GPU 逐算子回退）。
- ``packed``：设为 ``True`` 时将投影中间张量压缩为可见的相机-高斯配对，降低大批量多相机场景的显存占用，仅引入少量两遍扫描开销。在 ``@jax.jit`` 内请传入 ``packed=False`` 以保持静态张量形状。
- ``use_bucketing``：在 :class:`splatax.training.Trainer` 中启用四分之一倍频容量分桶与片上 GPU 致密化，消除每次致密化导致的 XLA 重编译与峰值显存抖动。
- ``sh_compression``：在 :class:`splatax.scene.GaussianInferenceScene` 中选择未压缩 FP16 SH3（``"none"``）、32 字节 YCoCg（``"32b"``）或 16 字节 YCoCg（``"16b"``），在 Pallas Mosaic GPU 与 CuTe DSL 算子中均直接于 GPU 寄存器内零解包解码。

以下所有性能数据均在空闲 **NVIDIA GeForce RTX 5090**\ （32 GB，``sm_120a``）上于提交 ``21cc8b2`` 实测（``Python 3.12``、``jax[cuda13] >= 0.12.1``、``nvidia-cutlass-dsl[cu13] >= 4.9.0``、``SH degree=3``）。

端到端 ``Trainer`` 训练步（1280×720）
--------------------------------------

完整编译训练步（投影、SH、AccuTile 相交与基数排序、前向 + 反向光栅化、融合 L1+SSIM 损失、融合 6 张量 ``SelectiveAdam`` 及内联 SH 反向、策略统计更新），配置 ``tile_size=16``、``use_bucketing=True``：

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites trainer

.. list-table::
   :header-rows: 1
   :widths: 28 16 20 20 16

   * - 模式与场景
     - 步数
     - Pallas Mosaic GPU (min / med)
     - CuTe DSL (min / med)
     - 吞吐量 (Pallas / CuTe)
   * - ``2dgs``\ （100k 高斯）
     - ``step=6`` (SH0)
     - ``2.001 / 2.169 ms``
     - ``1.802 / 1.962 ms``
     - 461 / **510** step/s
   * - ``2dgs``\ （100k 高斯）
     - ``step=3001`` (SH3)
     - ``2.079 / 2.145 ms``
     - ``1.859 / 2.030 ms``
     - 466 / **493** step/s
   * - ``3dgs``\ （300k 高斯）
     - ``step=6`` (SH0)
     - ``1.506 / 1.576 ms``
     - ``1.453 / 1.493 ms``
     - 634 / **670** step/s
   * - ``3dgs``\ （300k 高斯）
     - ``step=3001`` (SH3)
     - ``1.651 / 1.692 ms``
     - ``1.574 / 1.615 ms``
     - 591 / **619** step/s
   * - ``3dgut / Eval3D``\ （100k 高斯）
     - ``step=6`` (SH0)
     - ``2.086 / 2.260 ms``
     - ``2.091 / 2.288 ms``
     - **442** / 437 step/s
   * - ``3dgut / Eval3D``\ （100k 高斯）
     - ``step=3001`` (SH3)
     - ``2.156 / 2.346 ms``
     - ``2.172 / 2.306 ms``
     - 426 / **434** step/s

核心算子微基准
--------------

300k 高斯 @ 1280×720（417 万瓦片-高斯相交对，``tile_size=16``）中位耗时：

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites kernels

.. list-table::
   :header-rows: 1
   :widths: 36 18 18 28

   * - 算子与负载
     - Pallas Mosaic GPU
     - CuTe DSL
     - 说明
   * - ``SH3`` (300k) · fwd / fwd+bwd
     - **0.069 / 0.146 ms**
     - ``0.069 / 0.157 ms``
     - 32 行合并 SMEM，拆分 ``(sh0, shN)``
   * - ``3DGS Rasterizer`` (300k @ 720p, c=3) · fwd / fwd+bwd
     - **0.172** / ``0.455 ms``
     - ``0.187`` / **0.436 ms**
     - 417 万相交对，逐 warp 剔除 + ``8x8`` 反向
   * - ``3DGS Rasterizer`` (300k @ 720p, c=4) · fwd / fwd+bwd
     - **0.172 / 0.460 ms**
     - ``0.195 / 0.463 ms``
     - 4 通道 RGBA / RGB+D 路径
   * - ``isect_tiles`` (300k @ 720p, 4.17M pairs) · med
     - ``0.265 ms``
     - **0.200 ms**
     - AccuTile 椭圆剔除 + 基数排序
   * - ``Fused L1+SSIM`` (720p, f32 / u8) · med
     - ``0.115 / 0.116 ms``
     - **0.113 / 0.111 ms**
     - 流式 SMEM，核内 ``uint8`` 归一化
   * - ``Fused L1+SSIM`` (1080p, f32 / u8) · med
     - ``0.204 / 0.204 ms``
     - **0.197 / 0.195 ms**
     - 单遍前向 + 解析反向

零解包压缩推理（FP16 RGBT）
---------------------------

``GaussianInferenceRenderer.render`` 端到端耗时与帧率（25 次迭代中位数），覆盖 ``none``\ （FP16 SH3）、``32b``\ （32 B/高斯 YCoCg）与 ``16b``\ （16 B/高斯 YCoCg）：

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites inference

.. list-table::
   :header-rows: 1
   :widths: 28 12 20 20 20

   * - 场景与分辨率
     - 后端
     - ``none`` (FP16 SH3)
     - ``32b`` (32 B/GS)
     - ``16b`` (16 B/GS)
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``pallas``
     - ``0.405 ms`` (2,472 FPS)
     - ``0.394 ms`` (2,537 FPS)
     - ``0.391 ms`` (2,556 FPS)
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.370 ms`` (2,701 FPS)
     - ``0.351 ms`` (2,849 FPS)
     - **0.350 ms (2,857 FPS)**
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.590 ms`` (1,695 FPS)
     - ``0.581 ms`` (1,722 FPS)
     - ``0.579 ms`` (1,727 FPS)
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.516 ms`` (1,937 FPS)
     - ``0.506 ms`` (1,975 FPS)
     - **0.497 ms (2,012 FPS)**
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - ``0.851 ms`` (1,175 FPS)
     - ``0.816 ms`` (1,225 FPS)
     - ``0.806 ms`` (1,241 FPS)
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.658 ms`` (1,519 FPS)
     - ``0.603 ms`` (1,657 FPS)
     - **0.591 ms (1,692 FPS)**
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.840 ms`` (1,191 FPS)
     - ``0.794 ms`` (1,259 FPS)
     - ``0.782 ms`` (1,279 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.622 ms`` (1,608 FPS)
     - ``0.592 ms`` (1,690 FPS)
     - **0.578 ms (1,731 FPS)**
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``1.311 ms`` (763 FPS)
     - ``1.281 ms`` (781 FPS)
     - ``1.279 ms`` (782 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.048 ms`` (954 FPS)
     - ``1.017 ms`` (983 FPS)
     - **0.997 ms (1,003 FPS)**

内置分析工具与脚本
------------------

.. code-block:: bash

   # 内置算子与训练步性能分析 CLI
   uv run splatax-profile --help
   uv run splatax-profile --backend pallas

   # 快速吞吐冒烟测试（约 10 秒）
   uv run python examples/benchmarks/bench_throughput.py --quick

   # 合成场景或 COLMAP 数据集端到端基准
   uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
