.. _profiling:

性能剖析与微基准测试
====================

.. currentmodule:: splatax

``splatax`` 以高效执行为核心设计目标，并提供若干运行时选项，用于权衡编译耗时、显存占用与吞吐量；除 ``sh_compression`` 的量化压缩模式（``"32b"`` / ``"16b"``）外，这些选项均不改变数值结果：

- ``SPLATAX_BACKEND``：选择执行后端（``auto`` | ``pallas`` | ``cute`` | ``jax``）。**Pallas Mosaic GPU**\ （``splatax.pallas``，Hopper / Blackwell ``sm_90+`` 默认）与 **CuTe DSL**\ （``splatax.kernels``，Hopper 之前 NVIDIA GPU 默认）各自实现完整算子集，``auto`` 模式下按架构严格二选一（不做跨 GPU 逐算子回退）。
- ``packed``：设为 ``True`` 时将投影中间张量压缩为可见的相机-高斯配对，降低大批量多相机场景的显存占用，仅引入少量两遍扫描开销。直接调用 ``rasterization()`` 且位于 ``@jax.jit`` 内时应传入 ``packed=False`` 以保持静态张量形状；在 :class:`splatax.training.Trainer`\ （``use_jit=True``，Pallas 后端）中会自动对 ``nnz`` 容量分桶并复用已编译训练步。
- ``use_bucketing``：在 :class:`splatax.training.Trainer` 中启用四分之一倍频容量分桶与 GPU 端致密化，消除每次致密化导致的 XLA 重编译与峰值显存抖动。
- ``sh_compression``：在 :class:`splatax.scene.GaussianInferenceScene` 中选择未压缩 FP16 SH3（``"none"``）、32 字节 YCoCg（``"32b"``）或 16 字节 YCoCg（``"16b"``），在 Pallas Mosaic GPU 与 CuTe DSL 核函数中均于 GPU 寄存器内完成零解包解码。

以下所有性能数据均在\ **同一空闲 NVIDIA GeForce RTX 5090**\ （32 GB，``sm_120a``）上使用完全相同的 NumPy 随机种子（``7/11/19/23``，``4,172,895`` vs ``4,172,899`` 相交对，5 次预热 + 25 次同步迭代中位数）实测，``splatax`` 侧采集自 commit ``7f8f1ab``\ （``v0.1.1`` 之后的 ``main`` 分支，``Python 3.12``、``jax[cuda13] >= 0.12.1``、``nvidia-cutlass-dsl[cu13] >= 4.9.0``），对比基线为同卡测得的 ``gsplat 1.6.0``\ （commit ``512d366``，PyTorch ``2.15.0+cu132``、``fused-ssim==1.0.0``、``Adam(..., fused=True)``、``packed=False``）。

端到端 ``Trainer`` 训练步（1280×720）
--------------------------------------

完整编译训练步（投影、SH、AccuTile 相交与基数排序、前向 + 反向光栅化、融合 L1+SSIM 损失、融合 6 张量 ``SelectiveAdam`` 及内联 SH 反向、策略统计更新），配置 ``tile_size=16``、``use_bucketing=True``：

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites trainer

.. list-table::
   :header-rows: 1
   :widths: 22 14 19 19 16 10

   * - 模式与场景
     - 步数
     - ``gsplat 1.6.0`` (med)
     - Pallas (min / med)
     - CuTe (med)
     - Pallas 加速比
   * - ``2dgs``\ （100k）
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **2.057 / 2.138 ms** (468/s)
     - ``3.156 ms`` (317/s)
     - **4.01×**
   * - ``2dgs``\ （100k）
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.477 / 1.537 ms** (651/s)
     - ``2.087 ms`` (479/s)
     - **5.57×**
   * - ``3dgs``\ （300k）
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.669 / 1.716 ms** (583/s)
     - ``1.931 ms`` (518/s)
     - **3.09×**
   * - ``3dgs``\ （300k）
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.509 / 1.543 ms** (648/s)
     - ``1.628 ms`` (614/s)
     - **3.45×**
   * - ``3dgut``\ （100k）
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **2.242 / 2.340 ms** (427/s)
     - ``3.723 ms`` (269/s)
     - **3.15×**
   * - ``3dgut``\ （100k）
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.559 / 1.647 ms** (607/s)
     - ``2.323 ms`` (430/s)
     - **4.48×**

.. note::

   在 ``step=6`` (SH0) 下，默认启用的 Adam 偏置校正（``t=7``）会将早期有效学习率缩放约 ``0.16×``，因此 5 步预热期间合成高斯收缩更慢、保留更多瓦片交点。相较 ``v0.1.1``\ （``c9c1c82``），Pallas Mosaic GPU 在 ``2dgs``\ （``step=6`` ``3.029 → 2.138 ms``，``step=3001`` ``1.949 → 1.537 ms``）与 ``3dgut``\ （``step=6`` ``3.405 → 2.340 ms``，``step=3001`` ``2.069 → 1.647 ms``）上获得显著提速，**并在上表全部训练步配置下均快于 CuTe DSL 与 gsplat 1.6.0**。此外，``bilateral_grid`` 与 ``ppisp`` 后处理及辅助训练分支已并入 Pallas 融合核函数与编译训练步。

主要核函数微基准测试
--------------------

300k 高斯 @ 1280×720（417 万瓦片-高斯相交对，``tile_size=16``）中位耗时：

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites kernels

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 15 10 15

   * - 算子与负载
     - ``gsplat 1.6.0``
     - Pallas
     - CuTe
     - vs ``1.6``
     - 说明
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.046 ms``
     - ``0.068 ms``
     - 0.55×
     - 32 行合并 SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - ``0.150 ms``
     - **0.129 ms**
     - ``0.159 ms``
     - **1.16×**
     - 拆分 ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.155 ms**
     - ``0.188 ms``
     - **1.32×**
     - 逐 warp 剔除
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - **0.399 ms**
     - ``0.440 ms``
     - **2.86×**
     - ``8x8`` quad 反向
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.159 ms**
     - ``0.194 ms``
     - **1.35×**
     - 4 通道 RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.411 ms**
     - ``0.467 ms``
     - **3.00×**
     - 4 通道前+反向
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - **0.201 ms**
     - ``0.211 ms``
     - **1.80×**
     - AccuTile + 基数排序
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - **0.114 / 0.114 ms**
     - ``0.124 / 0.122 ms``
     - **2.45×**
     - 核内 ``uint8`` 归一化
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - ``0.202`` / **0.206 ms**
     - **0.201** / ``0.210 ms``
     - **3.26×**
     - 单遍前+反向

零解包压缩推理（FP16 RGBT）
---------------------------

``GaussianInferenceRenderer.render`` 端到端耗时与帧率（25 次同步迭代中位数），覆盖 ``none``\ （FP16 SH3）、``32b``\ （32 B/高斯 YCoCg）与 ``16b``\ （16 B/高斯 YCoCg），并附 ``gsplat 1.6.0`` 的 ``GaussianInferenceRenderer``\ （JIT 编译 ``gsplat_scene_cuda``）与常规 ``rasterization()`` 作为基线：

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites inference

.. list-table::
   :header-rows: 1
   :widths: 22 12 17 17 17 15

   * - 场景与分辨率
     - 后端
     - ``none`` (FP16 SH3)
     - ``32b`` (32 B/GS)
     - ``16b`` (16 B/GS)
     - ``gsp rast()``
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``pallas``
     - ``0.350 ms`` (2,856 FPS)
     - **0.342 ms (2,927 FPS)**
     - **0.333 ms (3,004 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.363 ms`` (2,757 FPS)
     - ``0.351 ms`` (2,846 FPS)
     - ``0.352 ms`` (2,842 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - **0.347 ms (2,883 FPS)**
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.327 ms`` (3,058 FPS)
     - ``0.320 ms`` (3,128 FPS)
     - ``0.330 ms`` (3,026 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.354 ms`` (2,824 FPS)
     - ``0.340 ms`` (2,941 FPS)
     - ``0.334 ms`` (2,992 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.240 ms (4,169 FPS)**
     - **0.239 ms (4,188 FPS)**
     - **0.239 ms (4,188 FPS)**
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.471 ms`` (2,124 FPS)
     - ``0.462 ms`` (2,163 FPS)
     - ``0.464 ms`` (2,156 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.522 ms`` (1,915 FPS)
     - ``0.497 ms`` (2,011 FPS)
     - ``0.504 ms`` (1,986 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.437 ms`` (2,288 FPS)
     - ``0.439 ms`` (2,276 FPS)
     - ``0.439 ms`` (2,278 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.493 ms`` (2,030 FPS)
     - ``0.473 ms`` (2,113 FPS)
     - ``0.470 ms`` (2,128 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.627 ms (1,596 FPS)**
     - ``0.607 ms`` (1,648 FPS)
     - **0.588 ms (1,700 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.641 ms`` (1,560 FPS)
     - **0.606 ms (1,651 FPS)**
     - ``0.615 ms`` (1,627 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - **0.620 ms (1,614 FPS)**
     - ``0.592 ms`` (1,690 FPS)
     - ``0.577 ms`` (1,733 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.628 ms`` (1,592 FPS)
     - ``0.596 ms`` (1,679 FPS)
     - ``0.583 ms`` (1,715 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - ``0.626 ms`` (1,598 FPS)
     - **0.580 ms (1,726 FPS)**
     - **0.557 ms (1,794 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``1.061 ms`` (942 FPS)
     - **0.983 ms (1,017 FPS)**
     - **0.972 ms (1,029 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.104 ms`` (906 FPS)
     - ``1.065 ms`` (939 FPS)
     - ``1.064 ms`` (940 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **1.043 ms (959 FPS)**
     - ``1.001 ms`` (999 FPS)
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``1.013 ms`` (987 FPS)
     - ``1.003 ms`` (997 FPS)
     - ``0.993 ms`` (1,007 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.053 ms`` (949 FPS)
     - ``1.016 ms`` (984 FPS)
     - ``1.039 ms`` (963 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.898 ms (1,114 FPS)**
     - **0.856 ms (1,168 FPS)**
     - **0.843 ms (1,186 FPS)**
     - —

内置性能剖析工具与脚本
----------------------

.. code-block:: bash

   # 内置性能剖析 CLI：重放已捕获的 rasterization() 输入，后端由 SPLATAX_BACKEND 选择；
   # --input 为设置 GSPLAT_INPUT_CAPTURE_RASTERIZATION 后由 rasterization() 写出的 .pkl 文件
   uv run splatax-profile --help
   SPLATAX_BACKEND=pallas uv run splatax-profile --input /path/to/capture.pkl

   # 快速吞吐冒烟测试（约 10 秒）
   uv run python examples/benchmarks/bench_throughput.py --quick

   # 合成场景或 COLMAP 数据集端到端基准测试
   uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
