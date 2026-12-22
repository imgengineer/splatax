.. _profiling:

性能剖析与微基准测试
====================

.. currentmodule:: splatax

``splatax`` 以高效执行为核心设计目标，并提供若干运行时选项，用于权衡编译耗时、显存占用与吞吐量；除 ``sh_compression`` 的量化压缩模式（``"32b"`` / ``"16b"``）外，这些选项均不改变数值结果：

- ``SPLATAX_BACKEND``：选择执行后端（``auto`` | ``pallas`` | ``cute`` | ``jax``）。**Pallas Mosaic GPU**\ （``splatax.pallas``，Hopper / Blackwell ``sm_90+`` 默认）与 **CuTe DSL**\ （``splatax.kernels``，Hopper 之前 NVIDIA GPU 默认）各自实现完整算子集，``auto`` 模式下按架构严格二选一（不做跨 GPU 逐算子回退）。
- ``packed``：设为 ``True`` 时将投影中间张量压缩为可见的相机-高斯配对，降低大批量多相机场景的显存占用，仅引入少量两遍扫描开销。直接调用 ``rasterization()`` 且位于 ``@jax.jit`` 内时应传入 ``packed=False`` 以保持静态张量形状；在 :class:`splatax.training.Trainer`\ （``use_jit=True``，Pallas 后端）中会自动对 ``nnz`` 容量分桶并复用已编译训练步。
- ``use_bucketing``：在 :class:`splatax.training.Trainer` 中启用四分之一倍频容量分桶与 GPU 端致密化，消除每次致密化导致的 XLA 重编译与峰值显存抖动。
- ``sh_compression``：在 :class:`splatax.scene.GaussianInferenceScene` 中选择未压缩 FP16 SH3（``"none"``）、32 字节 YCoCg（``"32b"``）或 16 字节 YCoCg（``"16b"``），在 Pallas Mosaic GPU 与 CuTe DSL 核函数中均于 GPU 寄存器内完成零解包解码。

以下所有性能数据均在\ **同一空闲 NVIDIA GeForce RTX 5090**\ （32 GB，``sm_120a``）上使用完全相同的 NumPy 随机种子（``7/11/19/23``，``4,172,895`` 相交对，5 次预热 + 25 次同步迭代中位数）实测，对比双方为 ``splatax v0.1.3``\ （``Python 3.12``、``jax[cuda13] >= 0.12.1``、``nvidia-cutlass-dsl[cu13] >= 4.9.0``）与同卡测得的 ``gsplat 1.6.0``\ （PyTorch ``2.15.0+cu132``、``fused-ssim==1.0.0``、``Adam(..., fused=True)``、``packed=False``）。

性能回归检查
------------

在同一块空闲 GPU 上，用相同版本的基准脚本和 JAX 分别运行两版代码。第一条命令保存基线，第二条命令比较结果。

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --quick --warmup 5 --iters 50 --output-json before.json
   uv run python examples/benchmarks/bench_throughput.py --quick --warmup 5 --iters 50 --baseline before.json --output-json after.json

预热后再次追踪 JAX 程序会导致测试失败。脚本分别测量固定视角和交替视角。
任一工作负载的中位延迟或整个进程的 JAX 分配器峰值显存超过基线 5% 时，脚本返回非零退出码。
可用 ``--max-regression-pct`` 修改阈值。设备未提供显存统计时只比较延迟。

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
     - Pallas v0.1.3 (min / med)
     - CuTe v0.1.3 (med)
     - Pallas 加速比
   * - ``2dgs``\ （100k）
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **2.040 / 2.111 ms** (474/s)
     - ``3.120 ms`` (321/s)
     - **4.06×**
   * - ``2dgs``\ （100k）
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.594 / 1.669 ms** (599/s)
     - ``2.073 ms`` (482/s)
     - **5.13×**
   * - ``3dgs``\ （300k）
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.641 / 1.708 ms** (585/s)
     - ``1.943 ms`` (515/s)
     - **3.10×**
   * - ``3dgs``\ （300k）
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.374 / 1.407 ms** (711/s)
     - ``1.593 ms`` (628/s)
     - **3.79×**
   * - ``3dgut``\ （100k）
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **2.175 / 2.255 ms** (443/s)
     - ``3.748 ms`` (267/s)
     - **3.26×**
   * - ``3dgut``\ （100k）
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.622 / 1.679 ms** (596/s)
     - ``2.278 ms`` (439/s)
     - **4.39×**

.. note::

   在 ``step=6`` (SH0) 下，默认启用的 Adam 偏置校正（``t=7``）会将早期有效学习率缩放约 ``0.16×``，因此 5 步预热期间合成高斯收缩更慢、保留更多瓦片交点。相较 ``v0.1.2``，Pallas Mosaic GPU 在 ``3dgs`` ``step=3001``\ （``1.461 → 1.407 ms``）、``2dgs`` ``step=6``\ （``2.156 → 2.111 ms``）与 ``3dgut`` ``step=6``\ （``2.375 → 2.255 ms``）上继续提速；``2dgs`` ``step=3001`` 在 100k 均匀合成场景上因精确并集/子瓦片裁剪与 Split-K 调度开销测得 ``1.669 ms``\ （``v0.1.2`` 为 ``1.539 ms``），仍达 ``gsplat 1.6.0`` 的 **5.13×**，且在真实 Mip-NeRF 360 评测上 ``2dgs_noreg`` 由 ``162.3 s`` 降至 ``131.4 s``（详见 :doc:`eval`）。Pallas 在全部 6 项训练步配置上均快于 CuTe DSL 与 ``gsplat 1.6.0``。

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
     - Pallas v0.1.3
     - CuTe v0.1.3
     - vs ``1.6``
     - 说明
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.040 ms``
     - ``0.066 ms``
     - 0.63×
     - 32 行合并 SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - ``0.150 ms``
     - **0.124 ms**
     - ``0.153 ms``
     - **1.21×**
     - 拆分 ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.134 ms**
     - ``0.182 ms``
     - **1.52×**
     - 逐 warp + 2-edge 剔除
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - **0.378 ms**
     - ``0.429 ms``
     - **3.02×**
     - ``8x8`` quad 反向
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.135 ms**
     - ``0.185 ms``
     - **1.60×**
     - 4 通道 RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.405 ms**
     - ``0.455 ms``
     - **3.04×**
     - 4 通道前+反向
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - ``0.200 ms``
     - **0.194 ms**
     - **1.80×**
     - AccuTile + 基数排序
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - **0.110 / 0.110 ms**
     - ``0.118 / 0.112 ms``
     - **2.53×**
     - 核内 ``uint8`` 归一化
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - **0.197 / 0.200 ms**
     - ``0.214 / 0.203 ms``
     - **3.34×**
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
     - **0.342 ms (2,926 FPS)**
     - **0.329 ms (3,036 FPS)**
     - **0.329 ms (3,039 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.366 ms`` (2,731 FPS)
     - ``0.352 ms`` (2,843 FPS)
     - ``0.359 ms`` (2,784 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.347 ms`` (2,883 FPS)
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.315 ms`` (3,172 FPS)
     - ``0.313 ms`` (3,199 FPS)
     - ``0.313 ms`` (3,191 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.349 ms`` (2,868 FPS)
     - ``0.331 ms`` (3,022 FPS)
     - ``0.329 ms`` (3,043 FPS)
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
     - ``0.456 ms`` (2,191 FPS)
     - ``0.454 ms`` (2,202 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.514 ms`` (1,947 FPS)
     - ``0.497 ms`` (2,011 FPS)
     - ``0.494 ms`` (2,025 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.439 ms`` (2,276 FPS)
     - ``0.425 ms`` (2,350 FPS)
     - ``0.427 ms`` (2,341 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.488 ms`` (2,050 FPS)
     - ``0.475 ms`` (2,107 FPS)
     - ``0.468 ms`` (2,136 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.622 ms (1,607 FPS)**
     - **0.597 ms (1,676 FPS)**
     - **0.588 ms (1,702 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.640 ms`` (1,562 FPS)
     - ``0.604 ms`` (1,657 FPS)
     - ``0.597 ms`` (1,675 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - **0.617 ms (1,622 FPS)**
     - ``0.581 ms`` (1,721 FPS)
     - ``0.574 ms`` (1,741 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.629 ms`` (1,590 FPS)
     - ``0.594 ms`` (1,683 FPS)
     - ``0.582 ms`` (1,718 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - ``0.626 ms`` (1,598 FPS)
     - **0.580 ms (1,726 FPS)**
     - **0.557 ms (1,794 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - **0.982 ms (1,018 FPS)**
     - **0.935 ms (1,069 FPS)**
     - **0.937 ms (1,067 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.111 ms`` (900 FPS)
     - ``1.018 ms`` (983 FPS)
     - ``1.031 ms`` (970 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - ``1.043 ms`` (959 FPS)
     - ``1.001 ms`` (999 FPS)
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.926 ms`` (1,080 FPS)
     - ``0.900 ms`` (1,111 FPS)
     - ``0.889 ms`` (1,125 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.037 ms`` (964 FPS)
     - ``1.031 ms`` (970 FPS)
     - ``0.992 ms`` (1,008 FPS)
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
