.. _profiling:

性能剖析与微基准测试
====================

.. currentmodule:: splatax

``splatax`` 以高效执行为核心设计目标，并提供若干运行时选项，用于权衡编译耗时、显存占用与吞吐量；除 ``sh_compression`` 的量化压缩模式（``"32b"`` / ``"16b"``）外，这些选项均不改变数值结果：

- ``SPLATAX_BACKEND``：选择执行后端（``auto`` | ``pallas`` | ``cute`` | ``jax``）。**Pallas Mosaic GPU**\ （``splatax.pallas``，Hopper / Blackwell ``sm_90+`` 默认）与 **CuTe DSL**\ （``splatax.kernels``，Hopper 之前 NVIDIA GPU 默认）各自实现完整算子集，``auto`` 模式下按架构严格二选一（不做跨 GPU 逐算子回退）。
- ``packed``：设为 ``True`` 时将投影中间张量压缩为可见的相机-高斯配对，降低大批量多相机场景的显存占用，仅引入少量两遍扫描开销。在 ``@jax.jit`` 内应传入 ``packed=False``，以保持静态张量形状。
- ``use_bucketing``：在 :class:`splatax.training.Trainer` 中启用四分之一倍频容量分桶与 GPU 端致密化，消除每次致密化导致的 XLA 重编译与峰值显存抖动。
- ``sh_compression``：在 :class:`splatax.scene.GaussianInferenceScene` 中选择未压缩 FP16 SH3（``"none"``）、32 字节 YCoCg（``"32b"``）或 16 字节 YCoCg（``"16b"``），在 Pallas Mosaic GPU 与 CuTe DSL 核函数中均于 GPU 寄存器内完成零解包解码。

以下所有性能数据均在\ **同一空闲 NVIDIA GeForce RTX 5090**\ （32 GB，``sm_120a``）上使用完全相同的 NumPy 随机种子（``7/11/19/23``，``4,172,895`` vs ``4,172,899`` 相交对，5 次预热 + 25 次同步迭代中位数）实测，对比对象为 ``splatax v0.1.1``\ （commit ``c9c1c82``，``Python 3.12``、``jax[cuda13] >= 0.12.1``、``nvidia-cutlass-dsl[cu13] >= 4.9.0``）与基线 ``gsplat 1.6.0``\ （commit ``512d366``，PyTorch ``2.15.0+cu132``、``fused-ssim==1.0.0``、``Adam(..., fused=True)``、``packed=False``）。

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
     - Pallas ``v0.1.1`` (min / med)
     - CuTe ``v0.1.1`` (med)
     - Pallas 加速比
   * - ``2dgs``\ （100k）
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **2.812 / 3.029 ms** (330/s)
     - ``3.182 ms`` (314/s)
     - **2.83×**
   * - ``2dgs``\ （100k）
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.864 / 1.949 ms** (513/s)
     - ``2.076 ms`` (482/s)
     - **4.39×**
   * - ``3dgs``\ （300k）
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.667 / 1.741 ms** (574/s)
     - ``1.879 ms`` (532/s)
     - **3.04×**
   * - ``3dgs``\ （300k）
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.449 / 1.499 ms** (667/s)
     - ``1.549 ms`` (646/s)
     - **3.55×**
   * - ``3dgut``\ （100k）
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **3.288 / 3.405 ms** (294/s)
     - ``3.688 ms`` (271/s)
     - **2.16×**
   * - ``3dgut``\ （100k）
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.927 / 2.069 ms** (483/s)
     - ``2.308 ms`` (433/s)
     - **3.57×**

.. note::

   在 ``step=6`` (SH0) 下，``v0.1.1`` 默认启用的 Adam 偏置校正（``t=7``）会将早期有效学习率缩放约 ``0.16×``，因此 5 步预热期间合成高斯收缩更慢、保留更多瓦片交点；稳态 ``step=3001`` (SH3) 下与 ``fd76720`` 保持一致（3DGS ``1.499`` vs ``1.490 ms``）。经 Hopper / Blackwell 优化后，**Pallas Mosaic GPU 在上表全部训练步配置下的耗时均低于 CuTe DSL 与 gsplat 1.6.0**。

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
     - Pallas ``v0.1.1``
     - CuTe ``v0.1.1``
     - vs ``1.6``
     - 说明
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.065 ms``
     - ``0.066 ms``
     - 0.39×
     - 32 行合并 SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - **0.150 ms**
     - ``0.154 ms``
     - ``0.156 ms``
     - 0.97×
     - 拆分 ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.150 ms**
     - ``0.179 ms``
     - **1.37×**
     - 逐 warp 剔除
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - **0.397 ms**
     - ``0.428 ms``
     - **2.88×**
     - ``8x8`` quad 反向
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.151 ms**
     - ``0.186 ms``
     - **1.43×**
     - 4 通道 RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.414 ms**
     - ``0.455 ms``
     - **2.98×**
     - 4 通道前+反向
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - ``0.196 ms``
     - **0.194 ms**
     - **1.84×**
     - AccuTile + 基数排序
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - ``0.111 / 0.110 ms``
     - **0.106 / 0.103 ms**
     - **2.53×**
     - 核内 ``uint8`` 归一化
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - ``0.194 / 0.197 ms``
     - **0.190 / 0.188 ms**
     - **3.38×**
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
     - **0.315 ms (3,171 FPS)**
     - **0.310 ms (3,226 FPS)**
     - **0.305 ms (3,278 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.360 ms`` (2,778 FPS)
     - ``0.347 ms`` (2,879 FPS)
     - ``0.344 ms`` (2,907 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.347 ms`` (2,883 FPS)
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.303 ms`` (3,302 FPS)
     - ``0.293 ms`` (3,408 FPS)
     - ``0.288 ms`` (3,467 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.343 ms`` (2,912 FPS)
     - ``0.331 ms`` (3,017 FPS)
     - ``0.330 ms`` (3,028 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.240 ms (4,169 FPS)**
     - **0.239 ms (4,188 FPS)**
     - **0.239 ms (4,188 FPS)**
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.454 ms`` (2,205 FPS)
     - ``0.443 ms`` (2,256 FPS)
     - ``0.440 ms`` (2,274 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.507 ms`` (1,971 FPS)
     - ``0.493 ms`` (2,028 FPS)
     - ``0.497 ms`` (2,012 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.422 ms`` (2,372 FPS)
     - ``0.413 ms`` (2,420 FPS)
     - ``0.414 ms`` (2,418 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.487 ms`` (2,052 FPS)
     - ``0.473 ms`` (2,113 FPS)
     - ``0.469 ms`` (2,131 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.609 ms (1,643 FPS)**
     - **0.572 ms (1,749 FPS)**
     - **0.560 ms (1,785 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.647 ms`` (1,545 FPS)
     - ``0.605 ms`` (1,653 FPS)
     - ``0.603 ms`` (1,659 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - **0.584 ms (1,712 FPS)**
     - **0.555 ms (1,802 FPS)**
     - **0.542 ms (1,844 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.624 ms`` (1,601 FPS)
     - ``0.590 ms`` (1,696 FPS)
     - ``0.577 ms`` (1,732 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - ``0.626 ms`` (1,598 FPS)
     - ``0.580 ms`` (1,726 FPS)
     - ``0.557 ms`` (1,794 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - **1.020 ms (981 FPS)**
     - **0.973 ms (1,028 FPS)**
     - **0.987 ms (1,014 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.062 ms`` (942 FPS)
     - ``1.089 ms`` (918 FPS)
     - ``1.054 ms`` (949 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - ``1.043 ms`` (959 FPS)
     - ``1.001 ms`` (999 FPS)
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.984 ms`` (1,016 FPS)
     - ``0.930 ms`` (1,075 FPS)
     - ``0.967 ms`` (1,034 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.077 ms`` (929 FPS)
     - ``1.003 ms`` (998 FPS)
     - ``1.041 ms`` (960 FPS)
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
