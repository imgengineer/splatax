.. _profiling:

性能
====

.. currentmodule:: splatax

以下设置影响速度和显存。除 ``sh_compression`` 外，它们不改变计算的内容：

- ``SPLATAX_BACKEND``：算子的实现，见 :ref:`backends`。Hopper 与 Blackwell GPU 默认使用 Pallas，更早的 GPU 默认使用 CuTe。
- ``RenderConfig.max_intersections``：为瓦片与高斯的配对预留的显存。在 ``jax.jit`` 之外，:func:`splatax.render` 会自己找到合适的大小；整体编译的循环应当给出所需的大小，见 :ref:`jit-contract`。
- ``RenderConfig.tile_size``：训练适合用 16。高斯很小时，用 8 渲染可能更快。
- ``TrainConfig.use_bucketing``：在所有数组中为以后增加的高斯预留行，这样多数致密化既不必重新编译训练步，也不必把模型经由主机内存复制。默认开启。
- :func:`splatax.inference.pack` 的 ``sh_compression``：每个高斯的球谐系数用 32 或 16 字节存储，而不是 ``float16`` 系数。

以下所有性能数据均在\ **同一空闲 NVIDIA GeForce RTX 5090**\ （32 GB，``sm_120a``）上使用完全相同的 NumPy 随机种子（``7/11/19/23``，``4,172,895`` 相交对，5 次预热 + 25 次同步迭代中位数）实测，对比双方为 ``splatax v0.1.8``\ （``Python 3.12``、``jax[cuda13] >= 0.12.1``、``nvidia-cutlass-dsl[cu13] >= 4.9.0``）与同卡测得的 ``gsplat 1.6.0``\ （PyTorch ``2.15.0+cu132``、``fused-ssim==1.0.0``、``Adam(..., fused=True)``、``packed=False``）。

性能回归检查
------------

在同一块空闲 GPU 上，用相同版本的基准脚本和 JAX 分别运行两版代码。第一条命令保存基线，第二条命令比较结果。

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --quick --warmup 5 --iters 50 --output-json before.json
   uv run python examples/benchmarks/bench_throughput.py --quick --warmup 5 --iters 50 --baseline before.json --output-json after.json

脚本分别测量固定视角和交替视角。预热之后若 JAX 再次追踪某个函数，或者某项的中位延迟、整个进程的峰值显存增长超过 5%（``--max-regression-pct``），脚本返回非零退出码。设备不提供显存统计时只比较延迟。

训练步（1280×720）
------------------

一次 :func:`splatax.train.train_step` 调用（投影、球谐函数、AccuTile 相交与基数排序、前向与反向光栅化、融合 L1+SSIM 损失、六个参数的融合更新及其中的球谐函数反向传播、策略的统计量），``tile_size=16``、``use_bucketing=True``。脚本计时连续十步，因为每十步才应用一次高阶球谐的更新：

.. code-block:: bash

   uv run python examples/benchmarks/bench_throughput.py --suites trainer

.. list-table::
   :header-rows: 1
   :widths: 22 14 19 19 16 10

   * - 模式与场景
     - 步数
     - ``gsplat 1.6.0`` (med)
     - Pallas v0.1.8 (min / med)
     - CuTe v0.1.8 (med)
     - Pallas 加速比
   * - ``2dgs``\ （100k）
     - ``step=6`` (SH0)
     - ``8.571 ms`` (117/s)
     - **1.755 / 1.807 ms** (553/s)
     - ``2.052 ms`` (487/s)
     - **4.74×**
   * - ``2dgs``\ （100k）
     - ``step=3001`` (SH3)
     - ``8.559 ms`` (117/s)
     - **1.341 / 1.378 ms** (726/s)
     - ``1.616 ms`` (619/s)
     - **6.21×**
   * - ``3dgs``\ （300k）
     - ``step=6`` (SH0)
     - ``5.295 ms`` (189/s)
     - **1.351 / 1.380 ms** (724/s)
     - ``1.544 ms`` (648/s)
     - **3.84×**
   * - ``3dgs``\ （300k）
     - ``step=3001`` (SH3)
     - ``5.328 ms`` (188/s)
     - **1.144 / 1.179 ms** (848/s)
     - ``1.344 ms`` (744/s)
     - **4.52×**
   * - ``3dgut``\ （100k）
     - ``step=6`` (SH0)
     - ``7.362 ms`` (136/s)
     - **1.938 / 2.004 ms** (499/s)
     - ``2.747 ms`` (364/s)
     - **3.67×**
   * - ``3dgut``\ （100k）
     - ``step=3001`` (SH3)
     - ``7.379 ms`` (136/s)
     - **1.456 / 1.518 ms** (659/s)
     - ``2.020 ms`` (495/s)
     - **4.86×**

.. note::

   在 ``step=6``\ （SH0）时，默认的 Adam 偏差修正（``t=7``）使早期有效学习率缩放约 ``0.16×``，合成场景中的高斯在 5 步预热期间收缩较慢，保留的瓦片相交对更多。Pallas 在全部六组训练步配置中均快于 CuTe DSL 与 ``gsplat 1.6.0``。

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
     - Pallas v0.1.8
     - CuTe v0.1.8
     - vs ``1.6``
     - 说明
   * - ``SH3`` (300k) · fwd
     - **0.025 ms**
     - ``0.046 ms``
     - ``0.069 ms``
     - 0.55×
     - 32 行合并 SMEM
   * - ``SH3`` (300k) · fwd+bwd
     - ``0.150 ms``
     - **0.123 ms**
     - ``0.154 ms``
     - **1.21×**
     - 拆分 ``(sh0, shN)``
   * - ``3DGS Rast`` (c=3) · fwd
     - ``0.204 ms``
     - **0.146 ms**
     - ``0.148 ms``
     - **1.40×**
     - 逐 warp + 2-edge 剔除
   * - ``3DGS Rast`` (c=3) · fwd+bwd
     - ``1.141 ms``
     - ``0.354 ms``
     - **0.344 ms**
     - **3.22×**
     - ``8x8`` quad 反向
   * - ``3DGS Rast`` (c=4) · fwd
     - ``0.215 ms``
     - **0.145 ms**
     - ``0.150 ms``
     - **1.48×**
     - 4 通道 RGBA/RGB+D
   * - ``3DGS Rast`` (c=4) · fwd+bwd
     - ``1.232 ms``
     - **0.372 ms**
     - ``0.376 ms``
     - **3.32×**
     - 4 通道前+反向
   * - ``isect_tiles`` (4.17M pairs)
     - ``0.361 ms``
     - ``0.207 ms``
     - **0.203 ms**
     - **1.75×**
     - AccuTile + 基数排序
   * - ``Fused L1+SSIM`` (720p, f32 / u8)
     - ``0.280 ms`` / —
     - **0.107 / 0.106 ms**
     - ``0.119 / 0.112 ms``
     - **2.63×**
     - 核内 ``uint8`` 归一化
   * - ``Fused L1+SSIM`` (1080p, f32 / u8)
     - ``0.657 ms`` / —
     - **0.182 / 0.180 ms**
     - ``0.201 / 0.198 ms``
     - **3.61×**
     - 单遍前+反向

零解包压缩推理（FP16 RGBT）
---------------------------

:func:`splatax.inference.render` 的延迟与帧率（25 次同步迭代的中位数），``sh_compression`` 分别为 ``none``\ （FP16 SH3）、``32b``\ （32 B/高斯 YCoCg）与 ``16b``\ （16 B/高斯 YCoCg），并与 ``gsplat 1.6.0`` 的 ``GaussianInferenceRenderer``\ （JIT 编译 ``gsplat_scene_cuda``）和 ``rasterization()`` 对比：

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
     - **0.323 ms (3,101 FPS)**
     - **0.318 ms (3,145 FPS)**
     - **0.322 ms (3,110 FPS)**
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.369 ms`` (2,713 FPS)
     - ``0.366 ms`` (2,730 FPS)
     - ``0.367 ms`` (2,725 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.347 ms`` (2,883 FPS)
     - ``0.345 ms`` (2,899 FPS)
     - ``0.342 ms`` (2,925 FPS)
     - ``0.657 ms`` (1,522 FPS)
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.320 ms`` (3,124 FPS)
     - ``0.319 ms`` (3,133 FPS)
     - ``0.309 ms`` (3,236 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.358 ms`` (2,795 FPS)
     - ``0.358 ms`` (2,796 FPS)
     - ``0.354 ms`` (2,822 FPS)
     - —
   * - ``300k`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.240 ms (4,169 FPS)**
     - **0.239 ms (4,188 FPS)**
     - **0.239 ms (4,188 FPS)**
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - ``0.464 ms`` (2,156 FPS)
     - ``0.460 ms`` (2,175 FPS)
     - ``0.449 ms`` (2,229 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``0.549 ms`` (1,822 FPS)
     - ``0.538 ms`` (1,859 FPS)
     - ``0.540 ms`` (1,853 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - **0.395 ms (2,529 FPS)**
     - **0.393 ms (2,547 FPS)**
     - **0.391 ms (2,558 FPS)**
     - ``1.127 ms`` (888 FPS)
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.465 ms`` (2,150 FPS)
     - ``0.455 ms`` (2,196 FPS)
     - ``0.451 ms`` (2,215 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``0.521 ms`` (1,919 FPS)
     - ``0.507 ms`` (1,972 FPS)
     - ``0.509 ms`` (1,963 FPS)
     - —
   * - ``300k`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.318 ms (3,143 FPS)**
     - **0.317 ms (3,158 FPS)**
     - **0.314 ms (3,181 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``pallas``
     - **0.666 ms (1,502 FPS)**
     - **0.637 ms (1,570 FPS)**
     - **0.622 ms (1,607 FPS)**
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``cute``
     - ``0.735 ms`` (1,361 FPS)
     - ``0.700 ms`` (1,429 FPS)
     - ``0.690 ms`` (1,450 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=16``)
     - ``gsplat 1.6``
     - ``0.817 ms`` (1,224 FPS)
     - ``0.783 ms`` (1,277 FPS)
     - ``0.763 ms`` (1,311 FPS)
     - ``2.081 ms`` (480 FPS)
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``pallas``
     - ``0.662 ms`` (1,511 FPS)
     - ``0.637 ms`` (1,569 FPS)
     - ``0.623 ms`` (1,606 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``cute``
     - ``0.719 ms`` (1,391 FPS)
     - ``0.693 ms`` (1,442 FPS)
     - ``0.683 ms`` (1,464 FPS)
     - —
   * - ``1M`` · 1280×720 (``ts=8``)
     - ``gsplat 1.6``
     - **0.626 ms (1,598 FPS)**
     - **0.580 ms (1,726 FPS)**
     - **0.557 ms (1,794 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``pallas``
     - **0.995 ms (1,005 FPS)**
     - **0.967 ms (1,034 FPS)**
     - **0.947 ms (1,056 FPS)**
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``cute``
     - ``1.266 ms`` (790 FPS)
     - ``1.254 ms`` (798 FPS)
     - ``1.240 ms`` (806 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=16``)
     - ``gsplat 1.6``
     - ``1.043 ms`` (959 FPS)
     - ``1.001 ms`` (999 FPS)
     - ``0.998 ms`` (1,002 FPS)
     - ``3.720 ms`` (269 FPS)
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``pallas``
     - ``0.970 ms`` (1,031 FPS)
     - ``0.955 ms`` (1,047 FPS)
     - ``0.955 ms`` (1,047 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``cute``
     - ``1.248 ms`` (802 FPS)
     - ``1.235 ms`` (809 FPS)
     - ``1.218 ms`` (821 FPS)
     - —
   * - ``1M`` · 1920×1080 (``ts=8``)
     - ``gsplat 1.6``
     - **0.898 ms (1,114 FPS)**
     - **0.856 ms (1,168 FPS)**
     - **0.843 ms (1,186 FPS)**
     - —

其他基准测试
------------

.. code-block:: bash

   # 吞吐量的快速检查（约 10 秒）
   uv run python examples/benchmarks/bench_throughput.py --quick

   # 用合成场景训练；加上 --data-root 与 --scenes 则使用 COLMAP 场景
   uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200

``splatax-profile`` 用另一个程序的参数为一次 :func:`splatax.render` 调用计时，见 :mod:`splatax.profile`。
