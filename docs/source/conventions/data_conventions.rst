数据与架构约定
==============

.. currentmodule:: splatax

本页说明 ``splatax`` 贯穿始终的坐标系、张量布局、后端调度与数据加载约定。

旋转表示约定
------------

旋转采用标量在前的 4 元单位四元数 :math:`q = (w, x, y, z)` 表示（投影核函数内部会自动归一化非单位输入）。其对应的 :math:`3 \times 3` :math:`SO(3)` 旋转矩阵为：

.. math::

   R = \begin{bmatrix}
       1 - 2(y^2 + z^2) & 2(xy - wz)       & 2(xz + wy)       \\
       2(xy + wz)       & 1 - 2(x^2 + z^2) & 2(yz - wx)       \\
       2(xz - wy)       & 2(yz + wx)       & 1 - 2(x^2 + y^2)
   \end{bmatrix}

视图矩阵与相机坐标系
--------------------

**视图矩阵** ``viewmats``\ （:math:`W \in \mathbb{R}^{4 \times 4}`）为 **世界到相机**\ （``w2c``）刚体变换，将世界坐标系下的三维点 :math:`(x, y, z)_{\text{world}}` 映射到 OpenCV 相机坐标系 :math:`(x, y, z)_{\text{cam}}`：

* :math:`+X` 指向 **右方**，
* :math:`+Y` 指向 **下方**，
* :math:`+Z` 指向 **前方**\ （相机正前方深度为正）。

:class:`splatax.io_manager.ColmapDataset` 的每个样本同时提供 ``viewmat``\ （``w2c``）与 ``camtoworld``\ （``c2w = inv(w2c)``）。

相机内参与像素中心
------------------

相机内参 ``Ks``\ （形状 ``[C, 3, 3]``）采用标准上三角针孔矩阵格式：

.. math::

   K = \begin{bmatrix}
       f_x & 0   & c_x \\
       0   & f_y & c_y \\
       0   & 0   & 1
   \end{bmatrix}

像素中心位于半整数坐标 :math:`(u + 0.5, v + 0.5)`\ （标准 OpenCV / 3DGS 约定）。支持的相机与传感器模型包括：

* ``"pinhole"``：标准透视针孔模型（3DGUT 模式下可叠加 OpenCV 径向 / 切向畸变），
* ``"ortho"``：正交投影，
* ``"fisheye"``：OpenCV 等距鱼眼模型，
* ``"ftheta"``：面向自动驾驶的 NVIDIA F-Theta 多项式畸变模型，
* ``"lidar"``：带逐射线卷帘快门的行偏移结构化旋转式激光雷达模型。

张量布局：Unpacked 与 Packed
----------------------------

* **Unpacked**\ （``packed=False``，:func:`rasterization_2dgs` 与 :class:`splatax.training.TrainConfig` 的默认值）：投影中间张量采用稠密形状 ``[..., C, N, ...]``\ （相机批量 :math:`C`、高斯总数 :math:`N`），形状完全静态，适合 ``@jax.jit`` 编译的单视角或小批量训练。
* **Packed**\ （``packed=True``，:func:`rasterization` 的默认值）：投影输出压缩为 ``[nnz, ...]`` 仅包含可见的 ``(camera, gaussian)`` 配对，由 ``camera_ids`` 与 ``gaussian_ids`` 索引，在大批量多相机渲染时可显著降低中间显存占用。
* **颜色与球谐函数（SH）**：

  * 直接 RGB / N 维特征（``sh_degree=None``）：``[N, D]`` 或 ``[C, N, D]``。
  * 球谐系数（``sh_degree=0..4``）：``[N, K, 3]``\ （满足 :math:`K \ge (\text{sh\_degree} + 1)^2`），或拆分元组 ``(sh0, shN)``，其中 ``sh0`` 为 ``[N, 1, 3]``、``shN`` 为 ``[N, K-1, 3]``\ （在 Pallas Mosaic GPU 与 CuTe DSL 快速路径上零拼接拷贝）。

* **高斯参数字典（Splats）**：致密化策略（:class:`DefaultStrategy`、:class:`MCMCStrategy`）、:class:`splatax.training.Trainer` 与 :class:`PngCompression` 均操作由 ``flax.nnx.Param``\ （或 JAX ``Array``）组成的字典，包含以下键：

  * ``means``：``[N, 3]`` float32 三维中心坐标，
  * ``scales``：``[N, 3]`` float32 **对数尺度**\ （渲染前经 ``jnp.exp`` 激活），
  * ``quats``：``[N, 4]`` float32 ``wxyz`` 四元数，
  * ``opacities``：``[N]`` float32 **logit 不透明度**\ （渲染前经 ``jax.nn.sigmoid`` 激活），
  * ``sh0``：``[N, 1, 3]`` float32 0 阶 DC 球谐系数，
  * ``shN``：``[N, (D+1)^2 - 1, 3]`` float32 高阶球谐系数。

三层执行后端
------------

``splatax`` 通过环境变量 ``SPLATAX_BACKEND`` 控制全部可微算子的三层独立后端调度：

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - 取值
     - 后端
     - 行为说明
   * - ``auto`` *（默认）*
     - Pallas → CuTe DSL → JAX
     - 在 Hopper / Blackwell（``sm_90+``）GPU 上统一使用 Pallas Mosaic GPU，在更早的 NVIDIA GPU 上统一使用 CuTe DSL，在 CPU 或 ``float64`` 精度下使用纯 JAX（不进行逐算子跨 GPU 回退；两套 GPU 后端均实现完整算子集）。
   * - ``pallas``
     - JAX Pallas Mosaic GPU
     - 强制使用 Pallas Mosaic GPU 核函数（``splatax.pallas``）。
   * - ``cute``
     - NVIDIA CUTLASS CuTe DSL
     - 在 CUDA GPU 上强制使用 CuTe DSL 核函数（``splatax.kernels``）。
   * - ``jax``
     - 纯 JAX 参考实现
     - 跨平台 XLA 参考实现（``splatax._impl``），支持 CPU 与 ``float64``。

Grain 数据加载与显存放置
------------------------

:func:`splatax.data.training_frame_dataloader`、:meth:`splatax.io_manager.ColmapDataset.to_grain_dataloader`、``Trainer``、``simple_trainer.py`` 与 ``eval_m360.py`` 统一使用 ``grain.samplers.IndexSampler``\ （通过 :class:`splatax.data.OffsetIndexSampler` 支持从任意 ``start_step`` 精确恢复训练）搭配 ``grain.DataLoader``：

* **默认流式加载**\ （``cache_images=False``，``worker_count=4``）：4 个独立工作进程通过零拷贝共享内存异步解码图像，绕开 Python GIL，**无需在主机内存中缓存图像**，**也不占用 GPU 显存**。
* **可选主机缓存**\ （``cache_images=True`` 或 ``"auto"``）：将紧凑的 ``uint8`` RGB 缓冲区预解码至 ``pinned_host`` 内存（零 GPU 显存占用），并在进程内读取（``worker_count=0``）。

两种模式下图像均以 ``uint8`` 传至 GPU，在设备端再转换为 ``float32 / 255``\ （:func:`splatax.data.make_u8_to_f32_transfer`）。训练循环通过 :func:`splatax.data.prefetch_to_device` 提前一步发起异步传输，使拷贝与上一步 GPU 计算重叠，避免步间等待。
