数据约定
========

.. currentmodule:: splatax

``splatax`` 的所有部分使用相同的坐标系、数组布局和后端。

旋转
----

旋转用实部在前的单位四元数 :math:`q = (w, x, y, z)` 表示，:mod:`splatax.geometry` 与 :mod:`splatax.sensors` 也是如此。渲染时会对高斯的四元数做归一化。对应的 :math:`3 \times 3` :math:`SO(3)` 旋转矩阵为：

.. math::

   R = \begin{bmatrix}
       1 - 2(y^2 + z^2) & 2(xy - wz)       & 2(xz + wy)       \\
       2(xy + wz)       & 1 - 2(x^2 + z^2) & 2(yz - wx)       \\
       2(xz - wy)       & 2(yz + wx)       & 1 - 2(x^2 + y^2)
   \end{bmatrix}

视图矩阵与相机坐标系
--------------------

**视图矩阵** ``viewmats``\ （:math:`W \in \mathbb{R}^{4 \times 4}`）是 **世界到相机**\ （``w2c``）的刚体变换，把世界坐标系中的点 :math:`(x, y, z)_{\text{world}}` 映射到 OpenCV 相机坐标系 :math:`(x, y, z)_{\text{cam}}`：

* :math:`+X` 指向 **右方**，
* :math:`+Y` 指向 **下方**，
* :math:`+Z` 指向 **前方**\ （相机前方的深度为正）。

:mod:`splatax.sensors` 的位姿方向相反，从传感器到世界。``pose.inverse().matrix()`` 即相机的视图矩阵。

相机内参与像素中心
------------------

相机内参 ``Ks``\ （:math:`[C, 3, 3]`）采用标准的上三角针孔形式：

.. math::

   K = \begin{bmatrix}
       f_x & 0   & c_x \\
       0   & f_y & c_y \\
       0   & 0   & 1
   \end{bmatrix}

像素中心位于半整数坐标 :math:`(u + 0.5, v + 0.5)`\ （OpenCV / 3DGS 的标准约定）。投影方式由 ``Cameras.model`` 选择：

* ``"pinhole"``：透视投影，可附加 OpenCV 径向与切向畸变，
* ``"ortho"``：正交投影，
* ``"fisheye"``：OpenCV 等距鱼眼，
* ``"ftheta"``：NVIDIA F-Theta 多项式，
* ``"lidar"``：旋转式激光雷达，见 :meth:`Cameras.from_lidar`。

镜头畸变、卷帘快门和激光雷达需要 ``RenderConfig(method="3dgut")``。

数组形状
--------

``N`` 是高斯数量，``C`` 是相机数量。高斯和相机的前导维度 ``...`` 表示一批场景。只有 ``C`` 维的相机由所有场景共用。

.. list-table::
   :header-rows: 1
   :widths: 34 26 40

   * - 数组
     - 形状
     - 含义
   * - ``Gaussians.means``
     - ``(..., N, 3)``
     - 中心
   * - ``Gaussians.quats``
     - ``(..., N, 4)``
     - 旋转 ``(w, x, y, z)``
   * - ``Gaussians.log_scales``
     - ``(..., N, 3)``
     - 标准差的对数
   * - ``Gaussians.logit_opacities``
     - ``(..., N)``
     - sigmoid 之前的不透明度
   * - ``Gaussians.sh0``
     - ``(..., N, 1, 3)``
     - 0 阶球谐系数
   * - ``Gaussians.shN``
     - ``(..., N, K, 3)``
     - 其余球谐系数，``K = (degree + 1)**2 - 1``
   * - ``Cameras.viewmats``
     - ``(..., C, 4, 4)``
     - 世界到相机的变换
   * - ``Cameras.Ks``
     - ``(..., C, 3, 3)``
     - 内参
   * - ``RenderOutput.rgb``
     - ``(..., C, H, W, 3)``
     - 颜色
   * - ``RenderOutput.alpha``, ``depth``
     - ``(..., C, H, W, 1)``
     - 不透明度与深度

:class:`Gaussians` 保存的是激活之前的训练参数。:class:`ActivatedGaussians` 直接接收尺度、不透明度和颜色，适合采用其他参数化方式的模型。所有图像的通道都在最后一维，颜色范围为 ``[0, 1]``。

.. _backends:

后端
----

环境变量 ``SPLATAX_BACKEND`` 选择所有算子的实现：

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - 取值
     - 后端
     - 行为
   * - ``auto``\ *（默认）*
     - 按设备选择
     - Hopper 与 Blackwell GPU（``sm_90+``）用 Pallas，更早的 NVIDIA GPU（Ampere ``sm_80`` 起）用 CuTe，CPU 和 ``float64`` 用纯 JAX。两个 GPU 后端的算子不会混用。
   * - ``pallas``
     - Pallas Mosaic GPU
     - 适用于 ``sm_90+`` 的核函数，是 JAX 的一部分。
   * - ``cute``
     - NVIDIA CUTLASS CuTe DSL
     - 适用于 ``sm_80+`` 的核函数，需要可选依赖 ``cute``。
   * - ``jax``
     - 纯 JAX
     - 参考实现，适用于 CPU、GPU 和 ``float64``。

核函数以 ``float32`` 计算，支持边长不超过 16 像素的瓦片和不超过 64 个通道的图像，其他调用使用纯 JAX 实现。``jax.jit`` 编译过的函数保持编译时所用的后端。

数据加载
--------

数据集的图像由 ``grain.samplers.IndexSampler``\ （外面包一层 :class:`splatax.data.OffsetIndexSampler`，可从任意步继续）和 ``grain.DataLoader`` 提供。:func:`splatax.data.training_frame_dataloader`、``splatax-train`` 与各示例共用这一方式：

* **默认流式加载**\ （``cache_images=False``，``worker_count=4``）：4 个工作进程异步解码图像，通过共享内存零拷贝传递，不受 Python GIL 限制，**不在主机内存中缓存图像**，**也不占用显存**。
* **可选的主机缓存**\ （``cache_images=True`` 或 ``"auto"``）：把图像预先解码为 ``uint8`` 数组，存入 ``pinned_host`` 内存（不占用显存），并在进程内读取（``worker_count=0``）。

两种方式下，图像都以 ``uint8`` 传到 GPU，在那里转换为 ``float32 / 255``\ （:func:`splatax.data.make_u8_to_f32_transfer`）。训练循环通过 :func:`splatax.data.prefetch_to_device` 读取加载器，它提前一步开始每张图像的拷贝，使拷贝与 GPU 计算上一步同时进行，而不是夹在两步之间。
