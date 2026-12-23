光栅化（Rasterization）
=======================

.. py:module:: splatax

3DGS
----

给定一组由中心 :math:`\mu \in \mathbb{R}^3`、协方差 :math:`\Sigma \in \mathbb{R}^{3 \times 3}`、颜色 :math:`c` 与不透明度 :math:`o` 参数化的三维高斯，``splatax`` 将每个高斯投影至像平面得到二维均值 :math:`\mu' \in \mathbb{R}^2` 与二维协方差 :math:`\Sigma' \in \mathbb{R}^{2 \times 2}`，按深度 :math:`z` 对可见的瓦片-高斯相交对分桶并排序，随后逐瓦片完成像素 Alpha 混合 :cite:p:`kerbl3Dgaussians,zwicker2002ewa`。

三维协方差由缩放矩阵 :math:`S = \text{diag}(\mathbf{s}) \in \mathbb{R}^{3 \times 3}` 与单位四元数 :math:`q = (w, x, y, z)` 表示的旋转矩阵 :math:`R \in SO(3)` 共同定义：

.. math::

   \Sigma = R S S^T R^T

透视投影雅可比矩阵 :math:`J` 将相机空间下的三维协方差映射至二维屏幕空间：

.. math::

   J = \begin{bmatrix}
       f_x / z & 0       & -f_x x / z^2 \\
       0       & f_y / z & -f_y y / z^2 \\
       0       & 0       & 0
   \end{bmatrix},
   \qquad
   \Sigma' = J W \Sigma W^T J^T

其中 :math:`[W \mid t]` 为世界到相机变换矩阵，:math:`f_x, f_y` 为相机焦距。

.. autofunction:: rasterization

.. _jit-contract:

在 ``jax.jit`` 中追踪编译
^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`rasterization` 与 :func:`rasterization_2dgs` 均支持被 ``jax.jit`` 单独追踪，或配合 ``jax.value_and_grad`` 一起追踪；受限于 JAX 静态形状约束，需遵守以下两条规则：

**传入** ``packed=False``。``packed=True``\ （:func:`rasterization` 的默认值，与 ``gsplat 1.6.0`` 的 API 保持一致）仅返回可见高斯，输出长度依赖数据内容；它在即时执行（eager）模式下可用，但在 JIT 追踪下会抛出 ``ValueError`` 并提示传入 ``packed=False``。

**瓦片-高斯相交缓冲区具有静态容量。** 即时模式下传入 ``max_isects=None`` 会按实际相交数精确分配；而在 JIT 追踪下缓冲区容量由 ``max_isects`` 决定，若留空 ``None``，后端启发式会为每个投影高斯分配 32 至 64 个相交槽位（在 ``tile_size=16`` 的 GPU 核函数上为 ``min(M * tiles, max(32 * M, 8192))``，其中 ``M`` 为相机-高斯配对数）。若某视角所需相交数超过该容量，超出部分将被丢弃，并由返回的 ``meta`` 报告：

- ``meta["isect_overflow"]``：布尔标量，为 ``True`` 表示发生了相交丢弃。
- ``meta["max_isects_required"]``：整数标量，表示在当前后端上完整容纳本帧全部相交所需的 ``max_isects``。``max_isects`` 的上限为 ``2**30``，返回 ``2**30 + 1`` 表示该视角所需容量超过上限。
- ``meta["pair_count"]``：实际参与光栅化的相交对数量。

``max_isects`` 为静态参数，发生溢出后以更大的值重新追踪编译即可恢复：

.. code-block:: python

   def make_render(max_isects=None):
       @jax.jit
       def render(means, quats, scales, opacities, colors, viewmats, Ks):
           return rasterization(
               means, quats, scales, opacities, colors, viewmats, Ks, width, height,
               packed=False, max_isects=max_isects,
           )
       return render

   args = (means, quats, scales, opacities, colors, viewmats, Ks)
   renders, alphas, meta = make_render()(*args)
   if bool(meta["isect_overflow"]):
       renders, alphas, meta = make_render(int(meta["max_isects_required"]))(*args)

读取溢出标志会触发设备同步。训练时，:class:`splatax.training.Trainer` 在设备端保留两次检查之间的溢出记录和所需容量，在下次检查时发出 ``RuntimeWarning`` 并为后续步骤扩容。已完成的更新不会回滚。

评测、``splatax-view`` 和直接调用 ``GaussianInferenceRenderer.render()`` 会在溢出时扩容并重绘当前帧。
在外层 ``jax.jit`` 中使用推理接口时，请将溢出元数据一并返回给主机，按上例处理。

对于连续变化的视角，可以让设备先处理一小批视角，再一次读取所有溢出标志。以下示例中，``renderer`` 是固定场景的 ``GaussianInferenceRenderer``，``views`` 是非空的视图矩阵列表。只对溢出的视角调用带自动重试的渲染器。

.. code-block:: python

   @jax.jit
   def render_view(vm, K):
       out = renderer.render(viewmat=vm, K=K, width=width, height=height)
       return out.frame, out.metadata.get("isect_overflow", False)

   frames, flags = zip(*(render_view(vm, K) for vm in views))
   frames = [
       renderer.render(viewmat=vm, K=K, width=width, height=height).frame if retry else frame
       for vm, frame, retry in zip(views, frames, jax.device_get(flags))
   ]

.. _deterministic-gradients:

逐位可复现的梯度
^^^^^^^^^^^^^^^^

默认情况下，3DGS 反向传播使用浮点原子加法累加每个高斯在各瓦片上的梯度贡献。这些加法的先后顺序取决于 GPU 调度，因此对相同输入运行两次得到的梯度在末位上存在差异，Adam 等优化器还会在训练过程中放大这些差异。传入 ``deterministic=True``\ （:func:`rasterization` 与 :func:`rasterize_to_pixels` 的 ``splatax`` 扩展参数）后，每个瓦片将其贡献写入各自的行，再按固定顺序对每个高斯的各行求和，因此重复运行得到逐位相同的梯度。两种模式下前向传播均是确定的，两种模式的梯度在 float32 舍入误差范围内一致。

该模式适用于 Pallas 后端（计算能力 9.0 及以上 GPU 上的 float32）与 CPU 上的纯 JAX 后端，适用范围如下：

- 每次调用渲染同一场景的若干相机，输入不含前导批次维度（或批次大小为 1）。有多个相机时，投影与球谐函数求值逐相机执行，使每个高斯来自不同相机的梯度项按固定顺序相加。
- ``with_ut``、``with_eval3d``、``sparse_grad`` 与 ``distributed`` 会抛出 ``NotImplementedError``。
- 在 GPU 上，``tile_size`` 须为 16，且 :func:`rasterize_to_pixels` 每次调用最多接受 8 个通道；:func:`rasterization` 会将更宽的特征拆分为每块 8 个通道。

对 C 个通道，该模式在每个瓦片-高斯相交对上额外占用 (8 + C) × 4 字节显存，RGB 时为 44 字节；``absgrad=True`` 时再增加 8 字节。在 RTX 5090 上以 1280×720 分辨率训练 30 万个高斯时，该模式使每个训练步的耗时增加约 29%（由 1.14 ms 增至 1.47 ms）。将 Mip-NeRF 360 的 ``garden`` 场景训练 30k 步，耗时由 89.3 s 增至 172.8 s。

:class:`splatax.training.TrainConfig` 以 ``deterministic=True`` 提供该模式。训练时该模式覆盖相机位姿优化（``pose_opt``）、PPISP 后处理模块、``absgrad`` 以及每步多个相机的训练；相机梯度与融合 L1+SSIM 损失值在两种模式下均按固定顺序求和。双边网格（``post_processing='bilateral_grid'``）暂不支持。在 GPU 上，深度损失（``depth_loss``）的反向传播是 XLA scatter-add，因此还需在 JAX 启动前设置 ``XLA_FLAGS=--xla_gpu_deterministic_ops=true``。

逐位复现以相同的代码、相同的编译结果与相同型号的 GPU 为前提：``splatax``、JAX 或 XLA 的版本不同，可能改变程序其他部分的浮点运算顺序。

.. autoclass:: RendererConfig

.. autoclass:: RendererConfig_MixedBatch

.. autoclass:: RendererConfig_ParallelBatch

2DGS
----

在 2D Gaussian Splatting :cite:p:`huang20242dgs` 中，每个面元（surfel）由中心 :math:`\mu \in \mathbb{R}^3`、旋转矩阵 :math:`R \in SO(3)` 的前两列（两个主切向量）以及切向缩放矩阵 :math:`S = \text{diag}(s_u, s_v, 0)` 定义。局部切平面 :math:`(u, v)` 到世界空间的变换矩阵为：

.. math::

   H = \begin{bmatrix}
       R S & \mu \\
       0   & 1
   \end{bmatrix}

射线-面元求交将像素 :math:`p = (x, y)` 表达为两个齐次像平面 :math:`h_x = (-1, 0, 0, x)^T` 与 :math:`h_y = (0, -1, 0, y)^T` 的交线，并通过 :math:`(W H)^{-1}` 映射至局部面元坐标系：

.. math::

   u(p) = \frac{h_u^2 h_v^4 - h_u^4 h_v^2}{h_u^1 h_v^2 - h_u^2 h_v^1},
   \qquad
   v(p) = \frac{h_u^4 h_v^1 - h_u^1 h_v^4}{h_u^1 h_v^2 - h_u^2 h_v^1}

.. autofunction:: rasterization_2dgs

3DGUT / Eval3D 相机与传感器参数
-------------------------------

向 :func:`rasterization` 传入 ``with_ut=True, with_eval3d=True`` 即可启用无迹变换（Unscented Transform）投影与精确三维高斯求值 :cite:p:`wu20253dgut`，支持非针孔镜头、挡风玻璃外部畸变、卷帘快门与旋转式激光雷达。

.. autoclass:: UnscentedTransformParameters

.. autoclass:: FThetaCameraDistortionParameters

.. autoclass:: FThetaPolynomialType

.. autoclass:: BivariateWindshieldModelParameters

.. autoclass:: ExternalDistortionModelParameters

.. autoclass:: RollingShutterType

.. autodata:: CameraModel

.. autodata:: ExternalDistortionModelMeta

旋转式激光雷达参数
------------------

.. autoclass:: FOV

.. autoclass:: LidarTiling

.. autoclass:: SpinningDirection

.. autoclass:: RowOffsetStructuredSpinningLidarModelParameters

.. autoclass:: RowOffsetStructuredSpinningLidarModelParametersExt

.. autofunction:: compute_lidar_tiling

.. autofunction:: compute_lidar_angles_to_columns_map

渲染模式
--------

.. py:module:: splatax.rendering

:data:`RenderMode` 与 :data:`RasterizeMode` 分别列出 :func:`~splatax.rasterization` 的 ``render_mode`` 与 ``rasterize_mode`` 参数可接受的取值。:mod:`splatax.rendering` 中的判定函数用于判断某一渲染模式产生哪些输出。

.. autodata:: RenderMode

.. autodata:: RasterizeMode

.. autofunction:: render_mode_has_color

.. autofunction:: render_mode_has_hit_distance

.. autofunction:: render_mode_has_depth

.. autofunction:: render_mode_has_expected_depth

.. autofunction:: render_mode_has_depth_channel

.. autofunction:: render_mode_has_only_depth_channel

.. autofunction:: render_mode_has_only_color
