渲染
====

.. py:module:: splatax

:func:`~splatax.render` 把 :class:`Gaussians` 和 :class:`Cameras` 渲染成图像。它是作用于不可变 pytree 的纯函数，因此可以像其他 JAX 函数一样使用 ``jax.jit``、``jax.grad`` 与 ``jax.vmap``。编译时就确定的设置放在 :class:`RenderConfig` 中。

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from splatax import Cameras, Gaussians, RenderConfig, render

   gaussians = Gaussians.from_points(points, rgb, sh_degree=3)
   cameras = Cameras(viewmats, Ks, width=1280, height=720)

   out = render(gaussians, cameras, RenderConfig(depth="expected"))
   out.rgb    # (C, 720, 1280, 3)
   out.alpha  # (C, 720, 1280, 1)
   out.depth  # (C, 720, 1280, 1)

   def loss_fn(gaussians):
       return jnp.mean(jnp.abs(render(gaussians, cameras).rgb - images))

   loss, grads = jax.value_and_grad(loss_fn)(gaussians)  # grads 也是一个 Gaussians

.. autofunction:: render

高斯
----

.. autoclass:: Gaussians
   :members: create, from_points, scales, opacities, rgb, num_gaussians, sh_degree

.. autoclass:: ActivatedGaussians

设置与结果
----------

.. autoclass:: RenderConfig
   :members: uses_ut, tile_size_for

.. autoclass:: RenderOutput

.. py:module:: splatax.rendering

.. autoclass:: RenderInfo

.. currentmodule:: splatax

渲染方法
--------

3DGS
^^^^

给定一组由中心 :math:`\mu \in \mathbb{R}^3`、协方差 :math:`\Sigma \in \mathbb{R}^{3 \times 3}`、颜色 :math:`c` 与不透明度 :math:`o` 参数化的三维高斯，``method="3dgs"`` 将每个高斯投影至像平面得到二维均值 :math:`\mu' \in \mathbb{R}^2` 与二维协方差 :math:`\Sigma' \in \mathbb{R}^{2 \times 2}`，按深度 :math:`z` 的顺序列出每个瓦片中可见的高斯，随后逐瓦片完成像素 Alpha 混合 :cite:p:`kerbl3Dgaussians,zwicker2002ewa`。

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

2DGS
^^^^

在 2D Gaussian Splatting :cite:p:`huang20242dgs`\ （``method="2dgs"``）中，每个面元（surfel）由中心 :math:`\mu \in \mathbb{R}^3`、旋转矩阵 :math:`R \in SO(3)` 的前两列（两个主切向量）以及切向缩放矩阵 :math:`S = \text{diag}(s_u, s_v, 0)` 定义。局部切平面 :math:`(u, v)` 到世界空间的变换矩阵为：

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

``normals=True``、``distortion=True`` 与 ``median_depth=True`` 会额外渲染 2DGS 正则化和网格提取所用的图。:func:`splatax.ops.depth_to_normals` 由深度图计算法线。

3DGUT
^^^^^

``method="3dgut"`` 用无迹变换（unscented transform）投影高斯，并沿像素的射线在三维空间中对每个高斯求值 :cite:p:`wu20253dgut`。它支持所有相机模型：镜头与挡风玻璃畸变、卷帘快门、旋转式激光雷达，以及自定义射线（``Cameras.rays``）。

相机
----

.. autoclass:: Cameras
   :members: from_lidar, num_cameras, is_plain_pinhole, validate

.. py:module:: splatax.cameras

:mod:`splatax.cameras` 描述 :class:`~splatax.Cameras` 所用的镜头、快门与激光雷达，:mod:`splatax.sensors` 则用它们做计算。

.. autodata:: CameraModel

.. autoclass:: ShutterType

.. autoclass:: FThetaLens

.. autoclass:: FThetaPolynomialType

.. autoclass:: WindshieldDistortion

.. autoclass:: UnscentedTransform
   :members: weights

.. autoclass:: SpinningLidar
   :members:

.. autoclass:: SpinningDirection

.. autoclass:: FOV
   :members:

.. autoclass:: LidarTiling
   :members:

.. currentmodule:: splatax

.. _jit-contract:

编译与显存
----------

在 ``jax.jit`` 之外，:func:`~splatax.render` 会自行编译，并为设置和形状相同的后续调用保留编译好的函数。JAX 在编译时就要确定所有数组的大小，而（瓦片，高斯）相交对的数量取决于视角。因此第一次调用会先数出相交对的数量，再预留至少 1.5 倍的显存，使相近的视角可以共用函数。之后的视角如果需要更多，会用更大的显存重新渲染，所以结果不会缺少相交对。

使用 Pallas 后端时，该函数只等到相交对数完，不等图像算完，因此 GPU 还在渲染这个视角时，下一个视角就可以开始。与其他 JAX 函数一样，测量一个视角的耗时要用 ``jax.block_until_ready``。其他后端会等待图像算完。

在 ``jax.jit`` 之内拿不到具体数值，显存由 ``RenderConfig.max_intersections`` 事先确定。``None`` 表示为每个高斯和相机预留 32 个相交对（瓦片边长为 4 或 8 像素时为 64 个），至少 8192 个，最多为全部可能的相交对数。超出的相交对会被丢弃，并在结果中报告：

- ``overflow``：是否丢弃了相交对。
- ``required_intersections``：能容纳全部相交对的 ``max_intersections``。上限为 ``2**30``；返回 ``2**30 + 1`` 表示该视角所需超过上限。

``RenderConfig`` 是静态参数，换一个取值调用就会重新编译函数：

.. code-block:: python

   import dataclasses
   from functools import partial

   @partial(jax.jit, static_argnames="config")
   def loss_and_grads(gaussians, cameras, images, config):
       def loss_fn(gaussians):
           out = render(gaussians, cameras, config)
           return jnp.mean(jnp.abs(out.rgb - images)), out

       (loss, out), grads = jax.value_and_grad(loss_fn, has_aux=True)(gaussians)
       return loss, grads, out.overflow, out.required_intersections

   config = RenderConfig(max_intersections=1 << 20)
   while True:
       loss, grads, overflow, required = loss_and_grads(gaussians, cameras, images, config)
       if not overflow:
           break
       # 取 2 的幂，这样相近的视角可以共用编译好的函数
       config = dataclasses.replace(config, max_intersections=1 << int(required - 1).bit_length())

读取 ``overflow`` 需要等待设备算完。因此 :func:`splatax.train.train_step` 在设备上累积这一标志，隔一段时间才读取一次。如果有训练步丢弃过相交对，它会发出 ``RuntimeWarning``，并为后续训练步预留更多显存；已经完成的训练步不会重算。

.. _deterministic-gradients:

可复现的梯度
------------

默认情况下，3DGS 反向传播使用浮点原子加法累加每个高斯在各瓦片上的梯度贡献。这些加法的先后顺序取决于 GPU 调度，因此对相同输入运行两次得到的梯度在末位上存在差异，Adam 等优化器还会在训练过程中放大这些差异。使用 ``RenderConfig(deterministic=True)`` 后，GPU 改为累加 64 位整数，其和与先后顺序无关，因此重复运行得到逐位相同的梯度。两种模式下前向传播均是确定的，两种模式的梯度在 float32 舍入误差范围内一致。

该模式适用于 Pallas 后端（计算能力 9.0 及以上 GPU 上的 float32）与 CPU 上的纯 JAX 后端，适用范围如下：

- 每次调用渲染同一场景的若干相机。有多个相机时，投影与球谐函数求值逐相机执行，使每个高斯来自不同相机的梯度项按固定顺序相加。
- 需要 ``method="3dgs"`` 和默认的投影方式，且不能与 ``axis_name`` 同时使用。
- 在 GPU 上，``tile_size`` 须为 16。通道较多的图像按每次 8 个通道分批渲染，:func:`splatax.ops.rasterize_3dgs` 每次调用最多接受 8 个通道。

训练时，该模式为每个高斯额外占用 44 字节显存，使用 ``absgrad`` 时为 52 字节。在 RTX 5090 上，它使训练步的耗时在 Mip-NeRF 360 的 Counter（120 万个高斯）上增加约 9%，在 Garden（430 万个高斯）上增加约 13%。

:class:`splatax.train.TrainConfig` 以 ``deterministic=True`` 提供该模式。训练时该模式覆盖相机位姿优化（``pose_opt``）、PPISP 色彩校正、深度损失（``depth_loss``）、``absgrad`` 以及每步多个相机的训练；相机梯度与融合 L1+SSIM 损失值在两种模式下均按固定顺序求和。双边网格（``post_processing="bilateral_grid"``）暂不支持。

在 GPU 上，XLA 还有两种做法会使各次运行的结果不同：``x[index]`` 这类数组查找的反向传播以随机顺序累加；编译时，XLA 对小规模的求和与矩阵乘法的几种实现计时，保留最快的一种，而它们的舍入不同。选项 ``xla_gpu_deterministic_ops`` 会关闭这两种做法。在该模式下，``train_step`` 以及在 ``jax.jit`` 之外调用的 ``render`` 都使用该选项。编译自己的函数时，请把它传给 ``jax.jit``：

.. code-block:: python

   config = RenderConfig(sh_degree=3, deterministic=True)

   def loss(gaussians, cameras, target):
       return jnp.mean(jnp.abs(render(gaussians, cameras, config).rgb - target))

   gradient = jax.jit(jax.grad(loss), compiler_options={"xla_gpu_deterministic_ops": True})

JAX 只接受最外层 ``jax.jit`` 的编译选项。``nnx.jit`` 没有对应的参数，此时请在 JAX 启动前设置 ``XLA_FLAGS=--xla_gpu_deterministic_ops=true``。

逐位复现以相同的代码、相同的编译结果与相同型号的 GPU 为前提：``splatax``、JAX 或 XLA 的版本不同，可能改变程序其他部分的浮点运算顺序。

多个设备
--------

使用 ``RenderConfig(axis_name=...)`` 时，映射轴上的各个设备共同渲染所有高斯：每个设备保存一部分高斯，渲染自己的相机。设备之间交换各自能看到的高斯，梯度则回到存放该高斯的设备。请在 ``jax.shard_map`` 或 ``jax.pmap`` 中调用 ``render``：

.. code-block:: python

   from jax.sharding import Mesh, PartitionSpec

   mesh = Mesh(jax.devices(), ("gpus",))
   shards = PartitionSpec("gpus")

   @jax.jit
   @partial(jax.shard_map, mesh=mesh, in_specs=shards, out_specs=shards)
   def render_all(gaussians, viewmats, Ks):
       cameras = Cameras(viewmats, Ks, width=1280, height=720)
       return render(gaussians, cameras, RenderConfig(axis_name="gpus")).rgb

   images = render_all(gaussians, viewmats, Ks)  # 数量须能被设备数整除

在多台机器上运行的程序需要先调用 ``jax.distributed.initialize()``。
