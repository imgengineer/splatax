快速推理
========

.. py:module:: splatax.inference

:func:`splatax.inference.render` 渲染单个针孔相机，不计算梯度。它读取紧凑格式的高斯：位置为 ``float32``，其他属性为 ``float16``；3 阶球谐系数还可以压缩到每个高斯 32 或 16 字节。GPU 核函数在寄存器中解码。该设计参考了 `HiGS（Hierarchically Tiled Gaussian Splatting） <https://research.nvidia.com/labs/sil/projects/higs/>`_。

.. code-block:: python

   from splatax import Cameras, RenderConfig, inference, io

   packed = inference.pack(io.load_ply("splats.ply"), sh_compression="32b")
   cameras = Cameras(viewmats, Ks, width=1280, height=720)  # 一个相机

   out = inference.render(packed, cameras, RenderConfig(tile_size=16))
   out.rgbt  # (1, 720, 1280, 4)，float16：颜色与透射率

.. autofunction:: pack

.. autofunction:: render

.. autoclass:: PackedGaussians
   :members: num_gaussians

.. autoclass:: InferenceOutput

连续移动的相机
--------------

与 :ref:`splatax.render <jit-contract>` 一样，``inference.render`` 会确认每张图像没有缺少（瓦片，高斯）相交对。使用 Pallas 后端时，它只等到相交对数完，因此移动相机的各帧会在设备上首尾相接。CuTe 后端会等待每张图像算完。如果希望那里的各帧也连续排队执行，可以用 ``RenderConfig.max_intersections`` 固定显存，再一次检查若干帧：

.. code-block:: python

   config = RenderConfig(tile_size=16, max_intersections=1 << 22)
   outputs = [inference.render(packed, view, config) for view in views]

   frames = [
       inference.render(packed, view, RenderConfig(tile_size=16)).rgbt if overflow else out.rgbt
       for view, out, overflow in zip(views, outputs, jax.device_get([o.overflow for o in outputs]))
   ]
