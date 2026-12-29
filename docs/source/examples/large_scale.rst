大场景与高帧率推理
==================

.. currentmodule:: splatax

:mod:`splatax.inference` 渲染单个相机，不计算梯度，其设计受 `HiGS（Hierarchically Tiled Gaussian Splatting） <https://research.nvidia.com/labs/sil/projects/higs/>`_ 启发。

工作原理
--------

* **紧凑的高斯**：:func:`splatax.inference.pack` 以 ``float32`` 存储位置，以 ``float16`` 存储旋转、尺度与不透明度；球谐系数用 ``float16``，3 阶时也可以压缩到每个高斯 32 或 16 字节（``sh_compression="32b"`` 或 ``"16b"``，YCoCg）。
* **在寄存器中解码**：两个 GPU 后端的核函数都在寄存器中解码系数，并且不读取图像之外的高斯的系数。
* **两级剔除**：核函数先用 16×16 的瓦片剔除高斯，再用瓦片中更小的部分剔除：Pallas 后端用 4×4 的像素块，CuTe 后端在 ``tile_size=8`` 时用 8×8 的部分。它们直接写出 ``float16`` 图像。
* **超过 1,600 FPS**：在 NVIDIA RTX 5090 上以 720p 渲染 100 万个高斯（``32b`` / ``16b`` SH3），Pallas 后端达到 **1,570 / 1,607 FPS**\ （``tile_size=16``）与 **1,569 / 1,606 FPS**\ （``tile_size=8``）。同一 GPU 上，``gsplat 1.6.0`` 的 ``GaussianInferenceRenderer`` 在 ``tile_size=16`` 时为 1,277 / 1,311 FPS，在 ``tile_size=8`` 时为 1,726 / 1,794 FPS。各分辨率与压缩方式的完整数据见 :doc:`../tests/profile`。

Python API 示例
---------------

.. code-block:: python

   from splatax import Cameras, RenderConfig, inference, io

   packed = inference.pack(io.load_ply("splats.ply"), sh_compression="32b")
   cameras = Cameras(viewmat[None], K[None], width=1280, height=720)
   out = inference.render(packed, cameras, RenderConfig(tile_size=16))
   out.rgbt  # (1, 720, 1280, 4)，float16：颜色与透射率

运行推理示例与实时查看器
------------------------

.. code-block:: bash

   # 对比 none / 32b / 16b 三种 SH3 压缩方式的画质与速度
   uv run python examples/sample_inference.py --sh_compression 32b

   # 以压缩推理模式启动交互式 Viser 查看器
   uv run python examples/simple_viewer.py \
       --ply /path/to/splats.ply --mode inference --sh_compression 32b

在多个 GPU 上渲染
-----------------

一个 GPU 放不下的场景可以分布到多个 GPU：在 ``jax.shard_map`` 中使用 ``RenderConfig(axis_name=...)`` 时，每个设备保存一部分高斯，渲染自己的相机。设备之间只交换相机能看到的高斯，``radius_clip`` 会略去在图像中过小的高斯。示例见 :doc:`../apis/rendering`。
