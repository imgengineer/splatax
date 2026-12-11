大规模场景与高帧率压缩推理
==========================

.. currentmodule:: splatax

``splatax`` 在 :mod:`splatax.experimental` 与 :mod:`splatax.scene` 中提供了专用的低延迟推理渲染栈，设计灵感源自 `HiGS (Hierarchically Tiled Gaussian Splatting) <https://research.nvidia.com/labs/sil/projects/higs/>`_。

架构亮点
--------

* **紧凑平面化与 FP16 打包**：:class:`splatax.scene.GaussianInferenceScene` 将高斯属性组织为平面化 FP32 ``means``、紧凑 FP16 ``(quat, scale, opacity)`` 与缓存的 SH3 比特流（``"none"`` FP16、``"32b"`` 或 ``"16b"`` YCoCg）。
* **零解包寄存器内解码**：Pallas Mosaic GPU（``splatax.pallas.inference_fused``）与 CuTe DSL（``splatax.kernels.inference_fused``）均在 GPU 寄存器内解码压缩 SH3 比特流，对视锥外被剔除的高斯完全跳过 SH 读取。
* **两级分层剔除**：当 ``tile_size=8`` 时，启用 ``16x16`` 宏瓦片 → ``4x(8x8)`` 子瓦片的精确凸二次包络剔除与逐 warp 早退机制，并输出 FP16 RGBT 图像帧。
* **1,740+ FPS 实时吞吐**：在 NVIDIA RTX 5090 上渲染 100 万高斯 @ 720p（``32b`` / ``16b`` SH3 压缩），``GaussianInferenceRenderer`` 在 Pallas Mosaic GPU 上可达 **1,676 / 1,702 FPS**\ （``tile_size=16``）与 **1,721 / 1,741 FPS**\ （``tile_size=8``），其中 ``tile_size=16`` 明显高于同一 GPU 上 ``gsplat 1.6.0`` ``GaussianInferenceRenderer`` 的实测值（1,277 / 1,311 FPS），``tile_size=8`` 接近其 1,726 / 1,794 FPS。完整多分辨率与压缩档位实测数据见 :doc:`../tests/profile`。

Python API 示例
---------------

.. code-block:: python

   from splatax.scene import GaussianInferenceScene
   from splatax.experimental.render import GaussianInferenceRenderer

   inf_scene = GaussianInferenceScene.from_gaussian_tensors(
       means=means,
       quats=quats,
       scales=scales,
       opacities=opacities,
       colors=sh_coeffs,
       sh_degree=3,
       sh_compression="32b",  # "none" | "32b" | "16b"
       id="scene",
   )

   with GaussianInferenceRenderer(inf_scene, tile_size=16) as renderer:
       ret = renderer.render(viewmat=viewmat, K=K, width=1280, height=720)
       frame_rgbt_fp16 = ret.frame  # [1, H, W, 4] float16 RGBT

运行推理示例与实时查看器
------------------------

.. code-block:: bash

   # 对比 none / 32b / 16b SH3 压缩画质与帧率
   uv run python examples/sample_inference.py --sh_compression 32b

   # 以压缩推理模式启动交互式 Viser 实时查看器
   uv run python examples/simple_viewer.py \
       --ply /path/to/splats.ply --mode inference --sh_compression 32b

多卡分布式渲染
--------------

面对超过单卡显存的千万级高斯大场景，可向 :func:`rasterization` 传入 ``distributed=True``\ （详见 :mod:`splatax.distributed`），跨 JAX 设备 / 进程分片高斯，并使用可微的变长 ``all_to_all_tensor_list`` 通信与 ``radius_clip`` 远景剔除。
