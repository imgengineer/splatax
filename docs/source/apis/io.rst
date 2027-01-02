文件
====

.. py:module:: splatax.io

:mod:`splatax.io` 读写 :class:`~splatax.Gaussians`。PLY 文件采用 3DGS 原始代码的格式，常见的查看器都能读取。

.. code-block:: python

   from splatax import io

   io.save("splats.ply", gaussians)
   io.save("splats.compressed.ply", gaussians, format="ply_compressed")
   io.save("splats.splat", gaussians, format="splat")
   gaussians = io.load_ply("splats.ply")  # 压缩文件也可以

   # 100 万个高斯约占 16.5 MB，而不是 236 MB
   io.save_png("compressed", gaussians)
   gaussians, extras = io.load_png("compressed")

比较模型大小时，可以分别查看 PLY 头中的 ``element vertex`` 行数和文件字节数。
标准 PLY 保留有限值的高斯。PlayCanvas 的 ``ply_compressed`` 会量化参数，并在导出时
去除不透明度小于或等于 1/255 的高斯。重新载入后，高斯数和渲染结果都可能略有变化。

:func:`load_ply` 与 ``splatax-view`` 也能读取 InstantGS 的 PLY 文件。文件中高阶球谐系数的每一列每 32 个高斯共用一个指数，读取时还原为 ``float32``。用 :func:`save` 再次保存时，默认写出标准 3DGS PLY。

PLY 文件只保存模型。渲染 InstantGS 模型时，可用 ``RenderConfig(eps2d=0.1, near=0.2)`` 对齐其滤波方差和近裁剪距离。两个渲染器选取高斯覆盖的瓦片的方式仍有差别。

要对比两种渲染器的结果，在 InstantGS 中用 ``--eval`` 训练并运行 ``render.py`` 后，在 splatax 仓库中运行以下命令。脚本逐张核对验证图像，用相同的 PSNR、SSIM 和 LPIPS 计算方法评测 InstantGS 保存的 PNG 和 splatax 重新渲染的图像。需要预训练的 LPIPS 权重。

.. code-block:: bash

   python examples/benchmarks/eval_instantgs.py /path/to/output/counter --output counter.json

在原始 COLMAP 坐标系下训练的另一个模型可用 ``--splatax-ply splats.ply`` 一起评测。比较 8 位图像时，查看 ``instantgs_png`` 和 ``splatax_ply_u8``。其中 ``instantgs_ply_u8`` 是 splatax 用默认设置重渲染 InstantGS 模型的结果。去掉 ``_u8`` 后的两项使用舍入前的浮点图像。

.. autofunction:: save

.. autofunction:: to_bytes

.. autofunction:: load_ply

.. autofunction:: save_png

.. autofunction:: load_png

训练状态（包含优化器）由 :func:`splatax.train.save_checkpoint` 保存。
