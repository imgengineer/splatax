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

.. autofunction:: save

.. autofunction:: to_bytes

.. autofunction:: load_ply

.. autofunction:: save_png

.. autofunction:: load_png

训练状态（包含优化器）由 :func:`splatax.train.save_checkpoint` 保存。
