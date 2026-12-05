压缩与导出
==========

.. currentmodule:: splatax

``splatax`` 提供高压缩比码本压缩与标准 PLY / SPLAT 导出接口。使用 :class:`PngCompression`，通过莫顿排序（:func:`sort_splats`）、K-means 球谐码本量化与无损二维 PNG 打包，100 万高斯（未压缩约 236 MB）可压缩至约 16.5 MB。

使用示例
--------

.. code-block:: python

   from splatax import PngCompression, export_splats, load_ply_to_splats

   splats = {
       "means": means,         # [N, 3]
       "scales": log_scales,   # [N, 3]
       "quats": quats,         # [N, 4]
       "opacities": logit_opa, # [N]
       "sh0": sh0,             # [N, 1, 3]
       "shN": shN,             # [N, K-1, 3]
   }

   # PNG 码本压缩与解压
   compressor = PngCompression()
   compressor.compress("results/compressed", splats)
   splats_restored = compressor.decompress("results/compressed")

   # 导出标准 .ply 或 .splat 文件
   export_splats(
       means=splats["means"],
       scales=splats["scales"],
       quats=splats["quats"],
       opacities=splats["opacities"],
       sh0=splats["sh0"],
       shN=splats["shN"],
       format="ply",
       save_to="results/splats.ply",
   )
   loaded = load_ply_to_splats("results/splats.ply")

API 参考
--------

.. autoclass:: PngCompression
   :members:

.. autofunction:: sort_splats

.. autofunction:: export_splats

.. autofunction:: load_ply_to_splats
