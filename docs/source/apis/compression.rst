压缩与导出
==========

.. py:module:: splatax.compression

.. currentmodule:: splatax

``splatax`` 提供码本压缩与标准 PLY / SPLAT 导出接口。使用 :class:`PngCompression`，通过莫顿排序（:func:`sort_splats`）、K-means 球谐码本量化与无损二维 PNG 打包，100 万高斯（未压缩约 236 MB）可压缩至约 16.5 MB。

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

序列化辅助函数
--------------

.. py:module:: splatax.exporter

:mod:`splatax.exporter` 还提供将高斯序列化为 PLY、压缩 PLY 与 SPLAT 字节流的底层函数，以及这些函数所使用的莫顿排序与位打包辅助函数。

.. autofunction:: splat2ply_bytes

.. autofunction:: splat2ply_bytes_compressed

.. autofunction:: splat2splat_bytes

.. autofunction:: sh2rgb

.. autofunction:: part1by2_vec

.. autofunction:: encode_morton3_vec

.. autofunction:: sort_centers

.. autofunction:: pack_unorm

.. autofunction:: pack_111011

.. autofunction:: unpack_111011

.. autofunction:: pack_8888

.. autofunction:: unpack_8888

.. autofunction:: pack_rotation

.. autofunction:: unpack_rotation
