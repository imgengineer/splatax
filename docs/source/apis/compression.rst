Compression & Export
====================

.. currentmodule:: splatax

``splatax`` provides compression and standard PLY / SPLAT export APIs matching upstream
``gsplat``. Using :class:`PngCompression`, 1 million Gaussians (~236 MB uncompressed)
compress to ~16.5 MB via Morton sorting (:func:`sort_splats`), K-means SH codebook
quantization, and lossless 2D PNG packing.

Example Usage
-------------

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

   # PNG compression
   compressor = PngCompression()
   compressor.compress("results/compressed", splats)
   splats_restored = compressor.decompress("results/compressed")

   # Standard .ply or .splat export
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

API Reference
-------------

.. autoclass:: PngCompression
   :members:

.. autofunction:: sort_splats

.. autofunction:: export_splats

.. autofunction:: load_ply_to_splats
