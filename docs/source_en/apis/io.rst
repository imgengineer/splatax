Files
=====

.. py:module:: splatax.io

:mod:`splatax.io` writes and reads :class:`~splatax.Gaussians`. PLY files have the layout of the
original 3DGS code, which common viewers read.

.. code-block:: python

   from splatax import io

   io.save("splats.ply", gaussians)
   io.save("splats.compressed.ply", gaussians, format="ply_compressed")
   io.save("splats.splat", gaussians, format="splat")
   gaussians = io.load_ply("splats.ply")  # or the compressed file

   # 1 million Gaussians take about 16.5 MB instead of 236 MB
   io.save_png("compressed", gaussians)
   gaussians, extras = io.load_png("compressed")

.. autofunction:: save

.. autofunction:: to_bytes

.. autofunction:: load_ply

.. autofunction:: save_png

.. autofunction:: load_png

:func:`splatax.train.save_checkpoint` saves the state of a training, with the optimizer.
