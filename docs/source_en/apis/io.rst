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

For size comparisons, check both the ``element vertex`` count in the PLY header and the file size
in bytes. Standard PLY keeps all Gaussians with finite values. The PlayCanvas format
``ply_compressed`` quantizes parameters and omits Gaussians with opacity at or below 1/255.
The number of Gaussians and the rendered images can both change on reloading.

:func:`load_ply` and ``splatax-view`` also read InstantGS PLY files. Each column of higher-order
spherical harmonic coefficients shares an exponent across 32 Gaussians. The reader restores
the coefficients as ``float32``. By default, :func:`save` writes a standard 3DGS PLY file.

The PLY file stores only the model. When rendering an InstantGS model, use
``RenderConfig(eps2d=0.1, near=0.2)`` to match its filter variance and near plane.
The two renderers still differ in how they select the tiles covered by each Gaussian.

To compare the renderers, train with ``--eval`` and run ``render.py`` in InstantGS. Then run the
following command in the splatax repository. The script checks each reference image and uses
the same PSNR, SSIM and LPIPS implementations for the PNGs saved by InstantGS and the images
rendered from the PLY by splatax. It requires pretrained LPIPS weights.

.. code-block:: bash

   python examples/benchmarks/eval_instantgs.py /path/to/output/counter --output counter.json

Pass ``--splatax-ply splats.ply`` to include another model trained in the original COLMAP
coordinates. For an 8-bit comparison, use ``instantgs_png`` and ``splatax_ply_u8``.
``instantgs_ply_u8`` scores the InstantGS model rendered with the splatax defaults.
The two PLY entries without ``_u8`` use the floating-point images before rounding.

.. autofunction:: save

.. autofunction:: to_bytes

.. autofunction:: load_ply

.. autofunction:: save_png

.. autofunction:: load_png

:func:`splatax.train.save_checkpoint` saves the state of a training, with the optimizer.
