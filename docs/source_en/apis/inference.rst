Fast Inference
==============

.. py:module:: splatax.inference

:func:`splatax.inference.render` renders one pinhole camera without gradients. It reads Gaussians
from a compact form: positions in ``float32``, the other attributes in ``float16`` or, for the
spherical harmonics of degree 3, in 32 or 16 bytes for each Gaussian. The GPU kernels decode them
in registers. The design follows
`HiGS (Hierarchically Tiled Gaussian Splatting)
<https://research.nvidia.com/labs/sil/projects/higs/>`_.

.. code-block:: python

   from splatax import Cameras, RenderConfig, inference, io

   packed = inference.pack(io.load_ply("splats.ply"), sh_compression="32b")
   cameras = Cameras(viewmats, Ks, width=1280, height=720)  # one camera

   out = inference.render(packed, cameras, RenderConfig(tile_size=16))
   out.rgbt  # (1, 720, 1280, 4), float16: colors and transmittance

.. autofunction:: pack

.. autofunction:: render

.. autoclass:: PackedGaussians
   :members: num_gaussians

.. autoclass:: InferenceOutput

Moving Cameras
--------------

As :ref:`explained for splatax.render <jit-contract>`, ``inference.render`` checks that no
(tile, Gaussian) pair of an image is missing. With the Pallas backend, it waits only until the pairs
are counted, so the frames of a moving camera overlap on the device. The CuTe backend waits for each
image. For frames that overlap there as well, fix the memory with ``RenderConfig.max_intersections``,
and check several frames at once:

.. code-block:: python

   config = RenderConfig(tile_size=16, max_intersections=1 << 22)
   outputs = [inference.render(packed, view, config) for view in views]

   frames = [
       inference.render(packed, view, RenderConfig(tile_size=16)).rgbt if overflow else out.rgbt
       for view, out, overflow in zip(views, outputs, jax.device_get([o.overflow for o in outputs]))
   ]
