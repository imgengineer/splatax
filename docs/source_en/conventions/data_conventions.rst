Data Conventions
================

.. currentmodule:: splatax

Coordinate systems, array layouts and backends are the same throughout ``splatax``.

Rotation Convention
-------------------

Rotations are unit quaternions :math:`q = (w, x, y, z)` with the real part first, also in
:mod:`splatax.geometry` and :mod:`splatax.sensors`. Rendering normalizes the quaternions of the
Gaussians. The corresponding :math:`3 \times 3` :math:`SO(3)` rotation matrix is:

.. math::

   R = \begin{bmatrix}
       1 - 2(y^2 + z^2) & 2(xy - wz)       & 2(xz + wy)       \\
       2(xy + wz)       & 1 - 2(x^2 + z^2) & 2(yz - wx)       \\
       2(xz - wy)       & 2(yz + wx)       & 1 - 2(x^2 + y^2)
   \end{bmatrix}

View Matrix & Camera Coordinates
--------------------------------

The **view matrix** ``viewmats`` (:math:`W \in \mathbb{R}^{4 \times 4}`) is the
**world-to-camera** (``w2c``) rigid transformation mapping 3D world points
:math:`(x, y, z)_{\text{world}}` into OpenCV camera coordinates
:math:`(x, y, z)_{\text{cam}}` where:

* :math:`+X` points **right**,
* :math:`+Y` points **down**,
* :math:`+Z` points **forward** (positive depth in front of the camera).

The poses of :mod:`splatax.sensors` map from the sensor to the world instead.
``pose.inverse().matrix()`` is the view matrix of a camera.

Camera Intrinsics & Pixel Centers
---------------------------------

Camera intrinsics ``Ks`` (:math:`[C, 3, 3]`) follow the standard upper-triangular pinhole
convention:

.. math::

   K = \begin{bmatrix}
       f_x & 0   & c_x \\
       0   & f_y & c_y \\
       0   & 0   & 1
   \end{bmatrix}

Pixel centers sit at half-integer coordinates :math:`(u + 0.5, v + 0.5)` (standard
OpenCV / 3DGS convention). ``Cameras.model`` selects the projection:

* ``"pinhole"``: perspective, optionally with the radial and tangential distortion of OpenCV,
* ``"ortho"``: orthographic,
* ``"fisheye"``: equidistant fisheye of OpenCV,
* ``"ftheta"``: NVIDIA F-Theta polynomial,
* ``"lidar"``: spinning LiDAR, see :meth:`Cameras.from_lidar`.

Lens distortion, rolling shutters and LiDARs need ``RenderConfig(method="3dgut")``.

Array Shapes
------------

``N`` is the number of Gaussians and ``C`` the number of cameras. Leading dimensions ``...`` of the
Gaussians and cameras are batches of scenes. All scenes share cameras that have only ``C``.

.. list-table::
   :header-rows: 1
   :widths: 34 26 40

   * - Array
     - Shape
     - Meaning
   * - ``Gaussians.means``
     - ``(..., N, 3)``
     - Centers
   * - ``Gaussians.quats``
     - ``(..., N, 4)``
     - Rotations ``(w, x, y, z)``
   * - ``Gaussians.log_scales``
     - ``(..., N, 3)``
     - Logarithms of the standard deviations
   * - ``Gaussians.logit_opacities``
     - ``(..., N)``
     - Opacities before the sigmoid
   * - ``Gaussians.sh0``
     - ``(..., N, 1, 3)``
     - Constant spherical harmonics coefficients
   * - ``Gaussians.shN``
     - ``(..., N, K, 3)``
     - The other ones, with ``K = (degree + 1)**2 - 1``
   * - ``Cameras.viewmats``
     - ``(..., C, 4, 4)``
     - World-to-camera transforms
   * - ``Cameras.Ks``
     - ``(..., C, 3, 3)``
     - Intrinsics
   * - ``RenderOutput.rgb``
     - ``(..., C, H, W, 3)``
     - Colors
   * - ``RenderOutput.alpha``, ``depth``
     - ``(..., C, H, W, 1)``
     - Opacities and depths

:class:`Gaussians` stores the trained parameters, before their activations. :class:`ActivatedGaussians`
takes scales, opacities and colors as they are, for models with other parameterizations. Images have
the channels last everywhere, and colors are in ``[0, 1]``.

.. _backends:

Backends
--------

The environment variable ``SPLATAX_BACKEND`` selects the implementation of all operators:

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - Value
     - Backend
     - Behavior
   * - ``auto`` *(default)*
     - Chosen by the device
     - Pallas on Hopper and Blackwell GPUs (``sm_90+``), CuTe on older NVIDIA GPUs from Ampere
       (``sm_80``) on, and pure JAX on CPUs and for ``float64``. Operators of the two GPU backends
       are never mixed.
   * - ``pallas``
     - Pallas Mosaic GPU
     - Kernels for ``sm_90+``, part of JAX.
   * - ``cute``
     - NVIDIA CUTLASS CuTe DSL
     - Kernels for ``sm_80+``. They need the optional dependency ``cute``.
   * - ``jax``
     - Pure JAX
     - Reference for CPUs, GPUs and ``float64``.

The kernels compute in ``float32`` and cover tiles of up to 16 pixels and images of up to 64 channels.
Other calls take the pure JAX implementation. A function that ``jax.jit`` has compiled keeps the
backend it was compiled with.

Data Loading
------------

The images of a data set come through ``grain.samplers.IndexSampler``, wrapped in
:class:`splatax.data.OffsetIndexSampler` to continue at any step, and ``grain.DataLoader``.
:func:`splatax.data.training_frame_dataloader`, ``splatax-train`` and the examples share this:

* **Default streaming** (``cache_images=False``, ``worker_count=4``): Decodes images
  asynchronously across 4 worker processes via zero-copy shared memory, bypassing the
  Python GIL with **zero Host RAM image cache** and **zero GPU VRAM** spent storing
  dataset images.
* **Optional host caching** (``cache_images=True`` or ``"auto"``): Pre-decodes compact
  ``uint8`` RGB buffers into ``pinned_host`` memory (zero GPU VRAM) and serves them
  in-process (``worker_count=0``).

In both modes the image reaches the GPU as ``uint8`` and becomes ``float32 / 255`` there
(:func:`splatax.data.make_u8_to_f32_transfer`). The training loops read the loader through
:func:`splatax.data.prefetch_to_device`, which issues each image's copy one step early: the
copy then runs while the GPU computes the previous step instead of between two steps.
