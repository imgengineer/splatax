Data Conventions
================

.. currentmodule:: splatax

This page documents the coordinate, tensor layout, backend dispatch, and data-loading
conventions used throughout ``splatax``.

Rotation Convention
-------------------

Rotations are represented as 4-element unit quaternions in scalar-first order
:math:`q = (w, x, y, z)` (unnormalized inputs are normalized internally by projection
kernels). The corresponding :math:`3 \times 3` :math:`SO(3)` rotation matrix is:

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

Note that :class:`splatax.io_manager.ColmapDataset` exposes both ``viewmat`` (``w2c``)
and ``camtoworld`` (``c2w = inv(w2c)``) on every sample.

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
OpenCV / 3DGS convention). Supported camera models include:

* ``"pinhole"`` (standard perspective + optional OpenCV radial/tangential distortion under 3DGUT),
* ``"ortho"`` (orthographic projection),
* ``"fisheye"`` (OpenCV equidistant fisheye),
* ``"ftheta"`` (NVIDIA F-Theta polynomial distortion for autonomous driving),
* ``"lidar"`` (row-offset structured spinning LiDAR with per-ray rolling shutter).

Tensor Shapes: Unpacked vs. Packed
----------------------------------

* **Unpacked** (``packed=False``, the default of :func:`rasterization_2dgs` and
  :class:`splatax.training.TrainConfig`): Intermediate projection outputs have dense
  shape ``[..., C, N, ...]`` (camera batch :math:`C`, total Gaussians :math:`N`). This
  layout suits single-view or small-batch training under ``@jax.jit`` with static shapes.
* **Packed** (``packed=True``, the default of :func:`rasterization`): Projection outputs are
  compacted to ``[nnz, ...]`` visible ``(camera, gaussian)`` pairs indexed by ``camera_ids``
  and ``gaussian_ids``, significantly reducing intermediate memory for large multi-camera
  batches.
* **Colors & Spherical Harmonics**:

  * Direct RGB / N-D features (``sh_degree=None``): ``[N, D]`` or ``[C, N, D]``.
  * Spherical harmonics (``sh_degree=0..4``): ``[N, K, 3]`` with
    :math:`K \ge (\text{sh\_degree} + 1)^2`, or a split tuple
    ``(sh0, shN)`` where ``sh0`` is ``[N, 1, 3]`` and ``shN`` is ``[N, K-1, 3]``
    (zero concatenation copy on the Pallas Mosaic GPU and CuTe DSL fast paths).

* **Splats Parameter Dictionary**: Strategies (:class:`DefaultStrategy`,
  :class:`MCMCStrategy`), :class:`splatax.training.Trainer`, and :class:`PngCompression`
  operate on a mapping of ``flax.nnx.Param`` (or JAX ``Array``) with keys:

  * ``means``: ``[N, 3]`` float32 3D centers,
  * ``scales``: ``[N, 3]`` float32 **log-scales** (activated via ``jnp.exp`` before rendering),
  * ``quats``: ``[N, 4]`` float32 ``wxyz`` quaternions,
  * ``opacities``: ``[N]`` float32 **logit-opacities** (activated via ``jax.nn.sigmoid``),
  * ``sh0``: ``[N, 1, 3]`` float32 DC SH coefficients,
  * ``shN``: ``[N, (D+1)^2 - 1, 3]`` float32 higher-order SH coefficients.

Three-Tier Execution Backend
----------------------------

``splatax`` dispatches every differentiable operator through a three-tier backend stack
controlled by the ``SPLATAX_BACKEND`` environment variable:

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - Value
     - Backend
     - Behavior
   * - ``auto`` *(default)*
     - Pallas → CuTe DSL → JAX
     - Uses Pallas Mosaic GPU exclusively on Hopper/Blackwell (``sm_90+``) GPUs, CuTe DSL exclusively on pre-Hopper NVIDIA GPUs, and Pure JAX on CPU or ``float64`` (no per-op cross-GPU fallback; both GPU backends cover the complete operator set).
   * - ``pallas``
     - JAX Pallas Mosaic GPU
     - Forces Pallas Mosaic GPU kernels (``splatax.pallas``).
   * - ``cute``
     - NVIDIA CUTLASS CuTe DSL
     - Forces CuTe DSL kernels (``splatax.kernels``) on CUDA GPUs.
   * - ``jax``
     - Pure JAX Reference
     - Portable XLA reference (``splatax._impl``), supports CPU and ``float64``.

Grain Data Loading & Memory Placement
-------------------------------------

Training data pipelines across :func:`splatax.data.training_frame_dataloader`,
:meth:`splatax.io_manager.ColmapDataset.to_grain_dataloader`, ``Trainer``,
``simple_trainer.py``, and ``eval_m360.py`` combine ``grain.samplers.IndexSampler``
(wrapped with :class:`splatax.data.OffsetIndexSampler` for exact ``start_step`` resume)
and ``grain.DataLoader``:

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
