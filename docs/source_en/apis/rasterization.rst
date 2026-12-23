Rasterization
=============

.. py:module:: splatax

3DGS
----

Given a set of 3D Gaussians parameterized by means :math:`\mu \in \mathbb{R}^3`,
covariances :math:`\Sigma \in \mathbb{R}^{3 \times 3}`, colors :math:`c`, and opacities
:math:`o`, ``splatax`` projects each Gaussian onto the image plane to obtain 2D means
:math:`\mu' \in \mathbb{R}^2` and 2D covariances :math:`\Sigma' \in \mathbb{R}^{2 \times 2}`,
bins and sorts visible tile-Gaussian intersections by depth :math:`z`, and alpha-composites
pixels per tile :cite:p:`kerbl3Dgaussians,zwicker2002ewa`.

Each 3D covariance is parameterized by a scaling matrix
:math:`S = \text{diag}(\mathbf{s}) \in \mathbb{R}^{3 \times 3}` and a rotation matrix
:math:`R \in SO(3)` represented by a unit quaternion :math:`q = (w, x, y, z)`:

.. math::

   \Sigma = R S S^T R^T

The perspective projection Jacobian :math:`J` maps 3D camera-space covariances to 2D
screen space:

.. math::

   J = \begin{bmatrix}
       f_x / z & 0       & -f_x x / z^2 \\
       0       & f_y / z & -f_y y / z^2 \\
       0       & 0       & 0
   \end{bmatrix},
   \qquad
   \Sigma' = J W \Sigma W^T J^T

where :math:`[W \mid t]` is the world-to-camera transformation and :math:`f_x, f_y` are
the camera focal lengths.

.. autofunction:: rasterization

.. _jit-contract:

Tracing with ``jax.jit``
^^^^^^^^^^^^^^^^^^^^^^^^

:func:`rasterization` and :func:`rasterization_2dgs` can be traced by ``jax.jit``, alone or
around ``jax.value_and_grad``, with two rules that follow from JAX requiring static shapes.

**Pass** ``packed=False``. ``packed=True`` (the default of :func:`rasterization`, matching
the ``gsplat 1.6.0`` API) returns only the visible Gaussians, so its output length depends on
the data. It works eagerly; under tracing it raises a ``ValueError`` asking for ``packed=False``.

**The tile-Gaussian intersection buffer has a static capacity.** Called eagerly with
``max_isects=None``, the buffer is sized exactly. Under tracing its capacity is
``max_isects``; left as ``None``, a backend heuristic allots 32 to 64 intersections per
projected Gaussian (``min(M * tiles, max(32 * M, 8192))`` on the GPU kernels at
``tile_size=16``, where ``M`` counts camera-Gaussian pairs). A view that needs more than
the capacity cannot be rendered completely: the intersections that do not fit are dropped.
The returned ``meta`` reports it:

- ``meta["isect_overflow"]``: boolean scalar, ``True`` when intersections were dropped.
- ``meta["max_isects_required"]``: integer scalar, the ``max_isects`` that holds every
  intersection of this input on the active backend. The largest supported ``max_isects`` is
  ``2**30``; the value ``2**30 + 1`` means that this view needs more.
- ``meta["pair_count"]``: the number of intersections actually rasterized.

``max_isects`` is a static argument, so recovery requires tracing again with a larger value:

.. code-block:: python

   def make_render(max_isects=None):
       @jax.jit
       def render(means, quats, scales, opacities, colors, viewmats, Ks):
           return rasterization(
               means, quats, scales, opacities, colors, viewmats, Ks, width, height,
               packed=False, max_isects=max_isects,
           )
       return render

   args = (means, quats, scales, opacities, colors, viewmats, Ks)
   renders, alphas, meta = make_render()(*args)
   if bool(meta["isect_overflow"]):
       renders, alphas, meta = make_render(int(meta["max_isects_required"]))(*args)

Reading the flag synchronizes with the device. :class:`splatax.training.Trainer` retains
overflow events and the required capacity on the device between checks. At the next check
it emits a ``RuntimeWarning`` and grows the buffer for subsequent steps. Earlier updates stand.

Evaluation, ``splatax-view`` and direct calls to ``GaussianInferenceRenderer.render()``
retry the current frame after growing the buffer. Inside an enclosing ``jax.jit``, return
the inference overflow metadata to the host and check it as shown above.

For a moving camera, queue a small batch before reading the overflow flags together.
Here ``renderer`` is a ``GaussianInferenceRenderer`` for a fixed scene and ``views`` is a
nonempty list of view matrices. Only overflowing views need the automatic retry path.

.. code-block:: python

   @jax.jit
   def render_view(vm, K):
       out = renderer.render(viewmat=vm, K=K, width=width, height=height)
       return out.frame, out.metadata.get("isect_overflow", False)

   frames, flags = zip(*(render_view(vm, K) for vm in views))
   frames = [
       renderer.render(viewmat=vm, K=K, width=width, height=height).frame if retry else frame
       for vm, frame, retry in zip(views, frames, jax.device_get(flags))
   ]

.. _deterministic-gradients:

Bitwise-Reproducible Gradients
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, the 3DGS backward pass adds each Gaussian's per-tile gradient contributions with
floating-point atomics. The order of these additions depends on GPU scheduling, so two runs on
identical inputs return gradients that differ in the last bits, and optimizers such as Adam
amplify the differences over the course of training. With ``deterministic=True`` (a ``splatax``
extension of :func:`rasterization` and :func:`rasterize_to_pixels`), each tile writes its
contribution to a row of its own and the rows of each Gaussian are summed in a fixed order, so
repeated runs return bitwise-identical gradients. The forward pass is deterministic in both
modes, and the gradients of the two modes agree to within float32 rounding.

The mode runs on the Pallas backend (float32 on GPUs of compute capability 9.0 or higher) and on
the pure JAX backend on CPU. Its scope is as follows:

- Each call renders the cameras of one scene, from inputs without leading batch dimensions (or
  with a batch size of 1). With several cameras, the projection and the spherical-harmonics
  evaluation run once per camera, so that the gradient terms of each Gaussian from different
  cameras are added in a fixed order.
- ``with_ut``, ``with_eval3d``, ``sparse_grad`` and ``distributed`` raise
  ``NotImplementedError``.
- On the GPU, ``tile_size`` must be 16, and :func:`rasterize_to_pixels` accepts at most 8
  channels per call; :func:`rasterization` splits wider features into chunks of 8 channels.

For C channels, the mode needs (8 + C) × 4 bytes of additional GPU memory per tile-Gaussian
intersection, 44 bytes for RGB, and 8 bytes more with ``absgrad=True``. On an RTX 5090, it adds
about 29% to a training step with 300,000 Gaussians at 1280×720 (1.14 ms to 1.47 ms). Training
Garden of Mip-NeRF 360 for 30k steps takes 172.8 s instead of 89.3 s.

:class:`splatax.training.TrainConfig` exposes the mode as ``deterministic=True``. Training with
it covers camera pose optimization (``pose_opt``), the PPISP post-processing module,
``absgrad`` and steps with several cameras; camera gradients and fused L1+SSIM loss values are
summed in a fixed order in either mode. The bilateral grid
(``post_processing='bilateral_grid'``) is not supported yet. On the GPU, the depth loss
(``depth_loss``) additionally requires ``XLA_FLAGS=--xla_gpu_deterministic_ops=true``, set before
JAX starts, because its backward pass is an XLA scatter-add.

Bitwise reproducibility presumes the same code, the same compiled program and the same GPU
model: another version of ``splatax``, JAX or XLA can change the order of floating-point
operations elsewhere in the program.

.. autoclass:: RendererConfig

.. autoclass:: RendererConfig_MixedBatch

.. autoclass:: RendererConfig_ParallelBatch

2DGS
----

In 2D Gaussian Splatting :cite:p:`huang20242dgs`, each surfel is defined by a center
:math:`\mu \in \mathbb{R}^3`, two principal tangent vectors forming the first two columns
of :math:`R \in SO(3)`, and tangential scales :math:`S = \text{diag}(s_u, s_v, 0)`.
Transforming from the local tangent plane :math:`(u, v)` to world space is given by:

.. math::

   H = \begin{bmatrix}
       R S & \mu \\
       0   & 1
   \end{bmatrix}

Ray-splat intersection expresses pixel :math:`p = (x, y)` as the intersection of two
homogeneous image planes :math:`h_x = (-1, 0, 0, x)^T` and :math:`h_y = (0, -1, 0, y)^T`
mapped into local surfel coordinates via :math:`(W H)^{-1}`:

.. math::

   u(p) = \frac{h_u^2 h_v^4 - h_u^4 h_v^2}{h_u^1 h_v^2 - h_u^2 h_v^1},
   \qquad
   v(p) = \frac{h_u^4 h_v^1 - h_u^1 h_v^4}{h_u^1 h_v^2 - h_u^2 h_v^1}

.. autofunction:: rasterization_2dgs

3DGUT / Eval3D Camera & Sensor Parameters
-----------------------------------------

Passing ``with_ut=True, with_eval3d=True`` to :func:`rasterization` activates Unscented
Transform projection and exact 3D Gaussian evaluation :cite:p:`wu20253dgut` for
non-pinhole lenses, external windshield distortion, rolling shutter, and spinning LiDAR.

.. autoclass:: UnscentedTransformParameters

.. autoclass:: FThetaCameraDistortionParameters

.. autoclass:: FThetaPolynomialType

.. autoclass:: BivariateWindshieldModelParameters

.. autoclass:: ExternalDistortionModelParameters

.. autoclass:: RollingShutterType

.. autodata:: CameraModel

.. autodata:: ExternalDistortionModelMeta

Spinning LiDAR Parameters
-------------------------

.. autoclass:: FOV

.. autoclass:: LidarTiling

.. autoclass:: SpinningDirection

.. autoclass:: RowOffsetStructuredSpinningLidarModelParameters

.. autoclass:: RowOffsetStructuredSpinningLidarModelParametersExt

.. autofunction:: compute_lidar_tiling

.. autofunction:: compute_lidar_angles_to_columns_map

Render Modes
------------

.. py:module:: splatax.rendering

:data:`RenderMode` and :data:`RasterizeMode` list the accepted values of the ``render_mode`` and
``rasterize_mode`` arguments of :func:`~splatax.rasterization`. The predicates in
:mod:`splatax.rendering` report which outputs a render mode produces.

.. autodata:: RenderMode

.. autodata:: RasterizeMode

.. autofunction:: render_mode_has_color

.. autofunction:: render_mode_has_hit_distance

.. autofunction:: render_mode_has_depth

.. autofunction:: render_mode_has_expected_depth

.. autofunction:: render_mode_has_depth_channel

.. autofunction:: render_mode_has_only_depth_channel

.. autofunction:: render_mode_has_only_color
