Rendering
=========

.. py:module:: splatax

:func:`~splatax.render` turns :class:`Gaussians` and :class:`Cameras` into images. It is a pure
function of immutable pytrees, so ``jax.jit``, ``jax.grad`` and ``jax.vmap`` apply to it as to any
other JAX function. :class:`RenderConfig` holds the settings that are fixed at compile time.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from splatax import Cameras, Gaussians, RenderConfig, render

   gaussians = Gaussians.from_points(points, rgb, sh_degree=3)
   cameras = Cameras(viewmats, Ks, width=1280, height=720)

   out = render(gaussians, cameras, RenderConfig(depth="expected"))
   out.rgb    # (C, 720, 1280, 3)
   out.alpha  # (C, 720, 1280, 1)
   out.depth  # (C, 720, 1280, 1)

   def loss_fn(gaussians):
       return jnp.mean(jnp.abs(render(gaussians, cameras).rgb - images))

   loss, grads = jax.value_and_grad(loss_fn)(gaussians)  # grads is a Gaussians as well

.. autofunction:: render

Gaussians
---------

.. autoclass:: Gaussians
   :members: create, from_points, scales, opacities, rgb, num_gaussians, sh_degree

.. autoclass:: ActivatedGaussians

Settings and Results
--------------------

.. autoclass:: RenderConfig
   :members: uses_ut, tile_size_for

.. autoclass:: RenderOutput

.. py:module:: splatax.rendering

.. autoclass:: RenderInfo

.. currentmodule:: splatax

Methods
-------

3DGS
^^^^

Given a set of 3D Gaussians parameterized by means :math:`\mu \in \mathbb{R}^3`,
covariances :math:`\Sigma \in \mathbb{R}^{3 \times 3}`, colors :math:`c`, and opacities
:math:`o`, ``method="3dgs"`` projects each Gaussian onto the image plane to obtain 2D means
:math:`\mu' \in \mathbb{R}^2` and 2D covariances :math:`\Sigma' \in \mathbb{R}^{2 \times 2}`,
lists the visible Gaussians of each tile in the order of their depths :math:`z`, and
alpha-composites the pixels of the tile :cite:p:`kerbl3Dgaussians,zwicker2002ewa`.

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

2DGS
^^^^

In 2D Gaussian Splatting :cite:p:`huang20242dgs`, ``method="2dgs"``, each surfel is defined by a
center :math:`\mu \in \mathbb{R}^3`, two principal tangent vectors forming the first two columns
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

``normals=True``, ``distortion=True`` and ``median_depth=True`` render the maps that the
regularization of 2DGS and mesh extraction use. :func:`splatax.ops.depth_to_normals` computes the
normals of a depth map.

3DGUT
^^^^^

``method="3dgut"`` projects the Gaussians with the unscented transform and evaluates each of them in
3D along the ray of the pixel :cite:p:`wu20253dgut`. It renders every camera model: lens and
windshield distortion, rolling shutters, spinning LiDARs, and rays of your own (``Cameras.rays``).

Cameras
-------

.. autoclass:: Cameras
   :members: from_lidar, num_cameras, is_plain_pinhole, validate

.. py:module:: splatax.cameras

:mod:`splatax.cameras` describes the lenses, shutters and LiDARs that :class:`~splatax.Cameras`
takes. :mod:`splatax.sensors` computes with them.

.. autodata:: CameraModel

.. autoclass:: ShutterType

.. autoclass:: FThetaLens

.. autoclass:: FThetaPolynomialType

.. autoclass:: WindshieldDistortion

.. autoclass:: UnscentedTransform
   :members: weights

.. autoclass:: SpinningLidar
   :members:

.. autoclass:: SpinningDirection

.. autoclass:: FOV
   :members:

.. autoclass:: LidarTiling
   :members:

.. currentmodule:: splatax

.. _jit-contract:

Compilation and Memory
----------------------

Outside ``jax.jit``, :func:`~splatax.render` compiles itself and keeps the compiled function for
further calls with the same settings and shapes. JAX fixes the sizes of all arrays at compile time,
but the number of (tile, Gaussian) pairs depends on the view. The first call therefore counts the
pairs and reserves memory for at least 1.5 times as many, so that similar views can use the same
function. A later view that needs more is rendered again with more memory, so no pairs are missing
from the result.

With the Pallas backend, the function waits only until the pairs are counted, not until the image is
ready. The next view can then start while the GPU still renders this one. As with other functions of
JAX, use ``jax.block_until_ready`` to measure the time of a view. The other backends wait for the
image.

Inside ``jax.jit``, the values are unknown, and ``RenderConfig.max_intersections`` fixes the memory
in advance. ``None`` reserves 32 pairs for each Gaussian and camera, 64 with tiles of 4 or 8 pixels,
but at least 8192 and at most the number of all possible pairs. Pairs beyond that are dropped, which
the result reports:

- ``overflow``: whether pairs were dropped.
- ``required_intersections``: the ``max_intersections`` that holds all pairs. The largest possible
  value is ``2**30``. A result of ``2**30 + 1`` means that the view needs more than that.

``RenderConfig`` is a static argument, so a call with another value compiles the function again:

.. code-block:: python

   import dataclasses
   from functools import partial

   @partial(jax.jit, static_argnames="config")
   def loss_and_grads(gaussians, cameras, images, config):
       def loss_fn(gaussians):
           out = render(gaussians, cameras, config)
           return jnp.mean(jnp.abs(out.rgb - images)), out

       (loss, out), grads = jax.value_and_grad(loss_fn, has_aux=True)(gaussians)
       return loss, grads, out.overflow, out.required_intersections

   config = RenderConfig(max_intersections=1 << 20)
   while True:
       loss, grads, overflow, required = loss_and_grads(gaussians, cameras, images, config)
       if not overflow:
           break
       # Powers of two, so that similar views share a compiled function
       config = dataclasses.replace(config, max_intersections=1 << int(required - 1).bit_length())

Reading ``overflow`` waits for the device. :func:`splatax.train.train_step` therefore collects it on
the device and reads it only now and then. If steps have dropped pairs, it emits a
``RuntimeWarning`` and reserves more memory for the next ones. The steps before are not repeated.

.. _deterministic-gradients:

Reproducible Gradients
----------------------

By default, the 3DGS backward pass adds each Gaussian's per-tile gradient contributions with
floating-point atomics. The order of these additions depends on GPU scheduling, so two runs on
identical inputs return gradients that differ in the last bits, and optimizers such as Adam
amplify the differences over the course of training. With ``RenderConfig(deterministic=True)``, the
GPU adds 64-bit integers, whose sum does not depend on the order, so repeated runs return
bitwise-identical gradients. The forward pass is deterministic in both modes, and the gradients of
the two modes agree to within float32 rounding.

The mode runs on the Pallas backend (float32 on GPUs of compute capability 9.0 or higher) and on
the pure JAX backend on CPU. Its scope is as follows:

- Each call renders the cameras of one scene. With several cameras, the projection and the
  evaluation of the spherical harmonics run once per camera, so that the gradient terms of each
  Gaussian from different cameras are added in a fixed order.
- It needs ``method="3dgs"`` with the default projection, and does not go together with
  ``axis_name``.
- On the GPU, ``tile_size`` must be 16. Images with many channels are rendered in passes of 8
  channels, and :func:`splatax.ops.rasterize_3dgs` accepts at most 8 channels per call.

In training, the mode needs 44 bytes of additional GPU memory for each Gaussian, or 52 bytes with
``absgrad``. On an RTX 5090, a training step takes about 9% longer on Counter (1.2M Gaussians) and
13% longer on Garden (4.3M Gaussians) of Mip-NeRF 360.

:class:`splatax.train.TrainConfig` exposes the mode as ``deterministic=True``. Training with
it covers camera pose optimization (``pose_opt``), the PPISP color correction, the depth loss
(``depth_loss``), ``absgrad`` and steps with several cameras. Camera gradients and fused L1+SSIM loss
values are summed in a fixed order in either mode. The bilateral grid
(``post_processing="bilateral_grid"``) is not supported yet.

Two habits of XLA also make runs on a GPU differ. The backward pass of an array lookup such as
``x[index]`` adds in random order, and while XLA compiles, it times several implementations of small
sums and matrix products and keeps the fastest, although they round differently. The option
``xla_gpu_deterministic_ops`` turns both off. ``train_step``, and ``render`` outside ``jax.jit``, use
it in this mode. Pass it to ``jax.jit`` for functions of your own:

.. code-block:: python

   config = RenderConfig(sh_degree=3, deterministic=True)

   def loss(gaussians, cameras, target):
       return jnp.mean(jnp.abs(render(gaussians, cameras, config).rgb - target))

   gradient = jax.jit(jax.grad(loss), compiler_options={"xla_gpu_deterministic_ops": True})

JAX accepts such options only for the outermost ``jax.jit``. ``nnx.jit`` has no argument for them. Set
``XLA_FLAGS=--xla_gpu_deterministic_ops=true`` before JAX starts there.

Bitwise reproducibility presumes the same code, the same compiled program and the same GPU
model: another version of ``splatax``, JAX or XLA can change the order of floating-point
operations elsewhere in the program.

Several Devices
---------------

With ``RenderConfig(axis_name=...)``, the devices of a mapped axis render all Gaussians together:
each device holds some of the Gaussians and renders its own cameras. The devices exchange the
Gaussians that they see, and gradients go back to where a Gaussian is stored. Call ``render``
inside ``jax.shard_map`` or ``jax.pmap``:

.. code-block:: python

   from jax.sharding import Mesh, PartitionSpec

   mesh = Mesh(jax.devices(), ("gpus",))
   shards = PartitionSpec("gpus")

   @jax.jit
   @partial(jax.shard_map, mesh=mesh, in_specs=shards, out_specs=shards)
   def render_all(gaussians, viewmats, Ks):
       cameras = Cameras(viewmats, Ks, width=1280, height=720)
       return render(gaussians, cameras, RenderConfig(axis_name="gpus")).rgb

   images = render_all(gaussians, viewmats, Ks)  # numbers divisible by the number of devices

Programs that run on several machines call ``jax.distributed.initialize()`` first.
