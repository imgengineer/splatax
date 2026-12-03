Rasterization
=============

.. currentmodule:: splatax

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

Spinning LiDAR Parameters
-------------------------

.. autoclass:: FOV

.. autoclass:: LidarTiling

.. autoclass:: SpinningDirection

.. autoclass:: RowOffsetStructuredSpinningLidarModelParameters

.. autoclass:: RowOffsetStructuredSpinningLidarModelParametersExt

.. autofunction:: compute_lidar_tiling

.. autofunction:: compute_lidar_angles_to_columns_map
