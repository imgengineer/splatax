Geometry
========

.. py:module:: splatax.geometry

.. py:module:: splatax.geometry.functional

:mod:`splatax.geometry.functional` provides JAX operators for quaternions and for SE(3) poses and
trajectories. Quaternions follow the ``xyzw`` convention ``[qx, qy, qz, qw]``, and an SE(3) pose
is given by a translation vector together with an ``xyzw`` rotation quaternion. The rasterization
API and the pose types of :mod:`splatax.sensors.models` use the ``wxyz`` order instead;
:func:`~splatax.sensors.models.common.xyzw_to_wxyz` and
:func:`~splatax.sensors.models.common.wxyz_to_xyzw` convert between the two orders.

Quaternions
-----------

.. autofunction:: quat_identity

.. autofunction:: quat_normalize_safe

.. autofunction:: quat_conjugate

.. autofunction:: quat_inverse

.. autofunction:: quat_multiply

.. autofunction:: quat_rotate_vector

.. autofunction:: quat_to_matrix

.. autofunction:: quat_from_axis_angle

.. autofunction:: quat_angular_distance

.. autofunction:: quat_lerp

.. autofunction:: quat_slerp

.. autofunction:: quat_manifold_interp

.. autodata:: splatax.geometry.functional.quaternion.SLERP_SMALL_ANGLE_DOT_THRESHOLD

SE(3) Poses & Trajectories
--------------------------

.. autofunction:: se3pose_compose

.. autofunction:: se3pose_to_matrix

.. autofunction:: se3pose_to_inverse_matrix

.. autofunction:: se3pose_from_matrix

.. autofunction:: se3pose_transform_point

.. autofunction:: se3pose_inverse_transform_point

.. autofunction:: se3pose_transform_direction

.. autofunction:: se3pose_inverse_transform_direction

.. autofunction:: se3_interpolate_tracks

.. autofunction:: frame_transform_poses_tquat

.. autofunction:: trajectory_get_rotation_2poses

.. autofunction:: trajectory_transform_point_1pose

.. autofunction:: trajectory_transform_point_2poses
