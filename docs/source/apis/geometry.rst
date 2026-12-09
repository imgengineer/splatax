几何算子
========

.. py:module:: splatax.geometry

.. py:module:: splatax.geometry.functional

:mod:`splatax.geometry.functional` 提供四元数以及 SE(3) 位姿与轨迹的 JAX 算子。四元数采用 ``xyzw`` 约定 ``[qx, qy, qz, qw]``，SE(3) 位姿由平移向量与 ``xyzw`` 旋转四元数共同表示。光栅化 API 与 :mod:`splatax.sensors.models` 的位姿类型则采用 ``wxyz`` 顺序，两种顺序之间可使用 :func:`~splatax.sensors.models.common.xyzw_to_wxyz` 与 :func:`~splatax.sensors.models.common.wxyz_to_xyzw` 转换。

四元数
------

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

SE(3) 位姿与轨迹
----------------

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
