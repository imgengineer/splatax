几何
====

.. py:module:: splatax.geometry

:mod:`splatax.geometry` 以可微的 JAX 函数提供旋转和刚体变换。``splatax`` 中的四元数一律按 ``(w, x, y, z)`` 排列。

.. code-block:: python

   from splatax.geometry import DynamicPose, Pose, interpolate_poses

   sensor_to_world = car_to_world @ sensor_to_car
   points_world = sensor_to_world.apply(points_sensor)
   viewmat = sensor_to_world.inverse().matrix()

   halfway = DynamicPose(start, end).at(0.5)
   poses = interpolate_poses(times, key_times, keys)

刚体变换
--------

.. autoclass:: Pose
   :members:

.. autoclass:: DynamicPose
   :members:

.. autofunction:: interpolate_poses

四元数
------

.. autofunction:: quat_multiply

.. autofunction:: quat_rotate

.. autofunction:: quat_conjugate

.. autofunction:: quat_normalize

.. autofunction:: quat_to_matrix

.. autofunction:: quat_from_matrix

.. autofunction:: quat_from_axis_angle

.. autofunction:: quat_angular_distance

.. autofunction:: quat_slerp

.. autofunction:: quat_lerp
