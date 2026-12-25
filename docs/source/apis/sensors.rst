传感器
======

.. py:module:: splatax.sensors

:mod:`splatax.sensors` 把点投影到相机和旋转式激光雷达，或从它们发出射线；这些都是作用于不可变 pytree 的可微函数。位姿使用 :mod:`splatax.geometry` 的类型：静止的传感器用 :class:`~splatax.geometry.Pose`，测量过程中移动的传感器用 :class:`~splatax.geometry.DynamicPose`。所有位姿都表示从传感器到世界的变换。

.. code-block:: python

   from splatax import sensors
   from splatax.geometry import DynamicPose

   camera = sensors.Camera(projection, shutter=sensors.ShutterType.ROLLING_TOP_TO_BOTTOM)
   motion = DynamicPose(pose_at_start, pose_at_end)

   points, valid, times = sensors.world_points_to_image_points(world_points, camera, motion)
   rays, times = sensors.image_points_to_world_rays(points, camera, motion)

``splatax.Cameras(..., rays=rays.reshape(1, height, width, 6))`` 配合 ``method="3dgut"`` 沿所有像素的射线渲染，见 :func:`pixel_centers`。

相机
----

.. autoclass:: Camera
   :members:

.. autodata:: CameraProjection

.. autoclass:: OpenCVPinholeProjection
   :members:

.. autoclass:: OpenCVFisheyeProjection
   :members:

.. autoclass:: FThetaProjection
   :members:

.. autofunction:: world_points_to_image_points

.. autofunction:: image_points_to_world_rays

.. autofunction:: camera_rays_to_image_points

.. autofunction:: image_points_to_camera_rays

.. autofunction:: pixel_centers

.. autofunction:: shutter_times

挡风玻璃、快门类型和 F-Theta 镜头的多项式类型即 :mod:`splatax.cameras` 中的类型。

旋转式激光雷达
--------------

激光雷达的角度是以弧度表示的 ``(azimuth, elevation)``\ （方位角，俯仰角），其测量单元用 ``(row, column)``\ （行，列）表示。传感器由 :class:`splatax.cameras.SpinningLidar` 描述。

.. autofunction:: world_points_to_angles

.. autofunction:: elements_to_world_rays

.. autofunction:: angles_to_rays

.. autofunction:: rays_to_angles

.. autofunction:: in_field_of_view

.. autofunction:: scan_times

结果
----

.. autoclass:: ImagePoints

.. autoclass:: WorldRays

.. autoclass:: LidarPoints

帧
--

.. autoclass:: ImageFrame
   :members:

.. autoclass:: LidarFrame
   :members:

.. autofunction:: interpolate_timestamps
