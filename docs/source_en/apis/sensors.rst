Sensors
=======

.. py:module:: splatax.sensors

:mod:`splatax.sensors` projects points to cameras and spinning LiDARs, and casts rays from them, as
differentiable functions of immutable pytrees. The poses are the types of :mod:`splatax.geometry`:
a :class:`~splatax.geometry.Pose` for a sensor that stands still, or a
:class:`~splatax.geometry.DynamicPose` for one that moves while it measures. Every pose maps from
the sensor to the world.

.. code-block:: python

   from splatax import sensors
   from splatax.geometry import DynamicPose

   camera = sensors.Camera(projection, shutter=sensors.ShutterType.ROLLING_TOP_TO_BOTTOM)
   motion = DynamicPose(pose_at_start, pose_at_end)

   points, valid, times = sensors.world_points_to_image_points(world_points, camera, motion)
   rays, times = sensors.image_points_to_world_rays(points, camera, motion)

``splatax.Cameras(..., rays=rays.reshape(1, height, width, 6))`` with ``method="3dgut"`` renders along
rays of all pixels, see :func:`pixel_centers`.

Cameras
-------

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

The windshield, the shutter types and the polynomial types of F-Theta lenses are those of
:mod:`splatax.cameras`.

Spinning LiDARs
---------------

The angles of a LiDAR are pairs ``(azimuth, elevation)`` in radians, and its elements pairs
``(row, column)``. :class:`splatax.cameras.SpinningLidar` describes the sensor.

.. autofunction:: world_points_to_angles

.. autofunction:: elements_to_world_rays

.. autofunction:: angles_to_rays

.. autofunction:: rays_to_angles

.. autofunction:: in_field_of_view

.. autofunction:: scan_times

Results
-------

.. autoclass:: ImagePoints

.. autoclass:: WorldRays

.. autoclass:: LidarPoints

Frames
------

.. autoclass:: ImageFrame
   :members:

.. autoclass:: LidarFrame
   :members:

.. autofunction:: interpolate_timestamps
