Sensors
=======

.. py:module:: splatax.sensors

:mod:`splatax.sensors` describes cameras and spinning LiDARs in two layers.
:mod:`splatax.sensors.functional` (layer 1) contains stateless JAX functions for projection,
back-projection, and ray generation, including rolling-shutter variants.
:mod:`splatax.sensors.models` (layer 2) contains stateful Flax NNX sensor models and sensor
frames. The pose types of :mod:`splatax.sensors.models` store rotations as ``wxyz``
quaternions.

Camera Functions
----------------

.. py:module:: splatax.sensors.functional

.. autofunction:: generate_image_points

.. autofunction:: image_points_to_camera_rays

.. autofunction:: camera_rays_to_image_points

.. autofunction:: image_points_to_world_rays_static_pose

.. autofunction:: image_points_to_world_rays_shutter_pose

.. autofunction:: pixel_grid_to_world_rays_shutter_pose

.. autofunction:: project_world_points_mean_pose

.. autofunction:: project_world_points_shutter_pose

.. autofunction:: splatax.sensors.functional.cameras.mean_pose_to_static_pose

.. autofunction:: splatax.sensors.functional.cameras.relative_frame_times

Spinning LiDAR Functions
------------------------

.. autofunction:: generate_spinning_lidar_rays

.. autofunction:: elements_to_sensor_angles

.. autofunction:: sensor_angles_to_sensor_rays

.. autofunction:: sensor_rays_to_sensor_angles

.. autofunction:: inverse_project_spinning_lidar

Return Types
------------

.. autoclass:: ImagePointsReturn
   :members:

.. autoclass:: PixelsReturn
   :members:

.. autoclass:: WorldRaysReturn
   :members:

.. autoclass:: WorldPointsToImagePointsReturn
   :members:

.. autoclass:: WorldPointsToPixelsReturn
   :members:

.. autoclass:: SensorAnglesReturn
   :members:

.. autoclass:: SensorRayReturn
   :members:

.. autoclass:: WorldPointsToSensorAnglesReturn
   :members:

Camera Models
-------------

.. py:module:: splatax.sensors.models

.. autoclass:: CameraModel
   :members:

.. autoclass:: OpenCVPinholeProjection
   :members:

.. autoclass:: OpenCVFisheyeProjection
   :members:

.. autoclass:: FThetaProjection
   :members:

.. autoclass:: ReferencePolynomial

.. autodata:: splatax.sensors.models.cameras.types.CameraProjection

.. autoclass:: NoExternalDistortion
   :members:

.. autoclass:: BivariateWindshieldDistortion
   :members:

.. autodata:: splatax.sensors.models.cameras.types.ExternalDistortion

.. autofunction:: from_components

.. autoclass:: ShutterType

.. autoclass:: ImageFrame
   :members:

.. autodata:: splatax.sensors.models.cameras.image_frame.ImageFrameGroup

.. py:module:: splatax.sensors.models.cameras

.. autodata:: splatax.sensors.models.cameras.types.FTHETA_MAX_POLYNOMIAL_TERMS

.. autodata:: splatax.sensors.models.cameras.types.FISHEYE_MAX_FORWARD_POLY_TERMS

.. autodata:: splatax.sensors.models.cameras.windshield.MAX_H_POLYNOMIAL_TERMS

.. autodata:: splatax.sensors.models.cameras.windshield.MAX_V_POLYNOMIAL_TERMS

.. autodata:: splatax.sensors.models.cameras.types.REGISTERED_CAMERA_PROJECTIONS

.. autodata:: splatax.sensors.models.cameras.types.REGISTERED_CAMERA_PROJECTION_NAMES

.. autodata:: splatax.sensors.models.cameras.types.REGISTERED_DISTORTIONS

.. autodata:: splatax.sensors.models.cameras.types.REGISTERED_DISTORTION_NAMES

.. autofunction:: script_class_name

LiDAR Models
------------

.. currentmodule:: splatax.sensors.models

.. autoclass:: LidarModel
   :members:

.. autoclass:: RowOffsetStructuredSpinningLidarProjection
   :members:

.. autoclass:: SpinningDirection

.. autoclass:: LidarFrame
   :members:

.. autodata:: splatax.sensors.models.lidars.lidar_frame.LidarFrameSet

.. py:module:: splatax.sensors.models.lidars

.. autodata:: splatax.sensors.models.lidars.types.REGISTERED_LIDAR_PROJECTIONS

.. autodata:: splatax.sensors.models.lidars.types.REGISTERED_LIDAR_PROJECTION_NAMES

.. autofunction:: script_class_name

Poses & Frames
--------------

.. currentmodule:: splatax.sensors.models

.. autoclass:: Pose
   :members:

.. autoclass:: DynamicPose
   :members:

.. autoclass:: Trajectory
   :members:

.. autoclass:: Frame
   :members:

.. autoclass:: splatax.sensors.models.common.frame.FrameId

.. py:module:: splatax.sensors.models.common

.. autofunction:: poses_to_matrix

.. autofunction:: xyzw_to_wxyz

.. autofunction:: wxyz_to_xyzw

.. autofunction:: compute_scaled_resolution

.. autofunction:: filter_by_validity

.. autofunction:: valid_flags_to_indices
