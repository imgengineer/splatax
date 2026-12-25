Neural Modules
==============

.. py:module:: splatax.nn

:mod:`splatax.nn` has `Flax NNX <https://flax.readthedocs.io>`_ modules that are trained together
with Gaussians. The functions beside them apply the same operation to plain arrays, for example
inside a compiled training step.

Corrections of Images
---------------------

:class:`splatax.train.TrainConfig` enables these modules with ``pose_opt`` and ``post_processing``.

.. autoclass:: CameraOptModule
   :members:

.. autofunction:: apply_pose_deltas_to_viewmats

.. autofunction:: apply_pose_deltas_to_camtoworlds

.. autofunction:: rotation_6d_to_matrix

.. autoclass:: BilateralGrid
   :members:

.. autofunction:: apply_bilateral_grid

.. autoclass:: PPISP
   :members:

.. autoclass:: PPISPConfig
   :members:

.. autofunction:: apply_ppisp

.. autofunction:: ppisp_regularization_loss

Dynamic Scenes
--------------

:doc:`../examples/dynamic_surgical` shows how these modules move the Gaussians of a deforming scene.

.. autoclass:: HexPlaneField
   :members:

.. autoclass:: DeformNetwork
   :members:

.. autofunction:: hexplane_regularization

.. autofunction:: plane_smoothness

.. autofunction:: time_smoothness

.. autofunction:: time_l1
