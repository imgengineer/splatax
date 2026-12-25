神经网络模块
============

.. py:module:: splatax.nn

:mod:`splatax.nn` 提供与高斯一起训练的 `Flax NNX <https://flax.readthedocs.io>`_ 模块。同名的函数版本对普通数组执行相同的运算，可用在编译好的训练步中。

图像校正
--------

:class:`splatax.train.TrainConfig` 用 ``pose_opt`` 和 ``post_processing`` 启用这些模块。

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

动态场景
--------

:doc:`../examples/dynamic_surgical` 演示这些模块如何移动形变场景中的高斯。

.. autoclass:: HexPlaneField
   :members:

.. autoclass:: DeformNetwork
   :members:

.. autofunction:: hexplane_regularization

.. autofunction:: plane_smoothness

.. autofunction:: time_smoothness

.. autofunction:: time_l1
