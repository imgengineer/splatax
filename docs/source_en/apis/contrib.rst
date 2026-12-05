Losses, Metrics, Dynamic 4DGS & Experimental
============================================

Losses & Regularizers
---------------------

.. currentmodule:: splatax.losses

.. autofunction:: l1_loss

.. autofunction:: mse_loss

.. autofunction:: ssim_loss

.. autofunction:: fused_l1_ssim_loss

.. autofunction:: depth_l1_loss

.. autofunction:: opacity_reg_loss

.. autofunction:: scale_reg_loss

.. autofunction:: total_variation_loss

.. autofunction:: lidar_distance_loss

.. autofunction:: lidar_intensity_loss

.. autofunction:: lidar_raydrop_loss

.. autofunction:: lidar_background_loss

Image Metrics & Color Correction
--------------------------------

.. currentmodule:: splatax.metrics

.. autofunction:: psnr

.. autofunction:: ssim

.. autofunction:: lpips

.. autoclass:: LPIPS
   :members:

.. autofunction:: compute_image_metrics

.. currentmodule:: splatax

.. autofunction:: color_correct_affine

.. autofunction:: color_correct_quadratic

Dynamic 4DGS (``splatax.contrib.dynamic``)
------------------------------------------

.. currentmodule:: splatax.contrib.dynamic

.. autoclass:: HexPlaneField
   :members:

.. autoclass:: DeformNetwork
   :members:

.. autoclass:: DynamicStrategy
   :members:

.. autofunction:: hexplane_regularization

.. autofunction:: plane_smoothness

.. autofunction:: time_smoothness

Zero-Unpack Compressed Inference (``splatax.experimental``)
-----------------------------------------------------------

.. currentmodule:: splatax.experimental

.. autoclass:: GaussianInferenceRenderer
   :members:

.. autofunction:: rasterize_gaussian_inference_scene

.. autofunction:: render_scene

Multi-GPU Distributed Utilities (``splatax.distributed``)
---------------------------------------------------------

.. currentmodule:: splatax.distributed

.. autofunction:: initialize_distributed

.. autofunction:: create_device_mesh

.. autofunction:: all_to_all_tensor_list

.. autofunction:: all_gather_tensor_list
