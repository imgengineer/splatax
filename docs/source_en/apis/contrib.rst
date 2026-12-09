Losses, Metrics, Dynamic 4DGS & Experimental
============================================

Losses & Regularizers
---------------------

.. py:module:: splatax.losses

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

Additional Losses & Helpers
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autodata:: ENFORCE_CONTRACTS

.. autofunction:: create_ssim_window

.. autofunction:: torch_ssim_loss

.. autofunction:: binocular_disparity_l1

.. autofunction:: pearson_depth_loss

.. autofunction:: masked_l1

.. autofunction:: masked_ssim

.. autofunction:: huber_loss

.. autofunction:: smooth_l1_loss

.. autofunction:: bce_loss

.. autofunction:: bce_with_logits_loss

.. autofunction:: cross_entropy_loss

.. autofunction:: bce_clipped

.. autofunction:: depth_inverse_mse

.. autofunction:: log_l1

.. autofunction:: normal_cosine_loss

.. autofunction:: relu_sum

.. autofunction:: weights_reg

.. autofunction:: identity_distance

.. autofunction:: total_variation_temporal

.. autoclass:: LinearLambdaScheduler

.. autofunction:: reduce_mean

.. autofunction:: reduce_quantile

.. autofunction:: reduce_sum

.. autofunction:: gaussian_scale_reg

.. autofunction:: gaussian_density_reg

.. autofunction:: gaussian_z_scale_reg

.. autofunction:: out_of_bound_loss

.. autofunction:: bilateral_grid_drift_loss

.. autoclass:: splatax.losses_fused.FusedGaussianLosses
   :members:

Regularizers & Masks
^^^^^^^^^^^^^^^^^^^^

.. py:module:: splatax.regularizers

.. autofunction:: compute_tv_loss_targeted

.. autofunction:: dilate_mask

.. autofunction:: create_invisible_mask

Image Metrics & Color Correction
--------------------------------

.. py:module:: splatax.metrics

.. autofunction:: psnr

.. autofunction:: ssim

.. autofunction:: lpips

.. autoclass:: LPIPS
   :members:

.. autofunction:: compute_image_metrics

.. autodata:: LPIPSNet

.. autodata:: LPIPSBackend

.. autofunction:: default_lpips_weights_path

.. autofunction:: export_torch_lpips_weights

.. currentmodule:: splatax

.. autofunction:: color_correct_affine

.. autofunction:: color_correct_quadratic

Dynamic 4DGS (``splatax.contrib.dynamic``)
------------------------------------------

.. py:module:: splatax.contrib

.. py:module:: splatax.contrib.dynamic

.. autoclass:: HexPlaneField
   :members:

.. autoclass:: DeformNetwork
   :members:

.. autoclass:: DeformationTable
   :members:

.. autoclass:: DynamicStrategy
   :members:

.. autofunction:: hexplane_regularization

.. autofunction:: plane_smoothness

.. autofunction:: time_l1

.. autofunction:: time_smoothness

Zero-Unpack Compressed Inference (``splatax.experimental``)
-----------------------------------------------------------

.. py:module:: splatax.experimental

.. py:module:: splatax.experimental.render

.. currentmodule:: splatax.experimental

.. autoclass:: GaussianInferenceRenderer
   :members:

.. autofunction:: rasterize_gaussian_inference_scene

.. autofunction:: render_scene

.. autoclass:: RenderReturn

Multi-GPU Distributed Utilities (``splatax.distributed``)
---------------------------------------------------------

.. py:module:: splatax.distributed

.. autofunction:: initialize_distributed

.. autofunction:: create_device_mesh

.. autofunction:: all_to_all_tensor_list

.. autofunction:: all_gather_tensor_list

.. autofunction:: all_to_all_int32

.. autofunction:: all_gather_int32

.. autofunction:: cli
