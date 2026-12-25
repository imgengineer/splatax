Losses and Metrics
==================

Losses
------

.. py:module:: splatax.losses

The functions of :mod:`splatax.losses` take images with the channels last, ``(..., H, W, C)``, as
:func:`splatax.render` returns them. :func:`fused_l1_ssim_loss` is the loss of 3DGS:

.. code-block:: python

   def loss_fn(gaussians):
       return fused_l1_ssim_loss(render(gaussians, cameras).rgb, images)

Images
^^^^^^

.. autofunction:: fused_l1_ssim_loss

.. autofunction:: ssim_loss

.. autofunction:: ssim_map

.. autofunction:: masked_l1

.. autofunction:: masked_ssim

.. autofunction:: masked_total_variation

.. autofunction:: dilate_mask

.. autofunction:: create_invisible_mask

Differences of Each Element
^^^^^^^^^^^^^^^^^^^^^^^^^^^

These functions return one value for each element. :func:`reduce_mean` averages them over a mask.

.. autofunction:: l1_loss

.. autofunction:: mse_loss

.. autofunction:: huber_loss

.. autofunction:: smooth_l1_loss

.. autofunction:: log_l1

.. autofunction:: bce_loss

.. autofunction:: bce_with_logits_loss

.. autofunction:: bce_clipped

.. autofunction:: cross_entropy_loss

.. autofunction:: reduce_mean

.. autofunction:: reduce_quantile

Depths and Normals
^^^^^^^^^^^^^^^^^^

.. autofunction:: depth_l1_loss

.. autofunction:: depth_inverse_mse

.. autofunction:: binocular_disparity_l1

.. autofunction:: pearson_depth_loss

.. autofunction:: normal_cosine_loss

LiDAR
^^^^^

.. autofunction:: lidar_distance_loss

.. autofunction:: lidar_intensity_loss

.. autofunction:: lidar_raydrop_loss

.. autofunction:: lidar_background_loss

Regularizers
^^^^^^^^^^^^

.. autofunction:: opacity_reg_loss

.. autofunction:: scale_reg_loss

.. autofunction:: gaussian_scale_reg

.. autofunction:: gaussian_density_reg

.. autofunction:: gaussian_z_scale_reg

.. autofunction:: out_of_bound_loss

.. autofunction:: relu_sum

.. autofunction:: weights_reg

.. autofunction:: total_variation_loss

.. autofunction:: total_variation_temporal

.. autofunction:: identity_distance

.. autofunction:: bilateral_grid_drift_loss

Image Metrics and Color Correction
----------------------------------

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

.. autofunction:: color_correct_affine

.. autofunction:: color_correct_quadratic
