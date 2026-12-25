损失函数与指标
==============

损失函数
--------

.. py:module:: splatax.losses

:mod:`splatax.losses` 中的函数接收通道在最后一维的图像 ``(..., H, W, C)``，与 :func:`splatax.render` 的输出一致。:func:`fused_l1_ssim_loss` 是 3DGS 的损失函数：

.. code-block:: python

   def loss_fn(gaussians):
       return fused_l1_ssim_loss(render(gaussians, cameras).rgb, images)

图像
^^^^

.. autofunction:: fused_l1_ssim_loss

.. autofunction:: ssim_loss

.. autofunction:: ssim_map

.. autofunction:: masked_l1

.. autofunction:: masked_ssim

.. autofunction:: masked_total_variation

.. autofunction:: dilate_mask

.. autofunction:: create_invisible_mask

逐元素差异
^^^^^^^^^^

这些函数为每个元素返回一个值，:func:`reduce_mean` 按掩码求平均。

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

深度与法线
^^^^^^^^^^

.. autofunction:: depth_l1_loss

.. autofunction:: depth_inverse_mse

.. autofunction:: binocular_disparity_l1

.. autofunction:: pearson_depth_loss

.. autofunction:: normal_cosine_loss

激光雷达
^^^^^^^^

.. autofunction:: lidar_distance_loss

.. autofunction:: lidar_intensity_loss

.. autofunction:: lidar_raydrop_loss

.. autofunction:: lidar_background_loss

正则项
^^^^^^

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

图像指标与色彩校正
------------------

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
