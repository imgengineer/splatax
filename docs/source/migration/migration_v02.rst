从 splatax v0.1 迁移
====================

到 v0.1.11 为止，``splatax`` 的 API 与 ``gsplat`` 相同。0.2.0 版换成 JAX 与 Flax 风格的 pytree 和纯函数，旧的名称已删除；仍需要它们的程序可以继续使用 v0.1.11。以下部分保持不变：

- ``splatax-train`` 与 ``splatax-view`` 的选项（``--shN-moment-dtype`` 除外，它改为 ``--storage``），
- PLY 文件，以及 ``splatax-train`` 的检查点（v0.2 可以从中续训），
- 环境变量 ``SPLATAX_BACKEND``。

更新已有的安装时需要重新运行 ``uv sync`` 或 ``pip install``，因为 ``splatax-train`` 命令所在的模块变了。

渲染
----

.. code-block:: python

   # v0.1
   renders, alphas, info = rasterization(
       means, quats, jnp.exp(log_scales), jax.nn.sigmoid(logits), (sh0, shN), viewmats, Ks, W, H,
       sh_degree=3, render_mode="RGB+ED", packed=False,
   )

   # v0.2
   gaussians = Gaussians(means, quats, log_scales, logits, sh0, shN)
   out = render(gaussians, Cameras(viewmats, Ks, W, H), RenderConfig(sh_degree=3, depth="expected"))
   renders = jnp.concatenate([out.rgb, out.depth], axis=-1)

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2
   * - ``rasterization``
     - :func:`splatax.render`。已激活的尺度、不透明度和颜色用 :class:`splatax.ActivatedGaussians` 传入。
   * - ``rasterization_2dgs``
     - ``RenderConfig(method="2dgs", normals=True, distortion=True, median_depth=True)``
   * - ``with_ut=True, with_eval3d=True``
     - ``RenderConfig(method="3dgut")``
   * - 单独的 ``with_ut=True``、单独的 ``with_eval3d=True``
     - ``projection="ut"``；``method="3dgut", projection="ewa"``
   * - ``render_mode="RGB+D"``, ``"RGB+ED"``
     - ``depth="accumulated"``, ``depth="expected"``
   * - ``render_mode="D"``, ``"ED"``
     - 同上，另加 ``color=False``
   * - ``render_mode="RGB-d"``, ``"RGB-Ed"``
     - ``ray_depth=True``，沿射线的距离
   * - ``rasterize_mode="antialiased"``
     - ``antialiased=True``
   * - ``global_z_order=False``
     - ``depth_order="distance"``
   * - ``extra_signals``, ``covars``, ``backgrounds``
     - :func:`splatax.render` 的 ``extras``、``covariances``、``background``
   * - ``means2d_grad_carrier``, ``gradient_2dgs_carrier``
     - ``means2d_perturbation``
   * - ``radial_coeffs``、``ftheta_coeffs``、``viewmats_rs``、``lidar_coeffs`` 等
     - :class:`splatax.Cameras` 的字段
   * - ``packed``
     - 已删除。稠密布局更快，也更省显存。
   * - ``max_isects``
     - ``RenderConfig.max_intersections``。在 ``jax.jit`` 之外，``render`` 会自行确定大小。
   * - ``distributed=True``, ``distributed_axis_name``
     - 在 ``jax.shard_map`` 中使用 ``RenderConfig(axis_name=...)``
   * - ``info["radii"]``、``info["means2d"]`` 等
     - ``RenderConfig(info=True)`` 与 ``RenderOutput.info``
   * - ``rasterization_inria_wrapper``, ``rasterization_2dgs_inria_wrapper``
     - 已删除，见 :doc:`migration_inria`。
   * - ``GaussianInferenceScene.from_gaussian_scene``, ``from_gaussian_tensors``
     - :func:`splatax.inference.pack`
   * - ``GaussianInferenceRenderer(...).render``, ``render_scene``
     - :func:`splatax.inference.render`

训练
----

.. code-block:: python

   # v0.1
   trainer = Trainer(create_splats_from_points(points, rgb), TrainConfig(mode="3dgs"))
   metrics = trainer.train_step(step, viewmats, Ks, images)
   trainer.evaluate(frames)

   # v0.2
   state = create_state(Gaussians.from_points(points, rgb), TrainConfig(method="3dgs"))
   state, metrics = train_step(state, Batch(Cameras(viewmats, Ks, W, H), images))
   evaluate(state, frames)

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2
   * - ``Trainer``
     - :func:`splatax.train.create_state` 与 :func:`splatax.train.train_step`
   * - ``Trainer.evaluate``, ``save_checkpoint``, ``load_checkpoint``
     - :func:`splatax.train.evaluate`, :func:`splatax.train.save_checkpoint`,
       :func:`splatax.train.load_checkpoint`
   * - ``Trainer.export``, ``export_splats``, ``utils.save_ply``
     - ``io.save(path, state.gaussians)``, :func:`splatax.io.to_bytes`
   * - ``train``
     - :func:`splatax.train.train_and_evaluate`
   * - ``trainer.scene.splats``
     - ``state.gaussians``，或带填充的 ``state.params``
   * - ``trainer.pose_module``, ``bilateral_grid``, ``ppisp``
     - ``state.aux``
   * - ``TrainConfig(mode, near_plane, far_plane, shN_moment_dtype)``
     - ``TrainConfig(method, near, far, storage)``
   * - ``TrainConfig(strategy="mcmc", cap_max=...)``
     - ``TrainConfig(strategy=MCMCStrategy(cap_max=...))``
   * - ``TrainConfig(use_jit, packed, adaptive_max_isects, jit_cache_maxsize)``
     - 已删除。训练步总是编译执行，相交对的显存总是自动调整。
   * - 设置了 ``requires_grad=False`` 的参数
     - 学习率设为 0
   * - ``create_splats_from_points``
     - :meth:`splatax.Gaussians.from_points`
   * - 含多个组件或额外信号的 ``GaussianScene``
     - 单个 :class:`splatax.Gaussians`。``create_state(..., extras=...)`` 让其他数组随致密化一起增删。
   * - ``training_frame_dataloader``, ``prefetch_to_device``, ``make_u8_to_f32_transfer``
     - :func:`splatax.data.training_images`。图像保持 ``uint8``。
   * - ``load_ply_to_splats``, ``PngCompression``
     - :func:`splatax.io.load_ply`, :func:`splatax.io.save_png`, :func:`splatax.io.load_png`

致密化与优化器
--------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2
   * - ``strategy.initialize_state``
     - ``DefaultStrategy.init``
   * - ``strategy.step_pre_backward``, ``key_for_gradient``
     - 已删除。改为对 ``means2d_perturbation`` 求导。
   * - ``strategy.step_post_backward``
     - 编译好的训练步中用 ``accumulate``，其后用 ``refine``
   * - ``Strategy``, ``DynamicStrategy``, ``contrib.dynamic.DeformationTable``
     - 与高斯并列、一起增删的布尔数组，见 :doc:`../apis/densify`
   * - ``reset_opa``, ``inject_noise_to_position``
     - :func:`splatax.densify.reset_opacities`, :func:`splatax.densify.add_noise`
   * - ``pad_splats_to_bucket``, ``unpad_grads_from_bucket``, ``training.bucket_capacity``
     - :func:`splatax.densify.pad`, :func:`splatax.densify.unpad`,
       :func:`splatax.densify.bucket_capacity`
   * - ``SelectiveAdam``
     - :func:`splatax.optim.selective_adam`，一个 Optax 变换
   * - ``exponential_lr_decay``
     - ``optax.exponential_decay(lr_init, max_steps, lr_final / lr_init)``

算子
----

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2，位于 :mod:`splatax.ops`
   * - ``fully_fused_projection``, ``..._with_ut``, ``..._2dgs``
     - ``project_3dgs``, ``project_3dgut``, ``project_2dgs``
   * - ``quat_scale_to_covar_preci``, ``world_to_cam``, ``proj``
     - ``covariances``, ``world_to_camera``, ``project_covariances``
   * - ``spherical_harmonics_l0``, ``..._l1_plus``
     - ``spherical_harmonics``
   * - ``isect_tiles`` 加 ``isect_offset_encode``、``isect_tiles_lidar``
     - ``intersect_tiles``
   * - ``build_sparse_tile_layout``, ``isect_tiles_sparse``
     - ``PixelSubset.create``, ``intersect_tiles_sparse``
   * - ``rasterize_to_pixels``, ``..._eval3d``, ``..._2dgs``, ``..._sparse``
     - ``rasterize_3dgs``, ``rasterize_3dgut``, ``rasterize_2dgs``
   * - ``rasterize_num_contributing_gaussians``
     - ``count_contributing``
   * - ``rasterize_contributing_gaussian_ids``
     - ``contributing_gaussians``
   * - ``rasterize_top_contributing_gaussian_ids``
     - ``top_contributing_gaussians``
   * - ``rasterize_to_indices_in_range``, ``..._2dgs``
     - ``contributions_3dgs``, ``contributions_2dgs``
   * - ``accumulate``, ``accumulate_2dgs``
     - ``composite_3dgs``, ``composite_2dgs``
   * - ``utils.depth_to_points``, ``utils.depth_to_normal``
     - ``depth_to_points``, ``depth_to_normals``
   * - ``has_3dgs``、``has_2dgs`` 等
     - 已删除

损失函数
--------

损失函数接收通道在最后一维的图像，与 :func:`splatax.render` 的输出一致。

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2，位于 :mod:`splatax.losses`
   * - 接收 ``(B, C, H, W)`` 的 ``ssim_loss``、``masked_ssim``
     - 名称不变，改为接收 ``(..., H, W, C)``
   * - ``create_ssim_window``, ``torch_ssim_loss``
     - ``ssim_map``
   * - ``regularizers.compute_tv_loss_targeted``
     - ``masked_total_variation``，接收 ``(..., H, W, C)``
   * - ``LinearLambdaScheduler``
     - ``optax.linear_schedule``
   * - ``FusedGaussianLosses``
     - ``gaussian_scale_reg``、``gaussian_density_reg``、``gaussian_z_scale_reg``、``out_of_bound_loss``，由 XLA 融合
   * - ``reduce_sum``
     - ``jnp.sum``

可学习的模块
------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2，位于 :mod:`splatax.nn`
   * - ``CameraOptModule(n).apply_to_viewmats(viewmats, ids)``
     - ``PoseCorrection(n)(cameras, ids)``
   * - ``CameraOptModule.random_init(std, key)``
     - ``PoseCorrection(n, init=nnx.initializers.normal(std), rngs=rngs)``
   * - ``apply_pose_deltas_to_viewmats(embeds, viewmats, ids)``
     - ``correct_poses(embeds, cameras, ids)``
   * - ``BilateralGrid(n, grid_X, grid_Y, grid_W)``
     - ``BilateralGrid(n, (width, height, luminance))``
   * - ``reg_loss()``, ``tv_loss()``
     - ``regularization_loss()``
   * - ``PPISP.param_dict()``, ``set_param_dict(params)``
     - ``nnx.to_pure_dict(nnx.state(ppisp))``, ``nnx.update(ppisp, params)``
   * - ``HexPlaneField(bounds, planes_config, multires)``
     - ``HexPlaneField(features, resolution, multires, bounds=bounds, rngs=rngs)``
   * - ``field(xyzt)``, ``field.feat_dim``
     - ``field(points, t)``、``field.out_features``。旧的场会把坐标取反。
   * - ``hexplane_regularization(field, ...)``
     - ``field.regularization_loss(...)``
   * - ``DeformNetwork(...)(means, quats, opacities, t, features)``
     - ``DeformNetwork(...)(gaussians, features)``

传感器与几何
------------

这些模块中的四元数现在也是 ``(w, x, y, z)``，激光雷达的角度为 ``(azimuth, elevation)``\ （方位角，俯仰角）。函数不再为每种位姿提供不同版本，统一接收 :class:`splatax.geometry.Pose` 或 :class:`splatax.geometry.DynamicPose`。

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2，位于 :mod:`splatax.sensors` 与 :mod:`splatax.geometry`
   * - ``CameraModel``
     - ``sensors.Camera``
   * - ``NoExternalDistortion``, ``BivariateWindshieldDistortion``
     - ``None``, :class:`splatax.cameras.WindshieldDistortion`
   * - ``project_world_points_mean_pose``, ``..._shutter_pose``, ``world_points_to_image_points_...``
     - ``world_points_to_image_points``。平均位姿即 ``motion.at(0.5)``。
   * - ``image_points_to_world_rays_static_pose``, ``..._shutter_pose``,
       ``pixel_grid_to_world_rays_shutter_pose``
     - ``image_points_to_world_rays``
   * - ``generate_image_points``, ``relative_frame_times``
     - ``pixel_centers``, ``shutter_times``
   * - ``RowOffsetStructuredSpinningLidarModelParameters...``, ``LidarModel``
     - :meth:`splatax.cameras.SpinningLidar.create`
   * - ``generate_spinning_lidar_rays``, ``inverse_project_spinning_lidar``
     - ``elements_to_world_rays``, ``world_points_to_angles``
   * - ``sensor_rays_to_sensor_angles``, ``sensor_angles_to_sensor_rays``
     - ``rays_to_angles``, ``angles_to_rays``
   * - ``valid_sensor_angles``, ``sensor_angles_relative_frame_times``
     - ``in_field_of_view``, ``scan_times``
   * - ``se3pose_compose``, ``se3pose_transform_point``, ``se3pose_to_inverse_matrix``
     - ``a @ b``, ``pose.apply(p)``, ``pose.inverse().matrix()``
   * - ``se3_interpolate_tracks``
     - ``jax.vmap(interpolate_poses)``
   * - ``trajectory_...``
     - ``DynamicPose(start, end).at(time)``
   * - ``quat_normalize_safe``, ``quat_inverse``, ``quat_rotate_vector``, ``quat_manifold_interp``
     - ``quat_normalize``, ``quat_conjugate``, ``quat_rotate``, ``quat_slerp``

模块
----

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2
   * - ``splatax.training``, ``splatax.optimizers``
     - :mod:`splatax.train`, :mod:`splatax.optim`
   * - ``splatax.strategy``, ``splatax.relocation``
     - :mod:`splatax.densify`
   * - ``splatax.training.modules``, ``splatax.contrib.dynamic``
     - :mod:`splatax.nn`
   * - ``splatax.io_manager``, ``splatax.init_utils``
     - :mod:`splatax.data`
   * - ``splatax.exporter``, ``splatax.compression``
     - :mod:`splatax.io`
   * - ``splatax.regularizers``, ``splatax.losses_fused``
     - :mod:`splatax.losses`
   * - ``splatax.color_correct``
     - :mod:`splatax.metrics`
   * - ``splatax.experimental``, ``splatax.scene``, ``splatax.stage``
     - :mod:`splatax.inference`、:class:`splatax.Gaussians`。``Stage`` 已删除。
   * - ``splatax.utils``
     - :mod:`splatax.ops`, :func:`splatax.train.enable_compilation_cache`
   * - ``splatax.distributed``
     - ``jax.distributed.initialize``、``jax.shard_map`` 与 ``jax.lax`` 的集合通信函数
   * - ``splatax.trace``
     - ``jax.named_scope``, ``jax.profiler``
   * - ``splatax.pallas``, ``splatax.kernels``, ``splatax.cuda``
     - 内部模块。:mod:`splatax.ops` 会运行所选后端的核函数。

行为变化
--------

- ``train_step`` 会接管旧状态的数组。需要保留较早的状态时，请保存 ``state.gaussians`` 或检查点。
- ``TrainConfig`` 默认把高斯数量向上取整到容量桶；``splatax-train`` 从 v0.1.10 起就是如此。
- 高阶球谐系数每 10 步更新一次，一次完成这些步的全部更新。``TrainConfig(shN_update_every=1)`` 改为每一步更新。
- 这些系数存为 float16，它们的两个 Adam 动量合用 16 位，其余动量存为 bfloat16。``TrainConfig(storage="float32")`` 保持原来的类型，``load_checkpoint`` 会转换检查点中的数组。``--shN-moment-dtype`` 改为 ``--storage``：原来的 ``bfloat16`` 与 ``bfloat16_row`` 都对应 ``compact``，``rmsprop_row`` 名称不变。``--shn-active-ratio`` 需要 ``rmsprop_row``。
- 训练不再计算位置与相机经由球谐视线方向的那部分梯度。对 ``render`` 使用 ``jax.grad`` 仍包含这一部分。
- 解码后的训练图像不超过 4 GiB 时留在主机内存中。``cache_images=False`` 像以前一样在每次使用时重新解码。
- v0.1 不能读取 v0.2 的检查点，反过来可以。
- ``load_checkpoint`` 之后，学习率取自新的 ``TrainConfig``，不取自检查点。
- 环境变量 ``GSPLAT_INPUT_CAPTURE_*`` 改为 ``SPLATAX_CAPTURE_RENDER`` 与 ``SPLATAX_CAPTURE_DIR``。``splatax-profile`` 去掉了选项 ``--2dgs`` 与 ``--jit``，因为捕获的文件已包含渲染设置，且 ``render`` 总是编译后运行。它不能读取 v0.1 捕获的文件。
- 镜头畸变与卷帘快门需要 ``method="3dgut"`` 或 ``projection="ut"``。其他设置会报错，而不是忽略它们。
- ``examples/simple_trainer_2dgs.py`` 改为 ``examples/simple_trainer.py --method 2dgs``，``--with_ut --with_eval3d`` 改为 ``--method 3dgut``。
