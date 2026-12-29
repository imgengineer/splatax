Migrate from splatax v0.1
=========================

Up to v0.1.11, the API of ``splatax`` was that of ``gsplat``. Version 0.2.0 replaces it with pytrees
and pure functions in the style of JAX and Flax, and the old names are gone. Programs that need them
can stay on v0.1.11. These parts work as before:

- the options of ``splatax-train`` and ``splatax-view``, except for ``--shN-moment-dtype``, which is now
  ``--storage``,
- PLY files, and the checkpoints of ``splatax-train``, from which v0.2 continues a training,
- the environment variable ``SPLATAX_BACKEND``.

An existing installation needs ``uv sync`` or ``pip install`` again, because the command
``splatax-train`` is now in another module.

Rendering
---------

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
     - :func:`splatax.render`. :class:`splatax.ActivatedGaussians` takes scales, opacities and colors
       after their activations.
   * - ``rasterization_2dgs``
     - ``RenderConfig(method="2dgs", normals=True, distortion=True, median_depth=True)``
   * - ``with_ut=True, with_eval3d=True``
     - ``RenderConfig(method="3dgut")``
   * - ``with_ut=True`` alone, ``with_eval3d=True`` alone
     - ``projection="ut"``; ``method="3dgut", projection="ewa"``
   * - ``render_mode="RGB+D"``, ``"RGB+ED"``
     - ``depth="accumulated"``, ``depth="expected"``
   * - ``render_mode="D"``, ``"ED"``
     - The same with ``color=False``
   * - ``render_mode="RGB-d"``, ``"RGB-Ed"``
     - ``ray_depth=True``, distances along the rays
   * - ``rasterize_mode="antialiased"``
     - ``antialiased=True``
   * - ``global_z_order=False``
     - ``depth_order="distance"``
   * - ``extra_signals``, ``covars``, ``backgrounds``
     - ``extras``, ``covariances``, ``background`` of :func:`splatax.render`
   * - ``means2d_grad_carrier``, ``gradient_2dgs_carrier``
     - ``means2d_perturbation``
   * - ``radial_coeffs``, ``ftheta_coeffs``, ``viewmats_rs``, ``lidar_coeffs``, …
     - Fields of :class:`splatax.Cameras`
   * - ``packed``
     - Dropped. The dense layout is faster and needs less memory.
   * - ``max_isects``
     - ``RenderConfig.max_intersections``. Outside ``jax.jit``, ``render`` finds the size itself.
   * - ``distributed=True``, ``distributed_axis_name``
     - ``RenderConfig(axis_name=...)`` inside ``jax.shard_map``
   * - ``info["radii"]``, ``info["means2d"]``, …
     - ``RenderConfig(info=True)`` and ``RenderOutput.info``
   * - ``rasterization_inria_wrapper``, ``rasterization_2dgs_inria_wrapper``
     - Dropped, see :doc:`migration_inria`.
   * - ``GaussianInferenceScene.from_gaussian_scene``, ``from_gaussian_tensors``
     - :func:`splatax.inference.pack`
   * - ``GaussianInferenceRenderer(...).render``, ``render_scene``
     - :func:`splatax.inference.render`

Training
--------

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
     - :func:`splatax.train.create_state` and :func:`splatax.train.train_step`
   * - ``Trainer.evaluate``, ``save_checkpoint``, ``load_checkpoint``
     - :func:`splatax.train.evaluate`, :func:`splatax.train.save_checkpoint`,
       :func:`splatax.train.load_checkpoint`
   * - ``Trainer.export``, ``export_splats``, ``utils.save_ply``
     - ``io.save(path, state.gaussians)``, :func:`splatax.io.to_bytes`
   * - ``train``
     - :func:`splatax.train.train_and_evaluate`
   * - ``trainer.scene.splats``
     - ``state.gaussians``, or ``state.params`` with the padding
   * - ``trainer.pose_module``, ``bilateral_grid``, ``ppisp``
     - ``state.aux``
   * - ``TrainConfig(mode, near_plane, far_plane, shN_moment_dtype)``
     - ``TrainConfig(method, near, far, storage)``
   * - ``TrainConfig(strategy="mcmc", cap_max=...)``
     - ``TrainConfig(strategy=MCMCStrategy(cap_max=...))``
   * - ``TrainConfig(use_jit, packed, adaptive_max_isects, jit_cache_maxsize)``
     - Dropped. Steps are always compiled, and the memory for the pairs always adapts.
   * - Parameters with ``requires_grad=False``
     - Learning rate 0
   * - ``create_splats_from_points``
     - :meth:`splatax.Gaussians.from_points`
   * - ``GaussianScene`` with components or further signals
     - One :class:`splatax.Gaussians`. ``create_state(..., extras=...)`` carries further arrays
       through the densification.
   * - ``training_frame_dataloader``, ``prefetch_to_device``, ``make_u8_to_f32_transfer``
     - :func:`splatax.data.training_images`. The images stay ``uint8``.
   * - ``load_ply_to_splats``, ``PngCompression``
     - :func:`splatax.io.load_ply`, :func:`splatax.io.save_png`, :func:`splatax.io.load_png`

Densification and Optimizers
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2
   * - ``strategy.initialize_state``
     - ``DefaultStrategy.init``
   * - ``strategy.step_pre_backward``, ``key_for_gradient``
     - Dropped. Differentiate with respect to ``means2d_perturbation``.
   * - ``strategy.step_post_backward``
     - ``accumulate`` inside the compiled step, ``refine`` after it
   * - ``Strategy``, ``DynamicStrategy``, ``contrib.dynamic.DeformationTable``
     - A boolean array beside the Gaussians, refined together with them, see
       :doc:`../apis/densify`
   * - ``reset_opa``, ``inject_noise_to_position``
     - :func:`splatax.densify.reset_opacities`, :func:`splatax.densify.add_noise`
   * - ``pad_splats_to_bucket``, ``unpad_grads_from_bucket``, ``training.bucket_capacity``
     - :func:`splatax.densify.pad`, :func:`splatax.densify.unpad`,
       :func:`splatax.densify.bucket_capacity`
   * - ``SelectiveAdam``
     - :func:`splatax.optim.selective_adam`, an Optax transformation
   * - ``exponential_lr_decay``
     - ``optax.exponential_decay(lr_init, max_steps, lr_final / lr_init)``

Operators
---------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2, in :mod:`splatax.ops`
   * - ``fully_fused_projection``, ``..._with_ut``, ``..._2dgs``
     - ``project_3dgs``, ``project_3dgut``, ``project_2dgs``
   * - ``quat_scale_to_covar_preci``, ``world_to_cam``, ``proj``
     - ``covariances``, ``world_to_camera``, ``project_covariances``
   * - ``spherical_harmonics_l0``, ``..._l1_plus``
     - ``spherical_harmonics``
   * - ``isect_tiles`` with ``isect_offset_encode``, ``isect_tiles_lidar``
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
   * - ``has_3dgs``, ``has_2dgs``, …
     - Dropped

Losses
------

The losses take images with the channels last, as :func:`splatax.render` returns them.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2, in :mod:`splatax.losses`
   * - ``ssim_loss``, ``masked_ssim`` with ``(B, C, H, W)``
     - The same names with ``(..., H, W, C)``
   * - ``create_ssim_window``, ``torch_ssim_loss``
     - ``ssim_map``
   * - ``regularizers.compute_tv_loss_targeted``
     - ``masked_total_variation`` with ``(..., H, W, C)``
   * - ``LinearLambdaScheduler``
     - ``optax.linear_schedule``
   * - ``FusedGaussianLosses``
     - ``gaussian_scale_reg``, ``gaussian_density_reg``, ``gaussian_z_scale_reg``,
       ``out_of_bound_loss``, which XLA fuses
   * - ``reduce_sum``
     - ``jnp.sum``

Learned Modules
---------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2, in :mod:`splatax.nn`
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
     - ``field(points, t)``, ``field.out_features``. The old field mirrored the points.
   * - ``hexplane_regularization(field, ...)``
     - ``field.regularization_loss(...)``
   * - ``DeformNetwork(...)(means, quats, opacities, t, features)``
     - ``DeformNetwork(...)(gaussians, features)``

Sensors and Geometry
--------------------

Quaternions are now ``(w, x, y, z)`` in these modules as well, and the angles of a LiDAR are
``(azimuth, elevation)``. Functions no longer have variants for each kind of pose: they take a
:class:`splatax.geometry.Pose` or :class:`splatax.geometry.DynamicPose`.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v0.1
     - v0.2, in :mod:`splatax.sensors` and :mod:`splatax.geometry`
   * - ``CameraModel``
     - ``sensors.Camera``
   * - ``NoExternalDistortion``, ``BivariateWindshieldDistortion``
     - ``None``, :class:`splatax.cameras.WindshieldDistortion`
   * - ``project_world_points_mean_pose``, ``..._shutter_pose``, ``world_points_to_image_points_...``
     - ``world_points_to_image_points``. The mean pose is ``motion.at(0.5)``.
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

Modules
-------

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
     - :mod:`splatax.inference`, :class:`splatax.Gaussians`. ``Stage`` is dropped.
   * - ``splatax.utils``
     - :mod:`splatax.ops`, :func:`splatax.train.enable_compilation_cache`
   * - ``splatax.distributed``
     - ``jax.distributed.initialize``, ``jax.shard_map`` and ``jax.lax`` collectives
   * - ``splatax.trace``
     - ``jax.named_scope``, ``jax.profiler``
   * - ``splatax.pallas``, ``splatax.kernels``, ``splatax.cuda``
     - Internal. :mod:`splatax.ops` runs the kernels of the selected backend.

Changed Behavior
----------------

- ``train_step`` donates the arrays of the old state. Keep ``state.gaussians`` or a checkpoint if you
  need an earlier one.
- ``TrainConfig`` rounds the number of Gaussians up to capacity buckets by default, as
  ``splatax-train`` did already in v0.1.10.
- The coefficients of the higher spherical harmonics are updated every 10 steps, with the updates of
  all these steps. ``TrainConfig(shN_update_every=1)`` updates them in every step.
- These coefficients are stored as float16, both of their Adam moments together in 16 bits, and the
  other moments as bfloat16. ``TrainConfig(storage="float32")`` keeps the former types.
  ``load_checkpoint`` converts the arrays of a checkpoint. With ``--shN-moment-dtype`` values other
  than ``float32``, use ``--storage``: ``bfloat16`` and ``bfloat16_row`` are now ``compact``, and
  ``rmsprop_row`` has kept its name. ``--shn-active-ratio`` needs ``rmsprop_row``.
- The training leaves out the gradients of the positions and the cameras through the viewing direction
  of the spherical harmonics. ``jax.grad`` of ``render`` contains them.
- Decoded training images stay in the memory of the host if they fit into 4 GiB.
  ``cache_images=False`` decodes them again for every use, as before.
- Checkpoints of v0.2 can not be read by v0.1. The other direction works.
- After ``load_checkpoint``, the learning rates are those of the new ``TrainConfig``, not those of the
  checkpoint.
- The environment variables ``GSPLAT_INPUT_CAPTURE_*`` are now ``SPLATAX_CAPTURE_RENDER`` and
  ``SPLATAX_CAPTURE_DIR``. ``splatax-profile`` has lost the options ``--2dgs`` and ``--jit``, because
  the captured files contain the settings and ``render`` is always compiled. It can not read files
  of v0.1.
- Lens distortion and rolling shutters need ``method="3dgut"``, or ``projection="ut"``. The other
  settings raise an error instead of ignoring them.
- ``examples/simple_trainer_2dgs.py`` is now ``examples/simple_trainer.py --method 2dgs``, and
  ``--with_ut --with_eval3d`` is ``--method 3dgut``.
