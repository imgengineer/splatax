拟合 COLMAP 场景
================

.. currentmodule:: splatax

``splatax-train`` 用 :mod:`splatax.train` 编译好的训练步，从 COLMAP 数据训练 3DGS、2DGS 与 3DGUT 场景。``examples/simple_trainer.py`` 是一个便于修改的训练循环。

使用 ``splatax-train`` 快速训练
-------------------------------

``splatax-train`` 用 4 个工作进程流式读取图像，位置学习率衰减到 ``1.6e-6``\ （``--means-lr-final``），并把高斯填充到容量桶。检查点（``--checkpoint-dir``）是可选的：

.. code-block:: bash

   # 在 Mip-NeRF 360 场景（如 4 倍下采样的 garden）上运行 3DGS Default
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --mode 3dgs --strategy default \
       --means-lr-final 1.6e-6 \
       --steps 30000 \
       --checkpoint-dir results/garden/ckpts \
       --output results/garden/splats.ply

   # 3DGS-MCMC + 外观补偿（Bilateral Grid 或 PPISP）+ 位姿优化
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --strategy mcmc --post-processing bilateral_grid --pose-opt \
       --steps 30000 --output results/garden_mcmc.ply

   # 2DGS 面元重建
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --mode 2dgs --steps 30000 --output results/garden_2dgs.ply

   # 3DGS + 逐位可复现的梯度
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --deterministic --steps 30000 --output results/garden_det.ply

``--strategy mcmc`` 同时采用 3DGS-MCMC 的初始化与正则化设置（``--init-opacity 0.5 --init-scale 0.1 --opacity-reg 0.01 --scale-reg 0.01``），高斯数量最多增长到 ``--cap-max``\ （默认 ``1000000``）；命令行中显式给出的选项优先。在 Python 中，初始不透明度和尺度是 :meth:`splatax.Gaussians.from_points` 的参数，``opacity_reg`` 与 ``scale_reg`` 是 :class:`splatax.train.TrainConfig` 的字段，它们不随 ``strategy`` 改变。

``--absgrad``、``--grow-grad2d`` 与 ``--prune-opa`` 设置 :class:`splatax.densify.DefaultStrategy` 的字段。与 gsplat 一样，``--absgrad`` 还会把 ``--grow-grad2d`` 的默认值由 0.0002 提高到 0.0006，``--mode 2dgs`` 会把 ``--prune-opa`` 的默认值由 0.005 提高到 0.05。使用 ``--mode 2dgs`` 时，``--normal-loss-weight 0.05`` 与 ``--dist-loss-weight 0.01`` 启用 2DGS 的正则项，默认分别在第 7000 步与第 3000 步之后生效（由 ``--normal-start-iter`` 与 ``--dist-start-iter`` 指定）。``--eval-steps`` 在训练途中也评估验证视角。

未指定 ``--factor`` 或 ``--resolution`` 时，宽度超过 1600 像素的图像会缩小到该宽度。

指定 ``--checkpoint-dir`` 后，会在 ``--save-steps``\ （默认 ``7000``）列出的步数之后以及最后一步之后保存检查点。续训时重复原命令并加上 ``--resume-from results/garden/ckpts/step_007000``。若 ``--normalize`` 与原命令不一致，续训会报错，因为此时相机与高斯不在同一坐标系。

使用 ``--deterministic``\ （``examples/simple_trainer.py`` 同样支持）时，在相同数据上的两次训练输出逐位相同的高斯参数，代价是每个训练步的 GPU 时间增加（RTX 5090 上 30 万个高斯、1280×720 时约 29%）。该选项支持 3DGS 训练，包括 ``--pose-opt`` 与 ``--post-processing ppisp``；``--post-processing bilateral_grid`` 暂不支持，``--depth-loss`` 还需设置 ``XLA_FLAGS=--xla_gpu_deterministic_ops=true``。适用范围见 :ref:`deterministic-gradients`。

自己的训练循环：``examples/simple_trainer.py``
----------------------------------------------

``examples/simple_trainer.py`` 用 :func:`splatax.render`、Optax 优化器和 :mod:`splatax.densify` 的策略写出训练步，便于修改损失、数据或训练对象。省略 ``--data_dir`` 时，它在自己渲染的小场景上训练：

.. code-block:: bash

   # COLMAP 场景 + DefaultStrategy + Bilateral Grid
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --normalize --test_every 8 --max_steps 30000 \
       --means_lr_final 1.6e-6 --use_bilateral_grid \
       --result_dir results/garden --save_ply

   # 3DGS-MCMC + PNG 压缩导出 + 检查点
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --strategy mcmc --normalize --test_every 8 --max_steps 30000 \
       --checkpoint_dir results/garden/ckpts --compress_png

   # 从检查点续训：原命令加上 --resume_from
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --strategy mcmc --normalize --test_every 8 --max_steps 30000 \
       --checkpoint_dir results/garden/ckpts --compress_png \
       --resume_from results/garden/ckpts/step_007000.msgpack

   # 2DGS。法线一致性与畸变正则默认在第 7000 与第 3000 步之后启用，短训练需要提前启用
   uv run python examples/simple_trainer.py --method 2dgs --max_steps 500 \
       --normal_start_iter 50 --dist_start_iter 50

数据加载方式（Grain 4 进程流式读取与主机缓存）
----------------------------------------------

``splatax-train`` 与 ``examples/simple_trainer.py`` 均使用 ``grain.samplers.IndexSampler`` + ``grain.DataLoader``，默认由 **4 个工作进程** 流式解码图像，不在主机内存或显存中缓存图像：

* ``--num-workers 4`` / ``--num_workers 4`` *（默认）*：4 个工作进程在 GPU 训练的同时从磁盘读取并解码图像。
* ``--cache-images true`` / ``--cache_images true``：把图像预先解码为 ``uint8`` 数组，存入 CUDA ``pinned_host`` 内存（不占用显存），适合多轮重复读取。
* ``--cache-images auto``：估计的解码后大小不超过 :data:`splatax.data.DEFAULT_AUTO_CACHE_MAX_BYTES`\ （4 GiB）时缓存到 ``pinned_host``，否则从磁盘流式读取。

减少致密化期间的 JIT 编译
-------------------------

``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 将高斯数量向上取整到几何增长的容量桶，只有容量改变时才重新编译训练步。``splatax-train --no-use-bucketing`` 关闭分桶，此时高斯数量每次改变都要重新编译：没有编译缓存时，Room（``--factor 4``）前 15,000 步的编译时间为 209 s，启用分桶时为 21 s。关闭分桶并不节省显存：Garden（``--factor 4``）训练到 210 万个高斯时，显存峰值为 3.29 GiB，启用分桶时为 2.67 GiB（均不含 LPIPS 网络）。

对预计增长到数百万高斯的场景，两个入口都可以改用 ``--bucket-step 1048576``。固定的大步长能减少重新编译，但会增加填充和显存占用；小场景或显存紧张时建议保留几何分桶。:class:`splatax.train.TrainConfig` 中对应的设置是 ``use_bucketing`` 和 ``bucket_step``。

``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 把 JAX 的持久编译缓存放在 ``~/.cache/splatax/jax``\ （``$XDG_CACHE_HOME/splatax/jax``），同一台机器上重复训练时直接加载各容量桶已编译的核函数，不再重新编译（garden ``default``：30k 步由 107 s 降至 89 s，前 7k 步由 31 s 降至 17 s）。首次运行仍需编译。传入 ``--no-compilation-cache`` 或设置 ``SPLATAX_COMPILATION_CACHE=0`` 可关闭；设置 ``JAX_COMPILATION_CACHE_DIR`` 可改用其他目录。缓存目录只应允许可信用户写入。在 Python 中训练时，先调用 :func:`splatax.train.enable_compilation_cache`。

高阶球谐优化器状态压缩（``--shN-moment-dtype``）
------------------------------------------------

高阶球谐系数（``shN``，``sh_degree=3`` 时每个高斯 45 个 float32）占据优化器的大部分显存。可以设置 ``TrainConfig.shN_moments``，或给 ``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 传入 ``--shN-moment-dtype``：

* ``float32`` *（默认）*：逐元素的 FP32 一阶矩与二阶矩。
* ``bfloat16_row``：推荐用于 3DGS ``default`` 训练，不损失画质。一阶矩 ``m`` 存为 BF16（舍入到最近的偶数）；利用 SH 梯度是秩 1 外积这一点，二阶矩 ``v`` 每个高斯只存 1 个 FP32 标量，形状为 ``(N, 1, 1)``，无需随机舍入，同时保留室内高光场景所需的动量平滑。
* ``rmsprop_row``：显存占用最低，适合显存紧张或高斯数量固定的大型训练（如 ``mcmc_3m``）。不保存一阶矩 ``m``\ （占位形状 ``(N, 0, 1)``，0 字节），每个高斯保留 1 个 FP32 标量二阶矩 ``v``\ （形状 ``(N, 1, 1)``），并跳过被遮挡或梯度为零的高斯的 ``shN`` 读写。显存比 ``bfloat16_row`` 再低约 12%–15%，但在 ``default`` 策略的室内高光场景上，平均 PSNR 约低 0.1 dB。
* ``bfloat16``：保留逐元素的自适应步长，``m`` 与 ``v`` 均存为 BF16；``v`` 采用确定性的 ``fmix32`` 无偏随机舍入，避免 ``beta2=0.999`` 的衰减停滞。

可选的训练加速与显存控制
------------------------

以下算法层面的优化默认关闭，不影响默认的画质与高斯数量。它们是 ``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 的选项，也是 :class:`splatax.train.TrainConfig` 与 :class:`splatax.densify.DefaultStrategy` 的字段：

* **按二阶矩跳过低敏感度的 ``shN``**：``--shn-active-ratio``\ （默认 ``1.0``，范围 ``(0, 1]``）、``--shn-active-start-iter``\ （默认 ``15000``）、``--shn-active-update-every``\ （默认 ``500``）。小于 ``1.0`` 时需搭配 ``--shN-moment-dtype bfloat16_row`` 或 ``rmsprop_row``。它利用每个高斯的标量二阶矩 ``v_row``，对低敏感度的漫反射高斯跳过高阶 SH 的读取与更新，但仍更新 ``v_row``，使后来变得有光泽的高斯能够恢复。评估与 ``state.gaussians`` 和训练时一样，把被跳过的行置零。仅 Pallas 后端支持该选项，其他后端会给出警告，并训练全部高斯的 ``shN``。
* **按重要性抽样瓦片做反向传播**：``--tile-bwd-keep-ratio``\ （默认 ``1.0``，范围 ``(0, 1]``）、``--tile-bwd-start-iter``\ （默认 ``0``）、``--tile-bwd-stop-iter``\ （默认不停止，例如设为 ``28000`` 可留出末尾的全图微调阶段）。按梯度的 L2 范数保留 16×16 瓦片（3DGS/2DGS 反向传播始终会精确地跳过梯度为零的部分）。使用 ``default`` 策略时，在致密化结束（第 ``15000`` 步）之后再开始，可避免高斯数量变化。
* **离散的多分辨率调度**：``--resolution-schedule``\ （默认为空，格式为 ``until_step:factor,...``，如 ``4000:4,10000:2``）。对目标图像做盒式下采样，并同步缩放相机内参（以及稀疏深度点的坐标）。
* **限制高斯数量与致密化之后的剪枝**：``--grow-budget-max``\ （``DefaultStrategy`` 高斯数量的二次增长上限，按 ``grad2d / count`` 取前 k 个）、``--post-prune-every``\ （默认 ``0``，即关闭）、``--post-prune-stop-iter``\ （默认 ``0``；启用剪枝时必须大于 ``0``，通常设为 ``24000``）与 ``--post-prune-opa``\ （默认 ``0.015``）。需要 ``--strategy default``。

.. code-block:: bash

   # 推荐的均衡组合（bfloat16_row + 多分辨率调度 + 少量后期剪枝）
   uv run splatax-train /path/to/360_v2/garden --factor 4 --normalize --test-every 8 \
     --shN-moment-dtype bfloat16_row \
     --resolution-schedule 4000:4,10000:2 \
     --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015 \
     --output results/garden_fast/splats.ply

   # 显存最少的组合：70% 的 shN 被精确跳过（改用 rmsprop_row，并把高斯数量限制在 250 万）
   uv run splatax-train /path/to/360_v2/bicycle --factor 4 --normalize --test-every 8 \
     --shN-moment-dtype rmsprop_row --shn-active-ratio 0.30 \
     --resolution-schedule 4000:4,10000:2 --grow-budget-max 2500000 \
     --post-prune-every 3000 --post-prune-stop-iter 24000 \
     --output results/bicycle_compact/splats.ply

交互式实时预览
--------------

用内置的 Viser 查看器在浏览器中实时查看导出的 ``.ply`` 场景：

.. code-block:: bash

   uv run splatax-view results/garden/splats.ply --scene /path/to/360_v2/garden --normalize
   # 或使用独立的查看脚本
   uv run python examples/simple_viewer.py --ply results/garden/splats.ply --mode 3dgs

Mip-NeRF 360 七个场景完整的精度、显存与耗时表见 :doc:`../tests/eval`。
