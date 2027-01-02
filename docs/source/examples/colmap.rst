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

大型场景的训练步数
^^^^^^^^^^^^^^^^^^

``--steps-scaler``（也可写成 ``--steps_scaler``）按 gsplat 的规则缩放训练计划。
例如，训练图像数量约为原来的两倍时，可以用系数 2 保持相近的每张图像采样次数。

.. code-block:: bash

   uv run splatax-train /path/to/large_scene --steps 30000 --steps-scaler 2 \
       --test-every 8 --eval-steps 7000 --save-steps 7000 \
       --checkpoint-dir results/large/ckpts --output results/large/splats.ply

本例训练 60,000 步，在第 14,000 和 60,000 步保存与评测。默认策略从第 1,000 步后开始
增密，在第 30,000 步停止，间隔为 200 步。每 6,000 步重置不透明度，每 2,000 步提高一阶球谐。

* 先解析预设和命令行覆盖值，再乘一次系数并向零取整。系数默认为 1，必须为有限正数，
  缩放后至少要有一步。启用的周期最短为一步，禁用的周期和 MCMC 的负数噪声截止值保持原样。
* 学习率的起止值、高斯数量上限、验证集划分和 2DGS 正则项的开始步号保持不变。
  分辨率切换、增密后的剪枝、位置学习率延迟、球谐活跃行和瓦片采样的时间点随之缩放。
* 续训时沿用原来的基础步数和系数。``--resume-from`` 指向实际检查点，例如
  ``results/large/ckpts/step_014000``。Python 可用
  ``TrainConfig(max_steps=30000).scaled_steps(2)`` 得到新配置。
  直接调用 ``train_and_evaluate`` 时，保存和评测列表传入实际步号。

``--strategy fast`` 还会缩放每批图像数切换和周期剪枝的时间点，保持每批图像数不变。
``--strategy fast --fewer-gaussians --steps-scaler 3`` 训练 3,000 步，末次剪枝在步号 2,250。

.. _fast-training:

1,000 步以内的训练（``--strategy fast``）
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``--strategy fast`` 用 1,000 步达到默认训练 30,000 步的质量：

.. code-block:: bash

   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --strategy fast --output results/garden_fast.ply

这些设置由 :meth:`splatax.train.TrainConfig.fast` 返回，来自 `InstantGS <https://arxiv.org/abs/2612.29510>`_ 的思路：

* 每步用四张图像训练，最后五分之一的步用两张（``TrainConfig.batch_schedule``）。图像开始时只有原宽度的四分之一，走完 60% 的步数后才是原尺寸。
* 损失为 0.35 L1 + 0.65 (1 − SSIM) + 6 L2，SSIM 的窗口为 3 × 3 像素。
* :class:`splatax.densify.FastStrategy` 沿最长轴分裂高斯，并有三次各去掉四分之一的高斯：去掉后对损失影响最小的那些。
* 尺度、旋转与高阶球谐的学习率更高，不透明度的学习率在训练中下降。
* 像素的透射率降到 0.1% 时，后面的高斯就不再参与，默认训练是 0.01%（``TrainConfig.min_transmittance``）。每步用时减少 5%，质量不变。

使用 ``--steps`` 时，所有这些时间点按比例缩放。在 Mip-NeRF 360 评测中，2,000 步的画质
超过了默认训练。若数据集包含多种图像尺寸，每步会自动从同一尺寸的图像中组批。
在 GPU 上启用分桶时，通常按 ``--cap-max``\ （默认 2,500,000）预留空间，避免场景变大时重新编译。
每轮分裂至多使数量翻倍。若剩余轮次不足以达到上限，就只为可能达到的数量预留空间，
并按 1,024 行向上取整。对较小的场景，调低上限可以进一步节省显存。

减少快速训练的高斯数
""""""""""""""""""""

使用 ``--strategy fast --fewer-gaussians`` 可以减小模型。如果细节容易丢失，建议在相同的验证视角下
对比画质。原来的 ``--strategy fast`` 设置保持不变。

.. code-block:: bash

   uv run splatax-train /path/to/360_v2/garden --factor 4 --test-every 8 \
       --strategy fast --fewer-gaussians --output results/garden_fewer.ply

在 Python 中使用 ``TrainConfig.fast(fewer_gaussians=True)``。以 1,000 步训练为例，步号从 0 开始。

* 长轴分裂的梯度阈值从 0.00045 升至 0.00055，高斯数上限从 250 万降到 190 万。
  ``--grow-grad2d`` 和 ``--cap-max`` 可以覆盖这两项。
* 第 300 步开始用一半分辨率，第 550 步恢复原分辨率。损失为
  0.2 L1 + 0.8 (1 − SSIM) + 6 L2。更早使用大图能保留细节，也增加了每步处理的像素数。
* 球谐系数每 150 步升一阶。零阶和高阶系数的学习率分别为 0.0035 和 0.0015，
  不透明度的最终学习率为 0.02。
* 在步号 200、400 和 600 的周期剪枝后，接下来的 100 步中每隔一步惩罚可见高斯的不透明度熵，
  使不透明度趋向 0 或 1。权重为 0.03，用 ``--opacity-entropy 0`` 关闭。这项更新在 Adam 之后
  单独应用，不计入当步报告的损失和用于剪枝的二阶动量。
* 在步号 750，先数出有多少个高斯的不透明度低于 0.03（``--post-prune-opa``），
  然后删除同样数量的低分高斯。分数为周期剪枝的影响估计乘以不透明度的平方，
  所以对画面影响大的低不透明度高斯也有机会保留。使用 ``--final-prune-metric opacity``
  则直接删去低于门槛的高斯。无法估计影响时按不透明度筛选。
  若所有高斯都低于门槛，保留不透明度最高的一个。
  剩下的高斯沿用原来的动量继续训练。

改变 ``--steps`` 会按比例调整上述时间点。可以用 ``FastStrategy`` 的 ``final_prune_iter``、
``final_prune_opa`` 和 ``final_prune_metric`` 调整末次剪枝。

运行 ``examples/benchmarks/bench_fast_training.py`` 比较这两组设置时，每组单独启动一个进程，
在空闲 GPU 上使用相同的数据和步数。脚本准备好所有批次，预热一轮后测量整个训练循环，
并在单独预热后测量每个验证视角的渲染时间。最后用 8 位 RGB 计算 PSNR、SSIM 和预训练
AlexNet LPIPS。图像需能全部放入内存。``--repeats 0`` 只训练一次并评测画质，不计时。

.. code-block:: bash

   uv run python examples/benchmarks/bench_fast_training.py /path/to/360_v2/garden \
       --factor 4 --repeats 3 --fewer-gaussians --output-json results/garden_fewer.json

两条命令都可以用 ``--cap-max`` 限制数量，用 ``--grow-grad2d`` 设置分裂阈值。要单独比较末次剪枝，
可在 ``--fewer-gaussians`` 后加 ``--post-prune-opa 0.04``，再分别使用
``--final-prune-metric importance`` 和 ``--final-prune-metric opacity``。
门槛决定删除数量，影响度筛选会保留部分不透明度低于门槛的高斯。

其他选项
^^^^^^^^

``--strategy mcmc`` 同时采用 3DGS-MCMC 的初始化与正则化设置（``--init-opacity 0.5 --init-scale 0.1 --opacity-reg 0.01 --scale-reg 0.01``），高斯数量最多增长到 ``--cap-max``\ （默认 ``1000000``）；命令行中显式给出的选项优先。在 Python 中，初始不透明度和尺度是 :meth:`splatax.Gaussians.from_points` 的参数，``opacity_reg`` 与 ``scale_reg`` 是 :class:`splatax.train.TrainConfig` 的字段，它们不随 ``strategy`` 改变。

``--absgrad``、``--grow-grad2d`` 与 ``--prune-opa`` 设置 :class:`splatax.densify.DefaultStrategy` 的字段。与 gsplat 一样，``--absgrad`` 还会把 ``--grow-grad2d`` 的默认值由 0.0002 提高到 0.0006，``--mode 2dgs`` 会把 ``--prune-opa`` 的默认值由 0.005 提高到 0.05。使用 ``--mode 2dgs`` 时，``--normal-loss-weight 0.05`` 与 ``--dist-loss-weight 0.01`` 启用 2DGS 的正则项，默认分别在第 7000 步与第 3000 步之后生效（由 ``--normal-start-iter`` 与 ``--dist-start-iter`` 指定）。``--eval-steps`` 在训练途中也评估验证视角。

未指定 ``--factor`` 或 ``--resolution`` 时，宽度超过 1600 像素的图像会缩小到该宽度。

指定 ``--checkpoint-dir`` 后，会在 ``--save-steps``\ （默认 ``7000``）列出的步数之后以及最后一步之后保存检查点。续训时重复原命令并加上 ``--resume-from results/garden/ckpts/step_007000``。若 ``--normalize`` 与原命令不一致，续训会报错，因为此时相机与高斯不在同一坐标系。

使用 ``--deterministic``\ （``examples/simple_trainer.py`` 同样支持）时，在相同数据上的两次训练输出逐位相同的高斯参数，代价是每个训练步的 GPU 时间增加（RTX 5090 上约 9% 至 13%）。该选项支持 3DGS 训练，包括 ``--pose-opt``、``--post-processing ppisp`` 与 ``--depth-loss``；``--post-processing bilateral_grid`` 暂不支持。适用范围见 :ref:`deterministic-gradients`。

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

图像加载（``--cache-images``）
------------------------------

``splatax-train`` 与 ``examples/simple_trainer.py`` 把每张训练图像解码一次并留在主机内存中，总计不超过 :data:`splatax.data.DEFAULT_AUTO_CACHE_MAX_BYTES`\ （4 GiB）。在 Mip-NeRF 360 场景上训练 30,000 步，每张图像会用到 100 次以上，而重新解码一次比小场景的一个训练步还慢。在一台同时运行其他程序的 AMD Ryzen 9 9950X3D 上，4 个工作进程每秒约解码 500 张 1558 × 1038 像素的图像，而从内存每秒可以拷贝约 7,000 张。

* ``--cache-images auto`` / ``--cache_images auto`` *（默认）*：图像总计不超过 4 GiB 时留在内存中，否则从磁盘流式读取。
* ``--cache-images true``：无论大小都留在内存中。
* ``--cache-images false``：由 ``--num-workers``\ （4）个进程从磁盘流式读取。

图像以 ``uint8`` 数组存放在 CUDA ``pinned_host`` 内存中，不占用显存。

减少致密化期间的 JIT 编译
-------------------------

``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 把数组填充到一定的容量，高斯数量在容量之内增长时不需要重新编译。在 GPU 上，换到更大的容量时，训练也不必等待编译：

* 训练根据上一次致密化的增长估计数组何时填满。如果在 1,000 步以内，其他线程就一边训练一边为下一个容量编译。新容量留有 2,000 步增长的余地。
* :class:`splatax.densify.MCMCStrategy` 会增加多少高斯是已知的，所以它的数组从一开始就容得下全部高斯。
* 训练步的其他变化（例如某个损失项开始生效）和下一次评测所需的程序也由这些线程提前最多 1,000 步编译。
* 第一步的编译在准备初始高斯时就已开始。

只有第一步需要等待编译。在编译缓存为空时，Garden（``--factor 4``）的前 5,000 步由 55 s 降至 23 s，其中原来有 31 s 在编译（在一块同时运行其他程序的 RTX 5090 上测得）。

``splatax-train --no-use-bucketing`` 关闭填充，此时高斯数量每次改变都要重新编译。这并不节省显存：Garden 训练到 210 万个高斯时，不填充的显存峰值为 3.29 GiB，填充时为 2.67 GiB（均不含 LPIPS 网络）。

对预计增长到数百万高斯的场景，两个入口都可以改用 ``--bucket-step 1048576``。固定的大步长能减少重新编译，但会增加填充和显存占用；小场景或显存紧张时建议保留几何分桶。:class:`splatax.train.TrainConfig` 中对应的设置是 ``use_bucketing`` 和 ``bucket_step``。

``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 把 JAX 的持久编译缓存放在 ``~/.cache/splatax/jax``\ （``$XDG_CACHE_HOME/splatax/jax``），同一台机器上重复训练时直接加载已编译的程序，不再重新编译，Garden 上的第一步由 2.1 s 降至 0.9 s。传入 ``--no-compilation-cache`` 或设置 ``SPLATAX_COMPILATION_CACHE=0`` 可关闭；设置 ``JAX_COMPILATION_CACHE_DIR`` 可改用其他目录。缓存目录只应允许可信用户写入。在 Python 中训练时，先调用 :func:`splatax.train.enable_compilation_cache`。

合并高阶球谐系数的更新（``--shN-update-every``）
------------------------------------------------

1 阶及以上的球谐系数（``shN``）占每个高斯 59 个数值中的 45 个。每一步都更新它们和两个动量，占去了训练步的大部分显存读写。它们的梯度是 3 个颜色梯度与视线方向上的基函数之积，所以每一步只保存颜色梯度；每 10 步对显存做一次遍历，按顺序完成 10 次 Adam 更新，每次使用各自的学习率。在 RTX 5090 上，Garden（430 万个高斯）每个训练步的核函数由 2.09 ms 降至 1.66 ms，Counter（120 万个高斯）由 1.02 ms 降至 0.91 ms。在 Mip-NeRF 360 的七个场景上训练 30,000 步，PSNR、SSIM 与 LPIPS 的差别不超过两次重复训练之间的差别。

* 两次更新之间的训练步使用最多 9 步之前的系数。
* 等待更新的梯度占每个高斯 61 字节，参数与动量为 292 字节。
* 评测、检查点与 ``state.gaussians`` 都包含等待中的更新。为此需要临时复制 ``shN`` 与它的动量；步数是 10 的倍数时没有等待中的更新，不需要复制。
* ``--shN-update-every N`` 或 ``TrainConfig.shN_update_every`` 可改为最多 32 步，设为 1 则每一步都更新。一步使用 ``C`` 张图像时，每张图像的梯度都要等待，因此每 ``N // C`` 步更新一次。在 CPU 上总是每一步都更新。

模型的存储方式（``--storage``）
-------------------------------

训练步以 float32 计算，但两步之间保存的数组可以更短。在大场景上，GPU 有一半以上的时间在读写模型，因此缩短数组也会加快训练。``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 的选项 ``--storage``，或 ``TrainConfig.storage``，用来选择类型。括号内是使用 3 阶球谐时每个高斯连同两个 Adam 动量的字节数：

* ``compact`` *（默认，292 字节）*：``shN`` 的 45 个系数存为 float16，每个系数的两个动量合用 16 位；其余 14 个参数存为 float32，动量存为 bfloat16。
* ``float32`` *（708 字节）*：不做任何舍入，画质相同。
* ``rmsprop_row`` *（206 字节）*：在 ``compact`` 的基础上，``shN`` 每个高斯只有 1 个 float32 二阶矩，没有一阶矩。适合显存紧张或高斯数量固定的大型训练（如 ``mcmc_3m``），下文的 ``--shn-active-ratio`` 也需要它。在 ``default`` 策略的室内高光场景上，平均 PSNR 约低 0.1 dB。

两个动量合用的 16 位中，10 位给二阶矩（每两倍之间分 16 级），6 位给一阶矩与二阶矩平方根的比值，也就是 Adam 每一步的步长。

一次更新可能小于短类型中相邻两个数的间距，所以系数、二阶矩与该比值会随机向上或向下舍入，概率使均值保持不变；随机数来自种子与步数的哈希（``fmix32``）。``state.gaussians`` 与导出的文件始终是 float32。续训时可以换用另一种存储方式，检查点中的数组会自动转换。

可选的训练加速与显存控制
------------------------

以下算法层面的优化默认关闭，不影响默认的画质与高斯数量。它们是 ``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 的选项，也是 :class:`splatax.train.TrainConfig` 与 :class:`splatax.densify.DefaultStrategy` 的字段：

* **按二阶矩跳过低敏感度的 ``shN``**：``--shn-active-ratio``\ （默认 ``1.0``，范围 ``(0, 1]``）、``--shn-active-start-iter``\ （默认 ``15000``）、``--shn-active-update-every``\ （默认 ``500``）。小于 ``1.0`` 时需搭配 ``--storage rmsprop_row``。它利用每个高斯的标量二阶矩 ``v_row``，对低敏感度的漫反射高斯跳过高阶 SH 的读取与更新，但仍更新 ``v_row``，使后来变得有光泽的高斯能够恢复。评估与 ``state.gaussians`` 和训练时一样，把被跳过的行置零。仅 Pallas 后端支持该选项，其他后端会给出警告，并训练全部高斯的 ``shN``。
* **按重要性抽样瓦片做反向传播**：``--tile-bwd-keep-ratio``\ （默认 ``1.0``，范围 ``(0, 1]``）、``--tile-bwd-start-iter``\ （默认 ``0``）、``--tile-bwd-stop-iter``\ （默认不停止，例如设为 ``28000`` 可留出末尾的全图微调阶段）。按梯度的 L2 范数保留 16×16 瓦片（3DGS/2DGS 反向传播始终会精确地跳过梯度为零的部分）。使用 ``default`` 策略时，在致密化结束（第 ``15000`` 步）之后再开始，可避免高斯数量变化。
* **离散的多分辨率调度**：``--resolution-schedule``\ （默认为空，格式为 ``until_step:factor,...``，如 ``4000:4,10000:2``）。对目标图像做盒式下采样，并同步缩放相机内参（以及稀疏深度点的坐标）。
* **限制高斯数量与致密化之后的剪枝**：``--grow-budget-max``\ （``DefaultStrategy`` 高斯数量的二次增长上限，按 ``grad2d / count`` 取前 k 个）、``--post-prune-every``\ （默认 ``0``，即关闭）、``--post-prune-stop-iter``\ （默认 ``0``；启用剪枝时必须大于 ``0``，通常设为 ``24000``）与 ``--post-prune-opa``\ （默认 ``0.015``）。需要 ``--strategy default``。

.. code-block:: bash

   # 推荐的均衡组合（多分辨率调度 + 少量后期剪枝）
   uv run splatax-train /path/to/360_v2/garden --factor 4 --normalize --test-every 8 \
     --resolution-schedule 4000:4,10000:2 \
     --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015 \
     --output results/garden_fast/splats.ply

   # 显存最少的组合：70% 的 shN 被精确跳过（改用 rmsprop_row，并把高斯数量限制在 250 万）
   uv run splatax-train /path/to/360_v2/bicycle --factor 4 --normalize --test-every 8 \
     --storage rmsprop_row --shn-active-ratio 0.30 \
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
