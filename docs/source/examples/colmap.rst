拟合 COLMAP 场景
================

.. currentmodule:: splatax

``splatax`` 同时提供便于修改与扩展的独立训练脚本（``examples/simple_trainer.py``）与融合零拷贝 CLI 训练器（``splatax-train``），用于从 COLMAP 数据集重建 3DGS、2DGS 与 3DGUT 场景。

使用 ``splatax-train`` 快速训练
-------------------------------

``splatax-train`` 运行完整的编译版 :class:`splatax.training.Trainer`，内置融合 6 张量 :class:`SelectiveAdam`、``means_lr`` 指数衰减（默认降至 ``1.6e-6``，见 ``--means-lr-final``）、容量分桶与 4 进程 Grain 数据流；Orbax 检查点（``--checkpoint-dir``）为可选项：

.. code-block:: bash

   # 在 Mip-NeRF 360 场景（如 garden 4x 下采样）上运行 3DGS Default
   uv run splatax-train /path/to/360_v2/garden \
       --factor 4 --normalize --test-every 8 \
       --mode 3dgs --strategy default \
       --means-lr-final 1.6e-6 \
       --steps 30000 \
       --checkpoint-dir results/garden/ckpts \
       --output results/garden/splats.ply

   # 3DGS-MCMC + 外观补偿（Bilateral Grid 或 PPISP）+ 相机位姿优化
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

``--strategy mcmc`` 同时采用 3DGS-MCMC 的初始化与正则化设置（``--init-opacity 0.5 --init-scale 0.1 --opacity-reg 0.01 --scale-reg 0.01``），高斯数量最多增长到 ``--cap-max``\ （默认 ``1000000``）；命令行中显式给出的选项优先。在 Python 中需自行设置 :class:`splatax.training.TrainConfig` 的这些字段，它们不随 ``strategy`` 改变。

``--seed``、``--sh-degree``、``--antialiased``\ （仅限 3DGS）、``--absgrad``、``--grow-grad2d`` 与 ``--prune-opa`` 设置 :class:`splatax.training.TrainConfig` 的同名字段；``--absgrad`` 还会把 ``--grow-grad2d`` 的默认值由 0.0002 提高到 0.0006。使用 ``--mode 2dgs`` 时，``--prune-opa`` 的默认值由 0.005 提高到 0.05，与 gsplat 一致；``--normal-loss-weight 0.05`` 与 ``--dist-loss-weight 0.01`` 启用 2DGS 的正则项，默认分别在第 7000 步与第 3000 步之后生效（由 ``--normal-start-iter`` 与 ``--dist-start-iter`` 指定）。``--eval-steps`` 在训练途中也评测验证视角。

未指定 ``--factor`` 或 ``--resolution`` 时，宽度超过 1600 像素的图像会缩小到该宽度。

指定 ``--checkpoint-dir`` 后，会在 ``--save-steps``\ （默认 ``7000``）列出的步数之后以及最后一步之后保存检查点。续训时重复原命令并加上 ``--resume-from results/garden/ckpts/step_007000``。若 ``--normalize`` 与原命令不一致，续训会报错，因为此时相机与高斯不在同一坐标系。

使用 ``--deterministic``\ （``examples/simple_trainer.py`` 同样支持）时，在相同数据上的两次训练输出逐位相同的高斯参数，代价是每个训练步的 GPU 时间增加（RTX 5090 上 30 万个高斯、1280×720 时约 29%）。该选项支持 3DGS 训练，包括 ``--pose-opt`` 与 ``--post-processing ppisp``；``--post-processing bilateral_grid`` 暂不支持，``--depth-loss`` 还需设置 ``XLA_FLAGS=--xla_gpu_deterministic_ops=true``。适用范围详见 :ref:`deterministic-gradients`。

独立研究脚本 ``examples/simple_trainer.py``
-------------------------------------------

面向研究原型验证，可运行 ``examples/simple_trainer.py``；省略 ``--data_dir`` 时将自动运行内置合成多视角场景：

.. code-block:: bash

   # COLMAP 场景 + DefaultStrategy + Bilateral Grid
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --normalize --test_every 8 --max_steps 30000 \
       --means_lr_final 1.6e-6 --use_bilateral_grid \
       --result_dir results/garden --save_ply

   # 3DGS-MCMC + PNG 码本压缩导出 + Orbax 检查点保存
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --strategy mcmc --normalize --test_every 8 --max_steps 30000 \
       --checkpoint_dir results/garden/ckpts --compress_png

   # 从 Orbax 检查点恢复训练：原命令加上 --resume_from
   uv run python examples/simple_trainer.py \
       --data_dir /path/to/360_v2/garden --resolution 4 \
       --strategy mcmc --normalize --test_every 8 --max_steps 30000 \
       --checkpoint_dir results/garden/ckpts --compress_png \
       --resume_from results/garden/ckpts/step_007000

   # 2DGS 独立训练脚本；法线一致性与畸变正则默认在第 7000 与第 3000 步之后启用，
   # 短训练需要提前启用
   uv run python examples/simple_trainer_2dgs.py --max_steps 500 \
       --normal_start_iter 50 --dist_start_iter 50

数据加载模式（Grain 4 进程流式读取与主机缓存）
----------------------------------------------

``splatax-train`` 与 ``examples/simple_trainer.py`` 均基于 ``grain.samplers.IndexSampler`` + ``grain.DataLoader``，默认以 **4 个独立工作进程** 流式解码图像，不在主机内存（Host RAM）或 GPU 显存中缓存图像：

* ``--num-workers 4`` / ``--num_workers 4`` *（默认）*：通过 4 个工作进程与 GPU 训练并行地从磁盘流式解码图像。
* ``--cache-images true`` / ``--cache_images true``：将紧凑 ``uint8`` RGB 图像预解码至 CUDA ``pinned_host`` 内存（不占用 GPU 显存），适合多轮重复读取。
* ``--cache-images auto``：当预估解码大小不超过 ``DEFAULT_AUTO_CACHE_MAX_BYTES``\ （4 GiB）时自动缓存至 ``pinned_host``，否则回退为磁盘流式读取。

减少致密化期间的 JIT 编译
---------------------------

``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 将高斯数量向上取整到几何增长的容量桶，
只有容量改变时才重新编译训练步。``splatax-train --no-use-bucketing`` 关闭分桶，此时高斯数量每次改变都要
重新编译：没有编译缓存时，Room（``--factor 4``）前 15,000 步的编译时间为 209 s，启用分桶时为 21 s。
关闭分桶并不节省显存：Garden（``--factor 4``）训练到 210 万个高斯时，显存峰值为 3.29 GiB，启用分桶时为
2.67 GiB（均不含 LPIPS 网络）。

对预计增长到数百万高斯的场景，两个入口都可以改用 ``--bucket-step 1048576``。固定大步长减少换桶和重编译，
但会增加填充和显存开销；小场景或显存受限时建议保留几何分桶。
在 Python 中，分桶默认关闭，由 ``TrainConfig(use_bucketing=True)`` 启用，``bucket_step`` 设置步长。

``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 默认把 JAX 持久化编译缓存放在
``~/.cache/splatax/jax``（``$XDG_CACHE_HOME/splatax/jax``），同机重复训练时直接加载各容量分桶已编译的
kernel，不再重新编译（garden ``default``：30k 步由 107 s 降至 89 s，前 7k 步由 31 s 降至 17 s）。首次运行
仍需编译。传入 ``--no-compilation-cache`` 或设置 ``SPLATAX_COMPILATION_CACHE=0`` 可关闭；设置
``JAX_COMPILATION_CACHE_DIR`` 可改用其他目录。缓存目录仅应允许可信用户写入。在 Python 中训练时，先调用
:func:`splatax.utils.enable_compilation_cache`。

高阶球谐优化器状态压缩（``--shN-moment-dtype``）
------------------------------------------------

高阶球谐系数 ``shN`` （``sh_degree=3`` 时每个高斯 45 个 float32）通常占据 Adam 状态的大部分显存与访存带宽。可通过 ``TrainConfig.shN_moment_dtype`` 或 ``splatax-train --shN-moment-dtype`` （``examples/benchmarks/eval_m360.py`` 同步支持）按需选择：

* ``float32`` *（默认）*：标准逐元素 FP32 一/二阶矩。
* ``bfloat16_row``：3DGS ``default`` 通用无损加速首选；一阶矩 ``m`` 存为 BF16（RNE），二阶矩 ``v`` 利用 SH 反向秩 1 外积结构存为每高斯 1 个 FP32 标量（形状 ``(N, 1, 1)``），无需随机舍入，同时保留室内高光场景所需动量平滑。
* ``rmsprop_row``：极限省显存与固定点数重负载（如 ``mcmc_3m``）首选；去掉一阶矩 ``m``\ （占位形状 ``(N, 0, 1)``），仅保留每高斯 1 个 FP32 标量二阶矩 ``v``\ （形状 ``(N, 1, 1)``），并跳过遮挡/零梯度高斯的 ``shN`` 权重读写（相比 ``bfloat16_row`` 显存再降约 12%–15%，但在无动量平滑的 ``default`` 室内高光场景上 PSNR 可能略低约 0.1 dB）。
* ``bfloat16``：需要严格逐通道自适应步长时的折中选项；一/二阶矩均存为 BF16，二阶矩写回采用确定性 ``fmix32`` 无偏随机舍入以避免 ``beta2=0.999`` 衰减停滞。

可选训练加速与显存控制选项
----------------------------

以下算法级优化默认全部关闭（不改变默认精度与高斯数量），均可通过 ``TrainConfig``、``splatax-train`` 与 ``examples/benchmarks/eval_m360.py`` 按需组合启用：

* **动态 ``v_row`` Fisher 门控跳过漫反射 ``shN``**\ ：``--shn-active-ratio``\ （默认 ``1.0``，范围 ``(0, 1]``）、``--shn-active-start-iter``\ （默认 ``15000``）、``--shn-active-update-every``\ （默认 ``500``）。小于 ``1.0`` 时需搭配 ``--shN-moment-dtype bfloat16_row`` 或 ``rmsprop_row``；复用逐高斯二阶矩 ``v_row`` 跳过低敏感度高斯的 ``shN`` 前向读取与权重更新，同时保留 ``v_row`` 更新以允许重新激活，且 ``evaluate()``、``export()`` 与 ``eval_m360.py`` 快照会自动对非活跃 ``shN`` 置零。仅 Pallas 后端支持该选项，其他后端会给出警告，并训练全部高斯的 ``shN``。
* **重要性 Tile 反向采样**：``--tile-bwd-keep-ratio``\ （默认 ``1.0``，范围 ``(0, 1]``）、``--tile-bwd-start-iter``\ （默认 ``0``）、``--tile-bwd-stop-iter``\ （默认不停止，可设如 ``28000`` 留出末尾全图微调窗口）。按 16×16 tile 梯度 L2 范数筛选参与光栅化反向的 tile（零 cotangent 像素/tile 早退在 3DGS/2DGS 反向中始终开启且保持精确）。``default`` 策略建议在致密化结束（``15000`` 步）后开启。
* **离散多分辨率课程调度**：``--resolution-schedule``\ （默认为空，格式 ``until_step:factor,...``，如 ``4000:4,10000:2``）。使用缓存 JIT 盒式降采样同步缩放图像与相机内参（及存在时的稀疏深度坐标）。
* **预算受限致密化与后期不透明度裁剪**：``--grow-budget-max``\ （``DefaultStrategy`` 二次预算上限，按设备端 top-k ``grad2d / count`` 限流）、``--post-prune-every``\ （默认 ``0`` 关闭）、``--post-prune-stop-iter``\ （默认 ``0``，启用裁剪时需大于 ``0``，通常设为 ``24000``）、``--post-prune-opa``\ （默认 ``0.015``）。仅支持 ``--strategy default`` 且需启用分桶（在 Python 中设置 ``use_bucketing=True``）。

.. code-block:: bash

   # 通用无损加速推荐组合（bfloat16_row + 多分辨率调度 + 后期轻量裁剪）
   uv run splatax-train /path/to/360_v2/garden --factor 4 --normalize --test-every 8 \
     --shN-moment-dtype bfloat16_row \
     --resolution-schedule 4000:4,10000:2 \
     --post-prune-every 3000 --post-prune-stop-iter 24000 --post-prune-opa 0.015 \
     --output results/garden_fast/splats.ply

   # 极限显存与 70% 精确稀疏 shN（换用 rmsprop_row 并叠加 2.5M 高斯上限）
   uv run splatax-train /path/to/360_v2/bicycle --factor 4 --normalize --test-every 8 \
     --shN-moment-dtype rmsprop_row --shn-active-ratio 0.30 \
     --resolution-schedule 4000:4,10000:2 --grow-budget-max 2500000 \
     --post-prune-every 3000 --post-prune-stop-iter 24000 \
     --output results/bicycle_compact/splats.ply

交互式实时预览
--------------

使用内置 Viser 查看器在浏览器中实时检查导出的 ``.ply`` 场景：

.. code-block:: bash

   uv run splatax-view results/garden/splats.ply --scene /path/to/360_v2/garden --normalize
   # 或使用独立预览脚本
   uv run python examples/simple_viewer.py --ply results/garden/splats.ply --mode 3dgs

完整 Mip-NeRF 360 七场景精度、显存与训练耗时表见 :doc:`../tests/eval`。
