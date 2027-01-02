**简体中文** | [English](CHANGELOG_EN.md)

# 更新日志

本文档记录 `splatax` 的所有重要变更。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 新增
- `splatax-train` 新增 `--batch-schedule`（对应 `parse_batch_schedule_arg`）、`--min-transmittance`、`--ssim-lambda`、`--ssim-window`、`--l2-lambda`、`--tile-size`、`--lpips-net` 与 `--eval-color-correct` 命令行选项。
- `splatax-view` 与 `SplatViewRenderer` 新增 `--mode`（`3dgs`/`2dgs`）、`--antialiased` 以及基于 `splatax.inference` 的 `--fast-inference` / `--sh-compression` 高速 FP16 渲染支持。
- `examples/benchmarks/eval_m360.py` 与 `warm_cache.py` 新增 `fast` 和 `fast_fewer` 快速训练预设（通过 `--configs fast fast_fewer` 启用），并在报告中输出 Table 4 汇总表。
- `splatax-train --steps-scaler` 和 `TrainConfig.scaled_steps()` 按 gsplat 规则调整大型场景的训练、增密及球谐计划。命令行也会调整保存和评测步号。
- `splatax-train --strategy fast --fewer-gaussians` 和 `TrainConfig.fast(fewer_gaussians=True)` 限制模型大小，提前学习高阶球谐系数，分阶段惩罚不透明度熵，并在训练进度达到 75% 时根据影响和不透明度再剪枝一次。原有快速训练设置不变。可用 `examples/benchmarks/bench_fast_training.py` 比较两者的训练耗时和画质。
- **1,000 步以内的训练**：`splatax-train --strategy fast` 与 `TrainConfig.fast()` 用 1,000 步达到默认训练 30,000 步的质量。Mip-NeRF 360 七个场景的平均值为 PSNR 29.15 dB、SSIM 0.883、LPIPS 0.127，默认训练为 29.09 dB、0.877、0.130；高斯平均 166 万个，默认训练为 280 万个。`--steps` 按比例缩放其中的所有时间点：在 Counter、Kitchen、Garden 与 Bicycle 上，2,000 步的平均 PSNR 比默认训练高 0.6 dB。这些设置来自 [InstantGS](https://arxiv.org/abs/2612.29510) 的思路，去掉了消融实验中没有作用的部分。
- `splatax.densify.FastStrategy`：沿最长轴分裂高斯，并定期去掉对损失影响最小的高斯。
- `TrainConfig` 的 `batch_schedule`（每步的图像数）、`scales_lr_final`、`opacities_lr_final`、`quats_lr_final`、`ssim_window`、`l2_lambda` 与 `min_transmittance`。像素的透射率降到 `min_transmittance` 时，后面的高斯就不再参与（Pallas、CuTe 与纯 JAX 后端全部支持）：`TrainConfig.fast()` 用 1e-3，默认训练用 1e-4，每步用时因此减少 5%。
- `train_step` 可以接收多个 `Batch`，它们的图像组成一步，不需要先拼接。
- `fused_l1_ssim_loss` 的 `window_size` 与 `l2_lambda`。GPU 核函数支持 3 到 11 像素的窗口与任意权重，此前只支持 11 像素与 `ssim_lambda=0.2`。

### 修复
- `train_and_evaluate` 使用 `batch_schedule`（含 `--strategy fast`）时支持包含不同图像尺寸的数据集，每步自动从同一尺寸的图像中组批。
- `TrainConfig.scaled_steps()` 丢弃被截断为零长度的 `batch_schedule` / `resolution_schedule` 阶段，`TrainConfig` 对相同截止步号保持原序稳定排序。
- `splatax.io.load_ply` 和 `splatax-view` 读取 InstantGS 的 PLY 文件时会按 `f_rest_exponent` 还原高阶球谐系数。此前直接使用文件中的 8 位整数，导致颜色错误。新增 `examples/benchmarks/eval_instantgs.py`，可在相同验证图像上对比两个渲染器的画质。
- 检查点记录上一次按空间位置排序的步号，避免在停止分裂后续训时重复排序。旧检查点仍可读取。
- 快速训练在图像分辨率不变时提高球谐阶数，也会提前编译所需的训练步骤。
- 末次剪枝直接比较不透明度的 logit，避免 NumPy 和 JAX 因舍入差异把恰在门槛上的高斯计入删除数量。
- `FastStrategy` 按行号打破分数相同的并列，避免周期剪枝超出预算或分裂时浪费空位。即使所有高斯都低于不透明度门槛，也至少保留一个。

### 变更
- **核心解耦 `flax` 与解除 Git URL 依赖钉死**：全部核心不可变 pytree 数据类（`Gaussians`、`Cameras`、`TrainState` 等）已从 `flax.struct.PyTreeNode` 迁移至纯 JAX 的 `jax.tree_util.register_dataclass` 实现，`splatax.train` 也不再在初始化辅助状态时依赖 `flax.nnx`。`flax` 降级为可选的 `splatax[nn]` 附加依赖（仅 `splatax.nn` 中的 5 个 Flax NNX 模块需要），核心安装不再包含 Git URL 或需要 `git`。
- `train_and_evaluate` 与 `splatax-train` 使用 `resolution_schedule` 时，由加载图像的线程缩小图像并舍入为 8 位，不再在每一步中由 GPU 计算。
- 安装包不再附带 `LICENSE.fused_ssim`：旧的损失核移植自 fused-ssim，新的核不含其中的代码。

### 性能优化
- **Pallas 与 CuTe 核心 GPU 核函数微架构极限优化**（在 RTX 5090 `sm_120a` 上经同进程交错 ABAB CUPTI 实测验证）：
  - **Pallas Mosaic GPU 后端**：
    - `isect` 瓦片相交核函数将内联瓦片位图从 3×3 升级至 4×4（单 `int32` 打包 16 位掩码 + 15 位基址，支持最高 32,767 瓦片 / 4K 分辨率），提高内联暂存容量至 512 项，并在 `coop_large` 路径启用共享内存合并写回、外提写入边界检查，同时扩展至多相机场景；`_isect_emit` 在 30 万高斯单相机 720p 减少 **22.2%**（52.16 → 40.66 µs）、60 万高斯 1080p 减少 **4.4%**（123.79 → 119.47 µs），4 相机场景 720p 减少 **43.1%**、1080p 减少 **23.7%**（逐位一致），`_count_tiles_pallas` 减少 **1.3%**。
    - 3DGS 反向光栅化（`_rasterize_3dgs_fused_bwd`）将像素着色改为无分支选择并复用 `weight`、特化 `k == 0` 累加与检查点近似倒数（维持 63 寄存器、零溢出），720p 减少 **4.2%**（127.17 → 121.09 µs），1080p 减少 **4.2%**（214.16 → 205.81 µs）。
    - Eval3D / 3DGUT 反向光栅化（`_rasterize_eval3d_fused_bwd`）将每通道回传点积压缩为 2 个标量并将 `hd` 开方改为单指令近似开方（720p RGBD+法线寄存器由 135 降至 118，跨越 128 寄存器门槛实现 3 → 4 CTA/SM），720p RGB 减少 **3.5%**（391.05 → 377.56 µs）、720p RGBD+法线减少 **12.9%**（604.10 → 526.17 µs）、1080p RGB 减少 **4.1%**（745.78 → 715.24 µs）。
    - 推理光栅化（`inference_fused`）将每批暂存数 `_BATCH` 由 128 调整为 64（共享内存减半至 5,121 B，释放 L1 容量并维持 40 寄存器 / 100% 占用率），720p 减少 **2.6%**，1080p 减少 **3.0%**，10 万高斯稀疏场景减少 **1.5%**，低不透明度场景零回退。
    - 3DGS 投影反向与融合 Adam 消除 3 处 `rcp.rn` 慢路径 `CALL` 改用内联 1 步牛顿迭代倒数，并将 Adam `sqrt` 改为单指令近似开方，融合更新减少 **2.0%**（27.06 → 26.56 µs，逐位一致）。
  - **CuTe DSL 后端**：
    - 推理光栅化（`_infer_rast_rgbt_f16_kernel`）、HiGS `macro16` 推理光栅化（`_infer_rast_macro16_kernel`）与前向光栅化（`_forward_3dgs_kernel`）采用每 CTA 单次 4×4 椭圆位图裁剪（`_blocks_of_tile_3dgs`）、单指令 `ex2.approx.ftz.f32`、逆序入槽 + `bfind.u32`、共享内存预缩放二次型与无分支混合（AoS/SoA 逐位一致）；`tile_size=16` 推理在 720p 减少 **28.5%**（88.32 → 63.02 µs，39 寄存器）、1080p 减少 **27.1%**（176.19 → 128.51 µs）、低不透明度场景减少 **31.9%**（237.88 → 161.92 µs）；HiGS `macro16`（`tile_size=8`）在 720p 减少 **19.2%**（93.09 → 75.26 µs，48 → 40 寄存器）、1080p 减少 **16.6%**（164.51 → 137.23 µs）、低不透明度场景减少 **21.8%**（209.52 → 163.81 µs）；3DGS 前向在 720p 减少 **15.7%**（90.97 → 76.88 µs，40 寄存器）、1080p 减少 **15.0%**（182.11 → 154.53 µs）、低不透明度场景减少 **18.3%**（233.02 → 190.27 µs）。
    - 3DGS 反向光栅化（`_backward_3dgs_fused_kernel`）采用无分支两像素着色、单指令 `ex2.approx.ftz.f32`、warp 0 单次 CTA 级块裁剪与预缩放二次型、`dx` 外提和 `bfind.u32`（寄存器 48 → 46，零溢出），720p 减少 **11.3%**（176.88 → 157.04 µs），1080p 减少 **10.0%**（347.42 → 312.38 µs）。
    - 2DGS 前反向光栅化（`_rasterize_2dgs_fwd` / `_rasterize_2dgs_bwd_fused`）外提 `hu`/`hv`/`m` 至两像素循环外，采用 `ex2.approx.ftz.f32`、`sqrt.approx.f32`、`bfind.u32`、`LDS.128` 与单 2 迭代裁剪循环：前向减少 **5.4%–5.7%**（逐位一致），反向减少 **7.8%–10.8%**。
    - Eval3D / 3DGUT 前反向光栅化（`_rasterize_eval3d_fwd` / `_rasterize_eval3d_bwd_fused`）引入每 warp 3D 射线包围盒裁剪、8-warp 256 线程 16×16 64-高斯双缓冲 `cp.async` 前向核函数、LPT 瓦片调度、检查点优先 Split-K 反向、标量回传点积、单指令 FTZ PTX（`rsqrt/rcp/ex2/lg2.approx.ftz`）、Blackwell 256 位加载 `ld.global.v8.b32` 与 Hopper+ `red.relaxed.gpu.global.add.v4.f32`：前向在 720p RGB 减少 **26.4%**（215.84 → 158.86 µs）、720p RGBD+法线减少 **30.4%**（296.78 → 206.70 µs）、1080p RGB 减少 **17.0%**（362.33 → 300.78 µs）；反向分别减少 **20.1%**（479.40 → 383.29 µs）、**23.7%**（755.77 → 576.73 µs）与 **16.4%**（886.25 → 741.29 µs）。
    - `isect` AccuTile 消除全部 `div.rn.f32` 与 `sqrt.rn.f32` 慢路径 `CALL`、全场景启用 4×4 内联瓦片位图与 SMEM `coop_large` 发射并移除冗余 `s_fids` 写入（30 万高斯计数减少 **30.2%**、全场景发射减少 **26.5%–43.0%**、总相交减少 **10.2%–17.6%**；消除 `sqrt.rn` `CALL` 后寄存器 56 → 46，`emit_tiles_acc` 再降 **5.5%–7.5%**；同步对齐 `_emit_one_coop` 倒数一致性）。
- 从检查点恢复训练时，加载完成后立即在后台预编译当前阶段、后续临近阶段及步长更新程序，减少续训首步与阶段切换的编译停顿。
- 快速训练按剩余的分裂轮次估算最大高斯数。在小场景的短训练中，GPU 不再为无法达到的数量预留显存。
- **每步多张图像的 3DGS 训练**：Pallas 后端的核函数一次处理一步的全部相机，此前投影、激活、颜色与优化器各用自己的核函数。对 60 万个高斯与四张图像，核函数的总时间在 390 × 260 像素时减少 19%，在 1558 × 1038 像素时减少 11%。损失也由一个核函数处理全部图像，不再逐张截取。CuTe 后端同样在多相机步中将 3DGS 投影反向与四元数/缩放 Adam 融合到单个核函数中，不再对每个相机重复计算世界协方差或额外走自动微分反向。
- **训练时主机的工作更少**：每步占用主线程的 CPU 时间由 0.42 ms 降至 0.28 ms，每步四张图像时由 1.0 ms 降至 0.45 ms。加载图像的线程提前算好图像的顺序；推迟到几步之后的高阶球谐系数更新直接使用已在显存中的学习率，不再为它们传输。全部相机一次传到显存，不再逐个传输。
- **CuTe 后端的 L1 + SSIM 损失**：改用 Pallas 后端自 0.2.0 起的算法，所需时间不到原来的一半：1558 × 1038 像素的图像由 139 µs 降至 64 µs（RTX 5090）。`sm_90` 之前的 GPU 使用这个后端，例如 RTX 30 与 40 系列；核函数也能为它们编译。使用 2DGS 训练时，损失直接读取带深度通道的图像，不再先拷贝颜色。

## [0.2.3] - 2026-12-30

### 变更
- **JAX 0.12.2**：依赖改为 `jax[cuda13]>=0.12.2,<0.12.3`。最新的发布版 `flax 0.12.12` 在它下面无法导入，因此安装 flax 主分支的一个固定提交（`0cd5f1f`），安装时需要 `git`。训练步的核函数总时间、峰值显存与编译时间和 JAX 0.12.1 没有可测的差别。

### 性能优化
- **渲染时主机更快**：使用 Pallas 后端时，`render` 与 `splatax.inference.render` 不再等图像算完才读取显存是否够用的标志。一个核函数在数完（瓦片，高斯）相交对后立即把数目写入主机内存，函数随即返回，GPU 还在渲染时就可以开始下一个视角。核函数改为逐个启动，不再组成 CUDA 图，因此第一个核函数开始得更早，调用时也不再向显存拷贝任何数据。用 Nsight Systems 测量，评测中主机为每个视角额外花费的时间，在 Garden（430 万个高斯）上由 0.42 ms 降至 0.17 ms，在使用 2DGS 的 Counter（70 万个）上由 0.43 ms 降至 0.19 ms。图像不变。测量一个视角的耗时要用 `jax.block_until_ready`。
- **编译训练步与 `render`** 时，XLA 不再在 GPU 上试跑小算子的多种实现。试跑会临时占用最多 288 MiB 显存，在 JAX 0.12.2 下更频繁。核函数的速度不变。

### 文档与评测
- 评测页与 README 的验证渲染耗时改为这个版本的结果：默认 3DGS 平均每张图由 0.82 ms 降至 0.66 ms（`gsplat 1.6.0` 为 6.52 ms），2DGS 由 0.71–0.81 ms 降至 0.57–0.68 ms。训练耗时、显存与质量仍是 `v0.2.1` 的 70 组结果，训练的核函数与它相同。

## [0.2.2] - 2026-12-30

### 性能优化
- **渲染**：在 GPU 上，不求梯度并且不在 `jax.jit` 之内的 `render` 改用训练步的前向投影：一个核函数激活参数、投影，并只为可见的高斯计算球谐颜色。此前激活、投影与颜色各由一个核函数遍历全部高斯。渲染一个视角的 GPU 时间，在 Garden（430 万个高斯）上由 0.97 ms 降至 0.67 ms，在 Counter（120 万个）上由 0.47 ms 降至 0.43 ms；使用 2DGS 时，在 Garden（240 万个）上由 0.71 ms 降至 0.46 ms，在 Counter（70 万个）上由 0.43 ms 降至 0.37 ms。渲染 Garden 时，除模型本身之外的峰值显存由 517 MB 降至 405 MB。图像基本不变：206 张测试图像中有 201 张逐位相同，其余只有个别像素改变，最多 0.0015。`evaluate` 与 `splatax-view` 同样变快。这要求每次渲染一台相机，并传入 `Gaussians`，而不是 `ActivatedGaussians`。CuTe 后端只有 3DGS 变快，在 Garden 上 GPU 时间减少 10%，个别像素最多改变 0.005。

### 文档与评测
- 评测页、README 与文档首页改为 `v0.2.1` 在 Mip-NeRF 360 上的 70 组结果。在同一块空闲的 RTX 5090 上，总训练耗时为 44 分钟，`v0.1.8` 为 81 分钟，`gsplat 1.6.0` 为 449 分钟。每组配置的峰值显存比 `v0.1.8` 低 37% 至 56%。微基准与推理渲染器的对比仍是 `v0.1.7` 与 `v0.1.8` 的结果。
- 评测页与 README 的验证渲染耗时改为这个版本的结果：默认 3DGS 平均每张图由 0.95 ms 降至 0.82 ms（`gsplat 1.6.0` 为 6.52 ms），2DGS 由 0.91–1.01 ms 降至 0.71–0.81 ms。训练程序与 `v0.2.1` 相同，因此训练耗时、显存与质量仍是那 70 组的结果。

## [0.2.1] - 2026-12-29

### 修复
- 在 GPU 上，如果手动修改步号，使十步以上都不经过 10 的倍数，`train_step` 会写到数组之外（0.2.0），例如用 `state.replace(step=...)` 反复执行同一步。这会损坏其他数组，或以 `CUDA_ERROR_ILLEGAL_ADDRESS` 中止程序。正常训练的步号逐一增加，不受影响。
- `examples/benchmarks/bench_throughput.py` 正是这样重复同一步，性能页给出的命令因此会崩溃（0.2.0）。现在每次都从同一个状态开始，计时连续十步，结果也包含每十步一次的高阶球谐更新。

## [0.2.0] - 2026-12-29

到 0.1.11 为止，接口沿用 `gsplat`。现在改为 JAX 与 Flax 的风格：高斯、相机与训练状态都是不可变的 pytree，由纯函数返回新的值。旧名字已全部删除，需要它们的程序可以继续使用 0.1.11。[迁移指南](docs/source/migration/migration_v02.rst)列出每个旧名字对应的新名字。`splatax-train` 与 `splatax-view` 的选项（`--shN-moment-dtype` 除外，它改为 `--storage`）、PLY 文件以及 `splatax-train` 0.1 的检查点照常可用；反过来，0.1.11 不能读取新的检查点。更新已有的安装时需要重新运行 `uv sync` 或 `pip install`，因为 `splatax-train` 命令所在的模块变了。带 `--deterministic` 的训练得到的模型与 0.1.11 不同。

### 变更
- **渲染**：`splatax.render(gaussians, cameras, config)` 取代 `rasterization` 与 `rasterization_2dgs`。`RenderConfig` 选择 3DGS、2DGS 或 3DGUT 以及要计算的图像，结果按名字取用，例如 `out.rgb` 与 `out.depth`。互相冲突的设置会报错。
- **训练**：`splatax.train` 的 `create_state`、`train_step`、`evaluate` 与 `save_checkpoint` 取代 `Trainer` 类。训练步直接使用旧状态的显存，旧状态的数组之后不能再用。`TrainConfig` 保存带有全部参数的策略，`use_bucketing` 默认启用，与 `splatax-train` 一致。
- **致密化与优化器**：`DefaultStrategy` 与 `MCMCStrategy` 不可变，它们的函数接收并返回高斯、任意 Optax 优化器的状态与统计量。`selective_adam` 是 Optax 变换。
- **可学习的模块**：`splatax.nn` 的 Flax NNX 模块遵循 `flax.nnx` 的惯例。`PoseCorrection` 取代 `CameraOptModule`，直接移动 `Cameras`；`HexPlaneField` 用参数设置大小；`DeformNetwork` 接收并返回高斯。
- **损失**接收通道在最后一维的图像，与 `render` 的输出一致。
- **图像加载**：`splatax.data.training_images` 取代 `training_frame_dataloader`、`prefetch_to_device` 与 `make_u8_to_f32_transfer`。
- 训练不再计算位置与相机经由球谐视线方向的那部分梯度，对位置来说不到其梯度的 0.5%。对 `render` 使用 `jax.grad` 仍包含这一部分。
- **传感器与几何**：四元数一律为 `(w, x, y, z)`，LiDAR 角度一律为 `(方位角, 仰角)`。LiDAR 按距离排序与剔除，此前默认会丢掉传感器下方的全部内容。
- 用 `method="2dgs"` 训练带畸变的相机会报错，此前忽略畸变。
- 指标 `render_time_ms` 改为所有图像的中位数，不再包含编译、图像的截断与颜色校正，也不再包含 GPU 上尚未完成的其他工作。
- `examples/simple_trainer.py --method 2dgs` 取代 `examples/simple_trainer_2dgs.py`，`--method 3dgut` 取代 `--with_ut --with_eval3d`。示例的检查点改用新格式。
- 环境变量 `GSPLAT_INPUT_CAPTURE_*` 改为 `SPLATAX_CAPTURE_RENDER` 与 `SPLATAX_CAPTURE_DIR`。

### 新增
- `train_step` 支持所有相机模型，包括镜头畸变、卷帘快门与 LiDAR；图像可以是 `uint8` 或浮点数。
- 检查点中参数与动量的类型与 `TrainConfig.storage` 不同时，`load_checkpoint` 会自动转换。
- 每个高斯一行的其他数组（例如标签）可以随高斯一起致密化：`create_state(extras=...)`，或把任意 pytree 传给 `splatax.densify` 的函数。
- `splatax.densify` 的 `pad`、`unpad` 与 `bucket_capacity` 让自己写的训练循环也能使用容量分桶。
- `grow_budget_max` 与 `post_prune_every` 在不分桶时也有效。
- 带深度损失的确定性训练不再需要设置 `XLA_FLAGS=--xla_gpu_deterministic_ops=true`。

### 移除
- 投影结果的压缩布局（`packed=True`）。所有测量中，它都比稠密布局慢或一样快，也不省显存。
- `--shN-moment-dtype` 的取值 `bfloat16_row`。`--storage compact` 占用的显存更少，也更接近 Adam；`--shn-active-ratio` 需要 `--storage rmsprop_row`。使用该取值保存的检查点仍可读取。
- Inria 接口的包装函数、`splatax.distributed`（`jax.lax` 有相同的集合通信）、`splatax.trace` 与 `splatax.cuda`。各后端的核函数改为私有，由 `splatax.ops` 调用所选后端的核函数。

### 性能优化
- 在 `jax.jit` 之外，`render` 运行编译好的函数，并按视图所需的 1.5 倍为瓦片与高斯的配对预留显存。在一块同时运行其他程序的 RTX 5090 上，渲染 Counter（`--factor 4`，120 万个高斯）的一个视图由 28 ms 降至 3 ms，模型之外的显存由 0.69 GB 降至 0.11 GB；连同梯度由 48 ms 降至 7 ms。首次调用由 17 至 26 秒降至 1 至 2 秒。
- **整个训练**：在没有其他负载的 RTX 5090 上，编译缓存为空时，Mip-NeRF 360 七个场景的 30,000 步训练平均由 76 秒降至 35 秒（Garden 由 108 秒降至 46 秒，Counter 由 55 秒降至 29 秒）。Garden 的 `mcmc_1m` 由 47 秒降至 23 秒，`2dgs_reg` 由 110 秒降至 48 秒。七个场景的显存峰值平均由 3.0 GB 降至 1.8 GB（Garden 由 4.8 GB 降至 2.7 GB）。PSNR、SSIM 与 LPIPS 的差别不超过两次重复训练之间的差别。以下各项共同带来这些变化。
- **减少显存遍历**：高阶球谐系数占每个高斯 59 个数值中的 45 个。它们的更新改为每 10 步在一次遍历中完成，每次更新仍使用各自那一步的梯度与学习率（`TrainConfig.shN_update_every`、`--shN-update-every`，设为 1 则每步更新）。与每步更新相比，Garden（430 万个高斯）每个训练步的核函数由 2.09 ms 降至 1.66 ms，Counter（120 万个高斯）由 1.02 ms 降至 0.91 ms。两次遍历之间的图像使用最多 9 步之前的系数，等待中的梯度占每个高斯 61 字节。在 Mip-NeRF 360 的七个场景上训练 30,000 步，PSNR、SSIM 与 LPIPS 的差别不超过两次重复训练之间的差别。
- **两步之间使用更短的数**：`TrainConfig.storage`（`--storage`）选择两步之间保存的数组的类型，训练步仍以 float32 计算。默认的 `"compact"` 把高阶球谐系数存为 float16，每个系数的两个 Adam 动量合用 16 位，其余动量存为 bfloat16。变化缓慢的数做无偏的随机舍入，使很小的更新也不会丢失。每个高斯的参数与动量由 708 字节降至 292 字节，训练步的核函数比保持原类型的 `"float32"` 少用约 20%（Garden）与 11%（Counter）的时间。两种策略的画质都不变。
- **L1 + SSIM 损失**：重新设计了计算损失及其梯度的核函数，所需时间约为原来的一半：1558 × 1038 像素的图像由 133 µs 降至 64 µs，1297 × 840 像素由 83 µs 降至 36 µs。
- **前向投影**：训练步不再为整组（32 个）都看不见的高斯写入投影结果，也不再读取数组末尾的空行，后面的核函数改由每个高斯一位的可见性标记判断。投影所需时间在 Garden（430 万个高斯）上由 170 µs 降至 120 µs，整个训练步的核函数减少 3.7%；在 Counter（120 万个高斯）上由 31 µs 降至 23 µs，减少 1.6%。2DGS 的投影在 Garden（290 万个高斯）上由 129 µs 降至 115 µs。
- **颜色并入投影**：前向投影的核函数现在同时计算球谐颜色，并直接写出光栅化要读取的内容。此前它先写出投影结果，再由另一个核函数连同位置一起读回。每个训练步的核函数总时间，3DGS 在 Garden 上减少 2.9%，在 Counter 上减少 1.4%；2DGS 分别减少 4.5% 与 1.3%，每步的临时显存也分别减少 132 MiB（17%）与 44 MiB（13%）。
- **较小的模型**：在 Pallas 后端上，以上两项从 16,384 行起生效，先挑出可见的高斯再排序也是如此，后者此前要 100 万行（CuTe 后端仍要 100 万行）。室内场景的 2DGS 训练与较小的 3DGS 模型因此也能受益。每个训练步的核函数总时间，2DGS 在 Counter（70 万个高斯）上减少 17%（使用法线与畸变损失）与 12%（不使用），3DGS 有 80 万、40 万与 15 万个高斯时减少 17%、15% 与 11%。
- **2DGS 的反向光栅化**：重新设计了计算面元梯度的核函数。线程以 32 个为一组，从队列中领取图像的各个部分，各组之间不再互相等待。每个面元需要累加的数也更少，由反向投影据此算出各参数的梯度。每个训练步的核函数总时间，使用法线与畸变损失时在 Garden（290 万个高斯）上减少 21%，在 Counter（70 万个高斯）上减少 18%；不使用时分别减少 16% 与 12%。
- **3DGS 的反向光栅化**：按同样的思路重新设计了计算高斯梯度的核函数。每个高斯的梯度现在写在相邻的 9 个数里，后面的两个核函数都从那里读取。每个训练步的核函数总时间在 Garden（430 万个高斯）上减少 7%，在 Counter（120 万个高斯）上减少 11%；在 Garden 上使用 `absgrad` 时减少 8%，`mcmc_1m` 减少 5%。
- **前向光栅化**：装载瓦片内高斯的线程现在顺便算出每个高斯会影响哪些 4 × 4 像素块，整个瓦片只算一次，反向光栅化也直接使用这一结果。每个线程一次混合两个高斯。这些改动本身不改变图像和确定性梯度的任何一位。此外，2DGS 的瓦片列表不再包含紧挨相机、有一部分伸到相机后方、但没有像素看得见的面元；在 Counter 的一个视角中，33 个这样的面元出现在每一个瓦片里，占全部条目的 10%。列表变短后，长列表的分段位置随之改变，个别像素因此变化，最多 0.01。使用 2DGS 时，每个训练步的核函数总时间在 Garden（290 万个高斯）上减少 11% 至 12%，在 Counter（70 万个高斯）上减少 9% 至 11%；不求梯度时，渲染一个视角的核函数总时间分别减少 13% 与 17%。使用 3DGS 时，每个训练步在 Garden（430 万个高斯）上减少 2.1%，在 Counter（120 万个高斯）上减少 1.8%。
- **推理渲染器**：`splatax.inference.render` 在 Pallas 后端上的光栅化核函数重写，每个瓦片同样只判断一次每个高斯会影响哪些 4 × 4 像素块。渲染一个视图的核函数总时间，在 Counter（120 万个高斯）上由 282 µs 降至 263 µs，在 Garden（430 万个高斯）上由 484 µs 降至 450 µs，图像逐位不变。`dtype=float32` 改用同一个核函数，在 Counter 上由 399 µs 降至 262 µs；像素值平均改变 1e-5。
- **确定性模式**：`deterministic=True` 现在累加 64 位整数，其和与先后顺序无关，不再为瓦片与高斯的每个配对保存一行梯度。每个训练步的核函数总时间在 Garden 上由 3.1 ms 降至 1.6 ms，在 Counter 上由 1.3 ms 降至 0.9 ms，只比默认模式多 13% 与 9%；每步的临时显存在 Garden 上由 1.5 GB 降至 0.8 GB。该模式现在也会按空间位置重排高斯。
- **反向投影**：反向投影的核函数现在也更新位置，位置的梯度不再写入显存交给下一个核函数。3DGS 的二维协方差的逆由它重新计算，不再读取步首算出的值，公式也更短；3DGS 每个训练步的核函数总时间在 Garden 上减少 3%，在 Counter 上减少 0.4%，每步的临时显存分别减少 60 MiB（9%）和 15 MiB（6%）。
- **排序**：按深度和按瓦片排列高斯的基数排序改用新的方法给键排名，深度键由 32 位减为 28 位，次序不变。挑出可见的高斯并按深度排序在 Garden 上由 92 µs 降至 73 µs，在 Counter 上由 49 µs 降至 39 µs，训练步的核函数减少 1.5%。
- **瓦片列表**：找出每个瓦片的第一个配对，并按配对的数量排列瓦片，所需时间在 Garden 上由 10 µs 降至 5 µs，在 Counter 上由 9 µs 降至 6 µs。
- **更少的小核**：原来每个训练步都有 11 个由 XLA 单独执行的操作，只为给少量数值取上限、清零或拼接。其中 9 个现在由相邻的核函数顺带完成，每步省 8 µs（Counter 0.8%，Garden 0.4%）。
- **两步之间的停顿更短**：64 步的学习率和随机种子现在一次传到 GPU，远早于用到它们的那一步。原来每一步的这些数都要等上一步结束才开始传，又与下一张图同时传输，GPU 只能空等。使用 `splatax.data.training_images` 的图像时，两步之间的停顿由 68 µs 降至 20 µs，训练步在 Counter 上快 5%，在 Garden 上快 2.4%。使用 Pallas 后端且图像留在内存中时，停顿只剩 3 µs：训练步里的一个小核函数从主机内存拷贝图像，与渲染的核函数同时运行，不需要彼此结果的核函数也可以同时运行。在一块共享的 RTX 5090 上，训练步因此再快 1% 至 2%，`mcmc_1m` 再快 3% 至 5%。等待使用的图像不再占用显存，此前在 Counter 上最多占 0.2 GB。其他调用 `train_step` 的训练循环可以用 `training_images(..., memory_kind=None)` 选择这种方式。
- **致密化更快**：每次增删高斯时，GPU 原来多半时间在等主机：主机先读回新的高斯数，再为每个数组各发出一个程序。现在不取决于这个数的计算提前发出，所有数组由三个程序搬到新的行，任何时候都不会在显存中保留两份模型。按空间位置重排高斯也并入其中，不再单独遍历一次。在一块共享的 RTX 5090 上，从一步结束到下一步开始，Counter（110 万个高斯）由 6.7 ms 降至 2.2 ms，需要重排时由 14 ms 降至 2 至 4 ms；Garden（410 万个高斯）由 15 ms 降至 8 ms，需要重排时由 35 ms 降至 11 ms。30,000 步的训练中有约 145 次致密化。使用 `MCMCStrategy` 时，重新安置高斯的核函数不到原来的三分之二，也不再需要主机判断循环何时结束；`mcmc_1m` 在 Garden 上的显存峰值由 0.61 GB 降至 0.57 GB。含致密化的训练循环因此在 Counter 上快 2.5%，`mcmc_1m` 在 Garden 上快 9%；GPU 空闲时等待较短，收益也较小。
- 优化器的核函数一次发出更多的读取，减少等待显存的时间；更新高阶球谐系数的核函数现在用满了显存带宽。
- **各种训练步**：带位姿学习、颜色校正或多个相机的训练步改用与其他训练步相同的优化器核函数。在一块共享的 RTX 5090 上，Counter（120 万个高斯）的训练步：`pose_opt` 由 6.1 ms 降至 3.8 ms，两个相机由 12.6 ms 降至 8.1 ms，PPISP 由 4.7 ms 降至 3.4 ms，显存少用 21% 至 30%。
- **不再等待编译**：在 GPU 上，其他线程一边训练一边编译更大的容量、即将开始的损失项等变化所需的程序，并让训练循环优先，只有第一步需要等待。一个程序里的 Pallas 核函数现在由多个线程同时编译，JAX 也不再用 Python 在其中逐个操作地寻找向量及其布局（这些核函数里没有），编译期间还会暂停 Python 的垃圾回收。所以第一步在 Counter 上由 2.7 秒降至 1.0 秒。编译缓存为空时，`splatax-train` 在 Garden 上的前 5,000 步由 55 秒降至 23 秒。容量改为跟随场景的增长；使用 `MCMCStrategy` 时，数组从一开始就容得下全部高斯。
- **更快开始和结束**：除了训练步本身，`splatax-train` 还有几秒固定的开销，现在其中大部分同时进行：读取场景时启动 GPU，准备初始高斯时编译第一步，训练期间编译评测所需的程序；致密化的各个程序也并行编译。读取 COLMAP 的点改用 NumPy 整体处理，由 0.35 秒降至 0.05 秒；写出 PLY 文件不再反复复制全部数据。在一块共享的 RTX 5090 上，编译缓存为空时，在 Counter 上训练 30,000 步，从启动到第一步完成由 3.3 秒降至 2.4 秒，从最后一步到评测和导出完成由 3.8 至 4.6 秒降至 1.2 秒。
- **图像**：全部训练图像不超过 4 GiB 时，每张图像只解码一次，以 `uint8` 留在主机的固定内存中（新的默认值 `cache_images="auto"`）。每秒有 6,000 至 7,000 张 1558 × 1038 像素的图像到达 GPU。此前每次使用都要重新解码，4 个进程满负荷时每秒 400 至 560 张。
- 图像指标改为编译后运行，XLA 不再为其中的卷积比较各种实现。验证图像由线程提前解码。在 Counter（1558 × 1038 像素）上，评测每张图由 80 ms 降至 16 ms；指标的首次调用由 8 秒降至 0.4 秒，显存峰值由 0.8 GB 降至 0.2 GB。
- 评测、保存检查点或导出之后，训练可以立即继续。此前下一步要重新上传模型，210 万个高斯时需要 0.4 秒。
- `examples/simple_trainer.py` 与 `splatax-train` 一样把高斯填充到容量分桶，需要编译的训练步更少。在 Garden（`--resolution 4`）上训练 3,000 步，3DGS 由 97 秒降至 49 秒，MCMC 由 91 秒降至 31 秒，3DGUT 由 78 秒降至 27 秒，PSNR 不变。
- `examples/av_trainer.py` 此前的训练没有编译。现在每步 22 毫秒，此前是 2.9 秒。

### 修复
- 在 GPU 上，2DGS 的瓦片列表会漏掉个别几乎侧对相机的面元，使图像中有一两个像素相差最多 0.04（0.1.3 至 0.1.11）。原因是包围这些面元的椭圆的舍入误差比面元本身还厚。在大图像上，列表还因此多出许多不需要的条目。
- 在繁忙的 GPU 上，两次 `--deterministic` 训练的模型可能在最后几位上不同，因为 XLA 在编译时通过计时选择小规模求和的实现。现在编译训练步时不再计时。对 0.1.11，设置 `XLA_FLAGS=--xla_gpu_autotune_level=0` 有同样的效果。
- 在 GPU 上，`spherical_harmonics` 遇到一部分需要广播的系数形状会越界读取，例如批次为 `(2, 3)` 时的 `(2, 1, N, K, 3)`。`splatax.ops.spherical_harmonics` 改由纯 JAX 计算这些形状。
- 一批场景共用带镜头畸变的相机时，无迹变换（3DGUT）会得到错误的图像。
- 在 Hopper 与 Blackwell GPU 上，如果一步只有一个相机，2DGS 的相机梯度会叠加在显存原有的内容上（0.1.2 至 0.1.11），因此用 `pose_opt` 训练可能学到错误的位姿。在 Counter 上的一次训练没有受到影响。
- `splatax.inference` 的渲染器在统计高斯覆盖的瓦片数和列出这些瓦片时，所用的椭圆可能相差最后一位。因此在 Pallas 后端上，会有个别较大的高斯在列表中少占或多占一个位置（Counter 上约每 5 个视角一个）：可能丢失一个瓦片与高斯的配对，也可能有一个位置保留显存中原有的内容。
- 在 GPU 上，3DGUT 深度图的梯度缺少高斯自身深度的部分。在 Counter 上用深度损失训练时，这对 PSNR 与深度误差没有影响。

### 文档与评测
- 两种语言的文档都改为介绍新接口，其中的示例全部运行过。新增的小节介绍如何用 `splatax.densify` 写训练循环，以及如何把 Flax NNX 网络与高斯一起训练。
- 评测页与 README 的表格沿用此前版本的结果，没有重测。

## [0.1.11] - 2026-12-27

### 修复
- 在 GPU 上，2DGS 会把个别面元画到图像的大片区域，或者漏画（0.1.1 至 0.1.10）。出问题的是紧贴相机、一倍标准差的椭圆几乎碰到相机平面的面元：它们在图像上的中心可能远在 1 亿像素之外，而核函数以这个中心为基准计算。`near_plane` 取默认的 0.01 时，Mip-NeRF 360 七个场景的训练好的模型有 28% 的视角画错，测试视角的平均 PSNR 现在由 26.6 dB 升至 28.7 dB。

### 文档与评测
- 评测页与 README 中的性能和质量数字沿用此前版本，仍然有效：2DGS 的训练与评测不画距离小于 0.2 的内容，在这个设置下，七个训练好的模型的测试视角与之前相差不超过 0.001 dB。3DGS 与 3DGUT 的核函数与 `v0.1.10` 相同。带 `--deterministic` 的 2DGS 训练得到的模型与 `v0.1.10` 不同。

## [0.1.10] - 2026-12-24

### 变更
- `antialiased=True` 与 `mode="2dgs"` 或 `mode="3dgut"` 同时使用时，`Trainer` 会报错，与 `splatax-train` 一致。此前该选项在 2DGS 中不起作用，在 3DGUT 中到第一个训练步才失败。
- `examples/simple_trainer.py` 与 `examples/simple_trainer_2dgs.py` 的 `--absgrad` 把致密化的梯度阈值由 0.0002 提高到 0.0006，与 `splatax-train` 一致。
- `examples/simple_trainer_2dgs.py` 对带镜头畸变的相机先去畸变，与 gsplat 一致，此前忽略畸变。
- `splatax-train` 默认启用容量分桶，高斯数改变时大多不再重新编译。没有编译缓存时，Room（`--factor 4`）前 15,000 步的编译时间由 209 秒降至 21 秒。`--no-use-bucketing` 恢复原来的行为；`TrainConfig.use_bucketing` 的默认值仍是 `False`。启用分桶后，`--deterministic` 训练出的模型不再与 0.1.9 逐位相同，要复现旧结果需加 `--no-use-bucketing`。

### 新增
- `examples/dynamic_surgical_trainer.py` 输出未参与训练的帧的 PSNR。`--save_ckpt` 保存训练好的模型，`--save_gif` 渲染全部帧，`--init_max_points` 设置初始高斯数，此前固定为 512。
- `Trainer.train_step` 新增参数 `mask`，被遮住的像素不计入图像损失。`train` 使用 `Frame.mask`。

### 修复
- 去畸变图像中照片没有拍到的像素，`splatax-train` 此前当作黑色训练。枕形畸变的图像四角会有这样的像素。现在它们不计入图像损失，`Trainer.evaluate` 把两幅图像中的这些像素都设为黑色；图像缩小后，旁边混入黑色的像素也同样处理。
- 在 GPU 上保存的检查点可以在没有 GPU 的机器上加载，此前会报错。
- 续训沿用检查点的场景尺度。此前位置学习率与深度损失采用新一次运行的尺度，对 0.1.9 之前的版本在 COLMAP 数据上保存的检查点，两者不同。
- 训练步在第 1 步与第 21 步之后会重复编译，较长的 `mcmc` 训练在首次增删高斯之后还会再编译一次。现在只在形状或选项改变时编译，在 RTX 5090 上每次训练省约 1 至 1.6 秒，结果不变。
- 有两个示例的训练没有编译。在 RTX 5090 上，`examples/simple_trainer_2dgs.py` 在 Room（`images_4`）上的每步耗时由 770 ms 降至 10 ms；`examples/dynamic_surgical_trainer.py` 在 640×512、50,000 个高斯时，两个阶段的每步耗时由 600 与 1,020 ms 降至 10 与 16 ms。
- `examples/dynamic_surgical_trainer.py` 与 gsplat 一样限制初始高斯的深度，双目深度中的离群值不再拉大场景。
- `examples/simple_viewer.py` 在画面没有变化时也不停渲染，某一帧渲染失败时直接退出。现在只在有变化时渲染，失败时显示错误信息。
- 启用容量分桶时，`Trainer` 在评测、保存检查点与导出期间，以及续训的第一步，会在显存中同时保留两份模型，高斯较多时可能显存不足。现在只保留一份。Garden（`--factor 4`）有 210 万个高斯时，保存检查点时占用的显存由 3.33 GiB 降至 1.79 GiB；整个训练的峰值为 2.67 GiB，不分桶时为 3.29 GiB。

### 文档与评测
- 评测页与 README 中的性能和质量数字沿用此前版本，没有重测。无论是否分桶，训练步的耗时都是 `v0.1.9` 的 0.98 至 1.00 倍；不分桶时，确定性模式的 3DGS 训练与 `v0.1.9` 逐位相同。
- GitHub Actions 工作流改用运行在 Node 24 上的 action 版本。

## [0.1.9] - 2026-12-23

### 变更
- `splatax-train` 与 `examples/simple_trainer.py`
  - COLMAP 数据的场景尺度改为相机到其中心最大距离的 1.1 倍，与 3DGS 和 gsplat 一致，`examples/simple_trainer_2dgs.py` 相同。此前没有系数 1.1，并且不小于 1.0，对相机范围更小的场景来说偏大。把 Room 的坐标除以 50 之后，`default` 策略的 PSNR 由 30.56 变为 32.04 dB，高斯数减少 22%；`mcmc` 由 33.15 变为 32.95 dB（`--factor 4`，30k 步，各一次）。Mip-NeRF 360 原有坐标下的变化不超过重复训练的波动。
  - `splatax-train` 默认把宽度超过 1600 像素的图像缩小到该宽度，现在与 `--normalize`、`--test-every`、`--depth-loss` 同时使用时也一样。`--resolution 1` 或 `--factor 1` 保留原尺寸。
- `splatax-train --mode 2dgs` 与 `examples/simple_trainer_2dgs.py` 删除不透明度低于 0.05 的高斯，与 gsplat 和 2DGS 官方代码一致，此前的阈值是 0.005。训练 30k 步后（`--factor 4`，各两次），高斯数减少约三分之一，PSNR 的平均值在 Room 上由 32.0 变为 32.1 dB，在 Counter 上由 29.5 变为 29.2 dB。`--prune-opa 0.005` 恢复原来的行为；`TrainConfig.prune_opa` 的默认值仍是 0.005。
- 创建 `Trainer` 之后修改 `trainer.cfg` 的字段会报错，此前大多被忽略。请用 `dataclasses.replace(trainer.cfg, ...)` 创建新的训练器。
- `TrainConfig.seed` 也决定高斯分裂与 MCMC 策略的随机数，此前它们总是相同。默认种子的结果不变。
- `ExternalDistortionReferencePolynomial.BACKWARD` 不再交换风挡畸变的两组多项式，图像与 `FORWARD` 相同，与 gsplat 一致。
- `splatax.cuda._math` 与 `splatax.cuda._lidar` 补上了 gsplat 中有而此前缺少的函数；`splatax.cuda._lidar` 的角度函数采用 gsplat 的参数顺序。
- `PngCompression` 的 K-means 对全部高斯迭代 10 轮。100 万高斯的 Garden 模型压缩后，PSNR 由 26.73 升至 26.84 dB，文件大小不变。
- `examples/simple_trainer_2dgs.py` 的法线与畸变正则分别从第 7,000 步与第 3,000 步之后开始，与 gsplat 一致，此前是第 50 步；可用新增的 `--normal_start_iter` 与 `--dist_start_iter` 修改。
- `examples/simple_viewer.py` 默认只监听 `127.0.0.1`，从其他机器访问需加 `--host 0.0.0.0`。`examples/av_trainer.py` 训练时必须给出 `--scene`，并拒绝含有 pickle 数据的 NPZ 文件。
- `numpy` 与 `jaxlib` 列为直接依赖。

### 新增
- `splatax-train` 新增选项 `--seed`、`--sh-degree`、`--antialiased`、`--absgrad`、`--grow-grad2d`、`--prune-opa`、`--normal-loss-weight`、`--normal-start-iter`、`--dist-loss-weight`、`--dist-start-iter` 与 `--eval-steps`。`TrainConfig` 新增字段 `grow_grad2d` 与 `prune_opa`，全部字段都有文档。
- `Trainer` 在以下情况给出警告：`shn_active_ratio` 不起作用（Pallas 以外的后端）；`packed=True` 的训练步没有编译，因而很慢（同样的后端，以及 3DGUT 与带畸变的相机）。
- `GSPLAT_INPUT_CAPTURE_RASTERIZATION_2DGS` 捕获 `rasterization_2dgs` 的输入，供 `splatax-profile --2dgs` 回放。
- `rasterization_inria_wrapper` 与 `rasterization_2dgs_inria_wrapper` 接受 `packed=True`。

### 修复
- **渲染**
  - 只渲染深度的模式把 `backgrounds` 的第一个颜色当作深度：背景为 0.7 时，空像素的 `D` 为 0.7，`ED` 约为 7e9。3DGS 的深度现在没有背景；2DGS 的单通道背景表示空像素的深度，与 gsplat 一致。通道数不符的背景会报错。
  - `rasterization_2dgs` 接受拼错的 `render_mode`，在 `d`、`Ed`、`RGB-d`、`RGB-Ed` 模式下返回错误的通道。现在拼错的模式会报错，这四种模式渲染投影深度，与 gsplat 一致。
  - 传入球谐系数而没有给出 `sh_degree` 时，图像可能出错而没有提示，现在会报错。多个场景共用一组球谐系数时，`packed=True` 不再失败。
  - `distributed=True` 找不到映射轴时，每个设备只渲染自己的高斯，没有提示。现在会报错。`splatax.distributed` 的函数在设备多于一个而没有给出 `axis_name` 时同样报错。
  - 在 GPU 后端上，只有 `with_ut=True` 而没有 `with_eval3d=True` 时，位置、旋转与尺度的梯度为零。现在请求这些梯度会给出警告。
  - 2DGS 的中值深度没有梯度。现在梯度传给深度被选为中值的面元。
  - 相交列表很长时，`accumulate`、`accumulate_2dgs` 与 `accumulate_eval3d` 的舍入误差很大（1,980 万项时为 0.39，现在为 7e-7），多个场景或相机只返回一部分图像。
  - 方位角不满 360° 的 LiDAR 会丢失部分光线，或把它们分到错误的瓦片。
  - 在 GPU 后端上，`isect_tiles`、`isect_tiles_lidar` 与 `isect_tiles_sparse` 不能在被求导的函数中调用。
  - 有三种 GPU 核函数在输入规模较大时启动失败，现在都能运行：Pallas 后端在瓦片较小或通道较多时使用的光栅化器（瓦片数 × 相机数超过 65,535，例如 `tile_size=4` 的 1080p 图像），Pallas 后端的 3DGUT 投影（超过 16,776,960 个高斯），以及 CuTe 后端的 2DGS 投影（超过 8,388,480 个高斯）。
  - 数组达到 2^31 个元素时，GPU 核函数会读写错误的地址，没有提示，例如约 4,470 万个高斯的三阶球谐系数。现在 Pallas 后端的球谐核函数对单个相机使用 64 位偏移；偏移仍会溢出的情况报错。
  - 图像的宽或高为 0 时，`rasterize_to_pixels_eval3d_extra` 在 GPU 后端上返回的各项输出顺序不对。
  - Pure JAX 后端：一个数值为 NaN 或无穷的高斯会使全部相机位姿的梯度变为 NaN；`isect_tiles_sparse` 把非活跃瓦片的相交也计入 `max_isects`，可能丢掉需要的相交。
- **训练与检查点**
  - 一批含多台相机时，`depth_loss` 只在第一台相机的深度图上采样。现在每台相机用自己的深度图：`depth_points` 的形状为 `[C, M, 2]`，`depth_values` 为 `[C, M]`，不符时报错。
  - `splatax-train --depth-loss` 为每一种稀疏点数各编译一个训练步，致密化每次改变高斯数之后又要重新编译。现在所有图像共用一个训练步：在 Room 上，前 60 步由约 50 秒降为约 9 秒（不开该选项约 6 秒）。`depth_values` 中不大于 0 的样本不再参与 `Trainer.train_step` 的损失。
  - `Trainer.evaluate()` 没有使用 PPISP 学到的暗角与响应曲线。现在应用每个视角所属相机的参数，与 gsplat 一致；针对单张训练图像的校正不用于评测。
  - `post_prune_*` 还会删除大而不透明的高斯，现在只按不透明度删除。
  - 检查点保存 `shn_active_ratio` 的阈值。此前续训之后，评测与导出会用到训练中已停用的球谐系数。检查点目录的权限遵循 umask，此前总是 0700。
  - 不使用分桶时，训练步可能释放调用者的数组。
- **数据与评测**
  - 每张图像各存一份去畸变映射表，占用大量内存。同一相机的图像现在共用一份：200 张 2000×1500 的图像由 5.85 GiB 降为 0.38 GiB，加载由 14.3 秒降为 0.2 秒。
  - 相机带畸变时，`images_4` 等目录中的图像按全分辨率训练。现在按图像文件的尺寸训练。
  - `ColmapParser`（`splatax-train` 使用 `--factor`、`--normalize`、`--test-every` 或 `--depth-loss` 时的加载器）找不到缩小后的图像时会改用原尺寸的图像，没有提示，例如图像后缀与 COLMAP 模型中的不同，或者上次转换 PNG 时被中断。现在按不含后缀的文件名查找，找不到则报错；PNG 目录在全部图像转换完成后才出现。
  - 缺少末尾空行的 COLMAP `images.txt` 现在可以读取，此前会报错。
  - F-theta 相机在主点附近的投影误差（最多 0.23 像素）与 NaN 梯度；LiDAR 正上方与正下方的 NaN 梯度。
  - `se3_interpolate_tracks` 对没有位姿的轨迹返回了其他轨迹的位姿，现在返回单位位姿。`LidarModel.elements_to_world_rays_shutter_pose` 对行列号越界的元素仍返回一条光线，现在返回零光线、单位位姿与起始时间。两者都与 gsplat 一致。
  - 未开启 x64 时，时间戳跨过 2^31 微秒会使位姿插值出错。时间差小于 35 分钟时，现在结果正确。
  - `NCoreDataset` 不能用于多进程加载；`load_ncore_lidar_gt` 忽略解析器的 `seek_offset_sec`。读不出的点云被跳过时，现在会给出警告。
  - 没有通道权重的 LPIPS 权重文件得到错误的数值，现在会报错。
  - `jax.jit` 内的 `knn_scale_init` 对远离原点的点云误差很大。
  - `GaussianScene.put()` 失败后，场景只改了一半。现在保持不变。
- **命令行工具与示例**
  - `splatax-profile` 无法回放以默认参数捕获的输入，也不对 `(sh0, shN)` 求导；在 `jax.jit` 内捕获会报错。现在前两种情况正常（编译回放时使用 `packed=False`），后一种给出警告并跳过。输出中写明回放是否经过编译。
  - 某次渲染失败后，查看器停止服务所有客户端。现在只向该客户端报告错误。
  - `examples/simple_trainer.py --antialiased` 用经典光栅化器验证模型。
  - `eval_m360.py --mode run-configs` 在训练开始之前检查 LPIPS 权重，此前训练结束后才报错。

### 文档与评测
- 评测页与 README 中的性能和质量数字沿用此前版本，没有重测：10 个已训练模型的渲染和确定性模式的 3DGS 训练与 `v0.1.8` 逐位相同，训练步的耗时是 `v0.1.8` 的 0.98 至 1.00 倍。
- 迁移指南列出了参数与 gsplat 不同的函数。`--deterministic` 的开销在 COLMAP 示例页上仍是旧数字（约 8%），已改为约 29%。评测页写明了 LPIPS 权重的导出方法，以及各行数据的来源。
- CI 分四个进程运行测试，并且每周用允许范围内最新的依赖运行一次。

## [0.1.8] - 2026-12-22

### 变更
- **2DGS 致密化统计量**：`default` 策略对 2DGS 场景改用 gsplat 1.6.0 的屏幕空间梯度。原来的统计量偏大，训练会多生成高斯。在 Mip-NeRF 360 上，`2dgs_noreg` 的平均高斯数由 214 万降为 185 万（gsplat：185 万），平均 PSNR 由 29.00 dB 变为 28.97 dB（gsplat：29.04 dB）。
- **2DGS 法线一致性损失**：梯度现在也传到深度图，与 2DGS 官方实现和 gsplat 一致；此前只传到渲染法线。深度法线由期望深度计算，与官方实现一致；新增的 `TrainConfig.normal_loss_depth="accumulated"` 改用累积深度，与 gsplat 一致。`eval_m360.py` 的 `2dgs_reg` 配置使用后者，平均 PSNR 由 28.70 dB 变为 28.14 dB（gsplat：28.03 dB）。
- **`splatax-train` 与 `examples/simple_trainer.py` 的默认值**：
  - `--strategy mcmc` 采用 3DGS-MCMC 的设置：初始不透明度 0.5、初始尺度系数 0.1、不透明度与尺度正则权重 0.01。此前用的是 `default` 策略的设置。PSNR 在 Room 上由 32.44 升至 33.32 dB，在 Counter 上由 29.52 升至 29.99 dB。
  - 位置学习率衰减到 1.6e-6，与 gsplat 一致；此前不写 `--means-lr-final` 就保持恒定。使用 `--strategy default` 时，PSNR 在 Room 上由 31.44 升至 32.22 dB，在 Counter 上由 28.55 升至 29.56 dB，高斯数减少约三分之一。（以上四组均为 `--factor 4`、30k 步。`TrainConfig` 本身的默认值不变。）
- `splatax-train --resolution` 与 `--test-every`、`--normalize`、`--depth-loss` 同时使用时也会生效，此前会被忽略；它不能与 `--factor` 同时使用。

### 新增
- `splatax-train` 在训练途中也会保存检查点，步数由 `--save-steps` 指定（默认 7000）；新增 `--init-opacity`、`--init-scale`、`--opacity-reg`、`--scale-reg`、`--cap-max` 选项。`examples/simple_trainer.py` 有相同的选项（用下划线拼写）。
- `splatax-view` 与 `examples/simple_viewer.py` 新增 `--normalize`，用于查看以 `--normalize` 训练的模型。不加它时，`--scene` 选定的初始视角处在另一个坐标系中，看不到场景的大部分。
- `examples/benchmarks/bench_throughput.py --baseline` 与先前的报告比较，任何延迟或显存峰值的增幅超过 `--max-regression-pct`（默认 5）即报错退出。
- `tests/test_gsplat_reference.py` 用 gsplat 1.6.0 算出的数值核对每个后端：2DGS 的图像、梯度、致密化统计量与法线损失，以及 3DGUT 的投影与图像。

### 修复
- **渲染**
  - 开启 `jax_enable_x64`（float64）时，`rasterization` 与 `rasterization_2dgs` 在此前所有版本中都会报错。
  - 3DGUT（`with_ut=True`）把图像边缘的高斯放错位置，部分半径达数千像素，原因是图像外的 sigma 点被当作像素 (0, 0)。它们现在保留自己的坐标，与 gsplat 一致。卷帘快门下，这些点的曝光时刻按外推计算，同样与 gsplat 一致。
  - 某个视角需要的瓦片-高斯相交数超过缓冲区容量时，评测、`GaussianInferenceRenderer` 与查看器可能返回不完整的图像。现在会用更大的缓冲区重新渲染。`Trainer` 也会报告发生在两次检查之间的溢出。
  - 相交数超过 `2**31`（例如传入未激活的尺度）时计数回绕：溢出不会被发现，Pallas Mosaic GPU 核函数还可能写到缓冲区之外。现在会报告为溢出；超过缓冲区容量上限 `2**30` 时，凡是需要完整缓冲区的地方都会报错。
  - 没有可见高斯的 2DGS 与 3DGUT 视角在 Pure JAX 下报错。现在返回背景，背景也能得到梯度。
  - `GaussianInferenceRenderer` 创建之后，如果场景被替换为高斯数相同的另一个场景，会把旧颜色与新位置混在一起渲染。现在会报错。
  - 在早于 `sm_80` 的 GPU（如 T4 与 RTX 20 系列）上，`SPLATAX_BACKEND=auto` 选择了并不支持它们的 CuTe DSL 后端。现在使用 Pure JAX。
- **训练与检查点**
  - 训练步失败（例如显存不足）后不再丢失模型，可以重试该步。
  - 训练没有高斯的场景时，报错会说明原因；此前是 `ZeroDivisionError`。
  - 分桶训练一步之后，用 `nnx.state`、`nnx.split` 或 `jax.tree` 读取场景会得到空数组而没有任何提示。现在会报错，直到调用 `Trainer.sync_bucket()`。
  - 使用位姿优化、后处理或深度监督时，2DGS 正则项忽略 `normal_start_iter` 与 `dist_start_iter`，深度法线也没有乘以 alpha。
  - 以 `requires_grad=False` 冻结的高斯参数在编译训练步或致密化时丢失数值。
  - 检查点完整写好之后才替换已有的检查点，并额外保存场景的组件与信号以及 Adam 步数。加载与训练器不符的检查点（策略、参数、优化器、可选模块或 `--normalize`）会报错，训练器保持不变。覆盖保存时，拒绝含有其他文件的目录。
  - `examples/simple_trainer.py --resume_from` 同时恢复 bilateral grid 的优化器状态。
- **数据与评测**
  - `ColmapParser` 总是把图像缩放到 `cameras.bin` 记录的尺寸，即使图像文件更小（如 Tanks and Temples）。现在以图像文件的尺寸为准。
  - 稀疏深度监督在图像未去畸变时忽略镜头畸变。
  - 图像大于约 256×256 时，`color_correct_quadratic` 会丢掉必要的项，使颜色校正后的指标远低于实际。
  - `eval_m360.py --mode run-configs --no-compilation-cache` 没有把该选项传给各次训练。
  - 超出 int32 的时间戳在未开启 x64 时报错；位姿插值先求时间差，再转换为 float32。
  - `export_splats` 在空场景上报错；`splatax.distributed` 接受会丢失行的划分。

### 文档与评测
- 评测页与 README 的 2DGS 各行换成 `v0.1.8` 的 14 次新运行。3DGS 的 GPU 核函数没有变化，因此 3DGS 各行仍为 `v0.1.7` 的结果。
- 全部微基准用 `v0.1.8` 重新测量。README、性能剖析页与大场景示例页此前仍是 `v0.1.3` 的数字。
- 文档中 `deterministic=True` 的开销此前仍是 `v0.1.2` 的数字（每个训练步约 8%），`v0.1.8` 约为 29%。
- `v0.1.6` 的说明称紧凑化阈值降到了 131,072，实际上每个版本都是 1,000,000，已删去这一说法。
- 三段示例（自定义策略、图像拟合、NCore）因缺少 `packed=False` 而报错。NCore 页的 LiDAR 示例改为渲染 `RGB-Ed`，即沿光线的距离，与其损失函数的要求一致。
- 补全了 `examples/simple_trainer.py` 的续训命令与查看归一化模型的命令。

## [0.1.7.1] - 2026-12-21

### 变更
- **`nvidia-cutlass-dsl` 改为可选依赖**：默认安装不再包含它（NVIDIA 专有许可）。CuTe DSL 后端改由 `cute` 附加依赖安装（`uv sync --extra cute` 或 `pip install -e ".[cute]"`），早于 `sm_90` 的 GPU 以及 `SPLATAX_BACKEND=cute` 需要它。在这类 GPU 上缺少该依赖时，`SPLATAX_BACKEND=auto` 会给出一次警告，然后使用 Pure JAX。
- **源码模块化**（`86df289`）：`_ops.py`、`rendering.py`、`strategy/ops.py`、`training/trainer.py` 以及 Pallas 与 CuTe 的大型核函数模块拆分为多个较小的文件，单个文件最多由 7,100 行降至 2,175 行。公开 API 与导入路径不变。全部评测配置编译出的 GPU 代码与 `v0.1.7` 完全相同，因此 `v0.1.7` 的评测结果同样适用于本版本。
- **评测 SSIM 与 TorchMetrics 一致**：`splatax.metrics.ssim` 以及随之调用它的 `compute_image_metrics`、`Trainer.evaluate`、`examples/benchmarks/eval_m360.py` 和 `examples/simple_trainer.py` 日志中的 SSIM，现在按 TorchMetrics `StructuralSimilarityIndexMeasure(data_range=1.0)` 的方式计算：11×11、σ = 1.5 的高斯窗，图像边界反射填充（原为补零），局部方差截断为非负，对所有像素取平均。gsplat 训练脚本报告的正是这一 SSIM，改用它之后两个库的 SSIM 可以直接比较。原来的补零 SSIM 在 Mip-NeRF 360 验证视角上高 0.0004–0.004，与 splatax 和 gsplat 之间大多数 SSIM 差距相当。训练损失中的 SSIM 项不变。`tests/test_metrics_ssim.py` 用 TorchMetrics 的结果核对数值。

### 修复
- **新环境无法导入 `splatax`**：在 JAX 0.12.2（2026-12-21 发布）下，目前最新的 `flax 0.12.12` 执行 `import flax` 会抛出 `ImportError`。JAX 的版本范围改为 `>=0.12.1,<0.12.2`。

### 文档与评测
- 评测页与 README 的 `v0.1.7` 数值改用 `v0.1.7` 标签（`ddc2179`）的完整 70 组评测，SSIM 用 TorchMetrics 计算；此前的数值来自发布前的提交 `445d56d`，SSIM 在图像边界补零。
- 新增 `examples/benchmarks/warm_cache.py`：在计时之前填满 JAX 持久化编译缓存，评测页的训练耗时即按此方式测得。
- 安装说明写明了 NVIDIA 驱动要求（580 或更新版本）；`CONTRIBUTING.md` 说明了每次发布前的 GPU 测试流程；README 与测试文档更新了测试数量与覆盖率。

## [0.1.7] - 2026-12-17

### 性能优化
- **Pallas Mosaic GPU Phase 1 核函数优化**（`f17773d`）：
  - **2DGS 全管线融合与光栅化重写**：将 SH3 评估融合进零屏障 `pack_aos_2dgs`（`47 regs`，`1,519 GB/s`），在 2DGS 反向中支持 `mask_sh_grad`，将 `exp/sigmoid` 与内联 AccuTile 计数融合进 `proj_2dgs_fwd`（`56 regs`），在 `proj_2dgs_bwd` 中就地融合 `quats/scales` Adam（`72 regs`）；为 `forward_2dgs` 关闭高分辨率破坏性全量 Split-K 并引入 `skip_median` 与 `2×32b` 零集体通信半循环（NCU `-37.9%`），在 `backward_2dgs` 中预计算 `s_cof[9]` 的 `s2_hi` 并向量化 `if_3d` 加载（NCU `-26.0%`）；同时为 RGBD 融合损失新增原生 `pred_stride=4` `v4` 梯度写与确定性 2DGS 几何损失归约（2DGS 消除 7 个 XLA 核函数，garden `2dgs_reg` 单步 `3.012 → 2.782 ms`，`-7.64%`，峰值显存 `-102 MB`）。
  - **OneSweep 基数排序、融合推理裁剪与训练尾部优化**：OneSweep 排序改为单块打包 SMEM + 64 寄存器移位寄存器 scatter + 1D TMA 键预取与 4-wide 值加载（占用率翻倍 `33.3% → 66.7%`，6 遍 NCU `-22.4%`）；融合推理将保守 FP16 `cull_limit` 打包入 AoS 槽位 7 并引入单二次型 `4×4/4×8` half-warp 椭圆裁剪（全 6 组配置 `-12.2%` 至 `-14.0%`）；训练尾部通过 `vis_words + fns.b32` 消除 Phase-0 屏障（屏障停顿 `-49%`），3DGS 投影反向改为 `rcp.rn` 与无 `exp` 的 `log_s` 梯度（MCMC 寄存器 `72 → 64`）。
- **Pallas Mosaic GPU Phase 2 核函数优化**（`c5a4cca`）：
  - **流式单遍融合损失**：将 `single_pass_fused_loss_pallas` 重写为 16 行多输出滑动寄存器 `32×112` 竖条流式核函数（`328 CTAs`，`26` 行 `48.1 KB` SMEM 环、`LDS.128` Stage 2、252 线程 Stage 4），warp 指令 `-21.7%`，3DGS / 2DGS / MCMC 3M 净降 `7.8–11.2 μs`。
  - **统一 39 寄存器推理光栅化、Block-128 视锥早退与手术式离群 Split-K**：将 `infer_rasterize_macro16_pallas`（`ts=8`）统一路由至 256 线程 `4×4` half-warp `_infer_rasterize_pallas_impl`（删除 782 行重复代码，`ts=8` 降 `129–134 μs`）；在 `GaussianInferenceScene` 惰性缓存每 128 高斯世界空间 AABB + 最大半径并在 `infer_proj_sh_pallas` 中执行 6 平面视锥早退（剔除 `51.8%–64.3%` 块、零误剔除、逐位一致）；新增单 CTA `mgpu_build_tile_worklist_splitk`（`7.0 μs`）与 PDL 重叠 FP32 就地 `_infer_splitk_combine_pallas`（`3.6 μs`），将 View 120 SM 偏斜由 `+68.2% / +122.7%` 压至 `+7.4% / +7.9%`；并为 `1024 <= total_tiles <= 8192` 的高分辨率 2DGS 启用手术式离群瓦片前向 Split-K。
- **Pallas Mosaic GPU Phase 3 核函数优化**（`445d56d`）：
  - **2DGS 内联 `3×3` 合并瓦片发射**：保留 `split_big` 通道并内联打包 `3×3` 椭圆+低通并集位掩码，2DGS `emit_tiles` 由 `62.7` 降至 `35.5 μs`（`1.77×`，DRAM 读由 `58.4` 降至 `16.9 MB` / `3.46×`）。
  - **融合推理预缩放锥曲线与 Horner 评估**：在 `packed_aos` 中预缩放 `(-0.5*LOG2E, -LOG2E, -0.5*LOG2E)` 锥曲线与 `e_lim`，光栅化 `k_loop` 改用 5 指令 Horner + 单指令 `ex2.approx.ftz.f32`（`40 regs` 满占用率，`_infer_rasterize_pallas_impl` `217.4 → 193.6 μs`，6 组推理配置再提速 `-3.8%` 至 `-4.5%`）。
  - **3DGS 手术式前向 Split-K 与预缩放 AoS 锥曲线**：为极端长尾瓦片启用 `_plan_fwd_split_3dgs` + `_combine_fwd_split_3dgs`（`min_len=3584`、`fwd_seg=256`、`v4` 缓冲），以 `bit-31` 双步长编码（`fwd=256 / bwd=128`）与尾部 `2×` 检查点头部调度避免反向长尾，结合预缩放 `tile_size=16` AoS 锥曲线、共享 `rcp`/轴子瓦片裁剪与 5 指令 Horner + `minnumf`（`AoS == SoA` 逐位一致，`_forward_3dgs_pallas_fused` `242.1 → 197.4 μs`，`3dgs_100` `-1.15%`，`mcmc3m_100` `-1.29%`）。
  - **MCMC 噪声注入精调**：`mcmc_inject_noise_pallas` 新增 CTA 级 `n_active` 与 `noise_scale > 0` 早退、logit 空间早跳过、`ld.global.v4.f32` 四元数加载与硬件 `sin/cos.approx.ftz.f32`（`32 → 30 regs`，`84.6 μs` 达 `99.5%` GDDR7 屋顶线）。
- **CuTe DSL 全管线算子系统优化（SM80+ 兼容）**（`bce22c2`、`2515a58`、`c00cc25`、`1db7e3b`）：
  - 引入 3DGS/2DGS half-warp 子瓦片裁剪与 32 桶 LPT 瓦片排序、仅可见行打包与清零、40 寄存器 3DGS 前向与蝶形归约 Split-K 反向、融合 `proj_3dgs_fwd` / `proj_3dgs_adam` / `pack_aos_3dgs_sh3` / 2 屏障 `SelectiveAdam` 尾部 / `Philox4x32-10` MCMC 噪声、2DGS 融合投影/`split_big` 瓦片发射/`fused_2dgs_geom_loss_cute`/256 线程双缓冲前向与 256 行 Split-K 反向，以及持久化网格基数排序、内联 `3×3` 瓦片发射与 40 寄存器 LPT 融合推理。
  - RTX 5090 garden 30k 交替 A/B 实测：3DGS 单步 `3.793 → 3.080 ms`（`1.231×`，显存 `-188 MB`）、2DGS 单步 `4.523 → 3.075 ms`（`1.471×`）、MCMC 3M 单步 `4.211 → 3.348 ms`（`1.258×`）、3DGS 融合推理全 6 组配置加速 `1.66×–2.24×`（所有内联 PTX 经 `ptxas --gpu-name sm_80` 验证兼容）。

### 修复与测试
- **多相机 2DGS 投影原子累加容差**（`29d04ad`）：放宽 `test_projection_2dgs_vis_words_and_visible_only` 多相机大数相消场景下的原子序舍入容差（单相机仍保持精确断言）。
- **测试套件**：RTX 5090 上全部 **479 项 GPU 测试**（`SPLATAX_BACKEND=pallas`）与 **8 项 CPU 分布式测试**（`JAX_PLATFORMS=cpu`）共 487 项全部通过；CuTe GPU 套件 218 项全部通过。

### 文档与基准评测
- 以 `v0.1.7` 刷新同一台 RTX 5090 上对照 `gsplat 1.6.0` 的完整 140 组 Mip-NeRF 360 默认 `float32` 评测（基于默认开启且预热的持久化编译缓存 `~/.cache/splatax/jax`，`gsplat 1.6.0` `2dgs_reg` 采用原生 1 行 C++ NaN 修复重跑使全部 70 组耗时直接可比），并补充全 7 场景 `GaussianInferenceRenderer` 融合推理 Pallas vs CuTe 对比（覆盖 `README.md`、`README_EN.md`、`docs/eval.md`、`docs/eval_en.md` 与双语 Sphinx 文档）：
  - **全部 70 组 30k 运行纯训练总耗时**：**`1.35 h`（`80.8 min`）** vs `gsplat 1.6.0` **`7.49 h`（`449.3 min`）** → **总体加速 `5.56×`**（较 `v0.1.6` 的 `1.47 h` 减少 `7.2 min` / `-8.2%`）；历史 63 组口径（不含 `2dgs_reg`）为 **`1.20 h`（`71.9 min`）vs `6.52 h`（`5.44×`）**。
  - **配置亮点**：默认 3DGS 降至 **`1m02s`（`62.4 s`，`6.40×`）** / `3.05 GB`（`-33.9%` vs `gsplat`，`-66.0%` vs Inria）/ `29.17 dB` / 验证渲染 `0.81 ms/张`（`8.02×`），7k 步仅需 `13.1 s`（`5.55×`）；`mcmc_1m`（`53.9 s`）、`mcmc_antialiased`（`54.6 s`）、`absgrad_antialiased`（`59.0 s`）、`absgrad`（`59.2 s`）与 `antialiased`（`59.7 s`）五组 30k 全部进入 **1 分钟以内**；2DGS 无正则化降至 **`1m07s`（`66.6 s`，`-20.3%` vs `v0.1.6`，`6.70×`）**，带正则化降至 **`1m16s`（`76.1 s`，`-12.5%` vs `v0.1.6`，`6.56×`，`28.72 dB` 领先 `gsplat` `+0.69 dB`）**。全部 10 组配置中 6 组 PSNR、9 组 SSIM 持平或领先 `gsplat`，峰值显存全部降低 `6.4%–34.1%`。
  - **全 7 场景 3DGS 融合推理（`default` 30k 检查点）**：Pallas 全部 6 组配置均值突破 **2,000 FPS**（`none/ts16` `0.500 ms` / `2,001 FPS`、`32b/ts16` `0.477 ms` / `2,094 FPS`、`16b/ts16` 与 `16b/ts8` `0.461 ms` / **`2,168 FPS`**），较 CuTe 加速 **`1.23×–1.42×`**，单场景 `bonsai` 最高达 **`2,925 FPS`**，跨后端最小 PSNR `≥ 75.25 dB`。

## [0.1.6] - 2026-12-15

### 性能优化
- **合并 `g4` 分支的 Blackwell G4 核函数优化**（`4a6e46e`、`6980f69`，合并提交 `daa0d6f`）：
  - 以确定性的单 CTA `_fixed_order_sum_pallas` 取代融合损失中的 4 级 XLA 瓦片归约（约 5 μs，原约 16 μs）。
  - 3DGS 前向光栅化：无分支 Horner 形式、单指令 `minnumf`，`T − fac` 复用 `fac = α·T`（48 寄存器，无溢出）。3DGS/Eval3D：拆分的瓦片发射、持久化基数排序、轮转梯度布局、并行的协作瓦片写入与前缀扫描、稳定的 LPT 调度、保守的子瓦片裁剪，以及精简的带掩码 SH3 路径。
  - 2DGS：以闭式 `_analytic_inv_4x4` 取代 `jnp.linalg.inv(viewmats)`（不再调用 cuSOLVER，保持单个 CUDA Graph），新增带精确 custom VJP 的 Mosaic GPU `depth_to_normal_pallas`。
  - 训练步：损失位随 12 字节的 `isect_stat` 一并读回，2DGS 正则权重缓存为设备标量，MCMC 噪声标量批量处理。
  - garden `default` 30k 训练（合并结果对比 v0.1.5 的 `main`）：110.8 → 106.8 s（−3.6%）。
- **可见性位字**（`81d090b`）：tile-count 模式的融合 3DGS 投影每 32 行写一个 `int32`（对 `rx > 0 && ry > 0` 做 warp ballot），反向清零、投影–Adam 回传与 Adam 尾部改读位字，不再各读一遍 42 MB 的 radii（garden 30k 状态每步 −1.8%）。
- **2DGS 深度通道单独传入**（`0daa1b1`）：同时渲染颜色与深度时，`rasterization_2dgs` 不再拼成 `(N, 4)` 特征；AoS 打包直接读深度，融合反向把深度梯度写入单独缓冲（省去 XLA 拼接与梯度切片）。2DGS 每步 −3.5%，garden `2dgs_reg` 训练 −2.6%。
- **inline-meta 路径恢复单一瓦片发射核函数**（`8a1e3f3`）：拆分发射（大足迹每个高斯单独一个 warp）只保留给 2DGS 的逐条目发射；1M 高斯合成场景推理一帧快 8–9%，训练不变。
- **2DGS 训练投影只写可见行**（`10fdd7d`）：garden `2dgs_reg` 30k 状态每个视角只有约 26% 的面元可见。在 `Trainer` 路径（单相机、紧凑可见 ID）上，2DGS 投影对被剔除的行只写 radii，其反向不再为这些行写梯度，SH 前向也跳过它们，投影同时输出可见性位字供反向清零、投影反向与 Adam 尾部使用。每步 3.575 → 3.311 ms（−7.4%）；garden 训练 `2dgs_reg` −5.3%，`2dgs_noreg` −6.0%。
- **2DGS Split-K 段长 512 → 256**（`ab31a66`）：每步 −0.75%（128 与 1024 都更慢）；garden `2dgs_reg` −0.6%，`2dgs_noreg` −0.9%。
- **恢复 `g4` 合并时丢失的 v0.1.5 2DGS 光栅化改动**（`001de37`）：反向重新把逐像素颜色与法线的回传累加器折叠为一个标量点积、`g_den` 延迟到 flush、cofactor 16B 对齐、颜色梯度成对原子加；前向按 `T − α·T` 更新透射率。2DGS 反向光栅化 1216 → 1009 μs、寄存器 105 → 92；`2dgs_reg` 每步 −6.6%，`2dgs_noreg` −1.8%。
- 合计：garden 30k 状态下 `2dgs_reg` 每步由 3.575 ms（合并后）降至 3.015 ms（−15.7%）。

### 新增
- **JAX 持久化编译缓存**（`39504e3`）：`splatax.utils.enable_compilation_cache()` 把 JAX 持久化缓存指向 `$XDG_CACHE_HOME/splatax/jax`（或 `~/.cache/splatax/jax`），缓存编译耗时不少于 0.02 s 的核函数。`splatax-train` 与 `examples/benchmarks/eval_m360.py` 默认开启（`--no-compilation-cache` 或 `SPLATAX_COMPILATION_CACHE=0` 关闭；已设置的 `jax_compilation_cache_dir` 保持不变）。garden `default` 在缓存命中时：30k 106.5 → 89.4 s，7k 30.7 → 17.3 s。

### 修复
- **`Trainer` 中的 2DGS 法线一致性损失**（`e961df6`；v0.1.5 之后 `g4` 合并引入的回退，未进入任何发布版本）：`rasterization_2dgs` 忽略了 `_camera_space_normals` 与 `_skip_depth_normal`，融合 2DGS 几何损失因此拿世界空间的渲染法线与相机空间的深度法线比较，且深度被除了两次 alpha。恢复 v0.1.5 的行为；garden `2dgs_reg` PSNR 27.10 → 27.18 dB（与 v0.1.5 一致）。新增两个测试，在旋转相机下检查这两个参数，并将融合损失与世界空间参考实现对照。

### 重构、测试与 CI
- **发布流程**：PyPI 发布受仓库变量 `ENABLE_PYPI_PUBLISH` 控制，未配置 Trusted Publishing 时 `v*` 标签不再导致发布流程失败（`5bc9898`）。
- **测试**：RTX 5090 上 474 个测试全部通过（v0.1.5 为 454 个），新增的 NaN 投毒测试检查只写可见行的 2DGS 训练路径从不读取被剔除的行。

### 文档与基准评测
- 以 `v0.1.6` 刷新同一台 RTX 5090 上对照 `gsplat 1.6.0` 的完整 140 组 Mip-NeRF 360 评测（`README.md`、`README_EN.md`、`docs/eval.md`、`docs/eval_en.md` 与中英双语 Sphinx 文档）。`splatax` 全部 70 组来自提交 `001de37` 上的同一次全量评测，开启持久化编译缓存（开始时为空）；更早的版本每次运行都重新编译全部核函数。
  - 63 次可比 30k 运行纯训练总耗时 **1.30 h**（77.8 min），`gsplat 1.6.0` 为 6.52 h，**总体加速 5.03×**（`v0.1.5` 为 1.43 h、4.54×）；全部 70 组合计 1.47 h。默认 3DGS 以 3.05 GB（−33.9%）峰值显存在 70.0 s（5.71×）内达到 29.18 dB / 0.879 SSIM。9 组可比配置中 6 组 PSNR、全部 9 组 SSIM 持平或高于 `gsplat`，峰值显存在每组配置上降低 6.7%–33.9%。
  - `gsplat 1.6.0` 的 2DGS 法线 + 畸变正则一行改为使用其不产生 NaN 的 Python `depth_to_normal` 重跑的结果（28.09 dB，`splatax` 为 28.61 dB），因为发布版训练脚本会发散：其融合 C++ 深度转法线算子的反向在法线长度为 0 处返回 NaN。这组重跑的耗时不参与比较。

## [0.1.5] - 2026-12-14

### 性能优化
- **P0：2DGS 发射均衡、单图几何损失、推理 LPT/SMEM 与持久化基数排序**：
  - 在 `_emit_tiles_pallas` 中将大高斯（`cnt >= 32`）拆分至独立 warp-per-Gaussian 通道（首波次 SM-first 无原子分配 + 尾部动态 work-stealing），将 2DGS 发射 SM 负载不均衡由 `10.86×` 降至 `1.01×`（`365 → 55 μs`）。
  - 在 `utils.py` 中以解析 4×4 仿射余子式求逆替代 `jnp.linalg.inv(viewmats)`（消除 14 次 `cuSOLVER` 调用与 CUDA Graph 断裂），新增精确 FP32 相机空间 `depth_to_normal_cam`，消除 `_step.py` 中的 `lax.cond` 图切分，并将 2DGS 法线+畸变损失与反向梯度融合为 `fused_2dgs_geom_loss_pallas`（`19.8 μs`；`2dgs_bonsai` 由 `2.801 ms` 降至 `2.142 ms/步`，`+30.75%`，收敛为 `55/55` 单图）。
  - 为 `infer_rasterize_macro16_pallas` 与 `infer_rasterize_rgbt_f16_pallas` 新增 LPT 瓦片调度与 16B 分离 SMEM 平面（`s_p0` / `s_p1` 搭配 `ld.shared.v2`，SMEM 读冲突 `7.36M → 1.48M`，占用率 `88.6% → 97.8%`）。
  - 将 OneSweep 基数排序 scatter 改造为持久化固定网格（`4×SM` CTAs 配合 `mbarrier` 失效复用），`infer_garden` 双遍排序由 `194.9 μs` 降至 `81.2 μs`。
- **P1：融合损失 16B AoS 向量化、3DGS/2DGS 光栅化反向微架构调优与融合推理 `proj+isect`**：
  - `fused_l1_ssim_loss`：将 SMEM 打包为 `<= 48 KB` 的 16B 对齐 `float4` AoS 平面（`_STAT_STRIDE=43`、`_BLUR_STRIDE=33`），启用 `LDS.128/STS.128/LDS.64/STS.64` 与 `_ptx_st_shared_v2_f32`（bank 冲突降 `5.2×`，FMA 占比 `35.7% → 41.4%`；`garden` `105.1 → 97.0 μs`，`bonsai` `132.4 → 119.2 μs`）。
  - 3DGS 前/反向光栅化：在 `_store_rgb_warp_grads` 中对 `field >= 8` 按 `(warp+1)&3` 轮转槽位（在 `_sum_4w` 中保持精确累加顺序，SMEM 写冲突降 `37×`：`4.80M → 0.13M`），外提 `half_c2`/`negf`/`fac` 复用。
  - 2DGS 前/反向光栅化：将逐像素颜色与法线反向累加器折叠为 2 个标量点积，在非 `absgrad` 路径将 `g_den_3d` 延迟至 Warp 1 flush，将 `s_cof` 9→12 对齐以启用 `LDS.128/STS.128`，并以 `REDG.F32x2` 向量化 `g_col` 刷出（寄存器 `109 → 92`，`5 CTAs/SM`，NCU `1105.4 → 892.2 μs` / `1.24×`；`2dgs_bonsai` 降至 `1.967 ms` 均值，跌破 `2.0 ms`）。
  - 压缩推理 `proj+isect` 管线：将 AccuTile `tile_count_spec` 与 `inline_meta` 融合进 `infer_proj_sh_pallas`，在 `return_aos=True` 时跳过被剔除原语及冗余 SoA/`radii` 写入并按需计算 SH3 基函数（`block=128`），`isect_tiles_pallas` 以单 32B 扇区读取 `packed_aos`（`infer_proj_sh` DRAM 写降 `5.57×`：`251.7 → 45.2 MB`，`301.9 → 137.9 μs`；消除 `_count_tiles`；`_emit_tiles` `92.1 → 38.1 μs`；RTX 5090 32B YCoCg `ts=16` 下 `infer_garden_32b` 达 **`0.69 ms` / `1,448 FPS`**，`infer_bonsai_32b` 达 **`0.39 ms` / `2,598 FPS`**）。

### 修复
- **CPU 回退守卫与 `mypy` 静态类型**：在 `src/splatax/training/_step.py` 中为 `use_fused_2dgs_geom` 增加 `_use_pallas(jnp.float32)` 守卫，修复 CPU 平台下（如 `JAX_PLATFORMS=cpu`）测试误入 Mosaic GPU 融合几何损失核函数导致的 `ValueError`；在 `src/splatax/experimental/render/functional/gaussian_inference.py` 中显式声明条件分支后端函数类型为 `Any`，修复 `mypy` `[assignment]` 报错。

### 文档与基准评测
- 刷新 `v0.1.5` 在同一台空闲 RTX 5090 上对照 `gsplat 1.6.0` 的完整 70 组默认 `float32` Mip-NeRF 360 评测报告（覆盖 `README.md`、`README_EN.md`、`docs/eval.md`、`docs/eval_en.md` 与中英双语 Sphinx 文档）：
  - **Mip-NeRF 360（同协议无损 PNG，默认 `float32`，63 组有效 30k 运行）**：纯训练总耗时由 `v0.1.4` 的 `1.48 h`（`5,336.4 s`）降至 **`1.43 h`（`5,164.3 s` / `86.1 min`）**，较 `gsplat 1.6.0` 的 `6.52 h`（`23,462.9 s`）加速 **4.54×**；全部 70 组合计 **`1.65 h`（`5,939.8 s`）**（较 `v0.1.4` 减少 `4.9%`）。默认 3DGS 为 **`1m17s`（`77.3 s`，5.16×）** / `3.11 GB`（`-32.5%` vs `gsplat 1.6.0`，`-65.2%` vs Inria 3DGS）/ 验证渲染 **`0.90 ms/张`（`1,113 FPS`，7.25×，`bonsai` 达 `1,675 FPS`）** / `29.16 dB` / `0.878 SSIM`；`default`、`absgrad`、`antialiased` 与 `absgrad & antialiased` 四组均突破 **5×**；`mcmc (3 mill)` 保持 `29.96 dB / 0.895 SSIM`（`126.6 s`）；2DGS 无正则化由 `106.5 s` 降至 **`98.2 s`（`1m38s`，4.54× vs `gsplat 1.6.0`，PSNR 升至 `29.02 dB`）**，带正则化由 `130.1 s` 降至 **`110.8 s`（`1m51s`，`-14.8%` / `1.17×` vs `v0.1.4`）**；全部 10 组配置验证集渲染延迟全面下降（3DGS 降 `4.7%–13.4%`，2DGS 降 `24.6%–25.0%` 并跨入 `< 1.0 ms`）。

## [0.1.4] - 2026-12-13

### 性能优化
- **3DGS / 2DGS Pallas Mosaic GPU 光栅化器与融合投影重构**：
  - 将 3DGS 前向光栅化重构为 `4×4` half-warp 布局，将 3DGS 反向光栅化重构为 Top/Bot `8×4` 布局并在 3DGS / 2DGS 反向中加入精确零 cotangent 早退（跳过无梯度像素计算）。
  - 融合 3DGS 投影与 `count_tiles` 阶段，消除中间 `radii` 读写流量；新增内联 `3×3` 瓦片相交快路径，并对深度基数排序与 2DGS 前/反向核函数进行寄存器瘦身与指令级优化。
  - 新增 2DGS 自适应稀疏 Split-K 前向光栅化并扩展至辅助/验证渲染路径；将 LPT Split-K 调度升级为尾段优先调度并消除冗余清零。
- **单图编译训练步、Morton 重排与 MCMC / 抗锯齿路径优化**：
  - 将编译训练步收敛为单图执行，并针对 `absgrad`、MCMC 与 `antialiased` 路径消除冗余张量与分支开销。
  - 新增 GPU Morton 空间重排、核内 MCMC 噪声融合（`Philox4x32-10`）与核内早退，以及对 `Trainer.evaluate` 的 JIT 缓存。
  - 保持容量分桶在致密化与同步前后的设备 `sharding` 一致性，消除冗余 `pxla` 重编译，并在优化器空矩张量分支跳过无效 GPU 算子。

### 新增
- **可选 opt-in 训练加速与显存压缩预设（默认全部关闭）**：
  - `shN` 高阶球谐优化器状态压缩（`shN_moment_dtype` / `--shN-moment-dtype`）：在默认 `float32` 之外新增 `bfloat16`（二阶矩随机舍入）、`bfloat16_row`（BF16 一阶矩 + 逐高斯 FP32 二阶矩）与 `rmsprop_row`（去掉一阶矩、逐高斯 FP32 二阶矩并跳过零梯度权重读写）。
  - 基于 `v_row` Fisher 统计的动态漫反射/高光 SH 跳过（`shn_active_ratio` / `--shn-active-ratio`）、瓦片反向采样（`tile_bwd_keep_ratio` / `--tile-bwd-keep-ratio`）、离散盒式降采样分辨率计划（`resolution_schedule` / `--resolution-schedule`）、致密化增长 top-k 上限（`grow_budget_max` / `--grow-budget-max`）与致密化后定期剪枝（`post_prune_*` / `--post-prune-*`），统一暴露于 `TrainConfig`、`splatax-train` 与 `examples/benchmarks/eval_m360.py`。

### 修复
- **Eval3D Split-K 反向 `total_tiles` 传递与门控 `shN` 快照掩码**：修复 Eval3D Split-K 反向核函数缺失 `total_tiles` 参数的问题，在导出/评估门控 `shN` 快照时正确应用活跃掩码，并稳定 GPU 测试中的边界断言。

### 重构、测试与 CI
- **迁移至稳定 `jax.pallas` 公开接口**：将全部 14 个 `splatax.pallas` 核函数模块与 `_ops.py` 调度层迁移至 `jax.pallas`（`jax.pallas.mosaic_gpu`）及 `jax.pallas.align_to`，将私有 `jax.experimental.mosaic.gpu` 底层原语集中隔离至 `_mgpu.py`；为 `mgpu_call` 默认设置 `compiler_params=_NO_REDUCE`（9 处传统高阶归约回退显式保留 `compiler_params=None`），并统一 124 处 `RefType` 声明为 `_REF_RO` / `_REF_WO` / `_REF_RW`。
- **代码去重、静态检查收紧与 Pallas 测试拆分**：抽取共享 MLIR 数学辅助模块 `src/splatax/pallas/_mlir_math.py`、集中球谐常量至 `_constants.py` 与 `_unwrap_array` 至 `utils.py` 并清理无用代码；收紧 `pyproject.toml` 中的 Ruff 规则并修复 `examples/` 下全部告警；将 4,006 行的 `tests/test_pallas_fallback.py` 拆分为 `tests/_pallas_helpers.py` 及 4 个按领域划分的测试文件（`test_pallas_fallback.py`、`test_pallas_projection_isect.py`、`test_pallas_rasterize.py`、`test_pallas_trainer.py`）。

### 文档与基准评测
- 刷新 `v0.1.4` 在同一台空闲 RTX 5090 上对照 `gsplat 1.6.0` 的完整 70 组默认 `float32` Mip-NeRF 360 评测报告（覆盖 `README.md`、`README_EN.md`、`docs/eval.md`、`docs/eval_en.md` 与中英双语 Sphinx 文档），并补充 COLMAP 训练指南中的 opt-in 加速/控显存预设说明：
  - **Mip-NeRF 360（同协议无损 PNG，默认 `float32`，63 组有效 30k 运行）**：纯训练总耗时由 `v0.1.3` 的 `2.05 h`（`7,395.8 s`）降至 **`1.48 h`（`5,336.4 s` / `88.9 min`）**，较 `gsplat 1.6.0` 的 `6.52 h`（`23,462.9 s`）加速 **4.40×**，较 `v0.1.3` 减少 **27.8%（1.39×）**；全部 70 组合计 **`1.74 h`（`6,246.9 s`）**（较 `v0.1.3` 减少 **26.1%**）。默认 3DGS 为 `1m21s`（`81.3 s`，**4.91×**）/ `3.03 GB`（`-34.2%` vs `gsplat 1.6.0`，`-66.1%` vs Inria 3DGS）/ 验证渲染 `0.98 ms/张`（`1,023 FPS`，**6.67×**，`bonsai` 达 `1,621 FPS`）/ `29.17 dB` / `0.879 SSIM`；`antialiased`（`74.1 s`，**5.38×**）与 `absgrad & antialiased`（`70.9 s`，**5.14×**，`29.35 dB`）均突破 5× 加速；`mcmc (3 mill)` 降至 `127.6 s`（`-32.0%` vs `v0.1.3`）并保持 `29.96 dB / 0.895 SSIM`；2DGS 无正则化由 `131.4 s` 降至 `106.5 s`（**4.19×** vs `gsplat 1.6.0`），带正则化由 `151.0 s` 降至 `130.1 s`（`28.73 dB`）。9 组有效配置中 **6 组 PSNR 严格高于 `gsplat 1.6.0`**，**全部 9 组 SSIM 持平或领先**，验证集渲染延迟较 `v0.1.3` 再降 `4.7%–14.8%`。

## [0.1.3] - 2026-12-11

### 性能优化
- **Pallas Mosaic GPU 剔除、可见性压缩与减少重编译**：收紧二维高斯可见性边界框与视锥/AccuTile 剔除，引入可见原语顺序压缩（`compact_vis`）与融合 2DGS 二次型（conic）计算，降低训练与推理阶段的无效访存与重复编译开销。
- **子瓦片精确剔除与 2DGS/3DGS 推理惰性尾填充**：
  - 3DGS 新增 2-edge 子瓦片椭圆剔除，并收紧投影与稀疏瓦片路径；在 `rasterization()` 的默认/推理 Pallas 路径中复用公共 `_finalize_isect_meta()`，开启延迟尾掩码（`can_skip_tail`）、`uint16` 瓦片排序键与 `compact_vis`（`with_lidar` 分支保持显式尾掩码，访问 `meta` 时按需恢复标准 `uint32` / `0xFFFFFFFF` / `-1` 契约），同时为 Blackwell GPU 配置 96 MB L2 `radii` 跳过阈值。
  - 2DGS 在 `isect` 中实现精确不相交双区间 `E_3d ∪ D_2d` AccuTile 并集，在前向（`8×4`）与反向（`8×8`）光栅化中加入投影四边形 4-edge 子瓦片精裁与向量化共享内存 `v4` 加载；2DGS 投影将 `opa >= ALPHA_THRESHOLD` 提前剔除置于视球剔除之后，外提针孔分支，并在被剔除分支对稠密输出 `o_em2` / `o_econ` 显式写零以避免 GDDR7 写分配 RFO 退化；同时在 `rasterization_2dgs()` 中启用延迟尾掩码、`uint16` 排序键与 `compact_vis`。
- **门控 OneSweep 基数排序与 32 桶 LPT 瓦片调度**：在 Pallas 瓦片相交排序与光栅化调度中新增门控 OneSweep 基数排序与按负载分桶的 32 桶 LPT（Longest Processing Time）调度，缓解高密度视角下的长尾瓦片不均衡。
- **Checkpointed Split-K 反向光栅化与公共 MLIR 辅助复用**：为 3DGS（含融合 `tile_size=8` 路径）、2DGS 与 Eval3D 光栅化反向新增 checkpointed Split-K 并行化实现，并将 3DGS 光栅化器中的重复逻辑抽取复用至共享 Split-K MLIR 辅助函数（`rasterize.py` 净减少 114 行）。
- **零拷贝 `libpng16` 流式 PNG 解码与默认 Grain 预取调优**：在 `splatax.data` 中通过按需缓存的 `ctypes` 绑定直接调用系统 `libpng16` 解码无额外色彩块、非交错的 8 位 RGB PNG（释放 GIL 并零拷贝写入目标缓冲区；其他 PNG 格式或异常文件自动回退至 Pillow，且 `RGB` 模式跳过冗余 `.convert("RGB")`）；将 `image_dataset`、`training_frame_dataloader` 与 `ColmapDataset.to_grain_dataloader` / `to_grain_dataset` 的默认参数调整为 `num_threads=4`、`prefetch_buffer_size=12`（与 NCore 数据管线一致）。

### 修复
- **修复 `tile_size=8` 融合推理 SoA 路径的 MLIR 校验错误**：`splatax.pallas.inference_fused.infer_rasterize_macro16_pallas` 的 SoA 分支调用 `_mlir_eval_pixel_pair` 时将 `sig0` 误置于 `T1` 之后，导致 `al1`（`i1`）落入 `sig0`（`f32`）参数位并在 `arith.cmpf` 处触发 `VerificationError`；现已修正参数顺序并将 `use_f16x2` 与 AoS 分支统一为 `out_f16`。

### 重构、测试与 CI
- 扩充核心算子、场景管理、数据加载与训练模块的单元测试与分支覆盖率（新增 2,414 行测试代码）。
- 移除 8 个模块中未使用的内部辅助函数定义（`-554` 行）。
- 升级为 Python 3.12 风格的 lint 与类型注解规则，并在 GitHub Actions CI 中新增 `mypy` 静态类型检查。

### 文档与基准评测
- 刷新 `v0.1.3` 在同一台空闲 RTX 5090 上对照 `gsplat 1.6.0` 的统一全量 70 组 Mip-NeRF 360 评测与微基准报告（覆盖 `README.md`、`README_EN.md`、`docs/eval.md`、`docs/eval_en.md` 与中英双语 Sphinx 文档）：
  - **Mip-NeRF 360（同协议无损 PNG，63 组有效 30k 运行）**：纯训练总耗时由 `v0.1.2` 的 `2.57 h`（`9,261.2 s`）降至 **`2.05 h`（`7,395.8 s`）**，较 `gsplat 1.6.0` 的 `6.52 h`（`23,462.9 s`）加速 **3.17×**，较 `v0.1.2` 减少 **20.1%（1.25×）**；全部 70 组合计 **`2.35 h`（`8,453.0 s`）**（较 `v0.1.2` 减少 **19.1%**）。默认 3DGS 为 `1m55s`（`115.2 s`，**3.47×**）/ `3.05 GB`（`-33.8%` vs `gsplat 1.6.0`，`-65.9%` vs Inria 3DGS）/ 验证渲染 `1.10 ms/张`（**5.91×**）/ `29.10 dB` / `0.878 SSIM`；`mcmc (3 mill)` 达 `29.97 dB` / `0.895 SSIM`；2DGS 无正则化由 `162.3 s` 降至 `131.4 s`（**3.39×** vs `gsplat 1.6.0`，`29.05 dB`），带正则化由 `169.7 s` 降至 `151.0 s`（`28.75 dB`）。全部 10 组配置的验证集渲染延迟较 `v0.1.2` 下降 `19.5%–40.2%`。
  - **微基准（`1280×720` / `1920×1080`，种子 `7/11/19/23`）**：Pallas `Trainer` `3dgs` `step=3001` 由 `1.461 ms` 降至 `1.407 ms`（`711/s`，**3.79×** vs `gsplat 1.6.0`），`2dgs` `step=6` 由 `2.156 ms` 降至 `2.111 ms`（**4.06×**），`3dgut` `step=6` 由 `2.375 ms` 降至 `2.255 ms`（**3.26×**）；`2dgs` `step=3001` 在 100k 均匀合成场景上因精确并集/子瓦片裁剪与 Split-K 调度开销为 `1.669 ms`（`v0.1.2` 为 `1.539 ms`，但仍达 **5.13×** vs `gsplat 1.6.0`，且真实 Mip-NeRF 360 2DGS 全面提速）；`3DGS Rasterizer` `c=3 / c=4` 前向分别由 `0.143 / 0.146 ms` 降至 `0.134 / 0.135 ms`；`1M @ 1080p`（`ts=16`）压缩推理全面突破 `1,000+ FPS`（`0.982 / 0.935 / 0.937 ms`）。

## [0.1.2] - 2026-12-10

### 新增
- **逐位可复现的 3DGS 梯度**：`rasterization()` 与 `rasterize_to_pixels()` 新增 `deterministic=True` 参数，`TrainConfig` 新增 `deterministic` 字段，`splatax-train` 与 `examples/simple_trainer.py` 新增 `--deterministic` 选项。
  - Pallas 光栅化反向不再使用浮点原子加法累加梯度。每个瓦片-高斯相交对将其梯度写入按高斯分段的缓冲区中的一行，再由归约核函数按固定顺序对各段求和；背景颜色梯度先逐瓦片求部分和，再按固定顺序求和。
  - 瓦片相交直接提供行布局，因为其基数排序以排序前的下标作为负载；未提供该布局时，光栅化器使用 XLA 构建。
  - 相同输入下，梯度与训练结果均逐位一致。在 RTX 5090 上以 1280×720 分辨率训练 30 万个高斯时，每个训练步的 GPU 时间增加约 8%（由 1.30 ms 增至 1.41 ms）。
  - 在 `Trainer` 中，该模式覆盖相机位姿优化（`pose_opt`）、PPISP 后处理模块、`absgrad` 以及每步多个相机的训练；在 GPU 上，深度损失的反向传播是 XLA scatter-add，因此还需设置 `XLA_FLAGS=--xla_gpu_deterministic_ops=true`。
  - 每次调用可渲染同一场景的多个相机：投影与 SH 求值逐相机执行，使每个高斯来自各相机的梯度按固定顺序相加。packed 模式下，`DefaultStrategy` 按相机累加二维梯度统计量；PPISP 参数与位姿嵌入在同一图像或相机于一个批次中出现多次时，也按固定顺序累加其梯度。
  - 前导批次维度（一次调用渲染多个场景）、3DGUT、`sparse_grad` 与 `distributed`，以及 `Trainer` 中的 2DGS 模式与双边网格暂不支持，会抛出异常。
  - `test_orbax_checkpoint_save_and_resume_exact_parity` 改为在确定性模式下训练并逐位比较参数；此前该测试因原子加法的不确定性而间歇性失败。

### 性能优化
- **Pallas Mosaic GPU 核函数：面向 Hopper / Blackwell 的 L2 局部性、占用率与 PDL 优化**：
  - `_mgpu`：新增 `mgpu_planar_snake_2d` 瓦片调度、`mgpu_call` 中适用于 Hopper 及更新架构的 PDL（Programmatic Dependent Launch，`griddepcontrol`）封装、非 FTZ 的 `sqrt.approx`，以及 `v2` f32/i32 存储。
  - 球谐函数：内联单相机情形的 `o_cam = -R^T @ t`；前向加载不再使用 evict-first `.cs` 提示，并优先采用 32 字节对齐的 Blackwell 256-bit `ld.global.v8.f32`（Hopper 回退为 128 线程 1D TMA）；反向保留 256 线程 `.cs` 流式加载。预热后 SH3 前向约加速 1.9×，前向 + 反向约加速 1.33×。
  - 投影：将 2DGS 前向 / 反向与 UT 针孔投影分别融合为单个 `inline_mgpu` 核函数，加入提前裁剪与向量化加载 / 存储；通过统一相机参数外提及重算 `Q` 与 `P^T @ Sigma` 降低 3DGS 反向的寄存器压力（不求相机梯度时 72 → 64 个寄存器，求相机梯度时 91 → 88 个）。
  - UT 投影：按需计算卷帘快门的 `pose0` / `pose1` 旋转，并在线累积平移后的 UT 矩（鱼眼 + 卷帘快门：120 → 104 个寄存器）；外提不透明度提前跳过判断，折叠常量除法，以 `rsqrt` 替代 `sqrt` + `divf`，并引入 FMA、`v2` 存储与 PDL。
  - 光栅化器（3DGS、2DGS、Eval3D）、压缩推理与融合损失：引入 planar-snake 瓦片调度、PDL、Blackwell `v8` AoS 打包存储、`chunk=64` 的双缓冲 `macro16`、FMA、矩形裁剪中的近似 `rcp` / `sqrt`，以及驻留 L2 的融合损失梯度（3DGS 光栅化反向：72 → 68 个寄存器）。
  - LiDAR、稀疏瓦片、瓦片相交与 `SelectiveAdam`：消除 LiDAR 中的 `divf` 常量，将 LiDAR 初始化升级为 Blackwell `v8` 访存、四元数预取升级为 `v4`，稀疏反向中的 `1/(1-alpha)` 改用 `rcp.approx`，稀疏 `means2d` 预取向量化为 `v2`，在密集贡献高斯查询中启用 planar-snake 调度，并启用 PDL。
- **Pallas Mosaic GPU 核函数进一步微调**：SH 前向新增 `cp.async` gather 与 `sh0` 预取；3DGS 投影预计算裁剪范围并拆分梯度 warp 归约；融合 2DGS 与 Eval3D 光栅化核函数引入逐 warp 裁剪；PDL `launch_dependents` 提前至 `griddepcontrol.wait` 之后立即触发；外提 `SelectiveAdam` 参数加载并在共享内存中暂存 Phase 4 均值。
- **Pallas 编译耗时回退修复与 eager `mgpu_call` 缓存**：在 `_fixed_order_sum` 中每 3 层两两归约插入 `jax.lax.optimization_barrier`（结果逐位一致，消除 XLA 指数级树融合编译膨胀），并对顶层长度大于 8 的 eager 归约启用 JIT 封装；移除 CTA 无条件覆写槽位处的冗余输出预清零；仅在 `aliases` 非空时用 `sequential_vmap` 包装 `mgpu_call`；在 `mgpu_call` 中为具体数组的 eager 调用新增有界 LRU 缓存（`maxsize=256`）。
- **零拷贝 `fori_loop` 基数排序核函数复用与融合辅助 `Trainer` 训练步**：`_radix_sort_pairs_pallas` 改用无交换 4-ref ping-pong carry（4 遍排序固定发射 3 个 custom call，3DGS 端到端含损失编译耗时降低约 20.7%）；在 `use_jit=True, packed=False` 下，将 `DefaultStrategy` / `MCMCStrategy` 启用 `bilateral_grid`、`ppisp`、`pose_opt`、`depth_loss` 或非针孔相机模型的辅助 `Trainer.train_step` 路径接入 `build_compiled_train_step`。
- **融合 Pallas Mosaic GPU 后处理核函数（`bilateral_grid` 与 `ppisp`）**：新增 `splatax.pallas.post_process`，在 `bilateral_grid` 反向中以 warp 级活跃亮度切片归约（`redux.sync.or.b32` + `shfl_bfly`）消除 `L <= 16` 时的共享内存原子争用，并通过 `_fixed_order_sum` 提供逐位确定性的 FP32 `ppisp` 前/反向核函数。在 RTX 5090（300k 高斯 @ 1280×720）上，`Trainer` 端到端单步耗时：`bilateral_grid` 由 `3.405 ms` 降至 `1.492 ms`（**2.28×**），`ppisp` 由 `1.614 ms` 降至 `1.328 ms`（**1.22×**）。
- **`packed=True` 模式的 `nnz` 容量分桶与 JIT 训练步**：Pallas 3DGS / 2DGS 投影新增 `count_only` 与 `packed_slots`（含尾部清零、`is_new` 相邻槽位守卫以及多相机 `deterministic=True` 下的逐相机槽位切片与形状校验），复用 `_get_aux_jit_fn` 与几何增长的 `nnz` 容量分桶。在 RTX 5090（300k 高斯 @ 1280×720、移动相机）上，packed 3DGS 中位单步耗时由约 `1,618.4 ms` 降至 `3.866 ms`（2DGS 为 `4.235 ms`）。
- **`examples/simple_trainer.py` 非打包路径形状缓存 JIT**：为 `effective_packed=False` 新增容量为 8 的 LRU `jax.jit` 缓存，拆分 `(sh0, shN)` 颜色输入并支持 `max_isects` 溢出动态扩容（`--max_steps 100` 冷启动墙钟耗时由 `20.47 s` 降至 `1.92 s`，加速 **10.66×**）。
- **`SelectiveAdam.step` 不再逐次重新编译 Pallas 核函数**：在 Pallas 后端上，`SelectiveAdam.step` 以 eager 方式调用 Pallas 核函数，每次调用都要重新追踪并编译该核函数，主机耗时约 13 ms。`Trainer` 的通用训练步（启用后处理、`pose_opt`、深度损失或非针孔相机模型等情形）与示例训练脚本每步对每个高斯参数各调用一次；对于六个参数，每步约有 80 ms 耗费在主机端。现改为经 `jax.jit` 缓存后调用，每种形状只编译一次；CuTe 与纯 JAX 后端不会逐次重新编译，仍以 eager 方式调用。通用训练步还将瓦片-高斯交集溢出标志的读取移至训练步末尾，使主机在设备执行前向与反向传播期间即可提交随后的参数更新。Adam 更新结果与此前逐位一致。在 RTX 5090 上以 1280×720 分辨率、启用双边网格训练 30 万个高斯时，每个训练步的主线程 CPU 时间由约 90 ms 降至约 3 ms；在 GPU 同时运行其他任务的条件下，每步墙钟时间由约 100 ms 降至约 12 ms。

### 修复
- **`jax.vmap` 与 `shard_map(check_vma=True)` 兼容性**：修复 Pallas Mosaic GPU、CuTe DSL 与纯 JAX 三套后端在 `jax.vmap` 与 `shard_map(check_vma=True)` 变换下的多处兼容问题。
- **相机梯度与融合 L1+SSIM 损失值不再依赖原子加法的执行顺序**。3DGS 投影反向与 SH 反向改为按块写出相机梯度的部分和，融合损失核函数改为每个瓦片写出一份部分损失，再按固定顺序求和，与是否设置 `deterministic=True` 无关。packed 投影此前把每个高斯的相机梯度逐一原子加到同一个 float 上：30 万个高斯时，其相对 float64 参考值的误差为 5.4e-4，现为 7.2e-8。packed 模式下，SH 求值对相机原点的梯度此前由 XLA scatter-add 累加，现同样按固定顺序求和。
- **安装包不再附带仅限非商业用途的 LiteGS 许可证，所有 Python 源文件均已注明许可证**。`src/splatax/kernels/LICENSE.LiteGS` 已不覆盖任何现有代码：CuTe 融合 L1+SSIM 损失移植自 MIT 许可的 fused-ssim 核函数（AMD-Ecosystem 分支，提交 `d3213b4`），其许可声明保留在 `LICENSE.fused_ssim` 中；改编自 LiteGS 的代码已在 v0.1.0 之前移除。仓库中的所有 Python 文件现均带有 SPDX 版权与许可证声明；包含 `gsplat` 模块代码或文本的文件按 Apache-2.0 的要求保留相应模块的版权声明。
- **`FusedGaussianLosses` 不再把 `(N, 1)` 的密度广播为 `(N, N)`**。传入可见性时，`(N, 1)` 形状的密度此前与 `(N,)` 形状的可见性相乘，得到 `(N, N)` 的结果；现按 `gaussian_density_reg` 的方式调整可见性的形状，结果保持 `(N, 1)`。
- **`Strategy.check_sanity` 不再把冻结的 splat 视为可训练参数**。`GaussianScene.from_state_dict` 以 `nnx.BatchStat` 恢复的冻结 splat 此前被要求配备优化器；现与 gsplat 中 `requires_grad=False` 的参数一样，不应配备优化器。`GaussianScene.state_dict` 现也把带有 `requires_grad=False` 元数据的 `nnx.Param` 记为冻结。因此，场景含有冻结的 splat 时，`Trainer` 会在初始化时报错，而不再训练这些 splat。
- **`GaussianScene` 的子类在致密化后不再出现 `component_index` 长度不符**。单组件场景的快速路径只适用于 `GaussianScene` 本身，子类的 `on_duplicate`、`on_split`、`on_remove` 与 `on_sample_add` 此前却直接返回，未调整 `component_index`，随后的 `validate()` 因而失败；现改为按通用路径处理。
- **`DynamicStrategy` 在 `dynamic_mask` 的长度与高斯数量不符时报错**。以默认的 `num_gaussians=0` 调用 `initialize_state` 后，致密化此前会使 `dynamic_mask` 静默地与高斯失去对应；现 `step_post_backward` 抛出 `ValueError`，并给出应传入的 `num_gaussians`。
- **`rasterize_to_indices_in_range` 与 `rasterize_to_indices_in_range_2dgs` 在 GPU 上接受任意大的 `range_end`**。Pallas 与 CuTe 后端此前以 32 位整数计算 `range_end * tile_size**2`，因此按 gsplat 文档与测试的用法传入 `2**30` 或 `10**10` 等值时，结果为空或被截断，部分取值还会导致越界读取；现于调用核函数前把区间限制在不改变结果的上界内。`range_start` 为负数时，各后端此前会读取前一个瓦片的数据，现抛出 `ValueError`。
- `splatax.training.checkpoint.__all__` 不再导出私有函数 `_restore_optax_adam_state`。
- **`LidarModel.valid_sensor_angles` 在方位角起点处同样留有容差**。模型层的视场检查此前只在另外三条边界上留有 `2 * fov_eps_factor` 倍 `float32` 机器精度的容差，舍入误差因此使传感器自身第 0 列的部分元素落在视场之外；现方位角起点也留有相同的容差。在默认的 `fov_eps_factor` 下，模型层与 `world_points_to_sensor_angles_shutter_pose` 所用的检查接受相同的角度。gsplat 1.6.0 的模型层检查在起点处不留容差。

### 文档
- 中英文 README、更新日志、Sphinx 文档与评测报告统一改为正式书面语，同步中英文内容并统一术语。
- 明确 `splatax` 为独立实现，其公开 API 参考 `gsplat` 设计；文档将 `gsplat 1.6.0` 表述为 API 参考与性能对照基线，不再称其为上游项目。
- 补齐公开 `__all__` 符号的 API 文档登记与 docstring（由 `tests/test_api_docs_coverage.py` 校验），并完善开源仓库规范文件（`CONTRIBUTING.md`、`CODE_OF_CONDUCT.md`、`CITATION.cff`、GitHub Issue / PR 模板，以及中英双语 Sphinx 开发者与架构指南 `developer.rst`）；在 `pyproject.toml` 与中英文 README 中补充 GitHub Pages 在线文档、贡献指南、许可证、依赖透明度与引用链接。
- 刷新 `v0.1.2` 在同一台 RTX 5090 上对照 `gsplat 1.6.0` 的微基准测试与完整 70 组 Mip-NeRF 360 评测结果：63 次有效 30k 运行纯训练总耗时 **2.57 h vs 6.52 h**（总体加速 **2.53×**）；默认 3DGS 为 `2m29s` / `2.99 GB`（`-35.1%` vs `gsplat 1.6.0`，`-67%` vs Inria 3DGS）/ `29.21 dB` / `0.879 SSIM`；`mcmc (3 mill)` 达 `29.99 dB` / `0.895 SSIM`；2DGS 无正则化由 `184.5 s` 提速至 `162.3 s`（相对 `gsplat 1.6.0` 加速 **2.75×**），带正则化由 `191.8 s` 提速至 `169.7 s`。
- 更正测试数量（完整 GPU 测试套件 360 项；CPU 子集 192 项，其中 21 项仅限 GPU 的核函数回归测试在 CPU 上自动跳过）、3DGS 论文标题、README 中对 v0.1.0 后端优先级的描述、`splatax-profile` 的用法与用途、`splatax-view` 支持的显示模式、`rasterization()` 中 `packed` 参数的默认值、`examples/av_trainer.py --ckpt` 示例、`DeformNetwork` 的输出项、Grain 数据管线的适用范围、Orbax 检查点为同步保存、评测报告中的逐场景加速区间，并注明 `32b` / `16b` SH 压缩为有损量化；修复若干未能正确渲染的行内代码与粗体标记。

### 打包与 CI
- GitHub Actions CI 的 CPU 测试子集改为在 Python 3.12 与 3.13 上分别运行，并使用 `pytest-cov` 统计语句与分支覆盖率；覆盖率写入作业摘要（job summary），`coverage.xml` 与 HTML 报告以 artifact 形式上传。README 补充了完整测试套件与 CPU 测试子集的覆盖率。
- 在 GitHub Actions CI 中新增全部受追踪 Python 文件的 SPDX 许可证文件头校验，以及 `uv build` 产物的许可证随包与无杂项文件校验（禁止包含 `.git`、`__pycache__`、`.DS_Store`、`._*`）。
- PyPI 分类标签由 `Operating System :: OS Independent` 改为 `Operating System :: POSIX :: Linux`，与 CI 实际测试的平台一致。

## [0.1.1] - 2026-12-06

### 变更
- **后端级互斥调度（`Pallas Mosaic GPU (sm_90+) -> CuTe DSL -> Pure JAX`）与 Pallas 算子补齐**：Pallas Mosaic GPU（`splatax.pallas`）与 CuTe DSL（`splatax.kernels`）均成为覆盖全部算子的独立 GPU 后端。在 `SPLATAX_BACKEND=auto` 下按 GPU 架构互斥选择其一，两者之间不进行逐算子回退：Hopper/Blackwell GPU（`compute_capability >= 9.0`）统一使用 Pallas Mosaic GPU，Hopper 之前的 NVIDIA GPU（`sm_8x`）统一使用 CuTe DSL，CPU 或 `float64` 使用 Pure JAX（`splatax._impl`）。补齐全部原生 Pallas Mosaic GPU 核函数，包括 `pallas/sh.py`（FP16/BF16 系数、卷帘快门 `viewmats_rs`、packed/广播 SH）、`pallas/projection.py`（两遍 `packed=True` 3DGS 与 2DGS 投影及解析 VJP）、`pallas/rasterize*.py`（3DGS/2DGS/Eval3D 支持 `1 <= tile_size <= 16` 与 `cdim <= 64`）、`pallas/projection_ut.py`（全相机/畸变/LiDAR/卷帘快门 UT 投影）、`pallas/lidar.py`（`isect_tiles_lidar_pallas` 与 `rasterize_eval3d_lidar_pallas` 前后向）、`pallas/sparse.py`（全部 10 个稀疏瓦片、贡献高斯计数/ID、Top-K 与 `indices_in_range` 算子）以及 `pallas/inference_fused.py`（`infer_proj_sh_pallas`、`infer_rasterize_macro16_pallas`、`infer_rasterize_rgbt_f16_pallas`，接入 `gaussian_inference.py`）。同步更新 `_ops.py`、`rendering.py`、`losses.py`、`trainer.py`、回退测试与文档。

### 修复
- **`jax.jit` 下静默截断修复**：当被追踪的 `rasterization` / `rasterization_2dgs` 所需瓦片-高斯交集数超过静态 `max_isects` 容量时，原先会静默丢弃超出部分。现已在全部后端的密集与 LiDAR 瓦片路径上通过 `meta["isect_overflow"]`（bool）与 `meta["max_isects_required"]`（完整容纳输入所需的 `max_isects`）显式上报。
- **`Trainer` 交集缓冲扩容**：改为按未截断的实际需求扩容，不再受静态默认上限约束，同时覆盖小场景（`<= 8192` 高斯）、`adaptive_max_isects=False` 以及位姿/外观/深度训练步，并在检测到溢出时发出 `RuntimeWarning`。
- **`splatax-view`**：发生交集缓冲溢出时自动以更大容量重绘，不再丢弃高斯。
- **追踪模式下的 `packed=True`**：Pure JAX 与 Pallas 后端现与 CuTe 一致，抛出明确的 `ValueError`（提示在 `@jax.jit` 内传入 `packed=False`），而非 `ConcretizationTypeError`。
- **`Trainer(use_bucketing=True)` 设备端重复状态副本**：训练运行在容量分桶上，先前场景、优化器与策略持有的原始数组会与分桶并存并在 `sync_bucket()`、`evaluate()`、`save_checkpoint()`、`export()` 或参数读取后常驻设备显存。后续训练步现会自动释放冗余副本：在 RTX 5090 Mip-NeRF 360 `garden` 上（7,000 步同步一次），下一步显存占用在 `mcmc_1m` 上从 `1.44 GB` 降至 `0.76 GB`，在 `default` 上从 `5.47 GB` 降至 `3.16 GB`（峰值从 `7.44 GB` 降至 `6.32 GB`）。`get_value()`、索引、优化器状态与 `strategy_state` 读取语义不变；仅跳过同步的 `Variable.get_raw_value()` 在训练期间返回空数组。
- **CuTe AccuTile 瓦片相交越界访存修复**：计数核函数与发射核函数对椭圆弦长的乘加融合不同，导致跨越图像左/上边缘的高斯在瓦片边界 1 ULP 处可能相差 1 个瓦片，进而引发未写入槽位或越界覆盖（触发 `CUDA_ERROR_ILLEGAL_ADDRESS`）。现已对弦长与判别式显式采用舍入指令（`fma.rn` / `mul.rn`），确保两遍范围严格一致。
- **3DGS / MCMC 训练质量与 `gsplat 1.6.0` 对齐**：
  - `ColmapParser` 默认启用无损 `PIL.Image.BICUBIC` 降采样目录 `images_{factor}_png`（`prefer_png=True`），与 `gsplat 1.6.0` 保持一致；`examples/benchmarks/eval_m360.py` 新增 `--no-prefer-png` 参数用于复现旧 JPEG 评测。
  - Pallas / CuTe `selective_adam_trainer_tail` 与 JIT 回退 / eager `Trainer` 路径在 `opacity_reg > 0` 或 `scale_reg > 0` 时对全部 active 行更新 `opacities` / `scales`（保持 `shN`/`means`/`quats`/`sh0` 的可见性门控），修复不可见高斯及被 `antialiased` 预剔除的高斯长期得不到正则化衰减、进而导致 MCMC 重定位停滞的问题。
  - `TrainConfig` 默认开启 `adam_bias_correction=True`（以有效学习率缩放实现，无额外开销，且不改变 `mcmc_noise_scale`），消除训练初期的学习率过冲。

### 性能优化
- **主机端 Default 致密化**：主机端 refine（`refine_default_host_arrays`，`DefaultStrategy`）此前使用 `np.max(np.exp(scales), axis=-1)` 计算每个高斯的最大尺度，NumPy 在较短的末轴上归约约需每行 20 ns（4.6M 高斯时每次 refine 约 200 ms）；现改为按列折叠末轴，结果逐位一致。
- **`examples/benchmarks/eval_m360.py` 初始分桶策略**：MCMC 从低于 `cap_max` 一档的容量桶起步，3DGS 默认策略从 `2**20` 起步，跳过早期的分桶切换（每次切换都需重新编译核函数，约 2.5 s），且不改变最终分桶。
- **`Trainer(use_bucketing=True)` 满桶保持**：当高斯数恰好填满容量桶（如 MCMC 的 `cap_max` 等于某一桶容量 `2**20`，或 `bucket_min_size == cap_max`）时，训练器此前会丢弃常驻桶，每次 refine 均经由策略的主机路径；现只要启用分桶即保持常驻桶。1M 高斯的 MCMC refine 从 `174 ms` 降至 `32 ms`；在 RTX 5090 上的 Mip-NeRF 360 `garden` 场景中（`cap_max = 2**20`），30k 训练从 `116 s` 降至 `86 s`，峰值显存从 `1.79 GB` 降至 `1.36 GB`，质量指标不变。
- **`Trainer(use_bucketing=True)` 设备端致密化规划**：桶内 refine 此前需将均值、尺度、四元数、不透明度与致密化统计量拷回主机，并以 NumPy 完成规划。现 `DefaultStrategy` 的逐高斯决策、gather 索引与分裂子高斯均在设备端计算，主机仅回读每个高斯 1 字节（用于计数与场景钩子），分裂噪声仍取自与此前相同的 NumPy 随机流；`MCMCStrategy` 仍在主机端依据不透明度抽取重定位与增长样本（因此选中的高斯不变），尺度、不透明度与 gather 索引则在设备端更新。refine 单步耗时：5M 高斯（`default`）从 `342 ms` 降至 `43 ms`，1M 高斯（`mcmc`）从 `34 ms` 降至 `16 ms`。结合上述基准测试分桶策略，RTX 5090 上 Mip-NeRF 360 `garden` 场景的 `default` 训练在 7k 时从 `81 s` 降至 `60 s`、在 30k 时从 `334 s` 降至 `277 s`，`mcmc_1m` 从 `96 s` 降至 `82 s`，质量指标与峰值显存的变化均在运行间波动范围内。规划结果与主机规划在 float32 舍入范围内一致：与阈值相差不足 1 ULP 的值可能得到相反判定。`splatax.strategy.ops` 内部的 `plan_default_refine_host` 与 `plan_mcmc_refine_host` 由 `plan_default_refine_device` 与 `plan_mcmc_refine_device` 取代。
- **CuTe 3DGS 前向光栅化器逐 warp 裁剪**：在训练路径（AoS 暂存，`tile_size=16`）上，每个 warp 负责着色瓦片内 `8×4` 的像素块。现每个 warp 先以高斯 alpha 可达混合阈值区域的包围盒测试全部已暂存的高斯，仅让通过测试的高斯参与其像素的计算。该测试在 float32 下是保守的，因此图像逐位一致。前向核函数在 1M 与 5M 高斯下分别减少 38% 与 52% 的执行指令，耗时分别降低 23% 与 31%。在 RTX 5090 上的 Mip-NeRF 360 `garden` 场景中，30k 训练 `mcmc_1m` 从 `81.6 s` 降至 `79.5 s`，`default` 从 `276 s` 降至 `269 s`，质量指标与峰值显存的变化均在运行间波动范围内。
- **CuTe 训练步：SH 反向计算并入 Adam 核函数**：此前球谐函数的反向计算是独立的核函数，为求出经由视角方向传到均值的梯度，需要再次读取每个获得颜色梯度的高斯的全部 `shN` 系数，随后融合 Adam 核函数又为更新这些系数再读取一遍。现编译后的 `Trainer` 训练步中，Adam 核函数接收 `dL/dcolors` 并完成整个反向计算（clamp 掩码、`sh0` 与 `shN` 梯度、视角方向梯度），不再启动独立核函数。在同一保存的训练状态上，新旧代码单步结果之差不超过同一代码两次运行之差。单步耗时在 1M 高斯下降低 6.1%（`2.18 ms` → `2.05 ms`），在 5M 高斯下降低 5.4%（`8.35 ms` → `7.90 ms`）。在 RTX 5090 上的 Mip-NeRF 360 中，30k 训练在 `garden` 场景下 `mcmc_1m` 从 `79.9 s` 降至 `75.8 s`、`default` 从 `268.8 s` 降至 `254.5 s`，在 `bonsai` 场景下 `2dgs_noreg` 从 `138.0 s` 降至 `134.2 s`，质量指标与峰值显存的变化均在运行间波动范围内。
- **训练循环：训练图像提前一步上传**：XLA 仅在设备上已排队的工作完成后才启动主机到设备的拷贝。此前训练循环在使用某张训练图像的训练步之前才发起其拷贝，因此拷贝发生在两个训练步之间，期间 GPU 处于空闲（1297×840 图像约 60 µs）。新增的 `splatax.data.prefetch_to_device` 封装数据迭代器，提前一项发起每张图像的拷贝，使其与上一训练步重叠执行。`train()`、`examples/simple_trainer.py` 与 `examples/benchmarks/eval_m360.py` 均已采用，图像内容与顺序不变。在 RTX 5090 上的 Mip-NeRF 360 `garden` 场景中，`mcmc_1m` 的 30k 训练从 `76.0 s` 降至 `75.3 s`（交替各运行三次，启用该改动的每次运行均快于未启用的每次运行）；`default` 一次运行耗时 `253.7 s`，对照组为 `255.0 s` 与 `255.5 s`，处于运行间波动范围内。
- **Pallas Mosaic GPU 后端核函数优化**：将 SH 反向计算并入 `SelectiveAdam`（`splatax._ops.spherical_harmonics` 中的 `defer_bwd=True` 与 `splatax.training._step` 中的 `fuse_sh_bwd`）、SH 基函数计算与 `v4` 流式加载重叠、3DGS/2DGS/Eval3D 前向分块扩至 64（8-warp `cp.async` + per-warp 保守裁剪）、3DGS 反向 `8×8` 四象限裁剪与延迟累积（`84 -> 72` 寄存器）、2DGS 反向双缓冲 cofactor、Eval3D 四元数梯度外提、混合 warp 协作瓦片发射与 `uint16` 基数排序、`fused_loss` 峰值寄存器从 175 降至 128、3DGS 投影提前视锥/透明度裁剪与向量化写入。RTX 5090 单步中位耗时：1M MCMC `-18.5%`（`2.758 -> 2.248 ms`）、5.09M Default `-11.5%`（`8.489 -> 7.514 ms`）、2DGS `-18.3%`（`3.026 -> 2.472 ms`）、3DGUT `-14.8%`（`3.181 -> 2.710 ms`）。
- **CuTe DSL 光栅化、可见压缩深度基数排序、SH、投影与 SelectiveAdam 优化**：3DGS 反向升级为 4-warp `8×8` 四象限布局（`78 -> 60` 寄存器，`-28.8%`）、前向扩至 `fwd_batch=64`、`>= 3M` 场景启用可见 `v4` 压缩与单二进制复用 8-bit 深度基数排序（5M 下 `409.4 -> 153.7 µs`，`-62.5%`）、`sort_pairs_by_tile` 复用编译产物（`505 -> 220 ms`）、零 SMEM 混合 AccuTile 发射、单 barrier 合并 SH 前向（`-14.2%`）及双缓冲 2DGS/Eval3D 反向。RTX 5090 单步中位耗时：1M MCMC `-14.4%`（`2.490 -> 2.131 ms`）、5.09M Default `-17.5%`（`8.591 -> 7.088 ms`）、2DGS `-5.2%`（`2.369 -> 2.245 ms`）、3DGUT `-5.1%`（`2.865 -> 2.718 ms`）；Mip-NeRF 360 `default/bicycle` 7k 训练从 `46.7 s` 降至 `40.3 s`。
- **全设备端 Default & MCMC 致密化 + Pallas 大规模压缩深度排序**：
  - **`DefaultStrategy` 致密化（4.5M 高斯 `182.1 -> 6.24 ms`，加速 `29.2×`）**：融合计数输出（仅 12 B D2H）、`_quat_rotate_vec` 直接四元数旋转、零分配逐元素 Threefry-2x32-16 计数器噪声（分桶/非分桶逐位一致）、空闲 refine 短路与 donated 就地不透明度重置、共享零填充 gather JIT、单组件 `component_index` 延迟同步，以及活跃致密化阶段分桶缩容滞回。
  - **`MCMCStrategy` 致密化（3M 高斯 `41.6 -> 1.08 ms`，加速 `38.5×`）**：以两级分层 float32 GPU 多项式采样器 `_gpu_multinomial_sample_2level` 替代主机 float64 `rng.choice`（分桶/非分桶逐位一致）、设备端 O(n) `cum_binoms` 重定位，并在 `cap == next_cap` 时使用解耦的 donated 就地稀疏写入（`_MCMC_MIN_K=65536`）避免整桶 3.3 GB 复制。
  - **Pallas `isect_tiles` 大规模压缩与共享 pass 基数排序**：统一动态 `shift_arr` 基数排序（1M 编译 `370 -> 269 ms`），并在 `>= 3M` 场景启用确定性两遍可见压缩、动态深度排序与活跃前缀和发射（5.24M 下 `0.852 -> 0.614 ms`，`-28%`）。
  - **RTX 5090 端到端基准测试（`SPLATAX_BACKEND=auto` 优先使用 Pallas，对照 `6805475` 的 CuTe）**：`default/bicycle` 7k `43.4 -> 35.0 s`（`-19.4%`，`3.20 -> 3.07 GB`，`23.65 dB`），30k `206.9 -> 201.9 s`（`4.89 -> 4.81 GB`，`25.21 dB`）；`mcmc_1m/garden` 30k `67.0 -> 66.5 s`（`1.21 -> 1.15 GB`，`26.87 dB`）；`mcmc_3m/bicycle` 30k `139.7 -> 137.1 s`（`25.16 dB`）。
- **Pallas Mosaic GPU Hopper / Blackwell（`sm_90a` / `sm_120a`）硬件特性优化**：在 `pallas/_mgpu.py` 与光栅化、瓦片相交排序、球谐、融合损失、`SelectiveAdam` 及零解包压缩推理核函数中引入 32-bit 共享内存寻址、Blackwell 256-bit `v8` 向量化全局访存、向量化全局原子归约（`red.relaxed.gpu.global.add.v2/v4.f32`）、打包 `f32x2` 算术、`ex2.approx.f16x2`、TMA 1D 双缓冲加载与 `st.bulk` 共享内存清零、`elect.sync` 与 `redux.sync.max.s32` 等原语。在 RTX 5090 上的同场景微基准测试（300k @ 720p，`4.17M` 交集）下，相比 `21cc8b2`：`isect_tiles` 加速 **1.35×**（`0.265 -> 0.196 ms`）、`Rasterize C=3 fwd+bwd` 加速 **1.15×**（`0.455 -> 0.397 ms`）、`3DGS 300k` 稳态单步降至 **`1.499 ms`**（相对 `gsplat 1.6.0` 的 `5.328 ms` 加速 **3.55×**），`2DGS 100k` 稳态加速 **4.39×**，`3DGUT 100k` 稳态加速 **3.57×**。

### 文档
- **品牌视觉与 SVG Logo 重设计**：重绘 `assets/splatax-logo.svg`、`assets/splatax-logo-dark.svg` 与独立方形图标 `assets/splatax-mark.svg`，统一中英文 Sphinx Furo 主题配色与 `favicon`。
- **同一 RTX 5090 上的 70 组 Mip-NeRF 360 评测（对照 `gsplat 1.6.0` `512d366`）**：在相同的无损 `images_{f}_png`、`fused-ssim==1.0.0` 与 fused Adam 协议下，9 组有效配置（63 次运行）的纯训练总耗时为 **2.63 h，`gsplat 1.6.0` 为 6.52 h（加速 2.48×）**；6 组配置的 PSNR 高于 `gsplat 1.6.0`（最多高 **+0.12 dB**），全部 9 组的 SSIM 持平或更高；相对提交 `21cc8b2`，各配置 PSNR 提升 **+0.20 ~ +0.72 dB**（`mcmc_3m` 为 **29.97 dB / 0.895 SSIM**；`mcmc_antialiased` 提升 **+0.72 dB** 至 **29.51 dB**；`default` 30k 为 **29.20 dB**、`2m32s`（**2.63×**）、`3.00 GB`（**-35.0%**））；`2dgs_reg` 在全部 7 个场景上稳定收敛（**28.71 dB**，`3m12s`）。
- **默认中文 + 中英双语文档体系**：将 `docs/eval.md`、`CHANGELOG.md` 与默认 Sphinx 文档站点（`docs/source/`，发布至根路径 `/`）设为简体中文，同时提供完整英文版（`docs/eval_en.md`、`CHANGELOG_EN.md`、`docs/source_en/`，发布至 `/en/`）及侧边栏同页语言切换。
- 补充函数式 API 在 `jax.jit` 下的追踪约定（`packed=False`、静态 `max_isects`、溢出上报），并修正迁移指南中有关默认调用可在 `@jax.jit` 内运行的错误表述。
- **Mip-NeRF 360 评测与性能剖析表（`21cc8b2`，独立 Pallas Mosaic GPU 后端）**：在默认 `SPLATAX_BACKEND=auto`（RTX 5090 上即 Pallas Mosaic GPU 后端）下重新运行全部 70 组 Mip-NeRF 360 评测（总训练耗时 `2.83 h -> 2.77 h` / `9,983 s`），以及 Pallas / CuTe 双后端的算子、单步训练与压缩推理微基准测试。7 个场景均值：`default` 7k 从 `36.1 s` 降至 `30.9 s`（`-14.4%`，7 个场景均有加速，峰值显存 `2.34 GB`），30k 从 `143.8 s` 降至 `141.3 s`（`2m21s`，**28.96 dB PSNR / 0.870 SSIM**，峰值显存 `3.15 GB`，验证渲染 `1.98 ms/张`）；`absgrad` 达 **29.10 dB**（`2.15 min`），`absgrad & antialiased` 达 **29.14 dB**（`2.17 min`），`2dgs_noreg` 达 **28.80 dB**（`3m32s`），`2dgs_reg` 从 `237.4 s` 降至 `216.2 s`（`-8.9%`）。
- **Mip-NeRF 360 评测表（`6805475`）**：在 CuTe DSL 核函数与编译耗时优化之后，于 RTX 5090 上重新运行全部 70 组评测并重新生成评测表。全部 8 组 3DGS 配置的 30k 平均训练耗时降低 12.8%–14.1%（`default` `166.3 s -> 143.8 s` / `2m24s`，7k `37.6 s -> 36.1 s`）；`default` 30k 达到 **28.96 dB PSNR / 0.871 SSIM**，峰值显存 **3.09 GB**，验证渲染 `1.95 ms/张`。
- **Mip-NeRF 360 评测表（`e09678b`）**：在提交 `e09678b` 上重新运行 70 组评测，并更新 `docs/eval.md` 与两份 README 中仍为 v0.1.0 数值的 `splatax` 行。7 个场景均值下，各配置 30k 训练耗时均降低 21%–29%（3DGS 默认配置 `232 s -> 166 s`，7k `69 s -> 38 s`；`mcmc (1 mill)` `129 s -> 93 s`；2DGS 无正则化 `266 s -> 201 s`），峰值显存降低 2%–10%。

## [0.1.0] - 2026-12-02

`splatax` 首个公开发布版本，面向 JAX、Flax NNX、NVIDIA CUTLASS CuTe DSL（CUDA 13）与 Pallas Mosaic GPU 构建。

### 核心渲染与多模态支持
- **3DGS**：密集与稀疏活跃瓦片光栅化、两遍 `packed=True` 投影、高斯 ID / 像素贡献计数 / Top-K 贡献者 / `rasterize_to_indices_in_range` 查询，以及 `distributed=True` 多卡/多进程分布式渲染。
- **2DGS**：`rasterization_2dgs`，支持表面法线、中值深度、畸变损失与 `packed=True` 投影。
- **3DGUT / Eval3D**：全相机无迹变换（UT）投影与 Eval3D 光栅化，支持针孔、OpenCV 径向/切向/薄棱镜畸变、正交、鱼眼、F-Theta、外部风挡畸变、卷帘快门、逐射线与相机解析反向梯度及 `tile_size=8` 单 warp AoS 光栅化。
- **旋转激光雷达（Spinning LiDAR）**：原生 `camera_model="lidar"` 卷帘快门瓦片相交（`isect_tiles_lidar`）、Eval3D LiDAR 光栅化（`rasterize_eval3d_lidar`）、`RGB-Ed` / 命中距离模式与 `lidar_distance_loss`。
- **动态 4DGS（G-SHARP）**：在 `splatax.contrib.dynamic` 提供 `HexPlaneField`、`DeformNetwork`、`DeformationTable` 与 `DynamicStrategy`。
- **零解包压缩推理（HiGS 风格）**：`GaussianInferenceScene`（原生 FP16 / `32b` / `16b` YCoCg SH3 码流缓存）与 `GaussianInferenceRenderer`（后端/精度感知 LRU JIT 缓存、`tile_size=8` 两级 `16×16` → `4×(8×8)` 子瓦片裁剪、FP16 RGBT 输出）。

### 三层执行后端（`CuTe DSL → Pallas Mosaic GPU → Pure JAX`）
- **CuTe DSL（`splatax.kernels`）**：第一优先级 CUDA 13 GPU 后端，包含 AoS 打包、双缓冲 `cp.async` 预取、`2×2` quad 多像素光栅化与 `half2` warp 归约、32 行合并访存分阶 SH（0–4 阶，FP16/BF16）、AccuTile 保守椭圆裁剪、128-bit 向量化基数排序、80 寄存器流式融合 L1+SSIM 及 6 张量融合 `SelectiveAdam`。
- **JAX 变换集成**：在 `cutlass_call_inner_p` 上注册 `vmap` 与 `shard_map(check_vma=True)` 规则，并在 `splatax.distributed` 提供可微变长 `all_to_all_tensor_list` 与多进程 `cli` 启动器。
- **Pallas Mosaic GPU（`splatax.pallas`）**：第二优先级 GPU 回退后端，提供完整的前向与解析反向核函数。
- **Pure JAX（`splatax._impl`）**：可移植的参考实现，支持 CPU 与 `float64`。

### 训练、数据加载、评估指标与检查点
- **Flax NNX `Trainer` 与 `splatax-train` CLI**：零拷贝 `donate_argnums` 更新、有界 LRU JIT 缓存、异步 `grain` 预取与非阻塞日志、`means_lr` 指数衰减、SE(3) `CameraOptModule`、`BilateralGrid` 与 `PPISP` 外观补偿、稀疏深度监督、验证集评估，以及基于 `orbax-checkpoint` 的检查点保存与恢复。
- **训练显存与致密化优化**：
  - 高斯数超过 64k 后按四分之一倍频程增长的 `BucketedSplats` 容量分桶，`DefaultStrategy` 与 `MCMCStrategy` 均在桶内以单遍 GPU gather 完成致密化（refine 期间无 XLA 重编译，峰值显存不翻倍）。
  - 自适应 `max_isects` 交集缓冲，取代按最坏情况静态预分配。
  - 主机端 O(N log N) `scipy.spatial.cKDTree` `knn_scale_init`，消除初始化阶段数 GB 的 GPU 显存峰值。
  - 2DGS 训练默认配置（`near_plane=0.2`、`far_plane=200.0`、延后启用的 `normal_start_iter` / `dist_start_iter`、对 alpha 权重分离梯度）。
- **数据集加载器（`splatax.io_manager`）**：全模型 COLMAP `.txt`/`.bin` 解析器（支持 `SIMPLE_PINHOLE`、`PINHOLE`、`SIMPLE_RADIAL`、`RADIAL`、`OPENCV`、`OPENCV_FISHEYE`、`FULL_OPENCV`），提供纯 NumPy 去畸变、场景归一化、train/val 划分与稀疏深度图；`EndoNeRFParser` / `EndoNeRFDataset`；以及 NVIDIA NCore v4 加载器（`NCoreParser`、`NCoreDataset`、`load_ncore_lidar_gt`）。
- **评估指标（`splatax.metrics`）**：纯 JAX 实现的 `psnr`、`ssim`、`compute_image_metrics` 与 `LPIPS`（支持 Zhang 等人提出的标准 5 级 AlexNet / VGG16 预训练权重；离线使用 Gabor 模式时给出明确的回退提示）。
- **导出、压缩与工具链**：PLY 导出与读取（经 `load_ply_to_splats` 解码未压缩与压缩 PLY）、SPLAT 导出、内存占用受限的 `PngCompression`、Viser 交互查看器（`splatax-view`）、`splatax-profile` 及可复现基准测试脚本（`examples/benchmarks/`）。
- **Mip-NeRF 360 端到端评测（`docs/eval.md`、`examples/benchmarks/eval_m360.py`）**：完整的 70 组评测套件（3DGS 默认配置 7k / 30k、8 组特性消融，以及 2DGS 无正则化与法线 / 畸变正则化，覆盖全部 7 个场景），提供分场景明细与相互隔离的训练 / 评估脚本。

### 打包与 CI
- Linux 默认 CUDA 13 + CuTe DSL 依赖栈（`uv sync` / `pip install splatax`），非 Linux 自动切换 CPU `jax`，可选 `[ncore]` 扩展。
- `import splatax` 不触发 XLA 初始化，可与 `jax.distributed.initialize()` 配合使用。
- GitHub Actions CI（Ruff 检查、`uv lock --check`、CPU 测试子集、wheel/sdist 构建）与 OIDC Trusted Publishing 发布流程。
