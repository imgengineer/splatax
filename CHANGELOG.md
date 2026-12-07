**简体中文** | [English](CHANGELOG_EN.md)

# 更新日志

本文档记录 `splatax` 的所有重要变更。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [0.1.1] - 2026-12-06

### 变更
- **后端级独立互斥调度（`Pallas Mosaic GPU (sm_90+) -> CuTe DSL -> Pure JAX`）与 Pallas 全算子补齐**：Pallas Mosaic GPU（`splatax.pallas`）与 CuTe DSL（`splatax.kernels`）各自成为 100% 完整的独立 GPU 后端。在 `SPLATAX_BACKEND=auto` 下按 GPU 架构严格互斥选择（不跨 GPU 后端逐算子回退）：Hopper/Blackwell GPU（`compute_capability >= 9.0`）全程使用 Pallas Mosaic GPU，前 Hopper NVIDIA GPU（`sm_8x`）全程使用 CuTe DSL，CPU 或 `float64` 使用 Pure JAX（`splatax._impl`）。补齐了全部原生 Pallas Mosaic GPU 核函数，包括 `pallas/sh.py`（FP16/BF16 系数、卷帘快门 `viewmats_rs`、packed/广播 SH）、`pallas/projection.py`（两遍 `packed=True` 3DGS 与 2DGS 投影及解析 VJP）、`pallas/rasterize*.py`（3DGS/2DGS/Eval3D 支持 `1 <= tile_size <= 16` 与 `cdim <= 64`）、`pallas/projection_ut.py`（全相机/畸变/LiDAR/卷帘快门 UT 投影）、`pallas/lidar.py`（`isect_tiles_lidar_pallas` 与 `rasterize_eval3d_lidar_pallas` 前后向）、`pallas/sparse.py`（全部 10 个稀疏瓦片、贡献高斯计数/ID、Top-K 与 `indices_in_range` 算子）以及 `pallas/inference_fused.py`（`infer_proj_sh_pallas`、`infer_rasterize_macro16_pallas`、`infer_rasterize_rgbt_f16_pallas`，接入 `gaussian_inference.py`）。同步更新 `_ops.py`、`rendering.py`、`losses.py`、`trainer.py`、回退测试与文档。

### 修复
- **`jax.jit` 下静默截断修复**：当被追踪的 `rasterization` / `rasterization_2dgs` 所需瓦片-高斯交集数超过静态 `max_isects` 容量时，原先会静默丢弃超出部分。现已在全部后端的密集与 LiDAR 瓦片路径上通过 `meta["isect_overflow"]`（bool）与 `meta["max_isects_required"]`（完整容纳输入所需的 `max_isects`）显式上报。
- **`Trainer` 交集缓冲扩容**：改为按未截断的实际需求扩容，不再受静态默认上限约束，同时覆盖小场景（`<= 8192` 高斯）、`adaptive_max_isects=False` 以及位姿/外观/深度训练步，并在检测到溢出时发出 `RuntimeWarning`。
- **`splatax-view`**：发生交集缓冲溢出时自动以更大容量重绘，不再丢弃高斯。
- **追踪模式下的 `packed=True`**：Pure JAX 与 Pallas 后端现在与 CuTe 一致，直接抛出明确的 `ValueError`（提示在 `@jax.jit` 内传入 `packed=False`），而非 `ConcretizationTypeError`。
- **`Trainer(use_bucketing=True)` 设备端重复状态副本**：训练运行在容量分桶上，先前场景、优化器与策略持有的原始数组会与分桶并存并在 `sync_bucket()`、`evaluate()`、`save_checkpoint()`、`export()` 或参数读取后常驻设备显存。后续训练步现会自动释放冗余副本：在 RTX 5090 Mip-NeRF 360 `garden` 上（7,000 步同步一次），下一步显存占用在 `mcmc_1m` 上从 `1.44 GB` 降至 `0.76 GB`，在 `default` 上从 `5.47 GB` 降至 `3.16 GB`（峰值从 `7.44 GB` 降至 `6.32 GB`）。`get_value()`、索引、优化器状态与 `strategy_state` 读取语义不变；仅跳过同步的 `Variable.get_raw_value()` 在训练期间返回空数组。
- **CuTe AccuTile 瓦片相交越界访存修复**：计数核函数与发射核函数对椭圆弦长的乘加融合不同，导致跨越图像左/上边缘的高斯在瓦片边界 1 ULP 处可能相差 1 个瓦片，进而引发未写入槽位或越界覆盖（触发 `CUDA_ERROR_ILLEGAL_ADDRESS`）。现已对弦长与判别式显式采用舍入指令（`fma.rn` / `mul.rn`），确保两遍范围严格一致。
- **3DGS / MCMC 训练质量与 `gsplat 1.6.0` 对齐**：
  - `ColmapParser` 默认启用无损 `PIL.Image.BICUBIC` 降采样目录 `images_{factor}_png`（`prefer_png=True`），与上游 `gsplat 1.6.0` 保持一致；`examples/benchmarks/eval_m360.py` 新增 `--no-prefer-png` 参数用于复现旧 JPEG 评测。
  - Pallas / CuTe `selective_adam_trainer_tail` 与 JIT 回退 / eager `Trainer` 路径在 `opacity_reg > 0` 或 `scale_reg > 0` 时对全部 active 行更新 `opacities` / `scales`（保持 `shN`/`means`/`quats`/`sh0` 的可见性门控），修复不可见高斯及 `antialiased` 预剔除高斯长期漏掉正则衰减导致的 MCMC relocation 停滞。
  - `TrainConfig` 默认开启 `adam_bias_correction=True`（零额外开销的有效学习率标量，不改动 `mcmc_noise_scale`），消除早期训练步学习率过冲。

### 性能优化
- **主机端 Default 致密化**：`refine_default_host_arrays` 将 `np.max(np.exp(scales), axis=-1)` 改为按列逐位等价折叠（4.6M 高斯下单次约 200 ms 开销大幅下降）。
- **`examples/benchmarks/eval_m360.py` 初始分桶策略**：MCMC 从低于 `cap_max` 一档的容量桶起步，3DGS 默认策略从 `2**20` 起步，跳过早期分桶重编译且不改变最终分桶。
- **`Trainer(use_bucketing=True)` 满桶保持**：当高斯数恰好填满容量桶（如 MCMC `cap_max = 2**20`）时保持常驻桶而不再退回主机路径，1M 高斯 MCMC refine 从 `174 ms` 降至 `32 ms`（`garden` 30k `116 s -> 86 s`，峰值显存 `1.79 -> 1.36 GB`）。
- **设备端致密化规划**：`plan_default_refine_device` 与 `plan_mcmc_refine_device` 替代主机 NumPy 规划，5M 默认策略 refine 从 `342 ms` 降至 `43 ms`，1M MCMC 从 `34 ms` 降至 `16 ms`。
- **CuTe 3DGS 前向 per-warp 裁剪**：在 `tile_size=16` AoS 路径上对每个 warp 的 `8×4` 像素块执行 float32 严格保守裁剪，图像逐位一致，前向指令数减少 38%–52%、耗时降低 23%–31%。
- **SH 反向融合进 Adam 核函数**：编译态 `Trainer` 中 `SelectiveAdam` 直接接收 `dL/dcolors` 完成 clamp 掩码、`sh0`/`shN` 梯度与视角方向梯度，省去独立 SH 反向核函数启动与一次全量 `shN` 读取（1M 单步 `-6.1%`，5M `-5.4%`）。
- **训练图像提前一步 H2D 预取**：新增 `splatax.data.prefetch_to_device`，将训练图像拷贝与上一步 GPU 计算重叠，消除步间空闲拷贝开销。
- **Pallas Mosaic GPU 全量核函数优化**：将 SH 反向融合进 `SelectiveAdam`（`defer_bwd=True`）、SH 基函数计算与 `v4` 流式加载重叠、3DGS/2DGS/Eval3D 前向分块扩至 64（8-warp `cp.async` + per-warp 保守裁剪）、3DGS 反向 `8×8` 四象限裁剪与延迟累积（`84 -> 72` 寄存器）、2DGS 反向双缓冲 cofactor、Eval3D 四元数梯度外提、混合 warp 协作瓦片发射与 `uint16` 基数排序、`fused_loss` 峰值寄存器降至 128、3DGS 投影提前视锥/透明度裁剪与向量化写入。RTX 5090 单步中位耗时：1M MCMC `-18.5%`（`2.758 -> 2.248 ms`）、5.09M Default `-11.5%`（`8.489 -> 7.514 ms`）、2DGS `-18.3%`（`3.026 -> 2.472 ms`）、3DGUT `-14.8%`（`3.181 -> 2.710 ms`）。
- **CuTe DSL 光栅化、可见压缩深度基数排序、SH、投影与 SelectiveAdam 优化**：3DGS 反向升级为 4-warp `8×8` 四象限布局（`78 -> 60` 寄存器，`-28.8%`）、前向扩至 `fwd_batch=64`、`>= 3M` 场景启用可见 `v4` 压缩与单二进制复用 8-bit 深度基数排序（5M 下 `409.4 -> 153.7 µs`，`-62.5%`）、`sort_pairs_by_tile` 复用编译产物（`505 -> 220 ms`）、零 SMEM 混合 AccuTile 发射、单 barrier 合并 SH 前向（`-14.2%`）及双缓冲 2DGS/Eval3D 反向。RTX 5090 单步中位耗时：1M MCMC `-14.4%`（`2.490 -> 2.131 ms`）、5.09M Default `-17.5%`（`8.591 -> 7.088 ms`）、2DGS `-5.2%`、3DGUT `-5.1%`。
- **全设备端 Default & MCMC 致密化 + Pallas 大规模压缩深度排序**：
  - **`DefaultStrategy` 致密化（4.5M 高斯 `182.1 -> 6.24 ms`，快 `29.2×`）**：融合计数输出（仅 12 B D2H）、`_quat_rotate_vec` 直接四元数旋转、零分配逐元素 Threefry-2x32-16 计数器噪声（分桶/非分桶逐位一致）、空闲 refine 短路与 donated 就地不透明度重置、共享零填充 gather JIT、单组件 `component_index` 延迟同步，以及活跃致密化阶段分桶缩容滞回。
  - **`MCMCStrategy` 致密化（3M 高斯 `41.6 -> 1.08 ms`，快 `38.5×`）**：以两级分层 float32 GPU 多项式采样器 `_gpu_multinomial_sample_2level` 替代主机 float64 `rng.choice`（分桶/非分桶逐位一致）、设备端 O(n) `cum_binoms` 重定位，并在 `cap == next_cap` 时使用解耦的 donated 就地稀疏写入（`_MCMC_MIN_K=65536`）避免整桶 3.3 GB 复制。
  - **Pallas `isect_tiles` 大规模压缩与共享 pass 基数排序**：统一动态 `shift_arr` 基数排序（1M 编译 `370 -> 269 ms`），并在 `>= 3M` 场景启用确定性两遍可见压缩、动态深度排序与活跃前缀和发射（5.24M 下 `0.852 -> 0.614 ms`，`-28%`）。
- **Pallas Mosaic GPU Hopper / Blackwell（`sm_90a` / `sm_120a`）硬件特性优化**：在 `pallas/_mgpu.py` 与光栅化、瓦片相交排序、球谐、融合损失、`SelectiveAdam` 及零解包压缩推理核函数中引入 32-bit 共享内存寻址、Blackwell 256-bit `v8` 向量化全局访存、向量化全局原子归约（`red.relaxed.gpu.global.add.v2/v4.f32`）、打包 `f32x2` 算术、`ex2.approx.f16x2`、TMA 1D 双缓冲加载与 `st.bulk` 共享内存清零、`elect.sync` 与 `redux.sync.max.s32` 等原语。在 RTX 5090 同场景微基准（300k @ 720p，`4.17M` 交集）下，相比 `21cc8b2`：`isect_tiles` 提速 **1.35×**（`0.265 -> 0.196 ms`）、`Rasterize C=3 fwd+bwd` 提速 **1.15×**（`0.455 -> 0.397 ms`）、`3DGS 300k` 稳态单步降至 **`1.499 ms`**（对比 `gsplat 1.6.0` `5.328 ms` 快 **3.55×**），`2DGS 100k` 稳态快 **4.39×**，`3DGUT 100k` 稳态快 **3.57×**。

### 文档
- **品牌视觉与 SVG Logo 重设计**：重绘 `assets/splatax-logo.svg`、`assets/splatax-logo-dark.svg` 与独立方形图标 `assets/splatax-mark.svg`，统一中英文 Sphinx Furo 主题配色与 `favicon`。
- **同机 RTX 5090 70 组 Mip-NeRF 360 评测验证（对比 `gsplat 1.6.0` `512d366`）**：在相同无损 `images_{f}_png`、`fused-ssim==1.0.0` 与 fused Adam 协议下，9 组有效配置（63 次运行）总纯训练耗时 **2.63 h vs 6.52 h（2.48× 加速）**；6 组 PSNR 反超 `gsplat 1.6.0`（最高 **+0.12 dB**），全部 9 组 SSIM 持平或领先，相对 `21cc8b2` 全线提升 **+0.20 ~ +0.72 dB**（`mcmc_3m` **29.97 dB / 0.895 SSIM**，`mcmc_antialiased` **+0.72 dB → 29.51 dB**，`default` 30k **29.20 dB**、`2m32s` / **2.63×**、`3.00 GB` / **-35.0%**）；`2dgs_reg` 7 场景全部稳定收敛（**28.71 dB**，`3m12s`）。
- **默认中文 + 中英双语文档体系**：将 `docs/eval.md`、`CHANGELOG.md` 与默认 Sphinx 文档站点（`docs/source/`，发布至根路径 `/`）设为简体中文，同时提供完整英文版（`docs/eval_en.md`、`CHANGELOG_EN.md`、`docs/source_en/`，发布至 `/en/`）及侧边栏同页语言切换。
- 补充了函数式 API 的 `jax.jit` 追踪契约（`packed=False`、静态 `max_isects`、溢出上报）并修正迁移指南。
- **Mip-NeRF 360 评测与性能剖析表（`21cc8b2`，独立 Pallas Mosaic GPU）**：在默认 `SPLATAX_BACKEND=auto`（RTX 5090 纯 Pallas Mosaic GPU）下重跑全部 70 组 Mip-NeRF 360 评测（总训练耗时 `2.83 h -> 2.77 h` / `9,983 s`）与 Pallas / CuTe 双后端算子、单步训练及压缩推理微基准。7 场景均值：`default` 7k 从 `36.1 s` 降至 `30.9 s`（`-14.4%`，7 场景全部更快，`2.34 GB`），30k 降至 `141.3 s`（`2m21s`，**28.96 dB PSNR / 0.870 SSIM**，`3.15 GB`，验证渲染 `1.98 ms/张`）；`absgrad` 达 **29.10 dB**（`2.15 min`），`absgrad & antialiased` 达 **29.14 dB**（`2.17 min`），`2dgs_noreg` 达 **28.80 dB**（`3m32s`），`2dgs_reg` 从 `237.4 s` 降至 `216.2 s`（`-8.9%`）。
- **历史评测记录（`6805475` / `e09678b`）**：记录了 CuTe DSL 与分桶优化阶段在 RTX 5090 上的 70 组 Mip-NeRF 360 迭代结果（3DGS default 30k：`232 s -> 166.3 s -> 143.8 s -> 141.3 s`）。

## [0.1.0] - 2026-12-02

`splatax` 首个公开发布版本，面向 JAX、Flax NNX、NVIDIA CUTLASS CuTe DSL（CUDA 13）与 Pallas Mosaic GPU 构建。

### 核心渲染与多模态支持
- **3DGS**：密集与稀疏活跃瓦片光栅化、两遍 `packed=True` 投影、高斯 ID / 像素贡献计数 / Top-K 贡献者 / `rasterize_to_indices_in_range` 查询，以及 `distributed=True` 多卡/多进程分布式渲染。
- **2DGS**：`rasterization_2dgs`，支持表面法线、中值深度、畸变损失与 `packed=True` 投影。
- **3DGUT / Eval3D**：全相机无迹变换（UT）投影与 Eval3D 光栅化，支持针孔、OpenCV 径向/切向/薄棱镜畸变、正交、鱼眼、F-Theta、外部风挡畸变、卷帘快门、逐射线与相机解析反向梯度及 `tile_size=8` 单 warp AoS 光栅化。
- **旋转激光雷达（Spinning LiDAR）**：原生 `camera_model="lidar"` 卷帘快门瓦片相交（`isect_tiles_lidar`）、Eval3D LiDAR 光栅化（`rasterize_eval3d_lidar`）、`RGB-Ed` / 命中距离模式与 `lidar_distance_loss`。
- **动态 4DGS（G-SHARP）**：在 `splatax.contrib.dynamic` 提供 `HexPlaneField`、`DeformNetwork`、`DeformationTable` 与 `DynamicStrategy`。
- **零解包压缩推理（HiGS 风格）**：`GaussianInferenceScene`（原生 FP16 / `32b` / `16b` YCoCg SH3 码流缓存）与 `GaussianInferenceRenderer`（后端/精度感知 LRU JIT 缓存、`tile_size=8` 两级 `16×16` → `4×(8×8)` 子瓦片裁剪、FP16 RGBT 输出）。

### 三层执行后端栈（v0.1.0）
- **CuTe DSL（`splatax.kernels`）**：CUDA 13 GPU 核函数，包含 AoS 打包、双缓冲 `cp.async` 预取、`2×2` quad 多像素光栅化与 `half2` warp 归约、32 行合并访存分阶 SH（0–4 阶，FP16/BF16）、AccuTile 保守椭圆裁剪、128-bit 向量化基数排序、80 寄存器流式融合 L1+SSIM 及 6 张量融合 `SelectiveAdam`。
- **JAX 变换集成**：在 `cutlass_call_inner_p` 上注册 `vmap` 与 `shard_map(check_vma=True)` 规则，并在 `splatax.distributed` 提供可微变长 `all_to_all_tensor_list` 与多进程 `cli` 启动器。
- **Pallas Mosaic GPU（`splatax.pallas`）**：完整前向与解析反向 GPU 核函数。
- **Pure JAX（`splatax._impl`）**：便携参考实现，支持 CPU 与 `float64`。

### 训练、数据加载、指标与断点
- **Flax NNX `Trainer` 与 `splatax-train` CLI**：零拷贝 `donate_argnums` 更新、有界 LRU JIT 缓存、异步 `grain` 预取与非阻塞日志、`means_lr` 指数衰减、SE(3) `CameraOptModule`、`BilateralGrid` 与 `PPISP` 外观补偿、稀疏深度监督、验证评估及 `orbax-checkpoint` 断点续训。
- **显存与致密化优化**：64k 以上启用四分频 `BucketedSplats` 容量分桶与桶内单遍 GPU gather 致密化、自适应 `max_isects` 交集缓冲、主机端 O(N log N) `cKDTree` 尺度初始化与 2DGS 训练默认配置。
- **数据集加载器（`splatax.io_manager`）**：全模型 COLMAP `.txt`/`.bin` 解析器与去畸变/归一化、`EndoNeRFParser`/`EndoNeRFDataset` 及 NVIDIA NCore v4 加载器。
- **评估指标（`splatax.metrics`）**：纯 JAX `psnr`、`ssim`、`compute_image_metrics` 及支持预训练 AlexNet/VGG16 权重的 `LPIPS`。
- **导出、压缩与工具链**：PLY / SPLAT 导出与读取、`PngCompression`、Viser 交互查看器（`splatax-view`）、`splatax-profile` 及可复现基准套件（`examples/benchmarks/`）。

### 打包与 CI
- Linux 默认 CUDA 13 + CuTe DSL 依赖栈（`uv sync` / `pip install splatax`），非 Linux 自动切换 CPU `jax`，可选 `[ncore]` 扩展。
- 零 XLA 初始化的 `import splatax`，兼容 `jax.distributed.initialize()`。
- GitHub Actions CI（Ruff 检查、`uv lock --check`、CPU 测试子集、wheel/sdist 构建）与 OIDC Trusted Publishing 发布流程。
