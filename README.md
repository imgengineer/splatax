<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/splatax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/splatax-logo.svg">
  <img alt="splatax" src="assets/splatax-logo.svg" width="380">
</picture>

**基于 JAX、Flax NNX、Pallas Mosaic GPU 与 NVIDIA CUTLASS CuTe DSL 的开源可微高斯泼溅库。**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX 0.12.2" src="https://img.shields.io/badge/JAX-0.12.2-334155?style=flat-square&labelColor=0F172A">
  <img alt="CuTe DSL 4.9+" src="https://img.shields.io/badge/CuTe%20DSL-4.9%2B%20(CUDA%2013)-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <a href="https://github.com/imgengineer/splatax/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/imgengineer/splatax/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/imgengineer/splatax/actions/workflows/docs.yml"><img alt="Docs" src="https://github.com/imgengineer/splatax/actions/workflows/docs.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A"></a>
</p>

**简体中文** | [English](README_EN.md) | [在线文档](https://imgengineer.github.io/splatax/) | [Mip-NeRF 360 评测](docs/eval.md) | [更新日志](CHANGELOG.md) | [贡献指南](CONTRIBUTING.md) | [Issues](https://github.com/imgengineer/splatax/issues)

</div>

---

`splatax` 是面向 JAX 生态的高性能可微高斯泼溅（Gaussian Splatting）库，实现了 SIGGRAPH 2023 论文 [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) 提出的方法及其后续扩展：**3DGS**、**2DGS**、可用于畸变与卷帘快门相机的 **3DGUT**、**动态 4DGS** 与 **旋转式激光雷达（Spinning LiDAR）**。高斯与相机是不可变的 pytree，渲染是纯函数，训练步把一个状态变成下一个状态，因此 `jax.jit`、`jax.grad` 与 Optax 的用法和其他 JAX 程序完全相同。全部算子由三个相互独立的后端实现：**Pallas Mosaic GPU**、**CuTe DSL** 与 **Pure JAX**。

`splatax` 最初移植自 [gsplat](https://github.com/nerfstudio-project/gsplat)。从 `v0.2.0` 起，API 改为遵循 JAX 与 Flax 的惯例，旧名称已删除，替代写法见[从 splatax v0.1 迁移](https://imgengineer.github.io/splatax/migration/migration_v02.html)；仍需要旧名称的程序可以继续使用 `v0.1.11`。

## 更新动态

### v0.2.3

- **渲染更快**：使用 Pallas 后端时，`render` 在图像算完之前就知道预留的显存是否够用，不再等待并拷贝这一标志。Mip-NeRF 360 七个场景的验证图像平均每张由 0.82 ms 降为 0.66 ms，2DGS 由 0.71 ms 降为 0.57 ms。连续渲染多个视角时，GPU 还在渲染这一个，下一个就可以开始。测量耗时要用 `jax.block_until_ready`。
- **JAX 0.12.2**：依赖改为 `jax[cuda13]>=0.12.2,<0.12.3`。flax 暂时安装主分支的一个固定提交，安装时需要 `git`。

其余与 `v0.2.2` 相同。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.2.2

- **渲染更快**：在 GPU 上，不求梯度时，`render` 由一个核函数激活、投影并只为可见的高斯着色。Mip-NeRF 360 七个场景的验证图像平均每张由 0.95 ms 降为 0.82 ms，2DGS 由 0.91 ms 降为 0.71 ms，占用的显存也更少。训练中的评测与 `splatax-view` 同样变快。

其余与 `v0.2.1` 相同。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.2.1

- **修正一处内存越界**：在 GPU 上，用 `state.replace(step=...)` 反复执行同一步时，`train_step` 会写到数组之外，可能损坏数据或崩溃。正常训练不受影响。
- **训练步基准恢复可用**：`examples/benchmarks/bench_throughput.py` 因为上面的问题会崩溃。它现在计时连续十步，结果也包含每十步一次的高阶球谐更新。

其余与 `v0.2.0` 相同。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.2.0

- **升级时请注意**：API 改为遵循 JAX 与 Flax 的惯例，不再与 `gsplat` 相同，旧名称已全部删除，替代写法见[从 splatax v0.1 迁移](https://imgengineer.github.io/splatax/migration/migration_v02.html)。仍需要旧名称的程序可以继续使用 `v0.1.11`。PLY 文件、`splatax-train` 的检查点和选项仍然可用，只有 `--shN-moment-dtype` 改为 `--storage`。更新已有的安装时需要重新运行 `uv sync`。
- **pytree 与纯函数**：高斯、相机与训练状态都是不可变的 pytree，`render`、`create_state`、`train_step` 与 `evaluate` 接收旧的值，返回新的值。优化器是 Optax 变换，可学习的模块是 Flax NNX 模块，自己写的训练循环也可以用 `splatax.densify` 做致密化。
- **训练耗时减半，显存减少四成**：在 RTX 5090 上，编译缓存为空时，Mip-NeRF 360 七个场景的 30,000 步训练平均耗时由 76 秒降为 35 秒，峰值显存由 3.0 GB 降为 1.8 GB。PSNR、SSIM 与 LPIPS 的差别不超过用相同设置训练两次的差别。`--deterministic` 只让一步的核函数耗时增加 9% 至 13%。
- **`jax.jit` 之外的渲染快得多**：`render` 改为运行编译好的函数。Counter（120 万个高斯）的一个视角由 28 ms 降为 3 ms，连同梯度由 48 ms 降为 7 ms。
- **修正结果**：2DGS 不再漏掉个别几乎侧对相机的面元。`pose_opt` 训练 2DGS 时，相机梯度不再叠加在显存原有的内容上。3DGUT 深度图的梯度包含高斯的深度。

下方的 Mip-NeRF 360 评测表由训练方式相同的 `v0.2.1` 测得，其中的验证渲染耗时由 `v0.2.3` 测得，微基准沿用 `v0.1.8` 的结果。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.11

- **修正 2DGS 的渲染**：在 GPU 上，`v0.1.1` 至 `v0.1.10` 会把个别紧贴相机的面元画到图像的大片区域，或者漏画。`near_plane` 取默认的 0.01 时，Mip-NeRF 360 的训练好的模型有 28% 的视角画错，测试视角的平均 PSNR 现在由 26.6 dB 升至 28.7 dB。建议所有渲染 2DGS 模型的用户更新。

评测表沿用此前版本的结果。它们使用 0.2 的近平面，在这个设置下结果不变。3DGS 与 3DGUT 和 `v0.1.10` 相同。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.10

- **升级时请注意**：`splatax-train` 默认启用容量分桶，`--deterministic` 训练出的模型因此与 `v0.1.9` 不同，`--no-use-bucketing` 恢复原来的行为。两个 COLMAP 示例的 `--absgrad` 改用 0.0006 的致密化阈值，`examples/simple_trainer_2dgs.py` 会先对带镜头畸变的图像去畸变。
- **默认训练大幅减少重新编译**：没有编译缓存时，Room 前 15,000 步的编译时间由 209 秒降为 21 秒。
- **分桶训练更省显存**：评测、保存检查点与导出期间不再同时保留两份模型。Garden 有 210 万个高斯时，整个训练的显存峰值为 2.67 GiB，不分桶时为 3.29 GiB。
- **修正训练与续训**：去畸变图像中照片没有拍到的像素不再当作黑色训练；续训沿用检查点的场景尺度；GPU 上保存的检查点可以在没有 GPU 的机器上加载。
- **两个示例改为编译执行**：`examples/simple_trainer_2dgs.py` 与 `examples/dynamic_surgical_trainer.py` 的每步耗时由 600 至 1,020 ms 降为 10 至 16 ms。

评测表沿用此前版本的结果：训练步的耗时没有增加，不分桶时，确定性模式的 3DGS 训练与 `v0.1.9` 逐位相同。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.9

- **升级时请注意**：`splatax-train --mode 2dgs` 改为删除不透明度低于 0.05 的高斯（此前为 0.005），高斯数减少约三分之一；COLMAP 数据的场景尺度改为相机到其中心最大距离的 1.1 倍。两者都与 `gsplat` 一致。一些此前不报错的输入现在会报错，例如拼错的 `render_mode`、通道数不符的 `backgrounds`，以及没有给出 `sh_degree` 的球谐系数。
- **修正没有报错、结果却不对的情况**：只渲染深度时把背景颜色当作深度；一批含多台相机时，`depth_loss` 只用第一台相机的深度图；方位角不满 360° 的 LiDAR 丢失部分光线；`Trainer.evaluate()` 没有使用 PPISP 学到的暗角与响应曲线。
- **支持更大的输入**：瓦片或高斯很多时，有三种 GPU 核函数启动失败，现在都能运行。数组达到 2^31 个元素时，GPU 核函数会读写错误的地址，现在使用 64 位偏移或报错。
- **加载更省内存，深度监督更快**：同一相机的图像共用一份去畸变映射表，200 张 2000×1500 的图像由 5.85 GiB 降为 0.38 GiB。`--depth-loss` 不再为每种稀疏点数各编译一个训练步，Room 的前 60 步由约 50 秒降为约 9 秒。
- **更多命令行选项**：`splatax-train` 新增 11 个选项，包括 `--seed`、`--sh-degree`、`--antialiased` 与 `--absgrad`。

评测表沿用此前版本的结果：10 个已训练模型的渲染与 `v0.1.8` 逐位相同，训练步的耗时也没有增加。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.8

- **2DGS 训练与 `gsplat` 一致**：致密化改用与 `gsplat 1.6.0` 相同的屏幕空间梯度，法线一致性损失的梯度也会传到深度图。在 Mip-NeRF 360 上，2DGS 为 28.97 dB、185 万个高斯（`gsplat` 为 29.04 dB、185 万），带法线与畸变正则化时为 28.14 dB（`gsplat` 为 28.03 dB）。新增测试用 `gsplat` 算出的数值核对 2DGS 与 3DGUT。
- **修正 3DGUT 投影**：使用 `with_ut=True` 时，图像边缘的高斯位置有误，部分半径达数千像素。
- **渲染与训练更可靠**：某个视角需要的瓦片-高斯相交数超过缓冲区容量时会重新渲染，不再丢失高斯；训练步失败后不再丢失模型；新检查点完整写好之后才替换旧的。
- **更合理的命令行默认值**：`splatax-train --strategy mcmc` 采用 3DGS-MCMC 的设置，位置学习率像 `gsplat` 一样衰减，并在 7,000 步时额外保存一个检查点。

完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.7.1

- **`nvidia-cutlass-dsl` 改为可选依赖**：默认安装不再包含它（NVIDIA 专有许可）；需要 CuTe DSL 后端时安装 `cute` 附加依赖（`uv sync --extra cute`）。
- **修复新环境无法导入的问题**：目前最新的 `flax 0.12.12` 在 JAX 0.12.2 下无法导入，JAX 的版本范围改为 `>=0.12.1,<0.12.2`。
- **评测 SSIM 与 `gsplat` 一致**：`splatax.metrics.ssim` 改按 TorchMetrics 的方式计算；评测数值更新为 `v0.1.7` 标签的完整 70 组评测。
- **源码模块化**：大型模块拆分为较小的文件，公开 API 不变，全部评测配置编译出的 GPU 代码与 `v0.1.7` 完全相同。

### v0.1.7

- **Pallas Mosaic GPU 三阶段核函数深度优化（3DGS / 2DGS / MCMC / 融合推理）**：
  - **2DGS 全管线融合与发射均衡**：将 SH3 评估融合进零屏障 `pack_aos_2dgs`（`1,519 GB/s`）、将 `exp/sigmoid` 与 AccuTile 计数融合进 `proj_2dgs_fwd`、将 `quats/scales` Adam 原地融合进 `proj_2dgs_bwd`；在 `2DGS` 中启用带 `split_big` 的内联 `3×3` 椭圆+低通并集位掩码瓦片发射（`emit_tiles` `62.7 → 35.5 μs`，`1.77×`，DRAM 读降 `3.46×`）；为高分辨率 2DGS 启用手术式离群瓦片前向 Split-K 与反向 `s_cof[9]` 预计算；并消去 7 个辅助 XLA 核函数。
  - **3DGS 手术式前向 Split-K、流式融合损失、64 寄存器基数排序与预缩放 AoS**：将 `single_pass_fused_loss_pallas` 重写为 16 行滑动寄存器竖条流式单遍核函数（warp 指令 `-21.7%`，净降 `7.8–11.2 μs`）；将 OneSweep 基数排序 scatter 瘦身至 64 寄存器 + 1D TMA 预取（占用率翻倍至 `66.7%`，6 遍排序 `-22.4%`）；为 3DGS 前向加入离群瓦片手术式 Split-K（`bit-31` 双步长反向检查点 `fwd=256/bwd=128` + 尾部双倍检查点头部调度，前向 `242.1 → 197.4 μs`）与预缩放 AoS 锥曲线 + 共享 `rcp` 子瓦片裁剪；优化 `SelectiveAdam` 尾部（`vis_words + fns.b32` 零屏障）与 `mcmc_inject_noise_pallas`（CTA 早退、logit 跳过与硬件 `sin/cos.approx.ftz.f32`，`30 regs` 达 `99.5%` GDDR7 屋顶线）。
  - **零解包压缩推理全 7 场景突破 2,000 FPS**：为 `GaussianInferenceScene` 新增惰性缓存的 Block-128 世界空间 AABB 视锥早退（剔除 `51.8%–64.3%` 视锥外块、零误剔除），将 `ts=8` 与 `ts=16` 统一至 256 线程 `4×4` half-warp 内核并引入单 CTA 手术式 Split-K、预缩放 `(-0.5*LOG2E, -LOG2E, -0.5*LOG2E)` AoS 锥曲线与 5 指令 Horner + 单指令 `ex2.approx.ftz.f32`（`40 regs` 满占用率）。在 RTX 5090 真实 Mip-NeRF 360 全部 7 场景 `default` 30k 检查点上，Pallas 全部 6 组配置均值达 **`2,000–2,168 FPS`**（`0.461–0.500 ms/帧`，较 CuTe 快 **`1.23×–1.42×`**，`bonsai` 最高达 **`2,925 FPS`**，跨后端最小 PSNR `≥ 75.25 dB`）。
- **CuTe DSL 全管线算子系统优化（SM80+ 兼容）**：全面重构 CuTe 3DGS/2DGS/MCMC 与融合推理核函数（half-warp 子瓦片裁剪、LPT 瓦片排序、40 寄存器 3DGS 前向与蝶形归约 Split-K 反向、仅可见行打包与清零、融合投影 + AccuTile + `vis_words` + `quats/scales` Adam、`split_big` 2DGS 发射与 `fused_2dgs_geom_loss_cute`、持久化网格基数排序与 LPT 融合推理），garden 30k 单步在 3DGS / 2DGS / MCMC 3M / 融合推理上较优化前分别加速 **`1.23×`**、**`1.47×`**、**`1.26×`** 与 **`1.66×–2.24×`**。
- **`v0.1.7` RTX 5090 全量 70 组热缓存默认评测**：基于默认开启的已预热持久化编译缓存（`~/.cache/splatax/jax`），全部 70 次 30k 运行（含原生 NaN 修复版 `gsplat` `2dgs_reg`）纯训练总耗时降至 **`1.34 h`（`80.7 min`），较 `gsplat 1.6.0`（`7.49 h`）总体加速 `5.57×`**，较 `v0.1.6`（`1.47 h`）再降 **`-8.3%`**（63 组不含 `2dgs_reg` 为 **`1.20 h` vs `6.52 h`，`5.45×`**）。默认 3DGS 降至 **`1m02s`（`62.4 s`，`6.40×`）** / `3.07 GB`（`-33.3%` vs `gsplat`，`-65.7%` vs Inria）/ `29.21 dB`，5 组 30k 配置全部进入 **1 分钟以内**；2DGS 无正则化降至 **`1m07s`（`66.7 s`，`-20.2%` vs `v0.1.6`，`6.69×`）**，带正则化降至 **`1m16s`（`76.2 s`，`-12.4%` vs `v0.1.6`，`6.56×`，`28.70 dB` 领先 `gsplat` `+0.67 dB`）**。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.6

- **2DGS 训练提速**：2DGS 训练投影只写可见面元，并按 warp 输出可见性位字，供反向清零、投影反向与 Adam 尾部代替 radii 读取；颜色与深度不再拼成特征数组即可进入光栅化；Split-K 段长缩短为 256；并恢复了 `g4` 合并时丢失的 `v0.1.5` 2DGS 光栅化优化。garden 30k 状态下 `2dgs_reg` 每步由 `3.58` 降至 `3.02 ms`。
- **Blackwell G4 核函数优化与可见性位字**：合并 `g4` 分支（确定性的单 CTA 损失归约；3DGS 前向寄存器瘦身；3DGS 与 Eval3D 的拆分瓦片发射、持久化基数排序与 LPT 调度），并以每 warp 一个的可见性位字取代三处 3DGS radii 读取。
- **JAX 持久化编译缓存**：`splatax-train` 与 `examples/benchmarks/eval_m360.py` 默认跨运行复用已编译的核函数（`splatax.utils.enable_compilation_cache`；`--no-compilation-cache` 或 `SPLATAX_COMPILATION_CACHE=0` 关闭）。缓存命中时 garden `default` 训练由 `106.5` 降至 `89.4 s`。
- **`v0.1.6` RTX 5090 全量 70 组默认 `float32` 评测**：开启编译缓存后，63 次可比 30k 运行纯训练总耗时为 **`1.30 h`（`77.8 min`），`gsplat 1.6.0` 为 `6.52 h`（总体加速 5.03×）**（`v0.1.5` 为 `1.43 h`，每次运行都重新编译全部核函数；`splatax` 全部 70 组合计 **`1.47 h`**）。默认 3DGS 以 `3.05 GB`（`-33.9%`）峰值显存在 **`1m10s`（`70.0 s`，5.71×）** 内达到 `29.18 dB / 0.879 SSIM`；9 组可比配置中 6 组 PSNR、全部 9 组 SSIM 持平或高于 `gsplat`，峰值显存在每组配置上降低 `6.7%–33.9%`。`gsplat 1.6.0` 的正则化 2DGS 训练会发散，原因是其融合深度转法线算子的反向返回 NaN；改用其不产生 NaN 的 Python `depth_to_normal` 重跑后为 `28.09 dB`（`splatax`：`28.61 dB`）。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.5

- **基于 NCU/nsys 证据驱动的 Pallas Mosaic GPU 核函数与图执行优化（P0 + P1）**：
  - **2DGS 发射均衡、单图几何损失与反向寄存器瘦身**：在 `_emit_tiles_pallas` 中对大高斯（`cnt >= 32`）启用独立 warp-per-Gaussian 拆分通道（2DGS SM 负载不均衡由 `10.86×` 降至 `1.01×`，`365 → 55 μs`）；以解析 4×4 仿射余子式求逆替代 `jnp.linalg.inv(viewmats)`（消除 14 次 `cuSOLVER` 调用与 CUDA Graph 断裂），新增精确 FP32 相机空间 `depth_to_normal_cam` 与单核融合 `fused_2dgs_geom_loss_pallas`（`19.8 μs`，2DGS 带正则化训练步收敛为 `55/55` 单图）；2DGS 反向通过 `scalar_back` 标量点积折叠、延迟 `g_den_3d` 与 `s_cof` `LDS.128/STS.128` 打包将寄存器由 `109` 降至 `92`（`5 CTAs/SM`，核函数加速 `1.24×`，`2dgs_bonsai` 单步跌破 `2.0 ms`）。
  - **3DGS 反向 SMEM 冲突消除、16B 向量化融合损失与持久化基数排序**：在 3DGS 反向 `_store_rgb_warp_grads` 中按 `(warp+1)&3` 轮转槽位（保持精确累加顺序，SMEM 写冲突降 `37×`：`4.80M → 0.13M`）；将 `fused_l1_ssim_loss` SMEM 打包为 16B 对齐 `float4` AoS 平面（bank 冲突降 `5.2×`，FMA 占比 `35.7% → 41.4%`）；将 OneSweep 基数排序 scatter 改为持久化固定网格（`4×SM` CTAs + `mbarrier` 失效复用，双遍排序 `194.9 → 81.2 μs`）。
  - **零解包压缩推理端到端融合与 LPT 调度**：为 `infer_rasterize_macro16_pallas` 与 `infer_rasterize_rgbt_f16_pallas` 引入 LPT 瓦片调度与 16B 分离 SMEM 平面（占用率 `88.6% → 97.8%`）；将 AccuTile `tile_count_spec` 与 `inline_meta` 融合进 `infer_proj_sh_pallas`，在 `return_aos=True` 路径跳过剔除与冗余 SoA/radii 写入并按需评估 SH3 基函数（`infer_proj_sh` DRAM 写入降 `5.57×`：`251.7 → 45.2 MB`，消除独立 `_count_tiles`），在 RTX 5090 真实 Mip-NeRF 360 场景（32B YCoCg，`ts=16`）上将 `garden`（4.32M GS @ `1297×840`）由 `1.16 ms` 提速至 **`0.69 ms/帧`（`1,448 FPS`，1.68×）**，`bonsai`（1.38M GS @ `1559×1039`）由 `0.54 ms` 提速至 **`0.39 ms/帧`（`2,598 FPS`，1.37×）**。
- **`v0.1.5` RTX 5090 全量 70 组默认 `float32` 评测再提速**：在同一台 RTX 5090 的 140 组 Mip-NeRF 360 评测中，63 次有效 30k 运行纯训练总耗时由 `v0.1.4` 的 `1.48 h` 降至 **`1.43 h`（`86.1 min`）**（较 `gsplat 1.6.0` 的 `6.52 h` 总体加速 **4.54×**；全部 70 组共 **`1.65 h` / `99.0 min`**，较 `v0.1.4` 减少 `4.9%`）：默认 3DGS 降至 **`1m17s`（`77.3 s`，5.16×）** / `3.11 GB`（`-32.5%`）/ 验证渲染 **`0.90 ms/张`（`1,113 FPS`，7.25×，`bonsai` 达 `1,675 FPS`）**，4 组 3DGS 配置均突破 **5×**；2DGS 无正则化降至 **`98.2 s`（`1m38s`，4.54× vs `gsplat 1.6.0`，`29.02 dB`）**，2DGS 带正则化由 `130.1 s` 降至 **`110.8 s`（`1m51s`，1.17× vs `v0.1.4`）**，全部 10 组配置验证集渲染延迟全面下降（2DGS 降 `24.6%–25.0%` 并跨入 `< 1.0 ms`）。
- **CI 兼容性修复**：为 `_step.py` 中的 `fused_2dgs_geom_loss_pallas` 补充 `_use_pallas(jnp.float32)` 设备守卫以修复 CPU 回退测试，并修正 `gaussian_inference.py` 的 `mypy` 分支导入类型注解。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.4

- **Pallas Mosaic GPU 前/反向光栅化、融合投影与单图训练步深度优化**：将 3DGS 前向光栅化重构为 `4×4` half-warp 布局、反向重构为 Top/Bot `8×4` 布局并引入精确零 cotangent 早退；融合 3DGS 投影与 `count_tiles` 消除冗余 `radii` 访存，新增内联 `3×3` 瓦片相交快路径、深度排序与 2DGS 前/反向寄存器瘦身、2DGS Split-K 前向扩展、尾段优先 LPT Split-K 调度、GPU Morton 重排与核内 MCMC 噪声融合（`Philox4x32-10`）；将编译训练步收敛为单图执行并优化 `absgrad` / MCMC / 抗锯齿路径，修复分桶设备 `sharding` 一致性以消除冗余 `pxla` 重编译。
- **可选 opt-in 训练加速与显存压缩预设（默认全部关闭）**：在 `TrainConfig`、`splatax-train` 与 `examples/benchmarks/eval_m360.py` 中暴露高阶球谐（`shN`）优化器状态压缩（`--shN-moment-dtype bfloat16|bfloat16_row|rmsprop_row`）、基于 `v_row` Fisher 统计的动态漫反射/高光 SH 跳过（`--shn-active-ratio`）、瓦片反向采样（`--tile-bwd-keep-ratio`）、离散盒式降采样分辨率计划（`--resolution-schedule`）、增长上限（`--grow-budget-max`）与致密化后定期剪枝（`--post-prune-*`），并对 `Trainer.evaluate` 启用 JIT 缓存。
- **`v0.1.4` RTX 5090 全量 70 组默认 `float32` 评测再提速**：在同一台 RTX 5090 的 140 组 Mip-NeRF 360 评测中，63 次有效 30k 运行纯训练总耗时由 `v0.1.3` 的 `2.05 h` 降至 **`1.48 h`（`88.9 min`）**（较 `gsplat 1.6.0` 的 `6.52 h` 总体加速 **4.40×**，较 `v0.1.3` 降 **27.8% / 1.39×**；全部 70 组共 **`1.74 h`**）：默认 3DGS 降至 `1m21s`（`81.3 s`，**4.91×**）/ `3.03 GB`（`-34.2%`）/ 验证渲染 `0.98 ms/张`（`1,023 FPS`，**6.67×**，`bonsai` 达 `1,621 FPS`），`antialiased` 与 `absgrad & antialiased` 分别达 **5.38×** 与 **5.14×**，2DGS 无正则化降至 `106.5 s`（**4.19×** vs `gsplat 1.6.0`）；9 组有效配置中 **6 组 PSNR 严格领先**（最高 `+0.10 dB`，`mcmc (3 mill)` 达 `29.96 dB / 0.895 SSIM`），**全部 9 组 SSIM 持平或领先**。
- **迁移至稳定 `jax.pallas` 接口与工程整洁重构**：将全部 Pallas 核函数模块与调度层迁移至稳定公开的 `jax.pallas`（`jax.pallas.mosaic_gpu`），将私有底层原语隔离至 `_mgpu.py`，抽取公共 `_mlir_math.py` 与球谐常量、收紧 Ruff 规则并拆分 Pallas 测试套件。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.3

- **Pallas Mosaic GPU 剔除、排序、调度与 Split-K 反向优化**：收紧二维高斯可见性边界框与视锥/AccuTile 剔除，新增可见原语压缩（`compact_vis`）、融合 2DGS 二次型、3DGS 2-edge 子瓦片椭圆剔除、2DGS 精确不相交双区间 `E_3d ∪ D_2d` AccuTile 并集与投影四边形 4-edge 子瓦片精裁；引入门控 OneSweep 基数排序、32 桶 LPT 瓦片调度，以及覆盖 3DGS（含融合 `tile_size=8`）、2DGS 与 Eval3D 的 checkpointed Split-K 反向光栅化（复用共享 Split-K MLIR 辅助函数）。
- **2DGS/3DGS 推理惰性尾填充与零拷贝 `libpng16` 流式 PNG 解码**：在 `rasterization()` 与 `rasterization_2dgs()` 的默认/推理 Pallas 路径开启延迟尾掩码、`uint16` 瓦片排序键与 `compact_vis`（`with_lidar` 保持显式尾掩码，访问 `meta` 时按需恢复标准契约），并启用 Blackwell 96 MB L2 `radii` 跳过阈值；`splatax.data` 通过按需 `ctypes` 绑定直接调用系统 `libpng16` 零拷贝解码非交错 8 位 RGB PNG（释放 GIL，其他格式自动回退 Pillow），并将默认 Grain 流式加载参数调优为 `num_threads=4`、`prefetch_buffer_size=12`。
- **`v0.1.3` RTX 5090 全量 70 组评测与质量提升**：在同一台 RTX 5090 的 140 组 Mip-NeRF 360 评测中，63 次有效 30k 运行纯训练总耗时由 `v0.1.2` 的 `2.57 h` 降至 **`2.05 h`**（较 `gsplat 1.6.0` 的 `6.52 h` 加速 **3.17×**，较 `v0.1.2` 降 **20.1% / 1.25×**；全部 70 组共 **`2.35 h`**）：默认 3DGS 降至 `1m55s`（**3.47×**）/ `3.05 GB`（`-33.8%`）/ 验证渲染 `1.10 ms/张`（**5.91×**），2DGS 无正则化降至 `131.4 s`（**3.39×** vs `gsplat 1.6.0`，`29.05 dB`）；微基准中 `3dgs` `step=3001` 降至 `1.407 ms`（`711/s`，**3.79×**），`1M @ 1080p`（`ts=16`）压缩推理全面突破 `1,000+ FPS`（`0.935–0.982 ms`）。
- **缺陷修复与工程完善**：修复 `infer_rasterize_macro16_pallas`（`tile_size=8`）SoA 分支 `_mlir_eval_pixel_pair` 的 `sig0` 参数错位问题；扩充核心、场景、数据与训练分支覆盖测试，清理未使用内部辅助函数，现代化 Python 3.12 lint/类型注解并在 CI 中新增 `mypy` 检查。完整变更见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.2

- **逐位可复现的 3DGS 梯度（`deterministic=True`）**：`rasterization()`、`rasterize_to_pixels()`、`TrainConfig`、`splatax-train` 与 `examples/simple_trainer.py` 新增确定性模式，Pallas 光栅化反向以分段缓冲区与固定顺序归约替代浮点原子加法（RTX 5090 上 300k 高斯 @ 720p 单步仅增耗约 8%），覆盖多相机、`pose_opt`、`ppisp`、`absgrad` 及配合 XLA 确定性选项的深度损失；同时相机梯度与融合 L1+SSIM 损失在默认模式下也不再依赖原子加法顺序。
- **Pallas Mosaic GPU 核函数与后处理融合优化**：面向 Hopper / Blackwell 引入 planar-snake 瓦片调度、PDL（Programmatic Dependent Launch）、Blackwell `v8` 向量访存、SH 前向 `cp.async` gather 与 `sh0` 预取、融合 2DGS / Eval3D 逐 warp 裁剪，以及新增 `splatax.pallas.post_process` 融合 `bilateral_grid` 与 `ppisp` 核函数（300k @ 720p `Trainer` 单步分别加速 **2.28×** 与 **1.22×**）。
- **编译耗时修复与训练路径 JIT 加速**：修复 `_fixed_order_sum` 编译膨胀（每 3 层插入 `optimization_barrier`，结果逐位一致），为 `mgpu_call` 新增 eager LRU 缓存，`SelectiveAdam.step` 按形状缓存 JIT，`_radix_sort_pairs_pallas` 改用零拷贝 `fori_loop` ping-pong 复用，辅助 `Trainer` 训练步接入编译路径，Pallas `packed=True` 训练步支持 `nnz` 容量分桶 JIT，且 `examples/simple_trainer.py` 非打包路径新增 LRU-8 形状缓存 JIT（`--max_steps 100` 冷启动加速 **10.66×**）。
- **`v0.1.2` RTX 5090 基准评测与兼容性修复**：修复三套后端的 `jax.vmap` / `shard_map(check_vma=True)` 兼容问题及若干边界缺陷；在同一 RTX 5090 的 140 组 Mip-NeRF 360 评测中，63 次有效 30k 运行纯训练总耗时 **2.57 h vs `gsplat 1.6.0` 的 6.52 h（加速 2.53×）**，默认 3DGS 为 `2m29s` / `2.99 GB`（`-35.1%`）/ `29.21 dB`，`mcmc (3 mill)` 达 **29.99 dB**，2DGS 无正则化加速至 `162.3 s`（**2.75×** vs `gsplat 1.6.0`，较 `v0.1.1` 提速 **1.14×**）；完整变更与开源仓库文档更新见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.1

- **后端级互斥调度与 Pallas 算子补齐**：Hopper/Blackwell（`sm_90+`）GPU 默认统一使用 Pallas Mosaic GPU 后端，Hopper 之前的 NVIDIA GPU（`sm_8x`）统一使用 CuTe DSL 后端，CPU 与 `float64` 使用 Pure JAX 后端；两套 GPU 后端均覆盖全部算子，彼此之间不进行逐算子回退。
- **Hopper / Blackwell 硬件特性优化与设备端致密化**：Pallas 核函数引入 32-bit 共享内存寻址、Blackwell `v8` 向量访存、`v2/v4` 向量化全局原子归约、打包 `f32x2`、`ex2.approx.f16x2`、TMA 1D 双缓冲与 `st.bulk` 清零；`DefaultStrategy` 与 `MCMCStrategy` 的致密化完整迁移至设备端（加速 **29.2×–38.5×**）；在 RTX 5090 上，稳态单步训练相对 `gsplat 1.6.0` 加速 **3.55×–4.39×**。
- **3DGS / MCMC 训练质量与 `gsplat 1.6.0` 对齐**：默认启用无损 `images_{f}_png` 降采样；启用不透明度或尺度正则化时，对全部活跃行更新 `opacities` / `scales`；默认开启 `adam_bias_correction=True`。在同一台 RTX 5090 上完成的 70 组 Mip-NeRF 360 评测中，9 组有效配置（共 63 次运行）的纯训练总耗时为 **2.63 h，`gsplat 1.6.0` 为 6.52 h（加速 2.48×）**，峰值显存最多降低 **35.6%**；9 组配置中有 6 组的 PSNR 高于 `gsplat 1.6.0`（`mcmc_3m` 为 **29.97 dB**；`mcmc_antialiased` 为 **29.51 dB**，较提交 `21cc8b2` 提升 0.72 dB）；`2dgs_reg` 在全部 7 个场景上稳定收敛（**28.71 dB**）。
- **稳定性与双语文档**：修复 `jax.jit` 下 `max_isects` 静默截断、容量分桶的冗余设备副本，以及 CuTe AccuTile 在瓦片边界处 1 ULP 偏差导致的越界访存；新增以简体中文为默认语言的中英双语文档站点，并重新设计 SVG Logo。完整变更参见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.0

首个公开版本，提供面向 JAX / XLA 与 CUDA 13 的完整高斯泼溅工具栈：

- **NCore v4 数据集加载与自动驾驶训练器**：在 `splatax.io_manager` 中基于 NumPy/JAX 与 `grain` 实现 `NCoreParser`、`NCoreDataset` 与 `load_ncore_lidar_gt`，支持 F-Theta / 鱼眼 / 针孔多相机、自车（ego）与动态目标掩码及点云加载；[examples/simple_trainer.py](examples/simple_trainer.py) 新增 `--data_type ncore`，并新增支持多相机、原生 LiDAR 卷帘快门渲染监督与 PandaSet NPZ 数据的训练脚本 [examples/av_trainer.py](examples/av_trainer.py)（可选依赖通过 `uv sync --extra ncore` 安装）。
- **零解包压缩推理渲染（HiGS 风格）**：在 `splatax.experimental` 中提供 `GaussianInferenceScene`（内置压缩码流缓存）与 `GaussianInferenceRenderer`（按后端与精度区分的 LRU JIT 缓存），支持在寄存器内对原生 FP16 / `32b` / `16b` YCoCg SH3 码流进行零解包渲染；`tile_size=8` 时采用 `16×16` 宏瓦片 → `4×(8×8)` 子瓦片两级光栅化，并输出 FP16 RGBT 帧，详见[压缩推理渲染](#压缩推理渲染)。
- **三层执行后端（`CuTe DSL → Pallas Mosaic GPU → Pure JAX`）**：
  - **CuTe DSL（`splatax.kernels`）**：第一优先级 GPU 后端，包含 AoS 属性打包、双缓冲 `cp.async` 异步预取、`2×2` quad 多像素光栅化与 `half2` warp 归约、32 行合并访存分阶球谐（0–4 阶，FP16/BF16 系数）、AccuTile 保守椭圆裁剪、128-bit 向量化基数排序、80 寄存器流式融合 L1+SSIM 及 6 张量融合 `SelectiveAdam`。
  - **Pallas Mosaic GPU（`splatax.pallas`）**：第二优先级 GPU 后端，在 CuTe DSL 不可用时启用，提供完整的前向与解析反向核函数。
  - **Pure JAX（`splatax._impl`）**：可移植参考后端，支持 CPU 与 `float64`。
  - 自 v0.1.1 起，调度方式改为按 GPU 架构互斥选择 Pallas Mosaic GPU 或 CuTe DSL，详见上文 v0.1.1 说明与[安装](#安装)一节。
- **渲染模态与传感器支持**：
  - **2DGS**：`rasterization_2dgs`（表面法线、中值深度、畸变损失）。
  - **3DGS**：密集与稀疏活跃瓦片光栅化、Gaussian ID / 像素贡献计数 / Top-K 贡献者查询，以及 `distributed=True` 多卡/多进程分布式渲染（含可微变长 `all_to_all_tensor_list`、多进程 `cli` 及 `cutlass_call` `vmap`/`shard_map` 支持）。
  - **3DGUT / Eval3D**：支持针孔、正交、鱼眼、F-Theta、外部风挡畸变、卷帘快门、逐射线输入梯度与射线法线输出。
  - **动态 4DGS（G-SHARP）**：在 `splatax.contrib.dynamic` 中提供 `HexPlaneField`、`DeformNetwork`、`DynamicStrategy` 与手术动态场景重建示例。
  - **旋转式激光雷达（Spinning LiDAR）**：原生 `camera_model="lidar"` 卷帘快门渲染、`RGB-Ed` / 命中距离模式与 `lidar_distance_loss`。
- **零拷贝 `@jax.jit` 训练栈、评估与工具链**：Flax NNX `Trainer`（通过 `donate_argnums` 实现 `ENTRY_copy=0` 就地更新、有界 LRU JIT 缓存、`grain` 异步预取与非阻塞日志、`means_lr` 指数衰减、`pose_opt` 相机位姿优化、`BilateralGrid` / `PPISP` 外观补偿、稀疏深度监督、验证集 PSNR/SSIM/LPIPS 评估，以及基于 `orbax-checkpoint` 的检查点保存与恢复）、按四分之一倍频程增长的容量分桶 `BucketedSplats`（`DefaultStrategy` 与 `MCMCStrategy` 在桶内以单次 GPU gather 完成致密化，期间无 XLA 重编译且峰值显存不翻倍）、自适应 `max_isects` 交集缓冲、不占用 GPU 显存的 O(N log N) `cKDTree` 尺度初始化、全模型 COLMAP（`SIMPLE_RADIAL`/`RADIAL`/`OPENCV`/`OPENCV_FISHEYE`/`FULL_OPENCV` 去畸变、场景归一化、train/val 划分与稀疏深度）与 EndoNeRF 加载器、`SelectiveAdam`、SE(3) 融合几何算子、PLY/SPLAT/PNG 压缩导出、Viser 交互查看器、`splatax.profile` 及可复现的 Mip-NeRF 360 基准测试套件（[docs/eval.md](docs/eval.md)、[examples/benchmarks/](examples/benchmarks/)）。

## 安装

**环境要求**：
- **Python**：`>= 3.12`
- **默认 GPU 加速环境（Linux + CUDA 13）**：默认安装 `jax[cuda13]>=0.12.2,<0.12.3`（启用 Pallas Mosaic GPU 后端）、`grain>=0.2.19`、`orbax-checkpoint>=0.12.12` 等核心组件，无需安装 `flax` 或 `git`；CUDA 13 需要 580 或更新版本的 NVIDIA 驱动。GPU 测试与评测均在 RTX 5090 上进行
- **CuTe DSL 后端（可选）**：由 `cute` 附加依赖安装 `nvidia-cutlass-dsl[cu13]>=4.9.0`（NVIDIA 专有许可）；早于 `sm_90` 的 GPU 以及 `SPLATAX_BACKEND=cute` 需要安装
- **Flax NNX 模块（可选）**：`splatax.nn` 的纯 JAX 函数（`apply_ppisp`、`apply_bilateral_grid`、`correct_poses` 等）与 `splatax.train` 均不依赖 `flax`；仅使用 `BilateralGrid`、`PoseCorrection`、`PPISP`、`HexPlaneField`、`DeformNetwork` 等 Flax NNX 模块时需要 `nn` 附加依赖
- **无 GPU 环境（CPU / macOS）**：在 macOS 上自动安装 CPU 版 `jax` 并使用 Pure JAX 后端；无 GPU 的 Linux 主机可按下文说明以 `--no-deps` 方式安装 CPU 版本，或通过 `JAX_PLATFORMS=cpu` 强制在 CPU 上运行

推荐使用 [uv](https://docs.astral.sh/uv/) 从源码安装：

```bash
git clone https://github.com/imgengineer/splatax.git
cd splatax

# 默认安装（CUDA 13 + Pallas Mosaic GPU）
uv sync

# 可选：附加 CuTe DSL 后端
uv sync --extra cute

# 可选：附加 CuTe DSL 后端、NVIDIA NCore v4 数据加载依赖与开发测试依赖
uv sync --extra cute --extra ncore --group dev
```

也可使用 `pip` 以可编辑模式安装：

```bash
pip install -e .           # 默认安装（CUDA 13 + Pallas Mosaic GPU）
pip install -e ".[cute]"   # 附加 CuTe DSL 后端
pip install -e ".[nn]"     # 附加 Flax NNX 模块支持
pip install -e ".[ncore]"  # 附加 NVIDIA NCore v4 支持
```

> **无 GPU 的 Linux 环境**：如需跳过 CUDA 13 相关依赖，可仅安装 CPU 版核心依赖：
> `pip install chex grain "jax>=0.12.2,<0.12.3" optax orbax-checkpoint pillow plyfile scipy viser && pip install --no-deps -e .`

> **可选 `flax` 提示**：由于 PyPI 上 `flax 0.12.12` 在 JAX 0.12.2 下尚无法导入，仓库在 `[tool.uv.sources]` 中暂将可选/开发用的 `flax` 指向已修复的上游提交；使用 `uv sync --extra nn` 会自动解析（需 `git`），而核心安装无需 `flax` 或 `git`。

运行时后端由环境变量 `SPLATAX_BACKEND` 控制。Pallas Mosaic GPU 与 CuTe DSL 均完整覆盖全部算子；`auto` 模式按设备架构互斥选择其一，不会在两套 GPU 后端之间逐算子回退：
- `auto` *（默认）*：在 Hopper/Blackwell（`sm_90+`）及更新架构的 GPU 上统一使用 Pallas Mosaic GPU；在 Ampere/Ada（`sm_8x`）GPU 上统一使用 CuTe DSL（未安装 `cute` 附加依赖时给出警告并使用 Pure JAX）；在更早架构的 GPU 与 CPU 上、`float64` 精度下，以及 GPU 核函数不支持的参数组合（如 `tile_size > 16`）下使用 Pure JAX。
- `pallas`：强制使用 Pallas Mosaic GPU 核函数。
- `cute`：强制使用 CuTe DSL GPU 核函数。
- `jax`：全局强制使用 Pure JAX 参考后端。

## 性能基准与评估

`splatax` 的渲染结果与 `gsplat 1.6.0` 保持数值一致：在 300k 高斯、720p 分辨率下，前向 **RGB MAE 为 `6.3e-8`**、**Alpha MAE 为 `1.1e-9`**；Pallas Mosaic GPU、CuTe DSL 与 Pure JAX 三套后端之间亦持续进行交叉验证。

以下 Mip-NeRF 360 端到端结果均在**同一台空闲的 NVIDIA GeForce RTX 5090**（`sm_120a`）上按相同协议测得。对比双方为 **`splatax v0.2.1`**（`Python 3.12`、`jax[cuda13] >= 0.12.1`、`flax >= 0.12.12`、`nvidia-cutlass-dsl[cu13] >= 4.9.0`，`SPLATAX_BACKEND=auto`，在该 GPU 上即独立的 **Pallas Mosaic GPU** 后端，非确定性快速默认模式 `deterministic=False`，并默认启用处于热缓存状态的 JAX 持久化编译缓存 `~/.cache/splatax/jax`）与 **`gsplat 1.6.0`**（PyTorch `2.15.0+cu132`、CUDA `fused-ssim==1.0.0`、`Adam(..., fused=True)`、`packed=False`、`cache_images=False`、`num_workers=4`、无损 `images_{f}_png`）：

### Mip-NeRF 360 端到端评估（7 个场景均值，同一 RTX 5090）

`splatax` 使用独立脚本 [examples/benchmarks/eval_m360.py](examples/benchmarks/eval_m360.py) 评测，`gsplat 1.6.0` 使用其自带的训练脚本，覆盖全部 7 个标准场景（`bicycle`、`bonsai`、`counter`、`garden`、`kitchen`、`room`、`stump`；LPIPS 使用预训练 AlexNet，训练与评估在相互隔离的进程中执行），双方各 70 组，共 **140 组**。在全部 70 次 30k 步运行（含原生 NaN 修复版 `gsplat` `2dgs_reg`）中，纯训练总耗时为 **`0.73 h`（`44.1 min`），`gsplat 1.6.0` 为 `7.49 h`（`449.3 min`，总体加速 10.20×）**（63 组不含 `2dgs_reg` 为 **`0.65 h` vs `6.52 h`，10.00×**）；30k 步默认 3DGS 耗时 **`0m32s`（`31.7 s`，12.60×）**，峰值显存较 `gsplat 1.6.0` 降低 **61.7%**，较 Inria 3DGS 降低 **80.3%**，2DGS 无正则化与带正则化分别为 **`0m35s`（12.83×）** 与 **`0m42s`（11.81×）**。下表的验证渲染耗时（Eval）由 `v0.2.3` 测得。它的训练核函数与 `v0.2.1` 相同，改用 JAX 0.12.2 后耗时相差不到 0.3%。全部 10 组配置的分场景明细、`v0.1.1` 至 `v0.2.3` 的版本演进及 `v0.1.7` 全 7 场景融合推理对比（**`2,000–2,168 FPS`**，最高 **`2,925 FPS`**）见 **[docs/eval.md](docs/eval.md)**。

#### 3DGS 默认配置（7k 与 30k）

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, 历史 JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s | 2.37 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.2.1-7k`** *(RTX 5090, PNG)* | 27.20 | 0.837 | 0.194 | **1.39** *(-60.8%)* | **0m07s *(10.79×)*** | 2.07 | **0.61** |
| `inria-30k` *(TITAN RTX, 历史 JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s | 3.19 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | 29.09 | 0.877 | 0.130 | **1.77** *(-61.7%)* | **0m32s *(12.60×)*** | 2.80 | **0.66** *(9.81×)* |

#### 特性消融（Feature Ablation，30k，同一 RTX 5090，对照 `gsplat 1.6.0`）

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.09 | **29.25** | 0.877 | **0.879** | 0.130 | **0.124** | 2,797,890 | 3,079,870 | **1.77** | 4.61 | **0.53** | 6.66 | **12.60×** |
| **absgrad** | 29.25 | **29.27** | **0.884** | 0.883 | 0.116 | **0.115** | 2,275,299 | 2,312,919 | **1.47** | 3.50 | **0.52** | 6.03 | **11.58×** |
| **antialiased** | 29.25 | **29.28** | 0.877 | **0.878** | 0.133 | **0.126** | 3,075,578 | 3,237,670 | **1.84** | 4.84 | **0.51** | 6.64 | **12.92×** |
| **mcmc (1 mill)** | **29.49** | 29.44 | **0.882** | 0.881 | 0.130 | 0.130 | 1,000,000 | 1,000,000 | **0.60** | 1.33 | **0.51** | 4.34 | **8.52×** |
| **mcmc (2 mill)** | **29.85** | 29.77 | **0.890** | 0.889 | 0.115 | 0.115 | 2,000,000 | 2,000,000 | **1.09** | 2.55 | **0.81** | 6.22 | **7.69×** |
| **mcmc (3 mill)** | **29.96** | 29.92 | **0.894** | 0.892 | 0.109 | 0.109 | 3,000,000 | 3,000,000 | **1.57** | 3.79 | **1.10** | 8.10 | **7.40×** |
| **absgrad & antialiased** | **29.31** | 29.25 | **0.885** | 0.884 | 0.116 | **0.115** | 2,454,961 | 2,396,249 | **1.52** | 3.62 | **0.52** | 6.08 | **11.71×** |
| **mcmc & antialiased** | **29.48** | 29.46 | **0.882** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **0.60** | 1.34 | **0.51** | 4.36 | **8.49×** |

#### 2DGS（30k，同一 RTX 5090，对照 `gsplat 1.6.0`）

| Configuration | Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | Eval (ms/img) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| No Regularization | `inria-30k` *(RTX 4090, 历史 JPG)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s | — |
| No Regularization | `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.04** | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* | — |
| **No Regularization** | **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | 28.95 | 0.871 | 0.137 | **1.43** *(-58.5%)* | **0m35s *(12.83×)*** | **0.57** |
| Normal + Distortion Reg | `inria-30k` *(RTX 4090, 历史 JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | — |
| Normal + Distortion Reg | `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 28.03\* | 0.853\* | 0.174\* | 3.49\* | 8m19s *(499.4 s)*\* | — |
| **Normal + Distortion Reg** | **`splatax v0.2.1-30k`** *(RTX 5090, PNG)* | **28.13** | **0.855** | **0.172** | **1.55** *(-55.6%)* | **0m42s *(11.81×)*** | **0.68** |

> \* 发布版 `gsplat 1.6.0` 在启用 `--normal_loss --dist_loss` 时于全部 7 个场景发散（`5.70–11.41 dB`），原因是其融合 C++ 深度转法线算子的反向在法线长度为 0 处返回 NaN。本行为对 `gsplat/cuda/csrc/Rendering.cpp` 做一行原生 NaN 修复（`sqrt(sum.clamp_min(1e-24))`，前向等价且无额外算子开销）后的本地编译重跑结果，耗时可直接对比（详见 [Mip-NeRF 360 评测](docs/eval.md)）。

### 单步训练耗时（1280×720，同一 RTX 5090）

| 模式与场景规模 | 训练阶段 | `gsplat 1.6.0` (`med`) | Pallas v0.1.8 (`min / med`) | CuTe v0.1.8 (`med`) | Pallas 加速比 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `2dgs`（100k 高斯面元） | `step=6` (SH0)\* | `8.571 ms` (117/s) | **`1.755 / 1.807 ms`** (553/s) | `2.052 ms` (487/s) | **4.74×** |
| `2dgs`（100k 高斯面元） | `step=3001` (SH3 稳态) | `8.559 ms` (117/s) | **`1.341 / 1.378 ms`** (726/s) | `1.616 ms` (619/s) | **6.21×** |
| `3dgs`（300k 高斯点） | `step=6` (SH0)\* | `5.295 ms` (189/s) | **`1.351 / 1.380 ms`** (724/s) | `1.544 ms` (648/s) | **3.84×** |
| `3dgs`（300k 高斯点） | `step=3001` (SH3 稳态) | `5.328 ms` (188/s) | **`1.144 / 1.179 ms`** (848/s) | `1.344 ms` (744/s) | **4.52×** |
| `3dgut`（100k） | `step=6` (SH0)\* | `7.362 ms` (136/s) | **`1.938 / 2.004 ms`** (499/s) | `2.747 ms` (364/s) | **3.67×** |
| `3dgut`（100k） | `step=3001` (SH3 稳态) | `7.379 ms` (136/s) | **`1.456 / 1.518 ms`** (659/s) | `2.020 ms` (495/s) | **4.86×** |

> \* 在 `step=6` 时，`adam_bias_correction=True`（`t=7`）使早期有效学习率缩放约 `0.16×`，合成场景中的高斯在预热阶段收缩较慢，保留的相交对更多。

### 核心算子微基准测试（300k 高斯、720p、`4.17M` 相交对，同一 RTX 5090）

| 算子与工作负载 | `gsplat 1.6.0` | Pallas v0.1.8 | CuTe v0.1.8 | vs `gsplat 1.6` |
| :--- | ---: | ---: | ---: | ---: |
| `SH3`（`300k`）· 前向 / 前+反向 | **`0.025`** / `0.150 ms` | `0.046` / **`0.123 ms`** | `0.069 / 0.154 ms` | `0.55×` / **1.21×** |
| `3DGS Rasterizer`（`c=3`）· 前向 / 前+反向 | `0.204 / 1.141 ms` | **`0.146`** / `0.354 ms` | `0.148` / **`0.344 ms`** | **1.40× / 3.22×** |
| `3DGS Rasterizer`（`c=4`）· 前向 / 前+反向 | `0.215 / 1.232 ms` | **`0.145 / 0.372 ms`** | `0.150 / 0.376 ms` | **1.48× / 3.32×** |
| `isect_tiles`（`4.17M` 相交对）· `med` | `0.361 ms` | `0.207 ms` | **`0.203 ms`** | **1.75×** |
| `Fused L1+SSIM`（`720p`, `f32 / u8`）· `med` | `0.280 ms` / — | **`0.107 / 0.106 ms`** | `0.119 / 0.112 ms` | **2.63×** |
| `Fused L1+SSIM`（`1080p`, `f32 / u8`）· `med` | `0.657 ms` / — | **`0.182 / 0.180 ms`** | `0.201 / 0.198 ms` | **3.61×** |

训练、可复现基准测试与内置性能剖析工具的运行方式如下：

```bash
# COLMAP 数据集训练（场景归一化、验证集划分、学习率指数衰减、Orbax 检查点与 PLY 导出）
uv run splatax-train /path/to/colmap --mode 3dgs --strategy mcmc --normalize --test-every 8 \
  --means-lr-final 1.6e-6 --checkpoint-dir results/ckpts --output splats.ply

# 大型场景按比例延长训练和增密阶段。以下命令训练 60,000 步。
uv run splatax-train /path/to/colmap --steps 30000 --steps-scaler 2 --output results/large.ply

# 1,000 步训练并减小模型。去掉 --fewer-gaussians 可对照原 fast 设置。
uv run splatax-train /path/to/MipNerf360/garden --factor 4 --test-every 8 \
  --strategy fast --fewer-gaussians --output results/garden.ply

# 可复现吞吐 / 推理微基准与 Mip-NeRF 360 评测套件（eval_m360.py 需要 LPIPS 权重，见 docs/eval.md）
uv run python examples/benchmarks/bench_throughput.py --quick
uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
uv run python examples/benchmarks/eval_m360.py --mode run-configs --configs default --data-root /path/to/MipNerf360

# 查看内置性能剖析工具选项
uv run splatax-profile --help
```

## 快速上手

### 渲染

```python
import jax
import jax.numpy as jnp
from splatax import Cameras, Gaussians, RenderConfig, render

gaussians = Gaussians.from_points(points, rgb, sh_degree=3)  # (N, 3) 与 (N, 3) ，取值 [0, 1]
cameras = Cameras(viewmats, Ks, width=1280, height=720)  # (C, 4, 4) 世界到相机, (C, 3, 3)

out = render(gaussians, cameras, RenderConfig(depth="expected"))
out.rgb, out.alpha, out.depth  # (C, 720, 1280, 3), (C, 720, 1280, 1), (C, 720, 1280, 1)

# 梯度的结构与高斯相同
grads = jax.grad(lambda g: jnp.mean(jnp.abs(render(g, cameras).rgb - images)))(gaussians)
```

`RenderConfig(method="2dgs")` 渲染面元，`method="3dgut"` 渲染畸变相机、卷帘快门与激光雷达。在 `jax.jit` 中使用的方法见[在线文档](https://imgengineer.github.io/splatax/apis/rendering.html)。

### 训练

```python
from splatax import io, train

config = train.TrainConfig(sh_degree=3, max_steps=30_000, means_lr_final=1.6e-6)
state = train.create_state(gaussians, config, scene_scale=scene_scale)
for cameras, images in batches:
    state, metrics = train.train_step(state, train.Batch(cameras, images))
io.save("splats.ply", state.gaussians)
```

训练步把渲染、损失、梯度和优化器放在一个编译好的程序中，并在两步之间对高斯做致密化。详见 [API 参考](https://imgengineer.github.io/splatax/apis/training.html)；用 Optax 自己编写训练循环可参考 [examples/simple_trainer.py](examples/simple_trainer.py)。

训练提速与节省显存的可选设置（高阶球谐的优化器状态压缩、多分辨率训练、高斯数预算等）默认关闭，见[训练示例](docs/source/examples/colmap.rst)。

## 示例

[`examples/`](examples/) 目录提供以下自包含示例脚本。各脚本均支持真实数据集，未指定数据路径时自动使用合成场景，但有三个例外：`av_trainer.py` 需要 `--scene`，`eval_m360.py` 需要 Mip-NeRF 360 数据，`bench_dataset.py` 只在指定 `--synthetic` 时使用合成场景：

- **[用 COLMAP 数据训练 3DGS、2DGS 或 3DGUT](examples/simple_trainer.py)**：用 `render`、Optax 与 `splatax.densify` 写成的训练循环，便于修改。`--method 2dgs` 加入表面重建所用的法线与畸变损失。支持全部 COLMAP 相机模型、双边网格外观补偿、检查点与 PNG 压缩导出。
- **[NCore v4 与自动驾驶多相机 / LiDAR 训练](examples/av_trainer.py)**：支持 NCore v4 F-Theta 3DGUT 多相机、原生 LiDAR 卷帘快门距离监督（`--lidar-render`）、天空与动态目标掩码、MCMC、PandaSet NPZ 数据以及基于检查点的评估（`--ckpt`）；也可在 [examples/simple_trainer.py](examples/simple_trainer.py) 中通过 `--data_type ncore` 加载 NCore 场景。
- **[二维图像高斯拟合](examples/image_fitting.py)**：使用 3DGS 或 2DGS 拟合单张二维图像。
- **[动态 4DGS 手术场景重建（G-SHARP）](examples/dynamic_surgical_trainer.py)**：基于时空形变场的粗-精两阶段训练，支持真实 EndoNeRF 数据（`--data_dir`），未指定时使用合成数据。
- **[可复现吞吐与数据集基准测试](examples/benchmarks/)**：包含 [bench_throughput.py](examples/benchmarks/bench_throughput.py)（核函数、训练步与压缩推理的微基准测试）、[bench_dataset.py](examples/benchmarks/bench_dataset.py)（训练并评估一个或多个 COLMAP 场景）与 [eval_m360.py](examples/benchmarks/eval_m360.py)（重复运行 [docs/eval.md](docs/eval.md) 中 Mip-NeRF 360 3DGS / 消融 / 2DGS 各表的 70 组 `splatax` 训练；其余各行的来源见该页）。
- **[压缩推理渲染示例](examples/sample_inference.py)**：用 `splatax.inference` 渲染多个视角，`--sh_compression` 选择球谐系数的压缩方式（`none`、`32b` 或 `16b`）。
- **[交互式 Viser 可视化查看器](examples/simple_viewer.py)**：支持 `3dgs`、`2dgs`、`3dgut` 与 `inference` 四种实时渲染模式。

```bash
# COLMAP 3DGS / Bilateral Grid 训练
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid

# 2DGS 训练与二维图像拟合
uv run python examples/simple_trainer.py --method 2dgs --max_steps 500 --normal_start_iter 50 --dist_start_iter 50
uv run python examples/image_fitting.py --model_type 3dgs

# NCore v4 多相机、原生 LiDAR 渲染监督与 MCMC 自动驾驶场景训练
uv run python examples/av_trainer.py \
  --scene /path/to/ncore_scene/meta.json \
  --downscale 4 --max-steps 30000 \
  --mcmc --cap-max 1000000 \
  --lidar-render --lidar-render-subsample 16 --lidar-render-weight 0.5 \
  --result-dir results/av_ncore

# 使用 simple_trainer.py 训练 NCore v4 场景
uv run python examples/simple_trainer.py \
  --data_type ncore --data_dir /path/to/ncore_scene/meta.json \
  --ncore_camera_ids camera_front --method 3dgut

# 动态 4DGS 与交互式查看器
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode 3dgs
uv run splatax-view /path/to/splats.ply --scene /path/to/colmap --normalize
```

## 压缩推理渲染

`splatax.inference` 以低延迟渲染，不计算梯度，其设计参考了 [HiGS](https://research.nvidia.com/labs/sil/projects/higs/)。推理管线将场景打包为平面化 FP32 坐标、紧凑的 FP16 `(quat, scale, opacity)` 以及可缓存的原生 FP16 / `32b` / `16b` YCoCg SH3 码流；Pallas Mosaic GPU 与 CuTe DSL 核函数在寄存器内完成零解包求值，并跳过视锥外及低权重高斯的 SH 读取。当 `tile_size=8` 时，自动启用 `16×16` 宏瓦片 → `4×(8×8)` 子瓦片的两级精确凸二次裁剪与逐 warp 提前终止，光栅化器将结果写入 FP16 RGBT 帧缓冲：

```python
from splatax import RenderConfig, inference

packed = inference.pack(gaussians, sh_compression="32b")
out = inference.render(packed, cameras, RenderConfig(tile_size=16))  # 一台相机
out.rgbt  # (1, 720, 1280, 4), float16: 颜色与透射率
```

可运行 [examples/sample_inference.py](examples/sample_inference.py)，通过 `--sh_compression` 选择压缩模式进行多视角渲染，或在 [examples/simple_viewer.py](examples/simple_viewer.py) 中使用 `--mode inference --sh_compression 32b` 进行实时交互查看：

```bash
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode inference --sh_compression 32b
```

| 场景与分辨率（RTX 5090） | 后端 | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | :--- | ---: | ---: | ---: |
| `300k` · 1280×720 (`ts=16`) | `pallas` | **0.323 ms (3,101 FPS)** | **0.318 ms (3,145 FPS)** | **0.322 ms (3,110 FPS)** |
| `300k` · 1280×720 (`ts=16`) | `cute` | 0.369 ms (2,713 FPS) | 0.366 ms (2,730 FPS) | 0.367 ms (2,725 FPS) |
| `300k` · 1280×720 (`ts=16`) | `gsplat 1.6` | 0.347 ms (2,883 FPS) | 0.345 ms (2,899 FPS) | 0.342 ms (2,925 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `pallas` | 0.464 ms (2,156 FPS) | 0.460 ms (2,175 FPS) | 0.449 ms (2,229 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `cute` | 0.549 ms (1,822 FPS) | 0.538 ms (1,859 FPS) | 0.540 ms (1,853 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `gsplat 1.6` | **0.395 ms (2,529 FPS)** | **0.393 ms (2,547 FPS)** | **0.391 ms (2,558 FPS)** |
| `1M` · 1280×720 (`ts=16`) | `pallas` | **0.666 ms (1,502 FPS)** | **0.637 ms (1,570 FPS)** | **0.622 ms (1,607 FPS)** |
| `1M` · 1280×720 (`ts=16`) | `cute` | 0.735 ms (1,361 FPS) | 0.700 ms (1,429 FPS) | 0.690 ms (1,450 FPS) |
| `1M` · 1280×720 (`ts=16`) | `gsplat 1.6` | 0.817 ms (1,224 FPS) | 0.783 ms (1,277 FPS) | 0.763 ms (1,311 FPS) |
| `1M` · 1280×720 (`ts=8`) | `pallas` | 0.662 ms (1,511 FPS) | 0.637 ms (1,569 FPS) | 0.623 ms (1,606 FPS) |
| `1M` · 1280×720 (`ts=8`) | `cute` | 0.719 ms (1,391 FPS) | 0.693 ms (1,442 FPS) | 0.683 ms (1,464 FPS) |
| `1M` · 1280×720 (`ts=8`) | `gsplat 1.6` | **0.626 ms (1,598 FPS)** | **0.580 ms (1,726 FPS)** | **0.557 ms (1,794 FPS)** |
| `1M` · 1920×1080 (`ts=8`) | `pallas` | 0.970 ms (1,031 FPS) | 0.955 ms (1,047 FPS) | 0.955 ms (1,047 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `cute` | 1.248 ms (802 FPS) | 1.235 ms (809 FPS) | 1.218 ms (821 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `gsplat 1.6` | **0.898 ms (1,114 FPS)** | **0.856 ms (1,168 FPS)** | **0.843 ms (1,186 FPS)** |

> 本表由 `v0.1.8` 测得。全部 8 组分辨率 / `tile_size` 组合的结果（含 `1M@1080p` `ts=16` 下 Pallas 全部领先 `gsplat 1.6.0` 的 `1,005–1,056 FPS`），以及 `gsplat 1.6.0` `rasterization()` 基线（`1M@1080p` 下为 `269 FPS`，`splatax` `ts=8` 最高加速 **3.90×**），见 [docs/source/tests/profile.rst](docs/source/tests/profile.rst)。

## 架构总览与测试

| 包 | 内容 |
| :--- | :--- |
| `splatax` | `render`、它的设置 `RenderConfig`，以及 pytree `Gaussians` 与 `Cameras`，用于 3DGS、2DGS、3DGUT 与旋转式激光雷达；可在一块 GPU 上运行，也可在 `jax.shard_map` 中使用多块 GPU |
| `splatax.train`、`splatax.densify`、`splatax.optim` | 编译好的训练步、训练状态、检查点、评估与 `splatax-train`；3DGS 与 3DGS-MCMC 的致密化策略；只更新可见高斯的 Optax 优化器 |
| `splatax.inference` | 压缩存储的高斯，以及不计算梯度的渲染 |
| `splatax.ops` | 渲染各步骤的独立函数，以及对像素处高斯的查询 |
| `splatax.losses`、`splatax.metrics`、`splatax.nn` | L1、SSIM、深度与正则化损失；PSNR、SSIM 与 LPIPS；用于位姿、外观与动态场景的 Flax NNX 模块 |
| `splatax.data`、`splatax.io` | COLMAP、EndoNeRF 与 NVIDIA NCore v4 数据加载；PLY、SPLAT 与 PNG 文件 |
| `splatax.geometry`、`splatax.sensors` | 四元数、刚体变换，以及相机与旋转式激光雷达的投影 |
| `splatax._src` | 三个后端：`pallas`（`sm_90+` GPU 默认）、`cute`（更早的 NVIDIA GPU 默认）与 `pure_jax`（CPU 与 `float64`，也是另外两个后端的参考实现） |

```bash
# 安装完整测试依赖（CuTe 及跨后端对照测试需要 cute）
uv sync --extra cute --group dev

# 完整测试套件（v0.2.3 共 1230 项，包含 GPU、CuTe DSL 与 Pallas Mosaic GPU 测试，以及多步收敛、端到端示例冒烟测试与分布式 / vmap / shard_map 回归测试）
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q

# CPU 测试子集（v0.2.3 共 549 项，由 GitHub Actions CI 在 Linux 上以 Python 3.12 与 3.13 运行；其中 19 项在 CPU 上自动跳过，主要是 GPU 核函数回归测试）
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

# 完整测试套件的语句与分支覆盖率（CPU 测试子集可附加相同参数）
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch

# 代码静态检查与格式检查
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

测试覆盖率由 `pytest-cov` 统计，总覆盖率按 coverage.py 的口径合并计算语句与分支。在 `v0.2.3` 上，完整测试套件（1230 项，其中 7 项不适用而跳过）在 RTX 5090 上全部通过，总覆盖率为 94.16%（语句 95.71%，分支 85.08%）；CPU 测试子集（549 项，其中 530 项通过、19 项自动跳过）的总覆盖率为 31.42%（语句 31.41%，分支 31.49%）。两者的差距主要来自 `splatax._src.pallas` 与 `splatax._src.cute`：这两个包约占全部语句的 67.6%，其核函数只能在 GPU 上执行。[GitHub Actions CI](https://github.com/imgengineer/splatax/actions/workflows/ci.yml) 每次运行时将 CPU 测试子集的覆盖率写入作业摘要（job summary），并以 artifact 形式上传 `coverage.xml` 与 HTML 报告。

## 文档、社区与开源许可

- **在线文档**：完整的使用示例、数据约定、开发者与架构指南、基准评测及全部公开 API 参考托管于 [imgengineer.github.io/splatax](https://imgengineer.github.io/splatax/)（[English](https://imgengineer.github.io/splatax/en/)），也可在本地通过 Sphinx 构建：
  ```bash
  uv sync --group docs
  JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source docs/_build/html -W --keep-going
  ```
- **参与贡献与问题反馈**：欢迎通过 [GitHub Issues](https://github.com/imgengineer/splatax/issues) 提交缺陷报告或功能建议。开发环境搭建、后端扩展规范、测试要求与拉取请求流程见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [开发者指南](https://imgengineer.github.io/splatax/developer.html)；社区互动须遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
- **平台与依赖说明**：`splatax` 核心及全部 Python 依赖均为开源软件，纯 JAX 后端（`SPLATAX_BACKEND=jax`）可在 Linux 与 macOS CPU 上运行，不依赖专有 GPU 组件；Linux 上的 GPU 加速依赖 NVIDIA 驱动与 CUDA 13 运行时（`jax[cuda13]`）；可选的 CuTe DSL 后端另需采用 NVIDIA 专有许可的 `nvidia-cutlass-dsl[cu13]`（`cute` 附加依赖）。
- **开源许可**：本项目采用 [Apache License 2.0](LICENSE) 发布，所有受追踪的 Python 源文件均带有 SPDX 版权与许可证文件头。
- **引用元数据**：如需在研究或工程中引用本软件，可使用仓库根目录的 [CITATION.cff](CITATION.cff)（Citation File Format 1.2.0）。
