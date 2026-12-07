<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/splatax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/splatax-logo.svg">
  <img alt="splatax" src="assets/splatax-logo.svg" width="380">
</picture>

**基于 JAX、Flax NNX、Pallas Mosaic GPU 与 NVIDIA CUTLASS CuTe DSL 的开源可微高斯泼溅库。**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX 0.12.1+" src="https://img.shields.io/badge/JAX-0.12.1%2B-334155?style=flat-square&labelColor=0F172A">
  <img alt="CuTe DSL 4.9+" src="https://img.shields.io/badge/CuTe%20DSL-4.9%2B%20(CUDA%2013)-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A">
</p>

**简体中文** | [English](README_EN.md) | [Mip-NeRF 360 评测](docs/eval.md) | [更新日志](CHANGELOG.md)

</div>

---

`splatax` 是一个面向 JAX 生态的高性能可微高斯泼溅（Gaussian Splatting）库，灵感源自 SIGGRAPH 论文 [3D Gaussian Splatting for Real-Time Rendering of Radiance Fields](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) 与 [gsplat](https://github.com/nerfstudio-project/gsplat)。它提供兼容 `gsplat 1.6.0` 的函数式与训练 API，完整覆盖 **2DGS**、**3DGS**、**3DGUT / Eval3D**、**动态 4DGS** 与 **旋转激光雷达（Spinning LiDAR）** 五大模态，底层在 `@jax.jit` 下通过 **Pallas Mosaic GPU → CuTe DSL → Pure JAX** 三层独立后端统一执行。

## 更新动态

### v0.1.1

- **独立互斥后端调度与 Pallas 全算子补齐**：Hopper/Blackwell（`sm_90+`）默认全程运行独立 Pallas Mosaic GPU 后端，前 Hopper NVIDIA GPU（`sm_8x`）全程运行 CuTe DSL，CPU/`float64` 运行 Pure JAX，无跨 GPU 后端逐算子回退。
- **Hopper / Blackwell 硬件特性优化与全设备端致密化**：Pallas 核函数引入 32-bit 共享内存寻址、Blackwell `v8` 向量访存、`v2/v4` 向量化全局原子归约、打包 `f32x2`、`ex2.approx.f16x2`、TMA 1D 双缓冲与 `st.bulk` 清零；`DefaultStrategy` 与 `MCMCStrategy` 致密化全面迁至设备端（提速 **29.2×–38.5×**）；RTX 5090 稳态单步训练对比 `gsplat 1.6.0` 快 **3.55×–4.39×**。
- **3DGS / MCMC 质量与 `gsplat 1.6.0` 全面对齐**：默认启用无损 `images_{f}_png` 降采样、正则化 `opacities`/`scales` 全量 active 行更新与 `adam_bias_correction=True`。同机 RTX 5090 全量 70 组 Mip-NeRF 360 评测中，63 组有效配置总纯训练耗时 **2.63 h vs 6.52 h（2.48× 加速）**，显存最高降 **35.6%**，6/9 组 PSNR 反超 `gsplat 1.6.0`（`mcmc_3m` **29.97 dB**，`mcmc_antialiased` **+0.72 dB → 29.51 dB**），`2dgs_reg` 全场景稳定收敛（**28.71 dB**）。
- **稳定性与双语文档**：修复 `jax.jit` 下 `max_isects` 静默截断、分桶冗余设备副本与 CuTe AccuTile 边界 ULP 越界；新增默认简体中文 + 英文双语文档站点与全新 SVG 品牌 Logo。完整变更参见 [CHANGELOG.md](CHANGELOG.md)。

### v0.1.0

面向 JAX / XLA 与 CUDA 13 深度优化的完整高斯泼溅工具栈：

- **NCore v4 数据集加载与自动驾驶训练器**：在 `splatax.io_manager` 中实现纯 NumPy/JAX + `grain` 的 `NCoreParser`、`NCoreDataset` 与 `load_ncore_lidar_gt`，支持 F-Theta / 鱼眼 / 针孔多相机、ego 与动态目标掩码及点云加载；[examples/simple_trainer.py](examples/simple_trainer.py) 接入 `--data_type ncore`，并新增多相机 + 原生 LiDAR 滚动快门渲染监督 + PandaSet NPZ 训练脚本 [examples/av_trainer.py](examples/av_trainer.py)（可选依赖通过 `uv sync --extra ncore` 安装）。
- **零解包压缩推理渲染（HiGS 风格）**：在 `splatax.experimental` 提供 `GaussianInferenceScene`（内置压缩码流缓存）与 `GaussianInferenceRenderer`（后端/精度感知 LRU JIT 缓存），支持原生 FP16 / `32b` / `16b` YCoCg SH3 码流寄存器内零解包渲染、`tile_size=8` 两级 `16×16` 宏瓦片 → `4×(8×8)` 子瓦片光栅化并直接输出 FP16 RGBT，详情参见 [压缩推理渲染](#压缩推理渲染)。
- **三层 GPU/CPU 独立后端调度（`Pallas Mosaic GPU → CuTe DSL → Pure JAX`）**：Pallas Mosaic GPU 与 CuTe DSL 各自提供 **100% 完整且独立**的全算子实现，运行时按 GPU 架构做后端级互斥选择（不跨 GPU 后端逐算子回退）：
  - **Pallas Mosaic GPU（`splatax.pallas`）**：面向 Hopper（`sm_90a`）/ Blackwell（`sm_100a`、`sm_120a`）及以上新架构 GPU 的第一优先级完整后端，基于 `jax.experimental.pallas.mosaic_gpu` 原生实现全部算子：密集与两遍 `packed=True` 3DGS/2DGS 投影、全相机 3DGUT UT 投影（OpenCV/正交/鱼眼/F-Theta/外部风挡/卷帘快门）、FP32/FP16/BF16 分阶球谐（SH 0–4，支持密集/packed/卷帘快门）、AccuTile 精确椭圆裁剪与向量化基数排序、3DGS/2DGS/Eval3D（`tile_size <= 16`、`cdim <= 64`）及旋转 LiDAR 前后向光栅化、稀疏活跃瓦片与贡献高斯计数/ID/Top-K/索引核函数、融合 L1+SSIM、6 张量融合 `SelectiveAdam`（含融合 SH 反向）与 HiGS 两级零解包压缩推理。
  - **CuTe DSL（`splatax.kernels`）**：面向更广泛 NVIDIA GPU 架构（含 Ampere/Ada 等前 Hopper 架构）的第二优先级完整后端，同样具备 100% 对等算子覆盖与深度硬件优化（AoS 属性打包、双缓冲 `cp.async` 异步预取、4-warp `8×8` 光栅化器与 `half2` warp 归约、32 行合并访存分阶球谐、`packed=True` 3DGS/2DGS 投影、全相机 3DGUT UT、原生旋转 LiDAR、稀疏与贡献高斯核函数、80 寄存器流式融合 L1+SSIM、6 张量融合 `SelectiveAdam` 及零解包压缩推理）。
  - **Pure JAX（`splatax._impl`）**：可移植参考后端，原生支持 CPU 与 `float64`。
- **全模态渲染与传感器库**：
  - **2DGS**：`rasterization_2dgs`（表面法线、中值深度、畸变损失）。
  - **3DGS**：密集与稀疏活跃瓦片光栅化、Gaussian ID / 像素贡献计数 / Top-K 贡献者查询，以及 `distributed=True` 多卡/多进程分布式渲染（含可微变长 `all_to_all_tensor_list`、多进程 `cli` 及 `cutlass_call` `vmap`/`shard_map` 支持）。
  - **3DGUT / Eval3D**：支持针孔、正交、鱼眼、F-Theta、外部风挡畸变、卷帘快门、逐射线输入梯度与射线法线输出。
  - **动态 4DGS（G-SHARP）**：在 `splatax.contrib.dynamic` 提供 `HexPlaneField`、`DeformNetwork`、`DynamicStrategy` 与手术动态场景重建示例。
  - **旋转激光雷达（Spinning LiDAR）**：原生 `camera_model="lidar"` 滚动快门渲染、`RGB-Ed` / 命中距离模式与 `lidar_distance_loss`。
- **零拷贝 `@jax.jit` 训练栈、评估与工具链**：Flax NNX `Trainer`（`donate_argnums` 实现 `ENTRY_copy=0` 就地更新、有界 LRU JIT 缓存、`grain` 异步预取/非阻塞日志、`means_lr` 指数衰减、`pose_opt` 相机位姿优化、`BilateralGrid` / `PPISP` 外观补偿、稀疏深度监督、验证集 PSNR/SSIM/LPIPS 评估及真 `orbax-checkpoint` 断点保存/恢复）、四分频容量分桶 `BucketedSplats`（`DefaultStrategy` 与 `MCMCStrategy` 桶内 GPU 单次 gather 致密化、零 XLA 重编译与零显存翻倍）、自适应 `max_isects` 交集缓冲、O(N log N) `cKDTree` 零 GPU 显存尺度初始化、全模型 COLMAP（`SIMPLE_RADIAL`/`RADIAL`/`OPENCV`/`OPENCV_FISHEYE`/`FULL_OPENCV` 去畸变、场景归一化、train/val 划分与稀疏深度）与 EndoNeRF 加载器、`SelectiveAdam`、SE(3) 融合几何算子、PLY/SPLAT/PNG 压缩导出、Viser 交互查看器、`splatax.profile` 及完整 Mip-NeRF 360 可复现基准套件（[docs/eval.md](docs/eval.md)、[examples/benchmarks/](examples/benchmarks/)）。

## 安装

**环境要求**：
- **Python**：`>= 3.12`
- **默认 GPU 加速环境（Linux + CUDA 13）**：默认直接安装 `jax[cuda13]>=0.12.1` 与 `nvidia-cutlass-dsl[cu13]>=4.9.0`（完整启用 CuTe DSL 与 Pallas Mosaic GPU 后端），以及 `flax>=0.12.12`、`grain>=0.2.19`、`orbax-checkpoint>=0.12.12` 等组件
- **特殊无 GPU 环境（CPU / macOS）**：macOS 安装时自动选择 CPU `jax`（运行 Pure JAX 后端）；无 GPU 的 Linux 机器可按下方说明以 `--no-deps` 安装 CPU 版本，或通过 `JAX_PLATFORMS=cpu` 强制运行于 CPU

推荐通过 [uv](https://docs.astral.sh/uv/) 从源码安装：

```bash
git clone https://github.com/imgengineer/splatax.git
cd splatax

# 默认安装（CUDA 13 + CuTe DSL + Pallas Mosaic GPU）
uv sync

# 可选：附加 NVIDIA NCore v4 数据加载依赖或开发测试依赖
uv sync --extra ncore --group dev
```

也可以直接使用 `pip` 进行可编辑安装：

```bash
pip install -e .           # 默认安装（CUDA 13 + CuTe DSL）
pip install -e ".[ncore]"  # 附加 NVIDIA NCore v4 支持
```

> **无 GPU 的纯 CPU Linux 环境（特殊安装）**：若需跳过 CUDA 13 依赖包，可直接安装纯 CPU 核心依赖：
> `pip install chex flax grain jax optax orbax-checkpoint pillow plyfile scipy viser && pip install --no-deps -e .`

通过环境变量 `SPLATAX_BACKEND` 控制运行时执行后端（Pallas Mosaic GPU 与 CuTe DSL 各自完整覆盖全部算子，`auto` 按设备架构严格互斥选择，不会在两套 GPU 后端之间逐算子回退）：
- `auto` *（默认）*：在 Hopper/Blackwell（`sm_90+`）等新架构 GPU 上全程使用 Pallas Mosaic GPU；在旧架构 GPU（如 Ampere/Ada `sm_8x`）上全程使用 CuTe DSL；在 CPU 或 `float64` 精度下使用 Pure JAX。
- `pallas`：强制使用 Pallas Mosaic GPU 核函数。
- `cute`：强制使用 CuTe DSL GPU 核函数。
- `jax`：全局强制使用 Pure JAX 参考后端。

## 性能基准与评估

`splatax` 与上游 `gsplat 1.6.0` 保持严格数值等价：在 300k 高斯 @ 720p 场景下，前向 **RGB MAE 为 `6.3e-8`**、**Alpha MAE 为 `1.1e-9`**，并在 Pallas Mosaic GPU、CuTe DSL 与 Pure JAX 三套后端之间持续交叉验证。

以下结果均在**同一台空闲 NVIDIA GeForce RTX 5090 (`sm_120a`)** 上同协议实测对比：**`splatax v0.1.1`**（commit `c9c1c82` / tag `5057c42`，`Python 3.12`、`jax[cuda13] >= 0.12.1`、`flax >= 0.12.12`、`nvidia-cutlass-dsl[cu13] >= 4.9.0`、默认 `SPLATAX_BACKEND=auto` 独立 **Pallas Mosaic GPU** 后端）vs 上游 **`gsplat 1.6.0`**（`main` commit `512d366`，PyTorch `2.15.0+cu132` + CUDA `fused-ssim==1.0.0` + `Adam(..., fused=True)`、`packed=False`、`cache_images=False`、`num_workers=4`、无损 `images_{f}_png`）：

### Mip-NeRF 360 端到端评估（7 场景均值，同卡 RTX 5090）

使用独立脚本 [examples/benchmarks/eval_m360.py](examples/benchmarks/eval_m360.py) 在全部 7 个标准场景（`bicycle`、`bonsai`、`counter`、`garden`、`kitchen`、`room`、`stump`；预训练 AlexNet LPIPS，训练与评估进程严格隔离）上完成 **140 组（双方各 70 组）**全量评测。63 组有效 30k 配置总纯训练耗时 **`2.63 h` vs `6.52 h`（总体 2.48× 加速）**（`splatax` 全部 70 组 `3.00 h`），30k 默认 3DGS 峰值显存较同卡 `gsplat 1.6.0` 降 **35.0%**、较 Inria 3DGS 降 **66%**；完整分场景明细表与协议说明见 **[docs/eval.md](docs/eval.md)**。

#### 3DGS Default（7k & 30k）

| Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ | #GS (M) | Eval (ms/img) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inria-7k` *(TITAN RTX, 历史 JPG)* | 27.23 | 0.829 | 0.204 | 7.73 | 6m06s | 2.37 | — |
| `gsplat 1.6.0-7k` *(RTX 5090, PNG)* | **27.48** | **0.841** | **0.186** | 3.54 | 1m12s *(72.4 s)* | 2.34 | — |
| **`splatax v0.1.1-7k` *(RTX 5090, PNG)*** | 27.28 | 0.840 | 0.195 | **2.20** *(-37.9%)* | **0m39s *(1.88×)*** | 2.06 | — |
| `inria-30k` *(TITAN RTX, 历史 JPG)* | 28.95 | 0.870 | 0.138 | 8.95 | 37m13s | 3.19 | — |
| `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.25** | **0.879** | **0.124** | 4.61 | 6m39s *(399.3 s)* | 3.08 | 6.52 |
| **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | 29.20 | **0.879** | 0.130 | **3.00** *(-35.0%)* | **2m32s *(2.63×)*** | 2.79 | **1.66** *(3.93×)* |

#### Feature Ablation（30k，同卡 RTX 5090 对照 `gsplat 1.6.0`）

| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (min) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **default settings** | 29.20 | **29.25** | **0.879** | **0.879** | 0.130 | **0.124** | 2,794,662 | 3,079,870 | **3.00** | 4.61 | **2.53** | 6.66 | **2.63×** |
| **absgrad** | **29.30** | 29.27 | **0.886** | 0.883 | 0.116 | **0.115** | 2,294,221 | 2,312,919 | **2.44** | 3.50 | **2.33** | 6.03 | **2.59×** |
| **antialiased** | 29.18 | **29.28** | **0.878** | **0.878** | 0.132 | **0.126** | 3,070,830 | 3,237,670 | **3.11** | 4.84 | **2.44** | 6.64 | **2.72×** |
| **mcmc (1 mill)** | **29.46** | 29.44 | **0.883** | 0.881 | 0.131 | **0.130** | 1,000,000 | 1,000,000 | **1.23** | 1.33 | **1.87** | 4.34 | **2.32×** |
| **mcmc (2 mill)** | **29.83** | 29.77 | **0.892** | 0.889 | **0.115** | **0.115** | 2,000,000 | 2,000,000 | **2.31** | 2.55 | **2.60** | 6.22 | **2.39×** |
| **mcmc (3 mill)** | **29.97** | 29.92 | **0.895** | 0.892 | **0.109** | **0.109** | 3,000,000 | 3,000,000 | **3.55** | 3.79 | **3.50** | 8.10 | **2.31×** |
| **absgrad & antialiased** | **29.37** | 29.25 | **0.887** | 0.884 | 0.116 | **0.115** | 2,459,603 | 2,396,249 | **2.53** | 3.62 | **2.32** | 6.08 | **2.62×** |
| **mcmc & antialiased** | **29.51** | 29.46 | **0.883** | 0.881 | 0.133 | **0.132** | 1,000,000 | 1,000,000 | **1.24** | 1.34 | **1.87** | 4.36 | **2.33×** |

#### 2DGS（30k，同卡 RTX 5090 对照 `gsplat 1.6.0`）

| Configuration | Method | PSNR ↑ | SSIM ↑ | LPIPS (alex) ↓ | Train Mem (GB) ↓ | Train Time ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| No Regularization | `inria-30k` *(RTX 4090, 历史 JPG)* | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s |
| No Regularization | `gsplat 1.6.0-30k` *(RTX 5090, PNG)* | **29.04** | 0.871 | **0.133** | 3.44 | 7m26s *(446.2 s)* |
| **No Regularization** | **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | 29.02 | **0.874** | 0.135 | **2.54** *(-26.2%)* | **3m05s *(2.42×)*** |
| Normal + Distortion Reg | `inria-30k` *(RTX 4090, 历史 JPG)* | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s |
| Normal + Distortion Reg | `gsplat 1.6.0-30k` *(RTX 5090, PNG)*\* | 8.54\* | 0.022\* | 0.976\* | 1.61\* | 4m29s\* |
| **Normal + Distortion Reg** | **`splatax v0.1.1-30k` *(RTX 5090, PNG)*** | **28.71** | **0.871** | **0.138** | **2.61** | **3m12s *(191.8 s)*** |

> \* 上游 `gsplat 1.6.0`（`512d366`）在开启 `--normal_loss --dist_loss` 时 7 个场景均于 1,000–2,000 步间发散至 `5.70–11.41 dB`（此时权重仍为 `0.0`），同环境 `2dgs_noreg` 正常收敛。

### 端到端 `Trainer` 单步训练（1280×720，同卡 RTX 5090）

| 模式与场景规模 | 训练阶段 | `gsplat 1.6.0` (`med`) | Pallas `v0.1.1` (`min / med`) | CuTe `v0.1.1` (`med`) | Pallas 加速比 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `2dgs`（100k 高斯面元） | `step=6` (SH0)\* | `8.571 ms` (117/s) | **`2.812 / 3.029 ms`** (330/s) | `3.182 ms` (314/s) | **2.83×** |
| `2dgs`（100k 高斯面元） | `step=3001` (SH3 稳态) | `8.559 ms` (117/s) | **`1.864 / 1.949 ms`** (513/s) | `2.076 ms` (482/s) | **4.39×** |
| `3dgs`（300k 高斯点） | `step=6` (SH0)\* | `5.295 ms` (189/s) | **`1.667 / 1.741 ms`** (574/s) | `1.879 ms` (532/s) | **3.04×** |
| `3dgs`（300k 高斯点） | `step=3001` (SH3 稳态) | `5.328 ms` (188/s) | **`1.449 / 1.499 ms`** (667/s) | `1.549 ms` (646/s) | **3.55×** |
| `3dgut / Eval3D`（100k） | `step=6` (SH0)\* | `7.362 ms` (136/s) | **`3.288 / 3.405 ms`** (294/s) | `3.688 ms` (271/s) | **2.16×** |
| `3dgut / Eval3D`（100k） | `step=3001` (SH3 稳态) | `7.379 ms` (136/s) | **`1.927 / 2.069 ms`** (483/s) | `2.308 ms` (433/s) | **3.57×** |

> \* `step=6` 下 `adam_bias_correction=True`（`t=7`）将早期 LR 缩放约 `0.16×`，预热期合成高斯收缩更慢、保留更多交点；稳态 `step=3001` 与 `fd76720` 一致（3DGS `1.499` vs `1.490 ms`）。

### 核心算子微基准测试（300k @ 720p，`4.17M` 相交对，同卡 RTX 5090）

| 算子与工作负载 | `gsplat 1.6.0` | Pallas `v0.1.1` | CuTe `v0.1.1` | vs `gsplat 1.6` |
| :--- | ---: | ---: | ---: | ---: |
| `SH3`（`300k`）· 前向 / 前+反向 | **`0.025 / 0.150 ms`** | `0.065 / 0.154 ms` | `0.066 / 0.156 ms` | `0.39× / 0.97×` |
| `3DGS Rasterizer`（`c=3`）· 前向 / 前+反向 | `0.204 / 1.141 ms` | **`0.150 / 0.397 ms`** | `0.179 / 0.428 ms` | **1.37× / 2.88×** |
| `3DGS Rasterizer`（`c=4`）· 前向 / 前+反向 | `0.215 / 1.232 ms` | **`0.151 / 0.414 ms`** | `0.186 / 0.455 ms` | **1.43× / 2.98×** |
| `isect_tiles`（`4.17M` 相交对）· `med` | `0.361 ms` | `0.196 ms` | **`0.194 ms`** | **1.84×** |
| `Fused L1+SSIM`（`720p`, `f32 / u8`）· `med` | `0.280 ms` / — | `0.111 / 0.110 ms` | **`0.106 / 0.103 ms`** | **2.53×** |
| `Fused L1+SSIM`（`1080p`, `f32 / u8`）· `med` | `0.657 ms` / — | `0.194 / 0.197 ms` | **`0.190 / 0.188 ms`** | **3.38×** |

快速运行训练评估、可复现基准测试与内置性能剖析：

```bash
# COLMAP 数据集训练（含场景归一化、验证集划分、指数衰减、Orbax 断点与 PLY 导出）
uv run splatax-train /path/to/colmap --mode 3dgs --strategy mcmc --normalize --test-every 8 \
  --means-lr-final 1.6e-6 --checkpoint-dir results/ckpts --output splats.ply

# 可复现吞吐 / 推理微基准与完整 Mip-NeRF 360 评测套件
uv run python examples/benchmarks/bench_throughput.py --quick
uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 200
uv run python examples/benchmarks/eval_m360.py --mode run-configs --configs default --data-root /path/to/MipNerf360

# 查看内置性能剖析工具选项
uv run splatax-profile --help
```

## 快速上手

### 可微渲染（`@jax.jit`）

```python
import jax
from splatax import rasterization, rasterization_2dgs

@jax.jit
def render_3dgs(means, quats, scales, opacities, colors, viewmats, Ks):
    return rasterization(
        means=means,          # [N, 3]
        quats=quats,          # [N, 4] wxyz
        scales=scales,        # [N, 3]
        opacities=opacities,  # [N]
        colors=colors,        # [N, 3], [N, K, 3], or (sh0, shN)
        viewmats=viewmats,    # [C, 4, 4]
        Ks=Ks,                # [C, 3, 3]
        width=1280,
        height=720,
        sh_degree=3,
        packed=False,
        render_mode="RGB+ED",
    )
# 2DGS 请调用 `rasterization_2dgs(...)`；3DGUT 请设置 `with_ut=True, with_eval3d=True`。
```

### 端到端零拷贝训练（`Trainer`）

```python
from splatax.training import TrainConfig, Trainer, create_splats_from_points

scene = create_splats_from_points(points, colors, sh_degree=3)
config = TrainConfig(mode="3dgs", sh_degree=3, max_steps=30_000, use_bucketing=True)
trainer = Trainer(scene, config=config)

stats = trainer.train_step(step=0, viewmats=viewmats, Ks=Ks, target_rgb=target_rgb)
```

## 示例

我们在 [`examples/`](examples/) 目录下提供了一组开箱即用的自包含脚本（支持真实数据集或在省略数据路径时自动回退至合成场景）：

- **[COLMAP 3DGS / 3DGUT 多视角训练](examples/simple_trainer.py)**：支持全模型 `ColmapParser`、Bilateral Grid 外观补偿、指数学习率衰减、Orbax 断点续训、`DefaultStrategy` / `MCMCStrategy` 与 PNG 压缩导出。
- **[2DGS 表面面元训练](examples/simple_trainer_2dgs.py)**：面向几何表面重建的 2DGS 训练管线。
- **[NCore v4 与自动驾驶多相机 / LiDAR 训练](examples/av_trainer.py)**：支持 NCore v4 F-Theta 3DGUT 多相机、原生 LiDAR 滚动快门距离监督（`--lidar-render`）、天空与动态掩码、MCMC、PandaSet NPZ 以及检查点评估（`--ckpt`）；也可在 [examples/simple_trainer.py](examples/simple_trainer.py) 中通过 `--data_type ncore` 加载 NCore 场景。
- **[2D 图像高斯拟合](examples/image_fitting.py)**：使用 3DGS 或 2DGS 拟合单张二维图像。
- **[动态 4DGS 手术场景重建（G-SHARP）](examples/dynamic_surgical_trainer.py)**：支持真实 EndoNeRF（`--data_dir`）与合成回退的粗-精两阶段时空形变场训练。
- **[可复现吞吐与数据集基准套件](examples/benchmarks/)**：包含 [bench_throughput.py](examples/benchmarks/bench_throughput.py)（核函数 / Trainer / 压缩推理微基准）、[bench_dataset.py](examples/benchmarks/bench_dataset.py)（单/多场景 COLMAP 与 Orbax 断点基准）与 [eval_m360.py](examples/benchmarks/eval_m360.py)（一键复现 [docs/eval.md](docs/eval.md) 全部 70 组 Mip-NeRF 360 3DGS/消融/2DGS 评测表）。
- **[压缩推理渲染示例](examples/sample_inference.py)**：演示 `Stage`、`GaussianInferenceScene` 与 `GaussianInferenceRenderer` 的 `none` / `32b` / `16b` SH3 推理。
- **[交互式 Viser 可视化查看器](examples/simple_viewer.py)**：统一支持 `3dgs`、`2dgs`、`3dgut` 与 `inference` 四种实时渲染模式。

```bash
# COLMAP 3DGS / Bilateral Grid 训练
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid

# 2DGS 训练 & 2D 图像拟合
uv run python examples/simple_trainer_2dgs.py --max_steps 500
uv run python examples/image_fitting.py --model_type 3dgs

# NCore v4 多相机 + 原生 LiDAR 渲染监督 + MCMC 自动驾驶训练
uv run python examples/av_trainer.py \
  --scene /path/to/ncore_scene/meta.json \
  --downscale 4 --max-steps 30000 \
  --mcmc --cap-max 1000000 \
  --lidar-render --lidar-render-subsample 16 --lidar-render-weight 0.5 \
  --result-dir results/av_ncore

# NCore v4 通过 simple_trainer.py 训练
uv run python examples/simple_trainer.py \
  --data_type ncore --data_dir /path/to/ncore_scene/meta.json \
  --ncore_camera_ids camera_front --with_ut --with_eval3d

# 动态 4DGS 与交互式查看器
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode 3dgs
uv run splatax-view /path/to/splats.ply --scene /path/to/colmap
```

## 压缩推理渲染

`splatax` 在 `splatax.experimental` 中提供面向低延迟部署的纯推理渲染路径（参考 [HiGS](https://research.nvidia.com/labs/sil/projects/higs/) 思想）。推理管线将场景打包为平面化 FP32 坐标、紧凑 FP16 `(quat, scale, opacity)` 与可缓存的原生 FP16 / `32b` / `16b` YCoCg SH3 码流，在 Pallas Mosaic GPU 与 CuTe DSL 寄存器内直接完成零解包评估（跳过视锥外与低权重高斯的 SH 读取），在 `tile_size=8` 下自动启用 `16×16` 宏瓦片 → `4×(8×8)` 子瓦片两级精确凸二次裁剪与分 warp 提前终止，并由光栅化器直接写出 FP16 RGBT 帧缓冲：

```python
from splatax.scene import GaussianInferenceScene
from splatax.experimental.render import GaussianInferenceRenderer

inf_scene = GaussianInferenceScene.from_gaussian_tensors(
    means=means, quats=quats, scales=scales, opacities=opacities,
    colors=sh_coeffs, sh_degree=3, sh_compression="32b", id="scene",
)

with GaussianInferenceRenderer(inf_scene, tile_size=16) as renderer:
    frame = renderer.render(viewmat=viewmat, K=K, width=1280, height=720).frame  # [1, H, W, 4] fp16 RGBT
```

可通过 [examples/sample_inference.py](examples/sample_inference.py) 对比压缩模式，或在 [examples/simple_viewer.py](examples/simple_viewer.py) 中通过 `--mode inference --sh_compression 32b` 实时交互查看：

```bash
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/simple_viewer.py --ply /path/to/splats.ply --mode inference --sh_compression 32b
```

| 场景与分辨率（RTX 5090） | 后端 | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | :--- | ---: | ---: | ---: |
| `300k` · 1280×720 (`ts=16`) | `pallas` | **0.315 ms (3,171 FPS)** | **0.310 ms (3,226 FPS)** | **0.305 ms (3,278 FPS)** |
| `300k` · 1280×720 (`ts=16`) | `cute` | 0.360 ms (2,778 FPS) | 0.347 ms (2,879 FPS) | 0.344 ms (2,907 FPS) |
| `300k` · 1280×720 (`ts=16`) | `gsplat 1.6` | 0.347 ms (2,883 FPS) | 0.345 ms (2,899 FPS) | 0.342 ms (2,925 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `pallas` | 0.454 ms (2,205 FPS) | 0.443 ms (2,256 FPS) | 0.440 ms (2,274 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `cute` | 0.507 ms (1,971 FPS) | 0.493 ms (2,028 FPS) | 0.497 ms (2,012 FPS) |
| `300k` · 1920×1080 (`ts=16`) | `gsplat 1.6` | **0.395 ms (2,529 FPS)** | **0.393 ms (2,547 FPS)** | **0.391 ms (2,558 FPS)** |
| `1M` · 1280×720 (`ts=16`) | `pallas` | **0.609 ms (1,643 FPS)** | **0.572 ms (1,749 FPS)** | **0.560 ms (1,785 FPS)** |
| `1M` · 1280×720 (`ts=16`) | `cute` | 0.647 ms (1,545 FPS) | 0.605 ms (1,653 FPS) | 0.603 ms (1,659 FPS) |
| `1M` · 1280×720 (`ts=16`) | `gsplat 1.6` | 0.817 ms (1,224 FPS) | 0.783 ms (1,277 FPS) | 0.763 ms (1,311 FPS) |
| `1M` · 1280×720 (`ts=8`) | `pallas` | **0.584 ms (1,712 FPS)** | **0.555 ms (1,802 FPS)** | **0.542 ms (1,844 FPS)** |
| `1M` · 1280×720 (`ts=8`) | `cute` | 0.624 ms (1,601 FPS) | 0.590 ms (1,696 FPS) | 0.577 ms (1,732 FPS) |
| `1M` · 1280×720 (`ts=8`) | `gsplat 1.6` | 0.626 ms (1,598 FPS) | 0.580 ms (1,726 FPS) | 0.557 ms (1,794 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `pallas` | 0.984 ms (1,016 FPS) | 0.930 ms (1,075 FPS) | 0.967 ms (1,034 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `cute` | 1.077 ms (929 FPS) | 1.003 ms (998 FPS) | 1.041 ms (960 FPS) |
| `1M` · 1920×1080 (`ts=8`) | `gsplat 1.6` | **0.898 ms (1,114 FPS)** | **0.856 ms (1,168 FPS)** | **0.843 ms (1,186 FPS)** |

> 完整 8 组分辨率/`tile_size` 及 `gsplat 1.6.0` `rasterization()` 基线（`1M@1080p` `269 FPS`，`splatax` 快 **3.77×**）见 [docs/source/tests/profile.rst](docs/source/tests/profile.rst)。

## 架构总览与测试

| 分层 | 核心模块 | 主要能力 |
| :--- | :--- | :--- |
| **核心渲染与参考实现** | `splatax.rendering`, `splatax._ops`, `splatax._impl`, `splatax.cuda` | 2DGS、3DGS、3DGUT / Eval3D、旋转 LiDAR、多卡 `distributed=True`、稀疏瓦片与贡献高斯 ID 查询、`gsplat.cuda` 兼容垫片层 |
| **Pallas Mosaic GPU 核函数** | `splatax.pallas` | 第一优先级完整 GPU 后端（Hopper / Blackwell `sm_90+`）：基于 `jax.experimental.pallas.mosaic_gpu` 独立覆盖全部算子（密集/`packed` 2DGS/3DGS 与全相机 UT 投影、FP32/FP16/BF16 SH、AccuTile + 基数排序、3DGS/2DGS/Eval3D/LiDAR/稀疏与贡献 ID 光栅化与查询、融合 L1+SSIM、融合 SH 反向 `SelectiveAdam` 及 HiGS 零解包压缩推理） |
| **CuTe DSL GPU 核函数** | `splatax.kernels` | 第二优先级完整 GPU 后端（兼容前 Hopper 旧架构 GPU）：与 Pallas 100% 算子对等（密集/`packed` 2DGS/3DGS 与全相机 UT 融合投影、FP32/FP16/BF16 分阶 SH、AccuTile + 向量化基数排序、3DGS/2DGS/Eval3D/LiDAR/稀疏与贡献 ID 核函数、融合 L1+SSIM、6 张量融合 `SelectiveAdam`、HiGS 两级零解包压缩推理） |
| **训练、优化与数据管线** | `splatax.training`, `splatax.strategy`, `splatax.optimizers`, `splatax.losses`, `splatax.metrics`, `splatax.io_manager` | Flax NNX 零拷贝 `Trainer`（LRU JIT 缓存、异步 `grain`、`means_lr` 衰减、`pose_opt`、`BilateralGrid`/`PPISP`、PSNR/SSIM/LPIPS 评估、Orbax 断点）、容量分桶 `BucketedSplats`、全模型 COLMAP / EndoNeRF / NVIDIA NCore v4 加载 |
| **场景、传感器与扩展生态** | `splatax.scene`, `splatax.stage`, `splatax.sensors`, `splatax.geometry`, `splatax.experimental`, `splatax.contrib.dynamic`, `splatax.viewer`, `splatax.profile` | `GaussianScene` / `Stage`、`GaussianInferenceRenderer`、SE(3) 几何与相机/LiDAR 模型、PLY/SPLAT/PNG 导出与压缩、Viser 查看器、动态 4DGS（G-SHARP）与性能剖析 |

```bash
# 全量 GPU + CuTe DSL + Pallas Mosaic GPU 测试套件（共 262 项，含多步收敛、端到端示例冒烟与分布式/vmap/shard_map 回归）
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q

# 纯 CPU 测试子集（共 127 项，零跳过，GitHub Actions CI 默认运行）
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

# 代码静态检查与格式化检查
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

## 贡献、引用与开源许可

欢迎通过 Issue 与 Pull Request 反馈问题、提出建议或贡献代码。

如果 `splatax` 对您的研究或工程项目有所帮助，也请同时引用上游 `gsplat` 论文：

```bibtex
@article{ye2025gsplat,
  title={gsplat: An open-source library for Gaussian splatting},
  author={Ye, Vickie and Li, Ruilong and Kerr, Justin and Turkulainen, Matias and Yi, Brent and Pan, Zhuoyang and Seiskari, Otto and Ye, Jianbo and Hu, Jeffrey and Tancik, Matthew and Angjoo Kanazawa},
  journal={Journal of Machine Learning Research},
  volume={26},
  number={34},
  pages={1--17},
  year={2025}
}
```

本项目基于 **[Apache-2.0](LICENSE)** 协议开源，部分设计与实现衍生自上游 [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0) 与 LiteGS `fused_ssim` (MIT)。
