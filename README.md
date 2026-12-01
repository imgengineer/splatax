<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/splatax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/splatax-logo.svg">
  <img alt="splatax" src="assets/splatax-logo.svg" width="520">
</picture>

**基于 JAX、Flax NNX、NVIDIA CUTLASS CuTe DSL 与 Pallas Mosaic GPU 的高性能 [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.6.0) 完整实现。**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX 0.12.1+" src="https://img.shields.io/badge/JAX-0.12.1%2B-334155?style=flat-square&labelColor=0F172A">
  <img alt="CuTe DSL 4.8+" src="https://img.shields.io/badge/CuTe%20DSL-4.8%2B%20(CUDA%2013)-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A">
</p>

**简体中文** | [English](README_EN.md)

</div>

---

`splatax` 与上游 `gsplat 1.6.0` 保持直接替换级 API 一致性，全面覆盖 **2DGS**、**3DGS**、**3DGUT / Eval3D**、**动态 4DGS** 与 **旋转激光雷达（Spinning LiDAR）**，并原生支持 **多卡分布式渲染** 与 **零解包压缩推理** —— 底层通过 `@jax.jit` 统一调度定制 **CuTe DSL** 与 **Pallas Mosaic GPU** 高性能核函数，并提供精确的纯 JAX 参考后端用于 CPU 与跨平台可移植执行。

---

## 核心特性

- **对齐 `gsplat 1.6.0` 的完整 API** — 提供 `rasterization`、`rasterization_2dgs`、`fully_fused_projection*`、`spherical_harmonics`、`isect_tiles`、`DefaultStrategy`、`MCMCStrategy`、`SelectiveAdam`、`Stage`、`GaussianScene`、`GaussianInferenceRenderer`、`splatax.profile` 以及 `splatax.cuda` 兼容垫片层。
- **三层执行后端调度（`CuTe DSL → Pallas Mosaic GPU → Pure JAX`）** — 可通过环境变量 `SPLATAX_BACKEND=auto|cute|pallas|jax` 精确控制：
  - **Priority 1 — CuTe DSL（`splatax.kernels`，`nvidia-cutlass-dsl >= 4.8.0`）**：涵盖 AoS 属性打包、双缓冲 `cp.async` 异步预取、多像素（`2×2` quad / 单线程双像素）光栅化器与 `half2` warp 级归约 + 并行 SMEM 梯度回写、32 行合并访存球谐评估、128-bit 向量化基数排序（Radix Pair Sort）、80 寄存器流式 L1+SSIM 损失、6 张量融合 `SelectiveAdam` 训练尾部内核，以及零解包 FP16 / 32B / 16B 压缩推理。
  - **Priority 2 — Pallas Mosaic GPU（`splatax.pallas`，基于 `jax.experimental.pallas.mosaic_gpu`）**：完整实现投影、SH、AccuTile Tile 相交与排序、分块预取流水化 2DGS/3DGS/Eval3D 光栅化器、融合 L1+SSIM 与融合 `SelectiveAdam` 的前向及解析反向 GPU 回退套件。
  - **Priority 3 — Pure JAX（`splatax._impl`）**：与参考实现逐项对齐的纯 JAX 后端，支持 CPU、双精度 `float64` 及非 CUDA 环境。
- **零拷贝 `@jax.jit` 训练闭环** — `Trainer` 借助 `donate_argnums` 实现参数与优化器动量就地更新（`ENTRY_copy=0`），结合容量分桶（`use_bucketing=True`）与可见性门控 SH/优化器执行，显著降低步间显存与编译抖动。
- **严格数值等价性** — 相比上游 `gsplat 1.6.0`（300k 高斯 @ 720p），前向 RGB MAE 为 `6.3e-8`、Alpha MAE 为 `1.1e-9`，并持续在 CuTe DSL、Pallas Mosaic GPU 与纯 JAX 三套后端间交叉验证通过。

---

## 性能基准（NVIDIA RTX 5090, `sm_120a`）

测试环境：空闲 RTX 5090（`Python 3.12`、`jax[cuda13] >= 0.12.1`、`flax >= 0.12.12`、`nvidia-cutlass-dsl[cu13] >= 4.8.0`、`tile_size=16`、`SH degree=3`）：

### 端到端 `Trainer` 单步训练（L1 + SSIM + 融合 6 张量 `SelectiveAdam` + Strategy 统计，1280×720）

| 模式与场景规模 | 训练阶段 | CuTe DSL (`min / med`) | Pallas Mosaic GPU (`min / med`) | CuTe 吞吐 (`med`) |
| :--- | :--- | ---: | ---: | ---: |
| `2dgs`（100k 高斯面元） | `step=6` (SH0) | `2.728 / 2.801 ms` | `3.377 / 3.457 ms` | **357 step/s** |
| `2dgs`（100k 高斯面元） | `step=3001` (SH3 稳态) | `2.800 / 2.878 ms` | `3.219 / 3.311 ms` | **348 step/s** |
| `3dgs`（300k 高斯点） | `step=6` (SH0) | `1.699 / 1.737 ms` | `1.915 / 2.060 ms` | **576 step/s** |
| `3dgs`（300k 高斯点） | `step=3001` (SH3 稳态) | **`1.547 / 1.602 ms`** | `1.677 / 1.777 ms` | **624 step/s** |
| `3dgut / Eval3D`（100k 高斯点） | `step=6` (SH0) | `2.550 / 2.616 ms` | `3.525 / 3.652 ms` | **382 step/s** |
| `3dgut / Eval3D`（100k 高斯点） | `step=3001` (SH3 稳态) | **`2.333 / 2.431 ms`** | `3.185 / 3.325 ms` | **411 step/s** |

### 核心算子微基准测试（空闲 RTX 5090）

| 算子与工作负载 | CuTe DSL | Pallas Mosaic GPU | 说明 |
| :--- | ---: | ---: | :--- |
| `SH3`（`300k`）· 前向 / 前+反向 | `0.062 / 0.116 ms` | `0.050 / 0.204 ms` | 32 行 SMEM 合并访存（`skip_shN=0.072 ms`） |
| `3DGS Rasterizer`（`300k` @ 720p, `c=3`）· 前向 / 前+反向 | `0.205 / 0.532 ms` | `0.224 / 0.628 ms` | 4.28M 相交对，2×2 quad + `half2` 归约 |
| `3DGS Rasterizer`（`300k` @ 720p, `c=4`）· 前向 / 前+反向 | `0.207 / 0.546 ms` | `0.228 / 0.677 ms` | 4 通道 RGBA 路径 |
| `Radix Pair Sort`（`720p`, `4.28M / 4.5M`）· 均匀 / 聚集 | `0.105 / 0.089 ms` | — | 128-bit `v4` 加载 + 48 寄存器融合 scatter |
| `Fused L1+SSIM`（`720p`, `f32 / u8`）· `med` | `0.107 / 0.111 ms` | `0.136 / 0.151 ms` | 80 寄存器、零 spill、流式 SMEM 计算 |
| `Fused L1+SSIM`（`1080p`, `f32 / u8`）· `med` | `0.207 / 0.208 ms` | `0.277 / 0.292 ms` | 支持核函数内直接归一化 `uint8` 图像 |

### 零解包压缩推理（`GaussianInferenceRenderer` → FP16 RGBT）

直接在寄存器内读取平面化 FP32 位置、打包的 FP16 `(quat, scale, opacity)` 以及原生 FP16 / 32B / 16B YCoCg SH3 码流（对视锥外与低权高斯跳过 SH 读取，并由光栅化器直接输出 FP16 RGBT）：

| 场景点数与分辨率 | `none` (FP16 SH3) | `32b` (32 B/Gaussian) | `16b` (16 B/Gaussian) |
| :--- | ---: | ---: | ---: |
| `300k` · 1280×720 (`tile_size=16`) | 0.392 ms (2,553 FPS) | 0.379 ms (2,637 FPS) | **0.378 ms (2,643 FPS)** |
| `300k` · 1920×1080 (`tile_size=16`) | 0.590 ms (1,696 FPS) | 0.581 ms (1,722 FPS) | **0.578 ms (1,729 FPS)** |
| `1M` · 1920×1080 (`tile_size=16`) | 1.009 ms (991 FPS) | 0.971 ms (1,030 FPS) | **0.964 ms (1,037 FPS)** |

---

## 架构总览

| 分层 | 核心模块 | 主要能力 |
| :--- | :--- | :--- |
| **核心渲染与参考实现** | `splatax.rendering`, `splatax._ops`, `splatax._impl`, `splatax.cuda` | 2DGS（法线、中值深度、畸变损失）、3DGS、3DGUT / Eval3D（针孔、正交、鱼眼、F-Theta、风挡畸变、卷帘快门）、旋转 LiDAR、多卡 `distributed=True`、稀疏与贡献高斯索引查询 |
| **CuTe DSL GPU 核函数** | `splatax.kernels` | 第一优先级 GPU 后端：2DGS/3DGS/UT 融合投影、分阶 SH (0–4)、AccuTile + 向量化基数排序、2DGS/3DGS/Eval3D 分块光栅化器、融合 L1+SSIM、6 张量融合 `SelectiveAdam`、零解包压缩推理 |
| **Pallas Mosaic GPU 回退层** | `splatax.pallas` (`_mgpu.py`) | 基于 `jax.experimental.pallas.mosaic_gpu` 的第二优先级 GPU 后端：覆盖投影、SH、AccuTile 相交与排序、分块预取流水化 2DGS/3DGS/Eval3D 光栅化器、融合 L1+SSIM 与 `SelectiveAdam` 的完整前/反向实现 |
| **训练与优化器栈** | `splatax.training`, `splatax.strategy`, `splatax.optimizers`, `splatax.losses` | Flax NNX 零拷贝 `Trainer`、容量分桶（`BucketedSplats`）、`DefaultStrategy`、`MCMCStrategy`、Optax 风格 `SelectiveAdam`、`orbax-checkpoint` 检查点与 `grain` 数据管道 |
| **场景、传感器与扩展生态** | `splatax.scene`, `splatax.stage`, `splatax.sensors`, `splatax.geometry`, `splatax.experimental`, `splatax.contrib.dynamic`, `splatax.viewer`, `splatax.profile` | `GaussianScene` 与 `Stage`、`GaussianInferenceScene` / `GaussianInferenceRenderer`（32B & 16B YCoCg SH3）、SE(3) 几何与相机/LiDAR 模型、PLY/SPLAT/PNG 导出与压缩、Viser 交互可视化、动态 4DGS（`HexPlaneField`、`DeformNetwork`、`DynamicStrategy`） |

---

## 环境要求与安装

- **Python**：`>= 3.12`
- **GPU 依赖栈**：CUDA 13，配合 `jax[cuda13]>=0.12.1`、`flax>=0.12.12`、`grain>=0.2.19`、`orbax-checkpoint>=0.12.12` 与 `nvidia-cutlass-dsl[cu13]>=4.8.0`
- **纯 CPU 运行**：支持通过 `JAX_PLATFORMS=cpu` 在无 GPU 环境下运行（自动调度至 Pure JAX 参考后端）

```bash
git clone https://github.com/imgengineer/splatax.git
cd splatax

# 安装运行依赖
uv sync

# 安装包含测试与代码检查的开发依赖 (pytest, pytest-cov, ruff)
uv sync --group dev
```

---

## 快速上手

### 1. 可微渲染（`@jax.jit`）

```python
import jax
import jax.numpy as jnp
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

### 2. 端到端训练（`Trainer`）

```python
from splatax.training import TrainConfig, Trainer, create_splats_from_points

scene = create_splats_from_points(points, colors, sh_degree=3)
config = TrainConfig(mode="3dgs", sh_degree=3, max_steps=30_000, use_bucketing=True)
trainer = Trainer(scene, config=config)

stats = trainer.train_step(step=0, viewmats=viewmats, Ks=Ks, target_rgb=target_rgb)
```

### 3. 零解包压缩推理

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

### 4. CLI 工具与示例脚本

```bash
# 内置命令行工具
uv run splatax-train /path/to/colmap --mode 3dgs --strategy default --output splats.ply
uv run splatax-view splats.ply --scene /path/to/colmap
uv run splatax-profile --help

# 自包含示例脚本（支持合成数据回退或真实 COLMAP/PLY 数据集）
uv run python examples/image_fitting.py --model_type 3dgs
uv run python examples/simple_trainer.py --max_steps 500 --use_bilateral_grid
uv run python examples/simple_trainer_2dgs.py --max_steps 500
uv run python examples/sample_inference.py --sh_compression 32b
uv run python examples/simple_viewer.py --ply /path/to/splats.ply
uv run python examples/dynamic_surgical_trainer.py --coarse_steps 50 --fine_steps 200
```

---

## 后端选择、测试与代码规范

通过环境变量 `SPLATAX_BACKEND` 指定运行时执行后端：
- `auto` *（默认）*：在 CUDA 环境优先启用 CuTe DSL GPU 核函数；若 CUTLASS 不可用则自动回退到 Pallas Mosaic GPU 核函数；在 CPU、`float64` 或特化模式下使用纯 JAX。
- `cute`：强制使用 CuTe DSL GPU 核函数（若 CUDA / CUTLASS 不可用则报错）。
- `pallas`：强制使用 Pallas Mosaic GPU 核函数（若 Mosaic GPU 不可用则报错）。
- `jax`：全局强制使用纯 JAX 参考实现。

```bash
# 全量 GPU + CuTe DSL + Pallas Mosaic GPU 测试套件（共 129 项）
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q

# 便携纯 CPU 测试子集（共 67 项）
JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

# 代码静态检查与格式化检查
uv run ruff check src tests examples && uv run ruff format --check src tests examples
```

---

## 开源许可与致谢

本项目基于 **[Apache-2.0](LICENSE)** 协议开源，部分设计与实现衍生自上游 [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0) 与 LiteGS `fused_ssim` (MIT)。
