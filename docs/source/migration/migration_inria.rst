从 ``diff-gaussian-rasterization`` 迁移
========================================

.. currentmodule:: splatax

``splatax`` 提供与原版 Inria `diff-gaussian-rasterization <https://github.com/graphdeco-inria/diff-gaussian-rasterization>`_ 约定兼容的封装接口，便于既有研究代码库以极低改动成本迁移至 JAX、Pallas Mosaic GPU 与 CuTe DSL。

Inria 兼容封装函数
------------------

* :func:`rasterization_inria_wrapper` —— 接收标准 3DGS 输入参数，遵循 ``diff-gaussian-rasterization`` 的投影与着色约定，底层调度至 ``splatax`` 加速后端。
* :func:`rasterization_2dgs_inria_wrapper` —— 面向 2D Gaussian Splatting :cite:p:`huang20242dgs` 的对应封装接口。

迁移至 ``splatax`` 的收益
-------------------------

* **峰值显存最高降低 66%**：在 Mip-NeRF 360 默认 30k 步评测中，``splatax v0.1.1`` 平均峰值显存仅 **3.00 GB**，较同卡 ``gsplat 1.6.0``\ （4.61 GB）降 **35.0%**、较 Inria 3DGS\ （8.95 GB）降 **66%**\ （详见 :doc:`../tests/eval`）。
* **纯 Python + JAX 端到端栈**：无需编译 C++ / NVCC 扩展轮子；Pallas Mosaic GPU（Hopper / Blackwell ``sm_90+`` 自动启用）与 NVIDIA CUTLASS CuTe DSL（更早 NVIDIA GPU 自动启用）各自提供完整独立算子集，并配套纯 JAX 的 CPU / ``float64`` 参考后端。
* **更丰富的原生特性**：内置批量多相机渲染、稀疏打包相交、N 维特征渲染、3DGS-MCMC、AbsGS、Mip-Splatting 抗锯齿、3DGUT 畸变 / 卷帘快门相机、旋转激光雷达以及多卡分布式渲染。
