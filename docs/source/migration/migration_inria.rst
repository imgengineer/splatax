从 ``diff-gaussian-rasterization`` 迁移
========================================

.. currentmodule:: splatax

``splatax`` 提供与原版 Inria `diff-gaussian-rasterization <https://github.com/graphdeco-inria/diff-gaussian-rasterization>`_ 约定兼容的封装接口，便于既有研究代码库以较少的改动迁移至 JAX、Pallas Mosaic GPU 与 CuTe DSL。

Inria 兼容封装函数
------------------

* :func:`rasterization_inria_wrapper` —— 接收标准 3DGS 输入参数，遵循 ``diff-gaussian-rasterization`` 的投影与着色约定，底层调度至 ``splatax`` 加速后端。
* :func:`rasterization_2dgs_inria_wrapper` —— 面向 2D 高斯泼溅 :cite:p:`huang20242dgs` 的对应封装接口。

迁移至 ``splatax`` 的收益
-------------------------

* **峰值显存最高降低 65.9%**：在 Mip-NeRF 360 默认 30k 步评测中，``splatax v0.1.3`` 的平均峰值显存为 **3.05 GB**，较同一 GPU 上的 ``gsplat 1.6.0``\ （4.61 GB）降低 **33.8%**，较 Inria 3DGS\ （8.95 GB）降低 **65.9%**\ （详见 :doc:`../tests/eval`）。
* **纯 Python + JAX 端到端栈**：无需编译 C++ / NVCC 扩展；Pallas Mosaic GPU（Hopper / Blackwell ``sm_90+`` 上自动启用）与 NVIDIA CUTLASS CuTe DSL（Hopper 之前的 NVIDIA GPU 上自动启用）各自提供完整、独立的算子集，并配套纯 JAX 的 CPU / ``float64`` 参考后端。
* **更丰富的原生特性**：内置批量多相机渲染、稀疏打包相交、N 维特征渲染、3DGS-MCMC、AbsGS、Mip-Splatting 抗锯齿、3DGUT 畸变 / 卷帘快门相机、旋转式激光雷达以及多卡分布式渲染。
