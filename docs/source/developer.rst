.. _developer_guide:

架构与开发指南
==============

``splatax`` 采用 Apache License 2.0 许可证，源代码托管在 `GitHub <https://github.com/imgengineer/splatax>`_，问题与功能建议请提交到 `GitHub Issues <https://github.com/imgengineer/splatax/issues>`_。拉取请求的流程与检查清单见仓库根目录的 ``CONTRIBUTING.md``，社区准则见 ``CODE_OF_CONDUCT.md``。

目录结构
--------

库的代码位于 ``src/splatax/``，按 JAX 与 Flax 的方式组织：公开的包从私有模块（``_name.py``）导出名称，``_src`` 存放它们共用的部分。

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 包
     - 内容
   * - ``gaussians.py``, ``cameras.py``
     - 其他部分所依据的 pytree：``Gaussians``、``ActivatedGaussians``、``Cameras``，以及镜头、快门与激光雷达的描述。
   * - ``rendering/``
     - 用于 3DGS、2DGS 与 3DGUT 的 ``render`` 及其设置 ``RenderConfig``，以及它自身的编译与（瓦片，高斯）相交对的显存（``_capacity.py``）。
   * - ``ops/``
     - 以独立函数提供的渲染步骤，以及对像素背后高斯的查询。
   * - ``inference/``
     - 紧凑格式的高斯及其只有前向的渲染。
   * - ``train/``
     - ``TrainState``、编译好的训练步（``_step.py``）、两步之间的改动（``_refine.py``）、检查点、训练循环与 ``splatax-train``。
   * - ``densify/``, ``optim/``
     - 致密化策略、填充，以及 Optax 变换 ``selective_adam``。
   * - ``losses/``, ``metrics/``, ``nn/``
     - 损失函数、图像指标与 Flax NNX 模块。
   * - ``data/``, ``io/``
     - COLMAP、EndoNeRF 与 NVIDIA NCore v4 数据，以及高斯的文件读写。
   * - ``geometry/``, ``sensors/``
     - 四元数、刚体变换，以及相机与旋转式激光雷达的投影。
   * - ``_src/ops/``
     - 为每个算子选择后端（规则见 ``_src/backend.py``）。
   * - ``_src/pure_jax/``
     - 纯 JAX 实现，是另外两个后端的参考。
   * - ``_src/pallas/``
     - 面向 Hopper 与 Blackwell（``sm_90+``）的 Pallas Mosaic GPU 核函数。
   * - ``_src/cute/``
     - 面向更早的 NVIDIA GPU 的 CuTe DSL 核函数。

原则
----

- **pytree 与纯函数。** 数据放在不可变的 pytree 中（``flax.struct.PyTreeNode`` 或具名元组），设置放在冻结的 dataclass 中，可作为 ``jax.jit`` 的静态参数。函数返回新的值，不修改参数。对取值的检查应写在 ``validate`` 方法中，因为 JAX 也会用数组以外的对象构造 pytree。
- **静态形状。** 如果中间数组的大小取决于具体数值，就预留固定的大小，并返回实际所需的大小，如 ``render`` 的 ``overflow``。不得悄悄丢弃任何内容。
- **显存。** 训练中编译好的函数会接管被替换的数组，大数组逐个替换，因此任何一步都不会同时占用两份模型。
- **一次只用一个后端。** 两个 GPU 后端都实现了全部算子，``auto`` 不会混用它们。

添加算子
--------

1. 在 ``_src/pure_jax/`` 中编写纯 JAX 版本；如果前向计算的自动求导较慢或不稳定，使用 ``jax.custom_vjp``。
2. 在 ``_src/pallas/`` 与 ``_src/cute/`` 中编写核函数，并在 ``_src/ops/`` 中选择后端。
3. 将数值与梯度同纯 JAX 版本对比，适用时再与 ``float64`` 有限差分对比，并在 ``jax.vmap`` 与 ``jax.shard_map`` 中测试。
4. 从公开的包中导出，并加入 ``docs/source/apis/`` 与 ``docs/source_en/apis/`` 的 API 参考。``tests/test_api_docs_coverage.py`` 会检查这一点。

致密化策略是冻结的 dataclass，如 :class:`splatax.densify.DefaultStrategy`：``init`` 返回统计量，``accumulate`` 在 ``jax.jit`` 中累加一步的统计量，``refine`` 返回增删后的高斯。大部分工作由 :mod:`splatax.densify` 的算子完成。

性能
----

编译好的训练步是一个程序，其中投影、光栅化、损失与优化器的核函数共用数据。改动不应使它变慢。请在空闲的 GPU 上比较改动前后的：

- 编译出的程序。如果重构既没有改变优化后的 HLO，也没有改变核函数，就不需要测量。
- ``examples/benchmarks/bench_throughput.py``，见 :ref:`profiling`，
- ``examples/benchmarks/eval_m360.py``：训练耗时、显存峰值与画质。

XLA 会通过实测耗时选择部分 GPU 算法，因此同一个程序两次编译的舍入结果可能不同。对比 ``deterministic=True`` 的训练时，用 ``XLA_FLAGS=--xla_gpu_autotune_level=0`` 关闭这一行为。

支持的平台与许可证
------------------

* **开源核心与 CPU 可移植性**：``splatax`` 采用 Apache License 2.0（见仓库根目录的 ``LICENSE``）。CuTe 融合 L1+SSIM 损失移植代码的 MIT 许可声明位于 ``src/splatax/_src/cute/LICENSE.fused_ssim``。所有核心 Python 依赖（JAX、Flax NNX、Optax、Grain、Orbax、SciPy、Viser 等）都是开源的；纯 JAX 后端（``SPLATAX_BACKEND=jax``）可在 Linux 与 macOS 的 CPU 上运行，不需要专有的 GPU 组件。
* **GPU 加速**：Linux 上的 GPU 加速需要 580 或更新版本的 NVIDIA 驱动与 CUDA 13 运行时（由 ``jax[cuda13]`` 提供）。可选的 CuTe DSL 后端还需要 ``nvidia-cutlass-dsl[cu13]``\ （附加依赖 ``cute``），它采用 NVIDIA 专有许可证。
* **SPDX 文件头**：所有纳入版本控制的 Python 源文件都必须以 ``SPDX-FileCopyrightText`` 与 ``SPDX-License-Identifier: Apache-2.0`` 开头（由 GitHub Actions CI 检查）。只接受与 Apache-2.0 兼容、经 OSI 认可的许可证，不接受限制商业用途的第三方代码。

开发环境、测试与文档构建
------------------------

.. code-block:: bash

   # 安装开发与文档依赖（Linux + CUDA 13；GPU 测试需要 CuTe DSL 后端）
   uv sync --extra cute --group dev --group docs

   # 静态检查与格式检查
   uv run ruff check src tests examples
   uv run ruff format --check src tests examples

   # CPU 测试子集与公开 API 的文档覆盖检查
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q --cov=splatax --cov-branch
   JAX_PLATFORMS=cpu uv run pytest tests/test_api_docs_coverage.py -q

   # 完整的 GPU 测试（需要 CUDA GPU）
   XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch

   # 严格构建两种语言的 Sphinx 文档（警告视为错误）
   JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source docs/_build/html -W --keep-going
   JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source_en docs/_build/html/en -W --keep-going

生成干净的源码归档
------------------

GitHub Actions CI 会运行 ``uv lock --check``，并检查 ``uv build`` 生成的发行包：其中应包含 ``LICENSE`` 与 ``src/splatax/_src/cute/LICENSE.fused_ssim``，且没有多余的文件（``.git``、``__pycache__``、``.DS_Store`` 或 ``._*``）。要为某个发布标签生成干净的完整源码归档（适合学术存档），运行：

.. code-block:: bash

   git archive --format=tar.gz --prefix=splatax-0.1.10/ v0.1.10 -o splatax-0.1.10.tar.gz

引用
----

机器可读的引用信息（Citation File Format 1.2.0）见仓库根目录的 ``CITATION.cff``。
