.. _developer_guide:

架构设计与贡献指南
==================

``splatax`` 采用 Apache License 2.0 开源协议，源代码托管于 `GitHub <https://github.com/imgengineer/splatax>`_，问题反馈与功能讨论通过 `GitHub Issues <https://github.com/imgengineer/splatax/issues>`_ 进行。完整的贡献流程与拉取请求检查表另见仓库根目录的 ``CONTRIBUTING.md``，社区行为准则见 ``CODE_OF_CONDUCT.md``。

代码分层与后端调度
------------------

核心源码位于 ``src/splatax/``，按职责划分为以下层次：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 包 / 模块
     - 职责
   * - ``rendering.py``、``cuda/``
     - 公开函数式渲染 API（3DGS、2DGS、3DGUT / Eval3D、旋转式激光雷达、稀疏瓦片查询与 ``distributed=True`` 多卡渲染），以及与 ``gsplat.cuda`` 兼容的接口封装。
   * - ``_ops/``
     - 后端互斥调度包（按职责拆分为 ``_backend.py``、``_projection.py``、``_isect.py``、``_rasterize.py`` 与 ``_queries.py``）。在 ``SPLATAX_BACKEND=auto`` 下按设备架构选择唯一 GPU 后端（``sm_90+`` 使用 ``pallas``，Hopper 之前 NVIDIA GPU 使用 ``cute``；CPU、``float64`` 与 GPU 核函数未覆盖的参数组合使用 ``jax``），不在两套 GPU 后端之间进行逐算子回退。
   * - ``_impl/``
     - 可移植的纯 JAX 参考实现，用于 CPU 执行、``float64`` 数值校验与参考 VJP 定义，不依赖任何专有 GPU 软件栈。
   * - ``pallas/``
     - 面向 Hopper / Blackwell（``sm_90+``）的独立 Pallas Mosaic GPU 后端（基于 ``jax.pallas.mosaic_gpu``），包含融合前/反向核函数、逐位确定性归约路径与 ``post_process.py`` 后处理核函数，并与 ``kernels/`` 保持对称模块布局（如 ``projection_2dgs.py``、``pair_sort.py`` 等）。
   * - ``kernels/``
     - 面向 Hopper 之前 NVIDIA GPU 的独立 CUTLASS CuTe DSL 后端，与 ``pallas/`` 保持模块布局与算子覆盖的完整对等（共享纯 Python/JAX 辅助函数位于 ``_backend_utils.py``）。
   * - ``training/``、``strategy/``、``optimizers/``、``losses.py``、``metrics.py``
     - Flax NNX 零拷贝 ``Trainer``、四分之一倍频容量分桶 ``BucketedSplats``、设备端致密化策略（``DefaultStrategy``、``MCMCStrategy``）、``SelectiveAdam``、融合 L1+SSIM 损失与评估指标。
   * - ``scene/``、``stage/``、``sensors/``、``geometry/``、``io_manager/``
     - 场景与舞台抽象、相机与旋转式激光雷达模型、SE(3) 几何算子，以及 COLMAP、EndoNeRF 与 NVIDIA NCore v4 数据加载器。
   * - ``experimental/``、``contrib/``
     - 零解包压缩推理渲染管线（``GaussianInferenceRenderer``）与动态 4DGS 扩展（``contrib.dynamic``）。

扩展新算子或致密化策略
----------------------

新增或修改可微算子时，建议遵循以下步骤：

1. 先在 ``src/splatax/_impl/`` 中实现纯 JAX 参考前向计算及（如需要）\ ``jax.custom_vjp`` 反向传播。
2. 在 ``src/splatax/pallas/`` 与 ``src/splatax/kernels/`` 中补充对应的 GPU 实现，并在 ``src/splatax/_ops/`` 中注册调度分支，保持两套 GPU 后端的完整对等覆盖。
3. 保证 ``@jax.jit`` 下的静态张量形状约定；若存在动态中间缓冲容量（如瓦片-高斯相交数），需显式上报溢出标志而非静默截断，并在追踪模式下对 ``packed=True`` 抛出明确的 ``ValueError``。
4. 在 ``tests/`` 中补充与纯 JAX 参考后端（以及必要的 ``float64`` 有限差分）的前/反向数值一致性测试，以及 ``jax.vmap`` / ``shard_map(check_vma=True)`` 回归测试。
5. 将公开符号加入所在模块的 ``__all__``，补充 docstring，并同步登记至 ``docs/source/apis/`` 与 ``docs/source_en/apis/``（由 ``tests/test_api_docs_coverage.py`` 自动检查）。

新增致密化策略时，继承 :class:`splatax.strategy.base.Strategy`，实现 ``initialize_state``、``check_sanity``、``step_pre_backward`` 与 ``step_post_backward``，确保冻结参数（``nnx.BatchStat`` 或带 ``requires_grad=False`` 元数据的参数）保持不可训练状态，并在分桶与非分桶 ``Trainer`` 路径下验证。

支持平台与依赖许可说明
----------------------

* **开源核心与 CPU 可移植性**：``splatax`` 以 Apache-2.0 协议发布（见仓库根目录 ``LICENSE``）；CuTe 融合 L1+SSIM 损失的 MIT 许可声明位于 ``src/splatax/kernels/LICENSE.fused_ssim``。所有核心 Python 依赖（JAX、Flax NNX、Optax、Grain、Orbax、SciPy、Viser 等）均为开源软件；通过纯 JAX 后端（``SPLATAX_BACKEND=jax``），库可在 Linux 与 macOS CPU 上运行，无需安装任何专有 GPU 组件。
* **GPU 加速依赖**：Linux 上的 GPU 加速依赖 580 或更新版本的 NVIDIA 驱动与 CUDA 13 运行时（经由 ``jax[cuda13]``）。可选的 CuTe DSL 后端另需采用 NVIDIA 专有许可的 ``nvidia-cutlass-dsl[cu13]``\ （``cute`` 附加依赖）。
* **SPDX 文件头约定**：仓库中每个受版本控制的 Python 源文件均须在文件头部声明 ``SPDX-FileCopyrightText`` 与 ``SPDX-License-Identifier: Apache-2.0``\ （由 GitHub Actions CI 自动检查）。仅接受与 Apache-2.0 兼容的 OSI 认证开源代码，禁止引入仅限非商业用途的第三方代码。

开发环境、测试与文档构建
------------------------

.. code-block:: bash

   # 安装开发与文档构建依赖（Linux + CUDA 13；GPU 测试需要 CuTe DSL 后端）
   uv sync --extra cute --group dev --group docs

   # 静态检查与格式校验
   uv run ruff check src tests examples
   uv run ruff format --check src tests examples

   # CPU 回归测试与公开 API 文档覆盖率检查
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q --cov=splatax --cov-branch
   JAX_PLATFORMS=cpu uv run pytest tests/test_api_docs_coverage.py -q

   # 完整 GPU 测试套件（需 CUDA GPU）
   XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch

   # 本地严格构建中英双语 Sphinx 文档（警告视为错误）
   JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source docs/_build/html -W --keep-going
   JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source_en docs/_build/html/en -W --keep-going

发布源码归档
------------

GitHub Actions 会自动验证 ``uv lock --check``、``uv build`` 产物完整性（确认包含 ``LICENSE`` 与 ``src/splatax/kernels/LICENSE.fused_ssim`` 且不含 ``.git``、``__pycache__``、``.DS_Store`` 或 ``._*`` 杂项文件）。如需从发布标签导出干净的完整仓库源码快照（适用于学术归档），可执行：

.. code-block:: bash

   git archive --format=tar.gz --prefix=splatax-0.1.7.1/ v0.1.7.1 -o splatax-0.1.7.1.tar.gz

引用方式
--------

仓库根目录提供符合 Citation File Format 1.2.0 标准的 ``CITATION.cff`` 文件，可在 GitHub 仓库页面右侧直接导出 BibTeX 或 APA 引用信息。
