单元测试与数值一致性验证
========================

``splatax`` 对 **Pallas Mosaic GPU**、**CuTe DSL** 与 **纯 JAX** 三套后端的前向渲染、解析反向梯度、致密化策略与数据加载器进行交叉验证，并确保高精度数值一致性（300k 高斯 @ 720p 下前向 RGB MAE 为 **6.3e-8**、Alpha MAE 为 **1.1e-9**）。

运行完整测试集
--------------

安装开发依赖（``pytest``、``pytest-cov``、``pytest-xdist``、``ruff``）后即可执行测试与代码规范检查：

.. code-block:: bash

   uv sync --extra cute --group dev  # CuTe 及跨后端对照测试需要 cute

   # 完整测试集（需 CUDA GPU）
   uv run pytest tests -v

   # 仅 CPU 测试子集，分四个进程运行（与无 GPU 的 GitHub Actions CI 相同）
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q -n 4

   # 代码检查与格式校验
   uv run ruff check src tests examples
   uv run ruff format --check src tests examples

分模块专项测试
--------------

.. code-block:: bash

   # Trainer 分桶、MCMC 一致性、Grain IndexSampler + DataLoader 与恢复训练测试
   uv run pytest tests/test_p1_trainer.py -v

   # COLMAP 全相机模型、EndoNeRF、Orbax 检查点与位姿/外观优化测试
   uv run pytest tests/test_p2_data_and_trainer.py -v

   # NVIDIA NCore v4、旋转式激光雷达（Spinning LiDAR）与 av_trainer 冒烟测试
   uv run pytest tests/test_ncore_io.py -v

   # 端到端示例脚本冒烟测试（3DGS、2DGS、4DGS、推理、simple_trainer）
   uv run pytest tests/test_examples_smoke.py -v

   # 公开 API 导出与文档覆盖率检查
   JAX_PLATFORMS=cpu uv run pytest tests/test_api_docs_coverage.py -v

代码覆盖率
----------

使用 ``pytest-cov`` 统计语句与分支合并覆盖率（遵循 ``coverage.py`` 口径）：

.. code-block:: bash

   XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q --cov=splatax --cov-branch

在 ``v0.1.10`` 上，完整测试套件（813 项，其中 2 项不适用而跳过）在 RTX 5090 上全部通过，总覆盖率为 **91.59%**\ （语句 93.51%，分支 81.62%）；CPU 测试子集（438 项通过，23 项自动跳过，主要是仅限 GPU 的回归测试）总覆盖率为 **34.28%**\ （语句 33.82%，分支 36.71%），差距主要来自仅在 GPU 上运行的 ``splatax.pallas`` 与 ``splatax.kernels``\ （合计占全部语句的 64.5%）。`GitHub Actions CI <https://github.com/imgengineer/splatax/actions/workflows/ci.yml>`_ 每次运行都会在作业摘要中报告 Python 3.12 与 3.13 的 CPU 覆盖率，并上传 ``coverage.xml`` 与 HTML 报告。
