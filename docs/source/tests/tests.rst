测试
====

测试将三个后端（Pallas Mosaic GPU、CuTe DSL 与纯 JAX）的图像、梯度、训练步和致密化相互比较。``tests/test_gsplat_reference.py`` 把每个后端与 gsplat 1.6.0 算出的数值比较。Pallas 与 gsplat 渲染的图像，颜色平均相差 **6.3e-8**，不透明度平均相差 **1.1e-9**\ （300,000 个高斯，1280×720）。

运行测试
--------

安装开发依赖（``pytest``、``pytest-cov``、``pytest-xdist``、``ruff``）后，运行测试和代码检查：

.. code-block:: bash

   uv sync --extra cute --group dev  # CuTe 及跨后端对照测试需要 cute

   # 完整测试集（需 CUDA GPU）
   uv run pytest tests -v

   # 仅 CPU 测试子集，分四个进程运行（与无 GPU 的 GitHub Actions CI 相同）
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q -n 4

   # 代码检查与格式校验
   uv run ruff check src tests examples
   uv run ruff format --check src tests examples

部分测试
--------

.. code-block:: bash

   # 训练步、预留行的数组、评估与图像加载
   uv run pytest tests/test_trainer_steps.py -v

   # COLMAP 相机模型、EndoNeRF、检查点、位姿与外观优化
   uv run pytest tests/test_colmap_cli_checkpoints.py -v

   # NVIDIA NCore v4 与旋转式激光雷达
   uv run pytest tests/test_ncore_io.py -v

   # 用小型合成场景运行 examples/ 中的所有脚本
   uv run pytest tests/test_examples_smoke.py -v

   # 两种语言的文档是否包含所有公开名称
   JAX_PLATFORMS=cpu uv run pytest tests/test_api_docs_coverage.py -v

代码覆盖率
----------

使用 ``pytest-cov`` 统计语句与分支合并覆盖率（遵循 ``coverage.py`` 口径）：

.. code-block:: bash

   XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q --cov=splatax --cov-branch

在 ``v0.2.3`` 上，完整测试套件（1230 项，其中 7 项不适用而跳过）在 RTX 5090 上全部通过，总覆盖率为 **94.16%**\ （语句 95.71%，分支 85.08%）；CPU 测试子集（530 项通过，19 项自动跳过，主要是仅限 GPU 的回归测试）总覆盖率为 **31.42%**\ （语句 31.41%，分支 31.49%），差距主要来自仅在 GPU 上运行的 ``splatax._src.pallas`` 与 ``splatax._src.cute``\ （合计占全部语句的 67.6%）。`GitHub Actions CI <https://github.com/imgengineer/splatax/actions/workflows/ci.yml>`_ 每次运行都会在作业摘要中报告 Python 3.12 与 3.13 的 CPU 覆盖率，并上传 ``coverage.xml`` 与 HTML 报告。
