单元测试与数值一致性验证
========================

``splatax`` 对 **Pallas Mosaic GPU**、**CuTe DSL** 与 **纯 JAX** 三套后端的前向渲染、解析反向梯度、致密化策略与数据加载器进行交叉验证，并确保高精度数值一致性（300k 高斯 @ 720p 下前向 RGB MAE 为 **6.3e-8**、Alpha MAE 为 **1.1e-9**）。

运行完整测试集
--------------

安装开发依赖（``pytest``、``pytest-cov``、``ruff``）后即可执行测试与代码规范检查：

.. code-block:: bash

   uv sync --group dev

   # 完整测试集（需 CUDA GPU）
   uv run pytest tests -v

   # 仅 CPU 测试子集（在无 GPU 的 GitHub Actions CI 中运行）
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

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
