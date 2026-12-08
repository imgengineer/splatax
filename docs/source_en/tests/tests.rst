Unit Tests & Parity Verification
================================

``splatax`` cross-verifies **Pallas Mosaic GPU**, **CuTe DSL**, and **Pure JAX** backends
across forward passes, analytical backward gradients, training strategies, and dataset
loaders, and validates numerical accuracy (**6.3e-8 forward RGB MAE** and
**1.1e-9 alpha MAE** at 300k Gaussians @ 720p).

Running the Test Suite
----------------------

Install the development dependencies (``pytest``, ``pytest-cov``, ``ruff``), then run the tests and
lint checks:

.. code-block:: bash

   uv sync --group dev

   # Full test suite (on CUDA GPU)
   uv run pytest tests -v

   # CPU-only fallback test subset (runs in GitHub Actions CI without a GPU)
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q

   # Lint & formatting checks
   uv run ruff check src tests examples
   uv run ruff format --check src tests examples

Targeted Test Suites
--------------------

.. code-block:: bash

   # Trainer bucketing, MCMC parity, Grain IndexSampler + DataLoader & resume tests
   uv run pytest tests/test_p1_trainer.py -v

   # All COLMAP camera models, EndoNeRF, Orbax checkpoints & pose/appearance optimization tests
   uv run pytest tests/test_p2_data_and_trainer.py -v

   # NVIDIA NCore v4, spinning LiDAR & av_trainer smoke tests
   uv run pytest tests/test_ncore_io.py -v

   # End-to-end examples smoke tests (3DGS, 2DGS, 4DGS, inference, simple_trainer)
   uv run pytest tests/test_examples_smoke.py -v
