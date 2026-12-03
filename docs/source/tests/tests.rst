Unit Tests & Parity Verification
================================

``splatax`` maintains strict numerical parity against upstream ``gsplat 1.6.0``
(**6.3e-8 forward RGB MAE** and **1.1e-9 alpha MAE** at 300k Gaussians @ 720p) and
cross-verifies **CuTe DSL**, **Pallas Mosaic GPU**, and **Pure JAX** backends across
forward passes, analytical backward gradients, training strategies, and dataset loaders.

Running the Test Suite
----------------------

Install development dependencies (``pytest``, ``pytest-cov``, ``ruff``) and run ``pytest``:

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

   # COLMAP all-camera models, EndoNeRF, Orbax checkpoints, pose/appearance opt
   uv run pytest tests/test_p2_data_and_trainer.py -v

   # NVIDIA NCore v4, spinning LiDAR & av_trainer smoke tests
   uv run pytest tests/test_ncore_io.py -v

   # End-to-end examples smoke tests (3DGS, 2DGS, 4DGS, inference, simple_trainer)
   uv run pytest tests/test_examples_smoke.py -v
