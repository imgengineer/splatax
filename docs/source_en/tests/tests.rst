Unit Tests & Parity Verification
================================

``splatax`` cross-verifies **Pallas Mosaic GPU**, **CuTe DSL**, and **Pure JAX** backends
across forward passes, analytical backward gradients, training strategies, and dataset
loaders, and validates numerical accuracy (**6.3e-8 forward RGB MAE** and
**1.1e-9 alpha MAE** at 300k Gaussians @ 720p).

Running the Test Suite
----------------------

Install the development dependencies (``pytest``, ``pytest-cov``, ``pytest-xdist``, ``ruff``), then
run the tests and lint checks:

.. code-block:: bash

   uv sync --extra cute --group dev  # CuTe and cross-backend comparisons need the cute extra

   # Full test suite (on CUDA GPU)
   uv run pytest tests -v

   # CPU-only fallback test subset in four processes (as in GitHub Actions CI, which has no GPU)
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q -n 4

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

   # Public API exports and documentation coverage check
   JAX_PLATFORMS=cpu uv run pytest tests/test_api_docs_coverage.py -v

Test Coverage
-------------

Statement and branch coverage (combined per ``coverage.py``) is measured with ``pytest-cov``:

.. code-block:: bash

   XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q --cov=splatax --cov-branch

For ``v0.1.10``, the full test suite (813 tests: 811 passed, 2 skipped) passes on an RTX 5090 with
**91.59%** combined coverage (93.51% statements, 81.62% branches). The CPU test subset
(438 passed, 23 skipped automatically, mostly GPU-only regression tests) reaches **34.28%** combined
coverage (33.82% statements, 36.71% branches); the difference comes mainly from ``splatax.pallas`` and ``splatax.kernels``
(64.5% of all statements), whose kernels run only on a GPU. Every
`GitHub Actions CI <https://github.com/imgengineer/splatax/actions/workflows/ci.yml>`_ run reports
the CPU coverage for Python 3.12 and 3.13 in the job summary and uploads ``coverage.xml`` and an
HTML report as artifacts.
