Tests
=====

The tests compare the three backends (Pallas Mosaic GPU, CuTe DSL and pure JAX) with each other:
images, gradients, training steps, and densification. ``tests/test_gsplat_reference.py`` compares
each of them with values that gsplat 1.6.0 computed. The images of Pallas and gsplat differ by
**6.3e-8** on average in the colors and **1.1e-9** in the opacity (300,000 Gaussians, 1280×720).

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

   # Training steps, padded arrays, evaluation, and the loading of images
   uv run pytest tests/test_trainer_steps.py -v

   # COLMAP camera models, EndoNeRF, checkpoints, pose and appearance optimization
   uv run pytest tests/test_colmap_cli_checkpoints.py -v

   # NVIDIA NCore v4 and spinning LiDARs
   uv run pytest tests/test_ncore_io.py -v

   # All scripts in examples/ on small synthetic scenes
   uv run pytest tests/test_examples_smoke.py -v

   # Whether both languages of the documentation cover all public names
   JAX_PLATFORMS=cpu uv run pytest tests/test_api_docs_coverage.py -v

Test Coverage
-------------

Statement and branch coverage (combined per ``coverage.py``) is measured with ``pytest-cov``:

.. code-block:: bash

   XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q --cov=splatax --cov-branch

For ``v0.2.3``, the full test suite (1230 tests: 1223 passed, 7 skipped) passes on an RTX 5090 with
**94.16%** combined coverage (95.71% statements, 85.08% branches). The CPU test subset
(530 passed, 19 skipped automatically, mostly GPU-only regression tests) reaches **31.42%** combined
coverage (31.41% statements, 31.49% branches); the difference comes mainly from ``splatax._src.pallas`` and ``splatax._src.cute``
(67.6% of all statements), whose kernels run only on a GPU. Every
`GitHub Actions CI <https://github.com/imgengineer/splatax/actions/workflows/ci.yml>`_ run reports
the CPU coverage for Python 3.12 and 3.13 in the job summary and uploads ``coverage.xml`` and an
HTML report as artifacts.
