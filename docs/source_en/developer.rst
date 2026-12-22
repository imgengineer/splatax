.. _developer_guide:

Architecture & Developer Guide
==============================

``splatax`` is distributed under the Apache License 2.0. Source code is hosted on
`GitHub <https://github.com/imgengineer/splatax>`_, and bug reports or feature proposals are
tracked through `GitHub Issues <https://github.com/imgengineer/splatax/issues>`_. See
``CONTRIBUTING.md`` at the repository root for the pull request workflow and checklist, and
``CODE_OF_CONDUCT.md`` for community standards.

Package Layout & Backend Dispatch
---------------------------------

The library source lives under ``src/splatax/`` and is organized into the following layers:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Package / Module
     - Responsibility
   * - ``rendering.py``, ``cuda/``
     - Public functional rendering APIs (3DGS, 2DGS, 3DGUT / Eval3D, spinning LiDAR, sparse active-tile queries, and ``distributed=True`` multi-GPU rendering), together with ``gsplat.cuda``-compatible wrappers.
   * - ``_ops/``
     - Mutually exclusive backend dispatcher package (split into ``_backend.py``, ``_projection.py``, ``_isect.py``, ``_rasterize.py``, and ``_queries.py``). Under ``SPLATAX_BACKEND=auto``, it picks a single GPU backend by compute capability (``pallas`` on ``sm_90+``, ``cute`` on pre-Hopper NVIDIA GPUs; ``jax`` on CPU, ``float64``, or unsupported GPU parameter regimes). No cross-GPU per-operator fallback is permitted.
   * - ``_impl/``
     - Portable Pure JAX reference implementations for CPU execution, ``float64`` verification, and reference VJP semantics, with zero dependency on proprietary GPU software stacks.
   * - ``pallas/``
     - Standalone Pallas Mosaic GPU backend (``jax.pallas.mosaic_gpu``) targeting Hopper / Blackwell (``sm_90+``) GPUs, including fused forward/backward kernels, bitwise-deterministic gradient reductions, and ``post_process.py`` kernels, organized symmetrically with ``kernels/`` (e.g. ``projection_2dgs.py`` and ``pair_sort.py``).
   * - ``kernels/``
     - Standalone NVIDIA CUTLASS CuTe DSL backend targeting pre-Hopper NVIDIA GPUs, matching the operator coverage and module layout of ``pallas/`` (shared pure Python/JAX helpers live in ``_backend_utils.py``).
   * - ``training/``, ``strategy/``, ``optimizers/``, ``losses.py``, ``metrics.py``
     - Flax NNX zero-copy ``Trainer``, quarter-octave capacity bucketing (``BucketedSplats``), on-device densification strategies (``DefaultStrategy``, ``MCMCStrategy``), ``SelectiveAdam``, fused L1+SSIM loss, and image-quality metrics.
   * - ``scene/``, ``stage/``, ``sensors/``, ``geometry/``, ``io_manager/``
     - Scene and stage abstractions, camera and spinning-LiDAR sensor models, SE(3) geometry ops, and COLMAP, EndoNeRF, and NVIDIA NCore v4 data loaders.
   * - ``experimental/``, ``contrib/``
     - Zero-unpack compressed inference rendering pipeline (``GaussianInferenceRenderer``) and dynamic 4DGS extension (``contrib.dynamic``).

Extending Operators and Strategies
----------------------------------

When adding or modifying a differentiable operator:

1. Implement the Pure JAX reference forward pass (and ``jax.custom_vjp`` when needed) in ``src/splatax/_impl/``.
2. Implement matching GPU kernels in both ``src/splatax/pallas/`` and ``src/splatax/kernels/``, and wire dispatch in ``src/splatax/_ops/`` so both GPU backends retain full parity without cross-GPU fallback.
3. Keep tensor shapes static under ``@jax.jit``. Report dynamic buffer overflow (such as tile-Gaussian intersections) explicitly instead of truncating silently, and raise a clear ``ValueError`` for traced ``packed=True`` calls.
4. Add tests under ``tests/`` checking forward and backward numerical parity against Pure JAX (and ``float64`` finite differences where appropriate), plus ``jax.vmap`` / ``shard_map(check_vma=True)`` compatibility.
5. Export public symbols in ``__all__``, provide docstrings, and register them in both ``docs/source/apis/`` and ``docs/source_en/apis/`` (enforced by ``tests/test_api_docs_coverage.py``).

To add a densification strategy, subclass :class:`splatax.strategy.base.Strategy`, implement
``initialize_state``, ``check_sanity``, ``step_pre_backward``, and ``step_post_backward``, keep
frozen parameters (``nnx.BatchStat`` or ``requires_grad=False`` metadata) immutable, and test both
unbucketed and bucketed ``Trainer`` execution.

Supported Platforms & Licensing Transparency
--------------------------------------------

* **Open-source core and CPU portability**: ``splatax`` is licensed under the Apache License 2.0 (see ``LICENSE`` at the repository root). The MIT license notice for the CuTe fused L1+SSIM loss port resides in ``src/splatax/kernels/LICENSE.fused_ssim``. All core Python dependencies (JAX, Flax NNX, Optax, Grain, Orbax, SciPy, Viser, etc.) are open source, and the Pure JAX backend (``SPLATAX_BACKEND=jax``) runs on Linux and macOS CPUs without proprietary GPU components.
* **GPU acceleration**: GPU acceleration on Linux relies on NVIDIA driver 580 or newer and the CUDA 13 runtime (via ``jax[cuda13]``). The optional CuTe DSL backend also needs ``nvidia-cutlass-dsl[cu13]`` (the ``cute`` extra), which has a proprietary NVIDIA license.
* **SPDX file headers**: Every tracked Python source file must begin with ``SPDX-FileCopyrightText`` and ``SPDX-License-Identifier: Apache-2.0`` headers (verified in GitHub Actions CI). Only OSI-approved licenses compatible with Apache-2.0 are accepted; non-commercial third-party code is not permitted.

Development Setup, Testing & Docs Build
---------------------------------------

.. code-block:: bash

   # Install development and documentation dependencies (Linux + CUDA 13; the GPU tests need the CuTe DSL backend)
   uv sync --extra cute --group dev --group docs

   # Static analysis and formatting checks
   uv run ruff check src tests examples
   uv run ruff format --check src tests examples

   # CPU regression subset and public API documentation coverage
   JAX_PLATFORMS=cpu uv run pytest tests -m "not gpu and not cute" -q --cov=splatax --cov-branch
   JAX_PLATFORMS=cpu uv run pytest tests/test_api_docs_coverage.py -q

   # Full GPU test suite (requires a CUDA GPU)
   XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch

   # Strict bilingual Sphinx documentation builds (warnings treated as errors)
   JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source docs/_build/html -W --keep-going
   JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source_en docs/_build/html/en -W --keep-going

Clean Archival Source Snapshots
-------------------------------

GitHub Actions CI verifies ``uv lock --check`` and inspects the ``uv build`` distribution archives to confirm that ``LICENSE`` and ``src/splatax/kernels/LICENSE.fused_ssim`` are bundled and that no extraneous files (``.git``, ``__pycache__``, ``.DS_Store``, or ``._*``) are present. To produce a clean full-repository source archive for a release tag (suitable for scholarly archival), run:

.. code-block:: bash

   git archive --format=tar.gz --prefix=splatax-0.1.7.1/ v0.1.7.1 -o splatax-0.1.7.1.tar.gz

Citation
--------

Machine-readable citation metadata (Citation File Format 1.2.0) is provided in ``CITATION.cff`` at the repository root.
