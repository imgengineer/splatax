.. _developer_guide:

Architecture & Developer Guide
==============================

``splatax`` is distributed under the Apache License 2.0. Source code is hosted on
`GitHub <https://github.com/imgengineer/splatax>`_, and bug reports or feature proposals are
tracked through `GitHub Issues <https://github.com/imgengineer/splatax/issues>`_. See
``CONTRIBUTING.md`` at the repository root for the pull request workflow and checklist, and
``CODE_OF_CONDUCT.md`` for community standards.

Package Layout
--------------

The library lives under ``src/splatax/`` and is arranged like JAX and Flax: public packages export
names from private modules (``_name.py``), and ``_src`` holds what they share.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Package
     - Content
   * - ``gaussians.py``, ``cameras.py``
     - The pytrees that everything else works on: ``Gaussians``, ``ActivatedGaussians``, ``Cameras``
       and the descriptions of lenses, shutters and LiDARs.
   * - ``rendering/``
     - ``render`` for 3DGS, 2DGS and 3DGUT, its settings ``RenderConfig``, and its own compilation
       with the memory for the (tile, Gaussian) pairs (``_capacity.py``).
   * - ``ops/``
     - The steps of rendering as separate functions, and queries of the Gaussians behind a pixel.
   * - ``inference/``
     - Compact Gaussians and their forward-only rendering.
   * - ``train/``
     - ``TrainState``, the compiled step (``_step.py``), the changes between two steps
       (``_refine.py``), checkpoints, the training loop and ``splatax-train``.
   * - ``densify/``, ``optim/``
     - Densification strategies, padding, and the Optax transformation ``selective_adam``.
   * - ``losses/``, ``metrics/``, ``nn/``
     - Losses, image metrics and Flax NNX modules.
   * - ``data/``, ``io/``
     - COLMAP, EndoNeRF and NVIDIA NCore v4 captures, and files of Gaussians.
   * - ``geometry/``, ``sensors/``
     - Quaternions, rigid transforms, and the projections of cameras and spinning LiDARs.
   * - ``_src/ops/``
     - Choice of the backend for each operator (``_src/backend.py`` has the rules).
   * - ``_src/pure_jax/``
     - Pure JAX implementation, the reference for the other two.
   * - ``_src/pallas/``
     - Kernels in Pallas Mosaic GPU for Hopper and Blackwell (``sm_90+``).
   * - ``_src/cute/``
     - Kernels in the CuTe DSL for older NVIDIA GPUs.

Principles
----------

- **Pytrees and pure functions.** Data is in immutable pytrees (``flax.struct.PyTreeNode`` or named
  tuples), settings in frozen dataclasses that can be static arguments of ``jax.jit``. A function
  returns new values and does not change its arguments. Checks of values belong in a ``validate``
  method, because JAX also builds pytrees from other objects than arrays.
- **Static shapes.** If the size of an intermediate array depends on the values, reserve a fixed
  size, and return how much was needed, as ``render`` does with ``overflow``. Never drop anything
  silently.
- **Memory.** Compiled functions of the training donate the arrays that they replace, and large
  arrays are replaced one after the other, so that no step needs the model twice.
- **One backend at a time.** Both GPU backends have every operator, and ``auto`` never mixes them.

Adding an Operator
------------------

1. Write the pure JAX version in ``_src/pure_jax/``, with ``jax.custom_vjp`` if the derivative of the
   forward pass is slow or unstable.
2. Write kernels in ``_src/pallas/`` and ``_src/cute/``, and choose between them in ``_src/ops/``.
3. Test the values and gradients against the pure JAX version, against finite differences in
   ``float64`` where it makes sense, and inside ``jax.vmap`` and ``jax.shard_map``.
4. Export it from the public package, and add it to the API reference in ``docs/source/apis/`` and
   ``docs/source_en/apis/``. ``tests/test_api_docs_coverage.py`` checks this.

A densification strategy is a frozen dataclass like :class:`splatax.densify.DefaultStrategy`: ``init``
returns its statistics, ``accumulate`` adds those of a step inside ``jax.jit``, and ``refine`` returns
the changed Gaussians. The operators of :mod:`splatax.densify` do most of the work.

Performance
-----------

The compiled training step is one program, in which the kernels of projection, rasterization, loss
and optimizer share their data. A change must not make it slower. Compare the following before and
after, on an idle GPU:

- the compiled programs. If a refactoring changes neither the optimized HLO nor the kernels, no
  measurement is necessary.
- ``examples/benchmarks/bench_throughput.py``, see :ref:`profiling`,
- ``examples/benchmarks/eval_m360.py`` for training time, peak memory and quality.

XLA picks some GPU algorithms by timing them, so two compilations of the same program can round
differently. ``XLA_FLAGS=--xla_gpu_autotune_level=0`` turns this off for comparisons of training runs
with ``deterministic=True``.

Supported Platforms & Licensing Transparency
--------------------------------------------

* **Open-source core and CPU portability**: ``splatax`` is licensed under the Apache License 2.0 (see ``LICENSE`` at the repository root). The MIT license notice for the CuTe fused L1+SSIM loss port resides in ``src/splatax/_src/cute/LICENSE.fused_ssim``. All core Python dependencies (JAX, Flax NNX, Optax, Grain, Orbax, SciPy, Viser, etc.) are open source, and the Pure JAX backend (``SPLATAX_BACKEND=jax``) runs on Linux and macOS CPUs without proprietary GPU components.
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

GitHub Actions CI verifies ``uv lock --check`` and inspects the ``uv build`` distribution archives to confirm that ``LICENSE`` and ``src/splatax/_src/cute/LICENSE.fused_ssim`` are bundled and that no extraneous files (``.git``, ``__pycache__``, ``.DS_Store``, or ``._*``) are present. To produce a clean full-repository source archive for a release tag (suitable for scholarly archival), run:

.. code-block:: bash

   git archive --format=tar.gz --prefix=splatax-0.1.10/ v0.1.10 -o splatax-0.1.10.tar.gz

Citation
--------

Machine-readable citation metadata (Citation File Format 1.2.0) is provided in ``CITATION.cff`` at the repository root.
