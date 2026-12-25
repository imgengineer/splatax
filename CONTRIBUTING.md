# Contributing to `splatax`

Thank you for your interest in contributing to `splatax`. Contributions of bug reports, documentation improvements, tests, performance optimizations, and new features are all welcome. By participating in this repository, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting Bugs and Requesting Features

- **Bug reports**: Open an issue with the [Bug Report template](https://github.com/imgengineer/splatax/issues/new?template=bug_report.yml). Include your `splatax` version, Python / JAX / CUDA versions, GPU model (or CPU), `SPLATAX_BACKEND` setting, and a minimal self-contained reproducer.
- **Feature requests and design questions**: Open an issue with the [Feature Request template](https://github.com/imgengineer/splatax/issues/new?template=feature_request.yml) before making large architectural changes so the public API contract stays aligned across all three backends.

## Development Environment Setup

`splatax` requires **Python >= 3.12** and uses [uv](https://docs.astral.sh/uv/) for dependency management.

### Linux with CUDA 13 GPU

```bash
git clone https://github.com/imgengineer/splatax.git
cd splatax
uv sync --extra cute --group dev --group docs
# Optional: NVIDIA NCore v4 dataset dependencies
uv sync --extra cute --extra ncore --group dev --group docs
```

CUDA 13 needs NVIDIA driver 580 or newer. The `cute` extra installs `nvidia-cutlass-dsl` (proprietary NVIDIA license) for the CuTe DSL backend. CuTe tests and cross-backend comparisons need this extra. On an sm_90+ GPU, Pallas-only tests also run with the default installation.

### CPU-Only Linux (No Proprietary CUDA Dependencies)

```bash
uv venv --python 3.12
uv pip install chex flax grain "jax>=0.12.1,<0.12.2" optax orbax-checkpoint pillow plyfile scipy viser pytest pytest-cov pytest-xdist ruff
uv pip install --no-deps -e .
```

Run commands in this environment with `uv run --no-sync`; a plain `uv run` installs the CUDA packages first.

On macOS, `uv sync --group dev` resolves CPU-only `jax` automatically. Use `JAX_PLATFORMS=cpu` when running the CPU reference test subset on a machine with GPUs.

## Architecture and Extending `splatax`

The source tree lives under `src/splatax/`:

| Package / Module | Responsibility |
| :--- | :--- |
| `rendering.py`, `cuda/` | Public functional rendering APIs (3DGS, 2DGS, 3DGUT / Eval3D, spinning LiDAR, sparse queries, distributed rendering) and `gsplat.cuda`-compatible wrappers. |
| `_ops/` | Backend dispatch layer enforcing mutually exclusive selection under `SPLATAX_BACKEND=auto` (`pallas` on `sm_90+`, `cute` on pre-Hopper NVIDIA GPUs, `jax` on CPU or `float64`). No cross-GPU per-operator fallback is allowed. |
| `_impl/` | Portable Pure JAX reference implementations for CPU, `float64`, and unsupported GPU parameter regimes (such as `tile_size > 16`). |
| `pallas/` | Standalone Pallas Mosaic GPU backend (`jax.experimental.pallas.mosaic_gpu`) targeting Hopper / Blackwell (`sm_90+`) GPUs. |
| `kernels/` | Standalone NVIDIA CUTLASS CuTe DSL backend targeting pre-Hopper NVIDIA GPUs. |
| `training/`, `strategy/`, `optimizers/`, `losses.py`, `metrics.py` | Flax NNX zero-copy `Trainer`, capacity bucketing (`BucketedSplats`), densification strategies (`DefaultStrategy`, `MCMCStrategy`), `SelectiveAdam`, fused losses, and image-quality metrics. |
| `scene/`, `stage/`, `sensors/`, `geometry/`, `io_manager/` | Scene abstractions, camera and spinning-LiDAR models, SE(3) transforms, and COLMAP / EndoNeRF / NCore v4 loaders. |
| `experimental/`, `contrib/` | Zero-unpack compressed inference rendering (`GaussianInferenceRenderer`) and dynamic 4DGS (`contrib.dynamic`). |

### Adding or Modifying an Operator

1. Implement the reference forward pass (and `jax.custom_vjp` when needed) in `src/splatax/_impl/`.
2. Maintain backend parity: add matching GPU implementations in both `src/splatax/pallas/` and `src/splatax/kernels/` (plus dispatch wiring in `src/splatax/_ops/`) so `auto` never falls back from one GPU backend to the other.
3. Preserve `@jax.jit` compatibility with static shapes. If an operation depends on dynamic intermediate counts (such as tile intersections), report overflow explicitly rather than truncating silently; reject traced `packed=True` calls with a clear `ValueError`.
4. Add unit tests verifying forward/backward parity against the Pure JAX reference (and `float64` finite differences where applicable), as well as `jax.vmap` / `shard_map(check_vma=True)` compatibility where supported.
5. Export public symbols in `__all__` with accurate NumPy/Google-style docstrings and register them in both `docs/source/apis/` and `docs/source_en/apis/` (enforced by `tests/test_api_docs_coverage.py`).

### Adding a Densification Strategy

Subclass `splatax.strategy.base.Strategy`, implement `initialize_state`, `check_sanity`, `step_pre_backward`, and `step_post_backward`, keep frozen parameters (`nnx.BatchStat` / `requires_grad=False`) unmodified, and add tests for both unbucketed and bucketed `Trainer` execution.

For a deeper overview, see the hosted developer guide at <https://imgengineer.github.io/splatax/en/developer.html> (Chinese: <https://imgengineer.github.io/splatax/developer.html>).

## Coding Standards and Licensing Headers

- **Formatting and linting**: Code follows `pyproject.toml` (`target-version = "py312"`, `line-length = 100`, Ruff rules `E4`, `E7`, `E9`, `F`, `I`).
  ```bash
  uv run ruff check src tests examples
  uv run ruff format --check src tests examples
  ```
- **SPDX headers**: Every tracked Python file must start with SPDX copyright and license headers (checked in CI):
  ```python
  # SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
  # SPDX-License-Identifier: Apache-2.0
  ```
- **Third-party code**: Only code compatible with Apache-2.0 (OSI-approved permissive licenses) may be introduced. Do not add non-commercial or copy-left restricted dependencies or snippets. Retain required upstream copyright notices and license files under `src/splatax/kernels/LICENSE.*` when applicable.

## Running Tests and Coverage

```bash
# CPU fallback test subset in four processes (matches GitHub Actions CI on Python 3.12 and 3.13)
JAX_PLATFORMS=cpu uv run --no-sync pytest tests -m "not gpu and not cute" -q -n 4

# CPU subset with statement and branch coverage
JAX_PLATFORMS=cpu uv run --no-sync pytest tests -m "not gpu and not cute" -q -n 4 --cov=splatax --cov-branch

# Full test suite on a CUDA GPU (Pallas Mosaic GPU, CuTe DSL, Pure JAX, and smoke tests)
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q

# Public API docstring and documentation coverage check
JAX_PLATFORMS=cpu uv run --no-sync pytest tests/test_api_docs_coverage.py -q
```

### GPU Tests

GitHub Actions has no GPU, so CI runs only the CPU subset. That subset covers about a third of the code, because the kernels in `splatax.pallas` and `splatax.kernels` run only on a GPU. The full test suite is therefore run by hand on an NVIDIA RTX 5090 before every release:

```bash
uv sync --extra cute --group dev
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests -q --cov=splatax --cov-branch
```

A version is tagged only after every test passes. The number of tests and the coverage of that run go into the README and the [test documentation](https://imgengineer.github.io/splatax/en/tests/tests.html). If a pull request changes GPU code, run the same command and state the GPU model and the result in the pull request.

## Building Documentation

The online documentation is published automatically to GitHub Pages in Simplified Chinese (default) and English from `docs/source/` and `docs/source_en/`. Both builds must succeed with warnings treated as errors:

```bash
JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source docs/_build/html -W --keep-going
JAX_PLATFORMS=cpu uv run sphinx-build -b html docs/source_en docs/_build/html/en -W --keep-going
```

## Packaging and Clean Source Archives

```bash
# Verify lockfile and build sdist / wheel
uv lock --check
uv build

# Create a clean archival source tarball from a release tag (no .git or untracked files)
git archive --format=tar.gz --prefix=splatax-0.1.10/ v0.1.10 -o splatax-0.1.10.tar.gz
```

## Pull Request Process

1. Fork the repository and create a focused branch from `main`.
2. Make minimal, well-scoped changes and follow the conventions above.
3. Update both `CHANGELOG.md` and `CHANGELOG_EN.md` under `## [Unreleased]` for user-visible changes, and update bilingual docs when behavior or public APIs change.
4. Ensure `ruff check`, `ruff format --check`, relevant tests, and (when docs change) both `sphinx-build -W` checks pass.
5. Open a pull request against `main` filling in the pull request template.

## License of Contributions

`splatax` is distributed under the [Apache License 2.0](LICENSE). Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository is licensed under the Apache License 2.0 without additional terms or conditions (Section 5 of the Apache License 2.0).
