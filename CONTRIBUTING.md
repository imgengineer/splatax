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
uv pip install chex "flax @ git+https://github.com/google/flax@0cd5f1fae8df4b72833ecb2d3d8ab966ac62a811" grain "jax>=0.12.2,<0.12.3" optax orbax-checkpoint pillow plyfile scipy viser pytest pytest-cov pytest-xdist ruff
uv pip install --no-deps -e .
```

Run commands in this environment with `uv run --no-sync`; a plain `uv run` installs the CUDA packages first.

On macOS, `uv sync --group dev` resolves CPU-only `jax` automatically. Use `JAX_PLATFORMS=cpu` when running the CPU reference test subset on a machine with GPUs.

## Architecture and Extending `splatax`

The library lives under `src/splatax/` and is arranged like JAX and Flax: public packages export names from private modules (`_name.py`), and `_src` holds what they share.

| Package / Module | Content |
| :--- | :--- |
| `gaussians.py`, `cameras.py`, `rendering/` | The pytrees `Gaussians` and `Cameras`, and `render` with its settings `RenderConfig`. |
| `ops/`, `inference/` | The steps of rendering as separate functions, and the rendering of compressed Gaussians without gradients. |
| `train/`, `densify/`, `optim/` | The compiled training step and everything around it, densification strategies, and the Optax transformation `selective_adam`. |
| `losses/`, `metrics/`, `nn/` | Losses, image metrics, and Flax NNX modules. |
| `data/`, `io/` | COLMAP, EndoNeRF, and NCore v4 loaders, and files of Gaussians. |
| `geometry/`, `sensors/` | Quaternions, rigid transforms, and the projections of cameras and spinning LiDARs. |
| `_src/ops/` | Choice of the backend for each operator: `pallas` on `sm_90+`, `cute` on older NVIDIA GPUs, `pure_jax` on CPUs and for `float64`. `SPLATAX_BACKEND=auto` never mixes the two GPU backends. |
| `_src/pure_jax/` | Pure JAX implementation, the reference for the other two. It also handles settings that the GPU kernels do not support (such as `tile_size > 16`). |
| `_src/pallas/` | Kernels in Pallas Mosaic GPU for Hopper and Blackwell (`sm_90+`) GPUs. |
| `_src/cute/` | Kernels in the NVIDIA CUTLASS CuTe DSL for older NVIDIA GPUs. |

Data is in immutable pytrees (`flax.struct.PyTreeNode` or named tuples), settings are frozen dataclasses that can be static arguments of `jax.jit`, and functions return new values instead of changing their arguments.

### Adding or Modifying an Operator

1. Write the pure JAX version in `src/splatax/_src/pure_jax/`, with `jax.custom_vjp` when needed.
2. Write matching kernels in both `src/splatax/_src/pallas/` and `src/splatax/_src/cute/`, and choose between them in `src/splatax/_src/ops/`, so that `auto` never falls back from one GPU backend to the other.
3. Keep shapes static. If the size of an intermediate array depends on the values (such as the number of tile intersections), reserve a fixed size and return how much was needed, as `render` does with `overflow`. Never drop anything silently.
4. Add tests of values and gradients against the pure JAX version (and `float64` finite differences where applicable), and inside `jax.vmap` and `shard_map(check_vma=True)` where supported.
5. Export public names in `__all__` with docstrings, and add them to both `docs/source/apis/` and `docs/source_en/apis/` (enforced by `tests/test_api_docs_coverage.py`).

### Adding a Densification Strategy

Write a frozen dataclass like `splatax.densify.DefaultStrategy`: `init` returns its statistics, `accumulate` adds those of a step inside `jax.jit`, and `refine` returns the changed Gaussians, optimizer state, and statistics. The functions of `splatax.densify`, such as `duplicate`, `split`, and `remove`, do most of the work. Test it in a training loop with and without padded arrays (`splatax.densify.pad`).

### Performance

A change must not make rendering or training slower. If the optimized HLO and the kernels are the same as before, no measurement is necessary. Otherwise, compare `examples/benchmarks/bench_throughput.py` before and after on an idle GPU, as described in the [documentation](https://imgengineer.github.io/splatax/en/tests/profile.html).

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
- **Third-party code**: Only code compatible with Apache-2.0 (OSI-approved permissive licenses) may be introduced. Do not add non-commercial or copy-left restricted dependencies or snippets. Retain required upstream copyright notices and license files next to the code, as in `src/splatax/_src/cute/LICENSE.fused_ssim`.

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

GitHub Actions has no GPU, so CI runs only the CPU subset. That subset covers about a third of the code, because the kernels in `splatax._src.pallas` and `splatax._src.cute` run only on a GPU. The full test suite is therefore run by hand on an NVIDIA RTX 5090 before every release:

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
git archive --format=tar.gz --prefix=splatax-0.2.3/ v0.2.3 -o splatax-0.2.3.tar.gz
```

## Pull Request Process

1. Fork the repository and create a focused branch from `main`.
2. Make minimal, well-scoped changes and follow the conventions above.
3. Update both `CHANGELOG.md` and `CHANGELOG_EN.md` under `## [Unreleased]` for user-visible changes, and update bilingual docs when behavior or public APIs change.
4. Ensure `ruff check`, `ruff format --check`, relevant tests, and (when docs change) both `sphinx-build -W` checks pass.
5. Open a pull request against `main` filling in the pull request template.

## License of Contributions

`splatax` is distributed under the [Apache License 2.0](LICENSE). Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository is licensed under the Apache License 2.0 without additional terms or conditions (Section 5 of the Apache License 2.0).
