# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""JAX's persistent compilation cache for training runs."""

from __future__ import annotations

import os
import stat
import warnings
from pathlib import Path

_CACHE_OFF_VALUES = frozenset({"0", "false", "off", "no"})


def enable_compilation_cache(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    min_compile_time_secs: float = 0.02,
) -> str | None:
    """Turn on JAX's persistent compilation cache for this process.

    A training run compiles splatax's fused kernels again for every capacity bucket it passes
    through (about ten in a 30k-step run, about 1.5 s each). With the cache, later runs on the
    same machine load those executables from disk instead: on Mip-NeRF 360 garden the
    ``default`` configuration took 88 s instead of 107 s for 30k steps with a warm cache. The
    ``splatax-train`` command calls this at startup.

    Returns the cache directory in use, or ``None`` when the cache stays off. It stays off when
    the environment variable ``SPLATAX_COMPILATION_CACHE`` is ``0``, ``false``, ``off`` or
    ``no``. A directory that is already configured (``JAX_COMPILATION_CACHE_DIR`` or
    ``jax_compilation_cache_dir``) is kept. Otherwise the cache goes to ``cache_dir`` or to
    ``$XDG_CACHE_HOME/splatax/jax`` (``~/.cache/splatax/jax`` by default), created with mode
    ``0o700``. JAX runs executables loaded from the cache as they are, so a directory that
    other users can write to is refused with a warning.

    ``min_compile_time_secs`` sets ``jax_persistent_cache_min_compile_time_secs`` (JAX's default of
    1 s would skip most kernels) unless ``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`` is set. The
    cache grows with the distinct compilations, not with the runs; to cap it, set
    ``JAX_COMPILATION_CACHE_MAX_SIZE`` and install ``filelock``, which JAX's evicting cache needs.
    Call this before the first compilation; a cache JAX already checked in this process is reset
    so the setting applies.
    """
    import jax
    from jax.experimental.compilation_cache import compilation_cache as jax_cc

    if os.environ.get("SPLATAX_COMPILATION_CACHE", "").strip().lower() in _CACHE_OFF_VALUES:
        return None
    path = jax.config.jax_compilation_cache_dir
    if not path:
        if cache_dir is None:
            base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
            cache_dir = os.path.join(base, "splatax", "jax")
        p = Path(cache_dir).expanduser()
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
        if p.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            warnings.warn(
                f"Not using {p} as the JAX compilation cache: other users can write to it.",
                stacklevel=2,
            )
            return None
        path = str(p)
        jax_cc.set_cache_dir(path)
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        jax.config.update(
            "jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs)
        )
    jax_cc.reset_cache()
    return str(path)
