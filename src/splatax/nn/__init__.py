# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Optional Flax NNX modules trained together with the Gaussians, and pure-JAX functions."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ._bilateral_grid import apply_bilateral_grid
from ._pose_correction import correct_poses, rotation_6d_to_matrix
from ._ppisp import PPISPConfig, apply_ppisp, ppisp_regularization_loss

if TYPE_CHECKING:
    from ._deformation import DeformNetwork
    from ._hexplane import HexPlaneField
    from ._nnx import PPISP, BilateralGrid, PoseCorrection

_LAZY_NNX_EXPORTS: dict[str, tuple[str, str]] = {
    "BilateralGrid": ("._nnx", "BilateralGrid"),
    "DeformNetwork": ("._deformation", "DeformNetwork"),
    "HexPlaneField": ("._hexplane", "HexPlaneField"),
    "PPISP": ("._nnx", "PPISP"),
    "PoseCorrection": ("._nnx", "PoseCorrection"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_NNX_EXPORTS:
        module_name, attr_name = _LAZY_NNX_EXPORTS[name]
        try:
            module = importlib.import_module(module_name, __name__)
        except ModuleNotFoundError as exc:
            if exc.name == "flax" or (exc.name and exc.name.startswith("flax.")):
                raise ImportError(
                    f"splatax.nn.{name} requires flax. Install the optional nn extra with "
                    "`pip install 'splatax[nn]'` (or `uv sync --extra nn`)."
                ) from exc
            raise
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "PPISP",
    "BilateralGrid",
    "DeformNetwork",
    "HexPlaneField",
    "PPISPConfig",
    "PoseCorrection",
    "apply_bilateral_grid",
    "apply_ppisp",
    "correct_poses",
    "ppisp_regularization_loss",
    "rotation_6d_to_matrix",
]
