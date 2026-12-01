"""Pallas Mosaic GPU fallback kernels for splatax (Priority 2 after CuTe DSL)."""

from __future__ import annotations

_EXPORTS = {
    "fused_loss_and_grad_pallas": ".fused_loss",
    "isect_offset_encode_pallas": ".isect",
    "isect_tiles_pallas": ".isect",
    "fully_fused_projection_pallas": ".projection",
    "fully_fused_projection_2dgs_pallas": ".projection",
    "fully_fused_projection_ut_pinhole_pallas": ".projection",
    "prep_scales_opacities_pallas": ".selective_adam",
    "rasterize_3dgs_pallas": ".rasterize",
    "rasterize_2dgs_pallas": ".rasterize_2dgs",
    "rasterize_eval3d_pallas": ".rasterize_eval3d",
    "selective_adam_pallas": ".selective_adam",
    "selective_adam_fused6_pallas": ".selective_adam",
    "selective_adam_trainer_tail_pallas": ".selective_adam",
    "spherical_harmonics_pallas": ".sh",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib

        mod = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
