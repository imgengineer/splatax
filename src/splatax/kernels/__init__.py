"""CuTe DSL GPU kernels for splatax (gsplat 1.6.0 exact semantics)."""

from __future__ import annotations

_EXPORTS = {
    "fused_loss_and_grad": ".fused_loss",
    "infer_proj_sh_cute": ".inference_fused",
    "infer_rasterize_rgbt_f16_cute": ".inference_fused",
    "isect_offset_encode_cute": ".isect",
    "isect_tiles_cute": ".isect",
    "sort_pairs_by_tile": ".pair_sort",
    "fully_fused_projection_cute": ".projection",
    "fully_fused_projection_2dgs_cute": ".projection_2dgs",
    "fully_fused_projection_ut_pinhole_cute": ".projection_ut",
    "rasterize_3dgs_cute": ".rasterize",
    "rasterize_2dgs_cute": ".rasterize_2dgs",
    "rasterize_eval3d_cute": ".rasterize_eval3d",
    "prep_scales_opacities_cute": ".selective_adam",
    "selective_adam_cute": ".selective_adam",
    "selective_adam_fused6_cute": ".selective_adam",
    "selective_adam_trainer_tail_cute": ".selective_adam",
    "spherical_harmonics_cute": ".sh",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib

        mod = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
