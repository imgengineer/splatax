# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Stateless render dispatch shared by training and evaluation."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .._src.rendering.gaussians_2d import rasterization_2dgs
from .._src.rendering.gaussians_3d import rasterization
from ._config import TrainConfig


def make_trainer_render(cfg: TrainConfig, *, visible_only_projection: bool = False):
    """Capture only static render settings so JIT cache entries never retain a trainer."""
    return _make_pure_render_splats_fn(
        mode=cfg.mode,
        packed=cfg.packed,
        absgrad=cfg.absgrad,
        tile_size=cfg.tile_size,
        antialiased=cfg.antialiased,
        deterministic=cfg.deterministic,
        near_plane=cfg.near_plane,
        far_plane=cfg.far_plane,
        visible_only_projection=visible_only_projection,
    )


def _make_pure_render_splats_fn(
    *,
    mode: str,
    packed: bool,
    absgrad: bool,
    tile_size: int,
    antialiased: bool,
    deterministic: bool,
    near_plane: float | None,
    far_plane: float | None,
    visible_only_projection: bool = False,
):
    """Build a stateless render callback so compiled `Trainer` steps can be shared across runs."""

    def _render(
        *,
        splats: dict[str, Any],
        viewmats: Array,
        Ks: Array,
        width: int,
        height: int,
        sh_degree: int,
        means2d_grad_carrier: Array | None = None,
        gradient_2dgs_carrier: Array | None = None,
        scales_activated: Array | None = None,
        opacities_activated: Array | None = None,
        _raw_scales_opacities: tuple[Array, Array] | None = None,
        _projection_grad_carriers: tuple[Array, ...] | None = None,
        render_mode_override: str | None = None,
        distloss_override: bool | None = None,
        max_isects: int | None = None,
        camera_model: str = "pinhole",
        radial_coeffs: Array | None = None,
        tangential_coeffs: Array | None = None,
        _skip_shN_grad: bool = False,
        _compute_cam_grad: bool = True,
        _has_alpha_grad: bool = True,
        _means_sh: Array | None = None,
        _skip_isect_tail: bool = False,
        _defer_sh_bwd: bool = False,
        _packed_slots: tuple[Array, int] | None = None,
        _active_sh_degree: Array | None = None,
        _shn_v_gate: tuple[Array, Array] | None = None,
        _skip_aux_outputs: bool = False,
        _skip_median: bool = False,
        _camera_space_normals: bool = False,
        _skip_depth_normal: bool = False,
    ):
        means = splats["means"]
        quats = splats["quats"]
        if _raw_scales_opacities is not None:
            scales, opacities = _raw_scales_opacities
        else:
            scales = scales_activated if scales_activated is not None else jnp.exp(splats["scales"])
            opacities = (
                opacities_activated
                if opacities_activated is not None
                else jax.nn.sigmoid(splats["opacities"])
            )
        sh0, shN = splats["sh0"], splats["shN"]
        colors: Any = (sh0, shN) if not packed else jnp.concatenate([sh0, shN], axis=1)
        if mode == "2dgs":
            near_2d = 0.2 if near_plane is None else float(near_plane)
            far_2d = 200.0 if far_plane is None else float(far_plane)
            return rasterization_2dgs(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                near_plane=near_2d,
                far_plane=far_2d,
                sh_degree=sh_degree,
                render_mode=render_mode_override or "RGB",  # type: ignore[arg-type]
                packed=packed,
                absgrad=absgrad,
                distloss=bool(distloss_override),
                tile_size=tile_size,
                max_isects=max_isects,
                gradient_2dgs_carrier=gradient_2dgs_carrier,
                _skip_shN_grad=_skip_shN_grad,
                _compute_cam_grad=_compute_cam_grad,
                _means_sh=_means_sh,
                _skip_isect_tail=_skip_isect_tail,
                _defer_sh_bwd=_defer_sh_bwd,
                _packed_slots=_packed_slots,
                _active_sh_degree=_active_sh_degree,
                _shn_v_gate=_shn_v_gate,
                _skip_aux_outputs=_skip_aux_outputs,
                _skip_median=_skip_median,
                _camera_space_normals=_camera_space_normals,
                _skip_depth_normal=_skip_depth_normal,
                _visible_only_projection=visible_only_projection,
                _defer_activation_bwd=_raw_scales_opacities is not None,
                _projection_grad_carriers=_projection_grad_carriers,
            )
        has_non_pinhole = (
            camera_model != "pinhole" or radial_coeffs is not None or tangential_coeffs is not None
        )
        use_ut = (mode == "3dgut") or has_non_pinhole
        near_3d = 0.01 if near_plane is None else float(near_plane)
        far_3d = 1e10 if far_plane is None else float(far_plane)
        return rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            near_plane=near_3d,
            far_plane=far_3d,
            sh_degree=sh_degree,
            render_mode=render_mode_override or "RGB",  # type: ignore[arg-type]
            packed=packed,
            absgrad=absgrad,
            tile_size=tile_size,
            max_isects=max_isects,
            rasterize_mode="antialiased" if antialiased else "classic",
            with_ut=use_ut,
            with_eval3d=use_ut,
            camera_model=camera_model,  # type: ignore[arg-type]
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            means2d_grad_carrier=means2d_grad_carrier,
            deterministic=deterministic,
            _skip_shN_grad=_skip_shN_grad,
            _compute_cam_grad=_compute_cam_grad,
            _has_alpha_grad=_has_alpha_grad,
            _visible_only_projection=visible_only_projection,
            _projection_grad_carriers=_projection_grad_carriers,
            _defer_activation_bwd=_raw_scales_opacities is not None,
            _means_sh=_means_sh,
            _skip_isect_tail=_skip_isect_tail,
            _defer_sh_bwd=_defer_sh_bwd,
            _packed_slots=_packed_slots,
            _active_sh_degree=_active_sh_degree,
            _shn_v_gate=_shn_v_gate,
        )

    return _render
