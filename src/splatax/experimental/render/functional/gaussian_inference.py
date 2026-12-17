# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Stateless Gaussian Inference render API."""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import Array

from splatax._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND
from splatax._ops import (
    _use_cute,
    _use_pallas,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels,
)
from splatax.rendering import rasterization
from splatax.scene import GaussianInferenceScene, SHCompressionMode

from .._sh_codec import compress_sh3, decompress_sh3
from .._validation import INFERENCE_UNSUPPORTED_FEATURES, normalize_single_camera_matrix
from ..types import RenderReturn

_INFERENCE_UNSUPPORTED_FEATURES = INFERENCE_UNSUPPORTED_FEATURES

_INFERENCE_ACCEPTED_KWARGS = frozenset(
    {
        "viewmat",
        "viewmats",
        "K",
        "Ks",
        "width",
        "height",
        "tile_size",
        "near_plane",
        "far_plane",
        "radius_clip",
        "eps2d",
        "background",
        "render_mode",
        "camera_model",
    }
)


def _unpack_inference_scene(
    means_planar: Array,
    qso_packed: Array,
    colors_packed: Array,
    sh_degree: int,
    sh_compression_mode: SHCompressionMode,
    *,
    sh_compressed: tuple[Array, Array] | None = None,
) -> tuple[Array, Array, Array, Array, Array, int | None]:
    means = means_planar.T  # [N, 3] float32
    qso = qso_packed.astype(jnp.float32)
    quats = qso[:, 0:4]
    scales = qso[:, 4:7]
    opacities = qso[:, 7]

    if sh_degree == -1:
        colors = colors_packed[:, :3].astype(jnp.float32)
        eff_sh: int | None = None
    elif sh_degree in (0, 1, 2):
        colors = colors_packed.astype(jnp.float32)
        eff_sh = sh_degree
    elif sh_degree == 3:
        if sh_compression_mode is SHCompressionMode.NONE:
            colors = colors_packed.astype(jnp.float32)
        else:
            if sh_compressed is not None:
                packed_bits, decode_scales = sh_compressed
            else:
                packed_bits, decode_scales = compress_sh3(
                    colors_packed.reshape((-1, 16, 3)), opacities, sh_compression_mode
                )
            colors = decompress_sh3(packed_bits, decode_scales, sh_compression_mode).astype(
                jnp.float32
            )
        eff_sh = 3
    else:
        raise ValueError(f"Unsupported sh_degree={sh_degree}")
    return means, quats, scales, opacities, colors, eff_sh


def _resolve_color_mode(scene_sh_degree: int, sh_compression_mode: SHCompressionMode) -> int:
    if scene_sh_degree == -1:
        return 0
    if scene_sh_degree in (0, 1, 2):
        return 1
    if scene_sh_degree == 3:
        if sh_compression_mode is SHCompressionMode.NONE:
            return 2
        if sh_compression_mode is SHCompressionMode.PACKED_32B:
            return 3
        if sh_compression_mode is SHCompressionMode.PACKED_16B:
            return 4
    raise ValueError(
        f"Unsupported sh_degree={scene_sh_degree}, sh_compression_mode={sh_compression_mode}"
    )


def _get_cached_sh_compressed(
    scene: GaussianInferenceScene,
) -> tuple[Array, Array] | None:
    """Return cached (packed_bits, decode_scales) for SH3 compressed scenes, caching on `scene`."""
    if scene.sh_degree != 3 or scene.sh_compression_mode in (None, SHCompressionMode.NONE):
        return None
    assert (
        scene.colors_packed is not None
        and scene.qso_packed is not None
        and scene.sh_compression_mode is not None
    )
    cache_key = (id(scene.colors_packed), id(scene.qso_packed), scene.sh_compression_mode)
    cached = getattr(scene, "_sh_compressed_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    opacities = scene.qso_packed[:, 7].astype(jnp.float32)
    comp = compress_sh3(
        scene.colors_packed.reshape((-1, 16, 3)),
        opacities,
        scene.sh_compression_mode,
    )
    scene._sh_compressed_cache = (cache_key, comp)
    return comp


_INFER_PROJ_BLOCK = 128


def _compute_block_aabb(
    means_planar: Array,
    qso_packed: Array,
    block: int = _INFER_PROJ_BLOCK,
) -> Array:
    """Precompute per-128-Gaussian world-space AABB + conservative max 3D extent.

    Layout per block (8 float32s, 32-byte aligned):
    ``[min_x, min_y, min_z, max_r3d, max_x, max_y, max_z, 0.0]``.
    ``max_r3d < 0`` marks an opacity-empty block; ``max_r3d = +inf`` marks an
    uncullable block containing non-finite active means or scales.
    """
    n = int(qso_packed.shape[0])
    n_blocks = (n + block - 1) // block
    pad = n_blocks * block - n
    mp = means_planar.astype(jnp.float32)  # [3, N]
    qso_so = qso_packed[:, 4:8].astype(jnp.float32)  # [N, 4] = [sx, sy, sz, opac]
    opac = qso_so[:, 3]
    s_max = jnp.max(jnp.abs(qso_so[:, 0:3]), axis=1)
    log_arg = jnp.maximum(opac * jnp.float32(1.0 / ALPHA_THRESHOLD), jnp.float32(1.0))
    ext = jnp.minimum(
        jnp.float32(GAUSSIAN_EXTEND),
        jnp.sqrt(jnp.maximum(jnp.float32(2.0) * jnp.log(log_arg), jnp.float32(0.0))),
    )
    r3d = ext * s_max

    active = opac >= jnp.float32(ALPHA_THRESHOLD)
    finite_m = jnp.all(jnp.isfinite(mp), axis=0)
    finite_r = jnp.isfinite(r3d)
    bad = active & ~(finite_m & finite_r)
    good = active & finite_m & finite_r

    if pad > 0:
        mp = jnp.pad(mp, ((0, 0), (0, pad)), constant_values=jnp.float32(0.0))
        r3d = jnp.pad(r3d, (0, pad), constant_values=jnp.float32(0.0))
        good = jnp.pad(good, (0, pad), constant_values=False)
        bad = jnp.pad(bad, (0, pad), constant_values=False)

    mp_b = mp.reshape(3, n_blocks, block)
    r3d_b = r3d.reshape(n_blocks, block)
    good_b = good.reshape(n_blocks, block)
    bad_b = bad.reshape(n_blocks, block)

    has_any = jnp.any(good_b, axis=1)
    has_bad = jnp.any(bad_b, axis=1)

    cmin = jnp.min(jnp.where(good_b[None, :, :], mp_b, jnp.float32(jnp.inf)), axis=2).T
    cmax = jnp.max(jnp.where(good_b[None, :, :], mp_b, jnp.float32(-jnp.inf)), axis=2).T
    rmax = jnp.max(jnp.where(good_b, r3d_b, jnp.float32(0.0)), axis=1)

    cmin = jnp.where(has_any[:, None], cmin - jnp.float32(1e-5), jnp.float32(0.0))
    cmax = jnp.where(has_any[:, None], cmax + jnp.float32(1e-5), jnp.float32(0.0))
    rmax = rmax * jnp.float32(1.0005) + jnp.float32(1e-5)
    rmax = jnp.where(has_bad, jnp.float32(jnp.inf), jnp.where(has_any, rmax, jnp.float32(-1.0)))

    zpad = jnp.zeros((n_blocks, 1), dtype=jnp.float32)
    return jnp.concatenate([cmin, rmax[:, None], cmax, zpad], axis=1)


def _get_cached_block_aabb(scene: GaussianInferenceScene) -> Array | None:
    """Return cached ``[n_blocks, 8]`` world-space block AABBs for frustum culling."""
    if scene.num_gaussians == 0 or scene.means_planar is None or scene.qso_packed is None:
        return None
    cache_key = (id(scene.means_planar), id(scene.qso_packed))
    cached = getattr(scene, "_block_aabb_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    aabb = _compute_block_aabb(scene.means_planar, scene.qso_packed)
    scene._block_aabb_cache = (cache_key, aabb)
    return aabb


def _infer_gpu_pipeline(
    means_planar: Array,
    qso_packed: Array,
    colors_packed: Array,
    viewmat: Array,
    K: Array,
    width: int,
    height: int,
    scene_sh_degree: int,
    effective_sh_degree: int,
    tile_size: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    eps2d: float,
    sh_compression_mode: SHCompressionMode,
    background: Array | None,
    *,
    backend: Literal["pallas", "cute"],
    sh_compressed: tuple[Array, Array] | None = None,
    block_aabb: Array | None = None,
    output_rgbt_f16: bool = False,
):
    _proj_sh_fn: Any
    _macro16_fn: Any
    _rgbt_f16_fn: Any
    if backend == "pallas":
        from splatax.pallas.inference_fused import (
            infer_proj_sh_pallas,
            infer_rasterize_macro16_pallas,
            infer_rasterize_rgbt_f16_pallas,
        )

        _proj_sh_fn = infer_proj_sh_pallas
        _macro16_fn = infer_rasterize_macro16_pallas
        _rgbt_f16_fn = infer_rasterize_rgbt_f16_pallas
    else:
        from splatax.kernels.inference_fused import (
            infer_proj_sh_cute,
            infer_rasterize_macro16_cute,
            infer_rasterize_rgbt_f16_cute,
        )

        _proj_sh_fn = infer_proj_sh_cute
        _macro16_fn = infer_rasterize_macro16_cute
        _rgbt_f16_fn = infer_rasterize_rgbt_f16_cute

    color_mode = _resolve_color_mode(scene_sh_degree, sh_compression_mode)
    comp = sh_compressed
    if color_mode in (3, 4) and comp is None:
        opacities = qso_packed[:, 7].astype(jnp.float32)
        comp = compress_sh3(colors_packed.reshape((-1, 16, 3)), opacities, sh_compression_mode)

    use_fused_aos = output_rgbt_f16
    eff_ts = 16 if tile_size == 8 else tile_size
    eff_tw = (width + eff_ts - 1) // eff_ts
    eff_th = (height + eff_ts - 1) // eff_ts
    proj_kw: dict[str, Any] = {
        "scene_sh_degree": scene_sh_degree,
        "eff_sh_degree": effective_sh_degree,
        "color_mode": color_mode,
        "eps2d": eps2d,
        "near_plane": near_plane,
        "far_plane": far_plane,
        "radius_clip": radius_clip,
        "sh_compressed": comp,
        "return_aos": use_fused_aos,
    }
    precomputed_counts: tuple[Array, bool] | None = None
    if backend == "pallas":
        from splatax.pallas.isect import should_use_inline_meta_3dgs

        n_gauss = int(qso_packed.shape[0])
        is_padded = isinstance(means_planar, jax.core.Tracer) or isinstance(
            viewmat, jax.core.Tracer
        )
        use_inl = should_use_inline_meta_3dgs(
            n_gauss,
            1,
            eff_tw,
            eff_th,
            sort=True,
            packed=False,
            x64=bool(jax.config.jax_enable_x64),
            use_accutile=True,
            has_lp=False,
            is_padded_call=is_padded,
            return_det_perm=False,
            return_compact_vis=False,
            coalesced_emit=None,
        )
    else:
        from splatax.kernels.isect import should_use_inline_meta_3dgs_cute

        use_inl = should_use_inline_meta_3dgs_cute(
            int(qso_packed.shape[0]),
            1,
            eff_tw,
            eff_th,
            sort=True,
            packed=False,
            x64=bool(jax.config.jax_enable_x64),
            use_accutile=True,
            has_ell=False,
            has_lp=False,
            coalesced_emit=None,
        )
    proj_kw["skip_culled_writes"] = True
    proj_kw["tile_count_spec"] = (eff_ts, eff_tw, eff_th, use_inl)
    proj_kw["skip_soa_when_aos"] = use_fused_aos
    if backend == "pallas" and block_aabb is not None:
        proj_kw["block_aabb"] = block_aabb
    proj_out = _proj_sh_fn(
        means_planar,
        qso_packed,
        colors_packed,
        viewmat,
        K,
        width,
        height,
        **proj_kw,
    )
    radii, means2d, depths, conics, opacities, colors_or_aos = proj_out[:6]
    if len(proj_out) > 6:
        precomputed_counts = (proj_out[6], use_inl)
    colors = colors_or_aos
    packed_aos = colors_or_aos if use_fused_aos else None
    can_skip_tail = not bool(jax.config.jax_enable_x64)
    bg = None if background is None else jnp.asarray(background, dtype=jnp.float32).reshape(1, 3)
    isect_extra: dict[str, Any] = {
        "_coalesced_emit": None,
        "_precomputed_counts": precomputed_counts,
        "_packed_aos": packed_aos,
    }

    if tile_size == 8:
        # HiGS two-level macro-tile pipeline: coarse 16x16 isect/sort + 4-warp 8x8 sub-tile culling
        _, isect_ids, flatten_ids, pair_count = isect_tiles(
            means2d,
            radii,
            depths,
            16,
            eff_tw,
            eff_th,
            sort=True,
            packed=False,
            conics=conics,
            opacities=opacities,
            _skip_tail=can_skip_tail,
            _return_pair_count=True,
            **isect_extra,
        )
        macro_offsets = isect_offset_encode(isect_ids, 1, eff_tw, eff_th, _pair_count=pair_count)
        return _macro16_fn(
            means2d,
            conics,
            colors,
            opacities,
            width,
            height,
            macro_offsets,
            flatten_ids,
            background=bg,
            pair_count=pair_count,
            output_rgbt_f16=output_rgbt_f16,
            packed_aos=packed_aos,
        )

    _, isect_ids, flatten_ids, pair_count = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        eff_tw,
        eff_th,
        sort=True,
        packed=False,
        conics=conics,
        opacities=opacities,
        _skip_tail=can_skip_tail,
        _return_pair_count=True,
        **isect_extra,
    )
    offsets = isect_offset_encode(isect_ids, 1, eff_tw, eff_th, _pair_count=pair_count)

    if output_rgbt_f16:
        return _rgbt_f16_fn(
            means2d,
            conics,
            colors,
            opacities,
            width,
            height,
            tile_size,
            offsets,
            flatten_ids,
            background=bg,
            pair_count=pair_count,
            packed_aos=packed_aos,
        )
    return rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        width,
        height,
        tile_size,
        offsets,
        flatten_ids,
        backgrounds=bg,
        packed=False,
        _pair_count=pair_count,
    )


def _render_inference_raw(
    means_planar: Array,
    qso_packed: Array,
    colors_packed: Array,
    viewmat: Array,
    K: Array,
    width: int,
    height: int,
    scene_sh_degree: int,
    effective_sh_degree: int,
    tile_size: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    eps2d: float,
    sh_compression_mode: SHCompressionMode,
    background: Array | None,
    *,
    sh_compressed: tuple[Array, Array] | None = None,
    block_aabb: Array | None = None,
) -> tuple[Array, Array]:
    if tile_size in (8, 16) and (_use_pallas(jnp.float32) or _use_cute(jnp.float32)):
        return _infer_gpu_pipeline(
            means_planar,
            qso_packed,
            colors_packed,
            viewmat,
            K,
            width,
            height,
            scene_sh_degree,
            effective_sh_degree,
            tile_size,
            near_plane,
            far_plane,
            radius_clip,
            eps2d,
            sh_compression_mode,
            background,
            backend="pallas" if _use_pallas(jnp.float32) else "cute",
            sh_compressed=sh_compressed,
            block_aabb=block_aabb,
            output_rgbt_f16=False,
        )

    means, quats, scales, opacities, colors, scene_sh = _unpack_inference_scene(
        means_planar,
        qso_packed,
        colors_packed,
        scene_sh_degree,
        sh_compression_mode,
        sh_compressed=sh_compressed,
    )
    if scene_sh is None:
        sh_arg: int | None = None
    else:
        sh_arg = min(int(effective_sh_degree), scene_sh)

    bg = None
    if background is not None:
        bg = jnp.asarray(background, dtype=jnp.float32).reshape(1, 3)

    renders, alphas, _ = rasterization(
        means=jax.lax.stop_gradient(means),
        quats=jax.lax.stop_gradient(quats),
        scales=jax.lax.stop_gradient(scales),
        opacities=jax.lax.stop_gradient(opacities),
        colors=jax.lax.stop_gradient(colors),
        viewmats=jnp.asarray(viewmat, dtype=jnp.float32)[None, :, :],
        Ks=jnp.asarray(K, dtype=jnp.float32)[None, :, :],
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        eps2d=eps2d,
        sh_degree=sh_arg,
        packed=False,
        tile_size=tile_size,
        backgrounds=bg,
        render_mode="RGB",
        camera_model="pinhole",
    )
    return renders, alphas


def _render_inference_rgbt_f16(
    means_planar: Array,
    qso_packed: Array,
    colors_packed: Array,
    viewmat: Array,
    K: Array,
    width: int,
    height: int,
    scene_sh_degree: int,
    effective_sh_degree: int,
    tile_size: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    eps2d: float,
    sh_compression_mode: SHCompressionMode,
    background: Array | None,
    *,
    sh_compressed: tuple[Array, Array] | None = None,
    block_aabb: Array | None = None,
) -> Array:
    """Zero-unpack inference render returning ``[1, H, W, 4]`` float16 RGBT directly."""
    if tile_size in (8, 16) and (_use_pallas(jnp.float32) or _use_cute(jnp.float32)):
        return _infer_gpu_pipeline(
            means_planar,
            qso_packed,
            colors_packed,
            viewmat,
            K,
            width,
            height,
            scene_sh_degree,
            effective_sh_degree,
            tile_size,
            near_plane,
            far_plane,
            radius_clip,
            eps2d,
            sh_compression_mode,
            background,
            backend="pallas" if _use_pallas(jnp.float32) else "cute",
            sh_compressed=sh_compressed,
            block_aabb=block_aabb,
            output_rgbt_f16=True,
        )
    renders, alphas = _render_inference_raw(
        means_planar,
        qso_packed,
        colors_packed,
        viewmat,
        K,
        width,
        height,
        scene_sh_degree,
        effective_sh_degree,
        tile_size,
        near_plane,
        far_plane,
        radius_clip,
        eps2d,
        sh_compression_mode,
        background,
        sh_compressed=sh_compressed,
    )
    transmittance = 1.0 - alphas
    return jnp.concatenate([renders, transmittance], axis=-1).astype(jnp.float16)


def _validate_inference_request(request: dict[str, Any]) -> dict[str, Any]:
    for key in ("sh_degree", "sh_compression_mode"):
        if key in request:
            raise TypeError(
                "sh_degree/sh_compression_mode are read from scene; "
                "cannot be overridden via request kwargs"
            )
    if "backgrounds" in request:
        raise TypeError(
            "rasterize_gaussian_inference_scene got unexpected keyword argument 'backgrounds'"
        )
    for key in _INFERENCE_UNSUPPORTED_FEATURES:
        if key in request:
            raise TypeError(f"Inference branch does not support {key}")
    for key in request:
        if key not in _INFERENCE_ACCEPTED_KWARGS:
            raise TypeError(
                f"rasterize_gaussian_inference_scene got unexpected keyword argument '{key}'"
            )

    render_mode = request.get("render_mode", "RGB")
    if render_mode != "RGB":
        raise TypeError(f"Inference branch supports render_mode='RGB' only; got '{render_mode}'")
    camera_model = request.get("camera_model", "pinhole")
    if camera_model != "pinhole":
        raise TypeError(
            f"Inference branch supports camera_model='pinhole' only; got '{camera_model}'"
        )
    tile_size = request.get("tile_size", 8)
    if tile_size not in (8, 16):
        raise TypeError(f"Inference branch supports tile_size in {{8, 16}}; got {tile_size}")

    return {
        "viewmat": request.get("viewmat"),
        "viewmats": request.get("viewmats"),
        "K": request.get("K"),
        "Ks": request.get("Ks"),
        "width": request.get("width"),
        "height": request.get("height"),
        "tile_size": tile_size,
        "near_plane": request.get("near_plane", 0.01),
        "far_plane": request.get("far_plane", 1e10),
        "radius_clip": request.get("radius_clip", 0.0),
        "eps2d": request.get("eps2d", 0.3),
        "background": request.get("background"),
    }


def _normalize_cameras(
    kwargs: dict[str, Any],
) -> tuple[Array, Array, dict[str, Any]]:
    viewmat = normalize_single_camera_matrix(
        kwargs.get("viewmat"),
        kwargs.get("viewmats"),
        single_name="viewmat",
        batched_name="viewmats",
    )
    K = normalize_single_camera_matrix(
        kwargs.get("K"),
        kwargs.get("Ks"),
        single_name="K",
        batched_name="Ks",
    )
    cleaned = {k: v for k, v in kwargs.items() if k not in ("viewmat", "viewmats", "K", "Ks")}
    return viewmat, K, cleaned


def _validate_out_buffer(out: RenderReturn, height: int, width: int) -> None:
    if out.frame.shape != (1, height, width, 3) or out.frame.dtype != jnp.float32:
        raise RuntimeError(
            f"out.frame expected shape [1, {height}, {width}, 3], dtype float32; "
            f"got shape {list(out.frame.shape)}, dtype {out.frame.dtype}"
        )
    alpha = out.metadata.get("alpha")
    if alpha is not None:
        if alpha.shape != (1, height, width, 1) or alpha.dtype != jnp.float32:
            raise RuntimeError(
                f"out.metadata['alpha'] expected shape [1, {height}, {width}, 1], "
                f"dtype float32; got shape {list(alpha.shape)}, dtype {alpha.dtype}"
            )


def rasterize_gaussian_inference_scene(
    scene: GaussianInferenceScene,
    *,
    out: RenderReturn | None = None,
    **request: Any,
) -> RenderReturn:
    """Render a :class:`GaussianInferenceScene` (stateless float32 RGB + alpha path)."""
    if not isinstance(scene, GaussianInferenceScene):
        raise TypeError(
            f"rasterize_gaussian_inference_scene requires a GaussianInferenceScene; "
            f"got {type(scene).__name__}"
        )
    if scene.is_empty():
        raise ValueError(
            "GaussianInferenceScene has been released and contains no packed "
            "tensors. Did you forget to rebuild the snapshot?"
        )

    validated = _validate_inference_request(request)
    viewmat, K, rest = _normalize_cameras(validated)

    height = rest["height"]
    width = rest["width"]
    if not isinstance(height, int) or height <= 0:
        raise ValueError(f"height must be a positive integer, got {height!r}")
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive integer, got {width!r}")

    if out is not None:
        _validate_out_buffer(out, height, width)

    assert scene.sh_degree is not None and scene.sh_compression_mode is not None
    sh_comp = _get_cached_sh_compressed(scene)
    block_aabb = _get_cached_block_aabb(scene)
    renders, alphas = _render_inference_raw(
        scene.means_planar,
        scene.qso_packed,
        scene.colors_packed,
        viewmat,
        K,
        width,
        height,
        scene.sh_degree,
        scene.sh_degree,
        rest["tile_size"],
        rest["near_plane"],
        rest["far_plane"],
        rest["radius_clip"],
        rest["eps2d"],
        scene.sh_compression_mode,
        rest["background"],
        sh_compressed=sh_comp,
        block_aabb=block_aabb,
    )

    if out is None:
        return RenderReturn(frame=renders, metadata={"alpha": alphas})
    out.frame = renders
    out.metadata.clear()
    out.metadata["alpha"] = alphas
    return out


__all__ = ["rasterize_gaussian_inference_scene"]
