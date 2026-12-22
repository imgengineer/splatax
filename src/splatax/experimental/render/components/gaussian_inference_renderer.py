# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Stateful Gaussian Inference renderer component."""

from __future__ import annotations

import contextlib
from collections import OrderedDict
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from splatax._ops import _use_cute, _use_pallas
from splatax._rendering_tiles import _render_with_retry
from splatax.scene import GaussianInferenceScene

from .._validation import RENDERER_UNSUPPORTED_KWARGS, normalize_single_camera_matrix
from ..functional.gaussian_inference import (
    _get_cached_block_aabb,
    _get_cached_sh_compressed,
    _render_inference_raw,
)
from ..types import RenderReturn

_RENDERER_UNSUPPORTED_KWARGS = RENDERER_UNSUPPORTED_KWARGS


class GaussianInferenceRenderer:
    """Stateful Inference renderer returning ``[1, H, W, 4]`` float16 RGBT frames.

    Channel 3 is transmittance ``T = 1 - alpha``, matching ``gsplat``'s native
    ``GaussianInferenceRenderer``.
    """

    def __init__(self, scene: Any, *, tile_size: int = 8) -> None:
        if not isinstance(scene, GaussianInferenceScene):
            raise TypeError(
                f"GaussianInferenceRenderer requires a GaussianInferenceScene; "
                f"got {type(scene).__name__}"
            )
        if scene.is_empty():
            raise ValueError(
                "GaussianInferenceScene has been released and contains no packed "
                "tensors. Did you forget to rebuild the snapshot?"
            )
        if tile_size not in (8, 16):
            raise ValueError(f"tile_size must be 8 or 16; got {tile_size}")

        self._scene: GaussianInferenceScene | None = scene
        self._num_gaussians: int = int(scene.num_gaussians)
        self._scene_revision = scene._revision
        self._tile_size: int = int(tile_size)
        self._released: bool = False
        self._jit_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._jit_cache_maxsize: int = 32
        self._checked_view: tuple[Any, Array, Array] | None = None
        self._sh_compressed: tuple[Array, Array] | None = _get_cached_sh_compressed(scene)
        self._block_aabb: Array | None = _get_cached_block_aabb(scene)

    def _get_compiled(
        self,
        width: int,
        height: int,
        tile_size: int,
        eff_sh_degree: int,
        has_bg: bool,
        near_plane: float,
        far_plane: float,
        radius_clip: float,
        eps2d: float,
    ):
        use_cute_f32 = _use_cute(jnp.float32)
        use_pallas_f32 = _use_pallas(jnp.float32)
        key = (
            width,
            height,
            tile_size,
            eff_sh_degree,
            has_bg,
            near_plane,
            far_plane,
            radius_clip,
            eps2d,
            use_cute_f32,
            use_pallas_f32,
            bool(jax.config.jax_enable_x64),
        )
        cached = self._jit_cache.get(key)
        if cached is not None:
            self._jit_cache.move_to_end(key)
            return key, *cached
        scene = self._scene
        assert (
            scene is not None
            and scene.sh_degree is not None
            and scene.sh_compression_mode is not None
        )
        scene_sh = int(scene.sh_degree)
        comp_mode = scene.sh_compression_mode

        @partial(jax.jit, static_argnames=("max_isects",))
        def _impl(
            means_planar: Array,
            qso_packed: Array,
            colors_packed: Array,
            viewmat: Array,
            K: Array,
            bg: Array | None,
            sh_compressed: tuple[Array, Array] | None,
            block_aabb: Array | None,
            *,
            max_isects: int | None,
        ):
            return _render_inference_raw(
                means_planar,
                qso_packed,
                colors_packed,
                viewmat,
                K,
                width,
                height,
                scene_sh,
                eff_sh_degree,
                tile_size,
                near_plane,
                far_plane,
                radius_clip,
                eps2d,
                comp_mode,
                bg,
                sh_compressed=sh_compressed,
                block_aabb=block_aabb,
                output_rgbt_f16=True,
                max_isects=max_isects,
            )

        fn = _impl
        self._jit_cache[key] = (fn, None)
        while len(self._jit_cache) > self._jit_cache_maxsize:
            _, (evicted, _) = self._jit_cache.popitem(last=False)
            if hasattr(evicted, "clear_cache"):
                evicted.clear_cache()
        return key, fn, None

    def render(
        self,
        *,
        viewmat: Array | None = None,
        viewmats: Array | None = None,
        K: Array | None = None,
        Ks: Array | None = None,
        width: int,
        height: int,
        tile_size: int | None = None,
        near_plane: float = 0.01,
        far_plane: float = 1e10,
        radius_clip: float = 0.0,
        eps2d: float = 0.3,
        background: Array | None = None,
        sh_degree: int | None = None,
        out: RenderReturn | None = None,
        **kwargs: Any,
    ) -> RenderReturn:
        """Render the scene from a single camera.

        Exactly one of ``viewmat`` ``(4, 4)`` and ``viewmats`` ``(1, 4, 4)``, and exactly one
        of ``K`` ``(3, 3)`` and ``Ks`` ``(1, 3, 3)``, must be given. ``tile_size`` (8 or 16)
        overrides the value given at construction, ``sh_degree`` defaults to the SH degree of
        the scene, and ``background`` is an optional RGB color. ``near_plane``,
        ``far_plane``, ``radius_clip`` and ``eps2d`` have the same meaning as in
        :func:`~splatax.rasterization`. The compiled function is cached for each combination
        of image size and settings. If intersections overflow, the renderer grows
        the buffer, retries the frame and reuses the new capacity for later views.
        Inside an enclosing JIT, check the returned overflow metadata on the host.

        Args:
            out: Optional result object to fill instead of creating a new one. Its ``frame``
                must be a float16 array of shape ``(1, height, width, 4)``; its ``frame`` and
                ``metadata`` are replaced and ``out`` is returned.

        Returns:
            :class:`~splatax.experimental.RenderReturn` whose ``frame`` is a float16 RGBT image
            of shape ``(1, height, width, 4)``, with the transmittance ``1 - alpha`` in the
            last channel.

        Raises:
            RuntimeError: If the renderer was released, the scene changed after
                construction, the camera arguments are invalid, or ``out`` has
                the wrong shape or dtype.
            TypeError: If an unsupported or unknown keyword argument is passed.
            ValueError: If ``tile_size`` is not 8 or 16.
        """
        if self._released or self._scene is None:
            raise RuntimeError("GaussianInferenceRenderer has been released; cannot render")
        if (
            self._scene._revision != self._scene_revision
            or self._scene.num_gaussians != self._num_gaussians
        ):
            raise RuntimeError(
                "Scene was mutated after renderer creation. "
                "Create a new GaussianInferenceRenderer after modifying the scene."
            )

        for key in kwargs:
            if key in _RENDERER_UNSUPPORTED_KWARGS:
                raise TypeError(f"GaussianInferenceRenderer.render() does not support {key}")
            raise TypeError(
                f"GaussianInferenceRenderer.render() got unexpected keyword argument '{key}'"
            )

        viewmat_t = self._normalize_viewmat(viewmat, viewmats)
        K_t = self._normalize_K(K, Ks)

        effective_tile_size = tile_size if tile_size is not None else self._tile_size
        if effective_tile_size not in (8, 16):
            raise ValueError(f"tile_size must be 8 or 16; got {effective_tile_size}")

        assert self._scene.sh_degree is not None
        effective_sh_degree = (
            int(sh_degree) if sh_degree is not None else int(self._scene.sh_degree)
        )

        if out is not None:
            self._validate_half4_out_buffer(out, height, width)

        bg_arr = jnp.asarray(background, dtype=jnp.float32) if background is not None else None
        key, fn, capacity = self._get_compiled(
            int(width),
            int(height),
            int(effective_tile_size),
            effective_sh_degree,
            bg_arr is not None,
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            float(eps2d),
        )
        metadata = {"format": "RGBT", "channels": "RGBT"}
        args = (
            self._scene.means_planar,
            self._scene.qso_packed,
            self._scene.colors_packed,
            viewmat_t,
            K_t,
            bg_arr,
            self._sh_compressed,
            self._block_aabb,
        )
        # JAX matrices are immutable. The same projection and static settings have
        # the same intersection count, even when the background changes.
        vm = viewmat if viewmat is not None else viewmats
        intrinsics = K if K is not None else Ks
        last = self._checked_view
        if last is not None and last[0] is fn and last[1] is vm and last[2] is intrinsics:
            rgbt, _, _ = fn(*args, max_isects=capacity)
        else:
            rgbt, grown = _render_with_retry(fn, *args, max_isects=capacity, metadata=metadata)
            if grown != capacity:
                self._jit_cache[key] = (fn, grown)
            if (
                isinstance(vm, Array)
                and isinstance(intrinsics, Array)
                and not isinstance(rgbt, jax.core.Tracer)
            ):
                self._checked_view = (fn, vm, intrinsics)

        if out is None:
            return RenderReturn(frame=rgbt, metadata=metadata)
        out.frame = rgbt
        out.metadata.clear()
        out.metadata.update(metadata)
        return out

    def release(self) -> None:
        """Drop the references to the scene, the cached SH data and the compiled functions.

        Later :meth:`render` calls raise ``RuntimeError``. Leaving a ``with`` block that uses
        the renderer calls this method.
        """
        self._released = True
        self._scene = None
        self._num_gaussians = 0
        self._sh_compressed = None
        self._block_aabb = None
        self._checked_view = None
        self._jit_cache.clear()

    @property
    def is_released(self) -> bool:
        """Whether :meth:`release` has been called."""
        return self._released

    @property
    def num_gaussians(self) -> int:
        """Number of Gaussians the renderer was created for, or ``0`` after :meth:`release`."""
        return 0 if self._released else self._num_gaussians

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.release()

    def __enter__(self) -> GaussianInferenceRenderer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    @staticmethod
    def _normalize_viewmat(viewmat: Array | None, viewmats: Array | None) -> Array:
        return normalize_single_camera_matrix(
            viewmat, viewmats, single_name="viewmat", batched_name="viewmats"
        )

    @staticmethod
    def _normalize_K(K: Array | None, Ks: Array | None) -> Array:
        return normalize_single_camera_matrix(K, Ks, single_name="K", batched_name="Ks")

    @staticmethod
    def _validate_half4_out_buffer(out: RenderReturn, height: int, width: int) -> None:
        frame = out.frame
        if frame.shape != (1, height, width, 4) or frame.dtype != jnp.float16:
            raise RuntimeError(
                f"out.frame expected shape [1, {height}, {width}, 4], dtype float16; "
                f"got shape {list(frame.shape)}, dtype {frame.dtype}"
            )


__all__ = ["GaussianInferenceRenderer"]
