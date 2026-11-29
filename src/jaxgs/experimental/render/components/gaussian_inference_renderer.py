# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stateful Gaussian Inference renderer component."""

from __future__ import annotations

from typing import Any, Optional

import jax
import jax.numpy as jnp
from jax import Array

from jaxgs.scene import GaussianInferenceScene, SHCompressionMode

from .._sh_codec import compress_sh3
from ..functional.gaussian_inference import _render_inference_rgbt_f16
from ..types import RenderReturn

_RENDERER_UNSUPPORTED_KWARGS = frozenset(
    {
        "with_ut",
        "with_eval3d",
        "absgrad",
        "sparse_grad",
        "distributed",
        "packed",
        "segmented",
        "return_normals",
        "covars",
        "rays",
        "radial_coeffs",
        "tangential_coeffs",
        "thin_prism_coeffs",
        "ftheta_coeffs",
        "lidar_coeffs",
        "external_distortion_coeffs",
        "rolling_shutter",
        "viewmats_rs",
        "extra_signals",
        "extra_signals_sh_degree",
        "rasterize_mode",
        "channel_chunk",
        "global_z_order",
        "ut_params",
        "colors",
        "render_mode",
        "camera_model",
        "backgrounds",
        "sh_compression_mode",
    }
)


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

        self._scene: Optional[GaussianInferenceScene] = scene
        self._num_gaussians: int = int(scene.num_gaussians)
        self._tile_size: int = int(tile_size)
        self._released: bool = False
        self._jit_cache: dict[tuple[Any, ...], Any] = {}
        self._sh_compressed: Optional[tuple[Array, Array]] = None
        if scene.sh_degree == 3 and scene.sh_compression_mode is not SHCompressionMode.NONE:
            opacities = scene.qso_packed[:, 7].astype(jnp.float32)
            self._sh_compressed = compress_sh3(
                scene.colors_packed.reshape((-1, 16, 3)),
                opacities,
                scene.sh_compression_mode,
            )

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
        )
        fn = self._jit_cache.get(key)
        if fn is None:
            scene = self._scene
            assert scene is not None
            scene_sh = int(scene.sh_degree)
            comp_mode = scene.sh_compression_mode

            @jax.jit
            def _impl(
                means_planar: Array,
                qso_packed: Array,
                colors_packed: Array,
                viewmat: Array,
                K: Array,
                bg: Optional[Array],
                sh_compressed: Optional[tuple[Array, Array]],
            ) -> Array:
                return _render_inference_rgbt_f16(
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
                )

            fn = _impl
            self._jit_cache[key] = fn
        return fn

    def render(
        self,
        *,
        viewmat: Optional[Array] = None,
        viewmats: Optional[Array] = None,
        K: Optional[Array] = None,
        Ks: Optional[Array] = None,
        width: int,
        height: int,
        tile_size: Optional[int] = None,
        near_plane: float = 0.01,
        far_plane: float = 1e10,
        radius_clip: float = 0.0,
        eps2d: float = 0.3,
        background: Optional[Array] = None,
        sh_degree: Optional[int] = None,
        out: Optional[RenderReturn] = None,
        **kwargs: Any,
    ) -> RenderReturn:
        if self._released or self._scene is None:
            raise RuntimeError("GaussianInferenceRenderer has been released; cannot render")
        if self._scene.num_gaussians != self._num_gaussians:
            raise RuntimeError(
                f"Scene was mutated after renderer creation "
                f"(scene has {self._scene.num_gaussians} Gaussians, "
                f"renderer was built for {self._num_gaussians}). "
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

        effective_sh_degree = (
            int(sh_degree) if sh_degree is not None else int(self._scene.sh_degree)
        )

        if out is not None:
            self._validate_half4_out_buffer(out, height, width)

        bg_arr = jnp.asarray(background, dtype=jnp.float32) if background is not None else None
        fn = self._get_compiled(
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
        rgbt = fn(
            self._scene.means_planar,
            self._scene.qso_packed,
            self._scene.colors_packed,
            viewmat_t,
            K_t,
            bg_arr,
            self._sh_compressed,
        )

        metadata = {"format": "RGBT", "channels": "RGBT"}
        if out is None:
            return RenderReturn(frame=rgbt, metadata=metadata)
        out.frame = rgbt
        out.metadata.clear()
        out.metadata.update(metadata)
        return out

    def release(self) -> None:
        self._released = True
        self._scene = None
        self._num_gaussians = 0
        self._sh_compressed = None
        self._jit_cache.clear()

    @property
    def is_released(self) -> bool:
        return self._released

    @property
    def num_gaussians(self) -> int:
        return 0 if self._released else self._num_gaussians

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass

    def __enter__(self) -> GaussianInferenceRenderer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    @staticmethod
    def _normalize_viewmat(viewmat: Optional[Array], viewmats: Optional[Array]) -> Array:
        if viewmat is not None and viewmats is not None:
            raise RuntimeError("pass exactly one of viewmat or viewmats, not both")
        if viewmat is None and viewmats is None:
            raise RuntimeError("pass exactly one of viewmat or viewmats")
        if viewmats is not None:
            arr = jnp.asarray(viewmats)
            if arr.shape[0] > 1:
                raise RuntimeError(
                    f"Inference branch supports single camera (leading dim == 1); "
                    f"got viewmats with leading dim {arr.shape[0]}"
                )
            return arr[0]
        return jnp.asarray(viewmat)

    @staticmethod
    def _normalize_K(K: Optional[Array], Ks: Optional[Array]) -> Array:
        if K is not None and Ks is not None:
            raise RuntimeError("pass exactly one of K or Ks, not both")
        if K is None and Ks is None:
            raise RuntimeError("pass exactly one of K or Ks")
        if Ks is not None:
            arr = jnp.asarray(Ks)
            if arr.shape[0] > 1:
                raise RuntimeError(
                    f"Inference branch supports single camera (leading dim == 1); "
                    f"got Ks with leading dim {arr.shape[0]}"
                )
            return arr[0]
        return jnp.asarray(K)

    @staticmethod
    def _validate_half4_out_buffer(out: RenderReturn, height: int, width: int) -> None:
        frame = out.frame
        if frame.shape != (1, height, width, 4) or frame.dtype != jnp.float16:
            raise RuntimeError(
                f"out.frame expected shape [1, {height}, {width}, 4], dtype float16; "
                f"got shape {list(frame.shape)}, dtype {frame.dtype}"
            )


__all__ = ["GaussianInferenceRenderer"]
