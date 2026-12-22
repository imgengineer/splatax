# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import warnings
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ...utils import _unwrap_array as _unwrap
from ..functional.gaussian_inference import pack_gaussian_inference_scene
from ..sh_compression import SH_COMPRESSION_MAP, SHCompressionMode
from .base import Scene, _idx_dtype

_SH_COMPRESSION_MAP = SH_COMPRESSION_MAP


class GaussianInferenceScene(Scene):
    """Activated, packed Gaussian scene for inference rendering."""

    def __init__(self, id: str) -> None:
        super().__init__(id)
        self.means_planar: Array | None = None  # [3, N] float32
        self.qso_packed: Array | None = None  # [N, 8] float16
        self.colors_packed: Array | None = None  # varies by sh_degree
        self.sh_degree: int | None = None
        self.sh_compression_mode: SHCompressionMode | None = None
        self.num_gaussians: int = 0
        self._revision = 0
        self.component_names: list[str] = []
        self.component_index: Array = jnp.zeros((0,), dtype=_idx_dtype())
        self._sh_compressed_cache: tuple[tuple[Any, ...], tuple[Array, Array]] | None = None
        self._block_aabb_cache: tuple[tuple[Any, ...], Array] | None = None

    def is_empty(self) -> bool:
        """Return ``True`` if the scene holds no packed Gaussians, as after :meth:`release`."""
        return (
            self.means_planar is None
            or self.qso_packed is None
            or self.colors_packed is None
            or self.num_gaussians == 0
        )

    def release(self) -> None:
        """Drop the packed arrays and the component metadata, leaving the scene empty.

        Components can be added again with :meth:`put`.
        """
        self.means_planar = None
        self.qso_packed = None
        self.colors_packed = None
        self.sh_degree = None
        self.sh_compression_mode = None
        self.num_gaussians = 0
        self._revision += 1
        self.component_names = []
        self.component_index = jnp.zeros((0,), dtype=_idx_dtype())
        self._sh_compressed_cache = None
        self._block_aabb_cache = None

    def put(self, name: str, component: dict) -> None:
        """Add a packed component to the scene.

        ``component`` maps ``"means_planar"``, ``"qso_packed"`` and ``"colors_packed"`` to
        arrays in the layout produced by
        :func:`~splatax.scene.functional.pack_gaussian_inference_scene`, and ``"sh_degree"``
        and ``"sh_compression_mode"`` to the values used for packing. Shapes and dtypes are
        validated. A component added to a non-empty scene is concatenated to the existing
        arrays and must have the same ``sh_degree`` and ``sh_compression_mode``.

        Raises:
            ValueError: If ``name`` is empty or already present, an array has the wrong shape,
                or ``sh_degree`` or ``sh_compression_mode`` is invalid or differs from that of
                the scene.
            TypeError: If an array is not a ``jax.Array`` or has the wrong dtype, or
                ``sh_compression_mode`` is not an ``SHCompressionMode``.
        """
        if not name:
            raise ValueError("component name must not be empty")
        scene_empty = self.is_empty()
        if not scene_empty and name in self.component_names:
            raise ValueError(f"component '{name}' already present in GaussianInferenceScene")

        means_planar = component["means_planar"]
        qso_packed = component["qso_packed"]
        colors_packed = component["colors_packed"]
        sh_degree = component["sh_degree"]
        sh_compression_mode = component["sh_compression_mode"]

        n_local = self._validate_packed_component(
            means_planar, qso_packed, colors_packed, sh_degree, sh_compression_mode
        )

        if scene_empty:
            self.means_planar = means_planar
            self.qso_packed = qso_packed
            self.colors_packed = colors_packed
            self.sh_degree = sh_degree
            self.sh_compression_mode = sh_compression_mode
            self.num_gaussians = n_local
            self.component_names = [name]
            self.component_index = jnp.zeros((n_local,), dtype=_idx_dtype())
        else:
            if sh_degree != self.sh_degree:
                raise ValueError(
                    f"sh_degree mismatch: scene has {self.sh_degree}, component has {sh_degree}"
                )
            if sh_compression_mode != self.sh_compression_mode:
                raise ValueError(
                    f"sh_compression_mode mismatch: scene has "
                    f"{self.sh_compression_mode}, component has {sh_compression_mode}"
                )
            self.means_planar = jnp.concatenate([self.means_planar, means_planar], axis=1)
            self.qso_packed = jnp.concatenate([self.qso_packed, qso_packed], axis=0)
            self.colors_packed = jnp.concatenate([self.colors_packed, colors_packed], axis=0)
            self.component_names.append(name)
            self.component_index = jnp.concatenate(
                [
                    self.component_index,
                    jnp.full(
                        (n_local,),
                        len(self.component_names) - 1,
                        dtype=self.component_index.dtype,
                    ),
                ],
                axis=0,
            )
            self.num_gaussians += n_local
        self._revision += 1
        self._sh_compressed_cache = None
        self._block_aabb_cache = None

    @staticmethod
    def _validate_packed_component(
        means_planar: Array,
        qso_packed: Array,
        colors_packed: Array,
        sh_degree: int,
        sh_compression_mode: SHCompressionMode,
    ) -> int:
        for name, arr in (
            ("means_planar", means_planar),
            ("qso_packed", qso_packed),
            ("colors_packed", colors_packed),
        ):
            if not isinstance(arr, Array):
                raise TypeError(f"{name} must be a jax.Array")

        if means_planar.ndim != 2 or means_planar.shape[0] != 3:
            raise ValueError(f"means_planar must have shape [3, N]; got {list(means_planar.shape)}")
        if qso_packed.ndim != 2 or qso_packed.shape[1] != 8:
            raise ValueError(f"qso_packed must have shape [N, 8]; got {list(qso_packed.shape)}")

        n_local = int(qso_packed.shape[0])
        if means_planar.shape[1] != n_local:
            raise ValueError(
                f"means_planar.shape[1] ({means_planar.shape[1]}) must match "
                f"qso_packed.shape[0] ({n_local})"
            )
        if colors_packed.ndim < 2 or colors_packed.shape[0] != n_local:
            raise ValueError(
                f"colors_packed.shape[0] must match N={n_local}; "
                f"got shape {list(colors_packed.shape)}"
            )

        if means_planar.dtype != jnp.float32:
            raise TypeError(f"means_planar must have dtype float32; got {means_planar.dtype}")
        if qso_packed.dtype != jnp.float16:
            raise TypeError(f"qso_packed must have dtype float16; got {qso_packed.dtype}")

        if not isinstance(sh_compression_mode, SHCompressionMode):
            raise TypeError(
                "sh_compression_mode must be an SHCompressionMode; "
                f"got {type(sh_compression_mode).__name__}"
            )
        if sh_compression_mode is not SHCompressionMode.NONE and sh_degree != 3:
            raise ValueError(
                f"sh_compression_mode={sh_compression_mode} requires sh_degree=3; "
                f"got sh_degree={sh_degree}"
            )

        expected_shape: tuple[int, ...]
        if sh_degree == -1:
            expected_shape = (n_local, 4)
            expected_dtype = jnp.float16
        elif sh_degree in (0, 1, 2):
            expected_shape = (n_local, (sh_degree + 1) ** 2, 3)
            expected_dtype = jnp.float32
        elif sh_degree == 3 and sh_compression_mode is SHCompressionMode.NONE:
            expected_shape = (n_local, 16, 3)
            expected_dtype = jnp.float16
        elif sh_degree == 3 and sh_compression_mode in (
            SHCompressionMode.PACKED_32B,
            SHCompressionMode.PACKED_16B,
        ):
            expected_shape = (n_local, 48)
            expected_dtype = jnp.float16
        else:
            raise ValueError(f"sh_degree must be one of [-1, 0, 1, 2, 3]; got {sh_degree}")

        if tuple(colors_packed.shape) != expected_shape:
            raise ValueError(
                f"colors_packed must have shape {list(expected_shape)} for "
                f"sh_degree={sh_degree}, sh_compression_mode={sh_compression_mode}; "
                f"got {list(colors_packed.shape)}"
            )
        if colors_packed.dtype != expected_dtype:
            raise TypeError(
                f"colors_packed must have dtype {expected_dtype}; got {colors_packed.dtype}"
            )
        return n_local

    def get(self, component: str | int) -> dict:
        """Return the packed arrays of one component, selected by name or index.

        Returns:
            Dictionary with the component ``"name"`` and ``"index"``, its boolean ``"mask"``
            over all Gaussians, the parts of ``"means_planar"``, ``"qso_packed"`` and
            ``"colors_packed"`` that belong to it, and the ``"sh_degree"`` and
            ``"sh_compression_mode"`` of the scene.

        Raises:
            RuntimeError: If the scene is empty.
            KeyError: If the component does not exist.
        """
        if self.is_empty():
            raise RuntimeError(
                "GaussianInferenceScene has been released and contains no packed tensors"
            )
        if isinstance(component, int):
            if component < 0 or component >= len(self.component_names):
                raise KeyError(f"'{component}'")
            comp_id = component
        else:
            if component not in self.component_names:
                raise KeyError(f"'{component}'")
            comp_id = self.component_names.index(component)

        assert (
            self.means_planar is not None
            and self.qso_packed is not None
            and self.colors_packed is not None
        )
        mask = self.component_index == comp_id
        return {
            "name": self.component_names[comp_id],
            "index": comp_id,
            "mask": mask,
            "means_planar": self.means_planar[:, mask],
            "qso_packed": self.qso_packed[mask],
            "colors_packed": self.colors_packed[mask],
            "sh_degree": self.sh_degree,
            "sh_compression_mode": self.sh_compression_mode,
        }

    @classmethod
    def from_gaussian_scene(
        cls,
        scene: Any,
        *,
        id: str,
        sh_compression: str = "none",
    ) -> GaussianInferenceScene:
        """Build a :class:`GaussianInferenceScene` from a training :class:`GaussianScene`."""
        if hasattr(scene, "component_names") and len(scene.component_names) > 1:
            raise ValueError(
                "from_gaussian_scene does not support multi-component scenes; "
                "convert each component individually via from_gaussian_tensors"
            )

        splats = scene.splats
        if "features" in splats:
            raise ValueError(
                "from_gaussian_scene does not support appearance-optimized scenes "
                "(splats contain 'features'). Bake activated per-view RGB and use "
                "from_gaussian_tensors() instead."
            )

        means = _unwrap(splats["means"]).astype(jnp.float32)
        raw_quats = _unwrap(splats["quats"]).astype(jnp.float32)
        q_norm = jnp.maximum(jnp.linalg.norm(raw_quats, axis=-1, keepdims=True), 1e-12)
        quats = raw_quats / q_norm
        scales = jnp.exp(_unwrap(splats["scales"]).astype(jnp.float32))
        opacities = jax.nn.sigmoid(_unwrap(splats["opacities"]).astype(jnp.float32))

        for act_name, act_arr in (
            ("quats (after normalize)", quats),
            ("scales (after exp)", scales),
            ("opacities (after sigmoid)", opacities),
        ):
            if not bool(jnp.all(jnp.isfinite(act_arr))):
                raise ValueError(
                    f"from_gaussian_scene: {act_name} contains NaN or Inf after activation"
                )

        colors = splats.get("colors", None)
        if colors is not None:
            colors = _unwrap(colors).astype(jnp.float32)
        else:
            sh0 = splats.get("sh0", None)
            if sh0 is not None and "shN" in splats:
                colors = jnp.concatenate(
                    [
                        _unwrap(sh0).astype(jnp.float32),
                        _unwrap(splats["shN"]).astype(jnp.float32),
                    ],
                    axis=1,
                )
            elif sh0 is not None:
                warnings.warn(
                    "GaussianScene has sh0 but no shN; degrading to SH degree 0",
                    UserWarning,
                    stacklevel=2,
                )
                colors = _unwrap(sh0).astype(jnp.float32)
        if colors is None:
            raise ValueError("GaussianScene must contain 'colors' or 'sh0' in splats")

        if colors.ndim == 3:
            K_sh = int(colors.shape[1])
            basis_width = math.isqrt(K_sh)
            if basis_width * basis_width != K_sh:
                raise ValueError(f"colors SH basis dimension must be a perfect square; got {K_sh}")
            sh_degree_val: int | None = basis_width - 1
        else:
            sh_degree_val = None

        return cls._build(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            sh_degree=sh_degree_val,
            sh_compression=sh_compression,
            id=id,
            skip_activation_checks=True,
        )

    @classmethod
    def from_gaussian_tensors(
        cls,
        means: Array,
        quats: Array,
        scales: Array,
        opacities: Array,
        colors: Array,
        sh_degree: int | None,
        sh_compression: str,
        *,
        id: str,
    ) -> GaussianInferenceScene:
        """Build a :class:`GaussianInferenceScene` from pre-activated arrays."""
        return cls._build(
            means=jnp.asarray(means),
            quats=jnp.asarray(quats),
            scales=jnp.asarray(scales),
            opacities=jnp.asarray(opacities),
            colors=jnp.asarray(colors),
            sh_degree=sh_degree,
            sh_compression=sh_compression,
            id=id,
            skip_activation_checks=False,
        )

    @classmethod
    def _build(
        cls,
        *,
        means: Array,
        quats: Array,
        scales: Array,
        opacities: Array,
        colors: Array,
        sh_degree: int | None,
        sh_compression: str,
        id: str,
        skip_activation_checks: bool,
    ) -> GaussianInferenceScene:
        if sh_compression not in _SH_COMPRESSION_MAP:
            raise ValueError(
                f"sh_compression must be one of {{'none', '32b', '16b'}}; got '{sh_compression}'"
            )
        sh_compression_mode = _SH_COMPRESSION_MAP[sh_compression]

        if means.ndim != 2 or means.shape[1] != 3:
            raise ValueError(f"means must have shape [N, 3]; got {list(means.shape)}")

        if sh_degree is not None and sh_degree >= 0:
            if colors.ndim != 3:
                raise ValueError(
                    f"sh_degree={sh_degree} requires colors to be 3-D [N, K, 3]; "
                    f"got {colors.ndim}-D shape {list(colors.shape)}"
                )
            expected_K = (sh_degree + 1) ** 2
            if colors.shape[1] != expected_K:
                raise ValueError(
                    f"sh_degree={sh_degree} requires colors.shape[1]={expected_K} "
                    f"(got {colors.shape[1]})"
                )
        elif sh_degree is None or sh_degree < 0:
            if colors.ndim != 2:
                raise ValueError(
                    f"sh_degree=None (pre-activated RGB) requires colors to be "
                    f"2-D [N, 3]; got {colors.ndim}-D shape {list(colors.shape)}"
                )

        if sh_compression_mode is not SHCompressionMode.NONE and sh_degree != 3:
            raise ValueError(
                f"sh_compression='{sh_compression}' requires sh_degree=3; got sh_degree={sh_degree}"
            )

        if not skip_activation_checks:
            _check_activation_contract(means, quats, scales, opacities, colors)

        means = jax.lax.stop_gradient(means)
        quats = jax.lax.stop_gradient(quats)
        scales = jax.lax.stop_gradient(scales)
        opacities = jax.lax.stop_gradient(opacities)
        colors = jax.lax.stop_gradient(colors)

        fp16_max = float(jnp.finfo(jnp.float16).max)
        clamp_warnings: list[tuple[str, int, float, float, int]] = []
        _check_fp16_range(scales, "scales", fp16_max, clamp_warnings)
        _check_fp16_range(colors, "colors", fp16_max, clamp_warnings)
        if clamp_warnings:
            msg_lines = ["GaussianInferenceScene: fp16 clamping applied:"]
            for name, count, orig_min, orig_max, nonfinite_count in clamp_warnings:
                msg = (
                    f"  {name}: clamped {count} elements "
                    f"(original range [{orig_min:.4g}, {orig_max:.4g}])"
                )
                if nonfinite_count > 0:
                    msg += f" ({nonfinite_count} non-finite)"
                msg_lines.append(msg)
            warnings.warn("\n".join(msg_lines), RuntimeWarning, stacklevel=3)

        sh_deg = -1 if sh_degree is None else int(sh_degree)
        means_planar, qso_packed, colors_packed = pack_gaussian_inference_scene(
            means,
            quats,
            scales,
            opacities,
            colors,
            sh_deg,
            sh_compression_mode,
        )

        scene = cls(id)
        scene.put(
            id,
            {
                "means_planar": means_planar,
                "qso_packed": qso_packed,
                "colors_packed": colors_packed,
                "sh_degree": sh_deg,
                "sh_compression_mode": sh_compression_mode,
            },
        )
        return scene


def _check_activation_contract(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array,
    colors: Array,
) -> None:
    for name, arr in (
        ("means", means),
        ("quats", quats),
        ("scales", scales),
        ("opacities", opacities),
        ("colors", colors),
    ):
        bad = ~jnp.isfinite(arr)
        if bool(jnp.any(bad)):
            indices = jnp.nonzero(bad.reshape(-1))[0].tolist()
            display = indices[:10]
            suffix = f"... ({len(indices)} total)" if len(indices) > 10 else ""
            raise ValueError(f"tensor '{name}' contains NaN or Inf at indices {display}{suffix}")

    bad_scales = scales <= 0.0
    if bool(jnp.any(bad_scales)):
        indices = jnp.nonzero(jnp.any(bad_scales, axis=-1))[0].tolist()
        display = indices[:10]
        suffix = f"... ({len(indices)} total)" if len(indices) > 10 else ""
        raise ValueError(
            f"scales contain non-positive values at indices {display}{suffix}; "
            "did you forget to call exp()?"
        )

    bad_opacities = (opacities < 0.0) | (opacities > 1.0)
    if bool(jnp.any(bad_opacities)):
        indices = jnp.nonzero(bad_opacities)[0].tolist()
        display = indices[:10]
        suffix = f"... ({len(indices)} total)" if len(indices) > 10 else ""
        raise ValueError(
            f"opacities outside [0, 1] at indices {display}{suffix}; "
            "did you forget to call sigmoid()?"
        )

    norms = jnp.linalg.norm(quats, axis=-1)
    bad_norms = jnp.abs(norms - 1.0) > 1e-3
    if bool(jnp.any(bad_norms)):
        indices = jnp.nonzero(bad_norms)[0].tolist()
        display = indices[:10]
        suffix = f"... ({len(indices)} total)" if len(indices) > 10 else ""
        raise ValueError(
            f"quats are not unit-norm at indices {display}{suffix}; "
            "did you forget to normalize quats?"
        )


def _check_fp16_range(
    arr: Array,
    name: str,
    fp16_max: float,
    warnings_list: list[tuple[str, int, float, float, int]],
) -> None:
    nonfinite = ~jnp.isfinite(arr)
    exceed_mask = (jnp.abs(arr) > fp16_max) | nonfinite
    count = int(jnp.sum(exceed_mask))
    if count > 0:
        finite_vals = arr[jnp.isfinite(arr)]
        if finite_vals.size > 0:
            orig_min = float(jnp.min(finite_vals))
            orig_max = float(jnp.max(finite_vals))
        else:
            orig_min = float("nan")
            orig_max = float("nan")
        warnings_list.append((name, count, orig_min, orig_max, int(jnp.sum(nonfinite))))


__all__ = ["GaussianInferenceScene"]
