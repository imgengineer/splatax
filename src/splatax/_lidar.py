# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Spinning LiDAR model parameters, coordinate transforms, and tiling matching gsplat.cuda._lidar."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array


class SpinningDirection(Enum):
    """Direction of rotation of a spinning LiDAR, also used as the orientation of a :class:`FOV`.

    ``COUNTER_CLOCKWISE`` runs towards increasing angles (for azimuth, from ``+x`` towards
    ``+y``) and ``CLOCKWISE`` towards decreasing angles.
    """

    CLOCKWISE = 0
    COUNTER_CLOCKWISE = 1


def relative_clock_rotation(
    angle: Array | float,
    reference: Array | float,
    direction: SpinningDirection,
) -> Array:
    """Unsigned angle from `reference` to `angle` along `direction` in [0, 2*pi)."""
    a = jnp.asarray(angle, dtype=jnp.float32)
    r = jnp.asarray(reference, dtype=jnp.float32)
    diff = (a - r) if direction == SpinningDirection.COUNTER_CLOCKWISE else (r - a)
    return jnp.mod(diff, 2.0 * math.pi)


def relative_angle(
    angle: Array | float,
    reference: Array | float,
    direction: SpinningDirection,
) -> Array:
    """Alias for relative_clock_rotation in [0, 2*pi)."""
    return relative_clock_rotation(angle, reference, direction)


def normalize_angle(angle: Array | float) -> Array:
    """Wrap angle to (-pi, pi]."""
    a = jnp.asarray(angle, dtype=jnp.float32)
    wrapped = jnp.mod(a + math.pi, 2.0 * math.pi) - math.pi
    return jnp.where(wrapped <= -math.pi, wrapped + 2.0 * math.pi, wrapped)


def normalize_azimuth(azimuth: Array | float) -> Array:
    return normalize_angle(azimuth)


def normalize_elevation(elevation: Array | float) -> Array:
    return jnp.clip(jnp.asarray(elevation, dtype=jnp.float32), -0.5 * math.pi, 0.5 * math.pi)


def angle_range_wrap_around(
    start: float,
    end: float,
    direction: SpinningDirection,
) -> float:
    """Compute positive angular span from start to end in `direction`."""
    span = float(relative_clock_rotation(end, start, direction))
    return 2.0 * math.pi if span == 0.0 else span


@dataclass(frozen=True, kw_only=True)
class FOV:
    """Angular field of view: an interval of ``span`` radians that starts at ``start``.

    Attributes:
        start: Start angle in radians.
        span: Angular extent in radians, ``2 * pi`` for a full revolution. A negative value
            raises ``ValueError``.
        direction: Direction in which the interval runs from ``start``.
    """

    start: float
    span: float
    direction: SpinningDirection

    def __post_init__(self) -> None:
        if self.span < 0.0:
            raise ValueError(f"FOV span must be nonnegative, got {self.span}")

    @property
    def end(self) -> float:
        """End angle in radians, not wrapped into ``(-pi, pi]``.

        Equal to ``start + span`` for a counter-clockwise and ``start - span`` for a clockwise
        field of view.
        """
        if self.direction == SpinningDirection.COUNTER_CLOCKWISE:
            return self.start + self.span
        return self.start - self.span


@dataclass(kw_only=True)
class LidarModelParameters:
    fov_vert_rad: FOV
    fov_horiz_rad: FOV
    fov_eps_rad: float


@dataclass(kw_only=True)
class SpinningLidarModelParameters(LidarModelParameters):
    spinning_frequency_hz: float
    spinning_direction: SpinningDirection


@dataclass(kw_only=True)
class StructuredLidarModelParameters(LidarModelParameters):
    n_rows: int
    n_columns: int


@dataclass(kw_only=True)
class StructuredSpinningLidarModelParameters(
    StructuredLidarModelParameters, SpinningLidarModelParameters
):
    pass


class RowOffsetStructuredSpinningLidarModelParameters(StructuredSpinningLidarModelParameters):
    """Structured spinning LiDAR with per-row elevations and azimuth offsets."""

    def __init__(
        self,
        *,
        row_elevations_rad: Array,
        column_azimuths_rad: Array,
        row_azimuth_offsets_rad: Array,
        spinning_frequency_hz: float,
        spinning_direction: SpinningDirection,
        fov_eps_factor: int = 4,
    ) -> None:
        self.row_elevations_rad = jnp.asarray(row_elevations_rad, dtype=jnp.float32)
        self.column_azimuths_rad = jnp.asarray(column_azimuths_rad, dtype=jnp.float32)
        self.row_azimuth_offsets_rad = jnp.asarray(row_azimuth_offsets_rad, dtype=jnp.float32)
        n_rows = int(self.row_elevations_rad.shape[0])
        n_columns = int(self.column_azimuths_rad.shape[0])
        if self.row_azimuth_offsets_rad.shape != (n_rows,):
            raise ValueError(
                f"row_azimuth_offsets_rad must have shape ({n_rows},), got "
                f"{self.row_azimuth_offsets_rad.shape}"
            )

        re = np.asarray(self.row_elevations_rad, dtype=np.float64)
        ca = np.asarray(self.column_azimuths_rad, dtype=np.float64)
        ro = np.asarray(self.row_azimuth_offsets_rad, dtype=np.float64)

        vert_start = float(re[0])
        vert_span = float(
            relative_clock_rotation(float(re[-1]), vert_start, SpinningDirection.CLOCKWISE)
        )
        fov_vert = FOV(start=vert_start, span=vert_span, direction=SpinningDirection.CLOCKWISE)

        # Horizontal FOV from first/last columns shifted by row offsets. The azimuths stay
        # unwrapped, because a view that starts near +-pi has rows on both sides of it.
        first_az, last_az = ca[0] + ro, ca[-1] + ro
        if spinning_direction == SpinningDirection.COUNTER_CLOCKWISE:
            horiz_start = float(np.min(first_az))
            rels = np.mod(last_az - horiz_start, 2.0 * math.pi)
        else:
            horiz_start = float(np.max(first_az))
            rels = np.mod(horiz_start - last_az, 2.0 * math.pi)
        horiz_start = float(np.mod(horiz_start + math.pi, 2.0 * math.pi) - math.pi)
        # Check if full 360 coverage or partial span
        col_steps = (
            np.mod(np.diff(ca), 2.0 * math.pi)
            if spinning_direction == SpinningDirection.COUNTER_CLOCKWISE
            else np.mod(-np.diff(ca), 2.0 * math.pi)
        )
        total_col_span = float(np.sum(col_steps))
        max_rel = float(np.max(rels)) if len(rels) else 0.0
        horiz_span = (
            2.0 * math.pi if total_col_span + float(np.ptp(ro)) >= 2.0 * math.pi - 1e-4 else max_rel
        )
        fov_horiz = FOV(start=horiz_start, span=horiz_span, direction=spinning_direction)
        fov_eps_rad = float(fov_eps_factor) * float(np.finfo(np.float32).eps)

        super().__init__(
            fov_vert_rad=fov_vert,
            fov_horiz_rad=fov_horiz,
            fov_eps_rad=fov_eps_rad,
            n_rows=n_rows,
            n_columns=n_columns,
            spinning_frequency_hz=spinning_frequency_hz,
            spinning_direction=spinning_direction,
        )

    @property
    def dtype(self):
        """Data type of the angle arrays (``float32``)."""
        return self.row_elevations_rad.dtype

    @property
    def device(self):
        """Set of devices holding ``row_elevations_rad``, as returned by ``jax.Array.devices()``."""
        return self.row_elevations_rad.devices()

    def create_elements(self) -> Array:
        """Return all (row, col) element pairs as [n_rows, n_columns, 2] int32."""
        rows = jnp.arange(self.n_rows, dtype=jnp.int32)
        cols = jnp.arange(self.n_columns, dtype=jnp.int32)
        rr, cc = jnp.meshgrid(rows, cols, indexing="ij")
        return jnp.stack([rr, cc], axis=-1)

    def elements_to_sensor_angles(self, elements: Array) -> Array:
        """Map [..., 2] (row, col) elements to [..., 2] (azimuth, elevation) in radians."""
        elem = jnp.asarray(elements, dtype=jnp.int32)
        r = elem[..., 0]
        c = elem[..., 1]
        el = self.row_elevations_rad[r]
        az = normalize_angle(self.column_azimuths_rad[c] + self.row_azimuth_offsets_rad[r])
        return jnp.stack([az, el], axis=-1)


@dataclass
class LidarTiling:
    """Angular tile layout of a spinning LiDAR, built by :func:`~splatax.compute_lidar_tiling`.

    The fields of view are divided into ``n_bins_elevation`` by ``n_bins_azimuth`` tiles, with
    angles measured from the start of each :class:`FOV` in its direction. Azimuth tiles have
    equal widths. Elevation tile boundaries are placed by histogram equalization so that each
    elevation band holds a similar number of rays.

    Attributes:
        n_bins_azimuth: Number of azimuth tiles.
        n_bins_elevation: Number of elevation tiles.
        cdf_elevation: ``(res_el + 1,)`` ``int32`` table that maps each of the ``res_el``
            fine elevation bins to its elevation tile.
        cdf_dense_ray_mask: ``(res_el + 1, res_az + 1)`` ``int32`` summed-area table of the
            fine ``(elevation, azimuth)`` cells that contain at least one ray, with a leading row
            and column of zeros.
        tiles_pack_info: ``(n_bins_elevation * n_bins_azimuth, 2)`` ``int32``
            ``[offset, count]`` of the rays of each tile in ``tiles_to_elements_map``, indexed
            by ``tile_el * n_bins_azimuth + tile_az``.
        tiles_to_elements_map: ``(n_rows * n_columns, 2)`` ``int32`` ``[column, row]`` indices
            of all rays, grouped by tile.
    """

    n_bins_azimuth: int
    n_bins_elevation: int
    cdf_elevation: Array  # [res_el + 1] int32
    cdf_dense_ray_mask: Array  # [res_el + 1, res_az + 1] int32
    tiles_pack_info: Array  # [n_bins_az * n_bins_el, 2] int32 ([offset, count])
    tiles_to_elements_map: Array  # [n_rows * n_columns, 2] int32 ([col, row])

    @property
    def cdf_resolution_elevation(self) -> int:
        """Number of fine elevation bins ``res_el`` of ``cdf_dense_ray_mask``."""
        return int(self.cdf_dense_ray_mask.shape[-2]) - 1

    @property
    def cdf_resolution_azimuth(self) -> int:
        """Number of fine azimuth bins ``res_az`` of ``cdf_dense_ray_mask``."""
        return int(self.cdf_dense_ray_mask.shape[-1]) - 1


@dataclass
class RowOffsetStructuredSpinningLidarModelParametersExt:
    """Spinning LiDAR model together with the lookup tables used to render it.

    Passed as ``lidar_coeffs`` to :func:`~splatax.rasterization` for ``camera_model="lidar"``.
    Its properties return the attributes of ``params`` with the same names.

    Attributes:
        params: Sensor model.
        angles_to_columns_map: ``(k * n_rows, k * n_columns)`` ``int32`` table that maps
            ``(elevation, azimuth)`` samples, spaced uniformly over the field of view from its
            start, to the nearest column; ``k`` is the ``resolution_factor`` of
            :func:`~splatax.compute_lidar_angles_to_columns_map` (4 by default). The column
            gives the relative time of a ray under a rolling shutter.
        tiling: Tile layout built by :func:`~splatax.compute_lidar_tiling`.
    """

    params: RowOffsetStructuredSpinningLidarModelParameters
    angles_to_columns_map: Array  # [k*n_rows, k*n_columns] int32
    tiling: LidarTiling

    @property
    def n_rows(self) -> int:
        """Number of rows, one per elevation."""
        return self.params.n_rows

    @property
    def n_columns(self) -> int:
        """Number of columns, one per azimuth sample of a row."""
        return self.params.n_columns

    @property
    def fov_vert_rad(self) -> FOV:
        """Vertical field of view, in radians."""
        return self.params.fov_vert_rad

    @property
    def fov_horiz_rad(self) -> FOV:
        """Horizontal field of view, in radians."""
        return self.params.fov_horiz_rad

    @property
    def fov_eps_rad(self) -> float:
        """Angular tolerance of the field-of-view tests, in radians."""
        return self.params.fov_eps_rad

    @property
    def spinning_direction(self) -> SpinningDirection:
        """Direction in which the sensor spins."""
        return self.params.spinning_direction

    @property
    def row_elevations_rad(self) -> Array:
        """``(n_rows,)`` ``float32`` elevation of each row, in radians."""
        return self.params.row_elevations_rad

    @property
    def column_azimuths_rad(self) -> Array:
        """``(n_columns,)`` ``float32`` azimuth of each column, in radians."""
        return self.params.column_azimuths_rad

    @property
    def row_azimuth_offsets_rad(self) -> Array:
        """``(n_rows,)`` ``float32`` azimuth offset added to the columns of each row, in radians."""
        return self.params.row_azimuth_offsets_rad


def relative_sensor_angles(
    angles: Array,
    lidar: LidarModelParameters,
) -> Array:
    """Convert [..., 2] (azimuth, elevation) to relative angles wrt FOV start."""
    az = relative_clock_rotation(
        angles[..., 0], lidar.fov_horiz_rad.start, lidar.fov_horiz_rad.direction
    )
    el = relative_clock_rotation(
        angles[..., 1], lidar.fov_vert_rad.start, lidar.fov_vert_rad.direction
    )
    return jnp.stack([az, el], axis=-1)


def valid_sensor_angles(
    angles: Array,
    lidar: LidarModelParameters,
    eps_factor: float = 1.0,
) -> Array:
    """Return boolean mask of [..., 2] (azimuth, elevation) angles inside LiDAR FOV."""
    eps = lidar.fov_eps_rad * eps_factor
    rel = relative_sensor_angles(angles, lidar)
    az_ok = (rel[..., 0] <= lidar.fov_horiz_rad.span + 2.0 * eps) | (
        rel[..., 0] >= 2.0 * math.pi - eps
    )
    el_ok = (rel[..., 1] <= lidar.fov_vert_rad.span + 2.0 * eps) | (
        rel[..., 1] >= 2.0 * math.pi - eps
    )
    return az_ok & el_ok


class SensorRayReturn(NamedTuple):
    rays: Array
    valid: Array


def sensor_angles_to_rays(
    angles: Array,
    lidar: LidarModelParameters | None = None,
) -> SensorRayReturn:
    """Convert [..., 2] (azimuth, elevation) radians to unit Cartesian rays [..., 3]."""
    az = angles[..., 0]
    el = angles[..., 1]
    cos_el = jnp.cos(el)
    rays = jnp.stack([cos_el * jnp.cos(az), cos_el * jnp.sin(az), jnp.sin(el)], axis=-1)
    valid = (
        valid_sensor_angles(angles, lidar)
        if lidar is not None
        else jnp.ones(angles.shape[:-1], dtype=jnp.bool_)
    )
    return SensorRayReturn(rays=rays, valid=valid)


def compute_angles_to_columns_map(
    lidar: RowOffsetStructuredSpinningLidarModelParameters,
    resolution_factor: int = 4,
    dtype=jnp.int32,
) -> Array:
    """Build lookup table [res_el, res_az] mapping relative (el, az) bins to nearest column."""
    res_el = lidar.n_rows * resolution_factor
    res_az = lidar.n_columns * resolution_factor
    re = np.asarray(lidar.row_elevations_rad, dtype=np.float64)
    ca = np.asarray(lidar.column_azimuths_rad, dtype=np.float64)
    ro = np.asarray(lidar.row_azimuth_offsets_rad, dtype=np.float64)

    rel_el = np.linspace(0.0, lidar.fov_vert_rad.span, res_el, endpoint=False)
    rel_az = np.linspace(0.0, lidar.fov_horiz_rad.span, res_az, endpoint=False)

    # Map each relative elevation to nearest row
    el_vals = lidar.fov_vert_rad.start - rel_el
    nearest_row = np.argmin(np.abs(el_vals[:, None] - re[None, :]), axis=1)  # [res_el]

    # For each row and relative azimuth, find nearest column
    if lidar.spinning_direction == SpinningDirection.COUNTER_CLOCKWISE:
        az_vals = lidar.fov_horiz_rad.start + rel_az
    else:
        az_vals = lidar.fov_horiz_rad.start - rel_az

    out = np.empty((res_el, res_az), dtype=np.int32)
    for r_idx in range(res_el):
        row = nearest_row[r_idx]
        target_az = az_vals - ro[row]
        diff = np.abs(np.mod(target_az[:, None] - ca[None, :] + math.pi, 2.0 * math.pi) - math.pi)
        out[r_idx] = np.argmin(diff, axis=1)
    return jnp.asarray(out, dtype=dtype)


def compute_histogram_equalization(
    values: np.ndarray,
    n_bins: int,
    resolution: int,
    span: float,
) -> np.ndarray:
    """Compute monotone CDF [resolution + 1] mapping fine bins to `n_bins` equalized coarse bins."""
    if span <= 0.0:
        cdf = np.zeros(resolution + 1, dtype=np.int32)
        cdf[-1] = n_bins
        return cdf
    fine_idx = np.clip(np.floor(values / span * resolution).astype(np.int64), 0, resolution - 1)
    hist = np.bincount(fine_idx, minlength=resolution).astype(np.float64)
    cum = np.concatenate([[0.0], np.cumsum(hist)])
    total = max(cum[-1], 1.0)
    cdf = np.floor(cum / total * n_bins).astype(np.int32)
    cdf = np.clip(cdf, 0, n_bins)
    cdf[0] = 0
    cdf[-1] = n_bins
    return cdf


def angles_to_dense_ray_mask_cdf(
    rel_angles: np.ndarray,
    fov_vert_span: float,
    fov_horiz_span: float,
    res_el: int,
    res_az: int,
) -> np.ndarray:
    """Build 2D inclusive integral image [res_el + 1, res_az + 1] of occupied dense ray cells."""
    el_span = max(fov_vert_span, 1e-8)
    az_span = max(fov_horiz_span, 1e-8)
    az_idx = np.clip(np.floor(rel_angles[:, 0] / az_span * res_az).astype(np.int64), 0, res_az - 1)
    el_idx = np.clip(np.floor(rel_angles[:, 1] / el_span * res_el).astype(np.int64), 0, res_el - 1)
    mask = np.zeros((res_el, res_az), dtype=np.int32)
    mask[el_idx, az_idx] = 1
    cdf = np.zeros((res_el + 1, res_az + 1), dtype=np.int32)
    cdf[1:, 1:] = np.cumsum(np.cumsum(mask, axis=0), axis=1)
    return cdf


def angles_to_tile_indices(
    rel_angles: np.ndarray,
    cdf_elevation: np.ndarray,
    fov_vert_span: float,
    fov_horiz_span: float,
    n_bins_elevation: int,
    n_bins_azimuth: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map relative (az, el) angles to coarse tile indices (tile_az, tile_el)."""
    res_el = len(cdf_elevation) - 1
    el_span = max(fov_vert_span, 1e-8)
    az_span = max(fov_horiz_span, 1e-8)
    fine_el = np.clip(np.floor(rel_angles[:, 1] / el_span * res_el).astype(np.int64), 0, res_el - 1)
    tile_el = np.clip(cdf_elevation[fine_el], 0, n_bins_elevation - 1)
    tile_az = np.clip(
        np.floor(rel_angles[:, 0] / az_span * n_bins_azimuth).astype(np.int64),
        0,
        n_bins_azimuth - 1,
    )
    return tile_az.astype(np.int32), tile_el.astype(np.int32)


def compute_tiles_to_elements_map(
    tile_az: np.ndarray,
    tile_el: np.ndarray,
    elements_flat: np.ndarray,
    n_bins_azimuth: int,
    n_bins_elevation: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack elements [col, row] grouped by tile_id = tile_el * n_bins_azimuth + tile_az."""
    n_tiles = n_bins_azimuth * n_bins_elevation
    tile_ids = tile_el * n_bins_azimuth + tile_az
    order = np.argsort(tile_ids, kind="stable")
    sorted_tiles = tile_ids[order]
    sorted_elems = elements_flat[order]
    # Note: tiles_to_elements_map stores [azimuth_col_idx, elevation_row_idx]
    tiles_to_elements = np.stack([sorted_elems[:, 1], sorted_elems[:, 0]], axis=-1).astype(np.int32)
    counts = np.bincount(sorted_tiles, minlength=n_tiles).astype(np.int32)
    offsets = np.zeros(n_tiles, dtype=np.int32)
    if n_tiles > 1:
        offsets[1:] = np.cumsum(counts[:-1])
    pack_info = np.stack([offsets, counts], axis=-1).astype(np.int32)
    return pack_info, tiles_to_elements


def compute_tiling(
    lidar_params: RowOffsetStructuredSpinningLidarModelParameters,
    n_bins_elevation: int = 16,
    max_pts_per_tile: int = 256,
    resolution_elevation: int = 1600,
    densification_factor_azimuth: int = 8,
) -> LidarTiling:
    """Compute equalized elevation tiling and dense occupancy CDF for a spinning LiDAR."""
    elements = np.asarray(lidar_params.create_elements(), dtype=np.int32).reshape(-1, 2)
    angles = np.asarray(lidar_params.elements_to_sensor_angles(elements), dtype=np.float32)
    rel = np.array(relative_sensor_angles(angles, lidar_params), dtype=np.float64)
    # Rounding can put a ray of the first column just before the start of a partial view, at
    # almost 2 pi. It belongs to the first azimuth tile, not to the last one.
    rel[rel[:, 0] > 0.5 * lidar_params.fov_horiz_rad.span + math.pi, 0] = 0.0

    n_bins_el = min(n_bins_elevation, lidar_params.n_rows)
    cdf_el = compute_histogram_equalization(
        rel[:, 1], n_bins_el, resolution_elevation, lidar_params.fov_vert_rad.span
    )

    n_bins_az = max(
        1, math.ceil(lidar_params.n_rows * lidar_params.n_columns / (n_bins_el * max_pts_per_tile))
    )
    while True:
        t_az, t_el = angles_to_tile_indices(
            rel,
            cdf_el,
            lidar_params.fov_vert_rad.span,
            lidar_params.fov_horiz_rad.span,
            n_bins_el,
            n_bins_az,
        )
        tile_ids = t_el * n_bins_az + t_az
        counts = np.bincount(tile_ids, minlength=n_bins_el * n_bins_az)
        if int(np.max(counts)) <= max_pts_per_tile or n_bins_az >= lidar_params.n_columns:
            break
        n_bins_az = min(lidar_params.n_columns, max(n_bins_az + 1, int(n_bins_az * 1.25)))

    res_az = n_bins_az * densification_factor_azimuth
    cdf_mask = angles_to_dense_ray_mask_cdf(
        rel,
        lidar_params.fov_vert_rad.span,
        lidar_params.fov_horiz_rad.span,
        resolution_elevation,
        res_az,
    )
    pack_info, tiles_to_elems = compute_tiles_to_elements_map(
        t_az, t_el, elements, n_bins_az, n_bins_el
    )
    return LidarTiling(
        n_bins_azimuth=int(n_bins_az),
        n_bins_elevation=int(n_bins_el),
        cdf_elevation=jnp.asarray(cdf_el, dtype=jnp.int32),
        cdf_dense_ray_mask=jnp.asarray(cdf_mask, dtype=jnp.int32),
        tiles_pack_info=jnp.asarray(pack_info, dtype=jnp.int32),
        tiles_to_elements_map=jnp.asarray(tiles_to_elems, dtype=jnp.int32),
    )


__all__ = [
    "FOV",
    "LidarModelParameters",
    "LidarTiling",
    "RowOffsetStructuredSpinningLidarModelParameters",
    "RowOffsetStructuredSpinningLidarModelParametersExt",
    "SensorRayReturn",
    "SpinningDirection",
    "SpinningLidarModelParameters",
    "StructuredLidarModelParameters",
    "StructuredSpinningLidarModelParameters",
    "angle_range_wrap_around",
    "angles_to_dense_ray_mask_cdf",
    "angles_to_tile_indices",
    "compute_angles_to_columns_map",
    "compute_histogram_equalization",
    "compute_tiles_to_elements_map",
    "compute_tiling",
    "normalize_angle",
    "normalize_azimuth",
    "normalize_elevation",
    "relative_angle",
    "relative_clock_rotation",
    "relative_sensor_angles",
    "sensor_angles_to_rays",
    "valid_sensor_angles",
]
