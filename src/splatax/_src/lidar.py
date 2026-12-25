# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Spinning LiDAR model: ray angles, fields of view and lookup tables for rendering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import jax.numpy as jnp
import numpy as np
from flax import struct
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


def normalize_angle(angle: Array | float) -> Array:
    """Wrap angle to (-pi, pi]."""
    a = jnp.asarray(angle, dtype=jnp.float32)
    wrapped = jnp.mod(a + math.pi, 2.0 * math.pi) - math.pi
    return jnp.where(wrapped <= -math.pi, wrapped + 2.0 * math.pi, wrapped)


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


class LidarTiling(struct.PyTreeNode):
    """Angular tile layout of a :class:`SpinningLidar`.

    The fields of view are divided into ``n_bins_elevation`` by ``n_bins_azimuth`` tiles, with
    angles measured from the start of each :class:`FOV` in its direction. Azimuth tiles have
    equal widths. Elevation tile boundaries are placed by histogram equalization so that each
    elevation band holds a similar number of rays.

    Attributes:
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
        n_bins_azimuth: Number of azimuth tiles.
        n_bins_elevation: Number of elevation tiles.
    """

    cdf_elevation: Array
    cdf_dense_ray_mask: Array
    tiles_pack_info: Array
    tiles_to_elements_map: Array
    n_bins_azimuth: int = struct.field(pytree_node=False)
    n_bins_elevation: int = struct.field(pytree_node=False)

    @property
    def cdf_resolution_elevation(self) -> int:
        """Number of fine elevation bins ``res_el`` of ``cdf_dense_ray_mask``."""
        return int(self.cdf_dense_ray_mask.shape[-2]) - 1

    @property
    def cdf_resolution_azimuth(self) -> int:
        """Number of fine azimuth bins ``res_az`` of ``cdf_dense_ray_mask``."""
        return int(self.cdf_dense_ray_mask.shape[-1]) - 1


class SpinningLidar(struct.PyTreeNode):
    """Spinning LiDAR with one elevation and one azimuth offset per row.

    A pytree with the lookup tables needed for rendering; build it with :meth:`create`.

    Attributes:
        row_elevations_rad: ``(n_rows,)`` elevation of each row, in radians.
        column_azimuths_rad: ``(n_columns,)`` azimuth of each column, in radians.
        row_azimuth_offsets_rad: ``(n_rows,)`` azimuth offset added to the columns of each row,
            in radians.
        angles_to_columns_map: ``(k * n_rows, k * n_columns)`` ``int32`` table that maps
            ``(elevation, azimuth)`` samples, spaced uniformly over the field of view from its
            start, to the nearest column. The column gives the relative time of a ray under a
            rolling shutter.
        tiling: Tile layout of the rays.
        fov_vert_rad: Vertical field of view, in radians.
        fov_horiz_rad: Horizontal field of view, in radians.
        fov_eps_rad: Angular tolerance of the field-of-view tests, in radians.
        spinning_direction: Direction in which the sensor spins.
    """

    row_elevations_rad: Array
    column_azimuths_rad: Array
    row_azimuth_offsets_rad: Array
    angles_to_columns_map: Array
    tiling: LidarTiling
    fov_vert_rad: FOV = struct.field(pytree_node=False)
    fov_horiz_rad: FOV = struct.field(pytree_node=False)
    fov_eps_rad: float = struct.field(pytree_node=False)
    spinning_direction: SpinningDirection = struct.field(pytree_node=False)

    @classmethod
    def create(
        cls,
        row_elevations_rad: Array,
        column_azimuths_rad: Array,
        row_azimuth_offsets_rad: Array,
        spinning_direction: SpinningDirection,
        *,
        fov_eps_factor: int = 4,
        columns_map_factor: int = 4,
        n_bins_elevation: int = 16,
        max_rays_per_tile: int = 256,
        resolution_elevation: int = 1600,
        densification_factor_azimuth: int = 8,
    ) -> SpinningLidar:
        """Derive the fields of view and the lookup tables from the ray angles.

        Runs on concrete arrays, not under ``jax.jit``.

        Args:
            row_elevations_rad: ``(n_rows,)`` elevations, from the highest to the lowest.
            column_azimuths_rad: ``(n_columns,)`` azimuths in the order of the spin.
            row_azimuth_offsets_rad: ``(n_rows,)`` azimuth offsets.
            spinning_direction: Direction in which the sensor spins.
            fov_eps_factor: ``fov_eps_rad`` as a multiple of the ``float32`` epsilon.
            columns_map_factor: Samples of ``angles_to_columns_map`` per row and per column.
            n_bins_elevation: Largest number of elevation tiles.
            max_rays_per_tile: Largest number of rays in a tile; more azimuth tiles are used
                until it holds or there is one per column.
            resolution_elevation: Fine elevation bins of the tiling tables.
            densification_factor_azimuth: Fine azimuth bins of the tiling tables per tile.
        """
        elevations = jnp.asarray(row_elevations_rad, dtype=jnp.float32)
        azimuths = jnp.asarray(column_azimuths_rad, dtype=jnp.float32)
        offsets = jnp.asarray(row_azimuth_offsets_rad, dtype=jnp.float32)
        if offsets.shape != elevations.shape:
            raise ValueError(
                f"row_azimuth_offsets_rad must have shape {elevations.shape}, got {offsets.shape}"
            )
        fov_vert, fov_horiz = _fields_of_view(
            np.asarray(elevations, dtype=np.float64),
            np.asarray(azimuths, dtype=np.float64),
            np.asarray(offsets, dtype=np.float64),
            spinning_direction,
        )
        lidar = cls(
            row_elevations_rad=elevations,
            column_azimuths_rad=azimuths,
            row_azimuth_offsets_rad=offsets,
            angles_to_columns_map=None,  # type: ignore[arg-type]
            tiling=None,  # type: ignore[arg-type]
            fov_vert_rad=fov_vert,
            fov_horiz_rad=fov_horiz,
            fov_eps_rad=float(fov_eps_factor) * float(np.finfo(np.float32).eps),
            spinning_direction=spinning_direction,
        )
        return lidar.replace(
            angles_to_columns_map=_angles_to_columns_map(lidar, columns_map_factor),
            tiling=_compute_tiling(
                lidar,
                n_bins_elevation,
                max_rays_per_tile,
                resolution_elevation,
                densification_factor_azimuth,
            ),
        )

    @property
    def n_rows(self) -> int:
        """Number of rows, one per elevation."""
        return int(self.row_elevations_rad.shape[0])

    @property
    def n_columns(self) -> int:
        """Number of columns, one per azimuth sample of a row."""
        return int(self.column_azimuths_rad.shape[0])

    def element_angles(self, rows: Array | np.ndarray, columns: Array | np.ndarray) -> Array:
        """``[..., 2]`` ``(azimuth, elevation)`` in radians of the rays at ``rows`` and ``columns``."""
        azimuth = normalize_angle(
            self.column_azimuths_rad[columns] + self.row_azimuth_offsets_rad[rows]
        )
        return jnp.stack([azimuth, self.row_elevations_rad[rows]], axis=-1)


def _fields_of_view(
    elevations: np.ndarray,
    azimuths: np.ndarray,
    offsets: np.ndarray,
    direction: SpinningDirection,
) -> tuple[FOV, FOV]:
    """Vertical and horizontal field of view of a spinning LiDAR."""
    vert_start = float(elevations[0])
    vert_span = float(
        relative_clock_rotation(float(elevations[-1]), vert_start, SpinningDirection.CLOCKWISE)
    )
    fov_vert = FOV(start=vert_start, span=vert_span, direction=SpinningDirection.CLOCKWISE)

    # Horizontal FOV from first/last columns shifted by row offsets. The azimuths stay
    # unwrapped, because a view that starts near +-pi has rows on both sides of it.
    first_az, last_az = azimuths[0] + offsets, azimuths[-1] + offsets
    if direction == SpinningDirection.COUNTER_CLOCKWISE:
        horiz_start = float(np.min(first_az))
        rels = np.mod(last_az - horiz_start, 2.0 * math.pi)
    else:
        horiz_start = float(np.max(first_az))
        rels = np.mod(horiz_start - last_az, 2.0 * math.pi)
    horiz_start = float(np.mod(horiz_start + math.pi, 2.0 * math.pi) - math.pi)
    # Check if full 360 coverage or partial span
    col_steps = (
        np.mod(np.diff(azimuths), 2.0 * math.pi)
        if direction == SpinningDirection.COUNTER_CLOCKWISE
        else np.mod(-np.diff(azimuths), 2.0 * math.pi)
    )
    total_col_span = float(np.sum(col_steps))
    max_rel = float(np.max(rels)) if len(rels) else 0.0
    horiz_span = (
        2.0 * math.pi
        if total_col_span + float(np.ptp(offsets)) >= 2.0 * math.pi - 1e-4
        else max_rel
    )
    return fov_vert, FOV(start=horiz_start, span=horiz_span, direction=direction)


def relative_sensor_angles(
    angles: Array,
    lidar: SpinningLidar,
) -> Array:
    """Convert [..., 2] (azimuth, elevation) to relative angles wrt FOV start."""
    az = relative_clock_rotation(
        angles[..., 0], lidar.fov_horiz_rad.start, lidar.fov_horiz_rad.direction
    )
    el = relative_clock_rotation(
        angles[..., 1], lidar.fov_vert_rad.start, lidar.fov_vert_rad.direction
    )
    return jnp.stack([az, el], axis=-1)


def _angles_to_columns_map(lidar: SpinningLidar, resolution_factor: int) -> Array:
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
    return jnp.asarray(out)


def _histogram_equalization(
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


def _angles_to_dense_ray_mask_cdf(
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


def _angles_to_tile_indices(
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


def _tiles_to_elements_map(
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


def _compute_tiling(
    lidar: SpinningLidar,
    n_bins_elevation: int,
    max_rays_per_tile: int,
    resolution_elevation: int,
    densification_factor_azimuth: int,
) -> LidarTiling:
    """Compute equalized elevation tiling and dense occupancy CDF for a spinning LiDAR."""
    rows, cols = np.divmod(
        np.arange(lidar.n_rows * lidar.n_columns, dtype=np.int32), lidar.n_columns
    )
    elements = np.stack([rows, cols], axis=-1).astype(np.int32)
    rel = np.array(relative_sensor_angles(lidar.element_angles(rows, cols), lidar), np.float64)
    # Rounding can put a ray of the first column just before the start of a partial view, at
    # almost 2 pi. It belongs to the first azimuth tile, not to the last one.
    rel[rel[:, 0] > 0.5 * lidar.fov_horiz_rad.span + math.pi, 0] = 0.0

    n_bins_el = min(n_bins_elevation, lidar.n_rows)
    cdf_el = _histogram_equalization(
        rel[:, 1], n_bins_el, resolution_elevation, lidar.fov_vert_rad.span
    )

    n_bins_az = max(1, math.ceil(lidar.n_rows * lidar.n_columns / (n_bins_el * max_rays_per_tile)))
    while True:
        t_az, t_el = _angles_to_tile_indices(
            rel,
            cdf_el,
            lidar.fov_vert_rad.span,
            lidar.fov_horiz_rad.span,
            n_bins_el,
            n_bins_az,
        )
        tile_ids = t_el * n_bins_az + t_az
        counts = np.bincount(tile_ids, minlength=n_bins_el * n_bins_az)
        if int(np.max(counts)) <= max_rays_per_tile or n_bins_az >= lidar.n_columns:
            break
        n_bins_az = min(lidar.n_columns, max(n_bins_az + 1, int(n_bins_az * 1.25)))

    res_az = n_bins_az * densification_factor_azimuth
    cdf_mask = _angles_to_dense_ray_mask_cdf(
        rel,
        lidar.fov_vert_rad.span,
        lidar.fov_horiz_rad.span,
        resolution_elevation,
        res_az,
    )
    pack_info, tiles_to_elems = _tiles_to_elements_map(t_az, t_el, elements, n_bins_az, n_bins_el)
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
    "LidarTiling",
    "SpinningDirection",
    "SpinningLidar",
    "normalize_angle",
    "relative_clock_rotation",
    "relative_sensor_angles",
]
