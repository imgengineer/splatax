# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""NCore v4 dataset parser, Grain-compatible lazy dataset, and LiDAR GT loader.

Mirrors ``gsplat``'s ``examples/datasets/ncore.py`` and
``examples/av_trainer.py`` LiDAR helpers while running natively on NumPy, JAX,
PIL, and Grain with zero PyTorch or OpenCV dependencies. The NVIDIA ``ncore``
SDK is imported lazily so ``splatax`` remains usable without it installed.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import threading
import warnings
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any, Literal

import grain
import jax.numpy as jnp
import numpy as np
from PIL import Image
from scipy import ndimage

from .._src.cameras import (
    FThetaCameraDistortionParameters,
    FThetaPolynomialType,
    RollingShutterType,
)
from .._src.lidar import (
    RowOffsetStructuredSpinningLidarModelParameters,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
    compute_angles_to_columns_map,
    compute_tiling,
)
from ._ncore_utils import FrameConversion
from ._normalize import (
    align_principal_axes,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)

# ---------------------------------------------------------------------------
# Lazy NVIDIA NCore SDK loader
# ---------------------------------------------------------------------------


def _import_ncore() -> tuple[Any, Any, Any]:
    """Lazily import ``ncore.data``, ``ncore.data.v4``, and optional transforms."""
    try:
        ncore_data = importlib.import_module("ncore.data")
        ncore_v4 = importlib.import_module("ncore.data.v4")
    except ImportError as exc:
        raise ImportError(
            "NCore v4 dataset loading requires the NVIDIA `ncore` SDK. "
            "Install it from https://github.com/NVIDIA/ncore along with "
            "`pip install universal-pathlib 'zarr<3' cbor2 simplejpeg dataclasses-json`."
        ) from exc

    try:
        ncore_xform = importlib.import_module("ncore.impl.common.transformations")
    except ImportError:
        ncore_xform = None

    return ncore_data, ncore_v4, ncore_xform


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CameraRenderData:
    """Per-camera rendering parameters directly consumable by ``splatax.rasterization``."""

    camera_model: Literal["pinhole", "fisheye", "ftheta"]
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None
    radial_coeffs: np.ndarray | None = None  # (4,) fisheye or (4|6,) pinhole float32
    tangential_coeffs: np.ndarray | None = None  # (2,) pinhole float32 or None
    thin_prism_coeffs: np.ndarray | None = None  # (4,) pinhole float32 or None
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL

    @property
    def requires_ut(self) -> bool:
        """Return True when this camera requires 3DGUT (``with_ut=True, with_eval3d=True``)."""
        return self.camera_model in ("ftheta", "fisheye") or any(
            c is not None
            for c in (
                self.ftheta_coeffs,
                self.radial_coeffs,
                self.tangential_coeffs,
                self.thin_prism_coeffs,
            )
        )

    def to_rasterization_kwargs(self, *, use_rolling_shutter: bool = False) -> dict[str, Any]:
        """Return keyword arguments ready to unpack into :func:`splatax.rasterization`."""
        kwargs: dict[str, Any] = {
            "camera_model": self.camera_model,
            "ftheta_coeffs": self.ftheta_coeffs,
            "radial_coeffs": (
                jnp.asarray(self.radial_coeffs[None], dtype=jnp.float32)
                if self.radial_coeffs is not None
                else None
            ),
            "tangential_coeffs": (
                jnp.asarray(self.tangential_coeffs[None], dtype=jnp.float32)
                if self.tangential_coeffs is not None
                else None
            ),
            "thin_prism_coeffs": (
                jnp.asarray(self.thin_prism_coeffs[None], dtype=jnp.float32)
                if self.thin_prism_coeffs is not None
                else None
            ),
        }
        if use_rolling_shutter:
            kwargs["rolling_shutter"] = self.rolling_shutter
        return kwargs


@dataclasses.dataclass
class RigidDynamicTrack:
    """A dynamic object reconstructed as a rigid track in object-local coordinates."""

    track_id: str
    class_id: str
    points_local: np.ndarray  # (P, 3) float32
    points_rgb: np.ndarray  # (P, 3) uint8
    frame_timestamps_us: np.ndarray  # (F,) int64, sorted
    poses_local_to_scene: np.ndarray  # (F, 4, 4) float32


@dataclasses.dataclass
class LidarGroundTruth:
    """Structured spinning LiDAR ground-truth distance maps and scene-frame viewmats."""

    lidar_id: str
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt
    gt_distance: np.ndarray  # (N_lidar, n_rows, n_columns, 1) float32; NaN where invalid
    valid_mask: np.ndarray  # (N_lidar, n_rows, n_columns, 1) bool
    viewmats: np.ndarray  # (N_lidar, 4, 4) float32 (START world-to-lidar)
    viewmats_rs: np.ndarray  # (N_lidar, 4, 4) float32 (END world-to-lidar)
    n_rows: int
    n_columns: int


# ---------------------------------------------------------------------------
# Internal helpers (NumPy + PIL, no torch/cv2)
# ---------------------------------------------------------------------------


def _normalize_track_class_id(class_id: Any) -> str:
    return str(class_id).strip().lower()


def _extract_resolution(model_params: Any) -> tuple[int, int]:
    """Extract ``(width, height)`` directly from NCore camera model parameters."""
    res = np.asarray(model_params.resolution).reshape(-1)
    if res.size < 2:
        raise ValueError(f"Invalid camera resolution {model_params.resolution!r}")
    return int(res[0]), int(res[1])


def _build_pinhole_K(model_params: Any) -> np.ndarray:
    fl = np.asarray(model_params.focal_length).reshape(-1)
    pp = np.asarray(model_params.principal_point).reshape(-1)
    fx = float(fl[0])
    fy = float(fl[1]) if fl.size > 1 else fx
    cx, cy = float(pp[0]), float(pp[1])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _parse_optional_coeffs(coeffs: Any | None) -> np.ndarray | None:
    if coeffs is None:
        return None
    arr = np.asarray(coeffs, dtype=np.float32)
    if arr.size == 0 or bool(np.all(arr == 0)):
        return None
    return arr


def _parse_shutter_type(shutter_type: Any | None) -> RollingShutterType:
    if shutter_type is None:
        return RollingShutterType.GLOBAL
    name = getattr(shutter_type, "name", str(shutter_type)).upper()
    mapping = {
        "GLOBAL": RollingShutterType.GLOBAL,
        "ROLLING_TOP_TO_BOTTOM": RollingShutterType.ROLLING_TOP_TO_BOTTOM,
        "ROLLING_LEFT_TO_RIGHT": RollingShutterType.ROLLING_LEFT_TO_RIGHT,
        "ROLLING_BOTTOM_TO_TOP": RollingShutterType.ROLLING_BOTTOM_TO_TOP,
        "ROLLING_RIGHT_TO_LEFT": RollingShutterType.ROLLING_RIGHT_TO_LEFT,
    }
    return mapping.get(name, RollingShutterType.GLOBAL)


def _load_ego_mask(sensor: Any, n_dilation: int) -> np.ndarray | None:
    mask_images = sensor.get_mask_images()
    if "ego" not in mask_images:
        return None
    ego_img = mask_images["ego"]
    if hasattr(ego_img, "convert"):
        mask = np.asarray(ego_img.convert("L")) != 0
    else:
        mask = np.asarray(ego_img) != 0
        if mask.ndim == 3:
            mask = mask[..., 0]
    if n_dilation > 0:
        return ndimage.binary_dilation(mask, iterations=n_dilation).astype(bool)
    return mask.astype(bool)


def _resize_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize ``(H, W, 3)`` uint8 image using PIL bilinear resampling."""
    if image.shape[0] == height and image.shape[1] == width:
        return image
    pil_img = Image.fromarray(np.asarray(image, dtype=np.uint8))
    return np.asarray(pil_img.resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize ``(H, W)`` boolean mask using nearest-neighbor resampling."""
    if mask.shape == (height, width):
        return mask
    pil_mask = Image.fromarray(mask.astype(np.uint8) * 255)
    resized = np.asarray(pil_mask.resize((width, height), Image.Resampling.NEAREST))
    return resized != 0


def _se3_inverse_np(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def _bbox_pose_np(bbox: np.ndarray) -> np.ndarray:
    """Fallback SE(3) local->world pose for 9-DOF ``[cx, cy, cz, sx, sy, sz, rx, ry, rz]``."""
    b = np.asarray(bbox, dtype=np.float64).reshape(-1)
    cx, cy, cz = b[0], b[1], b[2]
    rx, ry, rz = b[6], b[7], b[8]
    cx_, sx_ = np.cos(rx), np.sin(rx)
    cy_, sy_ = np.cos(ry), np.sin(ry)
    cz_, sz_ = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx_, -sx_], [0.0, sx_, cx_]])
    Ry = np.array([[cy_, 0.0, sy_], [0.0, 1.0, 0.0], [-sy_, 0.0, cy_]])
    Rz = np.array([[cz_, -sz_, 0.0], [sz_, cz_, 0.0], [0.0, 0.0, 1.0]])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = [cx, cy, cz]
    return T


def _is_within_3d_bbox_np(points: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    b = np.asarray(bbox, dtype=np.float64).reshape(-1)
    half_extents = 0.5 * b[3:6]
    T_inv = _se3_inverse_np(_bbox_pose_np(b))
    local = points @ T_inv[:3, :3].T + T_inv[:3, 3]
    return np.all(np.abs(local) <= half_extents[None, :], axis=-1)


# ---------------------------------------------------------------------------
# NCoreParser
# ---------------------------------------------------------------------------


class NCoreParser:
    """NCore v4 multi-sensor sequence parser matching ``gsplat`` conventions.

    Eagerly parses sequence metadata, sensor intrinsics, start/end camera poses,
    optional ego masks, point-cloud initialization points, and optional rigid
    dynamic tracks. RGB frames are loaded lazily by :class:`NCoreDataset`.

    Coordinate frames:
        - **NCore world frame**: raw pose-graph frame (metres).
        - **world_global frame**: globally consistent frame via pose-graph edge
          ``"world" -> "world_global"`` (``T_world_to_scene_world``).
        - **scene frame**: ``world_global`` translated to the mean camera
          position (``world_global_to_scene``). When
          ``normalize_world_space=True``, an additional similarity + PCA
          alignment transform is composed into ``self.transform``.
    """

    def __init__(
        self,
        meta_json_path: str | Path,
        factor: float = 1.0,
        test_every: int = 8,
        camera_ids: Sequence[str] | None = None,
        lidar_ids: Sequence[str] | None = None,
        seek_offset_sec: float | None = None,
        duration_sec: float | None = None,
        max_lidar_points: int = 500_000,
        lidar_step_frame: int = 1,
        poses_component_group: str = "default",
        intrinsics_component_group: str = "default",
        masks_component_group: str = "default",
        open_consolidated: bool = True,
        n_camera_mask_dilation_iterations: int = 30,
        lidar_color_generic_data_name: str = "rgb",
        normalize_world_space: bool = False,
        rigid_dynamic_track_class_ids: Collection[str] | None = None,
        seed: int | None = None,
        verbose: bool = True,
    ) -> None:
        self._ncore_data, self._ncore_v4, self._ncore_xform = _import_ncore()

        self.test_every = int(test_every)
        self.factor = float(factor)
        self.normalize_world_space = bool(normalize_world_space)
        self.rigid_dynamic_track_class_ids = (
            frozenset(_normalize_track_class_id(cid) for cid in rigid_dynamic_track_class_ids)
            if rigid_dynamic_track_class_ids is not None
            else None
        )
        if (
            self.rigid_dynamic_track_class_ids is not None
            and not self.rigid_dynamic_track_class_ids
        ):
            raise ValueError("rigid_dynamic_track_class_ids must be non-empty when provided")

        self.poses_component_group = poses_component_group
        self.intrinsics_component_group = intrinsics_component_group
        self.masks_component_group = masks_component_group
        self.open_consolidated = bool(open_consolidated)
        self.lidar_color_generic_data_name = lidar_color_generic_data_name
        self.transform: np.ndarray | None = None
        self._rng = np.random.default_rng(seed)
        self._verbose = bool(verbose)

        self.sequence_meta_file_path: Path = Path(meta_json_path)
        sequence_loader = self._open_sequence_loader(self.sequence_meta_file_path)
        self.sequence_id: str = sequence_loader.sequence_id

        time_range = sequence_loader.sequence_timestamp_interval_us
        start_us = int(time_range.start)
        stop_us = int(time_range.stop)
        if seek_offset_sec is not None:
            start_us += int(seek_offset_sec * 1e6)
        if duration_sec is not None and duration_sec > 0:
            stop_us = min(start_us + int(duration_sec * 1e6), stop_us)
        self.time_range_us = dataclasses.replace(time_range, start=start_us, stop=stop_us)

        self._resolve_sensor_ids(sequence_loader, camera_ids, lidar_ids)
        self._compute_world_global_transform(sequence_loader)

        camera_sensors = self._load_camera_data(
            sequence_loader, self.factor, n_camera_mask_dilation_iterations
        )
        camera_frame_ranges = {
            cid: self._get_sensor_frame_range(camera_sensors[cid].frames_timestamps_us)
            for cid in self.camera_ids
        }
        self._compute_scene_origin(camera_sensors, camera_frame_ranges)
        self._load_poses(camera_sensors, camera_frame_ranges)

        # Compatibility stubs matching gsplat parser attributes
        self.bounds = np.array([0.01, 1.0], dtype=np.float32)
        self.extconf = {"spiral_radius_scale": 1.0, "no_factor_suffix": False}

        self.points, self.points_rgb = self._load_point_clouds(
            sequence_loader, max_lidar_points, lidar_step_frame
        )

        self.rigid_dynamic_tracks: list[RigidDynamicTrack] = (
            self._load_rigid_dynamic_tracks(sequence_loader, lidar_step_frame)
            if self.rigid_dynamic_track_class_ids is not None
            else []
        )

        if self.normalize_world_space:
            self._normalize_world_space()

        # Scene scale: max distance of camera positions from their centroid
        camera_locations = self.camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = float(np.max(dists)) if len(dists) else 1.0

        if self._verbose:
            print(
                f"[NCoreParser] Loaded sequence '{self.sequence_id}': "
                f"{len(self.frame_list)} frames across {self.num_cameras} cameras, "
                f"{len(self.points)} init points, scene_scale={self.scene_scale:.3f}"
            )

    def __getstate__(self) -> dict[str, Any]:
        # Modules cannot be pickled. These are used only while parsing.
        modules = ("_ncore_data", "_ncore_v4", "_ncore_xform")
        return {k: v for k, v in self.__dict__.items() if k not in modules}

    # ------------------------------------------------------------------
    # Public coordinate helper
    # ------------------------------------------------------------------

    def world_to_scene_poses(
        self,
        T_poses_world: np.ndarray,
        *,
        apply_normalization: bool = False,
    ) -> np.ndarray:
        """Transform ``(..., 4, 4)`` poses from NCore world frame to scene frame."""
        poses = np.asarray(T_poses_world, dtype=np.float32).reshape(-1, 4, 4)
        T_common = self.T_world_to_scene_world @ poses
        out = self.world_global_to_scene.transform_poses(T_common)
        if out.ndim == 2:
            out = out[np.newaxis]
        if apply_normalization and self.transform is not None:
            out = transform_cameras(self.transform, out.astype(np.float64)).astype(np.float32)
        return out

    def _ncore_world_to_scene_poses(self, T_poses_world: np.ndarray) -> np.ndarray:
        """Compatibility alias matching ``gsplat``'s ``NCoreParser``."""
        return self.world_to_scene_poses(T_poses_world, apply_normalization=False)

    # ------------------------------------------------------------------
    # Private init helpers
    # ------------------------------------------------------------------

    def _open_sequence_loader(self, path: Path) -> Any:
        if not path.is_file():
            raise FileNotFoundError(f"NCoreParser: path {path} is not a file")
        with path.open("r", encoding="utf-8") as fp:
            dataset_meta = json.load(fp)
        required = (
            "sequence_id",
            "sequence_timestamp_interval_us",
            "version",
            "component_stores",
        )
        if not all(key in dataset_meta for key in required):
            raise ValueError(
                f"NCoreParser: {path} is not a valid NCore v4 single-sequence meta-JSON "
                f"(expected keys {required})"
            )

        return self._ncore_v4.SequenceLoaderV4(
            self._ncore_v4.SequenceComponentGroupsReader(
                [path], open_consolidated=self.open_consolidated
            ),
            poses_component_group_name=self.poses_component_group,
            intrinsics_component_group_name=self.intrinsics_component_group,
            masks_component_group_name=self.masks_component_group,
        )

    def _resolve_sensor_ids(
        self,
        sequence_loader: Any,
        camera_ids: Sequence[str] | None,
        lidar_ids: Sequence[str] | None,
    ) -> None:
        if not camera_ids:
            resolved_cameras = list(sequence_loader.camera_ids)
            if len(resolved_cameras) > 1:
                raise ValueError(
                    "NCoreParser: Multiple camera sensors in dataset; explicitly specify "
                    f"camera_ids to avoid ambiguity: {resolved_cameras}"
                )
            if self._verbose:
                print(f"[NCoreParser] Auto-detected cameras: {resolved_cameras}")
        else:
            resolved_cameras = list(camera_ids)

        available_lidars = list(sequence_loader.lidar_ids)
        available_pcs = list(getattr(sequence_loader, "point_clouds_ids", []))
        all_pc_ids_ordered = available_lidars + available_pcs

        if not lidar_ids:
            if len(all_pc_ids_ordered) > 1:
                raise ValueError(
                    "NCoreParser: Multiple point cloud sources in dataset; explicitly specify "
                    f"lidar_ids to avoid ambiguity: {all_pc_ids_ordered}"
                )
            point_clouds_source_ids = list(all_pc_ids_ordered)
            if self._verbose:
                print(f"[NCoreParser] Auto-detected point cloud sources: {point_clouds_source_ids}")
        else:
            point_clouds_source_ids = list(lidar_ids)

        available_cam_set = set(sequence_loader.camera_ids)
        missing_cams = [cid for cid in resolved_cameras if cid not in available_cam_set]
        if missing_cams:
            raise ValueError(
                f"NCoreParser: camera_ids {missing_cams} not found in dataset cameras "
                f"{list(sequence_loader.camera_ids)}"
            )

        all_pc_set = set(available_lidars) | set(available_pcs)
        missing_pcs = [pid for pid in point_clouds_source_ids if pid not in all_pc_set]
        if missing_pcs:
            raise ValueError(
                f"NCoreParser: lidar_ids {missing_pcs} not found in dataset point cloud "
                f"sources {sorted(all_pc_set)}"
            )

        lidar_set = set(available_lidars)
        self.camera_ids: list[str] = resolved_cameras
        self.point_clouds_source_ids: list[str] = point_clouds_source_ids
        self.lidar_ids: list[str] = [pid for pid in point_clouds_source_ids if pid in lidar_set]
        self.num_cameras: int = len(self.camera_ids)

    def _compute_world_global_transform(self, sequence_loader: Any) -> None:
        edge = sequence_loader.pose_graph.get_edge("world", "world_global")
        if edge is not None:
            self.T_world_to_scene_world: np.ndarray = np.linalg.inv(edge.T_source_target).astype(
                np.float32
            )
        else:
            self.T_world_to_scene_world = np.eye(4, dtype=np.float32)

    def _load_camera_data(
        self,
        sequence_loader: Any,
        factor: float,
        n_dilation: int,
    ) -> dict[str, Any]:
        ncore_data = self._ncore_data
        ftheta_cls = getattr(ncore_data, "FThetaCameraModelParameters", None)
        fisheye_cls = getattr(ncore_data, "OpenCVFisheyeCameraModelParameters", None)
        pinhole_cls = getattr(ncore_data, "OpenCVPinholeCameraModelParameters", None)

        camera_sensors = {cid: sequence_loader.get_camera_sensor(cid) for cid in self.camera_ids}
        self.Ks_dict: dict[str, np.ndarray] = {}
        self.imsize_dict: dict[str, tuple[int, int]] = {}
        self.mask_dict: dict[str, np.ndarray | None] = {}
        self.camera_model_params: dict[str, Any] = {}
        self.camera_render_data: dict[str, CameraRenderData] = {}

        for camera_id in self.camera_ids:
            sensor = camera_sensors[camera_id]
            model_params = sensor.model_parameters
            if factor != 1.0:
                try:
                    model_params = model_params.transform(image_domain_scale=factor)
                except (AssertionError, ValueError) as exc:
                    raise ValueError(
                        f"NCoreParser: factor={factor} produces a non-integer resolution "
                        f"for camera {camera_id!r}; pass factor=1.0 or an exact divisor."
                    ) from exc

            self.camera_model_params[camera_id] = model_params
            width, height = _extract_resolution(model_params)
            self.imsize_dict[camera_id] = (width, height)
            rolling_shutter = _parse_shutter_type(getattr(model_params, "shutter_type", None))

            if ftheta_cls is not None and isinstance(model_params, ftheta_cls):
                pp = np.asarray(model_params.principal_point).reshape(-1)
                cx, cy = float(pp[0]), float(pp[1])
                self.Ks_dict[camera_id] = np.array(
                    [[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float32
                )
                ref_poly_name = getattr(
                    model_params.reference_poly, "name", str(model_params.reference_poly)
                )
                ref_poly = FThetaPolynomialType[ref_poly_name]
                ftheta_coeffs = FThetaCameraDistortionParameters(
                    reference_poly=ref_poly,
                    pixeldist_to_angle_poly=tuple(
                        float(x) for x in model_params.pixeldist_to_angle_poly
                    ),
                    angle_to_pixeldist_poly=tuple(
                        float(x) for x in model_params.angle_to_pixeldist_poly
                    ),
                    max_angle=float(model_params.max_angle),
                    linear_cde=tuple(float(x) for x in model_params.linear_cde),
                )
                self.camera_render_data[camera_id] = CameraRenderData(
                    camera_model="ftheta",
                    ftheta_coeffs=ftheta_coeffs,
                    rolling_shutter=rolling_shutter,
                )
            elif fisheye_cls is not None and isinstance(model_params, fisheye_cls):
                self.Ks_dict[camera_id] = _build_pinhole_K(model_params)
                self.camera_render_data[camera_id] = CameraRenderData(
                    camera_model="fisheye",
                    radial_coeffs=np.asarray(model_params.radial_coeffs, dtype=np.float32),
                    rolling_shutter=rolling_shutter,
                )
            elif pinhole_cls is not None and isinstance(model_params, pinhole_cls):
                self.Ks_dict[camera_id] = _build_pinhole_K(model_params)
                self.camera_render_data[camera_id] = CameraRenderData(
                    camera_model="pinhole",
                    radial_coeffs=_parse_optional_coeffs(
                        getattr(model_params, "radial_coeffs", None)
                    ),
                    tangential_coeffs=_parse_optional_coeffs(
                        getattr(model_params, "tangential_coeffs", None)
                    ),
                    thin_prism_coeffs=_parse_optional_coeffs(
                        getattr(model_params, "thin_prism_coeffs", None)
                    ),
                    rolling_shutter=rolling_shutter,
                )
            else:
                self.Ks_dict[camera_id] = np.array(
                    [
                        [float(width), 0.0, width / 2.0],
                        [0.0, float(width), height / 2.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                self.camera_render_data[camera_id] = CameraRenderData(
                    camera_model="pinhole",
                    rolling_shutter=rolling_shutter,
                )

            self.mask_dict[camera_id] = _load_ego_mask(sensor, n_dilation)

        return camera_sensors

    def _get_sensor_frame_range(self, frames_timestamps_us: np.ndarray) -> range:
        ft = self._ncore_data.FrameTimepoint
        cover = self.time_range_us.cover_range(frames_timestamps_us[:, ft.END])
        if not len(cover):
            return cover
        start_ts = frames_timestamps_us[cover.start : cover.stop, ft.START]
        first_valid = int(np.searchsorted(start_ts, self.time_range_us.start, side="left"))
        return range(cover.start + first_valid, cover.stop)

    def _compute_scene_origin(
        self,
        camera_sensors: dict[str, Any],
        camera_frame_ranges: dict[str, range],
    ) -> None:
        ft = self._ncore_data.FrameTimepoint
        positions: list[np.ndarray] = []
        for camera_id in self.camera_ids:
            frame_range = camera_frame_ranges[camera_id]
            if not len(frame_range):
                continue
            T_cam_world = camera_sensors[camera_id].get_frames_T_source_target(
                source_node=camera_id,
                target_node="world",
                frame_indices=np.arange(frame_range.start, frame_range.stop),
                frame_timepoint=ft.START,
            )
            cam_positions = np.asarray(T_cam_world, dtype=np.float32).reshape(-1, 4, 4)[:, :3, 3]
            positions.append(
                (
                    self.T_world_to_scene_world[:3, :3] @ cam_positions.T
                    + self.T_world_to_scene_world[:3, 3:4]
                ).T
            )

        mean_position = (
            np.vstack(positions).mean(axis=0).astype(np.float32)
            if positions
            else np.zeros(3, dtype=np.float32)
        )
        self.world_global_to_scene = FrameConversion.from_origin_scale_axis(
            target_origin=mean_position,
            target_scale=1.0,
            target_axis=[0, 1, 2],
        )

    def _load_poses(
        self,
        camera_sensors: dict[str, Any],
        camera_frame_ranges: dict[str, range],
    ) -> None:
        ft = self._ncore_data.FrameTimepoint
        self.frame_list: list[tuple[str, int]] = []
        self.camera_idx_per_frame: list[int] = []
        starts: list[np.ndarray] = []
        ends: list[np.ndarray] = []

        for cam_idx, camera_id in enumerate(self.camera_ids):
            frame_range = camera_frame_ranges[camera_id]
            if not len(frame_range):
                continue
            sensor = camera_sensors[camera_id]
            indices = np.arange(frame_range.start, frame_range.stop)
            T_start = self.world_to_scene_poses(
                sensor.get_frames_T_source_target(
                    source_node=camera_id,
                    target_node="world",
                    frame_indices=indices,
                    frame_timepoint=ft.START,
                )
            )
            T_end = self.world_to_scene_poses(
                sensor.get_frames_T_source_target(
                    source_node=camera_id,
                    target_node="world",
                    frame_indices=indices,
                    frame_timepoint=ft.END,
                )
            )
            for local_idx, frame_idx in enumerate(frame_range):
                self.frame_list.append((camera_id, frame_idx))
                self.camera_idx_per_frame.append(cam_idx)
                starts.append(T_start[local_idx])
                ends.append(T_end[local_idx])

        if starts:
            self.camtoworlds = np.stack(starts, axis=0).astype(np.float32)
            self.camtoworlds_end = np.stack(ends, axis=0).astype(np.float32)
        else:
            self.camtoworlds = np.zeros((0, 4, 4), dtype=np.float32)
            self.camtoworlds_end = np.zeros((0, 4, 4), dtype=np.float32)

    def _normalize_world_space(self) -> None:
        if len(self.camtoworlds) == 0:
            self.transform = np.eye(4, dtype=np.float64)
            return

        camtoworlds = self.camtoworlds.astype(np.float64)
        camtoworlds_end = self.camtoworlds_end.astype(np.float64)
        points = self.points.astype(np.float64) if len(self.points) else self.points

        T1 = similarity_from_cameras(camtoworlds)
        camtoworlds = transform_cameras(T1, camtoworlds)
        camtoworlds_end = transform_cameras(T1, camtoworlds_end)
        if len(points):
            points = transform_points(T1, points)

        T2 = align_principal_axes(points) if len(points) >= 3 else np.eye(4, dtype=np.float64)
        camtoworlds = transform_cameras(T2, camtoworlds)
        camtoworlds_end = transform_cameras(T2, camtoworlds_end)
        if len(points):
            points = transform_points(T2, points)

        transform = T2 @ T1

        if len(points) and np.median(points[:, 2]) > np.mean(points[:, 2]):
            T3 = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            camtoworlds = transform_cameras(T3, camtoworlds)
            camtoworlds_end = transform_cameras(T3, camtoworlds_end)
            points = transform_points(T3, points)
            transform = T3 @ transform

        self.camtoworlds = camtoworlds.astype(np.float32)
        self.camtoworlds_end = camtoworlds_end.astype(np.float32)
        if len(self.points):
            self.points = points.astype(np.float32)
        self.transform = transform

        if self.rigid_dynamic_tracks:
            self._normalize_rigid_dynamic_tracks(transform)

    def _normalize_rigid_dynamic_tracks(self, transform: np.ndarray) -> None:
        scale = float(np.linalg.norm(transform[0, :3]))
        for track in self.rigid_dynamic_tracks:
            track.points_local = (track.points_local * scale).astype(np.float32)
            poses = transform @ track.poses_local_to_scene.astype(np.float64)
            rot_scale = np.linalg.norm(poses[:, 0, :3], axis=1)
            poses[:, :3, :3] = poses[:, :3, :3] / np.maximum(rot_scale[:, None, None], 1e-12)
            track.poses_local_to_scene = poses.astype(np.float32)

    @staticmethod
    def _get_pc_color(
        pc: Any,
        source: Any,
        pc_idx: int,
        color_name: str,
        n_points: int,
    ) -> np.ndarray | None:
        color: np.ndarray | None = None
        if pc.has_attribute(color_name):
            color = np.asarray(pc.get_attribute(color_name))
        elif source.has_pc_generic_data(pc_idx, color_name):
            color = np.asarray(source.get_pc_generic_data(pc_idx, color_name))
        if color is None:
            return None
        if color.shape != (n_points, 3):
            raise ValueError(f"Color array shape {color.shape} does not match ({n_points}, 3)")
        if color.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB color data, got {color.dtype}")
        return color

    def _load_point_clouds(
        self,
        sequence_loader: Any,
        max_points: int,
        step_frame: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.point_clouds_source_ids:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

        T_world_scene = self.world_to_scene_poses(np.eye(4, dtype=np.float32))[0]
        scale = self.world_global_to_scene.target_scale

        all_points: list[np.ndarray] = []
        all_colors: list[np.ndarray] = []

        for source_id in self.point_clouds_source_ids:
            source = sequence_loader.get_point_clouds_source(source_id)
            ts = source.pc_timestamps_us
            for pc_idx in range(source.pcs_count):
                pc_ts = int(ts[pc_idx])
                if not (self.time_range_us.start <= pc_ts < self.time_range_us.stop):
                    continue
                if pc_idx % step_frame != 0:
                    continue

                try:
                    pc = source.get_pc(pc_idx)
                except Exception as exc:
                    warnings.warn(
                        f"NCoreParser skips point cloud {pc_idx} of {source_id!r}: {exc}",
                        stacklevel=2,
                    )
                    continue

                pc_world = pc.transform(
                    "world", pc.reference_frame_timestamp_us, sequence_loader.pose_graph
                )
                xyz_world = np.asarray(pc_world.xyz, dtype=np.float32)
                color = self._get_pc_color(
                    pc, source, pc_idx, self.lidar_color_generic_data_name, len(xyz_world)
                )

                if self.rigid_dynamic_track_class_ids is None and source.has_pc_generic_data(
                    pc_idx, "dynamic_flag"
                ):
                    point_filter = (
                        np.asarray(source.get_pc_generic_data(pc_idx, "dynamic_flag")) != 1
                    )
                    xyz_world = xyz_world[point_filter]
                    if color is not None:
                        color = color[point_filter]

                if not len(xyz_world):
                    continue

                xyz_scene = (
                    (scale * T_world_scene[:3, :3]) @ xyz_world.T + T_world_scene[:3, 3:4]
                ).T
                all_points.append(xyz_scene.astype(np.float32))
                if color is not None:
                    all_colors.append(color)
                else:
                    all_colors.append(np.full((len(xyz_scene), 3), 128, dtype=np.uint8))

        if not all_points:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

        points = np.vstack(all_points)
        points_rgb = np.vstack(all_colors)
        if max_points > 0 and len(points) > max_points:
            idx = self._rng.choice(len(points), size=max_points, replace=False)
            points = points[idx]
            points_rgb = points_rgb[idx]

        return points.astype(np.float32), points_rgb.astype(np.uint8)

    def _load_rigid_dynamic_tracks(
        self,
        sequence_loader: Any,
        step_frame: int,
    ) -> list[RigidDynamicTrack]:
        assert self.rigid_dynamic_track_class_ids is not None
        pose_graph = sequence_loader.pose_graph

        bbox_pose_fn = (
            self._ncore_xform.bbox_pose if self._ncore_xform is not None else _bbox_pose_np
        )
        se3_inv_fn = (
            self._ncore_xform.se3_inverse if self._ncore_xform is not None else _se3_inverse_np
        )
        within_fn = self._ncore_xform.is_within_3d_bboxes if self._ncore_xform is not None else None
        xform_pc_fn = (
            self._ncore_xform.transform_point_cloud if self._ncore_xform is not None else None
        )

        all_track_obs: dict[str, list[Any]] = {}
        for obs in sequence_loader.get_cuboid_track_observations(self.time_range_us):
            all_track_obs.setdefault(obs.track_id, []).append(obs)

        track_obs: dict[str, list[Any]] = {}
        for track_id, obs_list in all_track_obs.items():
            class_ids = {_normalize_track_class_id(obs.class_id) for obs in obs_list}
            if class_ids <= self.rigid_dynamic_track_class_ids:
                track_obs[track_id] = obs_list

        if not track_obs:
            return []

        tracks_world: dict[str, dict[str, Any]] = {}
        for track_id, obs_list in track_obs.items():
            obs_list.sort(key=lambda o: o.reference_frame_timestamp_us)
            timestamps: list[int] = []
            bboxes_world: list[np.ndarray] = []
            for obs in obs_list:
                obs_world = obs.transform("world", obs.reference_frame_timestamp_us, pose_graph)
                timestamps.append(int(obs.reference_frame_timestamp_us))
                bboxes_world.append(np.asarray(obs_world.bbox3.to_array(), dtype=np.float64))
            ts = np.asarray(timestamps, dtype=np.int64)
            bbox_world = np.stack(bboxes_world, axis=0)
            poses_local_world = np.stack([bbox_pose_fn(b) for b in bbox_world], axis=0).astype(
                np.float32
            )
            poses_local_scene = self.world_to_scene_poses(poses_local_world)
            tracks_world[track_id] = {
                "class_id": _normalize_track_class_id(obs_list[0].class_id),
                "ts": ts,
                "bbox_world": bbox_world,
                "pose_scene": poses_local_scene.astype(np.float32),
            }

        all_ts = np.unique(np.concatenate([tw["ts"] for tw in tracks_world.values()]))
        ts_tol = max(1_000, int(0.5 * np.median(np.diff(all_ts)))) if len(all_ts) > 1 else 100_000

        local_pts: dict[str, list[np.ndarray]] = {tid: [] for tid in tracks_world}
        local_rgb: dict[str, list[np.ndarray]] = {tid: [] for tid in tracks_world}

        for source_id in self.point_clouds_source_ids:
            source = sequence_loader.get_point_clouds_source(source_id)
            pc_timestamps = source.pc_timestamps_us
            for pc_idx in range(source.pcs_count):
                pc_ts = int(pc_timestamps[pc_idx])
                if not (self.time_range_us.start <= pc_ts < self.time_range_us.stop):
                    continue
                if pc_idx % step_frame != 0:
                    continue
                if not source.has_pc_generic_data(pc_idx, "dynamic_flag"):
                    continue
                try:
                    pc = source.get_pc(pc_idx)
                except Exception as exc:
                    warnings.warn(
                        f"NCoreParser skips point cloud {pc_idx} of {source_id!r} for the rigid "
                        f"tracks: {exc}",
                        stacklevel=2,
                    )
                    continue

                dyn_mask = np.asarray(source.get_pc_generic_data(pc_idx, "dynamic_flag")) == 1
                if not np.any(dyn_mask):
                    continue

                pc_world = pc.transform("world", pc.reference_frame_timestamp_us, pose_graph)
                xyz_world = np.asarray(pc_world.xyz, dtype=np.float32)
                color = self._get_pc_color(
                    pc, source, pc_idx, self.lidar_color_generic_data_name, len(xyz_world)
                )
                xyz_world = xyz_world[dyn_mask]
                color = color[dyn_mask] if color is not None else None

                remaining = np.ones(len(xyz_world), dtype=bool)
                for track_id, tw in tracks_world.items():
                    nearest = int(np.argmin(np.abs(tw["ts"] - pc_ts)))
                    if abs(int(tw["ts"][nearest]) - pc_ts) > ts_tol:
                        continue
                    bbox = tw["bbox_world"][nearest]
                    if within_fn is not None:
                        inside = np.asarray(
                            within_fn(xyz_world, bbox[np.newaxis])[:, 0], dtype=bool
                        )
                    else:
                        inside = _is_within_3d_bbox_np(xyz_world, bbox)
                    sel = inside & remaining
                    if not np.any(sel):
                        continue
                    T_inv = se3_inv_fn(bbox_pose_fn(bbox))
                    if xform_pc_fn is not None:
                        local = np.asarray(xform_pc_fn(xyz_world[sel], T_inv), dtype=np.float32)
                    else:
                        local = transform_points(T_inv, xyz_world[sel].astype(np.float64)).astype(
                            np.float32
                        )
                    local_pts[track_id].append(local)
                    if color is not None:
                        local_rgb[track_id].append(color[sel])
                    else:
                        local_rgb[track_id].append(
                            np.full((int(sel.sum()), 3), 128, dtype=np.uint8)
                        )
                    remaining &= ~sel

        tracks: list[RigidDynamicTrack] = []
        for track_id, tw in tracks_world.items():
            if not local_pts[track_id]:
                continue
            tracks.append(
                RigidDynamicTrack(
                    track_id=track_id,
                    class_id=str(tw["class_id"]),
                    points_local=np.vstack(local_pts[track_id]).astype(np.float32),
                    points_rgb=np.vstack(local_rgb[track_id]).astype(np.uint8),
                    frame_timestamps_us=tw["ts"],
                    poses_local_to_scene=tw["pose_scene"],
                )
            )
        return tracks


# ---------------------------------------------------------------------------
# NCoreDataset (NumPy + Grain RandomAccessDataSource)
# ---------------------------------------------------------------------------


class NCoreDataset:
    """Lazy multi-camera dataset for NCore v4 sequences compatible with Grain.

    Each item returns pure NumPy arrays ready for JAX/Grain pipelines:
      - ``"K"``: ``(3, 3)`` float32 intrinsic matrix
      - ``"camtoworld"`` / ``"camtoworld_end"``: ``(4, 4)`` float32 START/END c2w poses
      - ``"viewmat"`` / ``"viewmat_end"``: ``(4, 4)`` float32 START/END world-to-camera poses
      - ``"image"``: ``(H, W, 3)`` uint8 RGB (or float32 in ``[0, 1]`` when ``normalize_image=True``)
      - ``"image_id"``: int split-local frame index
      - ``"camera_idx"``: int camera index in ``parser.camera_ids``
      - ``"camera_id"``: str camera sensor ID
      - ``"mask"`` (optional): ``(H, W)`` bool valid-pixel mask (True = valid)

    Sequence loaders are isolated per ``(pid, thread_id)`` so Grain worker
    threads and subprocess workers never share underlying file handles.
    """

    def __init__(
        self,
        parser: NCoreParser,
        split: Literal["train", "val"] = "train",
        *,
        normalize_image: bool = False,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.parser = parser
        self.split = split
        self.normalize_image = bool(normalize_image)

        all_indices = np.arange(len(parser.frame_list))
        if split == "train":
            self.indices = all_indices[all_indices % parser.test_every != 0]
        else:
            self.indices = all_indices[all_indices % parser.test_every == 0]

        self._worker_lock = threading.Lock()
        self._worker_resources: dict[tuple[int, int], tuple[Any, dict[str, Any]]] = {}

    def __getstate__(self) -> dict[str, Any]:
        # A worker process opens its own sequence loaders.
        state = self.__dict__.copy()
        del state["_worker_lock"], state["_worker_resources"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._worker_lock = threading.Lock()
        self._worker_resources = {}

    def _get_camera_sensors(self) -> dict[str, Any]:
        worker_key = (os.getpid(), threading.get_ident())
        resources = self._worker_resources.get(worker_key)
        if resources is not None:
            return resources[1]

        _, ncore_v4, _ = _import_ncore()
        loader = ncore_v4.SequenceLoaderV4(
            ncore_v4.SequenceComponentGroupsReader(
                [self.parser.sequence_meta_file_path],
                open_consolidated=self.parser.open_consolidated,
            ),
            poses_component_group_name=self.parser.poses_component_group,
            intrinsics_component_group_name=self.parser.intrinsics_component_group,
            masks_component_group_name=self.parser.masks_component_group,
        )
        sensors = {cid: loader.get_camera_sensor(cid) for cid in self.parser.camera_ids}
        with self._worker_lock:
            self._worker_resources[worker_key] = (loader, sensors)
        return sensors

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        sensors = self._get_camera_sensors()
        index = int(self.indices[item])
        camera_id, frame_idx = self.parser.frame_list[index]
        camera_idx = self.parser.camera_idx_per_frame[index]

        sensor = sensors[camera_id]
        width, height = self.parser.imsize_dict[camera_id]
        K = self.parser.Ks_dict[camera_id].copy()

        image = np.asarray(sensor.get_frame_image_array(frame_idx), dtype=np.uint8)
        if self.parser.factor != 1.0 or image.shape[:2] != (height, width):
            image = _resize_rgb(image, width, height)
        if self.normalize_image:
            image = image.astype(np.float32) / 255.0

        c2w = self.parser.camtoworlds[index].astype(np.float32, copy=True)
        c2w_end = self.parser.camtoworlds_end[index].astype(np.float32, copy=True)
        viewmat = np.linalg.inv(c2w.astype(np.float64)).astype(np.float32)
        viewmat_end = np.linalg.inv(c2w_end.astype(np.float64)).astype(np.float32)

        data: dict[str, Any] = {
            "K": K,
            "camtoworld": c2w,
            "camtoworld_end": c2w_end,
            "viewmat": viewmat,
            "viewmat_end": viewmat_end,
            "image": image,
            "image_id": int(item),
            "camera_idx": int(camera_idx),
            "camera_id": camera_id,
        }

        valid_mask: np.ndarray | None = None
        ego_mask = self.parser.mask_dict.get(camera_id)
        if ego_mask is not None:
            valid_mask = _resize_mask(~ego_mask, width, height)

        if sensor.has_frame_generic_data(frame_idx, "mask"):
            frame_mask = np.asarray(sensor.get_frame_generic_data(frame_idx, "mask"))
            if frame_mask.ndim == 3 and frame_mask.shape[-1] == 1:
                frame_mask = frame_mask[..., 0]
            frame_mask = _resize_mask(np.squeeze(frame_mask).astype(bool), width, height)
            valid_mask = frame_mask if valid_mask is None else (valid_mask & frame_mask)

        if valid_mask is not None:
            data["mask"] = valid_mask

        return data

    def to_grain_dataset(
        self,
        *,
        steps: int | None = None,
        shuffle: bool = False,
        seed: int = 0,
        num_threads: int = 4,
        prefetch_buffer_size: int = 8,
    ) -> grain.IterDataset:
        """Wrap this dataset into a threaded, bounded-prefetch ``grain.IterDataset``."""
        ds = grain.MapDataset.source(self)
        if shuffle:
            ds = ds.shuffle(seed=seed)
        if steps is not None:
            if steps < 0:
                raise ValueError("steps must be nonnegative")
            ds = ds.repeat().slice(slice(steps))
        return ds.to_iter_dataset(
            grain.ReadOptions(
                num_threads=num_threads,
                prefetch_buffer_size=prefetch_buffer_size,
            )
        )


# ---------------------------------------------------------------------------
# LiDAR model conversion & ground-truth supervision loader
# ---------------------------------------------------------------------------


def build_ncore_lidar_model_ext(
    ncore_lidar_model: Any,
) -> RowOffsetStructuredSpinningLidarModelParametersExt:
    """Convert an NCore ``RowOffsetStructuredSpinningLidarModelParameters`` to ``splatax``."""
    raw_dir = getattr(ncore_lidar_model, "spinning_direction", "cw")
    dir_str = getattr(raw_dir, "name", str(raw_dir)).strip().lower()
    spin_dir = (
        SpinningDirection.CLOCKWISE
        if dir_str in ("cw", "clockwise")
        else SpinningDirection.COUNTER_CLOCKWISE
    )
    params = RowOffsetStructuredSpinningLidarModelParameters(
        row_elevations_rad=jnp.asarray(ncore_lidar_model.row_elevations_rad, dtype=jnp.float32),
        column_azimuths_rad=jnp.asarray(ncore_lidar_model.column_azimuths_rad, dtype=jnp.float32),
        row_azimuth_offsets_rad=jnp.asarray(
            ncore_lidar_model.row_azimuth_offsets_rad, dtype=jnp.float32
        ),
        spinning_frequency_hz=float(ncore_lidar_model.spinning_frequency_hz),
        spinning_direction=spin_dir,
    )
    a2c_map = compute_angles_to_columns_map(params)
    tiling = compute_tiling(params)
    return RowOffsetStructuredSpinningLidarModelParametersExt(
        params=params,
        angles_to_columns_map=a2c_map,
        tiling=tiling,
    )


def load_ncore_lidar_gt(
    parser: NCoreParser,
    *,
    lidar_id: str | None = None,
    duration_sec: float | None = None,
) -> LidarGroundTruth | None:
    """Load structured spinning LiDAR GT distance maps and scene-aligned viewmats.

    Aligns poses with ``parser`` (including ``world -> world_global -> scene``
    and optional ``normalize_world_space`` similarity scaling) so LiDAR distance
    supervision matches camera poses directly.

    The sweeps cover the time range that ``parser`` selected with ``seek_offset_sec`` and
    ``duration_sec``. A ``duration_sec`` given here replaces the duration of the parser.
    """
    ncore_data, ncore_v4, _ = _import_ncore()
    ncore_lidar_cls = getattr(ncore_data, "RowOffsetStructuredSpinningLidarModelParameters", None)

    target_lidar = lidar_id or (parser.lidar_ids[0] if parser.lidar_ids else None)
    if target_lidar is None:
        return None

    loader = ncore_v4.SequenceLoaderV4(
        ncore_v4.SequenceComponentGroupsReader(
            [parser.sequence_meta_file_path],
            open_consolidated=parser.open_consolidated,
        ),
        poses_component_group_name=parser.poses_component_group,
        intrinsics_component_group_name=parser.intrinsics_component_group,
        masks_component_group_name=parser.masks_component_group,
    )
    lidar_sensor = loader.get_lidar_sensor(target_lidar)
    lidar_model = lidar_sensor.model_parameters
    if ncore_lidar_cls is not None and not isinstance(lidar_model, ncore_lidar_cls):
        return None

    window = parser.time_range_us
    stop_us = int(window.stop)
    if duration_sec is not None and duration_sec > 0 and parser.camera_ids:
        cam0 = loader.get_camera_sensor(parser.camera_ids[0])
        cam_ts = cam0.frames_timestamps_us
        start_us = max(int(window.start), int(cam_ts[0, 0]))
        stop_us = min(start_us + int(duration_sec * 1e6), int(cam_ts[-1, 1]))
    sweep_ends = lidar_sensor.frames_timestamps_us[:, 1]
    first = int(np.searchsorted(sweep_ends, window.start, side="right"))
    stop = min(int(lidar_sensor.frames_count), int(np.searchsorted(sweep_ends, stop_us)) + 1)
    n_lidar = max(stop - first, 0)

    lidar_coeffs = build_ncore_lidar_model_ext(lidar_model)
    n_rows = int(lidar_model.n_rows)
    n_columns = int(lidar_model.n_columns)

    # Distance scale factor when normalize_world_space=True
    dist_scale = (
        float(np.linalg.norm(parser.transform[0, :3])) if parser.transform is not None else 1.0
    )

    gt_dist = np.full((n_lidar, n_rows, n_columns, 1), np.nan, dtype=np.float32)
    valid = np.zeros((n_lidar, n_rows, n_columns, 1), dtype=bool)
    viewmats = np.zeros((n_lidar, 4, 4), dtype=np.float32)
    viewmats_rs = np.zeros((n_lidar, 4, 4), dtype=np.float32)
    ft = ncore_data.FrameTimepoint

    for i in range(n_lidar):
        lfi = first + i
        me = lidar_sensor.get_frame_ray_bundle_model_element(lfi)
        if me is None:
            continue
        dist = np.asarray(
            lidar_sensor.get_frame_ray_bundle_return_distance_m(lfi, return_index=0),
            dtype=np.float32,
        )
        rows = np.asarray(me[:, 0], dtype=np.int64)
        cols = np.asarray(me[:, 1], dtype=np.int64)
        gt_dist[i, rows, cols, 0] = dist * dist_scale
        valid[i, rows, cols, 0] = True

        T_start = np.asarray(
            lidar_sensor.get_frames_T_sensor_target("world", lfi, frame_timepoint=ft.START),
            dtype=np.float32,
        )
        T_start_scene = parser.world_to_scene_poses(
            T_start, apply_normalization=parser.normalize_world_space
        )[0]
        viewmats[i] = np.linalg.inv(T_start_scene.astype(np.float64)).astype(np.float32)

        T_end = np.asarray(
            lidar_sensor.get_frames_T_sensor_target("world", lfi, frame_timepoint=ft.END),
            dtype=np.float32,
        )
        T_end_scene = parser.world_to_scene_poses(
            T_end, apply_normalization=parser.normalize_world_space
        )[0]
        viewmats_rs[i] = np.linalg.inv(T_end_scene.astype(np.float64)).astype(np.float32)

    return LidarGroundTruth(
        lidar_id=target_lidar,
        lidar_coeffs=lidar_coeffs,
        gt_distance=gt_dist,
        valid_mask=valid,
        viewmats=viewmats,
        viewmats_rs=viewmats_rs,
        n_rows=n_rows,
        n_columns=n_columns,
    )


def load_ncore_sequence(
    meta_json_path: str | Path,
    *,
    normalize_image: bool = False,
    **parser_kwargs: Any,
) -> tuple[NCoreParser, NCoreDataset, NCoreDataset]:
    """Convenience loader returning ``(parser, train_dataset, val_dataset)``."""
    parser = NCoreParser(meta_json_path=meta_json_path, **parser_kwargs)
    train_ds = NCoreDataset(parser, split="train", normalize_image=normalize_image)
    val_ds = NCoreDataset(parser, split="val", normalize_image=normalize_image)
    return parser, train_ds, val_ds


__all__ = [
    "CameraRenderData",
    "FrameConversion",
    "LidarGroundTruth",
    "NCoreDataset",
    "NCoreParser",
    "RigidDynamicTrack",
    "build_ncore_lidar_model_ext",
    "load_ncore_lidar_gt",
    "load_ncore_sequence",
]
