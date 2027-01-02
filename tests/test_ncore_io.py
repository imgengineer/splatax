# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Unit and end-to-end compatibility tests for splatax NCore v4 data loading."""

from __future__ import annotations

import dataclasses
import enum
import json
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

import splatax
from splatax import ActivatedGaussians, RenderConfig, render
from splatax.cameras import FThetaPolynomialType, ShutterType, SpinningDirection
from splatax.data import (
    FrameConversion,
    NCoreDataset,
    NCoreParser,
    align_principal_axes,
    load_ncore_lidar_gt,
    load_ncore_sequence,
    ncore_spinning_lidar,
    normalize,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)
from splatax.sensors import angles_to_rays

# ---------------------------------------------------------------------------
# Minimal protocol-faithful mock of NVIDIA ncore SDK for offline testing
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _FakeInterval:
    start: int
    stop: int

    def cover_range(self, values: np.ndarray) -> range:
        arr = np.asarray(values, dtype=np.int64)
        lo = int(np.searchsorted(arr, self.start, side="left"))
        hi = int(np.searchsorted(arr, self.stop, side="right"))
        return range(lo, hi)


class _FakeFrameTimepoint(enum.IntEnum):
    START = 0
    END = 1


class _FakeReferencePoly(enum.Enum):
    PIXELDIST_TO_ANGLE = 0
    ANGLE_TO_PIXELDIST = 1


class _FakeShutterType(enum.Enum):
    GLOBAL = 0
    ROLLING_TOP_TO_BOTTOM = 1


@dataclasses.dataclass
class _FakeFThetaParams:
    resolution: np.ndarray
    principal_point: np.ndarray
    reference_poly: _FakeReferencePoly
    pixeldist_to_angle_poly: tuple[float, ...]
    angle_to_pixeldist_poly: tuple[float, ...]
    max_angle: float
    linear_cde: tuple[float, float, float]
    shutter_type: _FakeShutterType = _FakeShutterType.ROLLING_TOP_TO_BOTTOM

    def transform(self, *, image_domain_scale: float) -> _FakeFThetaParams:
        w, h = int(self.resolution[0]), int(self.resolution[1])
        s = float(image_domain_scale)
        nw, nh = round(w * s), round(h * s)
        if abs(w * s - nw) > 1e-6 or abs(h * s - nh) > 1e-6 or nw <= 0 or nh <= 0:
            raise ValueError("Non-integer resolution after scaling")
        # image_domain_scale multiplies pixel coordinates by s
        p2a = tuple(c / (s**k) for k, c in enumerate(self.pixeldist_to_angle_poly))
        a2p = tuple(c * s for c in self.angle_to_pixeldist_poly)
        return _FakeFThetaParams(
            resolution=np.array([nw, nh], dtype=np.int64),
            principal_point=self.principal_point * s,
            reference_poly=self.reference_poly,
            pixeldist_to_angle_poly=p2a,
            angle_to_pixeldist_poly=a2p,
            max_angle=self.max_angle,
            linear_cde=self.linear_cde,
            shutter_type=self.shutter_type,
        )


@dataclasses.dataclass
class _FakeFisheyeParams:
    resolution: np.ndarray
    focal_length: np.ndarray
    principal_point: np.ndarray
    radial_coeffs: np.ndarray
    shutter_type: _FakeShutterType = _FakeShutterType.GLOBAL

    def transform(self, *, image_domain_scale: float) -> _FakeFisheyeParams:
        s = float(image_domain_scale)
        w, h = int(self.resolution[0]), int(self.resolution[1])
        nw, nh = round(w * s), round(h * s)
        if abs(w * s - nw) > 1e-6 or abs(h * s - nh) > 1e-6 or nw <= 0 or nh <= 0:
            raise ValueError("Non-integer resolution")
        return _FakeFisheyeParams(
            resolution=np.array([nw, nh], dtype=np.int64),
            focal_length=self.focal_length * s,
            principal_point=self.principal_point * s,
            radial_coeffs=self.radial_coeffs.copy(),
            shutter_type=self.shutter_type,
        )


@dataclasses.dataclass
class _FakePinholeParams:
    resolution: np.ndarray
    focal_length: np.ndarray
    principal_point: np.ndarray
    radial_coeffs: np.ndarray | None = None
    tangential_coeffs: np.ndarray | None = None
    thin_prism_coeffs: np.ndarray | None = None
    shutter_type: _FakeShutterType = _FakeShutterType.GLOBAL

    def transform(self, *, image_domain_scale: float) -> _FakePinholeParams:
        s = float(image_domain_scale)
        w, h = int(self.resolution[0]), int(self.resolution[1])
        nw, nh = round(w * s), round(h * s)
        if abs(w * s - nw) > 1e-6 or abs(h * s - nh) > 1e-6 or nw <= 0 or nh <= 0:
            raise ValueError("Non-integer resolution")
        return _FakePinholeParams(
            resolution=np.array([nw, nh], dtype=np.int64),
            focal_length=self.focal_length * s,
            principal_point=self.principal_point * s,
            radial_coeffs=self.radial_coeffs,
            tangential_coeffs=self.tangential_coeffs,
            thin_prism_coeffs=self.thin_prism_coeffs,
            shutter_type=self.shutter_type,
        )


@dataclasses.dataclass
class _FakeLidarParams:
    row_elevations_rad: np.ndarray
    column_azimuths_rad: np.ndarray
    row_azimuth_offsets_rad: np.ndarray
    spinning_frequency_hz: float
    spinning_direction: str = "cw"

    @property
    def n_rows(self) -> int:
        return len(self.row_elevations_rad)

    @property
    def n_columns(self) -> int:
        return len(self.column_azimuths_rad)


@dataclasses.dataclass
class _FakeEdge:
    T_source_target: np.ndarray


class _FakePoseGraph:
    def __init__(self, T_world_global_to_world: np.ndarray | None = None) -> None:
        self._edge = (
            _FakeEdge(T_source_target=T_world_global_to_world)
            if T_world_global_to_world is not None
            else None
        )

    def get_edge(self, source: str, target: str) -> _FakeEdge | None:
        if source == "world" and target == "world_global":
            return self._edge
        return None


class _FakeCameraSensor:
    def __init__(
        self,
        cam_id: str,
        model_params: Any,
        n_frames: int,
        base_offset: np.ndarray,
        has_ego_mask: bool = False,
        has_frame_mask: bool = False,
    ) -> None:
        self.cam_id = cam_id
        self.model_parameters = model_params
        self.n_frames = n_frames
        self.base_offset = base_offset
        self._has_ego_mask = has_ego_mask
        self._has_frame_mask = has_frame_mask
        # Frame timestamps at 10 Hz (100_000 us spacing, 20_000 us exposure)
        starts = np.arange(n_frames, dtype=np.int64) * 100_000 + 1_000_000
        ends = starts + 20_000
        self.frames_timestamps_us = np.stack([starts, ends], axis=-1)

    def get_mask_images(self) -> dict[str, Image.Image]:
        if not self._has_ego_mask:
            return {}
        w, h = int(self.model_parameters.resolution[0]), int(self.model_parameters.resolution[1])
        arr = np.zeros((h, w), dtype=np.uint8)
        arr[-4:, :] = 255  # bottom strip is ego hood
        return {"ego": Image.fromarray(arr)}

    def get_frames_T_source_target(
        self,
        source_node: str,
        target_node: str,
        frame_indices: np.ndarray,
        frame_timepoint: _FakeFrameTimepoint,
    ) -> np.ndarray:
        poses = []
        rs_shift = 0.05 if frame_timepoint == _FakeFrameTimepoint.END else 0.0
        for idx in frame_indices:
            T = np.eye(4, dtype=np.float32)
            T[:3, 3] = self.base_offset + np.array([float(idx) * 0.5 + rs_shift, 0.0, 0.0])
            poses.append(T)
        return np.stack(poses, axis=0)

    def get_frame_image_array(self, frame_idx: int) -> np.ndarray:
        w, h = int(self.model_parameters.resolution[0]), int(self.model_parameters.resolution[1])
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[..., 0] = (frame_idx * 17) % 256
        img[..., 1] = 120
        img[..., 2] = 200
        return img

    def has_frame_generic_data(self, frame_idx: int, name: str) -> bool:
        return self._has_frame_mask and name == "mask"

    def get_frame_generic_data(self, frame_idx: int, name: str) -> np.ndarray:
        w, h = int(self.model_parameters.resolution[0]), int(self.model_parameters.resolution[1])
        mask = np.ones((h, w), dtype=bool)
        mask[:2, :] = False  # top 2 rows masked out per-frame
        return mask


@dataclasses.dataclass
class _FakePointCloud:
    xyz: np.ndarray
    rgb: np.ndarray | None
    reference_frame_timestamp_us: int

    def transform(self, target: str, ts: int, pose_graph: Any) -> _FakePointCloud:
        return self

    def has_attribute(self, name: str) -> bool:
        return name == "rgb" and self.rgb is not None

    def get_attribute(self, name: str) -> np.ndarray:
        assert name == "rgb" and self.rgb is not None
        return self.rgb


class _FakeLidarSensor:
    def __init__(self, n_frames: int = 4) -> None:
        self.frames_count = n_frames
        self.pcs_count = n_frames
        starts = np.arange(n_frames, dtype=np.int64) * 100_000 + 1_000_000
        ends = starts + 50_000
        self.frames_timestamps_us = np.stack([starts, ends], axis=-1)
        self.pc_timestamps_us = starts
        self.model_parameters = _FakeLidarParams(
            row_elevations_rad=np.linspace(0.2, -0.2, 8, dtype=np.float32),
            column_azimuths_rad=np.linspace(np.pi, -np.pi, 16, endpoint=False, dtype=np.float32),
            row_azimuth_offsets_rad=np.zeros(8, dtype=np.float32),
            spinning_frequency_hz=10.0,
            spinning_direction="cw",
        )

    def get_pc(self, pc_idx: int) -> _FakePointCloud:
        # 6 static points + 2 dynamic points located inside the vehicle cuboid at [10+idx, 2, 1]
        static_pts = np.array(
            [
                [10.0 + pc_idx, -3.0, 0.5],
                [11.0 + pc_idx, -2.5, 0.8],
                [12.0 + pc_idx, 3.5, 1.0],
                [13.0 + pc_idx, 4.0, 1.2],
                [14.0 + pc_idx, -1.0, 0.2],
                [15.0 + pc_idx, 1.5, 0.4],
            ],
            dtype=np.float32,
        )
        dyn_pts = np.array(
            [
                [10.0 + pc_idx * 0.5, 2.0, 1.0],
                [10.2 + pc_idx * 0.5, 2.1, 1.1],
            ],
            dtype=np.float32,
        )
        xyz = np.vstack([static_pts, dyn_pts])
        rgb = np.full((len(xyz), 3), 80 + pc_idx * 10, dtype=np.uint8)
        return _FakePointCloud(
            xyz=xyz, rgb=rgb, reference_frame_timestamp_us=int(self.pc_timestamps_us[pc_idx])
        )

    def has_pc_generic_data(self, pc_idx: int, name: str) -> bool:
        return name == "dynamic_flag"

    def get_pc_generic_data(self, pc_idx: int, name: str) -> np.ndarray:
        assert name == "dynamic_flag"
        return np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int32)

    def get_frame_ray_bundle_model_element(self, lfi: int) -> np.ndarray:
        return np.array([[0, 0], [3, 7], [7, 15]], dtype=np.int32)

    def get_frame_ray_bundle_return_distance_m(
        self, lfi: int, *, return_index: int = 0
    ) -> np.ndarray:
        return np.array([5.0 + lfi, 12.5 + lfi, 20.0 + lfi], dtype=np.float32)

    def get_frames_T_sensor_target(
        self, target: str, lfi: int, *, frame_timepoint: _FakeFrameTimepoint
    ) -> np.ndarray:
        T = np.eye(4, dtype=np.float32)
        shift = 0.08 if frame_timepoint == _FakeFrameTimepoint.END else 0.0
        T[:3, 3] = np.array([10.0 + lfi * 0.5 + shift, 0.0, 1.5], dtype=np.float32)
        return T


@dataclasses.dataclass
class _FakeBBox3:
    arr: np.ndarray

    def to_array(self) -> np.ndarray:
        return self.arr


@dataclasses.dataclass
class _FakeCuboidObs:
    track_id: str
    class_id: str
    reference_frame_timestamp_us: int
    bbox3: _FakeBBox3

    def transform(self, target: str, ts: int, pose_graph: Any) -> _FakeCuboidObs:
        return self


class _FakeSequenceLoaderV4:
    def __init__(
        self,
        reader: Any,
        *,
        poses_component_group_name: str = "default",
        intrinsics_component_group_name: str = "default",
        masks_component_group_name: str = "default",
    ) -> None:
        self.sequence_id = "fake_seq_0001"
        self.sequence_timestamp_interval_us = _FakeInterval(1_000_000, 1_900_000)
        self.camera_ids = ["cam_ftheta", "cam_fisheye", "cam_pinhole"]
        self.lidar_ids = ["lidar_top"]
        self.point_clouds_ids: list[str] = []
        # Simple translation in world -> world_global
        T_wg_to_w = np.eye(4, dtype=np.float32)
        T_wg_to_w[:3, 3] = np.array([2.0, -1.0, 0.0], dtype=np.float32)
        self.pose_graph = _FakePoseGraph(T_wg_to_w)

        ftheta_params = _FakeFThetaParams(
            resolution=np.array([64, 48], dtype=np.int64),
            principal_point=np.array([32.0, 24.0], dtype=np.float32),
            reference_poly=_FakeReferencePoly.ANGLE_TO_PIXELDIST,
            pixeldist_to_angle_poly=(0.0, 1.0 / 32.0, 0.0, 0.0, 0.0, 0.0),
            angle_to_pixeldist_poly=(0.0, 32.0, 0.0, 0.0, 0.0, 0.0),
            max_angle=1.2,
            linear_cde=(1.0, 0.0, 0.0),
        )
        fisheye_params = _FakeFisheyeParams(
            resolution=np.array([64, 48], dtype=np.int64),
            focal_length=np.array([40.0, 40.0], dtype=np.float32),
            principal_point=np.array([32.0, 24.0], dtype=np.float32),
            radial_coeffs=np.array([0.01, -0.005, 0.0, 0.0], dtype=np.float32),
        )
        pinhole_params = _FakePinholeParams(
            resolution=np.array([64, 48], dtype=np.int64),
            focal_length=np.array([50.0, 50.0], dtype=np.float32),
            principal_point=np.array([32.0, 24.0], dtype=np.float32),
            radial_coeffs=np.array([0.02, -0.01, 0.0, 0.0], dtype=np.float32),
            tangential_coeffs=np.array([0.001, -0.001], dtype=np.float32),
            thin_prism_coeffs=np.zeros(4, dtype=np.float32),  # should collapse to None
        )

        self._cams = {
            "cam_ftheta": _FakeCameraSensor(
                "cam_ftheta",
                ftheta_params,
                n_frames=6,
                base_offset=np.array([10.0, 0.0, 1.5], dtype=np.float32),
                has_ego_mask=True,
                has_frame_mask=True,
            ),
            "cam_fisheye": _FakeCameraSensor(
                "cam_fisheye",
                fisheye_params,
                n_frames=6,
                base_offset=np.array([10.0, 0.5, 1.5], dtype=np.float32),
            ),
            "cam_pinhole": _FakeCameraSensor(
                "cam_pinhole",
                pinhole_params,
                n_frames=6,
                base_offset=np.array([10.0, -0.5, 1.5], dtype=np.float32),
            ),
        }
        self._lidar = _FakeLidarSensor(n_frames=4)

    def get_camera_sensor(self, cid: str) -> _FakeCameraSensor:
        return self._cams[cid]

    def get_lidar_sensor(self, lid: str) -> _FakeLidarSensor:
        assert lid == "lidar_top"
        return self._lidar

    def get_point_clouds_source(self, sid: str) -> _FakeLidarSensor:
        return self.get_lidar_sensor(sid)

    def get_cuboid_track_observations(self, time_range: _FakeInterval) -> list[_FakeCuboidObs]:
        obs: list[_FakeCuboidObs] = []
        for idx in range(4):
            ts = 1_000_000 + idx * 100_000
            if time_range.start <= ts < time_range.stop:
                obs.append(
                    _FakeCuboidObs(
                        track_id="car_1",
                        class_id="Vehicle",
                        reference_frame_timestamp_us=ts,
                        bbox3=_FakeBBox3(
                            np.array([10.0 + idx * 0.5, 2.0, 1.0, 4.0, 2.0, 2.0, 0.0, 0.0, 0.0])
                        ),
                    )
                )
                obs.append(
                    _FakeCuboidObs(
                        track_id="ped_1",
                        class_id="Pedestrian",
                        reference_frame_timestamp_us=ts,
                        bbox3=_FakeBBox3(np.array([20.0, 5.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0])),
                    )
                )
        return obs


@pytest.fixture
def fake_ncore_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Register fake ``ncore`` modules in ``sys.modules`` and create a valid meta-JSON."""
    ncore_pkg = types.ModuleType("ncore")
    ncore_data = types.ModuleType("ncore.data")
    ncore_v4 = types.ModuleType("ncore.data.v4")

    ncore_data.FrameTimepoint = _FakeFrameTimepoint
    ncore_data.FThetaCameraModelParameters = _FakeFThetaParams
    ncore_data.OpenCVFisheyeCameraModelParameters = _FakeFisheyeParams
    ncore_data.OpenCVPinholeCameraModelParameters = _FakePinholeParams
    ncore_data.RowOffsetStructuredSpinningLidarModelParameters = _FakeLidarParams

    class _FakeReader:
        def __init__(self, paths: list[Path], *, open_consolidated: bool = True) -> None:
            self.paths = paths
            self.open_consolidated = open_consolidated

    ncore_v4.SequenceComponentGroupsReader = _FakeReader
    ncore_v4.SequenceLoaderV4 = _FakeSequenceLoaderV4
    ncore_data.v4 = ncore_v4
    ncore_pkg.data = ncore_data

    monkeypatch.setitem(sys.modules, "ncore", ncore_pkg)
    monkeypatch.setitem(sys.modules, "ncore.data", ncore_data)
    monkeypatch.setitem(sys.modules, "ncore.data.v4", ncore_v4)

    meta_path = tmp_path / "fake_seq.json"
    meta_path.write_text(
        json.dumps(
            {
                "sequence_id": "fake_seq_0001",
                "sequence_timestamp_interval_us": [1_000_000, 1_900_000],
                "version": "4.0",
                "component_stores": {},
            }
        ),
        encoding="utf-8",
    )
    return meta_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_frame_conversion_and_world_normalization() -> None:
    origin = np.array([10.0, -4.0, 2.0], dtype=np.float32)
    fc = FrameConversion.from_origin_scale_axis(
        target_origin=origin, target_scale=2.0, target_axis=[0, 1, 2]
    )
    assert np.isclose(fc.target_scale, 2.0)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = np.array([12.0, -4.0, 2.0], dtype=np.float32)
    out = fc.transform_poses(pose)
    assert out.shape == (4, 4)
    np.testing.assert_allclose(out[:3, 3], np.array([4.0, 0.0, 0.0], dtype=np.float32), atol=1e-5)

    # Multi-camera normalization invariants
    rng = np.random.default_rng(0)
    c2ws = []
    for angle in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        eye = np.array([5.0 * np.cos(angle), 1.0, 5.0 * np.sin(angle)], dtype=np.float64)
        fwd = -eye / np.linalg.norm(eye)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, -up, fwd, eye
        c2ws.append(c2w)
    c2ws_arr = np.stack(c2ws, axis=0)
    pts = rng.normal(size=(64, 3))

    T_sim = similarity_from_cameras(c2ws_arr)
    c2w_norm, pts_norm, T_total = normalize(c2ws_arr, pts)
    assert T_sim.shape == (4, 4)
    assert T_total.shape == (4, 4)
    np.testing.assert_allclose(pts_norm, transform_points(T_total, pts), atol=1e-6)
    # Camera rotations remain orthonormal after similarity transform
    for R in c2w_norm[:, :3, :3]:
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
    T_pca = align_principal_axes(pts)
    assert np.isclose(np.linalg.det(T_pca[:3, :3]), 1.0, atol=1e-6)
    c2w_tx = transform_cameras(T_pca, c2ws_arr)
    assert c2w_tx.shape == c2ws_arr.shape


def test_import_without_ncore_and_actionable_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Top-level module import always works without ncore installed
    assert hasattr(splatax.data, "NCoreParser")

    monkeypatch.setitem(sys.modules, "ncore", None)
    monkeypatch.setitem(sys.modules, "ncore.data", None)
    monkeypatch.setitem(sys.modules, "ncore.data.v4", None)
    dummy = tmp_path / "seq.json"
    dummy.write_text("{}", encoding="utf-8")
    with pytest.raises(ImportError, match="NVIDIA `ncore` SDK"):
        NCoreParser(dummy)


def test_ncore_parser_cameras_dataset_and_grain(fake_ncore_env: Path) -> None:
    # Multi-camera ambiguity error when camera_ids omitted
    with pytest.raises(ValueError, match="Multiple camera sensors"):
        NCoreParser(fake_ncore_env, verbose=False)

    parser, train_ds, val_ds = load_ncore_sequence(
        fake_ncore_env,
        factor=0.5,
        test_every=4,
        camera_ids=["cam_ftheta", "cam_fisheye", "cam_pinhole"],
        lidar_ids=["lidar_top"],
        n_camera_mask_dilation_iterations=1,
        max_lidar_points=20,
        seed=0,
        verbose=False,
    )

    assert parser.sequence_id == "fake_seq_0001"
    assert parser.num_cameras == 3
    assert parser.lidar_ids == ["lidar_top"]
    assert parser.imsize_dict["cam_ftheta"] == (32, 24)
    assert len(parser.frame_list) == 18
    assert len(train_ds) + len(val_ds) == 18

    # Camera models and distortion attributes
    ftheta = parser.cameras["cam_ftheta"]
    assert ftheta.model == "ftheta" and (ftheta.width, ftheta.height) == (32, 24)
    assert ftheta.ftheta is not None
    assert ftheta.ftheta.reference_poly == FThetaPolynomialType.ANGLE_TO_PIXELDIST
    assert ftheta.shutter == ShutterType.ROLLING_TOP_TO_BOTTOM

    fisheye = parser.cameras["cam_fisheye"]
    assert fisheye.model == "fisheye"
    assert fisheye.radial_coeffs is not None and fisheye.radial_coeffs.shape == (1, 4)

    pinhole = parser.cameras["cam_pinhole"]
    assert pinhole.model == "pinhole" and not pinhole.is_plain_pinhole
    assert pinhole.radial_coeffs is not None
    assert pinhole.tangential_coeffs is not None
    assert pinhole.thin_prism_coeffs is None  # all-zero collapsed to None

    # Scene origin centered near mean camera position
    np.testing.assert_allclose(parser.camtoworlds[:, :3, 3].mean(axis=0), np.zeros(3), atol=1e-4)
    assert not np.allclose(parser.camtoworlds, parser.camtoworlds_end)

    # Static init point cloud: 4 sweeps * 6 static pts = 24 > max_lidar_points=20 -> subsampled to 20
    assert parser.points.shape == (20, 3)
    assert parser.points_rgb.shape == (20, 3)
    assert parser.points_rgb.dtype == np.uint8

    # Lazy item inspection (frame 0 of train_ds is index 1 -> cam_ftheta with ego + frame mask)
    sample = train_ds[0]
    assert sample["image"].shape == (24, 32, 3)
    assert sample["image"].dtype == np.uint8
    assert sample["K"].shape == (3, 3)
    np.testing.assert_allclose(sample["viewmat"] @ sample["camtoworld"], np.eye(4), atol=1e-5)
    assert "mask" in sample and sample["mask"].shape == (24, 32) and sample["mask"].dtype == bool
    # Top row masked by per-frame mask and bottom rows masked by ego mask
    assert not bool(sample["mask"][0, 0])
    assert not bool(sample["mask"][-1, 0])
    assert bool(sample["mask"][12, 16])

    # Grain IterDataset streaming
    grain_ds = train_ds.to_grain_dataset(steps=5, shuffle=True, seed=1, num_threads=2)
    items = list(grain_ds)
    assert len(items) == 5
    assert items[0]["image"].shape == (24, 32, 3)


def test_ncore_rigid_dynamic_tracks_and_normalization(fake_ncore_env: Path) -> None:
    parser = NCoreParser(
        fake_ncore_env,
        camera_ids=["cam_pinhole"],
        lidar_ids=["lidar_top"],
        normalize_world_space=True,
        rigid_dynamic_track_class_ids=["vehicle"],
        verbose=False,
    )
    assert parser.transform is not None
    # Only "vehicle" track ("car_1") kept; "pedestrian" ignored
    assert len(parser.rigid_dynamic_tracks) == 1
    track = parser.rigid_dynamic_tracks[0]
    assert track.track_id == "car_1"
    assert track.class_id == "vehicle"
    assert track.points_local.shape == (8, 3)  # 4 frames * 2 dynamic points inside box
    assert track.poses_local_to_scene.shape == (4, 4, 4)
    # Normalized rotations stay orthonormal
    for R in track.poses_local_to_scene[:, :3, :3]:
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-5)


def test_ncore_lidar_gt_and_rendering(fake_ncore_env: Path) -> None:
    parser = NCoreParser(
        fake_ncore_env,
        factor=0.5,
        camera_ids=["cam_ftheta"],
        lidar_ids=["lidar_top"],
        normalize_world_space=False,
        verbose=False,
    )
    ds = NCoreDataset(parser, split="train", normalize_image=True)
    sample = ds[0]

    def gaussians_at(points: np.ndarray, viewmat: np.ndarray) -> ActivatedGaussians:
        """Gaussians at the given points in the coordinates of a sensor."""
        n = len(points)
        return ActivatedGaussians(
            means=jnp.asarray((points - viewmat[:3, 3]) @ viewmat[:3, :3], dtype=jnp.float32),
            quats=jnp.tile(jnp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float32), (n, 1)),
            scales=jnp.full((n, 3), 0.25, dtype=jnp.float32),
            opacities=jnp.full((n,), 0.8, dtype=jnp.float32),
        )

    # End-to-end 3DGUT FTheta rendering
    points = np.random.default_rng(0).uniform(-1.0, 1.0, (16, 3)) + [0.0, 0.0, 5.0]
    gaussians = gaussians_at(points, sample["viewmat"])
    colors = jnp.asarray(parser.points_rgb[:16], dtype=jnp.float32) / 255.0

    cameras = parser.cameras[sample["camera_id"]].replace(
        viewmats=jnp.asarray(sample["viewmat"][None]),
        viewmats_end=jnp.asarray(sample["viewmat_end"][None]),
    )
    np.testing.assert_allclose(cameras.Ks[0], sample["K"])
    out = render(gaussians, cameras, RenderConfig(method="3dgut"), colors=colors)
    assert out.rgb.shape == (1, 24, 32, 3)
    assert out.alpha.shape == (1, 24, 32, 1)
    assert bool(jnp.all(jnp.isfinite(out.rgb))) and float(out.alpha.max()) > 0.1

    # End-to-end LiDAR model + GT loading + LiDAR rendering
    lidar_gt = load_ncore_lidar_gt(parser)
    assert lidar_gt is not None
    assert lidar_gt.lidar_id == "lidar_top"
    assert lidar_gt.lidar.spinning_direction == SpinningDirection.CLOCKWISE
    assert lidar_gt.gt_distance.shape == (4, 8, 16, 1)
    assert int(lidar_gt.valid_mask[0].sum()) == 3
    np.testing.assert_allclose(lidar_gt.gt_distance[0, 0, 0, 0], 5.0, atol=1e-5)

    # Verify normalized world space scales LiDAR GT distances consistently
    norm_parser = NCoreParser(
        fake_ncore_env,
        factor=0.5,
        camera_ids=["cam_ftheta"],
        lidar_ids=["lidar_top"],
        normalize_world_space=True,
        verbose=False,
    )
    norm_lidar_gt = load_ncore_lidar_gt(norm_parser)
    assert norm_lidar_gt is not None and norm_parser.transform is not None
    expected_scale = float(np.linalg.norm(norm_parser.transform[0, :3]))
    np.testing.assert_allclose(
        norm_lidar_gt.gt_distance[0, 0, 0, 0], 5.0 * expected_scale, rtol=1e-5
    )

    # Also verify ncore_spinning_lidar standalone
    lidar = ncore_spinning_lidar(_FakeLidarSensor().model_parameters)
    assert lidar.n_rows == 8 and lidar.n_columns == 16

    # Render the distances of one sweep, with a Gaussian 5 m away on some of the rays
    rows, columns = np.arange(8), np.arange(8) + 4
    rays = angles_to_rays(lidar_gt.lidar.element_angles(rows, columns))
    gaussians = gaussians_at(5.0 * np.asarray(rays), lidar_gt.viewmats[0])
    config = RenderConfig(method="3dgut", color=False, depth="expected", ray_depth=True)
    cameras = lidar_gt.cameras(0)
    out = render(gaussians, cameras, config)
    assert out.depth.shape == out.alpha.shape == lidar_gt.gt_distance[:1].shape == (1, 8, 16, 1)
    assert float(out.alpha[0, rows, columns].min()) > 0.5
    # The sensor moves during the sweep, by less than this.
    np.testing.assert_allclose(out.depth[0, rows, columns], 5.0, atol=0.3)


def test_ncore_dataset_can_be_sent_to_worker_processes(fake_ncore_env: Path) -> None:
    _, train_ds, _ = load_ncore_sequence(
        fake_ncore_env, camera_ids=["cam_ftheta"], lidar_ids=["lidar_top"], verbose=False
    )
    want = train_ds[1]  # opens a sequence loader in this process
    copy = pickle.loads(pickle.dumps(train_ds))
    assert not copy._worker_resources
    got = copy[1]
    assert got.keys() == want.keys()
    np.testing.assert_array_equal(got["image"], want["image"])
    np.testing.assert_array_equal(got["viewmat"], want["viewmat"])


@pytest.mark.parametrize(
    "window,sweeps",
    [
        ({}, [0, 1, 2, 3]),
        ({"duration_sec": 0.12}, [0, 1]),
        ({"seek_offset_sec": 0.12}, [1, 2, 3]),
        ({"seek_offset_sec": 0.12, "duration_sec": 0.1}, [1, 2]),
        ({"seek_offset_sec": 0.25, "duration_sec": 0.2}, [3]),
    ],
)
def test_ncore_lidar_covers_the_time_window_of_the_parser(
    fake_ncore_env: Path, window: dict[str, float], sweeps: list[int]
) -> None:
    parser = NCoreParser(
        fake_ncore_env, camera_ids=["cam_pinhole"], lidar_ids=["lidar_top"], verbose=False, **window
    )
    for duration in (None, window.get("duration_sec")):
        gt = load_ncore_lidar_gt(parser, duration_sec=duration)
        assert gt is not None
        # The first return of sweep i is at 5 + i meters.
        np.testing.assert_allclose(gt.gt_distance[:, 0, 0, 0], 5.0 + np.asarray(sweeps))
        assert len(gt.viewmats) == len(gt.viewmats_end) == len(gt.valid_mask) == len(sweeps)


@pytest.mark.parametrize("dynamic", [None, ["vehicle"]])
def test_ncore_unreadable_point_clouds_are_reported(
    fake_ncore_env: Path, monkeypatch: pytest.MonkeyPatch, dynamic: list[str] | None
) -> None:
    get_pc = _FakeLidarSensor.get_pc

    def broken(self, pc_idx: int):
        if pc_idx == 2:
            raise OSError("truncated chunk")
        return get_pc(self, pc_idx)

    monkeypatch.setattr(_FakeLidarSensor, "get_pc", broken)
    with pytest.warns(UserWarning, match="point cloud 2 of 'lidar_top'.*truncated chunk") as record:
        NCoreParser(
            fake_ncore_env,
            camera_ids=["cam_pinhole"],
            lidar_ids=["lidar_top"],
            rigid_dynamic_track_class_ids=dynamic,
            verbose=False,
        )
    assert len(record) == (1 if dynamic is None else 2)


def test_simple_trainer_ncore_smoke(fake_ncore_env: Path) -> None:
    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    import simple_trainer

    cfg = simple_trainer.Config(
        data_type="ncore",
        data_dir=fake_ncore_env,
        data_factor=2.0,
        ncore_camera_ids=["cam_ftheta"],
        ncore_lidar_ids=["lidar_top"],
        ncore_rolling_shutter=True,
        max_steps=2,
        sh_degree=1,
        log_every=2,
        seed=0,
    )
    metrics = simple_trainer.run_training(cfg)
    assert np.isfinite(metrics["loss"])
    assert metrics["num_gaussians"] > 0


def test_av_trainer_ncore_lidar_render_and_mcmc_smoke(fake_ncore_env: Path, tmp_path: Path) -> None:
    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    import av_trainer

    out_dir = tmp_path / "av_ncore"
    losses, ckpts = av_trainer.train(
        scene_path=fake_ncore_env,
        max_steps=2,
        lr=0.005,
        log_every=1,
        eval_every=0,
        result_dir=out_dir,
        use_mcmc=True,
        cap_max=64,
        sh_degree=1,
        sh_degree_interval=1,
        cameras=["cam_ftheta"],
        lidars=["lidar_top"],
        downscale=2,
        lidar_render=True,
        lidar_render_subsample=1,
        lidar_render_weight=0.001,
        seed=0,
    )
    assert len(losses) == 2
    assert all(np.isfinite(v) for v in losses)
    assert len(ckpts) == 1
    assert np.isfinite(ckpts[0]["mean_psnr"])
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "model.npz").is_file()
    assert Path(ckpts[0]["checkpoint_path"]).is_file()


def test_av_trainer_pandaset_npz_and_checkpoint_eval(tmp_path: Path) -> None:
    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    import av_trainer

    # Construct a tiny synthetic PandaSet-format NPZ scene (2 train + 1 test frame, 2 cams)
    n_frames, n_cams, h, w = 3, 2, 24, 32
    rng = np.random.default_rng(7)
    images = rng.integers(30, 220, size=(n_frames, n_cams, h, w, 3), dtype=np.uint8)
    cam_intrinsics = np.array(
        [[28.0, 28.0, w / 2.0, h / 2.0], [28.0, 28.0, w / 2.0, h / 2.0]],
        dtype=np.float32,
    )
    cam_to_worlds = np.broadcast_to(np.eye(4, dtype=np.float32), (n_frames, n_cams, 4, 4)).copy()
    for fi in range(n_frames):
        for ci in range(n_cams):
            cam_to_worlds[fi, ci, :3, 3] = np.array([fi * 0.4, ci * 0.3, -3.0], dtype=np.float32)

    pts_per_frame = 12
    lidar_pts = np.zeros((n_frames * pts_per_frame, 4), dtype=np.float32)
    lidar_pts[:, :2] = rng.uniform(-1.0, 1.0, size=(len(lidar_pts), 2))
    lidar_pts[:, 2] = rng.uniform(1.0, 4.0, size=(len(lidar_pts),))
    lidar_pts[:, 3] = 0.6
    lidar_fids = np.repeat(np.arange(n_frames, dtype=np.int64), pts_per_frame)
    is_test = np.array([False, False, True], dtype=bool)

    npz_path = tmp_path / "mini_pandaset.npz"
    np.savez(
        npz_path,
        images=images,
        cam_intrinsics=cam_intrinsics,
        cam_to_worlds=cam_to_worlds,
        lidar_points=lidar_pts,
        lidar_frame_indices=lidar_fids,
        is_test=is_test,
        camera_names=np.array(["front", "front_left"]),
    )

    train_dir = tmp_path / "av_pandaset"
    losses, ckpts = av_trainer.train(
        scene_path=npz_path,
        max_steps=2,
        lr=0.005,
        log_every=1,
        eval_every=0,
        result_dir=train_dir,
        sh_degree=0,
        seed=0,
    )
    assert len(losses) == 2 and all(np.isfinite(v) for v in losses)
    assert len(ckpts) == 1

    eval_dir = tmp_path / "av_pandaset_eval"
    eval_res = av_trainer.evaluate_checkpoint(
        path=ckpts[0]["checkpoint_path"],
        scene_path=str(npz_path),
        result_dir=eval_dir,
    )
    assert np.isfinite(eval_res["mean_psnr"])
    assert (eval_dir / "summary.json").is_file()
    assert (eval_dir / "renders" / "eval_f2_front.png").is_file()


def test_ncore_helpers_and_parser_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Exercise NCore helper edge cases, mask resizing/dilation, and parser/dataset validation."""
    from types import SimpleNamespace

    from PIL import Image

    from splatax.data import _ncore as nc

    with pytest.raises(ValueError, match="Invalid camera resolution"):
        nc._extract_resolution(SimpleNamespace(resolution=[640]))
    assert nc._extract_resolution(SimpleNamespace(resolution=[640, 480])) == (640, 480)

    assert nc._parse_optional_coeffs(None) is None
    assert nc._parse_optional_coeffs([0.0, 0.0]) is None
    assert nc._parse_optional_coeffs([0.1, 0.0]) is not None

    # _load_ego_mask: missing key, PIL image, 3-ch ndarray, with and without dilation
    assert nc._load_ego_mask(SimpleNamespace(get_mask_images=dict), 0) is None
    pil_ego = Image.fromarray(np.array([[0, 255], [0, 0]], dtype=np.uint8))
    m_pil = nc._load_ego_mask(SimpleNamespace(get_mask_images=lambda: {"ego": pil_ego}), 0)
    assert m_pil is not None and m_pil.dtype == bool and int(m_pil.sum()) == 1
    arr3 = np.zeros((5, 5, 3), dtype=np.uint8)
    arr3[2, 2, :] = 1
    m_dil = nc._load_ego_mask(SimpleNamespace(get_mask_images=lambda: {"ego": arr3}), 1)
    assert m_dil is not None and m_dil.shape == (5, 5) and int(m_dil.sum()) == 5

    # _resize_rgb & _resize_mask: both identity and resized shapes
    img = np.full((6, 8, 3), 100, dtype=np.uint8)
    assert nc._resize_rgb(img, 8, 6) is img
    assert nc._resize_rgb(img, 4, 3).shape == (3, 4, 3)
    msk = np.ones((6, 8), dtype=bool)
    assert nc._resize_mask(msk, 8, 6) is msk
    assert nc._resize_mask(msk, 4, 3).shape == (3, 4)

    # _open_sequence_loader: missing file & missing required JSON keys
    stub_parser = object.__new__(nc.NCoreParser)
    with pytest.raises(FileNotFoundError, match="is not a file"):
        stub_parser._open_sequence_loader(tmp_path / "missing.json")
    bad_meta = tmp_path / "bad.json"
    bad_meta.write_text('{"version": 4}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid NCore v4"):
        stub_parser._open_sequence_loader(bad_meta)

    # _resolve_sensor_ids: ambiguity, missing IDs, and verbose single-sensor auto-detection
    stub_parser._verbose = True
    multi_loader = SimpleNamespace(
        camera_ids=["cam_a", "cam_b"], lidar_ids=["lid_a"], point_clouds_ids=["pc_b"]
    )
    with pytest.raises(ValueError, match="Multiple camera sensors"):
        stub_parser._resolve_sensor_ids(multi_loader, None, ["lid_a"])
    with pytest.raises(ValueError, match="Multiple point cloud sources"):
        stub_parser._resolve_sensor_ids(multi_loader, ["cam_a"], None)
    with pytest.raises(ValueError, match="not found in dataset cameras"):
        stub_parser._resolve_sensor_ids(multi_loader, ["cam_missing"], ["lid_a"])
    with pytest.raises(ValueError, match="not found in dataset point cloud"):
        stub_parser._resolve_sensor_ids(multi_loader, ["cam_a"], ["lid_missing"])
    single_loader = SimpleNamespace(camera_ids=["cam_a"], lidar_ids=["lid_a"], point_clouds_ids=[])
    stub_parser._resolve_sensor_ids(single_loader, None, None)
    assert stub_parser.camera_ids == ["cam_a"] and stub_parser.lidar_ids == ["lid_a"]

    # _get_pc_color: generic fallback, bad shape, bad dtype
    pc_none = SimpleNamespace(has_attribute=lambda k: False)
    src_gen = SimpleNamespace(
        has_pc_generic_data=lambda i, k: True,
        get_pc_generic_data=lambda i, k: np.zeros((4, 3), dtype=np.uint8),
    )
    assert nc.NCoreParser._get_pc_color(pc_none, src_gen, 0, "rgb", 4).shape == (4, 3)
    src_bad_shape = SimpleNamespace(
        has_pc_generic_data=lambda i, k: True,
        get_pc_generic_data=lambda i, k: np.zeros((3, 3), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="does not match"):
        nc.NCoreParser._get_pc_color(pc_none, src_bad_shape, 0, "rgb", 4)
    src_bad_dtype = SimpleNamespace(
        has_pc_generic_data=lambda i, k: True,
        get_pc_generic_data=lambda i, k: np.zeros((4, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Expected uint8 RGB"):
        nc.NCoreParser._get_pc_color(pc_none, src_bad_dtype, 0, "rgb", 4)

    # NCoreDataset validation & load_ncore_lidar_gt empty-lidar guard
    fake_parser = SimpleNamespace(frame_list=[0, 1], test_every=2, lidar_ids=[])
    with pytest.raises(ValueError, match="split must be"):
        nc.NCoreDataset(fake_parser, split="test")  # type: ignore[arg-type]
    ds = nc.NCoreDataset(fake_parser, split="train")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="steps must be nonnegative"):
        ds.to_grain_dataset(steps=-1)

    monkeypatch.setattr(nc, "_import_ncore", lambda: (SimpleNamespace(), SimpleNamespace(), None))
    assert nc.load_ncore_lidar_gt(fake_parser) is None  # type: ignore[arg-type]
