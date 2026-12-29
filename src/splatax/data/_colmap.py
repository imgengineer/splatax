# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""COLMAP scene, camera, sparse point-cloud, and sparse depth loader.

Supports both binary (``.bin``) and text (``.txt``) COLMAP reconstructions with
zero ``pycolmap`` or OpenCV dependencies across all standard camera models:
``SIMPLE_PINHOLE``, ``PINHOLE``, ``SIMPLE_RADIAL``, ``RADIAL``, ``OPENCV``,
``OPENCV_FISHEYE``, and ``FULL_OPENCV``.
"""

from __future__ import annotations

import functools
import os
import shutil
import struct
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, Literal, NamedTuple

import grain
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from PIL import Image

from ._loading import (
    DEFAULT_NUM_WORKERS,
    ColmapCamera,
    Frame,
    _qvec_to_rotmat,
    build_index_sampler,
    pinned_host_sharding,
    remap_image_bilinear,
    resolve_cache_images,
)
from ._normalize import (
    align_principal_axes,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)

# COLMAP binary camera model ID -> (model_name, num_params)
_COLMAP_MODEL_BY_ID: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
}


@dataclass(frozen=True)
class _ParsedCamera:
    camera_id: int
    colmap_model: str
    camera_model: Literal["pinhole", "fisheye"]
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    radial_coeffs: np.ndarray | None
    tangential_coeffs: np.ndarray | None

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


def _has_distortion(camera: _ParsedCamera | ColmapCamera) -> bool:
    return camera.camera_model == "fisheye" or any(
        coeffs is not None and bool(np.any(coeffs != 0.0))
        for coeffs in (camera.radial_coeffs, camera.tangential_coeffs)
    )


def _records(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _sparse_dir(scene_dir: Path) -> Path:
    sparse = scene_dir / "sparse" / "0"
    return sparse if sparse.exists() else scene_dir / "sparse"


def _parse_camera_params(
    camera_id: int,
    model: str,
    width: int,
    height: int,
    params: tuple[float, ...] | list[float],
    downsample: float = 1.0,
) -> _ParsedCamera:
    model = str(model).upper()
    p = [float(x) for x in params]
    radial: np.ndarray | None = None
    tangential: np.ndarray | None = None
    camera_model: Literal["pinhole", "fisheye"] = "pinhole"

    if model == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    elif model == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    elif model == "SIMPLE_RADIAL":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        radial = np.array([p[3], 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        tangential = np.zeros((2,), dtype=np.float32)
    elif model == "RADIAL":
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        radial = np.array([p[3], p[4], 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        tangential = np.zeros((2,), dtype=np.float32)
    elif model == "OPENCV":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        radial = np.array([p[4], p[5], 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        tangential = np.array([p[6], p[7]], dtype=np.float32)
    elif model == "OPENCV_FISHEYE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        radial = np.array([p[4], p[5], p[6], p[7]], dtype=np.float32)
        tangential = None
        camera_model = "fisheye"
    elif model == "FULL_OPENCV":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        radial = np.array([p[4], p[5], p[8], p[9], p[10], p[11]], dtype=np.float32)
        tangential = np.array([p[6], p[7]], dtype=np.float32)
    else:
        raise ValueError(
            f"Unsupported COLMAP camera model {model!r}. Supported: "
            "SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV, OPENCV_FISHEYE, FULL_OPENCV."
        )

    new_width = max(1, round(width / downsample))
    new_height = max(1, round(height / downsample))
    scale_x, scale_y = new_width / width, new_height / height
    return _ParsedCamera(
        camera_id=int(camera_id),
        colmap_model=model,
        camera_model=camera_model,
        width=new_width,
        height=new_height,
        fx=fx * scale_x,
        fy=fy * scale_y,
        cx=cx * scale_x,
        cy=cy * scale_y,
        radial_coeffs=radial,
        tangential_coeffs=tangential,
    )


def _distort_normalized(
    x: np.ndarray,
    y: np.ndarray,
    camera_model: str,
    radial_coeffs: np.ndarray | None,
    tangential_coeffs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map normalized pinhole coordinates into the camera's native image model."""
    if camera_model == "fisheye":
        r = np.hypot(x, y)
        theta = np.arctan(r)
        t2 = theta * theta
        k = np.zeros((4,), dtype=np.float64)
        if radial_coeffs is not None:
            rc = np.asarray(radial_coeffs, dtype=np.float64).reshape(-1)
            k[: min(len(rc), 4)] = rc[: min(len(rc), 4)]
        theta_d = theta * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
        scale = np.where(r > 1e-12, theta_d / np.where(r > 1e-12, r, 1.0), 1.0)
        xd = x * scale
        yd = y * scale
    else:
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        k = np.zeros((6,), dtype=np.float64)
        if radial_coeffs is not None:
            rc = np.asarray(radial_coeffs, dtype=np.float64).reshape(-1)
            k[: min(len(rc), 6)] = rc[: min(len(rc), 6)]
        p = np.zeros((2,), dtype=np.float64)
        if tangential_coeffs is not None:
            tc = np.asarray(tangential_coeffs, dtype=np.float64).reshape(-1)
            p[: min(len(tc), 2)] = tc[: min(len(tc), 2)]
        num = 1.0 + k[0] * r2 + k[1] * r4 + k[2] * r6
        den = 1.0 + k[3] * r2 + k[4] * r4 + k[5] * r6
        radial = num / np.where(np.abs(den) > 1e-12, den, 1.0)
        xd = x * radial + 2.0 * p[0] * x * y + p[1] * (r2 + 2.0 * x * x)
        yd = y * radial + p[0] * (r2 + 2.0 * y * y) + 2.0 * p[1] * x * y
    return xd, yd


def compute_undistort_maps(
    K: np.ndarray,
    width: int,
    height: int,
    camera_model: str,
    radial_coeffs: np.ndarray | None = None,
    tangential_coeffs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int], np.ndarray | None]:
    """Compute pure-NumPy undistortion remap tables, updated ``K``, ROI, and valid mask.

    Supports OpenCV perspective radial/tangential models (``SIMPLE_RADIAL``,
    ``RADIAL``, ``OPENCV``, ``FULL_OPENCV``) and equidistant fisheye
    (``OPENCV_FISHEYE``).

    Returns:
        ``(mapx, mapy, K_undist, roi, mask)`` where ``roi = (x, y, w, h)`` and
        ``mask`` is ``(h, w)`` bool (or ``None`` when every pixel in ROI is valid).
    """
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
        indexing="xy",
    )
    x = (grid_x - cx) / max(fx, 1e-12)
    y = (grid_y - cy) / max(fy, 1e-12)

    xd, yd = _distort_normalized(x, y, camera_model, radial_coeffs, tangential_coeffs)
    mapx = (fx * xd + cx).astype(np.float32)
    mapy = (fy * yd + cy).astype(np.float32)

    valid = (mapx >= 0.0) & (mapx <= float(width - 1)) & (mapy >= 0.0) & (mapy <= float(height - 1))
    if np.any(valid):
        ys, xs = np.nonzero(valid)
        x_min, x_max = int(xs.min()), int(xs.max()) + 1
        y_min, y_max = int(ys.min()), int(ys.max()) + 1
    else:
        x_min, x_max, y_min, y_max = 0, width, 0, height

    roi = (x_min, y_min, x_max - x_min, y_max - y_min)
    K_undist = K.copy()
    K_undist[0, 2] -= float(x_min)
    K_undist[1, 2] -= float(y_min)
    roi_mask = valid[y_min:y_max, x_min:x_max]
    mask = None if bool(np.all(roi_mask)) else roi_mask.astype(np.bool_)
    return mapx, mapy, K_undist, roi, mask


def _read(fid: BinaryIO, fmt: str):
    record = struct.Struct("<" + fmt)
    data = fid.read(record.size)
    if len(data) != record.size:
        raise ValueError("truncated COLMAP binary file")
    return record.unpack(data)


def _read_name(fid: BinaryIO) -> str:
    chars = bytearray()
    while True:
        char = fid.read(1)
        if not char:
            raise ValueError("truncated COLMAP image name")
        if char == b"\0":
            return chars.decode("utf-8")
        chars.extend(char)


def _read_cameras_text(path: Path, downsample: float = 1.0) -> dict[int, _ParsedCamera]:
    cameras: dict[int, _ParsedCamera] = {}
    for line in _records(path):
        parts = line.split()
        camera_id, model, width, height = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        params = [float(x) for x in parts[4:]]
        cameras[camera_id] = _parse_camera_params(
            camera_id, model, width, height, params, downsample
        )
    return cameras


def _read_cameras_binary(path: Path, downsample: float = 1.0) -> dict[int, _ParsedCamera]:
    cameras: dict[int, _ParsedCamera] = {}
    with path.open("rb") as fid:
        for _ in range(_read(fid, "Q")[0]):
            camera_id, model_id, width, height = _read(fid, "iiQQ")
            if model_id not in _COLMAP_MODEL_BY_ID:
                raise ValueError(f"camera {camera_id}: unsupported COLMAP model ID {model_id}")
            model, n_params = _COLMAP_MODEL_BY_ID[model_id]
            params = _read(fid, "d" * n_params)
            cameras[camera_id] = _parse_camera_params(
                camera_id, model, width, height, params, downsample
            )
    return cameras


def _read_images_text(
    path: Path,
) -> list[tuple[int, str, np.ndarray, np.ndarray, int, np.ndarray]]:
    """Return list of ``(image_id, name, qvec, tvec, camera_id, point3d_ids)``."""
    lines = [
        line.strip() for line in path.read_text().splitlines() if not line.lstrip().startswith("#")
    ]
    if len(lines) % 2 and lines[-1]:
        lines.append("")  # the last image has no points, and its blank line is missing
    if len(lines) % 2:
        raise ValueError("COLMAP images.txt must contain two lines per image")
    out: list[tuple[int, str, np.ndarray, np.ndarray, int, np.ndarray]] = []
    for i in range(0, len(lines), 2):
        header = lines[i]
        if not header:
            continue
        parts = header.split(maxsplit=9)
        image_id = int(parts[0])
        qvec = np.array([float(x) for x in parts[1:5]], dtype=np.float64)
        tvec = np.array([float(x) for x in parts[5:8]], dtype=np.float64)
        camera_id = int(parts[8])
        name = parts[9]
        p2d_tokens = lines[i + 1].split() if i + 1 < len(lines) else []
        p3d_ids = np.array(p2d_tokens[2::3], dtype=np.int64)
        out.append((image_id, name, qvec, tvec, camera_id, p3d_ids[p3d_ids >= 0]))
    return out


def _read_images_binary(
    path: Path,
) -> list[tuple[int, str, np.ndarray, np.ndarray, int, np.ndarray]]:
    """Return list of ``(image_id, name, qvec, tvec, camera_id, point3d_ids)``."""
    out: list[tuple[int, str, np.ndarray, np.ndarray, int, np.ndarray]] = []
    point2d = np.dtype([("xy", "<f8", 2), ("point3d_id", "<i8")])
    with path.open("rb") as fid:
        for _ in range(_read(fid, "Q")[0]):
            record = _read(fid, "idddddddi")
            image_id = int(record[0])
            qvec = np.array(record[1:5], dtype=np.float64)
            tvec = np.array(record[5:8], dtype=np.float64)
            camera_id = int(record[8])
            name = _read_name(fid)
            n_pts2d = int(_read(fid, "Q")[0])
            raw_pts = fid.read(24 * n_pts2d)
            if len(raw_pts) != 24 * n_pts2d:
                raise ValueError("truncated COLMAP images.bin point2D records")
            p3d_ids = np.frombuffer(raw_pts, dtype=point2d)["point3d_id"]
            out.append((image_id, name, qvec, tvec, camera_id, p3d_ids[p3d_ids >= 0]))
    return out


class _Points3D(NamedTuple):
    """Points of a COLMAP model.

    ``tracks`` returns the indices of the points that each image sees, by the ID of the image.
    """

    ids: np.ndarray
    xyz: np.ndarray
    rgb: np.ndarray
    errors: np.ndarray
    tracks: Callable[[], dict[int, np.ndarray]]


#: What ``points3D.bin`` says about a point before the elements of its track
_POINT3D = np.dtype(
    [("id", "<i8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("length", "<i8")]
)


def _read_points3d(sparse: Path) -> _Points3D:
    """The points of ``points3D.bin`` or ``points3D.txt``, or none if both files are missing."""
    binary = sparse / "points3D.bin"
    text = sparse / "points3D.txt"
    if binary.exists():
        data = binary.read_bytes()
        # The size of a record depends on the length of the track.
        length_at = struct.Struct("<q").unpack_from
        starts, end, size = [], 8, _POINT3D.itemsize
        try:
            for _ in range(length_at(data)[0]):
                starts.append(end)
                end += size + 8 * length_at(data, end + size - 8)[0]
        except struct.error:
            end = len(data) + 1
        if end > len(data):
            raise ValueError("truncated COLMAP points3D.bin")
        first = np.array(starts, dtype=np.int64)
        points = _records_at(data, first, _POINT3D)
        tracks = functools.partial(_tracks, data, first + size, points["length"])
        xyz, errors = (points[name].astype(np.float32) for name in ("xyz", "error"))
        return _Points3D(points["id"], xyz, points["rgb"], errors, tracks)

    records = [line.split() for line in _records(text)] if text.exists() else []
    images: dict[int, list[int]] = {}
    for i, parts in enumerate(records):
        for image_id in parts[8:-1:2]:
            images.setdefault(int(image_id), []).append(i)
    return _Points3D(
        np.array([parts[0] for parts in records], dtype=np.int64),
        np.array([parts[1:4] for parts in records], dtype=np.float32).reshape(-1, 3),
        np.array([parts[4:7] for parts in records], dtype=np.uint8).reshape(-1, 3),
        np.array([parts[7] for parts in records], dtype=np.float32),
        lambda: {image_id: np.array(points) for image_id, points in images.items()},
    )


def _records_at(data: bytes, starts: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """The records of type ``dtype`` that start at the bytes ``starts`` of ``data``."""
    if starts.size == 0:
        return np.zeros(0, dtype=dtype)
    raw = np.frombuffer(data, dtype=np.uint8)
    windows = np.lib.stride_tricks.sliding_window_view(raw, dtype.itemsize)
    return windows[starts].view(dtype)[:, 0]


def _tracks(data: bytes, starts: np.ndarray, lengths: np.ndarray) -> dict[int, np.ndarray]:
    """Indices of the points that each image sees, from the tracks of ``points3D.bin``."""
    points = np.repeat(np.arange(starts.size), lengths)
    position = np.arange(points.size) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    images = _records_at(data, starts[points] + 8 * position, np.dtype("<i4"))
    order = np.argsort(images, kind="stable")
    image_ids, begins = np.unique(images[order], return_index=True)
    return dict(zip(image_ids.tolist(), np.split(points[order], begins[1:]), strict=True))


def _parsed_cam_to_frame(
    scene_dir: Path,
    name: str,
    qvec: np.ndarray,
    tvec: np.ndarray,
    cam: _ParsedCamera,
    *,
    image_id: int = 0,
    camera_idx: int = 0,
) -> Frame:
    camera = ColmapCamera.from_colmap(
        qvec,
        tvec,
        cam.fx,
        cam.fy,
        cam.cx,
        cam.cy,
        cam.width,
        cam.height,
        camera_model=cam.camera_model,
        colmap_model=cam.colmap_model,
        radial_coeffs=cam.radial_coeffs,
        tangential_coeffs=cam.tangential_coeffs,
        camera_id=cam.camera_id,
    )
    return Frame(
        image_path=scene_dir / "images" / name,
        camera=camera,
        image_id=image_id,
        camera_idx=camera_idx,
    )


def _undistort_frames(frames: list[Frame]) -> list[Frame]:
    """Replace distorted cameras by pinhole cameras whose images are remapped on loading.

    The frames of a camera share its remap tables, which take 8 bytes per pixel.
    """
    tables: dict[tuple[int, int, int], tuple] = {}
    out = []
    for frame in frames:
        cam = frame.camera
        if not _has_distortion(cam):
            out.append(frame)
            continue
        key = (cam.camera_id, cam.width, cam.height)
        if key not in tables:
            K = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]])
            tables[key] = compute_undistort_maps(
                K,
                cam.width,
                cam.height,
                cam.camera_model,
                cam.radial_coeffs,
                cam.tangential_coeffs,
            )
        mapx, mapy, K_u, roi, mask = tables[key]
        pinhole = cam.replace(
            fx=float(K_u[0, 0]),
            fy=float(K_u[1, 1]),
            cx=float(K_u[0, 2]),
            cy=float(K_u[1, 2]),
            width=int(roi[2]),
            height=int(roi[3]),
            camera_model="pinhole",
            radial_coeffs=None,
            tangential_coeffs=None,
        )
        out.append(replace(frame, camera=pinhole, mask=mask, undistort_maps=(mapx, mapy, roi)))
    return out


def load_colmap_text(
    scene_dir: str | Path,
    downsample: int = 1,
    *,
    undistort: bool = False,
) -> list[Frame]:
    """Load COLMAP text cameras/images across pinhole, radial, OpenCV, and fisheye models."""
    if downsample < 1:
        raise ValueError("downsample must be at least 1")
    scene_dir = Path(scene_dir)
    sparse = _sparse_dir(scene_dir)
    cameras = _read_cameras_text(sparse / "cameras.txt", downsample=float(downsample))
    cam_id_to_idx = {cid: idx for idx, cid in enumerate(sorted(cameras))}
    images = _read_images_text(sparse / "images.txt")
    frames = [
        _parsed_cam_to_frame(
            scene_dir,
            name,
            qvec,
            tvec,
            cameras[cam_id],
            camera_idx=cam_id_to_idx[cam_id],
        )
        for _, name, qvec, tvec, cam_id, _ in images
    ]
    if undistort:
        frames = _undistort_frames(frames)
    frames = sorted(frames, key=lambda frame: frame.image_path.name)
    return [replace(f, image_id=idx) for idx, f in enumerate(frames)]


def load_colmap_binary(
    scene_dir: str | Path,
    downsample: int = 1,
    *,
    undistort: bool = False,
) -> list[Frame]:
    """Load COLMAP binary cameras and registered images across all supported models."""
    if downsample < 1:
        raise ValueError("downsample must be at least 1")
    scene_dir = Path(scene_dir)
    sparse = _sparse_dir(scene_dir)
    cameras = _read_cameras_binary(sparse / "cameras.bin", downsample=float(downsample))
    cam_id_to_idx = {cid: idx for idx, cid in enumerate(sorted(cameras))}
    images = _read_images_binary(sparse / "images.bin")
    frames = [
        _parsed_cam_to_frame(
            scene_dir,
            name,
            qvec,
            tvec,
            cameras[cam_id],
            camera_idx=cam_id_to_idx[cam_id],
        )
        for _, name, qvec, tvec, cam_id, _ in images
    ]
    if undistort:
        frames = _undistort_frames(frames)
    frames = sorted(frames, key=lambda frame: frame.image_path.name)
    return [replace(f, image_id=idx) for idx, f in enumerate(frames)]


def load_colmap(
    scene_dir: str | Path,
    downsample: int = 1,
    *,
    undistort: bool = False,
) -> list[Frame]:
    """Load the frames of a COLMAP reconstruction from its binary or text model.

    The model is read from ``sparse/0`` under ``scene_dir``, or from ``sparse`` if ``sparse/0``
    does not exist. The binary model is used when both ``cameras.bin`` and ``images.bin`` exist,
    and the text model otherwise; see :func:`load_colmap_binary` and :func:`load_colmap_text`.

    Args:
        scene_dir: Scene directory with the ``images`` folder and the sparse model.
        downsample: Factor, at least 1, by which image sizes and intrinsics are divided. The
            images are resized to the reduced size when they are loaded.
        undistort: If ``True``, each camera with distortion is replaced by a pinhole camera and
            its frames undistort their images when they are loaded. If ``False``, the
            distortion coefficients are kept in the cameras.

    Returns:
        One :class:`~splatax.data.Frame` per registered image, sorted by image file name, with
        ``image_id`` set to the position in this list.
    """
    sparse = _sparse_dir(Path(scene_dir))
    if (sparse / "cameras.bin").exists() and (sparse / "images.bin").exists():
        return load_colmap_binary(scene_dir, downsample, undistort=undistort)
    return load_colmap_text(scene_dir, downsample, undistort=undistort)


def _resize_training_frame(
    frame: Frame, resolution: int, size: tuple[int, int] | None = None
) -> Frame:
    """Apply the CLI resolution convention to intrinsics and depth samples, but not to the mask."""
    camera = frame.camera
    width, height = size or (camera.width, camera.height)
    if resolution in (1, 2, 4, 8):
        width, height = round(width / resolution), round(height / resolution)
    else:
        scale = (width / 1600 if width > 1600 else 1) if resolution == -1 else width / resolution
        width, height = int(width / scale), int(height / scale)
    width, height = max(1, width), max(1, height)
    sx, sy = width / camera.width, height / camera.height
    camera = camera.replace(
        width=width,
        height=height,
        fx=camera.fx * sx,
        fy=camera.fy * sy,
        cx=camera.cx * sx,
        cy=camera.cy * sy,
    )
    depth_points = frame.depth_points
    if depth_points is not None:
        depth_points = depth_points * np.asarray([sx, sy], dtype=depth_points.dtype)
    return replace(
        frame,
        camera=camera,
        depth_points=depth_points,
        resample=Image.Resampling.BICUBIC,
    )


def _resize_training_frames(frames: list[Frame], resolution: int) -> list[Frame]:
    """Apply the CLI resolution convention to frames. Those of a camera still share their mask."""
    masks: dict[tuple[int, int, int], np.ndarray] = {}
    out = []
    for frame in frames:
        resized = _resize_training_frame(frame, resolution)
        size = (resized.camera.width, resized.camera.height)
        if frame.mask is not None and frame.mask.shape != size[::-1]:
            key = (id(frame.mask), *size)
            if key not in masks:
                # Keep the pixels to which no masked one contributes when Frame.load_rgb resizes
                # the image with the same filter.
                weights = Image.fromarray(frame.mask.astype(np.float32)).resize(
                    size, Image.Resampling.BICUBIC
                )
                masks[key] = np.abs(np.asarray(weights) - 1.0) < 0.01
            resized = replace(resized, mask=masks[key])
        out.append(resized)
    return out


def load_colmap_images(
    scene_dir: str | Path,
    images: str = "images",
    *,
    resolution: int = 1,
    undistort: bool = False,
) -> list[Frame]:
    """Use image dimensions and the native training resolution convention."""
    if resolution != -1 and resolution <= 0:
        raise ValueError("resolution must be -1 or positive")
    scene_dir = Path(scene_dir)
    frames = []
    for frame in load_colmap(scene_dir):
        path = scene_dir / images / frame.image_path.relative_to(scene_dir / "images")
        with Image.open(path) as image:
            frames.append(_resize_training_frame(replace(frame, image_path=path), 1, image.size))
    if undistort:  # at the size of the files, which may differ from that of the reconstruction
        frames = _undistort_frames(frames)
    return _resize_training_frames(frames, resolution)


def load_colmap_points(scene_dir: str | Path) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Load the sparse point cloud of a COLMAP reconstruction.

    Reads ``points3D.bin``, or ``points3D.txt`` if the binary file does not exist, from the same
    sparse model directory as :func:`load_colmap`.

    Returns:
        Tuple ``(points, colors)`` of ``(N, 3)`` ``float32`` positions in the COLMAP world frame
        and ``(N, 3)`` ``float32`` RGB colors in ``[0, 1]``. Both are empty when neither file
        exists.
    """
    scene_dir = Path(scene_dir)
    sparse = _sparse_dir(scene_dir)
    points = _read_points3d(sparse)
    return jnp.asarray(points.xyz), jnp.asarray(points.rgb.astype(np.float32) / 255.0)


def _resize_image_folder_png(src_dir: Path, dst_dir: Path, factor: int) -> Path:
    """Downscale RGB images from ``src_dir`` into lossless PNGs in ``dst_dir`` (matching gsplat).

    ``dst_dir`` appears only once all images are written, so that an interrupted conversion is not
    taken for a complete one.
    """
    tmp_dir = dst_dir.with_name(f"{dst_dir.name}.{os.getpid()}.tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        for src_path in sorted(p for p in src_dir.rglob("*") if p.is_file()):
            rel = src_path.relative_to(src_dir)
            dst_path = (tmp_dir / rel).with_suffix(".png")
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src_path) as img:
                rgb = img.convert("RGB")
                new_size = (
                    max(1, round(rgb.width / factor)),
                    max(1, round(rgb.height / factor)),
                )
                rgb.resize(new_size, Image.Resampling.BICUBIC).save(dst_path)
        try:
            tmp_dir.rename(dst_dir)
        except OSError:
            if not dst_dir.is_dir():  # otherwise another process has converted the images
                raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return dst_dir


class ColmapParser:
    """Full COLMAP parser matching ``gsplat/examples/datasets/colmap.py:Parser``.

    Features:

    - Binary (``.bin``) and text (``.txt``) COLMAP reconstructions with zero ``pycolmap``/OpenCV deps.
    - All standard camera models: ``SIMPLE_PINHOLE``, ``PINHOLE``, ``SIMPLE_RADIAL``,
      ``RADIAL``, ``OPENCV``, ``OPENCV_FISHEYE``, ``FULL_OPENCV``.
    - Optional undistortion (``undistort=True`` for classic 3DGS/2DGS) or native
      distortion coefficient retention (``undistort=False`` for 3DGUT).
    - Optional world-space normalization (camera similarity + PCA + Z-up orientation).
    - Sparse 3D point cloud + per-image visible 3D point index mapping for depth supervision.
    """

    def __init__(
        self,
        data_dir: str | Path,
        factor: int = 1,
        normalize: bool = False,
        test_every: int = 8,
        undistort: bool = True,
        images_dir: str | None = None,
        prefer_png: bool = True,
    ) -> None:
        if factor < 1:
            raise ValueError(f"factor must be >= 1, got {factor}")
        if test_every < 1:
            raise ValueError(f"test_every must be >= 1, got {test_every}")

        self.data_dir = Path(data_dir)
        self.factor = int(factor)
        self.normalize = bool(normalize)
        self.test_every = int(test_every)
        self.undistort = bool(undistort)

        sparse = _sparse_dir(self.data_dir)
        if not sparse.exists():
            raise FileNotFoundError(f"COLMAP sparse directory not found: {sparse}")

        if (sparse / "cameras.bin").exists() and (sparse / "images.bin").exists():
            cameras = _read_cameras_binary(sparse / "cameras.bin", downsample=float(factor))
            raw_images = _read_images_binary(sparse / "images.bin")
        else:
            cameras = _read_cameras_text(sparse / "cameras.txt", downsample=float(factor))
            raw_images = _read_images_text(sparse / "images.txt")

        if not raw_images:
            raise ValueError("No registered images found in COLMAP reconstruction.")

        # Sort by image name for reproducible train/val splits matching Nerfstudio/gsplat.
        raw_images.sort(key=lambda item: item[1])

        image_ids_colmap: list[int] = []
        image_names: list[str] = []
        camera_ids: list[int] = []
        w2c_list: list[np.ndarray] = []
        self._seen_point_ids: list[np.ndarray] = []
        for img_id, name, qvec, tvec, cam_id, p3d_ids in raw_images:
            if cam_id not in cameras:
                raise KeyError(f"Image {name!r} references missing camera_id={cam_id}")
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = _qvec_to_rotmat(qvec).astype(np.float64)
            w2c[:3, 3] = tvec.astype(np.float64)
            w2c_list.append(w2c)
            image_ids_colmap.append(img_id)
            image_names.append(name)
            camera_ids.append(cam_id)
            self._seen_point_ids.append(p3d_ids)

        w2c_mats = np.stack(w2c_list, axis=0)
        camtoworlds = np.linalg.inv(w2c_mats)

        # Resolve image folder (matches gsplat: prefer lossless `images_{factor}_png` when
        # `images_{factor}` contains JPEG downscales, falling back to `images_{factor}` / `images`).
        if images_dir is not None:
            img_root = self.data_dir / images_dir
        elif factor > 1:
            png_dir = self.data_dir / f"images_{factor}_png"
            fac_dir = self.data_dir / f"images_{factor}"
            orig_dir = self.data_dir / "images"
            if prefer_png and png_dir.exists() and any(png_dir.iterdir()):
                img_root = png_dir
            elif fac_dir.exists():
                fac_files = sorted(p for p in fac_dir.rglob("*") if p.is_file())
                if (
                    prefer_png
                    and fac_files
                    and fac_files[0].suffix.lower() in {".jpg", ".jpeg"}
                    and orig_dir.exists()
                ):
                    img_root = _resize_image_folder_png(orig_dir, png_dir, factor)
                else:
                    img_root = fac_dir
            else:
                img_root = orig_dir
        else:
            img_root = self.data_dir / "images"
        if not img_root.exists():
            raise FileNotFoundError(f"COLMAP image directory not found: {img_root}")

        # Downsampled folders often have another suffix, for example .png instead of .JPG.
        suffixes = Image.registered_extensions()
        files = {
            p.relative_to(img_root).with_suffix(""): p
            for p in sorted(img_root.rglob("*"))
            if p.suffix.lower() in suffixes
        }
        image_paths: list[Path] = []
        for name in image_names:
            path = img_root / name
            if not path.exists():
                stem = Path(name).with_suffix("")
                if stem not in files:
                    raise FileNotFoundError(f"no image {name!r} of the COLMAP model in {img_root}")
                path = files[stem]
            image_paths.append(path)

        # Build per-camera intrinsic / distortion / undistortion tables.
        Ks_dict: dict[int, np.ndarray] = {}
        imsize_dict: dict[int, tuple[int, int]] = {}
        camtype_dict: dict[int, Literal["pinhole", "fisheye"]] = {}
        colmap_model_dict: dict[int, str] = {}
        radial_coeffs_dict: dict[int, np.ndarray | None] = {}
        tangential_coeffs_dict: dict[int, np.ndarray | None] = {}
        mask_dict: dict[int, np.ndarray | None] = {}
        undistort_maps_dict: dict[
            int, tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None
        ] = {}

        # Match actual on-disk image dimensions if they differ from `width/factor`: pre-downsampled
        # images, or a reconstruction of resized images (2x in Tanks and Temples).
        with Image.open(image_paths[0]) as probe:
            actual_w, actual_h = probe.size
        if img_root == self.data_dir / "images":
            actual_w, actual_h = max(1, round(actual_w / factor)), max(1, round(actual_h / factor))
        ref_cam = cameras[camera_ids[0]]
        s_w = actual_w / ref_cam.width
        s_h = actual_h / ref_cam.height

        for cid, cam in cameras.items():
            w = max(1, round(cam.width * s_w))
            h = max(1, round(cam.height * s_h))
            K = cam.K.copy()
            K[0, :] *= w / cam.width
            K[1, :] *= h / cam.height
            colmap_model_dict[cid] = cam.colmap_model
            if self.undistort and _has_distortion(cam):
                mapx, mapy, K_u, roi, mask = compute_undistort_maps(
                    K, w, h, cam.camera_model, cam.radial_coeffs, cam.tangential_coeffs
                )
                Ks_dict[cid] = K_u
                imsize_dict[cid] = (int(roi[2]), int(roi[3]))
                camtype_dict[cid] = "pinhole"
                radial_coeffs_dict[cid] = None
                tangential_coeffs_dict[cid] = None
                mask_dict[cid] = mask
                undistort_maps_dict[cid] = (mapx, mapy, roi)
            else:
                Ks_dict[cid] = K
                imsize_dict[cid] = (w, h)
                camtype_dict[cid] = cam.camera_model
                radial_coeffs_dict[cid] = cam.radial_coeffs
                tangential_coeffs_dict[cid] = cam.tangential_coeffs
                mask_dict[cid] = None
                undistort_maps_dict[cid] = None

        self._points3d = _read_points3d(sparse)
        points = self._points3d.xyz

        # World-space normalization (matches gsplat/examples/datasets/colmap.py).
        if self.normalize:
            T1 = similarity_from_cameras(camtoworlds)
            camtoworlds = transform_cameras(T1, camtoworlds)
            transform = T1
            if points.shape[0] >= 3:
                pts64 = transform_points(T1, points.astype(np.float64))
                T2 = align_principal_axes(pts64)
                camtoworlds = transform_cameras(T2, camtoworlds)
                pts64 = transform_points(T2, pts64)
                transform = T2 @ transform
                if np.median(pts64[:, 2]) > np.mean(pts64[:, 2]):
                    T3 = np.diag([1.0, -1.0, -1.0, 1.0])
                    camtoworlds = transform_cameras(T3, camtoworlds)
                    pts64 = transform_points(T3, pts64)
                    transform = T3 @ transform
                points = pts64.astype(np.float32)
            elif points.shape[0] > 0:
                points = transform_points(T1, points.astype(np.float64)).astype(np.float32)
        else:
            transform = np.eye(4, dtype=np.float64)

        camtoworlds_f32 = camtoworlds.astype(np.float32)
        worldtocams_f32 = np.linalg.inv(camtoworlds).astype(np.float32)

        unique_cids = sorted(set(camera_ids))
        camera_id_to_idx = {cid: idx for idx, cid in enumerate(unique_cids)}
        camera_indices = [camera_id_to_idx[cid] for cid in camera_ids]

        cam_locs = camtoworlds[:, :3, 3]
        scene_center = np.mean(cam_locs, axis=0)
        dists = np.linalg.norm(cam_locs - scene_center, axis=1)
        scene_scale = max(float(np.max(dists)), 1e-6) if len(dists) > 1 else 1.0

        self.image_names = image_names
        self._image_ids_colmap = image_ids_colmap
        self.image_paths = image_paths
        self.camtoworlds = camtoworlds_f32
        self.worldtocams = worldtocams_f32
        self.camera_ids = camera_ids
        self.camera_id_to_idx = camera_id_to_idx
        self.camera_indices = camera_indices
        self.num_cameras = len(unique_cids)
        self.Ks_dict = Ks_dict
        self.imsize_dict = imsize_dict
        self.camtype_dict = camtype_dict
        self.colmap_model_dict = colmap_model_dict
        self.radial_coeffs_dict = radial_coeffs_dict
        self.tangential_coeffs_dict = tangential_coeffs_dict
        self.mask_dict = mask_dict
        self.undistort_maps_dict = undistort_maps_dict
        self.points = points
        self.points_rgb = self._points3d.rgb
        self.points_err = self._points3d.errors
        self.transform = transform
        self.scene_scale = scene_scale

    @functools.cached_property
    def point_indices(self) -> dict[str, np.ndarray]:
        """Indices of the points that each image sees, by the name of the image."""
        tracks = self._points3d.tracks()
        index_of: dict[int, int] = {}
        found = {}
        for image_id, name, point_ids in zip(
            self._image_ids_colmap, self.image_names, self._seen_point_ids, strict=True
        ):
            if image_id not in tracks:  # Without tracks, the images still list their points.
                index_of = index_of or {x: i for i, x in enumerate(self._points3d.ids.tolist())}
                known = [index_of[x] for x in point_ids.tolist() if x in index_of]
                tracks[image_id] = np.array(known, dtype=np.int32)
            found[name] = tracks[image_id].astype(np.int32)
        return found

    def project_sparse_depths(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Project visible 3D SfM points into image ``index`` -> ``(points_2d [M,2], depths [M])``."""
        name = self.image_names[index]
        pt_idxs = self.point_indices.get(name)
        if pt_idxs is None or len(pt_idxs) == 0 or self.points.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        cid = self.camera_ids[index]
        K = self.Ks_dict[cid].astype(np.float64)
        w, h = self.imsize_dict[cid]
        w2c = self.worldtocams[index].astype(np.float64)
        pts_w = self.points[pt_idxs].astype(np.float64)
        pts_c = (w2c[:3, :3] @ pts_w.T + w2c[:3, 3:4]).T
        depths = pts_c[:, 2]
        valid_z = depths > 1e-6
        pts_c = pts_c[valid_z]
        depths = depths[valid_z]
        if len(depths) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        x, y = pts_c[:, :2].T / depths
        radial = self.radial_coeffs_dict[cid]
        tangential = self.tangential_coeffs_dict[cid]
        if self.camtype_dict[cid] == "fisheye" or radial is not None or tangential is not None:
            x, y = _distort_normalized(x, y, self.camtype_dict[cid], radial, tangential)
        uv = np.stack([K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]], axis=-1)
        in_bounds = (
            (uv[:, 0] >= 0.0) & (uv[:, 0] < float(w)) & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(h))
        )
        return uv[in_bounds].astype(np.float32), depths[in_bounds].astype(np.float32)


class _ColmapGrainDataSource:
    """Picklable Grain ``RandomAccessDataSource`` for :class:`ColmapDataset`."""

    def __init__(
        self,
        frames: list[Frame],
        camtoworlds: list[np.ndarray],
        *,
        load_depths: bool = False,
        include_metadata: bool = True,
        cached_images: list[np.ndarray | Array] | None = None,
    ) -> None:
        self._frames = frames
        self._camtoworlds = camtoworlds
        self._load_depths = bool(load_depths)
        self._include_metadata = bool(include_metadata)
        self._cached_images = cached_images

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, record_key: int) -> Any:
        i = int(record_key)
        frame = self._frames[i]
        img_u8 = self._cached_images[i] if self._cached_images is not None else frame.load_rgb()
        if not self._include_metadata:
            return (i, img_u8)
        sample: dict[str, Any] = {
            "image": img_u8,
            "image_id": i,
            "K": frame.camera.K,
            "camtoworld": self._camtoworlds[i],
            "viewmat": frame.camera.viewmat,
            "camera_idx": int(frame.camera_idx),
            "camera_model": frame.camera.camera_model,
        }
        if frame.camera.radial_coeffs is not None:
            sample["radial_coeffs"] = frame.camera.radial_coeffs
        if frame.camera.tangential_coeffs is not None:
            sample["tangential_coeffs"] = frame.camera.tangential_coeffs
        if frame.mask is not None:
            sample["mask"] = frame.mask
        if self._load_depths:
            sample["points"] = frame.depth_points
            sample["depths"] = frame.depth_values
        return sample


class ColmapDataset:
    """Train/val/all view over :class:`ColmapParser` with optional sparse depth points."""

    def __init__(
        self,
        parser: ColmapParser,
        split: Literal["train", "val", "all"] = "train",
        *,
        load_depths: bool = False,
        normalize_image: bool = True,
    ) -> None:
        self.parser = parser
        self.split = split
        self.load_depths = bool(load_depths)
        self.normalize_image = bool(normalize_image)
        self.images: list[np.ndarray | Array] | None = None
        self._images_pinned: bool = False
        n = len(parser.image_names)
        all_idx = np.arange(n, dtype=np.int32)
        if split == "all":
            self.indices = all_idx
        elif split == "train":
            self.indices = all_idx[all_idx % parser.test_every != 0]
        elif split == "val":
            self.indices = all_idx[all_idx % parser.test_every == 0]
        else:
            raise ValueError(f"Unknown split {split!r}; expected 'train', 'val', or 'all'")

    def __len__(self) -> int:
        return len(self.indices)

    def estimate_cache_bytes(self) -> int:
        """Estimate Host RAM bytes needed to cache all decoded ``uint8`` images in this split."""
        total = 0
        for idx in self.indices:
            cid = self.parser.camera_ids[int(idx)]
            w, h = self.parser.imsize_dict[cid]
            total += int(w) * int(h) * 3
        return total

    def preload_images(
        self,
        num_workers: int = 4,
        *,
        pin_memory: bool = False,
        device: jax.Device | None = None,
    ) -> None:
        """Decode and undistort every image in this split once into compact ``uint8`` Host RAM.

        Matches ``gsplat``'s ``Dataset.preload_images(num_workers=4)``. When
        ``pin_memory=True`` on CUDA GPUs, stores the decoded ``uint8`` buffers in
        ``pinned_host`` memory (zero GPU VRAM, ~4-5x faster PCIe DMA).
        """
        if self.images is not None:
            if pin_memory and not self._images_pinned:
                pin_s, _ = pinned_host_sharding(device)
                if pin_s is not None:
                    self.images = [jax.device_put(np.asarray(arr), pin_s) for arr in self.images]
                    self._images_pinned = True
            return

        frames = self.to_frames(load_depths=False)
        workers = max(int(num_workers), 1)
        if workers > 1 and len(frames) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(frames))) as pool:
                decoded: list[np.ndarray] = list(pool.map(Frame.load_rgb, frames))
        else:
            decoded = [f.load_rgb() for f in frames]

        if pin_memory:
            pin_s, _ = pinned_host_sharding(device)
            if pin_s is not None:
                self.images = [jax.device_put(arr, pin_s) for arr in decoded]
                self._images_pinned = True
                return
        self.images = decoded
        self._images_pinned = False

    def _build_frame(self, item: int, include_depths: bool) -> Frame:
        idx = int(self.indices[item])
        cid = self.parser.camera_ids[idx]
        K = self.parser.Ks_dict[cid]
        w, h = self.parser.imsize_dict[cid]
        cam = ColmapCamera(
            world_to_camera=self.parser.worldtocams[idx],
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            width=int(w),
            height=int(h),
            camera_model=self.parser.camtype_dict[cid],
            colmap_model=self.parser.colmap_model_dict[cid],
            radial_coeffs=self.parser.radial_coeffs_dict[cid],
            tangential_coeffs=self.parser.tangential_coeffs_dict[cid],
            camera_id=int(cid),
        )
        d_pts, d_vals = (None, None)
        if include_depths:
            d_pts, d_vals = self.parser.project_sparse_depths(idx)
        return Frame(
            image_path=self.parser.image_paths[idx],
            camera=cam,
            resample=Image.Resampling.BICUBIC,
            image_id=int(item),
            camera_idx=int(self.parser.camera_indices[idx]),
            mask=self.parser.mask_dict[cid],
            undistort_maps=self.parser.undistort_maps_dict[cid],
            depth_points=d_pts,
            depth_values=d_vals,
        )

    def to_frames(self, *, load_depths: bool | None = None) -> list[Frame]:
        """The images as :class:`Frame` objects, for :func:`splatax.train.train_and_evaluate`."""
        inc_d = self.load_depths if load_depths is None else bool(load_depths)
        return [self._build_frame(i, include_depths=inc_d) for i in range(len(self))]

    def __getitem__(self, item: int) -> dict[str, Any]:
        frame = self._build_frame(item, include_depths=self.load_depths)
        if self.images is not None:
            img_raw = self.images[item]
            if self.normalize_image:
                img: np.ndarray | Array = np.asarray(img_raw, dtype=np.float32) * np.float32(
                    1.0 / 255.0
                )
            else:
                img = img_raw
        else:
            img_u8 = frame.load_rgb()
            img = (img_u8.astype(np.float32) / 255.0) if self.normalize_image else img_u8
        idx = int(self.indices[item])
        out: dict[str, Any] = {
            "image": img,
            "K": frame.camera.K,
            "camtoworld": self.parser.camtoworlds[idx],
            "viewmat": frame.camera.viewmat,
            "image_id": int(item),
            "camera_idx": int(frame.camera_idx),
            "camera_model": frame.camera.camera_model,
        }
        if frame.camera.radial_coeffs is not None:
            out["radial_coeffs"] = frame.camera.radial_coeffs
        if frame.camera.tangential_coeffs is not None:
            out["tangential_coeffs"] = frame.camera.tangential_coeffs
        if frame.mask is not None:
            out["mask"] = frame.mask
        if self.load_depths:
            assert frame.depth_points is not None and frame.depth_values is not None
            out["points"] = frame.depth_points
            out["depths"] = frame.depth_values
        return out

    def to_grain_dataloader(
        self,
        *,
        shuffle: bool = False,
        seed: int = 42,
        steps: int | None = None,
        start_step: int = 0,
        cache_images: bool | Literal["auto"] = False,
        pin_memory: bool = True,
        worker_count: int = DEFAULT_NUM_WORKERS,
        worker_buffer_size: int = 4,
        num_threads: int = 4,
        prefetch_buffer_size: int = 12,
        shard_options: grain.sharding.ShardOptions | None = None,
        include_metadata: bool = True,
    ) -> grain.DataLoader:
        """Build a Grain ``IndexSampler + DataLoader`` over this COLMAP split.

        - With ``cache_images=False`` (default): streams from disk across ``worker_count``
          (default ``4``) multiprocessing workers with bounded shared-memory prefetch, bypassing
          the Python GIL while keeping Host RAM and GPU VRAM free of cached images.
        - With ``cache_images=True`` (or ``"auto"`` under the byte budget, or after calling
          :meth:`preload_images`): runs in-process (``worker_count=0``) over compact ``uint8``
          Host RAM / ``pinned_host`` buffers with zero IPC copying.
        - Pass ``include_metadata=False`` to yield lightweight ``(item_idx, rgb_u8)`` tuples
          when cameras are pre-uploaded to the accelerator.
        """
        n = len(self)
        if n == 0:
            raise ValueError("Cannot create Grain DataLoader from an empty ColmapDataset split")
        sampler, total_items, eff_shard = build_index_sampler(
            n,
            steps=steps,
            start_step=start_step,
            shuffle=shuffle,
            seed=seed,
            shard_options=shard_options,
        )
        frames = self.to_frames(load_depths=self.load_depths and include_metadata)
        camtoworlds = [self.parser.camtoworlds[int(idx)] for idx in self.indices]
        use_cache = (self.images is not None) or resolve_cache_images(
            cache_images, self.estimate_cache_bytes()
        )
        read_opts = grain.ReadOptions(
            num_threads=max(int(num_threads), 1),
            prefetch_buffer_size=max(int(prefetch_buffer_size), 1),
        )
        if use_cache:
            self.preload_images(
                num_workers=max(int(worker_count), int(num_threads), 1),
                pin_memory=pin_memory,
            )
            source = _ColmapGrainDataSource(
                frames,
                camtoworlds,
                load_depths=self.load_depths,
                include_metadata=include_metadata,
                cached_images=self.images,
            )
            return grain.DataLoader(
                data_source=source,
                sampler=sampler,
                worker_count=0,
                shard_options=eff_shard,
                read_options=read_opts,
            )

        eff_workers = min(max(int(worker_count), 0), total_items)
        source = _ColmapGrainDataSource(
            frames,
            camtoworlds,
            load_depths=self.load_depths,
            include_metadata=include_metadata,
            cached_images=None,
        )
        return grain.DataLoader(
            data_source=source,
            sampler=sampler,
            worker_count=eff_workers,
            worker_buffer_size=max(int(worker_buffer_size), 1),
            shard_options=eff_shard,
            read_options=read_opts,
        )

    def to_grain_dataset(
        self,
        *,
        shuffle: bool = False,
        seed: int = 42,
        steps: int | None = None,
        start_step: int = 0,
        cache_images: bool | Literal["auto"] = False,
        pin_memory: bool = True,
        worker_count: int = DEFAULT_NUM_WORKERS,
        worker_buffer_size: int = 4,
        num_threads: int = 4,
        prefetch_buffer_size: int = 12,
        shard_options: grain.sharding.ShardOptions | None = None,
        include_metadata: bool = True,
    ) -> grain.DataLoader:
        """Alias for :meth:`to_grain_dataloader` (consistent with ``NCoreDataset``)."""
        return self.to_grain_dataloader(
            shuffle=shuffle,
            seed=seed,
            steps=steps,
            start_step=start_step,
            cache_images=cache_images,
            pin_memory=pin_memory,
            worker_count=worker_count,
            worker_buffer_size=worker_buffer_size,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
            shard_options=shard_options,
            include_metadata=include_metadata,
        )


__all__ = [
    "ColmapDataset",
    "ColmapParser",
    "compute_undistort_maps",
    "load_colmap",
    "load_colmap_binary",
    "load_colmap_images",
    "load_colmap_points",
    "load_colmap_text",
    "remap_image_bilinear",
]
