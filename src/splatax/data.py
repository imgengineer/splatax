"""Dataset utilities and COLMAP camera containers for splatax."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from pathlib import Path

import grain
import jax.numpy as jnp
import numpy as np
from jax import Array
from PIL import Image
from scipy.ndimage import map_coordinates


def _qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert a COLMAP wxyz quaternion to a 3x3 rotation matrix."""
    q = np.asarray(qvec, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def remap_image_bilinear(
    image: np.ndarray,
    mapx: np.ndarray,
    mapy: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Bilinearly remap an ``(H, W, C)`` image with ``(mapx, mapy)`` and optional ROI crop."""
    img_f = image.astype(np.float32, copy=False)
    coords = np.stack([mapy, mapx], axis=0)
    if img_f.ndim == 2:
        remapped = map_coordinates(img_f, coords, order=1, mode="constant", cval=0.0)
    else:
        channels = [
            map_coordinates(img_f[..., c], coords, order=1, mode="constant", cval=0.0)
            for c in range(img_f.shape[-1])
        ]
        remapped = np.stack(channels, axis=-1)
    if roi is not None:
        x, y, w, h = roi
        remapped = remapped[y : y + h, x : x + w]
    if image.dtype == np.uint8:
        return np.clip(np.rint(remapped), 0.0, 255.0).astype(np.uint8)
    return remapped.astype(image.dtype, copy=False)


@dataclass(frozen=True)
class ColmapCamera:
    """Camera container directly compatible with ``splatax.rasterization``.

    Attributes:
        world_to_camera: ``(4, 4)`` float32 world-to-camera matrix (``viewmat``).
        fx, fy, cx, cy: Intrinsic focal lengths and principal point in pixels.
        width, height: Image dimensions in pixels.
        camera_model: ``"pinhole"``, ``"fisheye"``, or ``"ortho"``.
        colmap_model: Original COLMAP model string (e.g. ``"PINHOLE"``, ``"OPENCV"``).
        radial_coeffs: Optional radial distortion coefficients for 3DGUT rendering.
        tangential_coeffs: Optional tangential distortion coefficients ``(p1, p2)``.
        camera_id: Optional COLMAP camera identifier.
    """

    world_to_camera: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    camera_model: str = "pinhole"
    colmap_model: str = "PINHOLE"
    radial_coeffs: np.ndarray | None = None
    tangential_coeffs: np.ndarray | None = None
    camera_id: int = 0

    @classmethod
    def from_colmap(
        cls,
        qvec,
        tvec,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int,
        height: int,
        *,
        camera_model: str = "pinhole",
        colmap_model: str = "PINHOLE",
        radial_coeffs: np.ndarray | None = None,
        tangential_coeffs: np.ndarray | None = None,
        camera_id: int = 0,
    ) -> ColmapCamera:
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = _qvec_to_rotmat(np.asarray(qvec, dtype=np.float64))
        w2c[:3, 3] = np.asarray(tvec, dtype=np.float32)
        return cls(
            world_to_camera=w2c,
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            width=int(width),
            height=int(height),
            camera_model=str(camera_model),
            colmap_model=str(colmap_model),
            radial_coeffs=(
                np.asarray(radial_coeffs, dtype=np.float32) if radial_coeffs is not None else None
            ),
            tangential_coeffs=(
                np.asarray(tangential_coeffs, dtype=np.float32)
                if tangential_coeffs is not None
                else None
            ),
            camera_id=int(camera_id),
        )

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @property
    def viewmat(self) -> np.ndarray:
        return self.world_to_camera

    @property
    def camtoworld(self) -> np.ndarray:
        return np.linalg.inv(self.world_to_camera.astype(np.float64)).astype(np.float32)

    @property
    def center(self) -> np.ndarray:
        R = self.world_to_camera[:3, :3]
        t = self.world_to_camera[:3, 3]
        return -(R.T @ t)

    def replace(self, **kwargs) -> ColmapCamera:
        return _dc_replace(self, **kwargs)


Camera = ColmapCamera


@dataclass(frozen=True)
class Frame:
    image_path: Path
    camera: ColmapCamera
    resample: int = Image.Resampling.LANCZOS
    image_id: int = 0
    camera_idx: int = 0
    mask: np.ndarray | None = None
    undistort_maps: tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None = None
    depth_points: np.ndarray | None = None
    depth_values: np.ndarray | None = None

    def load_rgb(self) -> np.ndarray:
        """Decode (and optionally undistort) on the host; Grain workers never touch JAX."""
        with Image.open(self.image_path) as image:
            image = image.convert("RGB")
            if self.undistort_maps is not None:
                mapx, mapy, roi = self.undistort_maps
                map_h, map_w = int(mapx.shape[0]), int(mapx.shape[1])
                if image.size != (map_w, map_h):
                    image = image.resize((map_w, map_h), self.resample)
                arr = remap_image_bilinear(np.asarray(image, dtype=np.uint8), mapx, mapy, roi=roi)
                if (arr.shape[1], arr.shape[0]) != (self.camera.width, self.camera.height):
                    arr = np.asarray(
                        Image.fromarray(arr).resize(
                            (self.camera.width, self.camera.height), self.resample
                        ),
                        dtype=np.uint8,
                    )
                return arr
            if image.size != (self.camera.width, self.camera.height):
                image = image.resize((self.camera.width, self.camera.height), self.resample)
            return np.asarray(image, dtype=np.uint8)

    def load_image(self) -> Array:
        return jnp.asarray(self.load_rgb().astype(np.float32) / 255.0)


def image_dataset(frames: list[Frame], *, steps: int | None = None) -> grain.IterDataset:
    """Ordered uint8 RGB images with bounded, threaded decoding and prefetch."""
    dataset = grain.MapDataset.source(frames)
    if steps is not None:
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        dataset = dataset.repeat().slice(slice(steps))
    return dataset.map(Frame.load_rgb).to_iter_dataset(
        grain.ReadOptions(num_threads=4, prefetch_buffer_size=8)
    )


__all__ = ["Camera", "ColmapCamera", "Frame", "image_dataset", "remap_image_bilinear"]
