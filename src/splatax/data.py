"""Dataset utilities and COLMAP pinhole camera container for splatax."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from pathlib import Path

import grain
import jax.numpy as jnp
import numpy as np
from jax import Array
from PIL import Image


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


@dataclass(frozen=True)
class ColmapCamera:
    """Lightweight pinhole camera directly compatible with ``splatax.rasterization``.

    Attributes:
        world_to_camera: ``(4, 4)`` float32 world-to-camera matrix (``viewmat``).
        fx, fy, cx, cy: Intrinsic focal lengths and principal point in pixels.
        width, height: Image dimensions in pixels.
    """

    world_to_camera: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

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

    def load_rgb(self) -> np.ndarray:
        """Decode on the host; Grain workers never initialize a JAX device."""
        with Image.open(self.image_path) as image:
            image = image.convert("RGB")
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


__all__ = ["Camera", "ColmapCamera", "Frame", "image_dataset"]
