# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Dataset utilities and COLMAP camera containers for splatax."""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import functools
import itertools
import math
import struct
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace as _dc_replace
from pathlib import Path
from typing import Any, Literal

import grain
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from PIL import Image

from .._src.backend import use_pallas
from .._src.cameras import CameraModel, Cameras

#: Byte budget of ``cache_images="auto"`` (4 GiB). Decoded ``uint8`` images are cached in host
#: memory only when their estimated size does not exceed it.
DEFAULT_AUTO_CACHE_MAX_BYTES = 4 * 1024**3  # 4 GiB decoded uint8 Host RAM cap for "auto"
#: Default ``worker_count`` of the Grain data loaders, i.e. the number of worker processes
#: that decode images streamed from disk.
DEFAULT_NUM_WORKERS = 4
_NUM_THREADS = 4  # of each worker

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_SKIP_FAST_CHUNKS = frozenset(
    {b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"tRNS", b"eXIf", b"cICP", b"mDCV", b"cLLI"}
)
_PNG_IMAGE_VERSION = 1
_PNG_FORMAT_RGB = 2


class _LibPngImage(ctypes.Structure):
    _fields_ = [
        ("opaque", ctypes.c_void_p),
        ("version", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("format", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("colormap_entries", ctypes.c_uint32),
        ("warning_or_error", ctypes.c_uint32),
        ("message", ctypes.c_char * 64),
    ]


@functools.lru_cache(maxsize=1)
def _get_libpng16() -> ctypes.CDLL | None:
    """Load system ``libpng16`` simplified-API entry points, or ``None`` if unavailable."""
    lib_name = ctypes.util.find_library("png16") or ctypes.util.find_library("png")
    if not lib_name:
        return None
    try:
        lib = ctypes.CDLL(lib_name)
        begin = lib.png_image_begin_read_from_memory
        finish = lib.png_image_finish_read
        free = lib.png_image_free
    except (OSError, AttributeError):
        return None
    ptr = ctypes.POINTER(_LibPngImage)
    begin.argtypes = [ptr, ctypes.c_void_p, ctypes.c_size_t]
    begin.restype = ctypes.c_int
    finish.argtypes = [ptr, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    finish.restype = ctypes.c_int
    free.argtypes = [ptr]
    free.restype = None
    return lib


def _is_plain_rgb8_png(raw: bytes) -> bool:
    """Return True iff ``raw`` starts as an un-interlaced 8-bit RGB PNG with no color chunks."""
    n = len(raw)
    if n < 33 or raw[:8] != _PNG_SIGNATURE:
        return False
    ihdr_len, ihdr_type = struct.unpack_from(">I4s", raw, 8)
    if ihdr_len != 13 or ihdr_type != b"IHDR":
        return False
    width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack_from(
        ">IIBBBBB", raw, 16
    )
    if (
        width == 0
        or height == 0
        or width > 0x7FFFFFFF // 3
        or bit_depth != 8
        or color_type != 2
        or comp != 0
        or filt != 0
        or interlace != 0
    ):
        return False
    pos = 33
    while pos + 8 <= n:
        chunk_len, chunk_type = struct.unpack_from(">I4s", raw, pos)
        if chunk_type == b"IDAT":
            return True
        if chunk_type in _PNG_SKIP_FAST_CHUNKS or chunk_type == b"IEND":
            return False
        pos += 12 + chunk_len
    return False


def _decode_png_rgb_fast(path: Path) -> np.ndarray | None:
    """Zero-copy SIMD decode for plain 8-bit RGB PNGs via system ``libpng16`` (releases GIL)."""
    lib = _get_libpng16()
    if lib is None:
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not _is_plain_rgb8_png(raw):
        return None
    img = _LibPngImage(version=_PNG_IMAGE_VERSION)
    if not lib.png_image_begin_read_from_memory(ctypes.byref(img), raw, len(raw)):
        lib.png_image_free(ctypes.byref(img))
        return None
    img.format = _PNG_FORMAT_RGB
    w, h = int(img.width), int(img.height)
    out = np.empty((h, w, 3), dtype=np.uint8)
    if not lib.png_image_finish_read(ctypes.byref(img), None, out.ctypes.data, w * 3, None):
        lib.png_image_free(ctypes.byref(img))
        return None
    return out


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
    from scipy.ndimage import map_coordinates  # Takes 0.1 s, and few data sets need it.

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
    """Camera of one image, with NumPy arrays; :meth:`to_cameras` gives it to the renderer.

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
    camera_model: CameraModel = "pinhole"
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
        camera_model: CameraModel = "pinhole",
        colmap_model: str = "PINHOLE",
        radial_coeffs: np.ndarray | None = None,
        tangential_coeffs: np.ndarray | None = None,
        camera_id: int = 0,
    ) -> ColmapCamera:
        """Build a camera from a COLMAP image pose and camera intrinsics.

        ``qvec`` (a ``wxyz`` quaternion, normalized here) and ``tvec`` are the world-to-camera
        rotation and translation that COLMAP stores for each image; they form
        ``world_to_camera``. The other arguments set the fields of the same name, with
        distortion coefficients converted to ``float32`` arrays.
        """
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
            camera_model=camera_model,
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
        """``(3, 3)`` ``float32`` intrinsic matrix built from ``fx``, ``fy``, ``cx`` and ``cy``."""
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
        """Alias of ``world_to_camera``, the ``(4, 4)`` world-to-camera matrix."""
        return self.world_to_camera

    @property
    def camtoworld(self) -> np.ndarray:
        """``(4, 4)`` ``float32`` camera-to-world matrix, the inverse of ``world_to_camera``."""
        return np.linalg.inv(self.world_to_camera.astype(np.float64)).astype(np.float32)

    @property
    def center(self) -> np.ndarray:
        """``(3,)`` camera center in world coordinates, ``-R.T @ t``.

        ``R`` and ``t`` are the rotation and translation blocks of ``world_to_camera``.
        """
        R = self.world_to_camera[:3, :3]
        t = self.world_to_camera[:3, 3]
        return -(R.T @ t)

    def to_cameras(self) -> Cameras:
        """:class:`~splatax.Cameras` with this camera only, ``C = 1``."""
        return cameras_on_device([self])[0]

    def replace(self, **kwargs) -> ColmapCamera:
        """Return a copy with the given fields replaced, as with :func:`dataclasses.replace`."""
        return _dc_replace(self, **kwargs)


#: Alias of :class:`ColmapCamera`.
Camera = ColmapCamera


def cameras_on_device(cameras: Iterable[Camera]) -> list[Cameras]:
    """``to_cameras`` of all ``cameras``, with one transfer, which takes much less time.

    Images of the same camera share the array of its intrinsics.
    """

    def batch(x: np.ndarray | None) -> Any:
        return None if x is None else np.asarray(x[None], dtype=np.float32)

    on_host = [
        Cameras(
            viewmats=batch(x.world_to_camera),
            Ks=batch(x.K),
            width=x.width,
            height=x.height,
            model=x.camera_model,
            radial_coeffs=batch(x.radial_coeffs),
            tangential_coeffs=batch(x.tangential_coeffs),
        )
        for x in cameras
    ]
    leaves, structure = jax.tree.flatten(on_host)
    keys = [(x.shape, x.tobytes()) for x in leaves]
    unique = dict(zip(keys, leaves, strict=True))
    arrays = dict(zip(unique, jax.device_put(list(unique.values())), strict=True))
    return jax.tree.unflatten(structure, [arrays[key] for key in keys])


@dataclass(frozen=True)
class Frame:
    """Posed image for training or evaluation: an image file on disk and its camera.

    Attributes:
        image_path: Path of the image file.
        camera: Camera of the image. :meth:`load_rgb` resizes the decoded image to
            ``camera.width`` by ``camera.height`` pixels when the sizes differ.
        resample: PIL resampling filter that :meth:`load_rgb` uses to resize images.
        image_id: Position of the frame in the list returned by its loader.
        camera_idx: Zero-based index of the camera that took the image; the COLMAP loaders
            number cameras in the order of their COLMAP camera IDs.
        mask: Optional boolean mask of the size of the image that marks the pixels to use. The
            COLMAP loaders mark the pixels of an undistorted image whose source coordinates lie
            inside the distorted image; ``None`` when every pixel does or no undistortion is
            applied. :func:`~splatax.train.train_and_evaluate` and
            :func:`~splatax.train.evaluate` leave out the other pixels. :meth:`load_rgb` does not
            apply the mask.
        undistort_maps: Optional ``(mapx, mapy, roi)`` applied by :meth:`load_rgb`: ``float32``
            source-pixel coordinate maps of the distorted image size, and the crop
            ``roi = (x, y, w, h)`` taken from the remapped image.
        depth_points: Optional ``(M, 2)`` ``float32`` pixel coordinates ``(u, v)`` of sparse
            depth samples.
        depth_values: Optional ``(M,)`` ``float32`` camera-space depths of ``depth_points``.
    """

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
        arr: np.ndarray | None = (
            _decode_png_rgb_fast(self.image_path)
            if self.image_path.suffix.lower() == ".png"
            else None
        )
        if arr is not None:
            if self.undistort_maps is not None:
                mapx, mapy, roi = self.undistort_maps
                map_h, map_w = int(mapx.shape[0]), int(mapx.shape[1])
                if (arr.shape[1], arr.shape[0]) != (map_w, map_h):
                    arr = np.asarray(
                        Image.fromarray(arr).resize((map_w, map_h), self.resample),
                        dtype=np.uint8,
                    )
                arr = remap_image_bilinear(arr, mapx, mapy, roi=roi)
            if (arr.shape[1], arr.shape[0]) != (self.camera.width, self.camera.height):
                arr = np.asarray(
                    Image.fromarray(arr).resize(
                        (self.camera.width, self.camera.height), self.resample
                    ),
                    dtype=np.uint8,
                )
            return arr
        with Image.open(self.image_path) as image:
            if image.mode != "RGB":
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
        """Load the image as an ``(H, W, 3)`` ``float32`` JAX array with values in ``[0, 1]``.

        Decodes the image with :meth:`load_rgb` and divides it by 255.
        """
        return jnp.asarray(self.load_rgb().astype(np.float32) / 255.0)


def pinned_host_sharding(
    device: jax.Device | None = None,
) -> tuple[jax.sharding.Sharding, jax.sharding.Sharding] | tuple[None, None]:
    """Return ``(pinned_host_sharding, device_sharding)`` on CUDA GPUs, else ``(None, None)``.

    Placing cached ``uint8`` training images in ``pinned_host`` memory uses zero GPU VRAM
    while enabling ~4-5x faster PCIe DMA transfers into ``@jax.jit`` training steps.
    """
    try:
        dev = device if device is not None else jax.devices()[0]
        if getattr(dev, "platform", "") != "gpu":
            return None, None
        # JAX only looks at the memory of a `jax.ShapeDtypeStruct` if its sharding has a mesh.
        mesh, spec = jax.sharding.Mesh(np.array([dev]), ("host",)), jax.sharding.PartitionSpec()
        pinned = jax.NamedSharding(mesh, spec, memory_kind="pinned_host")
        return pinned, jax.sharding.make_single_device_sharding(dev)
    except Exception:
        return None, None


def estimate_frames_cache_bytes(frames: list[Frame]) -> int:
    """Estimate Host RAM bytes required to cache decoded ``uint8`` RGB frames."""
    return sum(int(f.camera.width) * int(f.camera.height) * 3 for f in frames)


def resolve_cache_images(
    cache_images: bool | Literal["auto"],
    estimated_bytes: int,
    *,
    auto_max_bytes: int = DEFAULT_AUTO_CACHE_MAX_BYTES,
) -> bool:
    """Resolve ``cache_images`` (``False``, ``True``, or ``"auto"``) against a byte budget."""
    if isinstance(cache_images, bool):
        return cache_images
    if cache_images == "auto":
        return int(estimated_bytes) <= int(auto_max_bytes)
    raise ValueError(f"cache_images must be bool or 'auto'; got {cache_images!r}")


def parse_cache_images_arg(value: bool | str) -> bool | Literal["auto"]:
    """Parse CLI string/bool values (``false`` / ``true`` / ``auto``) for ``cache_images``."""
    if isinstance(value, bool):
        return value
    norm = str(value).strip().lower()
    if norm in ("false", "0", "no", "off", ""):
        return False
    if norm in ("true", "1", "yes", "on"):
        return True
    if norm == "auto":
        return "auto"
    raise ValueError(f"Invalid --cache-images value {value!r}; expected true, false, or auto")


def preload_frames_rgb(
    frames: list[Frame],
    *,
    num_workers: int = 4,
    pin_memory: bool = True,
    device: jax.Device | None = None,
) -> list[np.ndarray | Array]:
    """Decode (and undistort) all frames once in parallel into compact ``uint8`` Host RAM.

    When ``pin_memory=True`` on CUDA GPUs, stores buffers in ``pinned_host`` memory
    (zero GPU VRAM, ~4-5x faster DMA to device).
    """
    if not frames:
        return []
    workers = max(int(num_workers), 1)
    if workers > 1 and len(frames) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(frames))) as pool:
            decoded: list[np.ndarray] = list(pool.map(Frame.load_rgb, frames))
    else:
        decoded = [f.load_rgb() for f in frames]
    if pin_memory:
        pin_s, _ = pinned_host_sharding(device)
        if pin_s is not None:
            return [jax.device_put(arr, pin_s) for arr in decoded]
    return decoded


class _SequenceSampler:
    """Picklable Grain sampler yielding a precomputed sequence of frame indices."""

    def __init__(self, indices: Sequence[int]) -> None:
        self._indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._indices.shape[0])

    def __getitem__(self, index: int) -> grain.RecordMetadata:
        n = int(self._indices.shape[0])
        if index < 0 or index >= n:
            raise IndexError(index)
        return grain.RecordMetadata(index=index, record_key=int(self._indices[index]))


class OffsetIndexSampler:
    """Picklable ``grain.samplers.IndexSampler`` wrapper supporting exact ``[start, stop)`` slicing.

    Preserves the exact deterministic epoch-level permutation produced by
    ``grain.samplers.IndexSampler`` while allowing arbitrary step counts (not necessarily a
    multiple of ``num_records``) and exact checkpoint resume from ``start > 0``.
    """

    def __init__(
        self,
        num_records: int,
        *,
        shuffle: bool = True,
        seed: int = 42,
        start: int = 0,
        stop: int | None = None,
        shard_options: grain.sharding.ShardOptions | None = None,
    ) -> None:
        if num_records <= 0:
            raise ValueError(f"num_records must be positive; got {num_records}")
        self._num_records = int(num_records)
        self._start = max(int(start), 0)
        self._stop = self._num_records if stop is None else max(int(stop), 0)
        self._shard_options = (
            shard_options if shard_options is not None else grain.sharding.NoSharding()
        )
        num_epochs = max(math.ceil(max(self._stop, 1) / self._num_records), 1)
        self._inner = grain.samplers.IndexSampler(
            num_records=self._num_records,
            shard_options=self._shard_options,
            shuffle=bool(shuffle),
            num_epochs=num_epochs,
            seed=int(seed),
        )

    def __len__(self) -> int:
        return max(self._stop - self._start, 0)

    def __getitem__(self, index: int) -> grain.RecordMetadata:
        n = len(self)
        if index < 0 or index >= n:
            raise IndexError(index)
        meta = self._inner[self._start + index]
        return grain.RecordMetadata(index=index, record_key=meta.record_key, rng=meta.rng)


def build_index_sampler(
    num_records: int,
    *,
    steps: int | None = None,
    start_step: int = 0,
    shuffle: bool = True,
    seed: int = 42,
    shard_options: grain.sharding.ShardOptions | None = None,
) -> tuple[Any, int, grain.sharding.ShardOptions]:
    """Construct a Grain ``IndexSampler`` (or exact ``OffsetIndexSampler`` window).

    Returns ``(sampler, total_items, shard_options)``.
    """
    if num_records <= 0:
        raise ValueError(f"num_records must be positive; got {num_records}")
    if start_step < 0:
        raise ValueError(f"start_step must be nonnegative; got {start_step}")
    if steps is not None and steps < 0:
        raise ValueError(f"steps must be nonnegative; got {steps}")

    eff_shard = shard_options if shard_options is not None else grain.sharding.NoSharding()
    stop = num_records if steps is None else int(steps)
    start = int(start_step)
    total_items = max(stop - start, 0)

    if total_items > 0 and start == 0 and stop % num_records == 0:
        sampler: Any = grain.samplers.IndexSampler(
            num_records=num_records,
            shard_options=eff_shard,
            shuffle=bool(shuffle),
            num_epochs=stop // num_records,
            seed=int(seed),
        )
    else:
        sampler = OffsetIndexSampler(
            num_records=num_records,
            shuffle=bool(shuffle),
            seed=int(seed),
            start=start,
            stop=stop,
            shard_options=eff_shard,
        )
    return sampler, total_items, eff_shard


class _FrameRgbDataSource:
    """Picklable Grain ``RandomAccessDataSource`` decoding ``(idx, uint8 RGB)`` on workers."""

    def __init__(self, frames: list[Frame], *, include_index: bool = True) -> None:
        self._frames = list(frames)
        self._include_index = bool(include_index)

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, record_key: int) -> Any:
        idx = int(record_key)
        rgb = self._frames[idx].load_rgb()
        return (idx, rgb) if self._include_index else rgb


class _CachedRgbDataSource:
    """In-process Grain ``RandomAccessDataSource`` backed by pre-decoded ``uint8`` buffers."""

    def __init__(self, images: list[np.ndarray | Array]) -> None:
        self._images = images

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, record_key: int) -> np.ndarray | Array:
        return self._images[int(record_key)]


def close_dataloader_iterator(iterator: Any) -> None:
    """Safely close a Grain ``DataLoaderIterator`` when exiting a loop early."""
    if iterator is None:
        return
    inner = getattr(iterator, "_iterator", iterator)
    if getattr(inner, "_closed", False):
        return
    close_fn = getattr(iterator, "close", None) or getattr(inner, "close", None)
    if callable(close_fn):
        close_fn()


def image_dataset(
    frames: list[Frame],
    *,
    steps: int | None = None,
    cache_images: bool | Literal["auto"] = False,
    pin_memory: bool = True,
    worker_count: int = DEFAULT_NUM_WORKERS,
    worker_buffer_size: int = 4,
    num_threads: int = 4,
    prefetch_buffer_size: int = 12,
    shard_options: grain.sharding.ShardOptions | None = None,
) -> grain.DataLoader:
    """Ordered ``uint8`` RGB images via Grain ``IndexSampler + DataLoader``."""
    if not frames:
        raise ValueError("frames must be non-empty")
    sampler, total_items, eff_shard = build_index_sampler(
        len(frames),
        steps=steps,
        start_step=0,
        shuffle=False,
        seed=0,
        shard_options=shard_options,
    )
    use_cache = resolve_cache_images(cache_images, estimate_frames_cache_bytes(frames))
    read_opts = grain.ReadOptions(
        num_threads=max(int(num_threads), 1),
        prefetch_buffer_size=max(int(prefetch_buffer_size), 1),
    )
    if use_cache:
        cached = preload_frames_rgb(
            frames,
            num_workers=max(int(worker_count), int(num_threads), 1),
            pin_memory=pin_memory,
        )
        return grain.DataLoader(
            data_source=_CachedRgbDataSource(cached),
            sampler=sampler,
            worker_count=0,
            shard_options=eff_shard,
            read_options=read_opts,
        )

    eff_workers = min(max(int(worker_count), 0), total_items)
    return grain.DataLoader(
        data_source=_FrameRgbDataSource(frames, include_index=False),
        sampler=sampler,
        worker_count=eff_workers,
        worker_buffer_size=max(int(worker_buffer_size), 1),
        shard_options=eff_shard,
        read_options=read_opts,
    )


@contextlib.contextmanager
def training_images(
    frames: list[Frame],
    *,
    steps: int,
    seed: int = 42,
    start_step: int = 0,
    shuffle: bool = True,
    cache_images: bool | Literal["auto"] = "auto",
    num_workers: int = DEFAULT_NUM_WORKERS,
    device: jax.Device | None = None,
    memory_kind: Literal["device", "pinned_host"] | None = "device",
    factors: Sequence[int] | None = None,
) -> Iterator[Iterator[tuple[int, np.ndarray | Array]]]:
    """The index of a frame and its image for each step from ``start_step`` to ``steps``.

    A context manager, which starts the threads or processes that decode the images and ends them::

        with training_images(frames, steps=30_000, memory_kind=None) as images:
            for index, image in images:
                state, metrics = train_step(state, Batch(cameras[index], image))

    The images are ``uint8`` arrays ``(1, H, W, 3)``.

    Args:
        frames: Images to train on.
        steps: Number of steps of the training.
        seed: Seed of the order, which is that of ``grain.samplers.IndexSampler``.
        start_step: First step, to resume a training. Its image is the one it would have been.
        shuffle: Whether each pass over the frames has another random order.
        cache_images: Whether to keep the decoded images in the memory of the host, so that each
            is decoded only once. ``"auto"`` does so if they take up to 4 GiB.
        num_workers: Number of processes that decode the images otherwise. They import the main
            module again, so a script needs its code under ``if __name__ == "__main__":``. With 0,
            and for images that stay in memory, threads decode them.
        device: Device for the images. ``None`` selects the first one.
        memory_kind: Memory for the images on a GPU. ``"device"`` is its own. The copy of an image
            to it starts one step early, so that it runs while the GPU computes the step before.
            ``"pinned_host"`` is memory of the host, from where the Pallas kernels of
            :func:`splatax.train.train_step` copy the images while they render. This saves time and
            memory of the GPU. ``None`` selects what is fastest with ``train_step`` unless
            ``TrainConfig.resolution_schedule`` lowers the resolution. Other functions need
            ``"device"``, because JAX does not combine arrays of both kinds.
        factors: Factor by which the image of each step from ``start_step`` on is downsampled.
            Blocks of pixels are averaged on the host. ``None`` keeps the size.
    """
    if not frames:
        raise ValueError("frames must be non-empty")
    sampler, num_images, shard_options = build_index_sampler(
        len(frames), steps=steps, start_step=start_step, shuffle=shuffle, seed=seed
    )
    factors = [1] * num_images if factors is None else factors
    if len(factors) != num_images:
        raise ValueError(f"factors needs {num_images} numbers, got {len(factors)}")
    keeps_images, pinned, sharding = _image_memory(frames, cache_images, device, memory_kind)
    if keeps_images:
        sizes = set(factors)

        def load(index: int) -> dict[int, np.ndarray | Array]:
            image = frames[index].load_rgb()
            images = {factor: _downsampled(image, factor)[None] for factor in sizes}
            return images if pinned is None else jax.device_put(images, pinned)

        pool = ThreadPoolExecutor(_NUM_THREADS * max(num_workers, 1), "splatax-images")
        indices = _indices(sampler, num_images, pool)
        # After the rest of a pass, the next one uses every frame.
        first = list(itertools.islice(indices, -start_step % len(frames) + len(frames)))
        loaded = {index: pool.submit(load, index) for index in dict.fromkeys(first)}
        order = zip(itertools.chain(first, indices), factors, strict=True)
        try:
            yield _copied_early(
                ((index, loaded[index].result()[factor]) for index, factor in order), sharding
            )
        finally:
            pool.shutdown(cancel_futures=True)
        return
    loader = iter(
        grain.DataLoader(
            data_source=_FrameRgbDataSource(frames),
            sampler=sampler,
            worker_count=min(max(num_workers, 0), num_images),
            worker_buffer_size=4,
            shard_options=shard_options,
            read_options=grain.ReadOptions(num_threads=_NUM_THREADS, prefetch_buffer_size=12),
        )
    )
    loader.start_prefetch()
    try:
        items = zip(loader, factors, strict=True)
        yield _copied_early(
            ((index, _downsampled(image, factor)[None]) for (index, image), factor in items),
            sharding,
        )
    finally:
        close_dataloader_iterator(loader)


@contextlib.contextmanager
def _training_images_for_indices(
    frames: list[Frame],
    indices: Sequence[int],
    *,
    cache_images: bool | Literal["auto"] = "auto",
    num_workers: int = DEFAULT_NUM_WORKERS,
    device: jax.Device | None = None,
    memory_kind: Literal["device", "pinned_host"] | None = "device",
    factors: Sequence[int] | None = None,
) -> Iterator[Iterator[tuple[int, np.ndarray | Array]]]:
    """Like :func:`training_images`, but for an explicit precomputed sequence of frame indices."""
    if not frames:
        raise ValueError("frames must be non-empty")
    index_list = [int(i) for i in indices]
    num_images = len(index_list)
    factors = [1] * num_images if factors is None else factors
    if len(factors) != num_images:
        raise ValueError(f"factors needs {num_images} numbers, got {len(factors)}")
    keeps_images, pinned, sharding = _image_memory(frames, cache_images, device, memory_kind)
    if keeps_images:
        sizes = set(factors)

        def load(index: int) -> dict[int, np.ndarray | Array]:
            image = frames[index].load_rgb()
            images = {factor: _downsampled(image, factor)[None] for factor in sizes}
            return images if pinned is None else jax.device_put(images, pinned)

        pool = ThreadPoolExecutor(_NUM_THREADS * max(num_workers, 1), "splatax-images")
        loaded = {index: pool.submit(load, index) for index in dict.fromkeys(index_list)}
        order = zip(index_list, factors, strict=True)
        try:
            yield _copied_early(
                ((index, loaded[index].result()[factor]) for index, factor in order), sharding
            )
        finally:
            pool.shutdown(cancel_futures=True)
        return
    loader = iter(
        grain.DataLoader(
            data_source=_FrameRgbDataSource(frames),
            sampler=_SequenceSampler(index_list),
            worker_count=min(max(num_workers, 0), num_images),
            worker_buffer_size=4,
            shard_options=grain.sharding.NoSharding(),
            read_options=grain.ReadOptions(num_threads=_NUM_THREADS, prefetch_buffer_size=12),
        )
    )
    loader.start_prefetch()
    try:
        items = zip(loader, factors, strict=True)
        yield _copied_early(
            ((index, _downsampled(image, factor)[None]) for (index, image), factor in items),
            sharding,
        )
    finally:
        close_dataloader_iterator(loader)


def _indices(sampler: Any, num: int, pool: ThreadPoolExecutor) -> Iterator[int]:
    """The indices of the first ``num`` images of ``sampler``, which ``pool`` computes in advance.

    Each takes 0.1 ms for a few hundred images, and waits for the lock of the interpreter then.
    """

    def part(start: int) -> list[int]:
        return [sampler[i].record_key for i in range(start, min(start + 256, num))]

    ahead = pool.submit(part, 0)
    for start in range(256, num + 256, 256):
        current, ahead = ahead, pool.submit(part, start)
        yield from current.result()


def _downsampled(image: np.ndarray, factor: int) -> np.ndarray:
    """Average blocks of ``factor`` times ``factor`` pixels, and leave out those that are cut off."""
    if factor == 1:
        return image
    height, width = image.shape[0] // factor, image.shape[1] // factor
    box = (0, 0, width * factor, height * factor)
    return np.asarray(Image.fromarray(image).reduce(factor, box))


def _image_memory(
    frames: list[Frame],
    cache_images: bool | Literal["auto"],
    device: jax.Device | None,
    memory_kind: Literal["device", "pinned_host"] | None,
) -> tuple[bool, jax.sharding.Sharding | None, jax.sharding.Sharding | None]:
    """Whether :func:`training_images` keeps the images, and the shardings of ``pinned_host`` memory
    and of the images that it yields, if they are not NumPy arrays."""
    pinned, on_device = pinned_host_sharding(device)
    keeps_images = resolve_cache_images(cache_images, estimate_frames_cache_bytes(frames))
    if memory_kind is None:
        # Without threads that put the images there, `pinned_host` would delay the training loop.
        memory_kind = "pinned_host" if keeps_images and use_pallas(jnp.float32) else "device"
    return keeps_images, pinned, pinned if memory_kind == "pinned_host" else on_device


def image_shape(
    frames: list[Frame],
    *,
    cache_images: bool | Literal["auto"] = "auto",
    device: jax.Device | None = None,
    memory_kind: Literal["device", "pinned_host"] | None = "device",
    factor: int = 1,
) -> jax.ShapeDtypeStruct:
    """Shape of the first of the :func:`training_images`, downsampled by ``factor``."""
    camera, (_, _, sharding) = (
        frames[0].camera,
        _image_memory(frames, cache_images, device, memory_kind),
    )
    shape = (1, camera.height // factor, camera.width // factor, 3)
    return jax.ShapeDtypeStruct(shape, np.uint8, sharding=sharding)


def _copied_early(
    items: Iterable[tuple[int, np.ndarray | Array]], sharding: jax.sharding.Sharding | None
) -> Iterator[tuple[int, np.ndarray | Array]]:
    """The items with their images in the memory of ``sharding``, each copied one step early.

    XLA starts a copy to the GPU only after the work that is already queued. Right before the step
    that needs the image, it would run while the GPU computes nothing.
    """
    if sharding is None:
        yield from items
        return
    ahead = None
    for index, image in items:
        current, ahead = ahead, (index, jax.device_put(image, sharding))
        if current is not None:
            yield current
    if ahead is not None:
        yield ahead


__all__ = [
    "DEFAULT_AUTO_CACHE_MAX_BYTES",
    "DEFAULT_NUM_WORKERS",
    "Camera",
    "ColmapCamera",
    "Frame",
    "OffsetIndexSampler",
    "build_index_sampler",
    "close_dataloader_iterator",
    "estimate_frames_cache_bytes",
    "image_dataset",
    "parse_cache_images_arg",
    "pinned_host_sharding",
    "preload_frames_rgb",
    "remap_image_bilinear",
    "resolve_cache_images",
    "training_images",
]
