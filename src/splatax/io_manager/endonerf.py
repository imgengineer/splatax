# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""EndoNeRF surgical RGB-D + tool-mask dataset loader (pure NumPy / JAX).

Faithful JAX / NumPy port of ``gsplat/examples/datasets/endonerf.py``.
Expected on-disk directory layout (``dataset_type="endonerf"``)::

    <data_dir>/
      poses_bounds.npy
      images/   000000.png 000001.png ...
      depth/    000000.png 000001.png ...
      masks/    000000.png 000001.png ...
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

#: Values of the ``dataset_type`` argument of :class:`~splatax.io_manager.EndoNeRFParser`. Only
#: ``"endonerf"`` is loaded; ``"scared"`` is recognized but raises ``NotImplementedError``.
DatasetType = Literal["endonerf", "scared"]


def _validate_mask_binary(mask_path: Path) -> None:
    """Validate that on-disk tool mask uses binary ``{0, 255}`` values."""
    arr = np.asarray(Image.open(mask_path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    unique_vals = set(np.unique(arr).tolist())
    if not unique_vals.issubset({0, 255}):
        raise ValueError(
            f"EndoNeRFParser: expected binary {{0, 255}} tool mask at {mask_path}, "
            f"got unique values {sorted(unique_vals)[:10]}"
        )


@dataclass
class EndoNeRFParser:
    """Parse an EndoNeRF capture directory into in-memory camera & path arrays."""

    data_dir: str | Path
    dataset_type: DatasetType = "endonerf"
    test_every: int = 8

    height: int = field(init=False, default=0)
    width: int = field(init=False, default=0)
    focal: float = field(init=False, default=0.0)
    K: np.ndarray = field(init=False, default_factory=lambda: np.zeros((3, 3), dtype=np.float32))
    bounds: np.ndarray = field(
        init=False, default_factory=lambda: np.zeros((0, 2), dtype=np.float32)
    )
    camtoworlds: np.ndarray = field(
        init=False, default_factory=lambda: np.zeros((0, 4, 4), dtype=np.float32)
    )
    worldtocams: np.ndarray = field(
        init=False, default_factory=lambda: np.zeros((0, 4, 4), dtype=np.float32)
    )
    times: np.ndarray = field(init=False, default_factory=lambda: np.zeros((0,), dtype=np.float32))
    image_paths: list[Path] = field(init=False, default_factory=list)
    depth_paths: list[Path] = field(init=False, default_factory=list)
    mask_paths: list[Path] = field(init=False, default_factory=list)
    train_idxs: list[int] = field(init=False, default_factory=list)
    test_idxs: list[int] = field(init=False, default_factory=list)
    video_idxs: list[int] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"data_dir not found: {self.data_dir}")

        if self.dataset_type == "endonerf":
            self._load_endonerf()
        elif self.dataset_type == "scared":
            raise NotImplementedError(
                "EndoNeRFParser: dataset_type='scared' is recognized but the SCARED JSON "
                "calibration layout is not implemented yet."
            )
        else:
            raise ValueError(
                f"EndoNeRFParser: unknown dataset_type {self.dataset_type!r}; "
                "expected 'endonerf' or 'scared'."
            )

        n = len(self.image_paths)
        self.train_idxs = [i for i in range(n) if (i - 1) % self.test_every != 0]
        self.test_idxs = [i for i in range(n) if (i - 1) % self.test_every == 0]
        self.video_idxs = list(range(n))

    def _load_endonerf(self) -> None:
        data_dir = Path(self.data_dir)
        poses_bounds_path = data_dir / "poses_bounds.npy"
        if not poses_bounds_path.exists():
            raise FileNotFoundError(
                f"EndoNeRFParser: missing poses_bounds.npy at {poses_bounds_path}."
            )

        poses_arr = np.load(str(poses_bounds_path))
        n = int(poses_arr.shape[0])
        if n == 0 or poses_arr.ndim != 2 or poses_arr.shape[1] < 17:
            raise ValueError(f"Expected poses_bounds.npy of shape (N, 17), got {poses_arr.shape}")

        poses = poses_arr[:, :15].reshape(n, 3, 5)
        self.bounds = poses_arr[:, 15:17].astype(np.float32)

        h, w, focal = poses[0, :, -1]
        self.height = int(round(float(h)))
        self.width = int(round(float(w)))
        self.focal = float(focal)
        self.K = np.array(
            [
                [self.focal, 0.0, float(self.width // 2)],
                [0.0, self.focal, float(self.height // 2)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        # LLFF [down, right, back] -> [right, up, back] (matches gsplat / G-SHARP endo_loader)
        c2w_3x4 = poses[..., :4]
        c2w_3x4 = c2w_3x4[:, :, [1, 0, 2, 3]] * np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float32)
        bottom = np.broadcast_to(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n, 1, 4))
        c2w = np.concatenate([c2w_3x4, bottom], axis=1).astype(np.float32)
        self.camtoworlds = c2w
        self.worldtocams = np.linalg.inv(c2w.astype(np.float64)).astype(np.float32)
        self.times = np.arange(n, dtype=np.float32) / float(n)

        self.image_paths = sorted((data_dir / "images").glob("*.png"))
        self.depth_paths = sorted((data_dir / "depth").glob("*.png"))
        self.mask_paths = sorted((data_dir / "masks").glob("*.png"))

        for name, paths in (
            ("images", self.image_paths),
            ("depth", self.depth_paths),
            ("masks", self.mask_paths),
        ):
            if len(paths) != n:
                raise ValueError(
                    f"EndoNeRFParser: {name}/ has {len(paths)} files but "
                    f"poses_bounds.npy has {n} frames."
                )

        _validate_mask_binary(self.mask_paths[0])


class EndoNeRFDataset:
    """Random-access view over :class:`EndoNeRFParser` returning NumPy arrays."""

    def __init__(self, parser: EndoNeRFParser, split: str = "train") -> None:
        self.parser = parser
        self.split = split
        if split == "train":
            self.indices: Sequence[int] = parser.train_idxs
        elif split == "test":
            self.indices = parser.test_idxs
        elif split == "video":
            self.indices = parser.video_idxs
        else:
            raise ValueError(
                f"EndoNeRFDataset: unknown split {split!r}; expected 'train', 'test', or 'video'."
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = int(self.indices[index])
        image = (
            np.asarray(Image.open(self.parser.image_paths[idx]).convert("RGB"), dtype=np.float32)
            / 255.0
        )
        depth = np.asarray(Image.open(self.parser.depth_paths[idx]), dtype=np.float32)
        mask_raw = np.asarray(Image.open(self.parser.mask_paths[idx]))
        if mask_raw.ndim == 3:
            mask_raw = mask_raw[..., 0]
        # G-SHARP convention: on-disk 255 = tool, 0 = tissue -> 1 - mask/255 = tissue-include mask.
        mask = 1.0 - mask_raw.astype(np.float32) / 255.0
        return {
            "image": image,
            "depth": depth,
            "mask": mask,
            "camtoworld": self.parser.camtoworlds[idx],
            "viewmat": self.parser.worldtocams[idx],
            "K": self.parser.K.copy(),
            "time": np.float32(self.parser.times[idx]),
        }


__all__ = ["DatasetType", "EndoNeRFDataset", "EndoNeRFParser"]
