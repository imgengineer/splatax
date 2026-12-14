# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from enum import IntEnum


class SHCompressionMode(IntEnum):
    """Scene packer SH layout modes."""

    NONE = 0  # [N, 16, 3] float16 — raw coefficients
    PACKED_32B = 1  # [N, 48] float16 — flattened staging for 32B YCoCg codec
    PACKED_16B = 2  # [N, 48] float16 — flattened staging for 16B YCoCg codec
    NVFP4 = 3  # [N, 48] float16 — flattened staging for 32B Blackwell NVFP4 codec


#: Map from the ``sh_compression`` strings ``"none"``, ``"32b"``, ``"16b"`` and ``"nvfp4"``
#: accepted by :class:`~splatax.scene.GaussianInferenceScene` to
#: :class:`~splatax.scene.SHCompressionMode`.
SH_COMPRESSION_MAP = {
    "none": SHCompressionMode.NONE,
    "32b": SHCompressionMode.PACKED_32B,
    "16b": SHCompressionMode.PACKED_16B,
    "nvfp4": SHCompressionMode.NVFP4,
}
#: Frozen set of all :class:`~splatax.scene.SHCompressionMode` members, against which
#: :func:`~splatax.scene.functional.pack_gaussian_inference_scene` validates its
#: ``sh_compression_mode`` argument.
SH_COMPRESSION_MODE_VALUES = frozenset(SHCompressionMode)

__all__ = [
    "SH_COMPRESSION_MAP",
    "SH_COMPRESSION_MODE_VALUES",
    "SHCompressionMode",
]
