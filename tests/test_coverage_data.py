# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests covering the data utilities."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from splatax.data import _loading as sdata


def test_data_helpers_and_simulated_pinned_transfer(tmp_path, monkeypatch):
    img_path = tmp_path / "img.png"
    Image.fromarray(np.full((6, 8, 3), 128, dtype=np.uint8)).save(img_path)
    cam = sdata.ColmapCamera(np.eye(4, dtype=np.float32), 10.0, 10.0, 2.0, 2.0, 4, 4)
    fr = sdata.Frame(image_path=img_path, camera=cam)
    assert fr.load_rgb().shape == (4, 4, 3)

    mapx, mapy = np.meshgrid(np.arange(6, dtype=np.float32), np.arange(6, dtype=np.float32))
    fr_u = sdata.Frame(image_path=img_path, camera=cam, undistort_maps=(mapx, mapy, None))
    assert fr_u.load_rgb().shape == (4, 4, 3)

    assert sdata.resolve_cache_images("auto", 100, auto_max_bytes=200) is True
    with pytest.raises(ValueError, match="cache_images"):
        sdata.resolve_cache_images("maybe", 100)  # type: ignore[arg-type]
    assert sdata.parse_cache_images_arg(True) is True
    assert sdata.parse_cache_images_arg("no") is False
    assert sdata.parse_cache_images_arg("yes") is True
    assert sdata.parse_cache_images_arg("auto") == "auto"
    with pytest.raises(ValueError, match="Invalid --cache-images"):
        sdata.parse_cache_images_arg("wat")

    assert sdata.preload_frames_rgb([]) == []
    assert len(sdata.preload_frames_rgb([fr], num_workers=1)) == 1
    ds_src = sdata._FrameRgbDataSource([fr], include_index=True)
    assert len(ds_src) == 1 and ds_src[0][0] == 0

    closed = {"n": 0}
    sdata.close_dataloader_iterator(None)
    sdata.close_dataloader_iterator(
        SimpleNamespace(_closed=True, close=lambda: closed.__setitem__("n", 99))
    )
    sdata.close_dataloader_iterator(
        SimpleNamespace(_closed=False, close=lambda: closed.__setitem__("n", closed["n"] + 1))
    )
    assert closed["n"] == 1

    with pytest.raises(ValueError, match="non-empty"):
        sdata.image_dataset([])
    assert len(list(sdata.image_dataset([fr], steps=1, cache_images=True, worker_count=0))) == 1
    assert len(list(sdata.image_dataset([fr], steps=1, cache_images=False, worker_count=0))) == 1

    # Simulated GPU sharding branches for pinned_host_sharding / transfer / prefetch / preload.
    monkeypatch.setattr(sdata.jax.sharding, "Mesh", lambda devs, axes: ("mesh", axes))
    monkeypatch.setattr(
        sdata.jax,
        "NamedSharding",
        lambda mesh, pspec, memory_kind="device": SimpleNamespace(memory_kind=memory_kind),
    )
    fake_gpu = SimpleNamespace(platform="gpu")
    pin_s, dev_s = sdata.pinned_host_sharding(fake_gpu)
    assert pin_s.memory_kind == "pinned_host" and dev_s.memory_kind == "device"
    monkeypatch.setattr(
        sdata.jax, "NamedSharding", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("x"))
    )
    assert sdata.pinned_host_sharding(fake_gpu) == (None, None)

    cpu_sharding = jax.devices()[0]
    monkeypatch.setattr(
        sdata, "pinned_host_sharding", lambda dev=None: (cpu_sharding, cpu_sharding)
    )
    monkeypatch.setattr(sdata.jax, "device_put", lambda x, s=None: jnp.asarray(x))
    monkeypatch.setattr(sdata.jax, "jit", lambda fn, **kw: fn)
    xfer = sdata.make_u8_to_f32_transfer()
    assert xfer(np.zeros((2, 2, 3), dtype=np.uint8)).shape == (1, 2, 2, 3)
    assert (
        len(
            list(
                sdata.prefetch_to_device(
                    [(0, np.zeros((2, 2, 3), np.uint8)), (1, np.ones((2, 2, 3), np.uint8))]
                )
            )
        )
        == 2
    )
    assert len(sdata.preload_frames_rgb([fr], num_workers=1, pin_memory=True)) == 1
