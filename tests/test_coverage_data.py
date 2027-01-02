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

    # Simulated GPU sharding branches for pinned_host_sharding and preload.
    monkeypatch.setattr(sdata.jax.sharding, "Mesh", lambda devs, axes: ("mesh", axes))
    monkeypatch.setattr(
        sdata.jax,
        "NamedSharding",
        lambda mesh, pspec, memory_kind="device": SimpleNamespace(memory_kind=memory_kind),
    )
    monkeypatch.setattr(
        sdata.jax.sharding,
        "make_single_device_sharding",
        lambda device: SimpleNamespace(memory_kind="device"),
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
    assert len(sdata.preload_frames_rgb([fr], num_workers=1, pin_memory=True)) == 1


def test_normalize_edge_cases_and_validation():
    """Cover degenerate up vectors, poses centering, strict scaling, points=None, and errors."""
    from splatax.data import _normalize as norm

    # Two opposing cameras whose up vectors (-y) sum to zero -> fallback world_up.
    c0 = np.eye(4, dtype=np.float64)
    c0[:3, 3] = [0.0, 0.0, 2.0]
    c1 = np.eye(4, dtype=np.float64)
    c1[:3, :3] = np.diag([1.0, -1.0, -1.0])
    c1[:3, 3] = [0.0, 0.0, -2.0]
    c2w_opp = np.stack([c0, c1], axis=0)

    T_poses = norm.similarity_from_cameras(c2w_opp, strict_scaling=True, center_method="poses")
    assert T_poses.shape == (4, 4) and np.all(np.isfinite(T_poses))
    # With strict_scaling=True and center_method="poses", max translated camera norm is 1.0.
    c2w_t = norm.transform_cameras(T_poses, c2w_opp)
    assert np.max(np.linalg.norm(c2w_t[:, :3, 3], axis=-1)) == pytest.approx(1.0, abs=1e-6)

    # Anti-parallel world_up (+y vs -y -> c == -1.0 branch).
    c_flip = np.repeat(c1[None], 3, axis=0)
    c_flip[:, 0, 3] = [-1.0, 0.0, 1.0]
    T_flip = norm.similarity_from_cameras(c_flip, center_method="focus")
    assert np.allclose(T_flip[:3, :3].T @ T_flip[:3, :3], T_flip[0, 0] ** 2 * np.eye(3))

    # normalize without points returns (camtoworlds, T1)
    c2w_only, T_only = norm.normalize(c2w_opp, points=None)
    assert c2w_only.shape == (2, 4, 4) and T_only.shape == (4, 4)

    # align_principal_axes keeps det=+1 whether sorted eigenvectors start right- or left-handed
    pts_pos = np.array([[3, 0, 0], [-3, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 1], [0, 0, -1]], float)
    pts_neg = np.array([[1, 0, 0], [-1, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 3], [0, 0, -3]], float)
    for pts in (pts_pos, pts_neg):
        T_pca = norm.align_principal_axes(pts)
        assert np.linalg.det(T_pca[:3, :3]) == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(ValueError, match="Unknown center_method"):
        norm.similarity_from_cameras(c2w_opp, center_method="median")
    with pytest.raises(ValueError, match=r"Expected \(4, 4\) matrix"):
        norm.transform_points(np.eye(3), np.zeros((4, 3)))
    with pytest.raises(ValueError, match=r"Expected \(N, 3\) points"):
        norm.transform_points(np.eye(4), np.zeros((4, 2)))
    with pytest.raises(ValueError, match=r"Expected \(4, 4\) matrix"):
        norm.transform_cameras(np.eye(3), c2w_opp)
    with pytest.raises(ValueError, match=r"Expected \(N, 4, 4\) camtoworlds"):
        norm.transform_cameras(np.eye(4), np.eye(4))


def test_frame_conversion_validation():
    """FrameConversion validates matrix shape, scale positivity, determinant, and axis tuple."""
    from splatax.data import _ncore_utils as nu

    with pytest.raises(ValueError, match=r"Expected \(4, 4\) matrix"):
        nu.FrameConversion(np.eye(3, dtype=np.float32))
    bad_scale = np.eye(4, dtype=np.float32)
    bad_scale[3, 3] = 0.0
    with pytest.raises(ValueError, match="must be positive"):
        nu.FrameConversion(bad_scale)
    odd = np.eye(4, dtype=np.float32)
    odd[0, 0] = -1.0
    with pytest.raises(ValueError, match="determinant \\+1"):
        nu.FrameConversion(odd)
    with pytest.raises(ValueError, match="permutation of 3 axes"):
        nu.FrameConversion.from_origin_scale_axis(np.zeros(3, np.float32), 1.0, [0, 0, 1])


def test_loading_png_fast_path_undistort_and_samplers(tmp_path, monkeypatch):
    """Exercise PNG header checks, PIL undistort/resize fallback, 2D remap, and sampler guards."""
    import struct

    # _is_plain_rgb8_png rejects truncated, non-PNG, bad IHDR, interlaced, and color-profile chunks
    assert sdata._is_plain_rgb8_png(b"short") is False
    bad_ihdr = sdata._PNG_SIGNATURE + struct.pack(">I4s", 10, b"IHDR") + b"\x00" * 20
    assert sdata._is_plain_rgb8_png(bad_ihdr) is False
    rgba_ihdr = (
        sdata._PNG_SIGNATURE
        + struct.pack(">I4sIIBBBBB", 13, b"IHDR", 4, 4, 8, 6, 0, 0, 0)
        + b"\x00" * 4
        + struct.pack(">I4s", 0, b"IDAT")
    )
    assert sdata._is_plain_rgb8_png(rgba_ihdr) is False
    gama_png = (
        sdata._PNG_SIGNATURE
        + struct.pack(">I4sIIBBBBB", 13, b"IHDR", 4, 4, 8, 2, 0, 0, 0)
        + b"\x00" * 4
        + struct.pack(">I4s", 4, b"gAMA")
        + b"\x00" * 8
        + struct.pack(">I4s", 0, b"IDAT")
    )
    assert sdata._is_plain_rgb8_png(gama_png) is False
    no_idat_png = (
        sdata._PNG_SIGNATURE
        + struct.pack(">I4sIIBBBBB", 13, b"IHDR", 4, 4, 8, 2, 0, 0, 0)
        + b"\x00" * 4
        + struct.pack(">I4s", 0, b"tEXt")
        + b"\x00" * 4
    )
    assert sdata._is_plain_rgb8_png(no_idat_png) is False

    assert sdata._decode_png_rgb_fast(tmp_path / "missing.png") is None
    with monkeypatch.context() as mp:
        mp.setattr(sdata, "_get_libpng16", lambda: None)
        assert sdata._decode_png_rgb_fast(tmp_path / "missing.png") is None

    # RGBA PNG triggers the PIL fallback in Frame.load_rgb, including undistort + resize + ROI.
    rgba_path = tmp_path / "rgba.png"
    Image.fromarray(np.full((8, 10, 4), 200, dtype=np.uint8), mode="RGBA").save(rgba_path)
    cam = sdata.ColmapCamera(np.eye(4, dtype=np.float32), 10.0, 10.0, 2.0, 2.0, 4, 4)
    mapx, mapy = np.meshgrid(np.arange(6, dtype=np.float32), np.arange(6, dtype=np.float32))
    fr_rgba = sdata.Frame(
        image_path=rgba_path, camera=cam, undistort_maps=(mapx, mapy, (1, 1, 4, 4))
    )
    out_rgba = fr_rgba.load_rgb()
    assert out_rgba.shape == (4, 4, 3) and out_rgba.dtype == np.uint8

    # PIL fallback without undistort_maps (resize only) and fast path with threadpool preloading.
    fr_rgba_plain = sdata.Frame(image_path=rgba_path, camera=cam)
    assert fr_rgba_plain.load_rgb().shape == (4, 4, 3)
    rgb_path = tmp_path / "rgb.png"
    Image.fromarray(np.full((8, 10, 3), 90, dtype=np.uint8), mode="RGB").save(rgb_path)
    fr_rgb = sdata.Frame(image_path=rgb_path, camera=cam)
    assert len(sdata.preload_frames_rgb([fr_rgb, fr_rgba_plain], num_workers=2)) == 2

    # 2D float32 remap_image_bilinear with ROI crop
    gray = np.arange(36, dtype=np.float32).reshape(6, 6)
    remapped = sdata.remap_image_bilinear(gray, mapx, mapy, roi=(1, 1, 3, 2))
    assert remapped.shape == (2, 3) and remapped.dtype == np.float32
    np.testing.assert_allclose(remapped, gray[1:3, 1:4], atol=1e-5)

    # Sampler bounds and argument validation
    seq_sampler = sdata._SequenceSampler([2, 0, 1])
    assert len(seq_sampler) == 3 and seq_sampler[1].record_key == 0
    with pytest.raises(IndexError):
        _ = seq_sampler[-1]
    with pytest.raises(IndexError):
        _ = seq_sampler[3]

    with pytest.raises(ValueError, match="num_records must be positive"):
        sdata.OffsetIndexSampler(0)
    off = sdata.OffsetIndexSampler(4, start=1, stop=3, shuffle=False)
    assert len(off) == 2 and off[0].record_key == 1
    with pytest.raises(IndexError):
        _ = off[2]

    with pytest.raises(ValueError, match="num_records must be positive"):
        sdata.build_index_sampler(0)
    with pytest.raises(ValueError, match="start_step must be nonnegative"):
        sdata.build_index_sampler(4, start_step=-1)
    with pytest.raises(ValueError, match="steps must be nonnegative"):
        sdata.build_index_sampler(4, steps=-1)
