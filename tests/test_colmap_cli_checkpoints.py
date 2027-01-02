# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests of COLMAP and EndoNeRF data, the training command, checkpoints, metrics, corrections of
the training images, and benchmarks."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from _training import record_compiled_steps, run_steps, small_scene, state_arrays
from splatax import Cameras, Gaussians, render
from splatax._src.constants import SH_C0
from splatax._src.numerics import unpack_moments
from splatax.data import (
    ColmapCamera,
    ColmapDataset,
    ColmapParser,
    EndoNeRFDataset,
    EndoNeRFParser,
    Frame,
    compute_undistort_maps,
    load_colmap,
    load_colmap_binary,
    load_colmap_images,
    load_colmap_text,
)
from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.metrics import LPIPS, compute_image_metrics, lpips, psnr, ssim
from splatax.nn import correct_poses
from splatax.train import (
    Batch,
    TrainConfig,
    _checkpoint,
    _cli,
    _eval,
    create_state,
    evaluate,
    load_checkpoint,
    main,
    save_checkpoint,
    train_and_evaluate,
    train_step,
)
from splatax.train._config import means_learning_rate
from splatax.train._state import up_to_date

_EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
_BENCH_DIR = _EXAMPLES_DIR / "benchmarks"
for _p in (_EXAMPLES_DIR, _BENCH_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_dataset  # noqa: E402
import bench_throughput  # noqa: E402
import dynamic_surgical_trainer  # noqa: E402


def _write_dummy_rgb(path: Path, width: int, height: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    img = np.stack(
        [
            (xx / max(width - 1, 1)) * 200.0 + rng.uniform(0, 20, size=(height, width)),
            (yy / max(height - 1, 1)) * 200.0 + rng.uniform(0, 20, size=(height, width)),
            np.full((height, width), 120.0, dtype=np.float32),
        ],
        axis=-1,
    )
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


def _write_colmap_binary_scene(
    root: Path,
    cameras: list[tuple[int, int, int, int, tuple[float, ...]]],
    images: list[tuple[int, tuple[float, ...], tuple[float, ...], int, str]],
    points: list[
        tuple[int, tuple[float, float, float], tuple[int, int, int], list[tuple[int, int]]]
    ],
) -> None:
    (root / "images").mkdir(parents=True, exist_ok=True)
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)

    with (sparse / "cameras.bin").open("wb") as fid:
        fid.write(struct.pack("<Q", len(cameras)))
        for cid, model_id, w, h, params in cameras:
            fid.write(struct.pack("<iiQQ", cid, model_id, w, h))
            fid.write(struct.pack("<" + "d" * len(params), *params))

    with (sparse / "images.bin").open("wb") as fid:
        fid.write(struct.pack("<Q", len(images)))
        for img_id, qvec, tvec, cid, name in images:
            fid.write(struct.pack("<idddddddi", img_id, *qvec, *tvec, cid))
            fid.write(name.encode("utf-8") + b"\0")
            fid.write(struct.pack("<Q", 0))

    with (sparse / "points3D.bin").open("wb") as fid:
        fid.write(struct.pack("<Q", len(points)))
        for pid, xyz, rgb, track in points:
            fid.write(struct.pack("<QdddBBBd", pid, *xyz, *rgb, 0.25))
            fid.write(struct.pack("<Q", len(track)))
            for img_id, pt2d_idx in track:
                fid.write(struct.pack("<ii", img_id, pt2d_idx))


@pytest.mark.parametrize(
    "model_id,model_name,params,expected_cam_model",
    [
        (0, "SIMPLE_PINHOLE", (48.0, 24.0, 16.0), "pinhole"),
        (1, "PINHOLE", (48.0, 50.0, 24.0, 16.0), "pinhole"),
        (2, "SIMPLE_RADIAL", (48.0, 24.0, 16.0, -0.05), "pinhole"),
        (3, "RADIAL", (48.0, 24.0, 16.0, -0.04, 0.01), "pinhole"),
        (4, "OPENCV", (48.0, 50.0, 24.0, 16.0, -0.04, 0.01, 0.001, -0.001), "pinhole"),
        (5, "OPENCV_FISHEYE", (36.0, 36.0, 24.0, 16.0, -0.02, 0.005, 0.0, 0.0), "fisheye"),
        (
            6,
            "FULL_OPENCV",
            (48.0, 50.0, 24.0, 16.0, -0.03, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "pinhole",
        ),
    ],
)
def test_colmap_all_camera_models_txt_and_bin_and_undistort(
    tmp_path: Path,
    model_id: int,
    model_name: str,
    params: tuple[float, ...],
    expected_cam_model: str,
):
    w, h = 48, 32
    # Binary scene
    bin_dir = tmp_path / f"bin_{model_name}"
    _write_colmap_binary_scene(
        bin_dir,
        cameras=[(1, model_id, w, h, params)],
        images=[(1, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 3.0), 1, "img_0.png")],
        points=[(1, (0.0, 0.0, 0.0), (128, 128, 128), [(1, 0)])],
    )
    _write_dummy_rgb(bin_dir / "images" / "img_0.png", w, h, seed=model_id)

    # Text scene
    txt_dir = tmp_path / f"txt_{model_name}"
    (txt_dir / "images").mkdir(parents=True)
    (txt_dir / "sparse" / "0").mkdir(parents=True)
    _write_dummy_rgb(txt_dir / "images" / "img_0.png", w, h, seed=model_id)
    p_str = " ".join(str(x) for x in params)
    (txt_dir / "sparse" / "0" / "cameras.txt").write_text(f"1 {model_name} {w} {h} {p_str}\n")
    (txt_dir / "sparse" / "0" / "images.txt").write_text("1 1 0 0 0 0 0 3 1 img_0.png\n\n")
    (txt_dir / "sparse" / "0" / "points3D.txt").write_text("1 0 0 0 128 128 128 0.2 1 0\n")

    frames_bin = load_colmap_binary(bin_dir, undistort=False)
    frames_txt = load_colmap_text(txt_dir, undistort=False)
    assert len(frames_bin) == 1 and len(frames_txt) == 1
    assert frames_bin[0].camera.camera_model == expected_cam_model
    assert frames_txt[0].camera.camera_model == expected_cam_model
    assert frames_bin[0].camera.colmap_model == model_name
    np.testing.assert_allclose(frames_bin[0].camera.K, frames_txt[0].camera.K, atol=1e-5)

    # Parser with undistortion=True must produce pinhole cameras & valid decoded images
    parser_u = ColmapParser(bin_dir, factor=1, normalize=False, test_every=8, undistort=True)
    ds_u = ColmapDataset(parser_u, split="all")
    sample = ds_u[0]
    assert sample["camera_model"] == "pinhole"
    assert sample["image"].shape[:2] == (parser_u.imsize_dict[1][1], parser_u.imsize_dict[1][0])
    assert sample["image"].shape[2] == 3
    assert np.all(np.isfinite(sample["image"]))

    # Direct compute_undistort_maps sanity on identity distortion
    mapx, mapy, K_u, roi, mask = compute_undistort_maps(
        frames_bin[0].camera.K, w, h, "pinhole", None, None
    )
    assert roi == (0, 0, w, h) and mask is None
    np.testing.assert_allclose(K_u, frames_bin[0].camera.K, atol=1e-6)
    assert mapx.shape == (h, w) and mapy.shape == (h, w)


def test_colmap_points_and_the_images_that_see_them(tmp_path: Path):
    tracks = {12: [(2, 0), (5, 1)], 7: [(5, 0)], 30: [], 9: [(5, 2), (2, 3), (5, 4)]}
    rng = np.random.default_rng(3)
    xyz, rgb = rng.normal(size=(4, 3)), rng.integers(0, 256, (4, 3))
    points = [(p, xyz[i], rgb[i], track) for i, (p, track) in enumerate(tracks.items())]
    names = {2: "a.png", 5: "b.png", 8: "c.png"}
    pose = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 3.0)
    _write_colmap_binary_scene(
        tmp_path,
        [(1, 1, 48, 32, (48.0, 50.0, 24.0, 16.0))],
        [(i, *pose, 1, name) for i, name in names.items()],
        points,
    )
    for name in names.values():
        _write_dummy_rgb(tmp_path / "images" / name, 48, 32, seed=0)
    sparse = tmp_path / "sparse" / "0"

    def check() -> None:
        parser = ColmapParser(tmp_path, normalize=False)
        np.testing.assert_allclose(parser.points, xyz, rtol=1e-6)
        np.testing.assert_array_equal(parser.points_rgb, rgb)
        np.testing.assert_allclose(parser.points_err, 0.25)
        seen = {name: x.tolist() for name, x in parser.point_indices.items()}
        assert seen == {"a.png": [0, 3], "b.png": [0, 1, 3, 3], "c.png": []}

    check()
    data = (sparse / "points3D.bin").read_bytes()
    for size in (4, 30, len(data) - 1):
        (sparse / "points3D.bin").write_bytes(data[:size])
        with pytest.raises(ValueError, match="truncated COLMAP points3D.bin"):
            ColmapParser(tmp_path)
    (sparse / "points3D.bin").unlink()
    lines = [
        " ".join(map(str, (p, *x.tolist(), *c.tolist(), 0.25, *itertools.chain(*track))))
        for p, x, c, track in points
    ]
    (sparse / "points3D.txt").write_text("\n".join(["# comment", *lines]))
    check()
    (sparse / "points3D.txt").unlink()
    assert ColmapParser(tmp_path).points.shape == (0, 3)


@pytest.mark.parametrize(
    "model,params,x",
    [
        (2, (100, 100, 80, 0.2), 0.7 * (1 + 0.2 * 0.7**2)),
        (4, (100, 100, 100, 80, 0, 0, 0, 0.1), 0.7 + 0.3 * 0.7**2),
        (5, (100, 100, 100, 80, 0, 0, 0, 0), math.atan(0.7)),
    ],
)
def test_colmap_sparse_depths_use_native_camera(tmp_path: Path, model, params, x):
    _write_colmap_binary_scene(
        tmp_path,
        [(1, model, 200, 160, params)],
        [(1, (1, 0, 0, 0), (0, 0, 0), 1, "frame.png")],
        [(1, (1.4, 0, 2), (10, 20, 30), [(1, 0)])],
    )
    _write_dummy_rgb(tmp_path / "images" / "frame.png", 200, 160)
    parser = ColmapParser(tmp_path, normalize=False, undistort=False)
    uv, depths = parser.project_sparse_depths(0)
    np.testing.assert_allclose(uv, [[100 + 100 * x, 80]], atol=1e-4)
    np.testing.assert_array_equal(depths, [2])


@pytest.mark.parametrize("factor,size,focal", [(1, (100, 50), 90.0), (2, (50, 25), 45.0)])
def test_colmap_parser_uses_the_size_of_the_image_files(tmp_path: Path, factor, size, focal):
    # Tanks and Temples: the reconstruction was computed on images of twice the size.
    _write_colmap_binary_scene(
        tmp_path,
        [(1, 1, 200, 100, (180, 180, 100, 50))],
        [(1, (1, 0, 0, 0), (0, 0, 0), 1, "frame.png")],
        [(1, (0, 0, 2), (10, 20, 30), [(1, 0)])],
    )
    _write_dummy_rgb(tmp_path / "images" / "frame.png", 100, 50)
    parser = ColmapParser(tmp_path, factor=factor)
    assert parser.imsize_dict[1] == size
    np.testing.assert_allclose(parser.Ks_dict[1][:2, :2], np.diag([focal, focal]))
    assert ColmapDataset(parser, split="all").to_frames()[0].load_rgb().shape[:2] == size[::-1]


def _write_distorted_scene(root: Path, num_images: int = 3) -> None:
    """Images of one SIMPLE_RADIAL camera in ``images`` and, at a quarter of the size, ``images_4``."""
    pose = ((1, 0, 0, 0), (0, 0, 0), 1)
    _write_colmap_binary_scene(
        root,
        [(1, 2, 400, 200, (360, 200, 100, 0.05))],
        [(i + 1, *pose, f"im{i}.png") for i in range(num_images)],
        [(1, (0, 0, 2), (10, 20, 30), [(1, 0)])],
    )
    (root / "images_4").mkdir()
    for i in range(num_images):
        _write_dummy_rgb(root / "images" / f"im{i}.png", 400, 200, seed=i)
        _write_dummy_rgb(root / "images_4" / f"im{i}.png", 100, 50, seed=i)


def test_images_of_a_camera_share_its_undistortion_maps(tmp_path: Path):
    _write_distorted_scene(tmp_path)
    for frames in (
        load_colmap(tmp_path, undistort=True),
        load_colmap_images(tmp_path, undistort=True),
    ):
        maps = frames[0].undistort_maps
        assert maps is not None and maps[0].shape == (200, 400)
        for frame in frames[1:]:
            assert frame.undistort_maps is not None
            assert frame.undistort_maps[0] is maps[0] and frame.undistort_maps[1] is maps[1]
            assert frame.mask is frames[0].mask


def test_undistorted_images_keep_the_size_of_a_downsampled_folder(tmp_path: Path):
    _write_distorted_scene(tmp_path)
    parser = ColmapParser(tmp_path, factor=4, undistort=True)
    frame = load_colmap_images(tmp_path, "images_4", undistort=True)[0]
    # The loader trained on images_4 upsampled to the 400 x 200 pixels of the reconstruction.
    assert (frame.camera.width, frame.camera.height) == parser.imsize_dict[1] == (98, 48)
    np.testing.assert_allclose(frame.camera.K, parser.Ks_dict[1], rtol=1e-6)
    want = ColmapDataset(parser, split="all").to_frames()[0].load_rgb()
    np.testing.assert_array_equal(frame.load_rgb(), want)


def test_colmap_parser_finds_downsampled_images_with_another_suffix(tmp_path: Path):
    _write_distorted_scene(tmp_path)
    for path in (tmp_path / "images_4").iterdir():
        path.rename(path.with_suffix(".PNG"))
    (tmp_path / "images_4" / "im0.txt").write_text("not an image")
    parser = ColmapParser(tmp_path, factor=4)
    assert parser.image_paths[0] == tmp_path / "images_4" / "im0.PNG"
    assert parser.imsize_dict[1] == (98, 48)

    (tmp_path / "images_4" / "im1.PNG").unlink()
    with pytest.raises(FileNotFoundError, match=r"im1\.png"):
        ColmapParser(tmp_path, factor=4)


def test_interrupted_png_conversion_is_repeated(tmp_path: Path, monkeypatch):
    pose = ((1, 0, 0, 0), (0, 0, 0), 1)
    _write_colmap_binary_scene(
        tmp_path,
        [(1, 1, 40, 20, (36, 36, 20, 10))],
        [(i + 1, *pose, f"im{i}.jpg") for i in range(3)],
        [],
    )
    (tmp_path / "images_2").mkdir()
    for i in range(3):
        _write_dummy_rgb(tmp_path / "images" / f"im{i}.jpg", 40, 20, seed=i)
        _write_dummy_rgb(tmp_path / "images_2" / f"im{i}.jpg", 20, 10, seed=i)

    save, calls = Image.Image.save, []

    def interrupted(self, path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt
        save(self, path, *args, **kwargs)

    with monkeypatch.context() as patch_save, pytest.raises(KeyboardInterrupt):
        patch_save.setattr(Image.Image, "save", interrupted)
        ColmapParser(tmp_path, factor=2)
    parser = ColmapParser(tmp_path, factor=2)
    assert parser.image_paths == [tmp_path / "images_2_png" / f"im{i}.png" for i in range(3)]
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("images_2_png")) == [
        "images_2_png"
    ]


def test_text_model_without_the_last_blank_line(tmp_path: Path):
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    (sparse / "cameras.txt").write_text("1 PINHOLE 40 20 36 36 20 10\n")
    header = "{} 1 0 0 0 0 0 3 1 im{}.png\n"
    images = sparse / "images.txt"
    images.write_text(header.format(1, 0) + "\n" + header.format(2, 1))
    assert [f.image_path.name for f in load_colmap(tmp_path)] == ["im0.png", "im1.png"]
    # Without the line of the first image, the second image cannot be told from its points.
    images.write_text(header.format(1, 0) + header.format(2, 1) + "\n")
    with pytest.raises(ValueError, match="two lines per image"):
        load_colmap(tmp_path)


def test_colmap_parser_normalize_splits_and_sparse_depths(tmp_path: Path):
    scene_dir = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn", num_views=12, width=48, height=48, num_gt_splats=40, seed=5
    )
    parser = ColmapParser(scene_dir, factor=1, normalize=True, test_every=4, undistort=True)
    assert parser.transform.shape == (4, 4)
    assert not np.allclose(parser.transform, np.eye(4))
    assert parser.scene_scale > 0.0

    ds_train = ColmapDataset(parser, split="train", load_depths=True)
    ds_val = ColmapDataset(parser, split="val", load_depths=False)
    ds_all = ColmapDataset(parser, split="all")
    assert len(ds_train) == 9
    assert len(ds_val) == 3
    assert len(ds_all) == 12

    s0 = ds_train[0]
    assert s0["points"].ndim == 2 and s0["points"].shape[1] == 2
    assert s0["depths"].ndim == 1 and s0["depths"].shape[0] == s0["points"].shape[0]
    assert s0["depths"].shape[0] > 0
    assert np.all(s0["depths"] > 0.0)
    assert np.all((s0["points"][:, 0] >= 0.0) & (s0["points"][:, 0] < 48.0))
    assert np.all((s0["points"][:, 1] >= 0.0) & (s0["points"][:, 1] < 48.0))

    frames = ds_train.to_frames()
    assert len(frames) == 9
    assert frames[0].depth_points is not None and frames[0].depth_values is not None

    options = ["--normalize", "--test-every", "4", "--depth-loss", "--resolution", "2"]
    with patch.object(_cli, "train_and_evaluate") as run:
        main([str(scene_dir), *options, "--eval-steps", "100", "--no-compilation-cache"])
    assert run.call_args.kwargs["eval_steps"] == (100, 30_000)
    resized = run.call_args.args[0][0]
    assert resized.load_rgb().shape == (24, 24, 3)
    assert run.call_args.kwargs["val_frames"][0].camera.width == 24
    np.testing.assert_allclose(resized.camera.K[:2], frames[0].camera.K[:2] / 2)
    np.testing.assert_allclose(resized.depth_points, frames[0].depth_points / 2)


def test_train_command_saves_steps_and_resumes_in_the_same_frame(tmp_path: Path):
    scene = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn", num_views=4, width=32, height=32, num_gt_splats=16, seed=5
    )
    ckpts = tmp_path / "ckpts"
    common = [str(scene), "--checkpoint-dir", str(ckpts), "--output", str(tmp_path / "out.ply")]
    common += ["--num-workers", "0", "--no-compilation-cache"]
    main([*common, "--normalize", "--steps", "3", "--save-steps", "1", "2"])
    assert sorted(p.name for p in ckpts.iterdir()) == ["step_000001", "step_000002", "step_000003"]
    assert (tmp_path / "out.ply").stat().st_size > 0

    # Without --normalize the cameras are in another frame than the Gaussians of the checkpoint.
    resume = ["--resume-from", str(ckpts / "step_000001"), "--steps", "4"]
    with pytest.raises(ValueError, match="normalize"):
        main([*common, *resume])
    assert not (ckpts / "step_000004").exists()
    main([*common, *resume, "--normalize"])
    assert _checkpoint._read(ckpts / "step_000004")["step"] == 3


def _config_of_the_command(*options: str) -> TrainConfig:
    """Settings that ``splatax-train`` passes to the training."""
    with (
        patch.object(_cli, "load_colmap_images"),
        patch.object(_cli, "load_colmap_points", return_value=(None, None)),
        patch.object(_cli, "train_and_evaluate") as run,
    ):
        main(["scene", "--no-compilation-cache", *options])
    return run.call_args.args[3]


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], (0.1, 1.0, 0.0, 0.0)),
        (["--strategy", "mcmc", "--cap-max", "5000"], (0.5, 0.1, 0.01, 0.01)),
        (["--init-scale", "0.7", "--strategy", "mcmc"], (0.5, 0.7, 0.01, 0.01)),
    ],
)
def test_train_command_uses_the_settings_of_the_strategy(options, expected):
    config = _config_of_the_command(*options)
    assert (
        config.init_opacity,
        config.init_scale,
        config.opacity_reg,
        config.scale_reg,
    ) == expected
    assert config.means_lr_final == 1.6e-6
    if "--cap-max" in options:
        assert config.strategy == MCMCStrategy(cap_max=5000)


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], {"seed": 42, "sh_degree": 3, "grow_grad2d": 0.0002, "prune_opa": 0.005}),
        (
            ["--seed", "7", "--sh-degree", "1", "--prune-opa", "0.05"],
            {"seed": 7, "sh_degree": 1, "prune_opa": 0.05},
        ),
        (["--absgrad", "--antialiased"], {"grow_grad2d": 0.0006, "antialiased": True}),
        (["--absgrad", "--grow-grad2d", "0.0008"], {"absgrad": True, "grow_grad2d": 0.0008}),
        (
            ["--mode", "2dgs", "--normal-loss-weight", "0.05", "--dist-loss-weight", "0.01"],
            {"normal_loss_weight": 0.05, "normal_start_iter": 7000}
            | {"dist_loss_weight": 0.01, "dist_start_iter": 3000, "prune_opa": 0.05},
        ),
        (["--mode", "2dgs", "--prune-opa", "0.01"], {"method": "2dgs", "prune_opa": 0.01}),
        (
            ["--normal-start-iter", "10", "--dist-start-iter", "20"],
            {"normal_loss_weight": 0.0, "normal_start_iter": 10, "dist_start_iter": 20},
        ),
        (
            [
                "--batch-schedule",
                "400:4,800:2",
                "--ssim-lambda",
                "0.5",
                "--ssim-window",
                "5",
                "--l2-lambda",
                "2.5",
                "--min-transmittance",
                "1e-3",
                "--tile-size",
                "8",
                "--lpips-net",
                "vgg",
                "--eval-color-correct",
            ],
            {
                "batch_schedule": ((400, 4), (800, 2)),
                "ssim_lambda": 0.5,
                "ssim_window": 5,
                "l2_lambda": 2.5,
                "min_transmittance": 1e-3,
                "tile_size": 8,
                "lpips_net": "vgg",
                "eval_color_correct": True,
            },
        ),
    ],
)
def test_train_command_passes_its_options_to_the_config(options, expected):
    config = _config_of_the_command(*options)
    values = vars(config.strategy) | vars(config)
    assert {name: values[name] for name in expected} == expected


def test_parse_batch_schedule_and_fast_overrides(tmp_path: Path, capsys):
    """``parse_batch_schedule_arg`` validates inputs and CLI overrides ``--strategy fast``."""
    from splatax.train import parse_batch_schedule_arg

    assert parse_batch_schedule_arg("") == ()
    assert parse_batch_schedule_arg(" 800:4, 400:2 ") == ((400, 2), (800, 4))
    with pytest.raises(ValueError, match="expected 'until_step:num_images'"):
        parse_batch_schedule_arg("bad")
    with pytest.raises(ValueError, match="must be integers"):
        parse_batch_schedule_arg("100:two")
    with pytest.raises(ValueError, match="until_step >= 0 and num_images >= 1"):
        parse_batch_schedule_arg("100:0")

    # Fast preset defaults stay intact when omitted and can be overridden individually.
    cfg = _config_of_the_command(
        "--strategy",
        "fast",
        "--batch-schedule",
        "",
        "--min-transmittance",
        "2e-3",
        "--l2-lambda",
        "1.5",
        "--ssim-window",
        "7",
        "--ssim-lambda",
        "0.4",
    )
    assert cfg.batch_schedule == ()
    assert cfg.min_transmittance == pytest.approx(2e-3)
    assert cfg.l2_lambda == pytest.approx(1.5)
    assert cfg.ssim_window == 7
    assert cfg.ssim_lambda == pytest.approx(0.4)

    with pytest.raises(SystemExit):
        main([str(tmp_path), "--batch-schedule", "100:0"])
    assert "batch_schedule" in capsys.readouterr().err


def test_settings_of_a_fast_training():
    """``--strategy fast`` uses ``TrainConfig.fast``, except for the options that are given."""
    others = {"normalize": False, "normal_start_iter": 7000, "dist_start_iter": 3000}
    assert _config_of_the_command("--strategy", "fast") == TrainConfig.fast(**others)
    options = ["--steps", "500", "--grow-grad2d", "0.001", "--cap-max", "5000", "--seed", "1"]
    config = _config_of_the_command("--strategy", "fast", *options, "--init-opacity", "0.3")
    fast = TrainConfig.fast(500)
    strategy = dataclasses.replace(fast.strategy, grow_grad2d=0.001, cap_max=5000)
    assert config == dataclasses.replace(
        fast, strategy=strategy, seed=1, init_opacity=0.3, **others
    )
    config = _config_of_the_command("--strategy", "fast", "--resolution-schedule", "100:2")
    assert config.resolution_schedule == ((100, 2),) and config.max_steps == 1000

    # All points in time scale with the number of steps.
    assert fast.batch_schedule == ((400, 4), (500, 2)) and fast.sh_degree_interval == 100
    assert fast.resolution_schedule == ((200, 4), (300, 2))
    assert fast.strategy.refine_every == 20 and fast.strategy.prune_every == 100
    steps = [s for s in range(1000) if TrainConfig.fast().strategy.refines_at(s)]
    assert steps == list(range(80, 700, 40))
    tiny = TrainConfig.fast(3)
    assert tiny.strategy.prune_every % tiny.strategy.refine_every == 0


def test_train_command_rejects_antialiasing_that_would_have_no_effect(tmp_path: Path, capsys):
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--mode", "2dgs", "--antialiased"])
    assert "--antialiased requires --mode 3dgs" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options,width",
    [
        ([], 1600),
        (["--normalize"], 1600),
        (["--test-every", "2"], 1600),
        (["--depth-loss"], 1600),
        (["--normalize", "--resolution", "1"], 1700),
        (["--factor", "1"], 1700),
        (["--factor", "2"], 850),
    ],
)
def test_train_command_limits_the_image_width_with_every_option(tmp_path: Path, options, width):
    scene = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn", num_views=4, width=1700, height=32, num_gt_splats=16, seed=5
    )
    with patch.object(_cli, "train_and_evaluate") as run:
        main([str(scene), "--no-compilation-cache", *options])
    frames = [*run.call_args.args[0], *run.call_args.kwargs["val_frames"]]
    assert len(frames) == 4
    for frame in frames:
        assert frame.camera.width == frame.load_rgb().shape[1] == width


@pytest.mark.parametrize("radius,expected", [(5.0, 5.5), (0.05, 0.055), (0.0, 1.0)])
def test_scene_scale_follows_from_the_cameras(radius: float, expected: float):
    """1.1 times the largest distance of a camera from their mean, in any unit of length."""
    frames = []
    for angle in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False):
        pose = np.eye(4)
        pose[:2, 3] = radius * np.cos(angle), radius * np.sin(angle)
        frames.append(Frame(Path("unused.png"), ColmapCamera(pose, 20.0, 20.0, 8.0, 8.0, 16, 16)))
    points = np.random.default_rng(0).uniform(size=(8, 3))
    config = TrainConfig(max_steps=0, sh_degree=0)
    state, _ = train_and_evaluate(frames, points, points, config)
    assert state.scene_scale == pytest.approx(expected)


@pytest.mark.parametrize("method", ["2dgs", "3dgut"])
def test_antialiasing_needs_3dgs(method: str):
    with pytest.raises(ValueError, match="antialiased=True requires method='3dgs'"):
        TrainConfig(method=method, strategy=MCMCStrategy(), antialiased=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("strategy", [DefaultStrategy(), MCMCStrategy()], ids=["default", "mcmc"])
def test_resumed_run_keeps_its_scene_scale(tmp_path: Path, strategy):
    """The learning rate of the positions, the depth loss and the strategy use the same scale."""
    gaussians, batch = small_scene(8, sh_degree=0)
    batch = batch._replace(
        depth_points=jnp.array([[[24.0, 20.0]]]), depth_values=jnp.array([[1.0]])
    )
    config = TrainConfig(sh_degree=0, strategy=strategy, means_lr_final=1.6e-6, depth_loss=True)
    states = [create_state(gaussians, config, scene_scale=scale) for scale in (3.0, 1.0)]
    path = save_checkpoint(tmp_path / "ckpt", states[0])
    original, resumed = states[0], load_checkpoint(path, states[1])
    assert resumed.scene_scale == 3.0
    results = [run_steps(state, batch, range(3)) for state in (original, resumed, states[1])]
    np.testing.assert_allclose(results[1][1], results[0][1], rtol=1e-5)
    assert results[2][1][0] < results[0][1][0] - 1e-3  # The depth loss has the other scale.
    np.testing.assert_allclose(results[1][0].params.means, results[0][0].params.means, atol=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"method": "2dgs", "normal_loss_weight": 0.05},
        {"method": "3dgut", "strategy": MCMCStrategy(noise_lr=0.0)},
        {"post_processing": "ppisp", "pose_opt": True},
        {"tile_bwd_keep_ratio": 0.5},
        {"resolution_schedule": ((10, 2),)},
    ],
    ids=["3dgs", "2dgs", "3dgut", "aux", "tile-sampling", "half-size"],
)
def test_training_leaves_out_masked_pixels(options):
    """The target at masked pixels and the Gaussians in front of them have no effect."""
    x = jnp.array([-0.7, -0.6, 0.6, 0.7])
    points = jnp.stack([x, jnp.zeros(4), jnp.full(4, 2.0)], axis=-1)
    gaussians = Gaussians.from_points(points, jnp.full((4, 3), 0.5), sh_degree=0, scale=0.05)
    K = jnp.array([[[40.0, 0.0, 24.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]])
    cameras = Cameras(jnp.eye(4)[None], K, 48, 32)
    mask = jnp.ones((1, 32, 48), dtype=bool).at[..., :23].set(False)
    target = jax.random.uniform(jax.random.key(0), (1, 32, 48, 3))
    runs = []
    for value in (0.0, 1.0):
        batch = Batch(cameras, jnp.where(mask[..., None], target, value), mask=mask)
        state = create_state(gaussians, TrainConfig(sh_degree=0, **options))
        state, losses = run_steps(state, batch, range(3))
        change = jnp.abs(state.gaussians.sh0 - gaussians.sh0).max(axis=(1, 2))
        assert (change[:2] == 0).all() and (change[2:] > 0).all()
        runs.append(losses)
    assert runs[0] == pytest.approx(runs[1], rel=1e-5)


def test_training_step_requires_a_mask_of_the_size_of_the_image():
    gaussians, batch = small_scene(4, sh_degree=0, size=(16, 16))
    state = create_state(gaussians, TrainConfig(sh_degree=0))
    with pytest.raises(ValueError, match=r"mask has the shape \(1, 16, 8\)"):
        train_step(state, batch._replace(mask=jnp.ones((1, 16, 8), dtype=bool)))


def _undistorted_images_of_a_white_wall(root: Path, resolution: int = 1) -> list[Frame]:
    """The corners of the images are not in the photos."""
    pose = (1, 0, 0, 0)
    _write_colmap_binary_scene(
        root,
        [(1, 2, 64, 48, (50, 32, 24, 0.3))],
        [(i + 1, pose, (0.1 * i - 0.1, 0, 0), 1, f"im{i}.png") for i in range(3)],
        [(1, (0, 0, 2), (255, 255, 255), [(1, 0)])],
    )
    for i in range(3):
        Image.new("RGB", (64, 48), "white").save(root / "images" / f"im{i}.png")
    return load_colmap_images(root, resolution=resolution, undistort=True)


@pytest.mark.parametrize("resolution", [1, 2, 40])
def test_mask_keeps_only_pixels_of_the_photo(tmp_path: Path, resolution: int):
    frames = _undistorted_images_of_a_white_wall(tmp_path, resolution)
    mask = frames[0].mask
    assert mask is not None and 0.02 < 1.0 - mask.mean() < 0.2
    assert all(frame.mask is mask for frame in frames)
    assert (frames[0].load_rgb()[mask] > 250).all()


def test_undistorted_border_is_not_trained_as_black(tmp_path: Path):
    frames = _undistorted_images_of_a_white_wall(tmp_path)
    x, y = np.meshgrid(np.linspace(-1.6, 1.6, 24), np.linspace(-1.2, 1.2, 18))
    points = jnp.asarray(np.stack([x.ravel(), y.ravel(), np.full(x.size, 2.0)], axis=-1))
    config = TrainConfig(max_steps=100, sh_degree=0, num_workers=0)
    state, _ = train_and_evaluate(frames, points, jnp.ones_like(points), config)
    corners = state.gaussians.sh0[jnp.array([0, 23, -24, -1])]
    assert (corners > 0.5 / SH_C0 - 1e-3).all()
    assert evaluate(state, frames)["psnr"] > 30.0


def test_images_with_and_without_a_mask_share_a_training_step(tmp_path: Path, monkeypatch):
    steps = record_compiled_steps(monkeypatch)
    Image.new("RGB", (30, 32), "white").save(tmp_path / "image.png")
    camera = ColmapCamera(np.eye(4, dtype=np.float32), 30.0, 30.0, 15.0, 16.0, 30, 32)
    masks = [np.tri(32, 30, dtype=bool), None, np.tri(32, 30, dtype=bool)]
    frames = [Frame(tmp_path / "image.png", camera, mask=mask) for mask in masks]
    points = jnp.array([[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]])
    config = TrainConfig(max_steps=6, sh_degree=0, num_workers=0)
    train_and_evaluate(frames, points, points, config)
    assert [step._jitted._cache_size() for step in steps.values()] == [1]


def test_view_command_starts_at_the_first_camera_of_a_normalized_model(tmp_path: Path):
    from splatax import viewer

    scene = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn", num_views=4, width=32, height=32, num_gt_splats=16, seed=5
    )
    parser = ColmapParser(scene, normalize=True)
    with (
        patch.object(viewer, "load_ply", return_value=SimpleNamespace(means=parser.points)),
        patch.object(viewer, "SplatViewRenderer"),
        patch.object(viewer.viser, "ViserServer"),
        patch.object(viewer, "Viewer") as view,
    ):
        viewer.main(["model.ply", "--scene", str(scene), "--normalize"])
    position, look_at, _, _ = view.call_args.args[2]
    np.testing.assert_allclose(position, parser.camtoworlds[0][:3, 3], atol=1e-5)
    direction = (look_at - position) / np.linalg.norm(look_at - position)
    np.testing.assert_allclose(direction, parser.camtoworlds[0][:3, 2], atol=1e-5)


def test_endonerf_parser_dataset_and_dynamic_surgical_trainer(tmp_path: Path):
    endo_dir = tmp_path / "endonerf_sample"
    for sub in ("images", "depth", "masks"):
        (endo_dir / sub).mkdir(parents=True)

    n_frames, H, W = 6, 32, 32
    focal = 36.0
    poses_bounds = np.zeros((n_frames, 17), dtype=np.float32)
    for i in range(n_frames):
        # LLFF 3x4 pose [down, right, back | t]
        c2w_llff = np.array(
            [
                [0.0, 1.0, 0.0, 0.05 * i],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -2.5],
            ],
            dtype=np.float32,
        )
        hwf = np.array([[H], [W], [focal]], dtype=np.float32)
        poses_bounds[i, :15] = np.concatenate([c2w_llff, hwf], axis=1).reshape(-1)
        poses_bounds[i, 15:] = [0.5, 5.0]

        _write_dummy_rgb(endo_dir / "images" / f"{i:06d}.png", W, H, seed=i)
        depth_u8 = np.full((H, W), 3, dtype=np.uint8)
        Image.fromarray(depth_u8).save(endo_dir / "depth" / f"{i:06d}.png")
        # On-disk: 255 = tool (bottom-right), 0 = tissue
        mask_u8 = np.zeros((H, W), dtype=np.uint8)
        mask_u8[24:, 24:] = 255
        Image.fromarray(mask_u8).save(endo_dir / "masks" / f"{i:06d}.png")

    np.save(endo_dir / "poses_bounds.npy", poses_bounds)

    # SCARED stub must raise NotImplementedError
    with pytest.raises(NotImplementedError):
        EndoNeRFParser(endo_dir, dataset_type="scared")

    parser = EndoNeRFParser(endo_dir, dataset_type="endonerf", test_every=3)
    assert parser.height == H and parser.width == W and abs(parser.focal - focal) < 1e-5
    assert parser.test_idxs == [1, 4]
    assert parser.train_idxs == [0, 2, 3, 5]

    ds_train = EndoNeRFDataset(parser, split="train")
    item0 = ds_train[0]
    assert item0["image"].shape == (H, W, 3)
    assert item0["depth"].shape == (H, W)
    # Inverted tissue-include mask: tool region = 0, tissue region = 1
    assert float(item0["mask"][0, 0]) == 1.0
    assert float(item0["mask"][28, 28]) == 0.0

    # Non-binary mask rejected
    bad_dir = tmp_path / "endonerf_bad"
    for sub in ("images", "depth", "masks"):
        (bad_dir / sub).mkdir(parents=True)
    np.save(bad_dir / "poses_bounds.npy", poses_bounds[:1])
    _write_dummy_rgb(bad_dir / "images" / "000000.png", W, H, seed=0)
    Image.fromarray(np.full((H, W), 2, dtype=np.uint8)).save(bad_dir / "depth" / "000000.png")
    Image.fromarray(np.full((H, W), 127, dtype=np.uint8)).save(bad_dir / "masks" / "000000.png")
    with pytest.raises(ValueError, match="binary"):
        EndoNeRFParser(bad_dir)

    # End-to-end dynamic_surgical_trainer on real EndoNeRF directory
    res = dynamic_surgical_trainer.run_dynamic_training(
        dynamic_surgical_trainer.Config(
            data_dir=endo_dir,
            coarse_steps=2,
            fine_steps=2,
            init_max_points=64,
            log_every=10,
        )
    )
    assert math.isfinite(res["loss"]) and res["num_gaussians"] > 0


def test_learning_rate_of_the_positions_decays_without_a_compilation(monkeypatch):
    config = TrainConfig(max_steps=1000, sh_degree=1, means_lr=1.6e-4, means_lr_final=1.6e-6)
    rates = [means_learning_rate(config, 2.0, step) for step in (0, 500, 1000, 2000)]
    np.testing.assert_allclose(rates, [3.2e-4, 3.2e-5, 3.2e-6, 3.2e-6], rtol=1e-6)
    delayed = dataclasses.replace(config, means_lr_delay_steps=100, means_lr_delay_mult=0.01)
    assert means_learning_rate(delayed, 2.0, 0) == pytest.approx(3.2e-6)
    assert means_learning_rate(delayed, 2.0, 100) == means_learning_rate(config, 2.0, 100)
    constant = dataclasses.replace(config, means_lr_final=None)
    assert means_learning_rate(constant, 2.0, 700) == 3.2e-4

    steps = record_compiled_steps(monkeypatch)
    gaussians, batch = small_scene(sh_degree=1)
    changes = []
    for step in (0, 500):
        state, _ = run_steps(create_state(gaussians, config, scene_scale=2.0), batch, [step])
        changes.append(jnp.max(jnp.abs(state.gaussians.means - gaussians.means)))
    bias = [(1.0 - 0.999 ** (s + 1)) ** 0.5 / (1.0 - 0.9 ** (s + 1)) for s in (0, 500)]
    # The first update of Adam is 0.1 / sqrt(0.001) times the learning rate and this correction.
    want = np.multiply(rates[:2], bias) * 0.1 / 0.001**0.5
    np.testing.assert_allclose(changes, want, rtol=5e-3)
    assert [step._jitted._cache_size() for step in steps.values()] == [1]


def test_checkpoint_overwrite_protects_unrelated_files(tmp_path: Path):
    target = tmp_path / "results"
    target.mkdir()
    state = create_state(small_scene(4)[0], TrainConfig(sh_degree=2))
    marker = target / "notes.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        save_checkpoint(target, state)
    assert marker.read_text() == "keep"
    marker.unlink()
    save_checkpoint(target, state)
    with pytest.raises(FileExistsError, match="already exists"):
        save_checkpoint(target, state, overwrite=False)
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        save_checkpoint(target, state)
    assert marker.read_text() == "keep"
    assert load_checkpoint(target, state).step == 0
    with pytest.raises(FileNotFoundError, match="No checkpoint at"):
        load_checkpoint(tmp_path, state)


def test_checkpoint_overwrite_preserves_previous_on_failure(tmp_path: Path):
    path = tmp_path / "run" / "checkpoint"
    state = create_state(small_scene(4)[0], TrainConfig(sh_degree=2))
    save_checkpoint(path, state.replace(step=1))
    with patch("orbax.checkpoint.StandardCheckpointer.save", side_effect=OSError("write failed")):
        with pytest.raises(OSError, match="write failed"):
            save_checkpoint(path, state.replace(step=2))
    assert load_checkpoint(path, state).step == 1

    rename = Path.rename

    def fail_publish(source, target):
        if target == path and not source.name.endswith(".previous"):
            raise OSError("rename failed")
        return rename(source, target)

    with patch.object(Path, "rename", fail_publish):
        with pytest.raises(OSError, match="rename failed"):
            save_checkpoint(path, state.replace(step=2))
    assert load_checkpoint(path, state).step == 1
    save_checkpoint(path, state.replace(step=3))
    assert load_checkpoint(path, state).step == 3
    assert list(path.parent.iterdir()) == [path]


def test_checkpoint_of_other_settings_is_rejected(tmp_path: Path):
    gaussians, batch = small_scene(8)
    config = TrainConfig(sh_degree=2)
    state, _ = train_step(create_state(gaussians, config), batch)
    for name, options, message in (
        ("mcmc", {"strategy": MCMCStrategy()}, "strategy 'mcmc', not 'default'"),
        ("corrections", {"pose_opt": True}, "corrections"),
        ("normalize", {"normalize": True}, "normalize=True"),
    ):
        other = create_state(gaussians, dataclasses.replace(config, **options))
        path = save_checkpoint(tmp_path / name, other)
        here = state
        if name == "normalize":
            here = state.replace(config=dataclasses.replace(config, normalize=False))
        with pytest.raises(ValueError, match=message):
            load_checkpoint(path, here)
    lower = create_state(small_scene(8, sh_degree=1)[0], TrainConfig(sh_degree=1))
    with pytest.raises(ValueError, match="parameters of the checkpoint"):
        load_checkpoint(save_checkpoint(tmp_path / "degree", lower), state)
    # The state that was to be replaced is still good.
    _, metrics = train_step(state, batch)
    assert jnp.isfinite(metrics.loss)


@pytest.mark.parametrize("storage", ["float32", "compact", "rmsprop_row"])
def test_checkpoint_restores_every_array(tmp_path: Path, storage):
    gaussians, batch = small_scene(12)
    config = TrainConfig(
        sh_degree=2,
        sh_degree_interval=1,
        storage=storage,
        strategy=DefaultStrategy(refine_scale2d_stop_iter=100),
    )
    extras = {"label": jnp.arange(12), "feature": jnp.ones((12, 2))}
    state = create_state(gaussians, config, extras=extras)
    state, _ = run_steps(state, batch, range(3))
    path = save_checkpoint(tmp_path / "ckpt", state)
    # The new state only needs to have the same settings.
    resumed = load_checkpoint(path, create_state(jax.tree.map(lambda x: x[:5], gaussians), config))
    assert (resumed.step, resumed.num_gaussians, resumed.stats.num_initial) == (3, 12, 12)
    assert resumed.key == state.key
    want, got = state_arrays(state), state_arrays(resumed)
    assert {"stats.radii", "extras.label", "exp_avg_sq.shN"} <= want.keys() == got.keys()
    for name, x in want.items():
        assert got[name].dtype == x.dtype, name
        np.testing.assert_array_equal(got[name], x, err_msg=name)


@pytest.mark.parametrize("after", ["float32", "compact", "rmsprop_row"])
@pytest.mark.parametrize("before", ["float32", "compact", "rmsprop_row", "v0.1"])
def test_checkpoint_converts_the_storage(tmp_path: Path, before, after):
    """In v0.1, there was also a storage with first moments and one second moment per Gaussian."""

    def moments_of_shN(arrays):
        m, v = (arrays.pop(f"{x}.shN") for x in ("exp_avg", "exp_avg_sq"))
        if v.dtype == np.uint16:
            m, v = unpack_moments(v)
        return np.asarray(m, np.float32), np.asarray(v, np.float32)

    gaussians, batch = small_scene(12)
    # Two steps with degree 0, two with degree 1, and none with degree 2.
    config = TrainConfig(
        sh_degree=2, sh_degree_interval=2, storage="float32" if before == "v0.1" else before
    )
    state, _ = run_steps(create_state(gaussians, config), batch, range(4))
    if before == "v0.1":
        state = up_to_date(state)
        first = state.exp_avg.shN.astype(jnp.bfloat16)
        second = state.exp_avg_sq.shN[:, :3].mean(axis=(1, 2), keepdims=True)
        state = state.replace(
            exp_avg=state.exp_avg.replace(shN=first),
            exp_avg_sq=state.exp_avg_sq.replace(shN=second),
        )
    other = create_state(gaussians, dataclasses.replace(config, storage=after))
    resumed = load_checkpoint(save_checkpoint(tmp_path / "ckpt", state), other)
    arrays = [state_arrays(s) for s in (state, resumed)]
    assert {x.dtype for x in jax.tree.leaves(resumed.gaussians)} == {np.dtype("float32")}
    types = {name: x.dtype for name, x in state_arrays(other).items()}
    assert {name: x.dtype for name, x in arrays[1].items()} == types
    old, new = map(moments_of_shN, arrays)
    for name, x in arrays[1].items():
        # A bfloat16 has 8 bits.
        want = arrays[0][name].astype(np.float32)
        np.testing.assert_allclose(x.astype(np.float32), want, rtol=4e-3, err_msg=name)
    if after == "rmsprop_row":
        assert new[0].size == 0
    elif before == "rmsprop_row":
        assert new[0].shape == gaussians.shN.shape and not np.any(new[0])
    else:
        # The codes of "compact" have 4 steps for each octave.
        rtol, atol = (0.3, 0.01) if after == "compact" != before else (4e-3, 0.0)
        atol *= np.sqrt(old[1]).max()
        np.testing.assert_allclose(new[0], old[0], rtol=rtol, atol=atol)
    want = old[1]
    if after == "rmsprop_row" and before in ("float32", "compact"):
        assert np.any(want[:, :3]) and not np.any(want[:, 3:])
        want = want[:, :3].mean(axis=(1, 2), keepdims=True)
    rtol = 0.07 if after == "compact" != before else 4e-3
    np.testing.assert_allclose(new[1], np.broadcast_to(want, new[1].shape), rtol=rtol)
    _, metrics = train_step(resumed, batch)
    assert jnp.isfinite(metrics.loss)


def test_checkpoint_loads_without_the_device_that_saved_it(tmp_path: Path):
    """For example, a checkpoint of a GPU on a computer without one."""
    code = """
import sys
import jax
from splatax import Gaussians
from splatax.train import TrainConfig, create_state, save_checkpoint
points = jax.device_put(jax.numpy.arange(6.0).reshape(2, 3), jax.devices()[1])
gaussians = Gaussians.from_points(points, points, sh_degree=0)
gaussians = jax.device_put(gaussians, jax.devices()[1])
state = create_state(gaussians, TrainConfig(sh_degree=0))
assert state.params.means.devices() == {jax.devices()[1]}
save_checkpoint(sys.argv[1], state.replace(step=4))
"""
    two_devices = {
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    path = tmp_path / "ckpt"
    subprocess.run([sys.executable, "-c", code, path], env=os.environ | two_devices, check=True)
    state = create_state(small_scene(4, sh_degree=0)[0], TrainConfig(sh_degree=0))
    loaded = load_checkpoint(path, state)
    assert loaded.step == 4
    np.testing.assert_array_equal(loaded.gaussians.means, np.arange(6.0).reshape(2, 3))
    assert loaded.params.means.devices() == state.params.means.devices()


def test_checkpoints_of_older_versions(tmp_path: Path, monkeypatch):
    """They lack some values, and kept the extras in two other places."""
    gaussians, batch = small_scene(8)
    config = TrainConfig(sh_degree=2)
    state, _ = train_step(create_state(gaussians, config), batch)
    file = _checkpoint._read(save_checkpoint(tmp_path / "ckpt", state))
    tags = np.arange(8)
    file["aux"] = {
        "scene": {"params": {"component_index": tags // 4}},
        "signal": {"params": {"tag": tags}},
    }
    file["strategy_scalars"] = {"scene_scale": 2.0}
    file["metadata"] = {"config": {"strategy": "default"}}
    monkeypatch.setattr(_checkpoint, "_read", lambda directory: file | {"aux": dict(file["aux"])})
    resumed = load_checkpoint(tmp_path, create_state(gaussians, config))
    assert (resumed.step, resumed.scene_scale, resumed.stats.num_initial) == (1, 2.0, 8)
    assert resumed.shn_threshold == -1.0 and resumed.pairs[1:] == (0, 0, 0)
    assert resumed.sorted_at == -1
    arrays = state_arrays(resumed)
    np.testing.assert_array_equal(arrays["extras.component_index"], tags // 4)
    np.testing.assert_array_equal(arrays["extras.tag"], tags)
    mcmc = dataclasses.replace(config, strategy=MCMCStrategy())
    with pytest.raises(ValueError, match="strategy 'default', not 'mcmc'"):
        load_checkpoint(tmp_path, create_state(gaussians, mcmc))


@pytest.mark.parametrize("strategy", [DefaultStrategy(), MCMCStrategy()], ids=["default", "mcmc"])
def test_resumed_training_matches_bit_for_bit(tmp_path: Path, strategy):
    gaussians, batch = small_scene(48, seed=123, sh_degree=1, size=(32, 32), focal=48.0)
    # Atomic gradient accumulation would make the two runs drift apart regardless of the
    # checkpoint.
    config = TrainConfig(
        max_steps=10,
        sh_degree=1,
        strategy=strategy,
        means_lr_final=1.6e-5,
        bucket_min_size=64,
        deterministic=True,
    )
    state, _ = run_steps(create_state(gaussians, config), batch, range(3))
    path = save_checkpoint(tmp_path / "ckpt", state)
    resumed = load_checkpoint(path, create_state(jax.tree.map(lambda x: x[:16], gaussians), config))
    assert resumed.step == 3
    results = [run_steps(run, batch, range(3, 6)) for run in (state, resumed)]
    assert results[0][1] == results[1][1]
    want, got = (state_arrays(run) for run, _ in results)
    for name, x in want.items():
        np.testing.assert_array_equal(got[name], x, err_msg=name)


def test_metrics_psnr_ssim_lpips_and_evaluate(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(77)
    img = jnp.asarray(rng.uniform(0.1, 0.9, size=(32, 32, 3)), dtype=jnp.float32)
    noisy_small = jnp.clip(
        img + jnp.asarray(rng.normal(0.0, 0.03, img.shape), jnp.float32), 0.0, 1.0
    )
    noisy_large = jnp.clip(
        img + jnp.asarray(rng.normal(0.0, 0.18, img.shape), jnp.float32), 0.0, 1.0
    )

    # Exact identity properties
    assert float(psnr(img, img)) >= 99.0
    assert abs(float(ssim(img, img)) - 1.0) < 1e-5
    for net in ("alex", "vgg"):
        d0 = float(lpips(img, img, net=net))  # type: ignore[arg-type]
        d1 = float(lpips(img, noisy_small, net=net))  # type: ignore[arg-type]
        d2 = float(lpips(img, noisy_large, net=net))  # type: ignore[arg-type]
        d1_sym = float(lpips(noisy_small, img, net=net))  # type: ignore[arg-type]
        assert d0 == pytest.approx(0.0, abs=1e-6)
        assert abs(d1 - d1_sym) < 1e-6
        assert 0.0 < d1 < d2

    # Smooth differentiability under jax.grad
    g = jax.grad(lambda x: lpips(x, noisy_small, net="alex"))(img)
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.linalg.norm(g)) > 0.0

    # Color-corrected metrics
    shifted = jnp.clip(img * 0.7 + 0.1, 0.0, 1.0)
    m_cc = compute_image_metrics(shifted, img, color_correct=True, lpips_fn=LPIPS("alex"))
    assert m_cc["cc_psnr"] > m_cc["psnr"] + 5.0
    assert m_cc["cc_lpips"] < m_cc["lpips"]

    # Metrics of a state
    img_path = tmp_path / "val.png"
    Image.fromarray(np.clip(np.rint(np.asarray(img) * 255.0), 0, 255).astype(np.uint8)).save(
        img_path
    )
    cam = ColmapCamera(np.eye(4, dtype=np.float32), 64.0, 64.0, 16.0, 16.0, 32, 32)
    state = create_state(small_scene(sh_degree=1)[0], TrainConfig(sh_degree=1))
    frame = Frame(img_path, cam)
    result = evaluate(state, [frame], color_correct=True)
    names = ("psnr", "ssim", "lpips", "render_time_ms")
    assert result.keys() == {*names, "cc_psnr", "cc_ssim", "cc_lpips", "num_frames"} | {
        "num_gaussians"
    }
    assert all(math.isfinite(x) for x in result.values())
    assert result["num_frames"] == 1.0 and result["num_gaussians"] == 73.0
    rgb = render(state.gaussians, cam.to_cameras()).rgb
    want = psnr(jnp.clip(rgb[0], 0.0, 1.0), frame.load_image())
    assert result["psnr"] == pytest.approx(float(want), abs=1e-3)
    with pytest.raises(ValueError, match="frames must not be empty"):
        evaluate(state, [])

    # A compilation during one of the renders does not count.
    clock = iter([0.0, 5.0, 10.0, 10.002, 20.0, 20.004])
    monkeypatch.setattr(_eval, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    assert evaluate(state, [frame] * 3)["render_time_ms"] == pytest.approx(4.0)


#: Settings that keep the Gaussians as they are.
_FIXED = dict.fromkeys(
    ("means_lr", "scales_lr", "quats_lr", "opacities_lr", "sh0_lr", "shN_lr"), 0.0
)


def test_pose_optimization_recovers_perturbed_extrinsics():
    k1, k2, k3 = jax.random.split(jax.random.key(31), 3)
    n = 36
    means = jax.random.uniform(k1, (n, 3), minval=-0.6, maxval=0.6)
    means = means.at[:, 2].set(jax.random.uniform(k2, (n,), minval=1.5, maxval=4.8))
    rgb = jax.random.uniform(k3, (n, 3), minval=0.1, maxval=0.9)
    gaussians = Gaussians.from_points(means, rgb, sh_degree=0, opacity=0.85, scale=1.2)
    K = jnp.array([[[56.0, 0.0, 24.0], [0.0, 56.0, 24.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    right = Cameras(jnp.eye(4)[None], K, 48, 48)
    target = render(gaussians, right).rgb

    # The camera is at another position than that of the image.
    wrong = right.replace(viewmats=right.viewmats.at[0, :2, 3].set(jnp.array([0.18, -0.12])))
    config = TrainConfig(
        max_steps=60, sh_degree=0, pose_opt=True, pose_opt_lr=2.5e-2, pose_opt_reg=0.0, **_FIXED
    )
    state = create_state(gaussians, config)
    state, losses = run_steps(state, Batch(wrong, target), range(55))
    corrected = correct_poses(state.aux.pose_embeds, wrong, jnp.array([0]))
    errors = [
        jnp.linalg.norm((cameras.viewmats - right.viewmats)[0, :3, 3])
        for cameras in (wrong, corrected)
    ]
    assert losses[-1] < losses[0] * 0.35
    assert errors[1] < errors[0] * 0.5
    np.testing.assert_array_equal(state.gaussians.means, gaussians.means)


@pytest.mark.parametrize("post_processing", ["bilateral_grid", "ppisp"])
def test_color_corrections_compensate_a_color_shift(tmp_path: Path, post_processing):
    k1, k2, k3 = jax.random.split(jax.random.key(88), 3)
    n = 32
    points = jax.random.uniform(k1, (n, 3), minval=-0.5, maxval=0.5)
    points = points.at[:, 2].set(jax.random.uniform(k2, (n,), minval=2.5, maxval=3.5))
    rgb = jax.random.uniform(k3, (n, 3), minval=0.2, maxval=0.8)
    gaussians = Gaussians.from_points(points, rgb, sh_degree=0, opacity=0.85, scale=1.3)
    K = jnp.array([[[48.0, 0.0, 20.0], [0.0, 48.0, 20.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    cameras = Cameras(jnp.eye(4)[None], K, 40, 40)

    # The second image and camera have another exposure and tint.
    tint = jnp.array([1.35, 0.85, 0.70], dtype=jnp.float32)
    target = jnp.clip(render(gaussians, cameras).rgb * tint + 0.05, 0.0, 1.0)
    batch = Batch(cameras, target, image_ids=jnp.array([1]), camera_ids=jnp.array([1]))
    config = TrainConfig(
        max_steps=30,
        sh_degree=0,
        post_processing=post_processing,
        bilateral_grid_lr=2e-2,
        bilateral_grid_tv_weight=0.5,
        ppisp_lr=3e-2,
        ppisp_reg_weight=1e-3,
        **_FIXED,
    )
    first = create_state(gaussians, config, num_views=2, num_cameras=2)
    initial = jax.tree.map(np.array, first.aux.post_params)
    state, losses = run_steps(first, batch, range(25))
    assert losses[-1] < losses[0] * 0.45
    for x, before in zip(
        jax.tree.leaves(state.aux.post_params), jax.tree.leaves(initial), strict=True
    ):
        assert jnp.any(x[1] != before[1]) and jnp.all(x[0] == before[0])

    # A checkpoint keeps the corrections and the state of their optimizer.
    path = save_checkpoint(tmp_path / "ckpt", state)
    resumed = load_checkpoint(path, create_state(gaussians, config, num_views=2, num_cameras=2))
    assert resumed.step == 25
    for x, want in zip(jax.tree.leaves(resumed.aux), jax.tree.leaves(state.aux), strict=True):
        np.testing.assert_array_equal(x, want)
    with pytest.raises(ValueError, match=f"parameters of '{post_processing}'"):
        load_checkpoint(path, create_state(gaussians, config, num_views=3, num_cameras=3))


def test_sparse_depth_loss_and_resumed_training(tmp_path: Path):
    scene = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn_depth", num_views=8, width=32, height=32, num_gt_splats=28, seed=19
    )
    parser = ColmapParser(scene, factor=1, normalize=True, test_every=4)
    frames = ColmapDataset(parser, split="train", load_depths=True).to_frames()
    points = jnp.asarray(parser.points, dtype=jnp.float32)
    rgb = jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0
    options = dict(
        val_frames=ColmapDataset(parser, split="val").to_frames(),
        checkpoint_dir=tmp_path / "ckpts",
        save_steps=(4,),
        eval_steps=(4, 6),
        log_every=2,
    )
    config = TrainConfig(
        max_steps=4, sh_degree=1, depth_loss=True, depth_lambda=0.05, means_lr_final=1.6e-5
    )
    state, evaluations = train_and_evaluate(frames, points, rgb, config, **options)
    assert state.step == 4 and list(evaluations) == [4]
    checkpoint = tmp_path / "ckpts" / "step_000004"

    longer = dataclasses.replace(config, max_steps=6)
    state, evaluations = train_and_evaluate(
        frames, points, rgb, longer, resume_from=checkpoint, **options
    )
    assert state.step == 6 and list(evaluations) == [6]
    assert math.isfinite(evaluations[6]["psnr"]) and math.isfinite(evaluations[6]["lpips"])


def test_m360_cold_cache_flag_reaches_both_workers(tmp_path: Path, monkeypatch):
    import eval_m360

    argv = [
        "eval_m360.py",
        "--mode",
        "run-configs",
        "--configs",
        "default",
        "--scenes",
        "garden",
        "--out-dir",
        str(tmp_path),
        "--no-compilation-cache",
        "--lpips-backend",
        "gabor",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with patch("subprocess.run") as run:
        eval_m360.main()
    assert len(run.call_args_list) == 2
    for call in run.call_args_list:
        assert "--no-compilation-cache" in call.args[0]


def test_benchmark_regression_checks():
    report = dict(
        device_kind="test GPU",
        jax_version=jax.__version__,
        quick=True,
        warmup=3,
        iters=50,
        backends=["pallas"],
        peak_bytes_in_use=1000,
        results={
            "inference": [
                {"case": "32x32", "compression": "16b", "backend": "pallas", "median_ms": 1.0}
            ]
        },
    )
    bench_throughput.check_regressions(report, dict(report, peak_bytes_in_use=1050), 5)
    with pytest.raises(RuntimeError, match="peak_bytes_in_use"):
        bench_throughput.check_regressions(report, dict(report, peak_bytes_in_use=1051), 5)
    slow = json.loads(json.dumps(report))
    slow["results"]["inference"][0]["median_ms"] = 1.1
    with pytest.raises(RuntimeError, match="16b median_ms"):
        bench_throughput.check_regressions(report, slow, 5)
    with pytest.raises(ValueError, match="device_kind"):
        bench_throughput.check_regressions(report, dict(report, device_kind="cpu"), 5)
    with pytest.raises(ValueError, match="workloads"):
        bench_throughput.check_regressions(report, dict(report, results={}), 5)


def test_benchmarks_cli_smoke(tmp_path: Path):
    res_dir = tmp_path / "bench_ds"
    rows = bench_dataset.main(
        [
            "--synthetic",
            "--steps",
            "6",
            "--sh-degree",
            "1",
            "--result-dir",
            str(res_dir),
        ]
    )
    assert len(rows) == 1
    assert (res_dir / "summary.json").exists()
    assert (res_dir / "summary.md").exists()
    assert (res_dir / "synthetic" / "ckpts" / "step_000006" / "metadata.json").exists()

    # Eval-only reload from Orbax checkpoint
    rows_eval = bench_dataset.main(
        [
            "--synthetic",
            "--steps",
            "6",
            "--sh-degree",
            "1",
            "--result-dir",
            str(res_dir),
            "--eval-only",
        ]
    )
    assert math.isfinite(rows_eval[0]["psnr"])

    # Throughput quick smoke (kernels suite, 1 iter)
    out_json = tmp_path / "throughput.json"
    report = bench_throughput.run_benchmark(
        suites=["kernels"],
        backends=["jax"],
        quick=True,
        warmup=1,
        iters=1,
        output_json=out_json,
    )
    assert out_json.exists() and len(report["results"]["kernels"]) == 3


def test_lpips_pretrained_alex_and_vgg_architectures_and_fallback_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import warnings

    import splatax.metrics._metrics as metrics_mod

    # Ensure isolated cache / env for deterministic test behavior
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty_cache"))
    monkeypatch.delenv("SPLATAX_LPIPS_WEIGHTS", raising=False)
    monkeypatch.delenv("SPLATAX_LPIPS_ALEX_WEIGHTS", raising=False)
    monkeypatch.delenv("SPLATAX_LPIPS_VGG_WEIGHTS", raising=False)
    metrics_mod._WARNED_FALLBACK_NETS.clear()

    # 1. backend="pretrained" fails loudly when weights are absent
    with pytest.raises(FileNotFoundError, match="Pretrained LPIPS"):
        LPIPS("alex", backend="pretrained")

    # 2. backend="auto" warns once and falls back to offline Gabor filterbank
    with pytest.warns(UserWarning, match="offline Gabor filterbank"):
        lp_auto = LPIPS("alex", backend="auto")
    assert not lp_auto.is_pretrained and lp_auto.backend_name == "gabor"

    # Second auto call for same net should NOT spam warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        lp_auto2 = LPIPS("alex", backend="auto")
    assert not rec and not lp_auto2.is_pretrained

    # 3. backend="gabor" never warns
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        lp_gabor = LPIPS("vgg", backend="gabor")
    assert not rec and not lp_gabor.is_pretrained

    # 4. Exact Zhang et al. 5-stage AlexNet `.npz` (torchvision `features.*` + `lin*`)
    rng = np.random.default_rng(101)
    alex_shapes = [
        (0, (8, 3, 11, 11)),
        (3, (12, 8, 5, 5)),
        (6, (16, 12, 3, 3)),
        (8, (16, 16, 3, 3)),
        (10, (16, 16, 3, 3)),
    ]
    alex_data: dict[str, np.ndarray] = {"arch": np.asarray("alex")}
    for s_idx, (f_idx, shape) in enumerate(alex_shapes):
        alex_data[f"features.{f_idx}.weight"] = rng.normal(0.0, 0.1, shape).astype(np.float32)
        alex_data[f"features.{f_idx}.bias"] = np.zeros((shape[0],), dtype=np.float32)
        alex_data[f"lin{s_idx}_weight"] = np.full((shape[0],), 0.25, dtype=np.float32)
    alex_path = tmp_path / "lpips_alex.npz"
    np.savez(str(alex_path), **alex_data)

    # Mismatched arch rejected
    with pytest.raises(ValueError, match="is for net='alex'"):
        LPIPS("vgg", weights_path=alex_path)

    # Env var auto-resolution loads pretrained AlexNet cleanly
    monkeypatch.setenv("SPLATAX_LPIPS_ALEX_WEIGHTS", str(alex_path))
    lp_alex = LPIPS("alex", backend="pretrained")
    assert lp_alex.is_pretrained and lp_alex.backend_name == "pretrained"
    assert len(lp_alex._stages) == 5
    assert lp_alex._stages[1].pool_kernel == 3 and lp_alex._stages[1].pool_stride == 2
    assert lp_alex._stages[2].pool_kernel == 3 and lp_alex._stages[2].pool_stride == 2

    img = jnp.asarray(rng.uniform(0.1, 0.9, size=(64, 64, 3)), dtype=jnp.float32)
    noisy = jnp.clip(img + jnp.asarray(rng.normal(0.0, 0.08, img.shape), jnp.float32), 0.0, 1.0)
    assert float(lp_alex(img, img)) == pytest.approx(0.0, abs=1e-6)
    d_alex = float(lp_alex(img, noisy))
    assert d_alex > 0.0 and math.isfinite(d_alex)
    g_alex = jax.grad(lambda x: lp_alex(x, noisy))(img)
    assert bool(jnp.all(jnp.isfinite(g_alex))) and float(jnp.linalg.norm(g_alex)) > 0.0

    # 5. Exact Zhang et al. 13-conv 5-stage VGG16 `.npz` (`lin{i}.model.1.weight` keys)
    vgg_shapes = [
        (0, (4, 3, 3, 3)),
        (2, (4, 4, 3, 3)),
        (5, (6, 4, 3, 3)),
        (7, (6, 6, 3, 3)),
        (10, (8, 6, 3, 3)),
        (12, (8, 8, 3, 3)),
        (14, (8, 8, 3, 3)),
        (17, (8, 8, 3, 3)),
        (19, (8, 8, 3, 3)),
        (21, (8, 8, 3, 3)),
        (24, (8, 8, 3, 3)),
        (26, (8, 8, 3, 3)),
        (28, (8, 8, 3, 3)),
    ]
    vgg_stage_out_ch = [4, 6, 8, 8, 8]
    vgg_data: dict[str, np.ndarray] = {}
    for f_idx, shape in vgg_shapes:
        vgg_data[f"features.{f_idx}.weight"] = rng.normal(0.0, 0.1, shape).astype(np.float32)
        vgg_data[f"features.{f_idx}.bias"] = np.zeros((shape[0],), dtype=np.float32)
    for s_idx, ch in enumerate(vgg_stage_out_ch):
        vgg_data[f"lin{s_idx}.model.1.weight"] = np.full((1, ch, 1, 1), 0.2, dtype=np.float32)
    vgg_path = tmp_path / "lpips_vgg.npz"
    np.savez(str(vgg_path), **vgg_data)

    lp_vgg = LPIPS("vgg", weights_path=vgg_path, backend="pretrained")
    assert lp_vgg.is_pretrained and len(lp_vgg._stages) == 5
    assert [len(st.convs) for st in lp_vgg._stages] == [2, 2, 3, 3, 3]
    assert lp_vgg._stages[0].pool_kernel is None
    assert all(st.pool_kernel == 2 and st.pool_stride == 2 for st in lp_vgg._stages[1:])
    assert float(lp_vgg(img, img)) == pytest.approx(0.0, abs=1e-6)
    d_vgg = float(lp_vgg(img, noisy))
    assert d_vgg > 0.0 and math.isfinite(d_vgg)
    g_vgg = jax.grad(lambda x: lp_vgg(x, noisy))(img)
    assert bool(jnp.all(jnp.isfinite(g_vgg))) and float(jnp.linalg.norm(g_vgg)) > 0.0


def test_fast_fewer_gaussians_settings(tmp_path, capsys):
    args = ["--strategy", "fast", "--fewer-gaussians"]
    config = _config_of_the_command(*args, "--steps", "2000")
    assert config == TrainConfig.fast(
        2000, fewer_gaussians=True, normalize=False, normal_start_iter=7000, dist_start_iter=3000
    )
    assert config.strategy.grow_grad2d == 0.00055
    assert config.strategy.cap_max == 1_900_000
    assert config.resolution_schedule == ((600, 4), (1100, 2))
    assert config.sh_degree_interval == 300 and config.shN_lr == 0.0015
    assert config.sh0_lr == 0.0035 and config.opacities_lr_final == 0.02
    assert config.ssim_lambda == 0.8
    assert config.strategy.final_prune_iter == 1500
    assert config.strategy.final_prune_opa == 0.03
    assert config.strategy.final_prune_metric == "importance"
    direct = _config_of_the_command(*args, "--final-prune-metric", "opacity")
    assert direct.strategy.final_prune_metric == "opacity"
    assert config.opacity_entropy == 0.03
    custom = _config_of_the_command(
        *args,
        "--grow-grad2d",
        "0.0006",
        "--opacity-entropy",
        "0",
        "--post-prune-opa",
        "0.025",
        "--resolution-schedule",
        "200:4,450:2",
        "--cap-max",
        "1600000",
    )
    assert custom.resolution_schedule == ((200, 4), (450, 2))
    assert custom.strategy.cap_max == 1_600_000
    assert custom.strategy.final_prune_opa == 0.025 and custom.strategy.prune_opa == 0.005
    assert custom.strategy.grow_grad2d == 0.0006 and custom.opacity_entropy == 0
    assert custom.strategy.final_prune_iter == 750
    default = TrainConfig.fast()
    assert default.strategy.grow_grad2d == 0.00045 and default.strategy.cap_max == 2_500_000
    assert default.sh_degree_interval == 200 and default.shN_lr == 0.001
    assert default.sh0_lr == 0.0025 and default.opacities_lr_final == 0.01
    assert default.ssim_lambda == 0.65 and default.resolution_schedule == ((400, 4), (600, 2))
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--strategy", "fast", "--final-prune-metric", "opacity"])
    assert "--final-prune-metric requires --fewer-gaussians" in capsys.readouterr().err
    assert default.strategy.final_prune_iter is None and default.opacity_entropy == 0
    for invalid in (["--fewer-gaussians"], ["--strategy", "mcmc", "--opacity-entropy", "0.03"]):
        with pytest.raises(SystemExit):
            main([str(tmp_path), *invalid])
        assert "require --strategy fast" in capsys.readouterr().err
