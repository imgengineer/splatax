# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""P2 tests: COLMAP all-camera/normalize/depth, EndoNeRF, Orbax checkpoints, metrics, pose/appearance opt, benchmarks."""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from splatax._src.constants import SH_C0
from splatax._src.rendering.gaussians_3d import rasterization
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
from splatax.metrics import LPIPS, compute_image_metrics, lpips, psnr, ssim
from splatax.optim import exponential_lr_decay
from splatax.train import (
    TrainConfig,
    Trainer,
    create_splats_from_points,
    load_checkpoint,
    save_checkpoint,
    train,
)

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

    from splatax.train import _trainer as trainer

    with patch.object(trainer, "train") as run:
        trainer.main(
            [
                str(scene_dir),
                "--normalize",
                "--test-every",
                "4",
                "--depth-loss",
                "--resolution",
                "2",
                "--eval-steps",
                "100",
                "--no-compilation-cache",
            ]
        )
    assert run.call_args.kwargs["eval_steps"] == (100, 30_000)
    resized = run.call_args.args[0][0]
    assert resized.load_rgb().shape == (24, 24, 3)
    assert run.call_args.kwargs["val_frames"][0].camera.width == 24
    np.testing.assert_allclose(resized.camera.K[:2], frames[0].camera.K[:2] / 2)
    np.testing.assert_allclose(resized.depth_points, frames[0].depth_points / 2)


def test_train_command_saves_steps_and_resumes_in_the_same_frame(tmp_path: Path):
    from splatax.train import _trainer as trainer

    scene = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn", num_views=4, width=32, height=32, num_gt_splats=16, seed=5
    )
    ckpts = tmp_path / "ckpts"
    common = [str(scene), "--checkpoint-dir", str(ckpts), "--output", str(tmp_path / "out.ply")]
    common += ["--num-workers", "0", "--no-compilation-cache"]
    trainer.main([*common, "--normalize", "--steps", "3", "--save-steps", "1", "2"])
    assert sorted(p.name for p in ckpts.iterdir()) == ["step_000001", "step_000002", "step_000003"]

    # Without --normalize the cameras are in another frame than the Gaussians of the checkpoint.
    resume = ["--resume-from", str(ckpts / "step_000001"), "--steps", "4"]
    with pytest.raises(ValueError, match="normalize"):
        trainer.main([*common, *resume])
    assert not (ckpts / "step_000004").exists()
    trainer.main([*common, *resume, "--normalize"])
    assert load_checkpoint(ckpts / "step_000004")["step"] == 3


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], (0.1, 1.0, 0.0, 0.0)),
        (["--strategy", "mcmc"], (0.5, 0.1, 0.01, 0.01)),
        (["--init-scale", "0.7", "--strategy", "mcmc"], (0.5, 0.7, 0.01, 0.01)),
    ],
)
def test_train_command_uses_the_settings_of_the_strategy(tmp_path: Path, options, expected):
    from splatax.train import _trainer as trainer

    with (
        patch.object(trainer, "load_colmap_images"),
        patch.object(trainer, "load_colmap_points", return_value=(None, None)),
        patch.object(trainer, "train") as run,
    ):
        trainer.main([str(tmp_path), "--no-compilation-cache", "--cap-max", "5000", *options])
    cfg = run.call_args.args[3]
    assert (cfg.init_opacity, cfg.init_scale, cfg.opacity_reg, cfg.scale_reg) == expected
    assert cfg.cap_max == 5000 and cfg.means_lr_final == 1.6e-6


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], {"seed": 42, "sh_degree": 3, "grow_grad2d": 0.0002, "prune_opa": 0.005}),
        (["--seed", "7", "--sh-degree", "1", "--prune-opa", "0.05"], {"seed": 7, "sh_degree": 1}),
        (["--absgrad", "--antialiased"], {"grow_grad2d": 0.0006, "antialiased": True}),
        (["--absgrad", "--grow-grad2d", "0.0008"], {"absgrad": True, "grow_grad2d": 0.0008}),
        (
            ["--mode", "2dgs", "--normal-loss-weight", "0.05", "--dist-loss-weight", "0.01"],
            {"normal_loss_weight": 0.05, "normal_start_iter": 7000}
            | {"dist_loss_weight": 0.01, "dist_start_iter": 3000, "prune_opa": 0.05},
        ),
        (["--mode", "2dgs", "--prune-opa", "0.01"], {"prune_opa": 0.01}),
        (
            ["--normal-start-iter", "10", "--dist-start-iter", "20"],
            {"normal_loss_weight": 0.0, "normal_start_iter": 10, "dist_start_iter": 20},
        ),
    ],
)
def test_train_command_passes_its_options_to_the_config(tmp_path: Path, options, expected):
    from splatax.train import _trainer as trainer

    with (
        patch.object(trainer, "load_colmap_images"),
        patch.object(trainer, "load_colmap_points", return_value=(None, None)),
        patch.object(trainer, "train") as run,
    ):
        trainer.main([str(tmp_path), "--no-compilation-cache", *options])
    cfg = run.call_args.args[3]
    assert {name: getattr(cfg, name) for name in expected} == expected
    scene = create_splats_from_points(jnp.zeros((4, 3)), jnp.zeros((4, 3)), sh_degree=cfg.sh_degree)
    strategy = Trainer(scene, cfg).strategy
    assert (strategy.grow_grad2d, strategy.prune_opa) == (cfg.grow_grad2d, cfg.prune_opa)


def test_train_command_rejects_antialiasing_that_would_have_no_effect(tmp_path: Path, capsys):
    from splatax.train import _trainer as trainer

    with pytest.raises(SystemExit):
        trainer.main([str(tmp_path), "--mode", "2dgs", "--antialiased"])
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
    from splatax.train import _trainer as trainer

    scene = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn", num_views=4, width=1700, height=32, num_gt_splats=16, seed=5
    )
    with patch.object(trainer, "train") as run:
        trainer.main([str(scene), "--no-compilation-cache", *options])
    frames = [*run.call_args.args[0], *(run.call_args.kwargs["val_frames"] or [])]
    assert len(frames) == 4
    for frame in frames:
        assert frame.camera.width == frame.load_rgb().shape[1] == width


@pytest.mark.parametrize("radius,expected", [(5.0, 5.5), (0.05, 0.055), (0.0, 1.0)])
def test_train_uses_the_scene_scale_of_gsplat(radius: float, expected: float):
    """1.1 times the largest distance of a camera from their mean, in any unit of length."""
    from splatax.train import _trainer as trainer

    frames = []
    for angle in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False):
        pose = np.eye(4)
        pose[:2, 3] = radius * np.cos(angle), radius * np.sin(angle)
        frames.append(Frame(Path("unused.png"), ColmapCamera(pose, 20.0, 20.0, 8.0, 8.0, 16, 16)))
    points = np.random.default_rng(0).uniform(size=(8, 3))
    result = trainer.train(frames, points, points, TrainConfig(max_steps=0, sh_degree=0))
    assert result.scene_scale == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["2dgs", "3dgut"])
def test_trainer_refuses_antialiasing_outside_3dgs(mode: str):
    points = jnp.ones((4, 3))
    scene = create_splats_from_points(points, points, sh_degree=0)
    cfg = TrainConfig(mode=mode, strategy="mcmc", antialiased=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="antialiased=True requires mode='3dgs'"):
        Trainer(scene, cfg)


@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_resumed_run_keeps_its_scene_scale(tmp_path: Path, strategy: str):
    """The learning rate of the positions, the depth loss and the strategy use the same scale."""
    points = jnp.array([[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]])
    cfg = TrainConfig(sh_degree=0, strategy=strategy, means_lr_final=1.6e-6, depth_loss=True)  # type: ignore[arg-type]

    def trainer(scene_scale: float) -> Trainer:
        scene = create_splats_from_points(points, jnp.ones_like(points), sh_degree=0)
        return Trainer(scene, cfg, scene_scale=scene_scale)

    camera = jnp.array([[[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]]])
    batch = (jnp.eye(4)[None], camera, jnp.ones((1, 16, 16, 3)))
    depths = {"depth_points": jnp.array([[8.0, 8.0]]), "depth_values": jnp.array([1.0])}
    original, resumed = trainer(3.0), trainer(1.0)
    resumed.train_step(0, *batch, **depths)  # compiles the depth loss with the other scale
    resumed.load_checkpoint(original.save_checkpoint(tmp_path / "ckpt"))
    assert resumed.scene_scale == 3.0
    assert resumed.strategy_state.get("scene_scale", 3.0) == 3.0
    for step in (0, 500):
        assert resumed.current_means_lr(step) == original.current_means_lr(step)
    losses = [t.train_step(0, *batch, **depths)["loss"] for t in (original, resumed)]
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mode": "2dgs", "normal_loss_weight": 0.05, "normal_start_iter": -1},
        {"mode": "3dgut"},
        {"packed": True},
        {"post_processing": "ppisp", "pose_opt": True},
        {"tile_bwd_keep_ratio": 0.5, "tile_bwd_start_iter": 0},
        {"resolution_schedule": ((10, 2),)},
    ],
    ids=["3dgs", "2dgs", "3dgut", "packed", "aux", "tile-sampling", "half-size"],
)
def test_training_leaves_out_masked_pixels(options):
    """The target at masked pixels and the Gaussians in front of them have no effect."""
    x = jnp.array([-0.7, -0.6, 0.6, 0.7])
    points = jnp.stack([x, jnp.zeros(4), jnp.full(4, 2.0)], axis=-1)
    K = jnp.array([[[40.0, 0.0, 24.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]])
    mask = jnp.ones((1, 32, 48), dtype=bool).at[..., :23].set(False)
    target = jax.random.uniform(jax.random.key(0), (1, 32, 48, 3))
    runs = []
    for value in (0.0, 1.0):
        scene = create_splats_from_points(
            points, jnp.full((4, 3), 0.5), sh_degree=0, init_scale=0.05
        )
        trainer = Trainer(scene, TrainConfig(sh_degree=0, **options), num_views=1)
        before = scene.splats["sh0"].get_value().copy()
        masked_target = jnp.where(mask[..., None], target, value)
        losses = [
            trainer.train_step(step, jnp.eye(4)[None], K, masked_target, mask=mask)["loss"]
            for step in range(3)
        ]
        change = jnp.abs(scene.splats["sh0"].get_value() - before).max(axis=(1, 2))
        assert (change[:2] == 0).all() and (change[2:] > 0).all()
        runs.append(losses)
    assert runs[0] == pytest.approx(runs[1], rel=1e-5)


def test_training_step_requires_a_mask_of_the_size_of_the_image():
    points = jnp.array([[0.0, 0.0, 2.0]])
    trainer = Trainer(create_splats_from_points(points, points, sh_degree=0), TrainConfig())
    batch = (jnp.eye(4)[None], jnp.eye(3)[None], jnp.ones((1, 16, 16, 3)))
    with pytest.raises(ValueError, match=r"mask \(1, 16, 8\)"):
        trainer.train_step(0, *batch, mask=jnp.ones((1, 16, 8), dtype=bool))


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
    cfg = TrainConfig(max_steps=100, sh_degree=0, num_workers=0)
    trainer = train(frames, points, jnp.ones_like(points), cfg)
    corners = trainer.scene.splats["sh0"].get_value()[jnp.array([0, 23, -24, -1])]
    assert (corners > 0.5 / SH_C0 - 1e-3).all()
    assert trainer.evaluate(frames)["psnr"] > 30.0


def test_images_with_and_without_a_mask_share_a_training_step(tmp_path: Path, monkeypatch):
    import splatax.train._trainer as trainer_module

    monkeypatch.setattr(trainer_module, "_SHARED_JIT_STEP_CACHE", OrderedDict())
    Image.new("RGB", (30, 32), "white").save(tmp_path / "image.png")
    camera = ColmapCamera(np.eye(4, dtype=np.float32), 30.0, 30.0, 15.0, 16.0, 30, 32)
    masks = [np.tri(32, 30, dtype=bool), None, np.tri(32, 30, dtype=bool)]
    frames = [Frame(tmp_path / "image.png", camera, mask=mask) for mask in masks]
    points = jnp.array([[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]])
    trainer = train(frames, points, points, TrainConfig(max_steps=6, sh_degree=0, num_workers=0))
    (compiled,) = trainer._jit_step_cache.values()
    assert compiled._cache_size() == 1


def test_view_command_starts_at_the_first_camera_of_a_normalized_model(tmp_path: Path):
    from splatax import viewer

    scene = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn", num_views=4, width=32, height=32, num_gt_splats=16, seed=5
    )
    parser = ColmapParser(scene, normalize=True)
    with (
        patch.object(viewer, "load_ply_to_splats", return_value={"means": parser.points}),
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


def test_means_lr_exponential_decay_zero_recompilation():
    lr0 = exponential_lr_decay(0, 1.6e-4, 1.6e-6, 1000)
    lr_mid = exponential_lr_decay(500, 1.6e-4, 1.6e-6, 1000)
    lr_end = exponential_lr_decay(1000, 1.6e-4, 1.6e-6, 1000)
    assert math.isclose(lr0, 1.6e-4, rel_tol=1e-6)
    assert math.isclose(lr_mid, 1.6e-5, rel_tol=1e-6)
    assert math.isclose(lr_end, 1.6e-6, rel_tol=1e-6)

    rng = np.random.default_rng(7)
    pts = jnp.asarray(rng.uniform(-0.5, 0.5, size=(32, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(3.0)
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(32, 3)), dtype=jnp.float32)
    scene = create_splats_from_points(pts, cols, sh_degree=1)
    cfg = TrainConfig(
        max_steps=10,
        sh_degree=1,
        sh_degree_interval=100,
        means_lr=1.6e-4,
        means_lr_final=1.6e-6,
        use_bucketing=True,
        bucket_min_size=64,
    )
    tr = Trainer(scene, cfg, scene_scale=2.0)
    vm = jnp.eye(4, dtype=jnp.float32)[None]
    K = jnp.array([[[48.0, 0.0, 16.0], [0.0, 48.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.full((1, 32, 32, 3), 0.5, dtype=jnp.float32)

    lrs_seen = []
    for s in range(5):
        tr.train_step(s, vm, K, tgt)
        lrs_seen.append(float(tr.optimizers["means"].param_groups[0]["lr"]))
    assert lrs_seen[0] > lrs_seen[2] > lrs_seen[4]
    assert math.isclose(lrs_seen[0], 3.2e-4, rel_tol=1e-5)
    # Updating dynamic scalar LR must NOT trigger XLA recompilation!
    assert len(tr._jit_step_cache) == 1


def test_checkpoint_overwrite_protects_unrelated_files(tmp_path: Path):
    target = tmp_path / "results"
    target.mkdir()
    splats = {"means": jnp.zeros((1, 3))}
    marker = target / "notes.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        save_checkpoint(target, splats=splats)
    assert marker.read_text() == "keep"
    marker.unlink()
    save_checkpoint(target, splats=splats)
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        save_checkpoint(target, splats=splats)
    assert marker.read_text() == "keep"
    assert load_checkpoint(target)["step"] == 0


def test_checkpoint_overwrite_preserves_previous_on_failure(tmp_path: Path):
    path = tmp_path / "run" / "checkpoint"
    splats = {"means": jnp.zeros((1, 3))}
    save_checkpoint(path, splats=splats, step=1)
    with patch("orbax.checkpoint.StandardCheckpointer.save", side_effect=OSError("write failed")):
        with pytest.raises(OSError, match="write failed"):
            save_checkpoint(path, splats=splats, step=2)
    assert load_checkpoint(path)["step"] == 1

    rename = Path.rename

    def fail_publish(source, target):
        if target == path and not source.name.endswith(".previous"):
            raise OSError("rename failed")
        return rename(source, target)

    with patch.object(Path, "rename", fail_publish):
        with pytest.raises(OSError, match="rename failed"):
            save_checkpoint(path, splats=splats, step=2)
    assert load_checkpoint(path)["step"] == 1
    save_checkpoint(path, splats=splats, step=3)
    assert load_checkpoint(path)["step"] == 3
    assert list(path.parent.iterdir()) == [path]


def test_checkpoint_compatibility_checked_before_losing_live_bucket(tmp_path: Path):
    points = jnp.array([[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]])
    scene = create_splats_from_points(points, jnp.ones_like(points))
    t = Trainer(scene, TrainConfig(use_bucketing=True, bucket_min_size=4))
    camera = jnp.array([[[16.0, 0, 8.0], [0, 16.0, 8.0], [0, 0, 1.0]]])
    args = (jnp.eye(4)[None], camera, jnp.ones((1, 16, 16, 3)))
    t.train_step(0, *args)
    bucket = t._bucket
    for name, cfg, message in (
        ("mcmc", TrainConfig(strategy="mcmc"), "strategy"),
        ("moment", TrainConfig(shN_moment_dtype="bfloat16_row"), "moments"),
        ("aux", TrainConfig(pose_opt=True), "pose_opt"),
    ):
        other = Trainer(create_splats_from_points(points, jnp.ones_like(points)), cfg)
        path = other.save_checkpoint(tmp_path / name)
        with pytest.raises(ValueError, match=message):
            t.load_checkpoint(path)
        assert t._bucket is bucket and t._bucket_dirty
    assert math.isfinite(t.train_step(1, *args)["loss"])


def test_checkpoint_restores_components_signals_and_adam_steps(tmp_path: Path):
    pts = jnp.array([[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]])
    scene = create_splats_from_points(pts, jnp.ones_like(pts))
    scene.component_names = ["left", "right"]
    scene.component_index = jnp.array([0, 1])
    scene.signal = {"tag": jnp.array([11, 22])}
    cfg = TrainConfig(use_jit=False, shN_moment_dtype="bfloat16")
    trainer = Trainer(scene, cfg)
    opt = trainer.optimizers["shN"]
    grad = jnp.full_like(scene.splats["shN"].get_value(), 0.13)
    opt.step(grads=grad)
    path = trainer.save_checkpoint(tmp_path / "ckpt", step=7)
    resumed = Trainer(create_splats_from_points(pts[:1], pts[:1]), cfg)
    resumed.load_checkpoint(path)
    resumed.scene.validate()
    np.testing.assert_array_equal(resumed.scene.get("right")["signal"]["tag"], [22])
    resumed_opt = resumed.optimizers["shN"]
    for optimizer in (opt, resumed_opt):
        optimizer.step(grads=grad)
    state = resumed_opt.state[id(resumed.scene.splats["shN"])]
    assert int(state["step"]) == 2
    np.testing.assert_array_equal(
        state["exp_avg_sq"], opt.state[id(scene.splats["shN"])]["exp_avg_sq"]
    )


def test_checkpoint_loads_without_the_device_that_saved_it(tmp_path: Path):
    """For example, a checkpoint of a GPU on a computer without one."""
    code = """
import sys
import jax
from splatax.train import save_checkpoint
means = jax.device_put(jax.numpy.arange(6.0).reshape(2, 3), jax.devices()[1])
save_checkpoint(sys.argv[1], splats={"means": means}, step=3)
"""
    two_devices = {
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    path = tmp_path / "ckpt"
    subprocess.run([sys.executable, "-c", code, path], env=os.environ | two_devices, check=True)
    means = load_checkpoint(path)["splats"]["means"]
    np.testing.assert_array_equal(means, np.arange(6.0).reshape(2, 3))
    assert means.devices() == jnp.zeros(()).devices()


def test_legacy_checkpoint_restores_single_component_and_step(tmp_path: Path):
    pts = jnp.array([[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]])
    trainer = Trainer(create_splats_from_points(pts, jnp.ones_like(pts)))
    path = trainer.save_checkpoint(tmp_path / "legacy", step=7)
    metadata = path / "metadata.json"
    payload = json.loads(metadata.read_text())
    del payload["opt_steps"], payload["metadata"]["component_names"]
    metadata.write_text(json.dumps(payload))

    resumed = Trainer(create_splats_from_points(pts[:1], jnp.ones_like(pts[:1])))
    assert resumed.load_checkpoint(path) == 7
    resumed.scene.validate()
    assert resumed.scene.num_gaussians() == 2
    assert int(resumed.optimizers["means"].state[id(resumed.scene.splats["means"])]["step"]) == 8


@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_orbax_checkpoint_save_and_resume_exact_parity(tmp_path: Path, strategy: str):
    rng = np.random.default_rng(123)
    pts = jnp.asarray(rng.uniform(-0.5, 0.5, size=(48, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 4.0, size=(48,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(48, 3)), dtype=jnp.float32)
    vm = jnp.eye(4, dtype=jnp.float32)[None]
    K = jnp.array([[[48.0, 0.0, 16.0], [0.0, 48.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 32, 32, 3)), dtype=jnp.float32)

    # Atomic gradient accumulation would make the two trainers drift apart regardless of the
    # checkpoint; with deterministic gradients the resumed run must match bit for bit.
    cfg = TrainConfig(
        max_steps=10,
        sh_degree=1,
        strategy=strategy,  # type: ignore[arg-type]
        means_lr_final=1.6e-5,
        use_bucketing=True,
        bucket_min_size=64,
        deterministic=True,
    )
    tr_cont = Trainer(create_splats_from_points(pts, cols, sh_degree=1), cfg)
    tr_split = Trainer(create_splats_from_points(pts, cols, sh_degree=1), cfg)

    for s in range(3):
        tr_cont.train_step(s, vm, K, tgt)
        tr_split.train_step(s, vm, K, tgt)

    ckpt_path = tmp_path / f"orbax_{strategy}"
    with pytest.raises(FileNotFoundError):
        tr_split.load_checkpoint(ckpt_path)
    assert tr_split.scene.num_gaussians() == 48
    tr_split.save_checkpoint(ckpt_path, step=2)

    # Restore into a fresh trainer initialized with DIFFERENT Gaussian count (16 vs 48)
    tr_resumed = Trainer(create_splats_from_points(pts[:16], cols[:16], sh_degree=1), cfg)
    loaded_step = tr_resumed.load_checkpoint(ckpt_path)
    assert loaded_step == 2
    assert tr_resumed.scene.num_gaussians() == 48
    tr_resumed.scene.validate()
    assert tr_resumed.scene.get(0)["splats"]["means"].shape == (48, 3)

    for s in range(3, 6):
        m_c = tr_cont.train_step(s, vm, K, tgt)
        m_r = tr_resumed.train_step(s, vm, K, tgt)
        np.testing.assert_allclose(m_r["loss"], m_c["loss"], atol=1e-5, rtol=1e-5)

    tr_cont.sync_bucket()
    tr_resumed.sync_bucket()
    for k in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        np.testing.assert_array_equal(
            np.asarray(tr_resumed.scene.splats[k].get_value()).view(np.uint32),
            np.asarray(tr_cont.scene.splats[k].get_value()).view(np.uint32),
            err_msg=k,
        )


def test_metrics_psnr_ssim_lpips_and_trainer_evaluate(tmp_path: Path):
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

    # Trainer.evaluate
    img_path = tmp_path / "val.png"
    Image.fromarray(np.clip(np.rint(np.asarray(img) * 255.0), 0, 255).astype(np.uint8)).save(
        img_path
    )
    cam = ColmapCamera(np.eye(4, dtype=np.float32), 40.0, 40.0, 16.0, 16.0, 32, 32)
    pts = jnp.array(
        [[0.0, 0.0, 3.0], [0.2, -0.1, 3.2], [-0.2, 0.2, 2.8], [0.1, 0.1, 3.1]], jnp.float32
    )
    cols = jnp.full((4, 3), 0.5, dtype=jnp.float32)
    tr = Trainer(create_splats_from_points(pts, cols, sh_degree=1), TrainConfig(sh_degree=1))
    ev = tr.evaluate([Frame(img_path, cam)], color_correct=True)
    for k in ("psnr", "ssim", "lpips", "cc_psnr", "cc_ssim", "cc_lpips", "render_time_ms"):
        assert k in ev and math.isfinite(ev[k])


def test_trainer_pose_opt_recovers_perturbed_extrinsics():
    # Ground-truth Gaussian cluster rendered from known camera
    key = jax.random.PRNGKey(31)
    k1, k2, k3 = jax.random.split(key, 3)
    n = 36
    gt_means = jax.random.uniform(k1, (n, 3), minval=-0.6, maxval=0.6)
    gt_means = gt_means.at[:, 2].set(jax.random.uniform(k2, (n,), minval=1.5, maxval=4.8))
    gt_cols = jax.random.uniform(k3, (n, 3), minval=0.1, maxval=0.9)
    scene = create_splats_from_points(
        gt_means, gt_cols, sh_degree=0, init_opacity=0.85, init_scale=1.2
    )
    W, H = 48, 48
    K = jnp.array([[[56.0, 0.0, 24.0], [0.0, 56.0, 24.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    vm_gt = jnp.eye(4, dtype=jnp.float32)[None]

    # Render exact GT target
    gt_rgb, _, _ = rasterization(
        scene.splats["means"].get_value(),
        scene.splats["quats"].get_value(),
        jnp.exp(scene.splats["scales"].get_value()),
        jax.nn.sigmoid(scene.splats["opacities"].get_value()),
        (scene.splats["sh0"].get_value(), scene.splats["shN"].get_value()),
        vm_gt,
        K,
        W,
        H,
        sh_degree=0,
        packed=False,
    )

    # Perturb camera translation so loss is initially high, freeze splats with lr=0
    vm_noisy = vm_gt.at[0, 0, 3].set(0.18).at[0, 1, 3].set(-0.12)
    cfg = TrainConfig(
        max_steps=60,
        sh_degree=0,
        means_lr=0.0,
        scales_lr=0.0,
        quats_lr=0.0,
        opacities_lr=0.0,
        sh0_lr=0.0,
        shN_lr=0.0,
        pose_opt=True,
        pose_opt_lr=2.5e-2,
        pose_opt_reg=0.0,
    )
    tr = Trainer(scene, cfg, num_views=1)
    idx0 = jnp.array([0], dtype=jnp.int32)
    err_before = float(jnp.linalg.norm(vm_noisy[0, :3, 3] - vm_gt[0, :3, 3]))
    losses = []
    for s in range(55):
        m = tr.train_step(s, vm_noisy, K, gt_rgb, image_ids=idx0)
        losses.append(float(m["loss"]))

    assert tr.pose_module is not None
    vm_recovered = tr.pose_module.apply_to_viewmats(vm_noisy, idx0)
    err_after = float(jnp.linalg.norm(vm_recovered[0, :3, 3] - vm_gt[0, :3, 3]))
    assert losses[-1] < losses[0] * 0.35
    assert err_after < err_before * 0.5


@pytest.mark.parametrize("post_mode", ["bilateral_grid", "ppisp"])
def test_trainer_bilateral_grid_and_ppisp_compensate_color_shift(tmp_path: Path, post_mode: str):
    key = jax.random.PRNGKey(88)
    k1, k2, k3 = jax.random.split(key, 3)
    n = 32
    pts = jax.random.uniform(k1, (n, 3), minval=-0.5, maxval=0.5)
    pts = pts.at[:, 2].set(jax.random.uniform(k2, (n,), minval=2.5, maxval=3.5))
    cols = jax.random.uniform(k3, (n, 3), minval=0.2, maxval=0.8)
    scene = create_splats_from_points(pts, cols, sh_degree=0, init_opacity=0.85, init_scale=1.3)
    W, H = 40, 40
    K = jnp.array([[[48.0, 0.0, 20.0], [0.0, 48.0, 20.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    vm = jnp.eye(4, dtype=jnp.float32)[None]

    base_rgb, _, _ = rasterization(
        scene.splats["means"].get_value(),
        scene.splats["quats"].get_value(),
        jnp.exp(scene.splats["scales"].get_value()),
        jax.nn.sigmoid(scene.splats["opacities"].get_value()),
        (scene.splats["sh0"].get_value(), scene.splats["shN"].get_value()),
        vm,
        K,
        W,
        H,
        sh_degree=0,
        packed=False,
    )
    # Apply global exposure + channel tint to simulate uncalibrated camera view
    shifted_target = jnp.clip(
        base_rgb * jnp.array([1.35, 0.85, 0.70], dtype=jnp.float32) + 0.05, 0.0, 1.0
    )

    cfg = TrainConfig(
        max_steps=30,
        sh_degree=0,
        means_lr=0.0,
        scales_lr=0.0,
        quats_lr=0.0,
        opacities_lr=0.0,
        sh0_lr=0.0,
        shN_lr=0.0,
        post_processing=post_mode,  # type: ignore[arg-type]
        bilateral_grid_lr=2e-2,
        bilateral_grid_tv_weight=0.5,
        ppisp_lr=3e-2,
        ppisp_reg_weight=1e-3,
    )
    tr = Trainer(scene, cfg, num_views=1, num_cameras=1)
    idx0 = jnp.array([0], dtype=jnp.int32)
    losses = [
        float(tr.train_step(s, vm, K, shifted_target, image_ids=idx0, camera_ids=idx0)["loss"])
        for s in range(25)
    ]
    assert losses[-1] < losses[0] * 0.45

    # Verify Orbax checkpoint round-trip preserves auxiliary module state
    ckpt = tmp_path / f"ckpt_{post_mode}"
    tr.save_checkpoint(ckpt, step=24)
    tr2 = Trainer(
        create_splats_from_points(pts, cols, sh_degree=0), cfg, num_views=1, num_cameras=1
    )
    assert tr2.load_checkpoint(ckpt) == 24
    l_after = float(
        tr2.train_step(25, vm, K, shifted_target, image_ids=idx0, camera_ids=idx0)["loss"]
    )
    assert math.isfinite(l_after) and l_after < losses[0] * 0.5


def test_trainer_sparse_depth_loss_and_train_resume(tmp_path: Path):
    syn_dir = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / "syn_depth", num_views=8, width=32, height=32, num_gt_splats=28, seed=19
    )
    parser = ColmapParser(syn_dir, factor=1, normalize=True, test_every=4)
    train_frames = ColmapDataset(parser, split="train", load_depths=True).to_frames()
    val_frames = ColmapDataset(parser, split="val").to_frames()
    pts = jnp.asarray(parser.points, dtype=jnp.float32)
    cols = jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0

    ckpt_dir = tmp_path / "ckpts"
    cfg = TrainConfig(
        max_steps=4,
        sh_degree=1,
        depth_loss=True,
        depth_lambda=0.05,
        means_lr_final=1.6e-5,
    )
    tr1 = train(
        train_frames,
        pts,
        cols,
        cfg,
        val_frames=val_frames,
        checkpoint_dir=ckpt_dir,
        save_steps=(4,),
        eval_steps=(4,),
        log_every=2,
    )
    assert (ckpt_dir / "step_000004" / "metadata.json").exists()
    assert tr1.last_eval_metrics is not None and math.isfinite(tr1.last_eval_metrics["psnr"])

    # Resume for 2 more steps from Orbax checkpoint
    cfg2 = TrainConfig(
        max_steps=6,
        sh_degree=1,
        depth_loss=True,
        depth_lambda=0.05,
        means_lr_final=1.6e-5,
    )
    tr2 = train(
        train_frames,
        pts,
        cols,
        cfg2,
        val_frames=val_frames,
        resume_from=ckpt_dir / "step_000004",
        eval_steps=(6,),
        log_every=2,
    )
    assert tr2.last_eval_metrics is not None and math.isfinite(tr2.last_eval_metrics["lpips"])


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
