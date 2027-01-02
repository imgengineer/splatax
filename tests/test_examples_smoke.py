# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end synthetic smoke tests for user-facing scripts under ``examples/``."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from splatax.data import load_colmap_images

_EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))


def _write_mini_colmap_scene(root: Path, num_views: int = 4) -> Path:
    sparse = root / "sparse" / "0"
    imgs = root / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    imgs.mkdir(parents=True, exist_ok=True)

    (sparse / "cameras.txt").write_text("1 PINHOLE 32 32 48.0 48.0 16.0 16.0\n", encoding="utf-8")
    img_lines = []
    for i in range(num_views):
        arr = np.full((32, 32, 3), 80 + 30 * i, dtype=np.uint8)
        name = f"img_{i:02d}.png"
        Image.fromarray(arr).save(imgs / name)
        tx = (i - 0.5 * (num_views - 1)) * 0.15
        img_lines.append(f"{i + 1} 1.0 0.0 0.0 0.0 {tx:.4f} 0.0 0.0 1 {name}\n0.0 0.0 -1\n")
    (sparse / "images.txt").write_text("".join(img_lines), encoding="utf-8")

    pts_lines = [
        f"{i + 1} {0.12 * ((i % 4) - 1.5):.3f} {0.12 * ((i // 4) - 1.5):.3f} 3.0 120 140 160 0.1\n"
        for i in range(16)
    ]
    (sparse / "points3D.txt").write_text("".join(pts_lines), encoding="utf-8")
    return root


def test_instantgs_evaluation_checks_reference_images(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(_EXAMPLES_DIR / "benchmarks"))
    import eval_instantgs

    from splatax import Gaussians, io
    from splatax.metrics import LPIPS

    scene = _write_mini_colmap_scene(tmp_path / "scene")
    config = dict(
        source_path=str(scene),
        images="images",
        resolution=2,
        iterations=1000,
        eval=True,
        white_background=False,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    test = tmp_path / "test" / "ours_1000"
    for folder, intensity in (("gt", 80), ("renders", 70)):
        (test / folder).mkdir(parents=True)
        Image.new("RGB", (16, 16), (intensity,) * 3).save(test / folder / "00000.png")
    ply = tmp_path / "point_cloud" / "iteration_1000" / "point_cloud.ply"
    points = jnp.array([[0.0, 0.0, 3.0], [0.1, 0.0, 3.0], [0.0, 0.1, 3.0], [0.1, 0.1, 3.0]])
    io.save(ply, Gaussians.from_points(points, jnp.full_like(points, 0.5)))
    lpips = LPIPS(backend="gabor")
    result = eval_instantgs.compare(tmp_path, lpips, ply)
    assert result["num_frames"] == 1
    scores = result["metrics"]
    assert scores["instantgs_png"]["psnr"] == pytest.approx(20 * math.log10(255 / 10))
    assert scores["instantgs_ply"] == scores["splatax_ply"]
    assert scores["instantgs_ply_u8"] == scores["splatax_ply_u8"]
    assert scores["instantgs_ply_u8"]["psnr"] != scores["instantgs_ply"]["psnr"]

    output = tmp_path / "reports" / "scores.json"
    monkeypatch.setattr(eval_instantgs, "LPIPS", lambda net, backend: lpips)
    eval_instantgs.main([str(tmp_path), "--splatax-ply", str(ply), "--output", str(output)])
    assert json.loads(output.read_text()) == result

    Image.new("RGB", (1, 16)).save(test / "renders" / "00000.png")
    with pytest.raises(ValueError, match="Render 00000.png has shape"):
        eval_instantgs.compare(tmp_path, lpips)
    Image.new("RGB", (16, 16)).save(test / "gt" / "00000.png")
    with pytest.raises(ValueError, match="Reference 00000.png differs"):
        eval_instantgs.compare(tmp_path, lpips)
    (test / "renders" / "00000.png").unlink()
    with pytest.raises(ValueError, match="numbered validation images"):
        eval_instantgs.compare(tmp_path, lpips)


@pytest.mark.parametrize("model_type", ["3dgs", "2dgs"])
def test_example_image_fitting_smoke(tmp_path: Path, model_type: str):
    import image_fitting

    gt = image_fitting.make_default_target(height=32, width=32)
    trainer = image_fitting.SimpleTrainer(gt_image=gt, num_points=48, seed=7)
    out_dir = tmp_path / f"img_fit_{model_type}"
    last_img, last_loss = trainer.train(
        iterations=3,
        lr=0.02,
        save_imgs=True,
        out_dir=out_dir,
        model_type=model_type,  # type: ignore[arg-type]
        log_every=2,
    )
    assert last_img.shape == (32, 32, 3)
    assert math.isfinite(last_loss) and last_loss >= 0.0
    assert (out_dir / "final.png").exists()
    assert (out_dir / "training.gif").exists()


@pytest.mark.parametrize("sh_compression", ["none", "32b", "16b"])
def test_example_sample_inference_smoke(tmp_path: Path, sh_compression: str):
    import sample_inference

    out_dir = tmp_path / f"inf_{sh_compression}"
    res = sample_inference.run_inference_demo(
        output_dir=out_dir,
        width=64,
        height=48,
        num_views=2,
        sh_compression=sh_compression,
    )
    assert math.isfinite(res["mean_psnr"]) and res["mean_psnr"] > 15.0
    assert (out_dir / "orbit_00.png").exists()
    assert (out_dir / "orbit_00_alpha.png").exists()


def test_example_simple_trainer_bilateral_grid_checkpoint_and_colmap_val_smoke(tmp_path: Path):
    import simple_trainer

    # 1. Synthetic fallback smoke (1 step)
    res_syn = simple_trainer.run_training(
        simple_trainer.Config(
            max_steps=1,
            sh_degree=1,
            use_bilateral_grid=True,
            result_dir=tmp_path / "out_syn",
            log_every=1,
        )
    )
    assert math.isfinite(res_syn["loss"]) and res_syn["num_gaussians"] > 0

    # 2. COLMAP via ColmapParser/ColmapDataset with normalize + val split + save & resume
    colmap_dir = _write_mini_colmap_scene(tmp_path / "colmap4", num_views=4)
    ckpt_dir = tmp_path / "ckpts"
    res1 = simple_trainer.run_training(
        simple_trainer.Config(
            data_type="colmap",
            data_dir=colmap_dir,
            resolution=1,
            normalize=True,
            test_every=2,
            max_steps=2,
            sh_degree=1,
            strategy="mcmc",
            use_bilateral_grid=True,
            means_lr_final=1.6e-5,
            checkpoint_dir=ckpt_dir,
            result_dir=tmp_path / "out1",
            save_ply=True,
            log_every=1,
        )
    )
    assert math.isfinite(res1["loss"]) and res1["num_gaussians"] > 0
    assert "val_psnr" in res1 and math.isfinite(res1["val_psnr"])
    assert (ckpt_dir / "step_000002.msgpack").exists()
    assert (tmp_path / "out1" / "splats.ply").exists()

    res2 = simple_trainer.run_training(
        simple_trainer.Config(
            data_type="colmap",
            data_dir=colmap_dir,
            resolution=1,
            normalize=True,
            test_every=2,
            max_steps=4,
            sh_degree=1,
            strategy="mcmc",
            use_bilateral_grid=True,
            means_lr_final=1.6e-5,
            resume_from=ckpt_dir / "step_000002.msgpack",
            checkpoint_dir=ckpt_dir,
            result_dir=tmp_path / "out2",
            cache_images=True,
            log_every=1,
        )
    )
    assert math.isfinite(res2["loss"]) and res2["num_gaussians"] > 0
    saved = simple_trainer.load_checkpoint(ckpt_dir / "step_000004.msgpack")
    assert saved["step"] == 4 and saved["state"]["opt_state"]["step"] == 4
    assert saved["state"]["grids_opt_state"]["0"]["count"] == 4

    with pytest.raises(ValueError, match="cache_images"):
        simple_trainer.run_training(
            simple_trainer.Config(
                data_type="ncore",
                data_dir=tmp_path / "missing_seq.json",
                cache_images=True,
                max_steps=1,
            )
        )


def test_example_simple_trainer_saves_steps_and_resumes_in_the_same_frame(tmp_path: Path):
    import simple_trainer

    def config(**kwargs):
        return simple_trainer.Config(
            data_dir=tmp_path / "colmap",
            resolution=1,
            sh_degree=0,
            checkpoint_dir=tmp_path / "ckpts",
            result_dir=tmp_path / "out",
            num_workers=0,
            **kwargs,
        )

    _write_mini_colmap_scene(tmp_path / "colmap")
    simple_trainer.run_training(config(max_steps=3, save_steps=[1], normalize=True))
    names = sorted(p.name for p in (tmp_path / "ckpts").iterdir())
    assert names == ["step_000001.msgpack", "step_000003.msgpack"]

    resume = {"max_steps": 2, "resume_from": tmp_path / "ckpts" / "step_000001.msgpack"}
    with pytest.raises(ValueError, match="normalize"):
        simple_trainer.run_training(config(**resume))
    simple_trainer.run_training(config(**resume, normalize=True))
    assert (tmp_path / "ckpts" / "step_000002.msgpack").exists()


@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_example_simple_trainer_refines_and_resumes_exactly(tmp_path: Path, monkeypatch, strategy):
    """Refinements change the padded arrays, and a continued run gives the same Gaussians."""
    import simple_trainer

    make_strategy = simple_trainer.make_strategy
    schedule = {"refine_start_iter": 1, "refine_every": 2, "grow_grad2d": 1e-6}
    if strategy == "mcmc":
        schedule.pop("grow_grad2d")
    monkeypatch.setattr(
        simple_trainer, "make_strategy", lambda cfg: replace(make_strategy(cfg), **schedule)
    )
    capacities, bucket_capacity = set(), simple_trainer.bucket_capacity

    def small_steps(n):
        capacities.add(n)
        return bucket_capacity(n, min_size=1, step=100)

    monkeypatch.setattr(simple_trainer, "bucket_capacity", small_steps)

    def run(name, max_steps, **kwargs):
        return simple_trainer.run_training(
            simple_trainer.Config(
                max_steps=max_steps,
                sh_degree=1,
                strategy=strategy,
                means_lr_final=1.6e-4,
                checkpoint_dir=tmp_path / name,
                save_steps=[4],
                log_every=1,
                # Atomic gradient accumulation on the GPU would make the last bits differ.
                deterministic=True,
                **kwargs,
            )
        )

    result = run("whole", 8)
    assert result["num_gaussians"] > 128 and len(capacities) >= 3
    resumed = run("resumed", 8, resume_from=tmp_path / "whole" / "step_000004.msgpack")
    assert resumed == result
    for a, b in zip(
        *(
            jax.tree.leaves(simple_trainer.load_checkpoint(tmp_path / x / "step_000008.msgpack"))
            for x in ("whole", "resumed")
        ),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], (0.1, 1.0, 0.0, 0.0)),
        (["--strategy", "mcmc"], (0.5, 0.1, 0.01, 0.01)),
        (["--init_scale", "0.7", "--strategy", "mcmc"], (0.5, 0.7, 0.01, 0.01)),
    ],
)
def test_example_simple_trainer_uses_the_settings_of_the_strategy(monkeypatch, options, expected):
    import simple_trainer

    configs = []
    monkeypatch.setattr(simple_trainer, "run_training", configs.append)
    monkeypatch.setattr(sys, "argv", ["simple_trainer.py", "--cap_max", "5000", *options])
    simple_trainer.main()
    cfg = configs[0]
    assert (cfg.init_opacity, cfg.init_scale, cfg.opacity_reg, cfg.scale_reg) == expected
    assert cfg.cap_max == 5000 and cfg.means_lr_final == 1.6e-6


def test_examples_use_the_scene_scale_and_threshold_of_gsplat(tmp_path: Path):
    """1.1 times the largest distance of a camera from their mean, and for 2DGS ``prune_opa=0.05``."""
    import simple_trainer

    data_dir = _write_mini_colmap_scene(tmp_path / "colmap")
    cfg = simple_trainer.Config(data_dir=data_dir, resolution=1)
    assert simple_trainer.load_dataset(cfg).scene_scale == pytest.approx(1.1 * 0.225)
    assert simple_trainer.make_strategy(cfg).prune_opa == 0.005
    assert simple_trainer.make_strategy(replace(cfg, method="2dgs")).prune_opa == 0.05


@pytest.mark.parametrize("absgrad,threshold", [(False, 0.0002), (True, 0.0006)])
def test_examples_raise_the_gradient_threshold_with_absgrad(absgrad, threshold):
    """As ``splatax-train``: sums of absolute gradients are larger."""
    import simple_trainer

    strategy = simple_trainer.make_strategy(simple_trainer.Config(absgrad=absgrad))
    assert (strategy.absgrad, strategy.grow_grad2d) == (absgrad, threshold)


@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_example_simple_trainer_resumes_with_the_scene_scale_of_the_run(
    tmp_path: Path, monkeypatch, strategy: str
):
    import simple_trainer

    config = dict(sh_degree=0, strategy=strategy, checkpoint_dir=tmp_path)
    simple_trainer.run_training(simple_trainer.Config(max_steps=1, **config))
    load_dataset, make_train_step, scales = (
        simple_trainer.load_dataset,
        simple_trainer.make_train_step,
        [],
    )
    scale = load_dataset(simple_trainer.Config()).scene_scale
    monkeypatch.setattr(
        simple_trainer, "load_dataset", lambda cfg: load_dataset(cfg)._replace(scene_scale=1.0)
    )

    def spy(cfg, strategy, scene_scale):
        scales.append(scene_scale)
        return make_train_step(cfg, strategy, scene_scale)

    monkeypatch.setattr(simple_trainer, "make_train_step", spy)
    checkpoint = tmp_path / "step_000001.msgpack"
    simple_trainer.run_training(
        simple_trainer.Config(max_steps=2, resume_from=checkpoint, **config)
    )
    assert scales == [scale] and scale != 1.0


def test_example_simple_trainer_validates_as_it_trains(tmp_path: Path, monkeypatch):
    import simple_trainer

    render, antialiased = simple_trainer.render, []

    def spy(gaussians, cameras, config, **kwargs):
        antialiased.append(config.antialiased)
        return render(gaussians, cameras, config, **kwargs)

    monkeypatch.setattr(simple_trainer, "render", spy)
    result = simple_trainer.run_training(
        simple_trainer.Config(
            data_dir=_write_mini_colmap_scene(tmp_path / "colmap"),
            resolution=1,
            test_every=2,
            max_steps=1,
            sh_degree=0,
            antialiased=True,
            num_workers=0,
        )
    )
    assert "val_psnr" in result
    assert antialiased == [True] * 3  # the training step and the two validation images


def test_example_simple_trainer_2dgs_starts_the_regularizers_as_gsplat(monkeypatch):
    import simple_trainer

    configs = []
    with monkeypatch.context() as context:
        context.setattr(simple_trainer, "run_training", configs.append)
        for options in ([], ["--normal_start_iter", "50", "--dist_start_iter", "1"]):
            context.setattr(sys, "argv", ["simple_trainer.py", "--method", "2dgs", *options])
            simple_trainer.main()
    assert [(c.normal_start_iter, c.dist_start_iter) for c in configs] == [(7000, 3000), (50, 1)]

    render, distortion = simple_trainer.render, []

    def spy(gaussians, cameras, config, **kwargs):
        if config.info:  # not the images of the synthetic scene
            distortion.append(config.distortion)
        return render(gaussians, cameras, config, **kwargs)

    monkeypatch.setattr(simple_trainer, "render", spy)
    # Steps with the same settings share a compiled function, which calls the renderer once.
    for max_steps, expected in ((2, [False]), (3, [False, True])):
        distortion.clear()
        configs[1].max_steps = max_steps
        simple_trainer.run_training(configs[1])
        assert distortion == expected


@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
def test_example_simple_trainer_repeats_a_step_that_ran_out_of_intersections(monkeypatch, method):
    import simple_trainer

    render, capacities = simple_trainer.render, []

    def small(gaussians, cameras, config, **kwargs):
        if config.info:  # not the images of the synthetic scene
            capacities.append(config.max_intersections)
            config = replace(config, max_intersections=config.max_intersections or 64)
        return render(gaussians, cameras, config, **kwargs)

    cfg = simple_trainer.Config(method=method, max_steps=3, sh_degree=0)
    expected = simple_trainer.run_training(cfg)
    monkeypatch.setattr(simple_trainer, "render", small)
    result = simple_trainer.run_training(cfg)
    assert len(capacities) == 2 and capacities[0] is None and capacities[1] > 64
    assert result["loss"] == pytest.approx(expected["loss"], rel=1e-4)


def test_example_simple_trainer_undistorts_the_images(tmp_path: Path, monkeypatch):
    import simple_trainer

    scene = _write_mini_colmap_scene(tmp_path / "colmap")
    camera = "1 SIMPLE_RADIAL 32 32 40.0 16.0 16.0 0.5\n"
    (scene / "sparse" / "0" / "cameras.txt").write_text(camera, encoding="utf-8")
    frame = load_colmap_images(scene, undistort=True)[0]
    assert frame.camera.width < 32 and frame.mask is not None and not frame.mask.all()

    render, sizes = simple_trainer.render, set()

    def spy(gaussians, cameras, config, **kwargs):
        sizes.add((cameras.width, cameras.height))
        return render(gaussians, cameras, config, **kwargs)

    monkeypatch.setattr(simple_trainer, "render", spy)
    load_dataset, losses = simple_trainer.load_dataset, []
    for outside in (0.0, 1.0):  # the color of the pixels that the distorted image does not show

        def dataset(cfg, color=outside):
            data = load_dataset(cfg)

            def views(start):
                for view in data.views(start):
                    yield view._replace(rgb=jnp.where(view.mask[..., None], view.rgb, color))

            return data._replace(views=views)

        monkeypatch.setattr(simple_trainer, "load_dataset", dataset)
        cfg = simple_trainer.Config(
            data_dir=scene, resolution=1, max_steps=2, sh_degree=0, method="2dgs", num_workers=0
        )
        losses.append(simple_trainer.run_training(cfg)["loss"])
    assert sizes == {(frame.camera.width, frame.camera.height)}
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)


def test_eval_m360_checks_the_lpips_weights_before_training(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(_EXAMPLES_DIR / "benchmarks"))
    import eval_m360

    for variable in ("SPLATAX_LPIPS_ALEX_WEIGHTS", "SPLATAX_LPIPS_WEIGHTS"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    commands = []
    monkeypatch.setattr(eval_m360.subprocess, "run", lambda cmd, **_: commands.append(cmd))
    argv = ["eval_m360.py", "--mode", "run-configs", "--configs", "default", "--scenes", "garden"]
    argv += ["--out-dir", str(tmp_path), "--no-compilation-cache"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileNotFoundError, match="export_torch_lpips_weights"):
        eval_m360.main()
    assert not commands

    monkeypatch.setattr(sys, "argv", [*argv, "--lpips-backend", "gabor"])
    eval_m360.main()
    assert [cmd[cmd.index("--mode") + 1] for cmd in commands] == ["train", "eval"]


def test_av_trainer_requires_a_scene_and_refuses_pickled_data(tmp_path: Path, monkeypatch):
    import av_trainer

    monkeypatch.setattr(sys, "argv", ["av_trainer.py", "--result-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        av_trainer.main()

    np.savez(tmp_path / "scene.npz", images=np.array([None], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        av_trainer.load_scene_npz(tmp_path / "scene.npz")


def test_simple_viewer_listens_on_localhost_by_default(monkeypatch):
    import simple_viewer

    with patch("viser.ViserServer", side_effect=InterruptedError) as server:
        for options in ([], ["--host", "0.0.0.0"]):
            monkeypatch.setattr(sys, "argv", ["simple_viewer.py", *options])
            with pytest.raises(InterruptedError):
                simple_viewer.main()
    assert [call.kwargs["host"] for call in server.call_args_list] == ["127.0.0.1", "0.0.0.0"]


def test_simple_viewer_goes_on_after_a_failed_render(monkeypatch, capsys):
    import simple_viewer

    camera = SimpleNamespace(
        wxyz=np.array([1.0, 0.0, 0.0, 0.0]), position=np.zeros(3), fov=1.0, aspect=1.0
    )
    camera.on_update = lambda callback: setattr(camera, "moved", callback)
    images = []
    client = SimpleNamespace(
        camera=camera,
        scene=SimpleNamespace(set_background_image=lambda image, **_: images.append(image)),
    )

    class Server:
        gui = SimpleNamespace()
        polls = 0

        def on_client_connect(self, callback):
            callback(client)

        def get_clients(self):
            return {0: client}

        def stop(self):
            pass

    handles = {}

    def add(label, *_, initial_value, **__):
        handles[label] = SimpleNamespace(value=initial_value, on_update=lambda callback: callback)
        return handles[label]

    Server.gui.add_dropdown = Server.gui.add_slider = Server.gui.add_text = add
    calls = []

    def render(self, camera, **_):
        calls.append(camera)
        if len(calls) == 1:
            raise RuntimeError("out of memory")
        return np.zeros((4, 4, 3), np.uint8)

    class Changes(simple_viewer.Event):
        """The camera moves in the 20th waiting period, and the user stops the program in the 40th."""

        periods = 0

        def wait(self, timeout=None):
            self.periods += 1
            if self.periods == 20:
                assert len(calls) == 1 and not images
                assert "out of memory" in handles["Render FPS"].value
                camera.moved(camera)
            if self.periods == 40:
                raise KeyboardInterrupt
            return self.is_set()

    monkeypatch.setattr(simple_viewer, "Event", Changes)
    monkeypatch.setattr(simple_viewer.viser, "ViserServer", lambda **_: Server())
    monkeypatch.setattr(simple_viewer.UnifiedViewerRenderer, "render", render)
    monkeypatch.setattr(sys, "argv", ["simple_viewer.py"])
    simple_viewer.main()
    assert len(images) == 1
    assert capsys.readouterr().err.count("RuntimeError: out of memory") == 1


def test_simple_viewer_renders_synthetic_scene():
    import simple_viewer

    from splatax.data import ColmapCamera

    gaussians = simple_viewer._synthetic_gaussians(num_points=64)
    w2c = np.eye(4, dtype=np.float32)
    w2c[2, 3] = 3.2
    cam = ColmapCamera(world_to_camera=w2c, fx=48.0, fy=48.0, cx=24.0, cy=24.0, width=48, height=48)
    assert simple_viewer.UnifiedViewerRenderer(gaussians, mode="3dgs").render(cam).shape == (
        48,
        48,
        3,
    )


def _write_mini_endonerf_capture(root: Path, frames: int = 6, size: int = 32) -> Path:
    """A static camera at z = -2.5 in front of a plane at depth 3 whose color changes with time."""
    for name in ("images", "depth", "masks"):
        (root / name).mkdir(parents=True)
    # LLFF: columns down, right, back, position and (height, width, focal length)
    pose = np.array([[0, 1, 0, 0, size], [-1, 0, 0, 0, size], [0, 0, 1, -2.5, 36.0]])
    np.save(
        root / "poses_bounds.npy", np.tile(np.append(pose.reshape(-1), [0.5, 5.0]), (frames, 1))
    )
    mask = np.zeros((size, size), np.uint8)
    mask[24:, 24:] = 255  # a surgical tool
    for i in range(frames):
        color = np.full((size, size, 3), (60 + 30 * i, 120, 90), np.uint8)
        depth = np.full((size, size), 3, np.uint8)
        depth[0, 0] = 250  # an outlier far behind the scene
        for name, array in (("images", color), ("depth", depth), ("masks", mask)):
            Image.fromarray(array).save(root / name / f"{i:06d}.png")
    return root


def test_example_dynamic_surgical_evaluates_and_saves(tmp_path: Path):
    import dynamic_surgical_trainer as example

    cfg = example.Config(
        data_dir=_write_mini_endonerf_capture(tmp_path / "capture"),
        test_every=3,
        coarse_steps=2,
        fine_steps=6,
        init_max_points=300,
        lr_hexplane=0.1,
        lr_deform_mlp=0.05,
        result_dir=tmp_path / "out",
        save_ckpt=True,
        save_gif=True,
    )
    result = example.run_dynamic_training(cfg)
    with Image.open(tmp_path / "out" / "preview.gif") as gif:
        assert gif.size == (32, 32)

    # The saved model gives the renders of the evaluation, whose frames were not trained on.
    frames, test_frames, depths = example.load_frames(cfg)
    assert frames.times.tolist() == pytest.approx([0.0, 2 / 6, 3 / 6, 5 / 6])
    assert test_frames.times.tolist() == pytest.approx([1 / 6, 4 / 6])
    initial = example.initial_model(cfg, frames, depths)
    model = example.load_model(tmp_path / "out" / "model.msgpack", initial)
    psnrs = {"moving": [], "still": []}
    for frame in example.unstacked(test_frames):
        for name, shown in (("moving", model), ("still", model._replace(deformation=None))):
            rgb = np.clip(example.render_frame(shown, frame).rgb[0], 0.0, 1.0)
            error = (rgb - np.asarray(frame.images))[np.asarray(frame.masks)]
            psnrs[name].append(-10.0 * math.log10(np.mean(error**2)))
    assert result["val_psnr"] == pytest.approx(np.mean(psnrs["moving"]), abs=1e-3)
    assert abs(result["val_psnr"] - np.mean(psnrs["still"])) > 0.01


def test_example_dynamic_surgical_starts_from_the_requested_points(tmp_path: Path, monkeypatch):
    import dynamic_surgical_trainer as example

    capture = _write_mini_endonerf_capture(tmp_path / "capture")
    configs = []
    monkeypatch.setattr(example, "run_dynamic_training", configs.append)
    argv = ["dynamic_surgical_trainer.py", "--data_dir", str(capture), "--init_max_points", "5000"]
    monkeypatch.setattr(sys, "argv", argv)
    example.main()
    frames, _, depths = example.load_frames(configs[0])
    means = np.asarray(example.initial_model(configs[0], frames, depths).gaussians.means)
    assert len(means) == 5 * (32 * 32 - 8 * 8)  # all pixels of the five training frames
    # As in gsplat, outliers of the depth are cut at 1.5 times the far bound.
    assert means[:, 2].max() == pytest.approx(1.5 * 5.0 - 2.5)

    short = example.Config(data_dir=capture, test_every=2, max_frames=2)
    frames, test_frames, _ = example.load_frames(short)
    assert frames.times.tolist() == pytest.approx([0.0, 2 / 6])
    assert test_frames.times.tolist() == pytest.approx([1 / 6])


def test_example_dynamic_surgical_moves_all_gaussians_through_a_refinement(monkeypatch):
    import dynamic_surgical_trainer as example

    strategy = example.DefaultStrategy(refine_start_iter=1, refine_every=2, grow_grad2d=1e-7)
    monkeypatch.setattr(example, "DefaultStrategy", lambda: strategy)
    cfg = example.Config(coarse_steps=3, fine_steps=3, width=32, height=32, init_max_points=256)
    result = example.run_dynamic_training(cfg)
    assert math.isfinite(result["loss"]) and result["num_gaussians"] > 256


def test_example_dynamic_surgical_compiles_each_stage_once(monkeypatch):
    import dynamic_surgical_trainer as example

    render, capacities, initial = example.render, [], None

    def spy(gaussians, cameras, config, **kwargs):
        capacities.append(config.max_intersections)
        config = replace(config, max_intersections=config.max_intersections or initial)
        return render(gaussians, cameras, config, **kwargs)

    monkeypatch.setattr(example, "render", spy)
    cfg = example.Config(coarse_steps=3, fine_steps=3, width=32, height=32, init_max_points=256)
    expected = example.run_dynamic_training(cfg)
    assert capacities == [None, None]

    # A step that runs out of intersections is repeated with room for all of them.
    capacities.clear()
    initial = 64
    result = example.run_dynamic_training(cfg)
    assert capacities[0] is None and capacities[1] > 64
    assert result["loss"] == pytest.approx(expected["loss"], rel=1e-4)


def test_example_simple_trainer_2dgs_and_dynamic_smoke(tmp_path: Path):
    import dynamic_surgical_trainer
    import simple_trainer

    res_2d = simple_trainer.run_training(
        simple_trainer.Config(
            method="2dgs",
            max_steps=2,
            sh_degree=1,
            normal_start_iter=0,
            dist_start_iter=0,
            result_dir=tmp_path / "out_2dgs",
            save_ply=True,
            log_every=1,
        )
    )
    assert math.isfinite(res_2d["loss"])
    assert (tmp_path / "out_2dgs" / "splats.ply").exists()

    res_4d = dynamic_surgical_trainer.run_dynamic_training(
        dynamic_surgical_trainer.Config(
            coarse_steps=2,
            fine_steps=2,
            width=32,
            height=32,
            init_max_points=48,
            log_every=2,
        )
    )
    assert math.isfinite(res_4d["loss"])


@pytest.mark.parametrize("repeats", [0, 3])
def test_bench_fast_training(tmp_path: Path, monkeypatch, repeats):
    monkeypatch.syspath_prepend(str(_EXAMPLES_DIR / "benchmarks"))
    import json
    import statistics

    import bench_fast_training

    from splatax import io
    from splatax.metrics import LPIPS

    scene = _write_mini_colmap_scene(tmp_path / "scene")
    model, report = tmp_path / "fit.ply", tmp_path / "results" / "fit.json"

    def local_weights(net, backend):
        assert net == "alex" and backend == "pretrained"
        return LPIPS("alex", backend="gabor")

    monkeypatch.setattr(bench_fast_training, "LPIPS", local_weights)
    args = [
        str(scene),
        "--factor",
        "1",
        "--steps",
        "12",
        "--repeats",
        str(repeats),
        "--output-json",
        str(report),
        "--output-ply",
        str(model),
    ]
    if repeats:
        args.extend(["--fewer-gaussians", "--post-prune-opa", "0.04", "--cap-max", "4000"])
        args.extend(["--grow-grad2d", "0.0007"])
    bench_fast_training.main(args)
    result = json.loads(report.read_text())
    assert result["num_train"] == 3 and result["num_val"] == 1
    assert result["images_processed"] == 44
    assert result["gaussians"] == io.load_ply(model).num_gaussians
    assert math.isfinite(result["metrics"]["psnr"])
    assert len(result["timed_runs"]) == len(result["render_ms"]) == repeats
    assert result["backend"] in ("jax", "pallas", "cute")
    if repeats:
        assert all(len(row) == result["num_val"] for row in result["render_ms"])
        seconds = [row["seconds"] for row in result["timed_runs"]]
        render_ms = [t for row in result["render_ms"] for t in row]
        assert result["median_seconds"] == statistics.median(seconds) > 0
        assert result["metrics"]["median_render_ms"] == statistics.median(render_ms) > 0
        assert result["config"]["strategy"]["final_prune_iter"] == 9
        assert result["config"]["strategy"]["cap_max"] == 4000
        assert result["config"]["strategy"]["grow_grad2d"] == 0.0007
        assert result["config"]["strategy"]["final_prune_opa"] == 0.04
        assert result["config"]["strategy"]["final_prune_metric"] == "importance"
    else:
        assert "median_seconds" not in result and "median_render_ms" not in result["metrics"]
        assert result["config"]["strategy"]["final_prune_iter"] is None


@pytest.mark.parametrize(
    "options",
    [
        ["--cap-max", "0"],
        ["--repeats", "-1"],
        ["--post-prune-opa", "0"],
        ["--final-prune-metric", "opacity"],
        ["--fewer-gaussians", "--post-prune-opa", "1.1"],
    ],
)
def test_bench_fast_training_rejects_bad_settings(tmp_path, monkeypatch, options):
    monkeypatch.syspath_prepend(str(_EXAMPLES_DIR / "benchmarks"))
    import bench_fast_training

    with pytest.raises(SystemExit) as exc:
        bench_fast_training.main([str(tmp_path), "--factor", "1", *options])
    assert exc.value.code == 2
