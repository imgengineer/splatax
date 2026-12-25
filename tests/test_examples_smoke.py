# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end synthetic smoke tests for user-facing scripts under ``examples/``."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from splatax.data import Frame, load_colmap_images
from splatax.train import load_checkpoint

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


def test_example_simple_trainer_bilagrid_orbax_and_colmap_val_smoke(tmp_path: Path):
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

    # 2. COLMAP via ColmapParser/ColmapDataset with normalize + val split + Orbax save & resume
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
    assert (ckpt_dir / "step_000002" / "metadata.json").exists()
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
            resume_from=ckpt_dir / "step_000002",
            checkpoint_dir=ckpt_dir,
            result_dir=tmp_path / "out2",
            cache_images=True,
            log_every=1,
        )
    )
    assert math.isfinite(res2["loss"]) and res2["num_gaussians"] > 0
    saved = simple_trainer.load_orbax_checkpoint(ckpt_dir / "step_000004")
    assert set(saved["opt_steps"].values()) == {4}
    assert int(saved["aux"]["bilateral_grid"]["opt_leaves"]["leaf_0"]) == 4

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
    assert names == ["step_000001", "step_000003"]

    resume = {"max_steps": 2, "resume_from": tmp_path / "ckpts" / "step_000001"}
    with pytest.raises(ValueError, match="normalize"):
        simple_trainer.run_training(config(**resume))
    simple_trainer.run_training(config(**resume, normalize=True))
    assert (tmp_path / "ckpts" / "step_000002").exists()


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


def test_examples_use_the_scene_scale_and_threshold_of_gsplat(tmp_path: Path, monkeypatch):
    """1.1 times the largest distance of a camera from their mean, and for 2DGS ``prune_opa=0.05``."""
    import simple_trainer
    import simple_trainer_2dgs

    data_dir = _write_mini_colmap_scene(tmp_path / "colmap")
    cfg = simple_trainer.Config(data_dir=data_dir, resolution=1)
    assert simple_trainer._load_dataset(cfg)[-1] == pytest.approx(1.1 * 0.225)

    settings = []

    class Strategy(simple_trainer_2dgs.DefaultStrategy):
        def initialize_state(self, scene_scale=1.0):
            settings.append((scene_scale, self.prune_opa))
            return super().initialize_state(scene_scale=scene_scale)

    monkeypatch.setattr(simple_trainer_2dgs, "DefaultStrategy", Strategy)
    simple_trainer_2dgs.run_training_2dgs(
        simple_trainer_2dgs.Config2DGS(data_dir=data_dir, resolution=1, max_steps=1, sh_degree=0)
    )
    assert settings == [(pytest.approx(1.1 * 0.225), 0.05)]


@pytest.mark.parametrize("absgrad,threshold", [(False, 0.0002), (True, 0.0006)])
def test_examples_raise_the_gradient_threshold_with_absgrad(monkeypatch, absgrad, threshold):
    """As ``splatax-train``: sums of absolute gradients are larger."""
    import simple_trainer
    import simple_trainer_2dgs

    thresholds = []

    class Strategy(simple_trainer.DefaultStrategy):
        def initialize_state(self, scene_scale=1.0):
            thresholds.append(self.grow_grad2d)
            return super().initialize_state(scene_scale=scene_scale)

    monkeypatch.setattr(simple_trainer, "DefaultStrategy", Strategy)
    monkeypatch.setattr(simple_trainer_2dgs, "DefaultStrategy", Strategy)
    simple_trainer.run_training(simple_trainer.Config(max_steps=0, absgrad=absgrad))
    simple_trainer_2dgs.run_training_2dgs(
        simple_trainer_2dgs.Config2DGS(max_steps=0, absgrad=absgrad)
    )
    assert thresholds == [threshold, threshold]


@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_example_simple_trainer_resumes_with_the_scene_scale_of_the_run(
    tmp_path: Path, monkeypatch, strategy: str
):
    import simple_trainer

    config = dict(sh_degree=0, strategy=strategy, checkpoint_dir=tmp_path, means_lr=1.0)
    simple_trainer.run_training(simple_trainer.Config(max_steps=1, **config))
    dataset, rates = simple_trainer._load_dataset, []
    scale = dataset(simple_trainer.Config())[-1]
    monkeypatch.setattr(simple_trainer, "_load_dataset", lambda cfg: (*dataset(cfg)[:-1], 1.0))
    monkeypatch.setattr(
        simple_trainer, "exponential_lr_decay", lambda step, *args: rates.append(args[0]) or 1e-3
    )
    resume = simple_trainer.Config(max_steps=2, resume_from=tmp_path / "step_000001", **config)
    simple_trainer.run_training(resume)
    assert rates == [scale] and scale != 1.0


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
    import simple_trainer_2dgs

    configs = []
    with monkeypatch.context() as context:
        context.setattr(simple_trainer_2dgs, "run_training_2dgs", configs.append)
        for options in ([], ["--normal_start_iter", "50", "--dist_start_iter", "1"]):
            context.setattr(sys, "argv", ["simple_trainer_2dgs.py", *options])
            simple_trainer_2dgs.main()
    assert [(c.normal_start_iter, c.dist_start_iter) for c in configs] == [(7000, 3000), (50, 1)]

    render, distortion = simple_trainer_2dgs.render, []

    def spy(gaussians, cameras, config, **kwargs):
        if config.info:  # not the images of the synthetic scene
            distortion.append(config.distortion)
        return render(gaussians, cameras, config, **kwargs)

    monkeypatch.setattr(simple_trainer_2dgs, "render", spy)
    # Steps with the same settings share a compiled function, which calls the renderer once.
    for max_steps, expected in ((2, [False]), (3, [False, True])):
        distortion.clear()
        configs[1].max_steps = max_steps
        simple_trainer_2dgs.run_training_2dgs(configs[1])
        assert distortion == expected


def test_example_simple_trainer_2dgs_repeats_a_step_that_ran_out_of_intersections(monkeypatch):
    import simple_trainer_2dgs

    render, capacities = simple_trainer_2dgs.render, []

    def small(gaussians, cameras, config, **kwargs):
        if config.info:  # not the images of the synthetic scene
            capacities.append(config.max_intersections)
            config = replace(config, max_intersections=config.max_intersections or 64)
        return render(gaussians, cameras, config, **kwargs)

    cfg = simple_trainer_2dgs.Config2DGS(max_steps=3, sh_degree=0)
    expected = simple_trainer_2dgs.run_training_2dgs(cfg)
    monkeypatch.setattr(simple_trainer_2dgs, "render", small)
    result = simple_trainer_2dgs.run_training_2dgs(cfg)
    assert len(capacities) == 2 and capacities[0] is None and capacities[1] > 64
    assert result["loss"] == pytest.approx(expected["loss"], rel=1e-4)


def test_example_simple_trainer_2dgs_undistorts_the_images(tmp_path: Path, monkeypatch):
    import simple_trainer_2dgs

    scene = _write_mini_colmap_scene(tmp_path / "colmap")
    camera = "1 SIMPLE_RADIAL 32 32 40.0 16.0 16.0 0.5\n"
    (scene / "sparse" / "0" / "cameras.txt").write_text(camera, encoding="utf-8")
    frame = load_colmap_images(scene, undistort=True)[0]
    assert frame.camera.width < 32 and frame.mask is not None and not frame.mask.all()

    render, sizes = simple_trainer_2dgs.render, set()

    def spy(gaussians, cameras, config, **kwargs):
        sizes.add((cameras.width, cameras.height))
        return render(gaussians, cameras, config, **kwargs)

    monkeypatch.setattr(simple_trainer_2dgs, "render", spy)
    cfg = simple_trainer_2dgs.Config2DGS(data_dir=scene, resolution=1, max_steps=2, sh_degree=0)
    load_image, losses = Frame.load_image, []
    for outside in (0.0, 1.0):  # the color of the pixels that the distorted image does not show
        monkeypatch.setattr(
            Frame,
            "load_image",
            lambda self, color=outside: jnp.where(self.mask[..., None], load_image(self), color),
        )
        losses.append(simple_trainer_2dgs.run_training_2dgs(cfg)["loss"])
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
    saved = load_checkpoint(tmp_path / "out" / "ckpt")
    model = example.build_components(cfg)
    assert model["data"][-1].tolist() == pytest.approx([0.0, 2 / 6, 3 / 6, 5 / 6])
    assert model["test_frames"][-1].tolist() == pytest.approx([1 / 6, 4 / 6])
    assert model["hexplane"].bounds == saved["metadata"]["hex_bounds"]
    for name in ("hexplane", "deform_net"):
        params = saved["aux"][name]["params"]
        for key, value in nnx.to_flat_state(nnx.state(model[name], nnx.Param)):
            value.set_value(params.pop(".".join(map(str, key))))
        assert not params
    psnrs = {"moving": [], "still": []}
    for image, mask, K, viewmat, t in zip(*model["test_frames"], strict=True):
        for name, networks in (
            ("moving", (model["hexplane"], model["deform_net"])),
            ("still", None),
        ):
            render = example.render_frame(saved["splats"], networks, viewmat, K, t, 32, 32).rgb
            error = (np.clip(render[0, ..., :3], 0.0, 1.0) - np.asarray(image))[np.asarray(mask)]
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
    model = example.build_components(configs[0])
    means = np.asarray(model["params"]["means"].get_value())
    assert len(means) == 5 * (32 * 32 - 8 * 8)  # all pixels of the five training frames
    # As in gsplat, outliers of the depth are cut at 1.5 times the far bound.
    assert means[:, 2].max() == pytest.approx(1.5 * 5.0 - 2.5)

    short = example.Config(data_dir=capture, test_every=2, max_frames=2)
    model = example.build_components(short)
    assert model["data"][-1].tolist() == pytest.approx([0.0, 2 / 6])
    assert model["test_frames"][-1].tolist() == pytest.approx([1 / 6])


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
    import simple_trainer_2dgs

    res_2d = simple_trainer_2dgs.run_training_2dgs(
        simple_trainer_2dgs.Config2DGS(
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
    assert (tmp_path / "out_2dgs" / "splats_2dgs.ply").exists()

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
