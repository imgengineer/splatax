# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end synthetic smoke tests for user-facing scripts under ``examples/``."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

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


def test_example_simple_trainer_validates_as_it_trains(tmp_path: Path, monkeypatch):
    import simple_trainer

    render, modes = simple_trainer.rasterization, []

    def spy(*args, **kwargs):
        modes.append(kwargs.get("rasterize_mode", "classic"))
        return render(*args, **kwargs)

    monkeypatch.setattr(simple_trainer, "rasterization", spy)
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
    assert set(modes) == {"antialiased"}


def test_example_simple_trainer_2dgs_starts_the_regularizers_as_gsplat(monkeypatch):
    import simple_trainer_2dgs

    configs = []
    with monkeypatch.context() as context:
        context.setattr(simple_trainer_2dgs, "run_training_2dgs", configs.append)
        for options in ([], ["--normal_start_iter", "50", "--dist_start_iter", "1"]):
            context.setattr(sys, "argv", ["simple_trainer_2dgs.py", *options])
            simple_trainer_2dgs.main()
    assert [(c.normal_start_iter, c.dist_start_iter) for c in configs] == [(7000, 3000), (50, 1)]

    render, distloss = simple_trainer_2dgs.rasterization_2dgs, []

    def spy(*args, **kwargs):
        if "distloss" in kwargs:  # not the images of the synthetic scene
            distloss.append(kwargs["distloss"])
        return render(*args, **kwargs)

    monkeypatch.setattr(simple_trainer_2dgs, "rasterization_2dgs", spy)
    configs[1].max_steps = 3
    simple_trainer_2dgs.run_training_2dgs(configs[1])
    assert distloss == [False, False, True]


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
