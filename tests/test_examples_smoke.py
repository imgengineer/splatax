# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end synthetic smoke tests for user-facing scripts under ``examples/``."""

from __future__ import annotations

import math
import sys
from pathlib import Path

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


def test_example_simple_trainer_2dgs_and_dynamic_smoke(tmp_path: Path):
    import dynamic_surgical_trainer
    import simple_trainer_2dgs

    res_2d = simple_trainer_2dgs.run_training_2dgs(
        simple_trainer_2dgs.Config2DGS(
            max_steps=2,
            sh_degree=1,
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
