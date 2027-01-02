# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Scale the complete training schedule once, before loading any images."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.train import TrainConfig, _cli

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _command(*opts):
    with (
        patch.object(_cli, "load_colmap_images"),
        patch.object(_cli, "load_colmap_points", return_value=(None, None)),
        patch.object(_cli, "train_and_evaluate") as run,
    ):
        _cli.main(["scene", "--no-compilation-cache", *opts])
    return run.call_args.args[3], run.call_args.kwargs


def test_steps_scaler_default_and_explicit_milestones():
    cfg, opts = _command("--steps-scaler", "2", "--eval-steps", "7000", "16000")
    assert cfg.max_steps == 60000 and cfg.sh_degree_interval == 2000
    assert cfg.strategy == DefaultStrategy(
        refine_start_iter=1000, refine_stop_iter=30000, refine_every=200, reset_every=6000
    )
    assert opts["save_steps"] == (14000, 60000)
    assert opts["eval_steps"] == (14000, 32000, 60000)
    assert cfg.seed == 42
    cfg, opts = _command(
        "--steps",
        "30003",
        "--steps_scaler",
        "0.25",
        "--save-steps",
        "41",
        "103",
        "--eval-steps",
        "47",
        "--resume-from",
        "step_000005",
        "--mode",
        "2dgs",
    )
    assert cfg.max_steps == 7500 and cfg.sh_degree_interval == 250
    assert cfg.strategy == DefaultStrategy(
        refine_start_iter=125,
        refine_stop_iter=3750,
        refine_every=25,
        reset_every=750,
        prune_opa=0.05,
    )
    assert (cfg.normal_start_iter, cfg.dist_start_iter) == (7000, 3000)
    assert opts["save_steps"] == (10, 25, 7500) and opts["eval_steps"] == (11, 7500)
    assert opts["resume_from"] == Path("step_000005")


@pytest.mark.parametrize("cutoff,expected", [(-1, -1), (0, 0), (1001, 1501)])
def test_steps_scaler_mcmc(cutoff, expected):
    strategy = MCMCStrategy(cap_max=700000, noise_injection_stop_iter=cutoff)
    base = TrainConfig(strategy=strategy)
    assert base.scaled_steps(1) is base
    cfg = base.scaled_steps(1.5)
    assert cfg.strategy == MCMCStrategy(
        refine_start_iter=750,
        refine_stop_iter=37500,
        refine_every=150,
        noise_injection_stop_iter=expected,
        cap_max=700000,
    )
    assert base.max_steps == 30000 and base.strategy.refine_every == 100
    assert cfg.max_steps == 45000 and cfg.means_lr == base.means_lr
    assert cfg == base.scaled_steps(1.5)


def test_steps_scaler_training_phases_and_periods():
    cfg, _ = _command(
        "--steps-scaler",
        "2",
        "--resolution-schedule",
        "100:4,301:2",
        "--post-prune-every",
        "50",
        "--post-prune-stop-iter",
        "21000",
        "--grow-budget-max",
        "1234567",
        "--shN-update-every",
        "8",
    )
    assert cfg.resolution_schedule == ((200, 4), (602, 2))
    assert (cfg.strategy.post_prune_every, cfg.strategy.post_prune_stop_iter) == (100, 42000)
    assert cfg.shN_update_every == 8 and cfg.strategy.grow_budget_max == 1234567
    small = TrainConfig().scaled_steps(0.0001)
    assert small.max_steps == 3
    assert (
        small.sh_degree_interval == small.strategy.refine_every == small.strategy.reset_every == 1
    )
    assert small.strategy.post_prune_every == 0
    assert small.tile_bwd_stop_iter is None


def test_steps_scaler_drops_collapsed_schedule_phases_and_keeps_order():
    # Equal scaled cutoffs must keep the non-empty earlier phase instead of reversing order.
    cfg = TrainConfig(
        max_steps=2000,
        resolution_schedule=((1000, 4), (1050, 2)),
        batch_schedule=((1000, 4), (1050, 2)),
    ).scaled_steps(0.001)
    assert cfg.max_steps == 2
    assert cfg.resolution_schedule == ((1, 4),)
    assert cfg.batch_schedule == ((1, 4),)
    # Zero-length leading phases are dropped while later non-empty phases remain.
    tiny = TrainConfig.fast(fewer_gaussians=True).scaled_steps(0.001)
    assert tiny.max_steps == 1
    assert tiny.resolution_schedule == ()
    assert tiny.batch_schedule == ((1, 2),)
    # Direct construction with equal cutoffs preserves declaration order.
    manual = TrainConfig(resolution_schedule=((5, 4), (5, 2)))
    assert manual.resolution_schedule == ((5, 4), (5, 2))


@pytest.mark.parametrize("factor", ["0", "-1", "nan", "inf", "1e-20", "1e308"])
def test_steps_scaler_rejects_invalid_factors_before_loading(factor, capsys):
    with pytest.raises(SystemExit) as exc:
        _cli.main(["missing-scene", "--steps-scaler", factor])
    assert exc.value.code == 2
    assert "--steps-scaler" in capsys.readouterr().err


def test_simple_trainer_steps_scaler(monkeypatch):
    monkeypatch.syspath_prepend(str(_EXAMPLES))
    import simple_trainer

    observed = []

    def capture(cfg, strategy, scale):
        observed.append((cfg, strategy))
        raise StopIteration

    monkeypatch.setattr(
        simple_trainer, "load_dataset", lambda cfg: SimpleNamespace(scene_scale=1.0)
    )
    monkeypatch.setattr(simple_trainer, "make_train_step", capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "simple_trainer.py",
            "--max_steps",
            "100",
            "--steps-scaler",
            "3",
            "--strategy",
            "mcmc",
            "--save_steps",
            "8",
            "30",
        ],
    )
    with pytest.raises(StopIteration):
        simple_trainer.main()
    cfg, strategy = observed[0]
    assert (cfg.max_steps, cfg.sh_degree_interval, cfg.save_steps) == (300, 3000, [24, 90])
    assert (strategy.refine_every, strategy.refine_start_iter, strategy.refine_stop_iter) == (
        300,
        1500,
        75000,
    )
    assert strategy.noise_injection_stop_iter == -1


def test_eval_m360_forwards_steps_scaler_and_reports_actual_steps(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_EXAMPLES / "benchmarks"))
    import eval_m360

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_m360.py",
            "--mode",
            "run-configs",
            "--configs",
            "default",
            "--scenes",
            "garden",
            "--out-dir",
            str(tmp_path),
            "--max-steps",
            "20000",
            "--steps-scaler",
            "2.5",
            "--lpips-backend",
            "gabor",
            "--no-compilation-cache",
        ],
    )
    with patch("subprocess.run") as run:
        eval_m360.main()
    args = run.call_args_list[0].args[0]
    assert args[args.index("--steps-scaler") + 1] == "2.5"
    assert args[args.index("--max-steps") + 1] == "20000"
    path = tmp_path / "default/garden/stats.json"
    path.parent.mkdir(parents=True)
    result = dict(step=50000, psnr=30, ssim=0.9, lpips=0.1, num_gs=123, train_time_s=2.0)
    path.write_text(json.dumps(dict(steps_scaler=2.5, eval={"50k": result})))
    assert "| default | garden | 50000 |" in eval_m360.format_report(tmp_path, ["garden"])


def test_fast_steps_scaler_resolves_preset_then_scales_all_phases():
    cfg, opts = _command(
        "--strategy",
        "fast",
        "--fewer-gaussians",
        "--steps-scaler",
        "3",
        "--save-steps",
        "750",
        "--eval-steps",
        "400",
    )
    assert cfg.max_steps == 3000 and cfg.sh_degree_interval == 450
    assert cfg.batch_schedule == ((2400, 4), (3000, 2))
    assert cfg.resolution_schedule == ((900, 4), (1650, 2))
    assert cfg.strategy.refine_every == 120 and cfg.strategy.prune_every == 600
    assert (cfg.strategy.refine_start_iter, cfg.strategy.refine_stop_iter) == (180, 2100)
    assert cfg.strategy.final_prune_iter == 2250 and cfg.strategy.final_prune_opa == 0.03
    assert cfg.strategy.cap_max == 1900000 and cfg.sh0_lr == 0.0035
    assert opts["save_steps"] == (2250, 3000) and opts["eval_steps"] == (1200, 3000)
    cfg, _ = _command(
        "--strategy",
        "fast",
        "--steps",
        "2000",
        "--steps-scaler",
        "0.25",
        "--resolution-schedule",
        "100:4,300:2",
    )
    assert cfg.max_steps == 500 and cfg.sh_degree_interval == 100
    assert cfg.resolution_schedule == ((25, 4), (75, 2))
    assert cfg.strategy.final_prune_iter is None
    cfg = TrainConfig.fast(fewer_gaussians=True).scaled_steps(0.333)
    assert cfg.strategy.refine_every == 13 and cfg.strategy.prune_every == 65
    assert cfg.strategy.refines_at(65) and cfg.strategy.final_prune_iter == 249


def test_eval_m360_steps_scaler_reaches_sampler_and_checkpoints(monkeypatch, tmp_path):
    """A sweep forwards the raw settings. Its worker scales before loading the first image."""
    import contextlib

    import jax
    import numpy as np

    from splatax import Gaussians, data, train

    monkeypatch.syspath_prepend(str(_EXAMPLES / "benchmarks"))
    import eval_m360

    monkeypatch.setitem(eval_m360.CONFIGS["default"], "eval_steps", [2, 4])
    camera = SimpleNamespace(height=32, width=32, to_cameras=lambda: None)
    parser = SimpleNamespace(scene_scale=1.0, points=np.zeros((4, 3)), points_rgb=np.zeros((4, 3)))
    monkeypatch.setattr(data, "ColmapParser", lambda *args, **kw: parser)

    class Dataset:
        def __len__(self):
            return 1

        def to_frames(self, **kw):
            return [SimpleNamespace(camera=camera)]

    monkeypatch.setattr(data, "ColmapDataset", lambda *args, **kw: Dataset())
    seen = []

    def images(frames, *, steps, **kw):
        seen.append(steps)
        return contextlib.nullcontext([(0, None)] * steps)

    monkeypatch.setattr(data, "training_images", images)
    monkeypatch.setattr(Gaussians, "from_points", lambda *args, **kw: None)
    monkeypatch.setattr(
        jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: {"peak_bytes_in_use": 0})]
    )
    state = SimpleNamespace(pairs=SimpleNamespace(size=0))
    monkeypatch.setattr(
        train, "train_step", lambda x, y: (x, SimpleNamespace(loss=0.0, num_gaussians=4))
    )
    monkeypatch.setattr(eval_m360, "_save_gaussians", lambda *args: None)
    with patch.object(train, "create_state", return_value=state) as create:
        stats = eval_m360.run_train(
            "default", "garden", tmp_path, tmp_path, max_steps=4, steps_scaler=2.5
        )
    cfg = create.call_args.args[1]
    assert seen == [10] and stats["max_steps"] == cfg.max_steps == 10
    assert cfg.sh_degree_interval == 2500 and cfg.strategy.refine_every == 250
    assert [r["step"] for r in stats["checkpoints"].values()] == [5, 10]


@pytest.mark.parametrize(
    "config_name,fewer,cap_max", [("fast", False, 2_500_000), ("fast_fewer", True, 1_900_000)]
)
def test_eval_m360_fast_configs_run_and_format_report(
    monkeypatch, tmp_path, config_name, fewer, cap_max
):
    import jax
    import numpy as np

    from splatax import Gaussians, data, train
    from splatax.densify import FastStrategy

    monkeypatch.syspath_prepend(str(_EXAMPLES / "benchmarks"))
    import eval_m360

    monkeypatch.setitem(eval_m360.CONFIGS[config_name], "eval_steps", [4])
    monkeypatch.setitem(eval_m360.CONFIGS[config_name], "default_max_steps", 4)
    camera = SimpleNamespace(height=32, width=32, to_cameras=lambda: None)
    parser = SimpleNamespace(scene_scale=1.0, points=np.zeros((4, 3)), points_rgb=np.zeros((4, 3)))
    monkeypatch.setattr(data, "ColmapParser", lambda *args, **kw: parser)

    class Dataset:
        def __len__(self):
            return 1

        def to_frames(self, **kw):
            return [SimpleNamespace(camera=camera, camera_idx=0)]

    monkeypatch.setattr(data, "ColmapDataset", lambda *args, **kw: Dataset())
    monkeypatch.setattr(train._loop, "_batch_maker", lambda frames, cfg, f: lambda i, img: img)
    monkeypatch.setattr(
        train._loop,
        "_batches",
        lambda frames, cfg, start, sched, makers: (None for _ in sched),
    )
    monkeypatch.setattr(train._loop, "_phases", lambda *args, **kw: {})
    monkeypatch.setattr(Gaussians, "from_points", lambda *args, **kw: None)
    monkeypatch.setattr(
        jax, "devices", lambda: [SimpleNamespace(memory_stats=lambda: {"peak_bytes_in_use": 0})]
    )
    state = SimpleNamespace(pairs=SimpleNamespace(size=0))
    monkeypatch.setattr(
        train, "train_step", lambda x, y: (x, SimpleNamespace(loss=0.0, num_gaussians=4))
    )
    monkeypatch.setattr(eval_m360, "_save_gaussians", lambda *args: None)
    with patch.object(train, "create_state", return_value=state) as create:
        stats = eval_m360.run_train(config_name, "garden", tmp_path, tmp_path)
    cfg = create.call_args.args[1]
    assert isinstance(cfg.strategy, FastStrategy)
    assert cfg.max_steps == 4 and cfg.strategy.cap_max == cap_max
    assert bool(cfg.opacity_entropy) is fewer
    assert [r["step"] for r in stats["checkpoints"].values()] == [4]

    # Verify Table 4 formatting for fast configs.
    stats_path = tmp_path / config_name / "garden" / "stats.json"
    eval_row = dict(
        step=1000,
        psnr=29.1,
        ssim=0.881,
        lpips=0.129,
        num_gs=1_300_000,
        train_time_s=12.3,
        peak_mem_gb=1.8,
        render_ms_per_img=0.65,
    )
    stats_path.write_text(json.dumps(dict(steps_scaler=1.0, eval={"1k": eval_row})))
    md = eval_m360.format_report(tmp_path, ["garden"])
    assert "# Table 4: Fast Training" in md
    assert eval_m360.CONFIGS[config_name]["label"] in md
