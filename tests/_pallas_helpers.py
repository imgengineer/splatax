# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures and helpers for Pallas GPU parity and fallback tests."""

from __future__ import annotations

import contextlib
import os

import jax
import jax.numpy as jnp
import numpy as np

from splatax._src.scene.gaussian_scene import GaussianScene
from splatax.train import TrainConfig, Trainer, create_splats_from_points


@contextlib.contextmanager
def _backend_env(value: str | None):
    old = os.environ.get("SPLATAX_BACKEND")
    if value is None:
        os.environ.pop("SPLATAX_BACKEND", None)
    else:
        os.environ["SPLATAX_BACKEND"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("SPLATAX_BACKEND", None)
        else:
            os.environ["SPLATAX_BACKEND"] = old


def _rel_l2(a, b) -> float:
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a_f - b_f) / max(np.linalg.norm(b_f), 1e-12))


def _make_scene(seed: int = 0, n: int = 128, c: int = 2, sh_degree: int = 3):
    rng = np.random.default_rng(seed)
    means = jnp.asarray(rng.uniform(-0.8, 0.8, size=(n, 3)), dtype=jnp.float32)
    means = means.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 5.5, size=(n,)), dtype=jnp.float32))
    quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(np.exp(rng.uniform(-3.0, -1.6, size=(n, 3))), dtype=jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.15, 0.9, size=(n,)), dtype=jnp.float32)
    k_sh = (sh_degree + 1) ** 2
    coeffs = jnp.asarray(rng.standard_normal((n, k_sh, 3)) * 0.25, dtype=jnp.float32)
    vm = np.tile(np.eye(4, dtype=np.float32)[None], (c, 1, 1))
    if c > 1:
        vm[1, :3, 3] = np.array([0.2, -0.15, 0.3], dtype=np.float32)
    viewmats = jnp.asarray(vm)
    Ks = jnp.asarray(
        np.tile(
            np.array([[120.0, 0.0, 48.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float32)[
                None
            ],
            (c, 1, 1),
        )
    )
    bg = jnp.asarray(rng.uniform(0.1, 0.9, size=(c, 3)), dtype=jnp.float32)
    return means, quats, scales, opacities, coeffs, viewmats, Ks, bg


def _run_trainer_multistep(
    pts: jax.Array,
    cols: jax.Array,
    aniso_scales: jax.Array,
    rand_quats: jax.Array,
    viewmats: jax.Array,
    Ks: jax.Array,
    tgt: jax.Array,
    cfg: TrainConfig,
    steps: list[int],
    backend: str,
    init_shn_moments: tuple[jax.Array, jax.Array] | None = None,
    mcmc_noise_lr: float | None = None,
):
    scene: GaussianScene = create_splats_from_points(pts, cols, sh_degree=cfg.sh_degree)
    scene.splats["scales"].set_value(aniso_scales)
    scene.splats["quats"].set_value(rand_quats)
    trainer = Trainer(scene, cfg)
    if mcmc_noise_lr is not None:
        from splatax.densify import MCMCStrategy

        if isinstance(trainer.strategy, MCMCStrategy):
            trainer.strategy.noise_lr = float(mcmc_noise_lr)
    if init_shn_moments is not None:
        opt_shn = trainer.optimizers["shN"]
        p_shn = opt_shn.param_groups[0]["params"][0]
        st_shn = opt_shn._ensure_state(p_shn, p_shn.get_value())
        st_shn["exp_avg"] = jnp.array(init_shn_moments[0], copy=True)
        st_shn["exp_avg_sq"] = jnp.array(init_shn_moments[1], copy=True)
    losses = []
    with _backend_env(backend):
        for s in steps:
            metrics = trainer.train_step(s, viewmats, Ks, tgt, sync_loss=True)
            losses.append(float(metrics["loss"]))
    splats = {k: np.asarray(v.get_value()) for k, v in scene.splats.items()}
    moments = {}
    for k, opt in trainer.optimizers.items():
        p = opt.param_groups[0]["params"][0]
        st = opt.state[opt._param_key(p)]
        moments[k] = (np.asarray(st["exp_avg"]), np.asarray(st["exp_avg_sq"]))
    strat = {
        sk: np.asarray(sv)
        for sk, sv in trainer.strategy_state.items()
        if sk in ("grad2d", "count", "radii") and sv is not None
    }
    return losses, splats, moments, strat


def _assert_trainer_state_close(ref, cand, rel_tol: float = 5e-5, loss_tol: float = 1e-5):
    losses_r, sp_r, mom_r, st_r = ref
    losses_c, sp_c, mom_c, st_c = cand
    for lr, lc in zip(losses_r, losses_c, strict=True):
        assert abs(lr - lc) < loss_tol
    for k in sp_r:
        assert _rel_l2(sp_c[k], sp_r[k]) < rel_tol, f"splat {k} mismatch"
        mr, vr = mom_r[k]
        mc, vc = mom_c[k]
        assert _rel_l2(mc, mr) < rel_tol, f"exp_avg {k} mismatch"
        assert _rel_l2(vc, vr) < rel_tol, f"exp_avg_sq {k} mismatch"
    assert set(st_r.keys()) == set(st_c.keys())
    for sk in st_r:
        assert _rel_l2(st_c[sk], st_r[sk]) < rel_tol, f"strategy_state {sk} mismatch"
