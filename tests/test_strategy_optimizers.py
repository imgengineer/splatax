# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the strategies, their functions, the padding, and ``selective_adam``."""

from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from splatax import Cameras, Gaussians, render
from splatax._src.numerics import (
    _f32_to_bf16_sr,
    _f32_to_f16_sr,
    pack_moments,
    unpack_moments,
)
from splatax.densify import (
    DefaultStats,
    DefaultStrategy,
    FastStrategy,
    MCMCStrategy,
    add_noise,
    bucket_capacity,
    compute_relocation,
    duplicate,
    pad,
    relocate,
    remove,
    reset_opacities,
    sample_add,
    split,
    unpad,
)
from splatax.densify._ops_common import KeySequence, PaddedChange, _np_quat_to_rotmat
from splatax.densify._ops_mcmc import InPlaceChange, _first_above
from splatax.optim import SelectiveAdamState, selective_adam
from splatax.train import (
    TrainConfig,
    TwoStageScheduler,
    _cli,
    _refine,
    create_state,
    parse_resolution_schedule_arg,
)
from splatax.train._state import from_dict, to_dict


def test_compute_relocation_values():
    opacities = jnp.array([0.5, 0.8, 0.2], dtype=jnp.float32)
    scales = jnp.array([[0.1, 0.2, 0.3], [0.5, 0.5, 0.5], [0.2, 0.2, 0.2]], dtype=jnp.float32)
    new_opa, new_scales = compute_relocation(opacities, scales, jnp.array([1, 2, 3]))
    assert jnp.allclose(new_opa[0], opacities[0], atol=1e-5)
    assert jnp.allclose(new_scales[0], scales[0], atol=1e-5)
    # Copies of the new opacity cover together as much as the original, and are smaller.
    copies = jnp.array([1, 2, 3])
    np.testing.assert_allclose(1.0 - (1.0 - new_opa) ** copies, opacities, rtol=1e-5)
    assert jnp.all(new_scales[1:] < scales[1:])


def test_compute_relocation_with_many_copies():
    ratios = np.arange(1, 60)
    opacities = np.linspace(0.02, 0.98, ratios.size).astype(np.float32)
    got, scales = compute_relocation(
        jnp.asarray(opacities), jnp.ones((ratios.size, 3)), jnp.asarray(ratios)
    )
    for opacity, copies, new, scale in zip(opacities, ratios, got, scales[:, 0], strict=True):
        numbers = range(1, min(copies, 51) + 1)
        terms = [math.comb(numbers[-1], k) * -((-float(new)) ** k) / math.sqrt(k) for k in numbers]
        assert scale == pytest.approx(opacity / sum(terms), rel=1e-5)


@pytest.mark.parametrize("n_cols", [1, 2, 3])
def test_np_max_scale_is_bit_identical_to_trailing_axis_max(n_cols):
    from splatax.densify._ops_common import _np_max_scale

    log_scales = np.random.default_rng(0).normal(-4.0, 3.0, size=(4099, n_cols)).astype(np.float32)
    log_scales[7, 0] = np.nan
    log_scales[8, -1] = np.nan
    log_scales[9, 0] = np.inf
    log_scales[10] = -np.inf
    got = _np_max_scale(log_scales)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, np.max(np.exp(log_scales), axis=-1))
    # Device arrays are accepted directly (the non-bucketed DefaultStrategy path passes them).
    np.testing.assert_array_equal(_np_max_scale(jnp.asarray(log_scales)), got)


def _random_arrays(rng: np.random.Generator, n: int) -> tuple[Gaussians, SelectiveAdamState]:
    """Random Gaussians and random moments of their optimizer."""

    def normal(*shape: int, mean: float = 0.0, std: float = 1.0) -> jax.Array:
        return jnp.asarray(rng.normal(mean, std, size=(n, *shape)), dtype=jnp.float32)

    gaussians = Gaussians(
        means=normal(3),
        quats=normal(4),
        log_scales=normal(3, mean=-3.0),
        logit_opacities=normal(mean=-3.0, std=2.5),
        sh0=normal(1, 3),
        shN=normal(8, 3),
    )
    first, second = (jax.tree.map(lambda x: normal(*x.shape[1:]), gaussians) for _ in range(2))
    return gaussians, SelectiveAdamState(first, second, step=jnp.int32(7))


def _assert_trees_close(got, want) -> None:
    """Equal, except for rounding in the fields that are computed anew."""
    computed = ("means", "log_scales", "logit_opacities")
    leaves = jax.tree_util.tree_leaves_with_path(got)
    for (path, x), y in zip(leaves, jax.tree.leaves(want), strict=True):
        name = jax.tree_util.keystr(path)
        rtol = 1e-5 if path[-1] in [jax.tree_util.GetAttrKey(k) for k in computed] else 0.0
        np.testing.assert_allclose(x, y, rtol=rtol, atol=rtol, err_msg=name)


def _assert_bucket_matches_host(
    config: TrainConfig,
    step: int,
    capacity: int,
    gaussians: Gaussians,
    opt_state: SelectiveAdamState,
    stats: DefaultStats,
    expected: tuple,
    *,
    scene_scale: float = 1.0,
) -> int:
    """Refine arrays that are padded to ``capacity`` on the device, as the training does.

    ``expected`` holds the new Gaussians, moments, ``parents`` and the next key of the host.
    Returns the new capacity.
    """
    n = gaussians.num_gaussians

    def padded(tree):
        # Rows past n are inactive. They hold values that would be refined if they were read.
        def fill(x):
            return jnp.concatenate([x, jnp.ones((capacity - n, *x.shape[1:]), x.dtype)])

        return jax.tree.map(fill, tree)

    arrays = _refine.Arrays(
        to_dict(padded(gaussians)),
        to_dict(padded(opt_state.exp_avg)),
        to_dict(padded(opt_state.exp_avg_sq)),
        {"row": padded(jnp.arange(n, dtype=jnp.float32))},
    )
    stats, keys = padded(stats), KeySequence(jax.random.key(3))
    plan = _refine.start_refinement(config, step, arrays, stats, n, keys, scene_scale=scene_scale)
    _, n_new, _ = _refine.refine(
        config, step, arrays, stats, n, keys, plan, scene_scale=scene_scale, means_lr=0.0
    )
    want_gaussians, want_opt, parents, want_key = expected
    assert n_new == want_gaussians.num_gaussians
    rows = np.arange(n) if parents is None else parents
    np.testing.assert_array_equal(arrays.extras["row"][:n_new], rows)
    assert jax.random.key_data(keys.key).tolist() == jax.random.key_data(want_key).tolist()
    got = tuple(from_dict(x) for x in (arrays.params, arrays.exp_avgs, arrays.exp_avg_sqs))
    if parents is None or (
        isinstance(config.strategy, MCMCStrategy) and arrays.capacity == capacity
    ):
        # The arrays were changed in place, or not at all.
        assert all(jnp.all(x[n_new:] == 1.0) for x in jax.tree.leaves(got))
        got = unpad(got, n_new)
    else:
        want_gaussians, want_opt = pad(want_gaussians, want_opt, arrays.capacity)
    _assert_trees_close(got, (want_gaussians, want_opt.exp_avg, want_opt.exp_avg_sq))
    return arrays.capacity


@pytest.mark.parametrize(
    "step,options",
    [
        # Before the first opacity reset: growth by gradient, pruning by opacity only.
        (700, {}),
        # After it: oversized Gaussians are pruned too (a split parent can be too big, its
        # children not).
        (3500, {}),
        # Screen-size growth and pruning, revised child opacity, refine and reset in the same step.
        (6000, {"revised_opacity": True, "refine_scale2d_stop_iter": 7000}),
        # The screen-size statistic exists but its window is over.
        (9100, {"revised_opacity": True, "refine_scale2d_stop_iter": 7000}),
        # Only the Gaussians with the largest gradients fit into the budget.
        (700, {"grow_budget_max": 1500}),
        # Transparent Gaussians are removed after the densification, and the capacity shrinks.
        (4000, {"refine_stop_iter": 3900, "post_prune_every": 50, "post_prune_stop_iter": 5000}),
        # Nothing to do: every row stays where it is.
        (700, {"grow_grad2d": 1.0, "prune_opa": 0.0}),
    ],
    ids=["grow", "too_big", "screen_size+reset", "no_screen_size", "budget", "post_prune", "idle"],
)
def test_default_refine_device_plan_matches_host_refine(request, step, options):
    """The training refines padded arrays on the device as ``DefaultStrategy.refine`` does."""
    case = request.node.callspec.id
    rng = np.random.default_rng(11)
    n = 700
    gaussians, opt_state = _random_arrays(rng, n)
    radii = np.asarray(rng.uniform(0.0, 0.08, size=n), dtype=np.float32)
    strategy = DefaultStrategy(
        **{"grow_scale3d": 0.04, "prune_opa": 0.02, "prune_scale3d": 0.12, "prune_scale2d": 0.07}
        | options
    )
    stats = DefaultStats(
        jnp.asarray(rng.uniform(0.0, 4e-3, size=n), dtype=jnp.float32),
        jnp.asarray(rng.integers(0, 6, size=n), dtype=jnp.float32),
        jnp.asarray(radii) if strategy.refine_scale2d_stop_iter else None,
        num_initial=n,
    )
    keys = KeySequence(jax.random.key(3))
    refined = strategy.refine(step, gaussians, opt_state, stats, keys.next(), scene_scale=1.3)
    parents = refined[3]
    if case == "idle":
        assert parents is None
    else:
        copies = np.bincount(parents, minlength=n)
        # With the screen size, a Gaussian can be duplicated and split.
        most = {"post_prune": 1, "screen_size+reset": 3}.get(case, 2)
        assert set(copies) == set(range(most + 1))
    if case == "screen_size+reset":
        assert np.all(copies[radii > 0.07] == 0) and np.any(copies[radii > 0.05] == 2)
        assert refined[0].opacities.max() < 0.0401
        assert not np.any(refined[1].exp_avg.logit_opacities)
    if case == "budget":
        assert parents.shape[0] == 722  # 700 at step 500, along a parabola to 1500 at 15,000

    capacity = _assert_bucket_matches_host(
        TrainConfig(strategy=strategy, bucket_min_size=1, bucket_step=37),
        step,
        1024,
        gaussians,
        opt_state,
        stats,
        (*refined[:2], parents, keys.key),
        scene_scale=1.3,
    )
    # The old capacity stays if it suffices, except after a mere pruning.
    n_new = refined[0].num_gaussians
    if case == "post_prune" or n_new > 1024:
        assert capacity == 37 * math.ceil(n_new / 37)
    else:
        assert capacity == 1024


@pytest.mark.parametrize(
    "n_dead,cap_max,capacity",
    [
        (0, 400, 512),
        (40, 400, 512),
        (0, 2000, 512),
        (40, 2000, 512),
        (0, 2000, 400),
        (40, 2000, 400),
    ],
    ids=["idle", "relocate", "add", "relocate+add", "grow_add", "grow_relocate+add"],
)
def test_mcmc_refine_device_plan_matches_host_refine(n_dead, cap_max, capacity):
    """The training refines padded arrays on the device as ``MCMCStrategy.refine`` does."""
    rng = np.random.default_rng(23)
    n = 400
    gaussians, opt_state = _random_arrays(rng, n)
    logits = rng.normal(0.0, 1.5, size=n)
    dead = rng.choice(n, size=n_dead, replace=False)
    logits[dead] = -9.0
    gaussians = gaussians.replace(logit_opacities=jnp.asarray(logits, dtype=jnp.float32))
    strategy = MCMCStrategy(cap_max=cap_max, min_opacity=0.01, noise_injection_stop_iter=0)
    *refined, parents = strategy.refine(600, gaussians, opt_state, jax.random.key(3))
    keys = KeySequence(jax.random.key(3))
    n_add = min(cap_max, 420) - n
    for used in (n_dead, n_add):
        if used:
            keys.next()
    if n_dead == n_add == 0:
        assert parents is None
    else:
        assert parents.shape == (n + n_add,)
        moved = np.flatnonzero(parents[:n] != np.arange(n))
        np.testing.assert_array_equal(moved, np.sort(dead))
        assert not np.any(np.isin(parents, dead)), "a transparent Gaussian was copied"
        if n_dead:
            assert np.bincount(parents).max() > 2, "no Gaussian was sampled twice"
        if n_dead and n_add:
            # The new ones are also sampled from the relocated ones, whose parents they get.
            relocated = np.concatenate([dead, parents[dead]])
            assert np.isin(parents[n:], parents[relocated]).any(), "growth missed the relocated"

    new_capacity = _assert_bucket_matches_host(
        TrainConfig(strategy=strategy, bucket_min_size=capacity, bucket_step=64),
        600,
        capacity,
        gaussians,
        opt_state,
        DefaultStats(jnp.zeros(n), jnp.zeros(n)),
        (*refined, parents, keys.key),
    )
    assert new_capacity == (512 if capacity == 512 else 448)


def test_default_strategy_densify_prune_reset():
    n = 20
    # Small ones with a large gradient (duplicate), big ones (split), transparent ones (prune).
    log_scales = jnp.full((n, 3), -4.0).at[3:6].set(0.0)
    logits = jnp.full(n, 0.5).at[15:].set(-10.0)
    gaussians, opt_state = _random_arrays(np.random.default_rng(0), n)
    gaussians = gaussians.replace(log_scales=log_scales, logit_opacities=logits)
    params = {"gaussians": gaussians, "tag": jnp.arange(n, dtype=jnp.float32)}
    strategy = DefaultStrategy(
        prune_opa=0.01,
        grow_scale3d=0.05,
        refine_start_iter=0,
        refine_stop_iter=100,
        refine_every=1,
        reset_every=5,
    )
    stats = strategy.init(params)
    # Half of the image width times 0.02 is far above grow_grad2d. The last one is not visible.
    gradient = jnp.zeros((1, n, 2)).at[0, :6, 0].set(0.02).at[0, 14].set(0.02)
    radii = jnp.full((1, n, 2), 5.0).at[0, 14].set(0.0)
    stats = strategy.accumulate(stats, gradient, radii, width=64, height=64)
    np.testing.assert_allclose(stats.grad2d[:6], 0.02 * 32, rtol=1e-6)
    assert stats.count.tolist() == [1.0] * 14 + [0.0] + [1.0] * 5 and stats.grad2d[14] == 0.0

    params, opt_state, stats, parents = strategy.refine(
        1, params, opt_state, stats, jax.random.key(0)
    )
    # The kept ones, the copies, and the first and second halves of the split ones.
    assert parents.tolist() == [0, 1, 2, *range(6, 15), 0, 1, 2, 3, 4, 5, 3, 4, 5]
    np.testing.assert_array_equal(params["tag"], parents)
    new = params["gaussians"]
    for name, x in vars(new).items():
        np.testing.assert_array_equal(x[:15], getattr(gaussians, name)[parents[:15]])
    np.testing.assert_allclose(new.log_scales[15:], -np.log(1.6), rtol=1e-6)
    assert jnp.all(jnp.any(new.means[15:18] != new.means[18:], axis=-1))
    assert not any(jnp.any(x[12:]) for x in jax.tree.leaves(opt_state.exp_avg))
    assert stats.grad2d.shape == (21,) and not jnp.any(stats.grad2d) and stats.num_initial == n

    # The opacities are limited to twice prune_opa in every fifth step.
    params, opt_state, _, _ = strategy.refine(5, params, opt_state, stats, jax.random.key(0))
    np.testing.assert_allclose(params["gaussians"].opacities.max(), 0.02, rtol=1e-5)
    assert not jnp.any(opt_state.exp_avg.logit_opacities)
    assert jnp.any(opt_state.exp_avg.means)


def test_mcmc_strategy_relocate_add_noise():
    n = 20
    gaussians, opt_state = _random_arrays(np.random.default_rng(1), n)
    logits = jnp.full(n, 0.5).at[:4].set(-10.0)
    gaussians = gaussians.replace(logit_opacities=logits)
    strategy = MCMCStrategy(
        cap_max=30,
        noise_lr=1e2,
        refine_start_iter=0,
        refine_stop_iter=100,
        noise_injection_stop_iter=50,
        refine_every=1,
        min_opacity=0.01,
    )
    key = jax.random.key(0)
    params, opt_state, parents = strategy.refine(1, gaussians, opt_state, key)
    assert parents.shape == (21,)  # 5 % more
    np.testing.assert_array_equal(parents[4:n], np.arange(4, n))
    assert jnp.all(parents[:4] >= 4) and jnp.all(params.opacities > 0.01)
    np.testing.assert_array_equal(params.means, gaussians.means[parents])
    assert not any(jnp.any(x[n:]) for x in jax.tree.leaves(opt_state.exp_avg))
    assert strategy.refine(100, params, opt_state, key)[2] is None

    # The noise moves the transparent Gaussians, until step 50.
    params = params.replace(logit_opacities=jnp.full(21, -7.0).at[0].set(10.0))
    moved = jax.jit(strategy.add_noise)(1, params, key, 1e-3)
    assert jnp.all(jnp.any(moved.means[1:] != params.means[1:], axis=-1))
    np.testing.assert_allclose(moved.means[0], params.means[0], atol=1e-6)
    _assert_trees_close(moved.replace(means=params.means), params)
    np.testing.assert_array_equal(strategy.add_noise(50, params, key, 1e-3).means, params.means)


def test_densification_functions_carry_all_arrays_along():
    """Parameters, further arrays and moments get the rows that ``parents`` names."""
    n = 12
    gaussians, opt_state = _random_arrays(np.random.default_rng(2), n)
    # The optimizer state of another array of the parameters, and one of Optax itself.
    params = {"gaussians": gaussians, "label": jnp.arange(n)}
    adam_state = optax.adam(1e-3).init({"gaussians": gaussians, "feature": jnp.ones((n, 2))})
    opt_state = (opt_state, adam_state)
    mask, key = jnp.arange(n) % 5 == 0, jax.random.key(0)
    results = {
        "duplicate": duplicate(params, opt_state, mask),
        "split": split(params, opt_state, mask, key),
        "remove": remove(params, opt_state, mask),
        "relocate": relocate(params, opt_state, mask, key),
        "sample_add": sample_add(params, opt_state, 5, key),
    }
    rows = {"duplicate": 15, "split": 15, "remove": 9, "relocate": 12, "sample_add": 17}
    for name, (new, new_opt, parents) in results.items():
        assert parents.shape == (rows[name],) and parents.dtype == jnp.int32, name
        np.testing.assert_array_equal(new["label"], parents, err_msg=name)
        np.testing.assert_array_equal(new["gaussians"].sh0, gaussians.sh0[parents], err_msg=name)
        moments = new_opt[0].exp_avg.sh0
        is_new = ~jnp.any(moments, axis=(1, 2))
        # A relocated Gaussian keeps its moments, and those of its new parent restart.
        origin = jnp.arange(n) if name == "relocate" else parents
        np.testing.assert_array_equal(
            moments[~is_new], opt_state[0].exp_avg.sh0[origin][~is_new], err_msg=name
        )
        assert (jnp.sum(is_new) > 0) == (name != "remove")
        assert new_opt[0].step == 7
        assert {x.shape[0] for x in jax.tree.leaves(new_opt) if x.ndim} == {rows[name]}

    assert results["split"][2].tolist() == [1, 2, 3, 4, 6, 7, 8, 9, 11, 0, 5, 10, 0, 5, 10]
    for name in ("relocate", "sample_add"):  # The copies and their original look alike.
        new, _, parents = results[name]
        first = jnp.argmax(parents[:, None] == parents, axis=0)
        for x in (new["gaussians"].log_scales, new["gaussians"].logit_opacities):
            np.testing.assert_allclose(x, x[first], rtol=1e-6)

    new, new_opt = reset_opacities(params, opt_state, 0.01)
    assert new["gaussians"].opacities.max() < 0.0101 and new["label"] is params["label"]
    assert not jnp.any(new_opt[0].exp_avg_sq.logit_opacities) and jnp.any(new_opt[0].exp_avg.means)
    noisy = add_noise(params, key, 1.0, t=0.5)["gaussians"]
    assert jnp.any(noisy.means != gaussians.means)

    with pytest.raises(ValueError, match="must contain one Gaussians object, got 0"):
        remove({"means": gaussians.means}, opt_state, mask)
    with pytest.raises(ValueError, match="All parameters need 12 rows"):
        remove({"gaussians": gaussians, "label": jnp.arange(5)}, opt_state, mask)
    with pytest.raises(ValueError, match="arrays of opt_state need 12 rows"):
        remove(params, optax.adam(1e-3).init(jnp.zeros((5, 3))), mask)


def test_revised_opacity_keeps_the_transmittance_of_a_split_gaussian():
    gaussians, opt_state = _random_arrays(np.random.default_rng(3), 6)
    mask, key = jnp.ones(6, dtype=jnp.bool_), jax.random.key(0)
    halves, _, _ = split(gaussians, opt_state, mask, key, revised_opacity=True)
    np.testing.assert_allclose(
        (1.0 - halves.opacities[:6]) * (1.0 - halves.opacities[6:]),
        1.0 - gaussians.opacities,
        rtol=1e-5,
    )


def test_pad_appends_gaussians_that_do_not_change_the_image():
    n = 20
    rng = np.random.default_rng(4)
    gaussians, opt_state = _random_arrays(rng, n)
    gaussians = gaussians.replace(
        means=gaussians.means.at[:, 2].add(5.0), logit_opacities=jnp.ones(n)
    )
    strategy = DefaultStrategy()
    params, stats = {"gaussians": gaussians, "tag": jnp.arange(n)}, strategy.init(gaussians)
    padded, (padded_opt, padded_stats) = pad(params, (opt_state, stats), 32)
    arrays = jax.tree.leaves((padded, padded_opt, padded_stats))
    assert {x.shape[0] for x in arrays if x.ndim} == {32}
    K = jnp.array([[[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]])
    cameras = Cameras(jnp.eye(4)[None], K, 32, 32)
    images = [render(g, cameras).rgb for g in (gaussians, padded["gaussians"])]
    assert images[0].max() > 0.1
    np.testing.assert_allclose(images[1], images[0], atol=1e-6)
    before = (params, opt_state, stats)
    for x, y in zip(
        jax.tree.leaves(unpad((padded, padded_opt, padded_stats), n)),
        jax.tree.leaves(before),
        strict=True,
    ):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="must contain one Gaussians object"):
        pad(gaussians.means, opt_state, 32)


def test_bucket_capacity():
    for n, capacity in [
        (0, 1024),
        (1024, 1024),
        (1025, 2048),
        (524_288, 524_288),
        (524_289, 655_360),
        (700_000, 786_432),
        (1_048_577, 1_310_720),
    ]:
        assert bucket_capacity(n) == capacity
    assert bucket_capacity(0, min_size=0) == 1
    assert bucket_capacity(65, min_size=64) == 128
    assert bucket_capacity(65, min_size=64, step=50) == 100
    assert bucket_capacity(10, min_size=64, step=50) == 64
    for n in range(600_000, 5_000_000, 123_457):
        assert n <= bucket_capacity(n) <= 1.25 * n


def test_gpu_multinomial_sample_2level_exactness_and_distribution():
    """2-level GPU multinomial never samples dead/zero rows, is cap-invariant, and matches weights."""
    from splatax.densify._ops_mcmc import _gpu_multinomial_sample_2level

    rng = np.random.default_rng(101)
    n = 2500
    w = rng.uniform(0.01, 1.0, size=(n,)).astype(np.float32)
    dead_mask = (np.arange(n) % 3 == 0) | (np.arange(n) > 2100)
    w[dead_mask] = 0.0
    key = jax.random.key(314)

    # Bit-exact across cap sizes crossing 1024-block boundaries and varying k_samples
    s_ref = np.asarray(_gpu_multinomial_sample_2level(jnp.asarray(w), 4096, key, jnp.int32(n)))
    assert not np.any(dead_mask[s_ref]), "Zero-weight/dead row was sampled!"
    for cap in (3072, 8192):
        w_pad = np.zeros((cap,), dtype=np.float32)
        w_pad[:n] = w
        s_pad = np.asarray(
            _gpu_multinomial_sample_2level(jnp.asarray(w_pad), 16384, key, jnp.int32(n))
        )[:4096]
        np.testing.assert_array_equal(s_pad, s_ref)

    # Single nonzero element at index n - 1
    w_single = np.zeros((3000,), dtype=np.float32)
    w_single[2999] = 1.0
    s_single = np.asarray(
        _gpu_multinomial_sample_2level(jnp.asarray(w_single), 512, key, jnp.int32(3000))
    )
    assert np.all(s_single == 2999)

    # All-zero weights fallback stays within [0, n_active)
    w_zero = np.zeros((2048,), dtype=np.float32)
    s_zero = np.asarray(
        _gpu_multinomial_sample_2level(jnp.asarray(w_zero), 256, key, jnp.int32(137))
    )
    assert np.all((s_zero >= 0) & (s_zero < 137))

    # Distribution sanity check over 4 weighted buckets
    w4 = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32)
    draws = np.asarray(_gpu_multinomial_sample_2level(w4, 40000, key, jnp.int32(4)))
    freqs = np.bincount(draws, minlength=4) / 40000.0
    np.testing.assert_allclose(freqs, [0.1, 0.2, 0.3, 0.4], atol=0.01)


def test_two_stage_scheduler():
    """The first stage trains on one frame, and the second one on all of them."""
    sched = TwoStageScheduler(coarse_steps=10, fine_steps=90, coarse_frame_index=0)
    s0 = sched.step(0, num_frames=5)
    assert s0.stage == "coarse" and s0.frame_index == 0 and not s0.shuffle
    s10 = sched.step(10, num_frames=5)
    assert s10.stage == "fine" and s10.frame_index == 0 and s10.shuffle
    s13 = sched.step(13, num_frames=5)
    assert s13.stage == "fine" and s13.frame_index == 3 and s13.shuffle


def _jax_selective_adam_ref(
    param: jax.Array,
    grad: jax.Array,
    exp_avg: jax.Array,
    exp_avg_sq: jax.Array,
    valid: jax.Array | None,
    lr: float,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-15,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure JAX SelectiveAdam reference for one leaf."""
    if param.size == 0:
        return param, exp_avg, exp_avg_sq
    m_new = b1 * exp_avg + (1.0 - b1) * grad
    v_new = b2 * exp_avg_sq + (1.0 - b2) * (grad * grad)
    p_new = param - lr * m_new / (jnp.sqrt(v_new) + eps)
    if valid is not None:
        mask = jnp.asarray(valid, dtype=jnp.bool_).reshape((-1,) + (1,) * (param.ndim - 1))
        return (
            jnp.where(mask, p_new, param),
            jnp.where(mask, m_new, exp_avg),
            jnp.where(mask, v_new, exp_avg_sq),
        )
    return p_new, m_new, v_new


@pytest.mark.parametrize("bias", ["schedule", "per_field"])
def test_selective_adam_updates_only_the_visible_rows(bias):
    """The transformation matches the plain formulas over three steps, also inside ``jax.jit``."""
    rng = np.random.default_rng(5)
    params, _ = _random_arrays(rng, 24)
    if bias == "schedule":
        rate = optax.exponential_decay(1e-2, 1, 0.5)
        rates = [jax.tree.map(lambda _, s=s: float(rate(s)), params) for s in range(3)]
    else:
        rate = Gaussians(1e-2, 2e-2, 3e-2, optax.linear_schedule(4e-2, 0.0, 4), 5e-2, 6e-2)
        rates = [rate.replace(logit_opacities=4e-2 * (1 - s / 4)) for s in range(3)]
    tx = selective_adam(rate, b1=0.8, b2=0.99, eps=1e-8)
    update = jax.jit(lambda g, s, p, visible: tx.update(g, s, p, visibility=visible))
    state = tx.init(params)
    want = (params, state.exp_avg, state.exp_avg_sq)
    for step in range(3):
        grads, _ = _random_arrays(rng, 24)
        visible = jnp.asarray(rng.random(24) < 0.6)
        updates, state = update(grads, state, params, visible)
        assert not any(jnp.any(u[~visible]) for u in jax.tree.leaves(updates))
        params = optax.apply_updates(params, updates)
        leaves = [
            _jax_selective_adam_ref(p, g, m, v, visible, lr, b1=0.8, b2=0.99, eps=1e-8)
            for p, g, m, v, lr in zip(
                *map(jax.tree.leaves, (want[0], grads, *want[1:], rates[step])), strict=True
            )
        ]
        want = tuple(
            jax.tree.unflatten(jax.tree.structure(params), [leaf[i] for leaf in leaves])
            for i in range(3)
        )
        assert state.step == step + 1
        for got, expected in zip((params, state.exp_avg, state.exp_avg_sq), want, strict=True):
            for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
                np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)


def test_bf16_moments_stochastic_rounding_unbiased():
    """Stochastic rounding prevents b2=0.999 second-moment stalling in bfloat16."""
    v = jnp.full((8192,), 1e-8, dtype=jnp.bfloat16)
    v0 = float(v[0].astype(jnp.float32))
    for step in range(200):
        v = _f32_to_bf16_sr(v.astype(jnp.float32) * jnp.float32(0.999), jnp.asarray(step))
    ratio = float(jnp.mean(v.astype(jnp.float32))) / v0
    assert abs(ratio - (0.999**200)) < 0.01
    assert jnp.all(_f32_to_bf16_sr(jnp.zeros((64,), jnp.float32), jnp.asarray(7)) == 0)
    assert jnp.all(
        jnp.isfinite(_f32_to_bf16_sr(jnp.full((64,), 3.38953139e38, jnp.float32), jnp.asarray(7)))
    )

    tx = selective_adam(1e-3, moments="bfloat16")
    params = jnp.ones((16, 3), dtype=jnp.float32)
    updates, state = tx.update(jnp.full((16, 3), 0.1, jnp.float32), tx.init(params), params)
    assert updates.dtype == jnp.float32 and jnp.all(updates < 0.0)
    assert state.exp_avg.dtype == state.exp_avg_sq.dtype == jnp.bfloat16


def test_random_rounding_to_float16():
    """It keeps the mean, and the numbers that a float16 can hold."""
    x = jnp.asarray([0.1234567, -3e-3])[:, None]
    rounded = _f32_to_f16_sr(jnp.broadcast_to(x, (2, 1 << 16)), jnp.int32(3))
    assert rounded.dtype == jnp.float16 and all(len(np.unique(row)) == 2 for row in rounded)
    np.testing.assert_allclose(rounded.astype(jnp.float32).mean(axis=1), x[:, 0], rtol=1e-5)
    numbers = [0.0, -0.0, 1.0, -0.333, 65504.0, 1e-7, 6e-8, np.inf, np.nan]
    exact = jnp.asarray(numbers, dtype=jnp.float16)
    got = _f32_to_f16_sr(exact.astype(jnp.float32), jnp.int32(7))
    np.testing.assert_array_equal(got, exact)


def test_packed_moments():
    """Each code stands for itself, and the rounding keeps the mean of both moments."""
    codes = jnp.arange(64, 1 << 16, dtype=jnp.uint16)  # Those below 64 have no second moment.
    np.testing.assert_array_equal(pack_moments(*unpack_moments(codes), jnp.int32(3)), codes)
    for x in unpack_moments(jnp.arange(64, dtype=jnp.uint16)):
        np.testing.assert_array_equal(x, 0.0)
    np.testing.assert_array_equal(pack_moments(jnp.zeros(64), jnp.zeros(64), jnp.int32(7)), 0)

    root = jnp.asarray([1e-11, 3e-8, 2e-5, 7e-3])[:, None]
    ratio = jnp.asarray([0.3, -0.01, 6.5, -1.7])[:, None]
    want = [jnp.broadcast_to(x, (4, 1 << 16)) for x in (ratio * root, root**2)]
    got = unpack_moments(pack_moments(*want, jnp.int32(5)))
    for x, y, rtol in zip(got, want, (0.02, 2e-3), strict=True):
        np.testing.assert_allclose(x.mean(axis=1), y[:, 0], rtol=rtol)
    np.testing.assert_array_less(jnp.abs(got[1] / want[1] - 1.0), 0.07)
    # Larger numbers get the largest code.
    m, v = unpack_moments(pack_moments(jnp.full(4, -9.0), jnp.ones(4), jnp.int32(0)))
    np.testing.assert_allclose(v, 2.0**-14, rtol=0.04)
    np.testing.assert_allclose(m / jnp.sqrt(v), -7.0, rtol=0.01)

    tx = selective_adam(1e-3, moments="packed")
    params, visibility = jnp.ones((16, 15, 3)), jnp.arange(16) < 12
    grads = jnp.full_like(params, 1e-4)
    updates, state = tx.update(grads, tx.init(params), params, visibility=visibility)
    np.testing.assert_allclose(updates[:12], -1e-3 * 0.1 / np.sqrt(1e-3), rtol=1e-4)
    assert not jnp.any(updates[12:]) and not jnp.any(state.exp_avg_sq[12:])
    assert state.exp_avg.size == 0 and state.exp_avg_sq.dtype == jnp.uint16


def test_rmsprop_row_second_moment_optimizer():
    """One float32 second moment per row, which also decays without gradients."""
    tx = selective_adam(1e-3, moments="rmsprop_row")
    params = jnp.ones((16, 15, 3), dtype=jnp.float32)
    vis = jnp.arange(16) < 12
    g = jnp.full((16, 15, 3), 0.1, dtype=jnp.float32)
    updates, st = tx.update(g, tx.init(params), params, visibility=vis)
    np.testing.assert_allclose(updates[:12], -1e-3 / np.sqrt(1e-3), rtol=1e-6)
    np.testing.assert_allclose(st.exp_avg_sq[:12], 0.001 * 0.01, rtol=1e-6)
    assert not jnp.any(updates[12:]) and not jnp.any(st.exp_avg_sq[12:])
    assert st.exp_avg.shape == (16, 0, 1) and st.exp_avg.size == 0
    assert st.exp_avg_sq.dtype == jnp.float32 and st.exp_avg_sq.shape == (16, 1, 1)
    updates, new = tx.update(jnp.zeros_like(g), st, params, visibility=vis)
    assert not jnp.any(updates)
    np.testing.assert_allclose(new.exp_avg_sq[:12], st.exp_avg_sq[:12] * 0.999, rtol=1e-6)


def test_tile_grad_mask_and_downsample():
    """Verify Horvitz-Thompson tile mask unbiasedness/identity and box-downsampled intrinsics."""
    from splatax.losses._losses import _mask_tile_gradients_unbiased
    from splatax.train._batch import _downsample

    rng = np.random.default_rng(1)
    g = jnp.asarray(rng.normal(0.0, 1.0, (1, 32, 48, 3)).astype(np.float32))
    x = jnp.zeros_like(g)
    g_id = jax.vjp(lambda z: _mask_tile_gradients_unbiased(z, jnp.float32(1.0), jnp.int32(0)), x)[
        1
    ](g)[0]
    np.testing.assert_array_equal(np.asarray(g_id), np.asarray(g))
    vjp_ht = jax.jit(
        lambda s: jax.vjp(lambda z: _mask_tile_gradients_unbiased(z, jnp.float32(0.5), s), x)[1](g)[
            0
        ]
    )
    est = np.mean([np.asarray(vjp_ht(jnp.int32(s))) for s in range(400)], axis=0)
    assert np.linalg.norm(est - np.asarray(g)) / np.linalg.norm(np.asarray(g)) < 0.08
    g_uw = jax.vjp(
        lambda z: _mask_tile_gradients_unbiased(z, jnp.float32(0.5), jnp.int32(3), reweight=False),
        x,
    )[1](g)[0]
    assert np.all((np.asarray(g_uw) == 0.0) | np.isclose(np.asarray(g_uw), np.asarray(g)))

    img = jnp.ones((1, 65, 97, 3), dtype=jnp.float32)
    K = jnp.array([[[200.0, 0.0, 48.0], [0.0, 160.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    ds, ks_ds = _downsample(img, K, 2)
    assert ds.shape == (1, 32, 48, 3) and ds.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(ds), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(ks_ds[0]), [[100.0, 0.0, 24.0], [0.0, 80.0, 16.0], [0.0, 0.0, 1.0]], atol=1e-6
    )


def test_default_refine_target_budget_caps_growth():
    """The Gaussians with the largest gradients take up the budget."""
    n = 32
    gaussians = Gaussians.create(
        jnp.zeros((n, 3)), jnp.eye(4)[:1].repeat(n, 0), jnp.full((n, 3), 0.01), jnp.full(n, 0.9),
        jnp.full((n, 3), 0.5),
    )  # fmt: skip
    strategy = DefaultStrategy(
        grow_budget_max=40, refine_start_iter=0, refine_stop_iter=101, refine_every=100
    )
    order = np.random.default_rng(6).permutation(n)
    stats = DefaultStats(jnp.linspace(0.01, 1.0, n)[order], jnp.ones(n), num_initial=n)
    *_, parents = strategy.refine(100, gaussians, (), stats, jax.random.key(0))
    np.testing.assert_array_equal(parents, [*range(n), *np.flatnonzero(order >= n - 8)])


def test_strategies_and_schedules_reject_bad_settings():
    assert parse_resolution_schedule_arg("") == ()
    assert parse_resolution_schedule_arg(" 10000:2 , 4000:4 ") == ((4000, 4), (10000, 2))
    for bad in ("4000", "4000:2:1", "4000:4,", "-1:2", "4000:0", "abc:2"):
        with pytest.raises(ValueError):
            parse_resolution_schedule_arg(bad)
    for bad in (
        {"grow_budget_max": 0},
        {"post_prune_every": 50},
        {"post_prune_every": -1, "post_prune_stop_iter": 10},
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            DefaultStrategy(**bad)


def test_command_line_options_reach_the_settings(tmp_path, monkeypatch):
    points = jnp.zeros((8, 3), dtype=jnp.float32)
    captured: list[TrainConfig] = []
    monkeypatch.setattr(_cli, "load_colmap_images", lambda *a, **kw: ["frame"])
    monkeypatch.setattr(_cli, "load_colmap_points", lambda *a, **kw: (points, points))
    monkeypatch.setattr(_cli, "train_and_evaluate", lambda f, p, c, cfg, **kw: captured.append(cfg))

    def config_of(*options: str) -> TrainConfig:
        _cli.main([str(tmp_path), *options])
        return captured.pop()

    cfg = config_of(
        *("--steps", "1000", "--bucket-step", "1048576", "--storage", "rmsprop_row"),
        *("--shn-active-ratio", "0.3", "--shn-active-start-iter", "500"),
        *("--shn-active-update-every", "100", "--tile-bwd-keep-ratio", "0.5"),
        *("--tile-bwd-start-iter", "400", "--tile-bwd-stop-iter", "900"),
        *("--resolution-schedule", "200:4,600:2", "--grow-budget-max", "250000"),
        *("--post-prune-every", "100", "--post-prune-stop-iter", "800"),
        *("--post-prune-opa", "0.02"),
    )
    assert cfg.max_steps == 1000
    assert cfg.use_bucketing is True and cfg.bucket_step == 1 << 20
    assert cfg.storage == "rmsprop_row"
    assert cfg.shn_active_ratio == pytest.approx(0.3)
    assert (cfg.shn_active_start_iter, cfg.shn_active_update_every) == (500, 100)
    assert cfg.tile_bwd_keep_ratio == pytest.approx(0.5)
    assert (cfg.tile_bwd_start_iter, cfg.tile_bwd_stop_iter) == (400, 900)
    assert cfg.resolution_schedule == ((200, 4), (600, 2))
    strategy = cfg.strategy
    assert isinstance(strategy, DefaultStrategy) and strategy.grow_budget_max == 250000
    assert (strategy.post_prune_every, strategy.post_prune_stop_iter) == (100, 800)
    assert strategy.post_prune_opa == pytest.approx(0.02)

    for options, bucketing in (
        ([], True),
        (["--use-bucketing"], True),
        (["--no-use-bucketing"], False),
    ):
        cfg = config_of(*options)
        assert cfg.use_bucketing is bucketing and cfg.bucket_step is None
    for options in (
        ["--bucket-step", "0"],
        ["--no-use-bucketing", "--bucket-step", "1048576"],
        ["--strategy", "mcmc", "--grow-budget-max", "100"],
        ["--grow-budget-max", "0"],
        ["--post-prune-every", "50"],
    ):
        with pytest.raises(SystemExit, match="2"):
            config_of(*options)


def test_benchmark_saves_the_gaussians_that_the_training_renders(tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples" / "benchmarks" / "eval_m360.py"
    spec = importlib.util.spec_from_file_location("eval_m360_mod", path)
    assert spec is not None and spec.loader is not None
    eval_m360 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_m360)
    gaussians, _ = _random_arrays(np.random.default_rng(7), 3)
    gaussians = gaussians.replace(shN=jnp.ones((3, 3, 3)))
    config = TrainConfig(sh_degree=1, storage="rmsprop_row", bucket_min_size=4)
    state = create_state(gaussians, config)
    moments = jnp.array([0.1, 0.6, 0.5, 0.9]).reshape(4, 1, 1)
    state = state.replace(shn_threshold=0.5, exp_avg_sq=state.exp_avg_sq.replace(shN=moments))
    eval_m360._save_gaussians(state, tmp_path / "new" / "snapshot.npz")
    with np.load(tmp_path / "new" / "snapshot.npz") as data:
        assert data["shN"].shape == (3, 3, 3) and data["shN"].dtype == np.float32
        np.testing.assert_array_equal(data["shN"][:, 0, 0], [0.0, 1.0, 0.0])
        np.testing.assert_array_equal(data["scales"], gaussians.log_scales)


@pytest.mark.parametrize("capacity", [1024, 700], ids=["same_capacity", "growth"])
def test_refinement_sorts_in_the_same_pass(monkeypatch, capacity):
    """This gives the same arrays as sorting them afterwards."""
    rng = np.random.default_rng(12)
    gaussians, opt_state = pad(*_random_arrays(rng, 700), capacity)
    config = TrainConfig(strategy=DefaultStrategy(grow_scale3d=0.04, prune_opa=0.02))
    stats = DefaultStats(
        jnp.asarray(rng.uniform(0.0, 4e-3, size=capacity), dtype=jnp.float32),
        jnp.asarray(rng.integers(0, 6, size=capacity), dtype=jnp.float32),
    )
    results = []
    for at_once in (True, False):
        monkeypatch.setattr(_refine, "sorts_at", lambda *args, refined: at_once)
        exp_avgs, exp_avg_sqs = to_dict(opt_state.exp_avg), to_dict(opt_state.exp_avg_sq)
        rows = {"row": jnp.arange(capacity)}
        arrays = _refine.Arrays(to_dict(gaussians), exp_avgs, exp_avg_sqs, rows)
        keys = KeySequence(jax.random.key(5))
        plan = _refine.start_refinement(config, 700, arrays, stats, 700, keys, scene_scale=1.0)
        new_stats, n, sorted_at = _refine.refine(
            config, 700, arrays, stats, 700, keys, plan, scene_scale=1.0, means_lr=0.0
        )
        assert sorted_at == (700 if at_once else -1) and n > 700
        if not at_once:
            _refine.sort(arrays, new_stats, n)
        results.append(arrays)
    assert np.any(np.diff(np.asarray(results[0].extras["row"][:700])) < 0)
    for x, y in zip(*map(jax.tree.leaves, results), strict=True):
        np.testing.assert_array_equal(x, y)


def test_samples_are_those_of_a_search_in_the_sums():
    rng = np.random.default_rng(4)
    weights = np.where(rng.uniform(size=(5, 1000)) < 0.4, 0.0, rng.uniform(size=(5, 1000)))
    sums = np.cumsum(weights.astype(np.float32), axis=1)
    rows = rng.integers(0, 5, size=3000)
    values = np.where(rng.uniform(size=3000) < 0.5, rng.uniform(size=3000), 1.0) * sums[rows, -1]
    values[:100] = sums[rows[:100], rng.integers(0, 1000, size=100)]
    got = _first_above(jnp.asarray(sums), jnp.asarray(rows), jnp.asarray(values, jnp.float32))
    pairs = zip(rows, values.astype(np.float32), strict=True)
    want = [np.searchsorted(sums[row], value, side="right") for row, value in pairs]
    np.testing.assert_array_equal(got, want)


def test_changes_of_the_rows_keep_empty_arrays_on_their_device():
    """A step would be compiled again if the moments without columns were not committed to it."""
    device = jax.devices()[0]

    def arrays() -> _refine.Arrays:
        gaussians, opt_state = _random_arrays(np.random.default_rng(3), 16)
        params, exp_avgs = to_dict(gaussians), to_dict(opt_state.exp_avg)
        exp_avgs["shN"] = jnp.zeros((16, 0, 1))
        groups = params, exp_avgs, to_dict(opt_state.exp_avg_sq), {}
        return _refine.Arrays(*jax.device_put(groups, device))

    rows, is_used = jnp.arange(32) % 16, jnp.ones(32, dtype=jnp.bool_)
    grown, changed = arrays(), arrays()
    _refine._gather(grown, PaddedChange({}, rows, rows, is_used, is_used))
    _refine._overwrite(changed, InPlaceChange({}, [(rows[:2], rows[2:4], rows[2:4])]))
    for new, n in ((grown, 32), (changed, 16)):
        assert new.exp_avgs["shN"].shape == (n, 0, 1)
        for x in jax.tree.leaves(new):
            assert x.shape[0] == n and x.committed and x.devices() == {device}


@pytest.mark.parametrize(
    "step,options",
    [
        (80, {}),
        # The Gaussians with the least effect are removed, and all moments start from zero.
        (200, {}),
        # Only those with the largest gradients are split.
        (80, {"cap_max": 500}),
        (80, {"cap_max": 100}),
        (80, {"grow_grad2d": 1.0, "prune_opa": 0.0}),
    ],
    ids=["split", "prune", "limit", "full", "idle"],
)
def test_fast_refine_device_plan_matches_host_refine(request, step, options):
    """The training refines padded arrays on the device as ``FastStrategy.refine`` does."""
    case = request.node.callspec.id
    rng = np.random.default_rng(12)
    n = 700
    gaussians, opt_state = _random_arrays(rng, n)
    moments = jax.tree.map(jnp.abs, opt_state.exp_avg_sq)
    opt_state = opt_state._replace(exp_avg_sq=moments)
    strategy = FastStrategy(**{"grow_grad2d": 6e-4, "prune_opa": 0.02} | options)
    stats = DefaultStats(
        jnp.asarray(rng.uniform(0.0, 4e-3, size=n), dtype=jnp.float32),
        jnp.asarray(rng.integers(0, 6, size=n), dtype=jnp.float32),
        num_initial=n,
    )
    refined = strategy.refine(step, gaussians, opt_state, stats)
    parents, copies = refined[3], np.ones(n, dtype=int)
    if case == "idle":
        assert parents is None
    else:
        copies = np.bincount(parents, minlength=n)
    transparent = np.asarray(gaussians.opacities) < strategy.prune_opa
    grads = np.asarray(stats.grad2d) / np.maximum(stats.count, 1)
    if case == "prune":
        assert set(copies) == {0, 1} and not any(
            jnp.any(x) for x in jax.tree.leaves(refined[1][:2])
        )
        assert abs(np.count_nonzero(copies == 0) - np.count_nonzero(transparent) - n // 4) <= 1
    elif case != "idle":
        np.testing.assert_array_equal(copies == 0, transparent)
        assert np.all(grads[copies == 2] > 6e-4) and jnp.any(refined[1].exp_avg.means)
        assert (2 in copies) == (case != "full")
        if case == "limit":
            assert parents.size == 500
            assert grads[copies == 2].min() > np.median(grads[(grads > 6e-4) & ~transparent])
    keys = KeySequence(jax.random.key(3))
    keys.next()
    capacity = _assert_bucket_matches_host(
        TrainConfig(strategy=strategy, bucket_min_size=1),
        step,
        1024,
        gaussians,
        opt_state,
        stats,
        (*refined[:2], parents, keys.key),
    )
    assert capacity == 1024


@pytest.mark.parametrize("optimizer", ["selective", "adam", "partition"])
def test_fast_strategy_splits_along_the_longest_axis(optimizer):
    n = 6
    gaussians, _ = _random_arrays(np.random.default_rng(1), n)
    log_scales = jnp.log(jnp.array([[0.1, 0.4, 0.2]] * n))
    gaussians = gaussians.replace(log_scales=log_scales, logit_opacities=jnp.linspace(-1, 1, n))
    strategy = FastStrategy(prune_fraction=0.5)
    transform = {
        "selective": selective_adam(1e-3),
        "adam": optax.chain(optax.clip(1.0), optax.adam(1e-3)),
        "partition": optax.partition(
            {"a": optax.adam(1e-3), "b": optax.sgd(1e-3)},
            Gaussians(means="b", quats="b", log_scales="b", logit_opacities="a", sh0="b", shN="b"),
        ),
    }[optimizer]
    opt_state, grads = transform.init(gaussians), jax.tree.map(jnp.zeros_like, gaussians)
    grads = grads.replace(logit_opacities=jnp.array([3.0, 1.0, 5.0, 2.0, 6.0, 4.0]) * 1e-3)
    _, opt_state = transform.update(grads, opt_state, gaussians)
    stats = strategy.init(gaussians).replace(grad2d=jnp.arange(n) * 2e-4, count=jnp.ones(n))
    new, _, new_stats, parents = strategy.refine(80, gaussians, opt_state, stats)
    assert parents.tolist() == [0, 1, 2, 3, 4, 5, 3, 4, 5]
    assert new_stats.grad2d.shape == (9,) and not jnp.any(new_stats.grad2d)
    # The two centers are one standard deviation along the longest axis from the old one.
    old = gaussians.means[3:]
    np.testing.assert_allclose((new.means[3:6] + new.means[6:]) / 2, old, atol=1e-6)
    rotations = _np_quat_to_rotmat(np.asarray(gaussians.quats[3:]))
    np.testing.assert_allclose(new.means[3:6] - old, 0.4 * rotations[:, :, 1], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(new.scales[3:], [[0.0893, 0.22, 0.1786]] * 6, rtol=1e-3)
    np.testing.assert_allclose(new.opacities[3:6], 0.8 * gaussians.opacities[3:], rtol=1e-5)

    # Without the Gaussians with the smallest gradients relative to the opacity
    _, _, _, parents = strategy.refine(200, gaussians, opt_state, stats)
    effects = grads.logit_opacities / (1 - gaussians.opacities)
    assert parents.tolist() == sorted(np.argsort(effects)[3:].tolist())
    with pytest.raises(ValueError, match="second moments"):
        strategy.refine(80, gaussians, optax.sgd(1e-3).init(gaussians), stats)
    with pytest.raises(ValueError, match="prune_fraction must be in"):
        FastStrategy(prune_fraction=1.0)


@pytest.mark.parametrize("threshold,expected", [(0.05, [1, 2, 4]), (0.99, [2]), (0, None)])
def test_fast_final_prune_preserves_survivors_and_moments(threshold, expected):
    g, opt = _random_arrays(np.random.default_rng(0), 5)
    g = g.replace(logit_opacities=jnp.array([-6.0, -1.0, 2.0, -4.0, 0.2]))
    strategy = FastStrategy(final_prune_iter=750, final_prune_opa=threshold)
    stats = strategy.init(g).replace(grad2d=jnp.ones(5), count=jnp.ones(5))
    assert not strategy.refines_at(749) and not strategy.refines_at(751)
    refined, updated, _, rows = strategy.refine(750, g, opt, stats)
    if expected is None:
        assert rows is None
    else:
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_array_equal(updated.exp_avg.means, opt.exp_avg.means[rows])
        np.testing.assert_array_equal(updated.exp_avg_sq.shN, opt.exp_avg_sq.shN[rows])
    keys = KeySequence(jax.random.key(3))
    keys.next()
    _assert_bucket_matches_host(
        TrainConfig(strategy=strategy),
        750,
        1024,
        g,
        opt,
        stats,
        (refined, updated, rows, keys.key),
    )


@pytest.mark.parametrize(
    "step,opacity,gradient,moment,expected",
    [
        # With all scores tied, respect the bound and resolve ties in input order.
        (200, [0.3] * 8, [0] * 8, [0] * 8, [2, 3, 4, 5, 6, 7]),
        (80, [0.3] * 8, [1] * 8, [0] * 8, [2, 3, 4, 5, 6, 7, 0, 1, 0, 1]),
        # Take the best score and just one from the group tied for second.
        (80, [0.3] * 8, [0, 1, 1, 0, 2, 1, 1, 1], [0] * 8, [0, 2, 3, 5, 6, 7, 1, 4, 1, 4]),
        (200, [0.3] * 8, [0] * 8, [4, 3, 4, 4, 2, 3, 3, 3], [0, 2, 3, 5, 6, 7]),
        # The opacity test and periodic prune must leave at least one live Gaussian.
        (200, [0.001] * 6 + [0.4, 0.6], [0] * 8, [1] * 8, [7]),
        (80, [0.001] * 7 + [0.002], [1] * 8, [0] * 8, [7]),
    ],
)
def test_fast_refinement_budget_ties(step, opacity, gradient, moment, expected):
    n = len(opacity)
    g, opt = _random_arrays(np.random.default_rng(1), n)
    p = jnp.array(opacity)
    g = g.replace(logit_opacities=jnp.log(p / (1 - p)))
    opt = opt._replace(
        exp_avg_sq=opt.exp_avg_sq.replace(logit_opacities=jnp.array(moment, jnp.float32))
    )
    strategy = FastStrategy(cap_max=10)
    stats = strategy.init(g).replace(grad2d=jnp.asarray(gradient, jnp.float32), count=jnp.ones(n))
    new, updated, _, parents = strategy.refine(step, g, opt, stats)
    np.testing.assert_array_equal(parents, expected)
    keys = KeySequence(jax.random.key(3))
    keys.next()
    _assert_bucket_matches_host(
        TrainConfig(strategy=strategy, bucket_min_size=1),
        step,
        16,
        g,
        opt,
        stats,
        (new, updated, parents, keys.key),
    )


@pytest.mark.parametrize(
    "metric,threshold,expected",
    [
        ("opacity", 0.05, [2, 3, 4]),
        ("importance", 0.05, [0, 3, 4]),
        # If one row clears the threshold, importance still determines which one survives.
        ("importance", 0.4, [0]),
        # If no row does, retain the most opaque one even if its importance is low.
        ("importance", 0.6, [4]),
    ],
)
def test_fast_final_prune_budget_is_independent_of_metric(metric, threshold, expected):
    """Keep the influential faint row under importance pruning. Padding never consumes budget."""
    g, opt = _random_arrays(np.random.default_rng(42), 5)
    p = jnp.array([0.01, 0.02, 0.2, 0.3, 0.5])
    g = g.replace(logit_opacities=jnp.log(p / (1 - p)))
    opt = opt._replace(
        exp_avg_sq=opt.exp_avg_sq.replace(logit_opacities=jnp.array([1.0, 0.0, 1e-6, 1e-4, 1e-5]))
    )
    strategy = FastStrategy(
        final_prune_iter=750, final_prune_metric=metric, final_prune_opa=threshold
    )
    stats = strategy.init(g)
    new, updated, _, parents = strategy.refine(750, g, opt, stats)
    np.testing.assert_array_equal(parents, expected)
    np.testing.assert_array_equal(
        updated.exp_avg_sq.logit_opacities, opt.exp_avg_sq.logit_opacities[parents]
    )
    keys = KeySequence(jax.random.key(3))
    keys.next()
    _assert_bucket_matches_host(
        TrainConfig(strategy=strategy, bucket_min_size=1),
        750,
        8,
        g,
        opt,
        stats,
        (new, updated, parents, keys.key),
    )


@pytest.mark.parametrize("threshold", [0.03, 0.035, 0.1])
def test_fast_final_prune_keeps_rows_at_the_threshold(threshold):
    # This is also the logit that Gaussians.from_points uses for a constant initialization.
    cutoff = np.float32(np.log(threshold / (1.0 - threshold)))
    logits = [cutoff, np.nextafter(cutoff, np.float32(-np.inf)), cutoff, np.float32(1.0)]
    g, opt = _random_arrays(np.random.default_rng(1), len(logits))
    g = g.replace(logit_opacities=jnp.asarray(logits))
    strategy = FastStrategy(final_prune_iter=750, final_prune_opa=threshold)
    stats = strategy.init(g)
    new, updated, _, parents = strategy.refine(750, g, opt, stats)
    np.testing.assert_array_equal(parents, [0, 2, 3])
    keys = KeySequence(jax.random.key(3))
    keys.next()
    _assert_bucket_matches_host(
        TrainConfig(strategy=strategy, bucket_min_size=1),
        750,
        8,
        g,
        opt,
        stats,
        (new, updated, parents, keys.key),
    )


def test_fast_importance_falls_back_to_opacity_without_evidence():
    g, _ = _random_arrays(np.random.default_rng(99), 4)
    g = g.replace(logit_opacities=jnp.array([0.3, -3.0, 1.0, -5.0]))
    opt = selective_adam(1e-3).init(g)
    for threshold, expected in [(0.05, [0, 2]), (1.0, [2])]:
        strategy = FastStrategy(
            final_prune_iter=750, final_prune_metric="importance", final_prune_opa=threshold
        )
        stats = strategy.init(g)
        new, updated, _, parents = strategy.refine(750, g, opt, stats)
        np.testing.assert_array_equal(parents, expected)
        keys = KeySequence(jax.random.key(3))
        keys.next()
        _assert_bucket_matches_host(
            TrainConfig(strategy=strategy, bucket_min_size=1),
            750,
            8,
            g,
            opt,
            stats,
            (new, updated, parents, keys.key),
        )
