# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Bitwise-reproducible gradients: ``RenderConfig`` and ``TrainConfig`` with ``deterministic``."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._src.ops as ops
from _training import run_steps, state_arrays
from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, render
from splatax._src.backend import use_pallas
from splatax._src.numerics import NO_AUTOTUNING, REPRODUCIBLE, _take_fixed_order
from splatax._src.ops.projection import project_3dgs
from splatax._src.ops.rasterization import rasterize_3dgs
from splatax.data import pinned_host_sharding
from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.losses import fused_l1_ssim_loss
from splatax.rendering import _capacity
from splatax.train import Batch, TrainConfig, _step, _train_step, create_state

requires_pallas = pytest.mark.skipif(
    not use_pallas(jnp.float32), reason="deterministic GPU backward is Pallas-only"
)


def _bits(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def _assert_bitwise(a, b) -> None:
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(_bits(x), _bits(y))


def _assert_close(det, ref) -> None:
    for x, y in zip(jax.tree.leaves(det), jax.tree.leaves(ref), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5 * float(np.abs(y).max()) + 1e-12)


def _scene(n: int, w: int, h: int, seed: int):
    rng = np.random.default_rng(seed)
    means = rng.uniform(-1.5, 1.5, size=(n, 3)).astype(np.float32)
    means[:, 2] = rng.uniform(2.0, 6.0, size=n)
    quats = rng.standard_normal((n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    scales = rng.uniform(0.02, 0.08, size=(n, 3)).astype(np.float32)
    logit_opa = rng.uniform(-1.0, 2.0, size=n).astype(np.float32)
    sh = rng.uniform(-0.2, 0.2, size=(n, 16, 3)).astype(np.float32)
    f = 0.8 * w
    K = np.array([[[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]]], np.float32)
    viewmat = np.eye(4, dtype=np.float32)[None]
    arrays = (means, quats, scales, logit_opa, sh, viewmat, K)
    return tuple(jnp.asarray(a) for a in arrays)


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("absgrad", [False, True])
def test_rasterize_to_pixels_deterministic_backward(absgrad: bool):
    """Gradients repeat bit for bit, match the atomic backward and ignore a stale arena tail."""
    w, h = 128, 96
    tw, th = w // 16, h // 16
    means, quats, scales, logit_opa, sh, viewmat, K = _scene(6000, w, h, 11)
    radii, m2d, depths, conics, _ = project_3dgs(means, None, quats, scales, viewmat, K, w, h)
    colors = jax.nn.sigmoid(sh[None, :, 0, :])
    opas = jax.nn.sigmoid(logit_opa)[None]
    bg = jnp.asarray([[0.3, 0.6, 0.1]], jnp.float32)
    _, ids, fids = ops.intersect_tiles(m2d, radii, depths, 16, tw, th)
    offsets = ops.encode_tile_offsets(ids, 1, tw, th)
    # A capacity-padded arena whose tail holds valid-looking ids, as during training.
    res_p = ops.intersect_tiles(
        m2d,
        radii,
        depths,
        16,
        tw,
        th,
        max_isects=int(fids.shape[0]) + 4096,
        _skip_tail=True,
        _return_pair_count=True,
    )
    pc = res_p[3]
    fids_p = jnp.where(jnp.arange(res_p[2].shape[0]) < pc[0], res_p[2], 0)
    offsets_p = ops.encode_tile_offsets(res_p[1], 1, tw, th, _pair_count=pc)
    w_rgb = jnp.asarray(np.random.default_rng(3).uniform(-1, 1, (1, h, w, 3)), jnp.float32)

    def loss(xy, con, col, opa, b, car, off, ids_, pcount, *, det):
        rgb, alpha = rasterize_3dgs(
            xy,
            con,
            col,
            opa,
            w,
            h,
            16,
            off,
            ids_,
            backgrounds=b,
            absgrad=absgrad,
            absgrad_carrier=car if absgrad else None,
            deterministic=det,
            _pair_count=pcount,
        )
        return jnp.sum(rgb * w_rgb) + jnp.sum(alpha)

    # With absgrad, the gradient of the carrier is the per-Gaussian sum of |dL/dmeans2d| terms.
    args = (m2d, conics, colors, opas, bg, jnp.zeros_like(m2d))
    argnums = tuple(range(len(args)))
    grad_det = jax.jit(jax.grad(functools.partial(loss, det=True), argnums=argnums))
    grad_atomic = jax.jit(jax.grad(functools.partial(loss, det=False), argnums=argnums))
    g1 = grad_det(*args, offsets, fids, None)
    _assert_bitwise(g1, grad_det(*args, offsets, fids, None))
    _assert_bitwise(g1, grad_det(*args, offsets_p, fids_p, pc))
    _assert_close(g1, grad_atomic(*args, offsets, fids, None))

    with pytest.raises(NotImplementedError, match="tile_size=16"):
        rasterize_3dgs(m2d, conics, colors, opas, w, h, 8, offsets, fids, deterministic=True)


def _gaussians(means, quats, scales, logit_opa, sh) -> ActivatedGaussians:
    return ActivatedGaussians(
        means, quats, scales, jax.nn.sigmoid(logit_opa), sh[..., :1, :], sh[..., 1:, :]
    )


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("arena", [None, 400_000])
def test_render_deterministic_gradients(arena: int | None):
    """``RenderConfig(deterministic=True)`` repeats bit for bit and matches the atomic backward."""
    w, h = 160, 120
    *params, viewmat, K = _scene(20_000, w, h, 5)
    cameras = Cameras(viewmat, K, w, h)
    w_rgb = jnp.asarray(np.random.default_rng(8).uniform(-1, 1, (1, h, w, 3)), jnp.float32)

    def loss(params, config):
        out = render(_gaussians(*params), cameras, config)
        return jnp.sum(out.rgb * w_rgb) + jnp.sum(out.alpha)

    atomic = RenderConfig(max_intersections=arena)
    deterministic = dataclasses.replace(atomic, deterministic=True)
    grad = jax.jit(jax.grad(loss), static_argnums=1)
    g1 = grad(params, deterministic)
    _assert_bitwise(g1, grad(params, deterministic))
    _assert_close(g1, grad(params, atomic))


@pytest.mark.gpu
@requires_pallas
def test_render_deterministic_multi_camera():
    """Several cameras per call: all gradients, the camera and absgrad ones too, repeat bit for bit.

    The four views are close together, so most Gaussians appear in all of them and receive a
    gradient term from every camera.
    """
    w, h, n_cams = 128, 96, 4
    *params, viewmat, K = _scene(20_000, w, h, 7)
    vms = jnp.tile(viewmat, (n_cams, 1, 1)).at[:, 0, 3].set((jnp.arange(n_cams) - 1.5) * 0.05)
    cameras = Cameras(vms, jnp.tile(K, (n_cams, 1, 1)), w, h)
    w_rgb = jnp.asarray(np.random.default_rng(9).uniform(-1, 1, (n_cams, h, w, 3)), jnp.float32)

    def loss(params, cameras, perturbation, config):
        out = render(_gaussians(*params), cameras, config, means2d_perturbation=perturbation)
        return jnp.sum(out.rgb * w_rgb) + jnp.sum(out.alpha)

    args = params, cameras, jnp.zeros((n_cams, 20_000, 2), jnp.float32)
    grad = jax.jit(jax.grad(loss, argnums=(0, 1, 2)), static_argnums=3)
    deterministic = RenderConfig(absgrad=True, deterministic=True)
    g1 = grad(*args, deterministic)
    for _ in range(2):
        _assert_bitwise(g1, grad(*args, deterministic))
    _assert_close(g1, grad(*args, RenderConfig(absgrad=True)))


def test_take_fixed_order_matches_gather():
    """``_take_fixed_order`` gathers like ``table[idx]``, and its gradient adds repeated picks."""
    rng = np.random.default_rng(4)
    table = jnp.asarray(rng.standard_normal((5, 3, 2)), jnp.float32)
    idx = jnp.asarray([[0, 3, 3], [-1, 3, 1]], jnp.int32)  # repeated and negative indices
    wts = jnp.asarray(rng.standard_normal((2, 3, 3, 2)), jnp.float32)
    np.testing.assert_array_equal(_take_fixed_order(table, idx), table[idx])
    out_of_range = jnp.asarray([7, -9], jnp.int32)  # clamped, like ``table[idx]``
    np.testing.assert_array_equal(_take_fixed_order(table, out_of_range), table[out_of_range])
    grad = jax.grad(lambda t: jnp.sum(_take_fixed_order(t, idx) * wts))(table)
    grad_ref = jax.grad(lambda t: jnp.sum(t[idx] * wts))(table)
    np.testing.assert_allclose(grad, grad_ref, rtol=1e-6, atol=1e-6)


def test_deterministic_rejects_unsupported_configurations():
    """Paths that still accumulate gradients atomically raise instead of running silently."""
    *params, viewmat, K = _scene(64, 32, 32, 2)
    scene = _gaussians(*params), Cameras(viewmat, K, 32, 32)
    two_scenes = jax.tree.map(lambda x: jnp.stack([x, x]), scene)
    with pytest.raises(NotImplementedError, match="one scene per call"):
        render(*two_scenes, RenderConfig(deterministic=True))
    gaussians = Gaussians.from_points(params[0][:16], jnp.full((16, 3), 0.5), sh_degree=1)

    def make(**kw):
        return create_state(gaussians, TrainConfig(sh_degree=1, deterministic=True, **kw))

    for bad in ({"method": "2dgs"}, {"post_processing": "bilateral_grid"}):
        with pytest.raises(ValueError, match="deterministic=True"):
            make(**bad)
    make(strategy=DefaultStrategy(absgrad=True))
    make(pose_opt=True)
    make(post_processing="ppisp")
    make(depth_loss=True)


def _train_twice(
    options: dict, steps: int = 12, cams: int = 1, n: int = 256, *, second_on_host: bool = False
):
    """Train twice for ``steps`` steps; return the final arrays of both runs.

    Each step renders ``cams`` images of one physical camera from nearby positions. The images of
    the second run can be in the memory of the host.
    """
    rng = np.random.default_rng(123)
    pts = rng.uniform(-0.5, 0.5, size=(n, 3)).astype(np.float32)
    pts[:, 2] = rng.uniform(2.5, 4.0, size=n)
    cols = rng.uniform(0.1, 0.9, size=(n, 3)).astype(np.float32)
    vm = jnp.tile(jnp.eye(4, dtype=jnp.float32), (cams, 1, 1))
    vm = vm.at[:, 0, 3].set((jnp.arange(cams) - (cams - 1) / 2) * 0.05)
    K = jnp.tile(jnp.array([[64.0, 0.0, 24.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]]), (cams, 1, 1))
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(cams, 48, 48, 3)), jnp.float32)
    batch = Batch(Cameras(vm, K, 48, 48), tgt, jnp.arange(cams, dtype=jnp.int32))
    if options.get("depth_loss"):
        batch = batch._replace(
            depth_points=jnp.asarray(rng.uniform(0.0, 47.0, size=(cams, 64, 2)), jnp.float32),
            depth_values=jnp.asarray(rng.uniform(2.5, 4.0, size=(cams, 64)), jnp.float32),
        )
    config = TrainConfig(
        **{"strategy": DefaultStrategy(refine_start_iter=4, refine_every=4), **options},
        max_steps=steps,
        sh_degree=1,
        deterministic=True,
        bucket_min_size=64,
    )
    gaussians = Gaussians.from_points(pts, cols, sh_degree=1)
    batches = [batch, batch]
    if second_on_host:
        images = jax.device_put(batch.target_rgb, pinned_host_sharding()[0])
        batches[1] = batch._replace(target_rgb=images)
    states = [create_state(gaussians, config, num_views=cams) for _ in batches]
    return [
        state_arrays(run_steps(state, images, range(steps))[0])
        for state, images in zip(states, batches, strict=True)
    ]


@pytest.mark.parametrize(
    ("options", "cams"),
    [
        pytest.param({}, 1, id="default"),
        pytest.param(
            {"strategy": MCMCStrategy(cap_max=320, refine_start_iter=4, refine_every=4)},
            1,
            id="mcmc",
        ),
        pytest.param({"pose_opt": True}, 1, id="pose_opt"),
        pytest.param({"post_processing": "ppisp"}, 1, id="ppisp"),
        pytest.param({"depth_loss": True}, 1, id="depth_loss"),
        pytest.param(
            {"strategy": DefaultStrategy(absgrad=True, refine_start_iter=4, refine_every=4)},
            1,
            id="absgrad",
        ),
        pytest.param({}, 3, id="3cams"),
        pytest.param({"pose_opt": True}, 3, id="3cams-pose_opt"),
        pytest.param({"post_processing": "ppisp"}, 3, id="3cams-ppisp"),
    ],
)
def test_trainer_deterministic_runs_are_bitwise_identical(options: dict, cams: int):
    """Two runs of the same steps end with bit-identical arrays, through refinement."""
    a, b = _train_twice(options, cams=cams)
    assert a["params.means"].shape[0] != 256, "the strategy did not change the Gaussians"
    for k in a:
        np.testing.assert_array_equal(_bits(a[k]), _bits(b[k]), err_msg=k)


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize(
    ("options", "cams"),
    [
        pytest.param({}, 1, id="default"),
        pytest.param(
            {"strategy": MCMCStrategy(cap_max=320, refine_start_iter=4, refine_every=4)},
            1,
            id="mcmc",
        ),
        pytest.param({"depth_loss": True}, 1, id="depth_loss"),
        pytest.param({"pose_opt": True, "post_processing": "ppisp"}, 3, id="3cams-all"),
    ],
)
def test_kernels_that_run_at_the_same_time_give_the_same_bits(options: dict, cams: int):
    """With images on the host, a kernel waits only for those whose results it needs."""
    a, b = _train_twice(options, cams=cams, second_on_host=True)
    for k in a:
        np.testing.assert_array_equal(_bits(a[k]), _bits(b[k]), err_msg=k)


@pytest.mark.gpu
@requires_pallas
def test_large_deterministic_runs_are_bitwise_identical(monkeypatch):
    """So many Gaussians are also sorted along a space-filling curve."""
    sort, sorted_numbers = _train_step.sort, []

    def recorded_sort(arrays, stats, n):
        sorted_numbers.append(n)
        return sort(arrays, stats, n)

    monkeypatch.setattr(_train_step, "sort", recorded_sort)
    strategy = DefaultStrategy(refine_start_iter=4, refine_every=4, refine_stop_iter=8)
    a, b = _train_twice({"strategy": strategy}, n=70_000)
    assert len(sorted_numbers) == 2 and min(sorted_numbers) > 65_536
    for k in a:
        np.testing.assert_array_equal(_bits(a[k]), _bits(b[k]), err_msg=k)


def test_programs_are_compiled_without_measurements(monkeypatch):
    """XLA otherwise times several implementations on the GPU, which round differently."""
    options, jit = [], jax.jit

    def recorded_jit(function, **kwargs):
        options.append(kwargs["compiler_options"])
        return jit(function, **kwargs)

    monkeypatch.setattr(jax, "jit", recorded_jit)
    for deterministic in (False, True):
        config = RenderConfig(deterministic=deterministic)
        spec = _step.StepSpec("jax", config, None, 1, False, 1, 1, 1)
        _step.compiled_step.__wrapped__(spec)
        _capacity._compiled.__wrapped__(render, deterministic=deterministic)
    expected = NO_AUTOTUNING, NO_AUTOTUNING, REPRODUCIBLE, REPRODUCIBLE
    for given, needed in zip(options, expected, strict=True):
        assert needed.items() <= given.items()


@pytest.mark.gpu
@requires_pallas
def test_fused_loss_value_is_reproducible():
    """The fused L1+SSIM kernel sums its per-tile losses in a fixed order."""
    rng = np.random.default_rng(5)
    pred = jnp.asarray(rng.uniform(0.0, 1.0, size=(720, 1280, 3)), jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(720, 1280, 3)), jnp.float32)
    loss = jax.jit(fused_l1_ssim_loss)
    first = loss(pred, tgt)
    for _ in range(3):
        np.testing.assert_array_equal(_bits(first), _bits(loss(pred, tgt)))
    assert np.isfinite(float(first))
