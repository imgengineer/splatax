# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Bitwise-reproducible gradients: ``rasterization(deterministic=True)`` and ``TrainConfig``."""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._src.ops as ops
from splatax._src.backend import use_pallas
from splatax._src.numerics import _take_fixed_order
from splatax._src.ops.projection import project_3dgs
from splatax._src.ops.rasterization import rasterize_3dgs
from splatax._src.rendering.gaussians_3d import rasterization
from splatax.losses import fused_l1_ssim_loss
from splatax.train import TrainConfig, Trainer, create_splats_from_points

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


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("n_entries", [20_000, 3_000_000])
def test_isect_det_perm_layout(n_entries: int):
    """Each sorted pair's row lies in the segment of its own Gaussian (3M entries compact)."""
    rng = np.random.default_rng(n_entries % 97)
    w, h = 1280, 720
    tw, th = w // 16, h // 16
    m2d = jnp.asarray(rng.uniform(0.0, [w, h], size=(1, n_entries, 2)), jnp.float32)
    radii_np = rng.integers(1, 12, size=(1, n_entries, 2)).astype(np.int32)
    radii_np[rng.random((1, n_entries)) < 0.1] = 0  # invisible entries
    depths = jnp.asarray(rng.uniform(1.0, 9.0, size=(1, n_entries)), jnp.float32)
    res = ops.intersect_tiles(
        m2d,
        jnp.asarray(radii_np),
        depths,
        16,
        tw,
        th,
        _return_pair_count=True,
        _return_det_perm=True,
    )
    fids, pc, perm = np.asarray(res[2]), int(np.asarray(res[3])[0]), res[-1]
    n_act, n_rows = (int(v) for v in np.asarray(perm.limits))
    ends = np.minimum(np.asarray(perm.ends)[:n_act], n_rows)
    rows, seg = np.asarray(perm.rows)[:pc], np.asarray(perm.seg)
    assert 0 < pc == n_rows == ends[-1] and np.all(np.diff(ends) >= 0)
    np.testing.assert_array_equal(np.sort(rows), np.arange(pc))
    owner = np.searchsorted(ends, rows, side="right")  # segment ``i`` is [ends[i-1], ends[i])
    np.testing.assert_array_equal(seg[owner], fids[:pc])


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("arena", [None, 400_000])
def test_rasterization_deterministic_gradients(arena: int | None):
    """``rasterization(deterministic=True)`` repeats bit for bit and matches the atomic backward."""
    w, h = 160, 120
    means, quats, scales, logit_opa, sh, viewmat, K = _scene(20_000, w, h, 5)
    w_rgb = jnp.asarray(np.random.default_rng(8).uniform(-1, 1, (1, h, w, 3)), jnp.float32)
    extra = {} if arena is None else {"max_isects": arena, "_skip_isect_tail": True}

    def loss(m, q, s, o, c, *, det):
        img, alpha, _ = rasterization(
            m,
            q,
            s,
            jax.nn.sigmoid(o),
            c,
            viewmat,
            K,
            w,
            h,
            sh_degree=3,
            packed=False,
            deterministic=det,
            **extra,
        )
        return jnp.sum(img * w_rgb) + jnp.sum(alpha)

    params = (means, quats, scales, logit_opa, sh)
    grad_det = jax.jit(jax.grad(functools.partial(loss, det=True), argnums=(0, 1, 2, 3, 4)))
    grad_atomic = jax.jit(jax.grad(functools.partial(loss, det=False), argnums=(0, 1, 2, 3, 4)))
    g1 = grad_det(*params)
    _assert_bitwise(g1, grad_det(*params))
    _assert_close(g1, grad_atomic(*params))


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("packed", [False, True])
def test_rasterization_deterministic_multi_camera(packed: bool):
    """Several cameras per call: all gradients, the camera and absgrad ones too, repeat bit for bit.

    The four views are close together, so most Gaussians appear in all of them and receive a
    gradient term from every camera.
    """
    w, h, n_cams = 128, 96, 4
    means, quats, scales, logit_opa, sh, viewmat, K = _scene(20_000, w, h, 7)
    vms = jnp.tile(viewmat, (n_cams, 1, 1)).at[:, 0, 3].set((jnp.arange(n_cams) - 1.5) * 0.05)
    Ks = jnp.tile(K, (n_cams, 1, 1))
    w_rgb = jnp.asarray(np.random.default_rng(9).uniform(-1, 1, (n_cams, h, w, 3)), jnp.float32)

    def loss(m, q, s, o, c, vm, car, *, det):
        img, alpha, _ = rasterization(
            m,
            q,
            s,
            jax.nn.sigmoid(o),
            c,
            vm,
            Ks,
            w,
            h,
            sh_degree=3,
            packed=packed,
            absgrad=True,
            means2d_grad_carrier=car,
            deterministic=det,
        )
        return jnp.sum(img * w_rgb) + jnp.sum(alpha)

    carrier = jnp.zeros((n_cams, means.shape[0], 2), jnp.float32)
    params = (means, quats, scales, logit_opa, sh, vms, carrier)
    argnums = tuple(range(len(params)))
    wrap = (lambda f: f) if packed else jax.jit  # packed outputs have a data-dependent length
    grad_det = wrap(jax.grad(functools.partial(loss, det=True), argnums=argnums))
    grad_atomic = wrap(jax.grad(functools.partial(loss, det=False), argnums=argnums))
    g1 = grad_det(*params)
    for _ in range(2):
        _assert_bitwise(g1, grad_det(*params))
    _assert_close(g1, grad_atomic(*params))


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


def test_deterministic_rejects_unsupported_configurations(monkeypatch: pytest.MonkeyPatch):
    """Paths that still accumulate gradients atomically raise instead of running silently."""
    means, quats, scales, logit_opa, sh, viewmat, K = _scene(64, 32, 32, 2)
    opas = jax.nn.sigmoid(logit_opa)

    def two(x):
        return jnp.stack([x, x])

    with pytest.raises(NotImplementedError, match="one scene per call"):
        rasterization(
            two(means),
            two(quats),
            two(scales),
            two(opas),
            two(sh),
            two(viewmat),
            two(K),
            32,
            32,
            sh_degree=3,
            packed=False,
            deterministic=True,
        )
    splats = create_splats_from_points(means[:16], jnp.full((16, 3), 0.5), sh_degree=1)

    def make(**kw):
        return Trainer(splats, TrainConfig(sh_degree=1, deterministic=True, **kw))

    for bad in ({"mode": "2dgs"}, {"post_processing": "bilateral_grid"}):
        with pytest.raises(ValueError, match="deterministic=True"):
            make(**bad)
    make(absgrad=True)
    make(pose_opt=True)
    make(post_processing="ppisp")
    # The depth loss needs XLA's deterministic scatter on GPU (XLA reads the flag at startup;
    # the trainer only checks that it is set).
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
    make(depth_loss=True)
    monkeypatch.delenv("XLA_FLAGS")
    if jax.default_backend() == "cpu":
        make(depth_loss=True)
    else:
        with pytest.raises(ValueError, match="xla_gpu_deterministic_ops"):
            make(depth_loss=True)


def _train_twice(cfg_kw: dict, steps: int = 12, depth: bool = False, cams: int = 1):
    """Train two identical trainers for ``steps`` steps; return both final parameter dicts.

    Each step renders ``cams`` images of one physical camera from nearby positions.
    """
    rng = np.random.default_rng(123)
    pts = rng.uniform(-0.5, 0.5, size=(256, 3)).astype(np.float32)
    pts[:, 2] = rng.uniform(2.5, 4.0, size=256)
    cols = rng.uniform(0.1, 0.9, size=(256, 3)).astype(np.float32)
    vm = jnp.tile(jnp.eye(4, dtype=jnp.float32), (cams, 1, 1))
    vm = vm.at[:, 0, 3].set((jnp.arange(cams) - (cams - 1) / 2) * 0.05)
    K = jnp.tile(jnp.array([[64.0, 0.0, 24.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]]), (cams, 1, 1))
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(cams, 48, 48, 3)), jnp.float32)
    image_ids = jnp.arange(cams, dtype=jnp.int32)
    camera_ids = jnp.zeros((cams,), jnp.int32)
    extra = {}
    if depth:
        extra = {
            "depth_points": jnp.asarray(rng.uniform(0.0, 47.0, size=(64, 2)), jnp.float32),
            "depth_values": jnp.asarray(rng.uniform(2.5, 4.0, size=(64,)), jnp.float32),
        }
    cfg = TrainConfig(
        max_steps=steps,
        sh_degree=1,
        deterministic=True,
        cap_max=320,
        use_bucketing=True,
        bucket_min_size=64,
        **cfg_kw,
    )
    out = []
    for _ in range(2):
        splats = create_splats_from_points(jnp.asarray(pts), jnp.asarray(cols), sh_degree=1)
        tr = Trainer(splats, cfg, num_views=cams)
        tr.strategy.refine_start_iter = 4
        tr.strategy.refine_every = 4
        for s in range(steps):
            tr.train_step(s, vm, K, tgt, image_ids=image_ids, camera_ids=camera_ids, **extra)
        tr.sync_bucket()
        out.append({k: np.asarray(v.get_value()) for k, v in tr.scene.splats.items()})
    return out


@pytest.mark.parametrize(
    ("cfg_kw", "cams"),
    [
        pytest.param({"strategy": "default"}, 1, id="default"),
        pytest.param({"strategy": "mcmc"}, 1, id="mcmc"),
        pytest.param({"pose_opt": True}, 1, id="pose_opt"),
        pytest.param({"pose_opt": True, "packed": True}, 1, id="pose_opt-packed"),
        pytest.param({"post_processing": "ppisp"}, 1, id="ppisp"),
        pytest.param({"absgrad": True}, 1, id="absgrad"),
        pytest.param({"strategy": "default"}, 3, id="3cams"),
        pytest.param({"pose_opt": True, "packed": True}, 3, id="3cams-pose_opt-packed"),
        pytest.param({"post_processing": "ppisp"}, 3, id="3cams-ppisp"),
    ],
)
def test_trainer_deterministic_runs_are_bitwise_identical(cfg_kw: dict, cams: int):
    """Two trainers fed the same steps end with bit-identical parameters, through refinement."""
    a, b = _train_twice(cfg_kw, cams=cams)
    for k in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        np.testing.assert_array_equal(_bits(a[k]), _bits(b[k]), err_msg=k)


@pytest.mark.gpu
@requires_pallas
def test_trainer_depth_loss_reproducible_with_xla_deterministic_ops():
    """With XLA's deterministic scatter, depth-supervised training repeats bit for bit.

    XLA reads ``XLA_FLAGS`` once, when JAX starts, so the run happens in a fresh interpreter.
    """
    code = (
        "import numpy as np\n"
        "from test_deterministic import _bits, _train_twice\n"
        "a, b = _train_twice({'depth_loss': True}, depth=True)\n"
        "same = all(np.array_equal(_bits(a[k]), _bits(b[k])) for k in a)\n"
        "print('IDENTICAL' if same else 'DIFFER')\n"
    )
    env = {
        **os.environ,
        "XLA_FLAGS": "--xla_gpu_deterministic_ops=true",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(Path(__file__).parent), env.get("PYTHONPATH", "")) if p
    )
    res = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900
    )
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.strip().splitlines()[-1] == "IDENTICAL", res.stdout[-2000:]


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
