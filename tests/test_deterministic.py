"""Bitwise-reproducible gradients: ``rasterization(deterministic=True)`` and ``TrainConfig``."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._ops as ops
from splatax import fully_fused_projection, rasterization, rasterize_to_pixels
from splatax.training import TrainConfig, Trainer, create_splats_from_points

requires_pallas = pytest.mark.skipif(
    not ops._use_pallas(jnp.float32), reason="deterministic GPU backward is Pallas-only"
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
def test_rasterize_to_pixels_deterministic_backward():
    """Gradients repeat bit for bit, match the atomic backward and ignore a stale arena tail."""
    w, h = 128, 96
    tw, th = w // 16, h // 16
    means, quats, scales, logit_opa, sh, viewmat, K = _scene(6000, w, h, 11)
    radii, m2d, depths, conics, _ = fully_fused_projection(
        means, None, quats, scales, viewmat, K, w, h
    )
    colors = jax.nn.sigmoid(sh[None, :, 0, :])
    opas = jax.nn.sigmoid(logit_opa)[None]
    bg = jnp.asarray([[0.3, 0.6, 0.1]], jnp.float32)
    _, ids, fids = ops.isect_tiles(m2d, radii, depths, 16, tw, th)
    offsets = ops.isect_offset_encode(ids, 1, tw, th)
    # A capacity-padded arena whose tail holds valid-looking ids, as during training.
    res_p = ops.isect_tiles(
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
    offsets_p = ops.isect_offset_encode(res_p[1], 1, tw, th, _pair_count=pc)
    w_rgb = jnp.asarray(np.random.default_rng(3).uniform(-1, 1, (1, h, w, 3)), jnp.float32)

    def loss(xy, con, col, opa, b, off, ids_, pcount, *, det):
        rgb, alpha = rasterize_to_pixels(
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
            deterministic=det,
            _pair_count=pcount,
        )
        return jnp.sum(rgb * w_rgb) + jnp.sum(alpha)

    args = (m2d, conics, colors, opas, bg)
    grad_det = jax.jit(jax.grad(functools.partial(loss, det=True), argnums=(0, 1, 2, 3, 4)))
    grad_atomic = jax.jit(jax.grad(functools.partial(loss, det=False), argnums=(0, 1, 2, 3, 4)))
    g1 = grad_det(*args, offsets, fids, None)
    _assert_bitwise(g1, grad_det(*args, offsets, fids, None))
    _assert_bitwise(g1, grad_det(*args, offsets_p, fids_p, pc))
    _assert_close(g1, grad_atomic(*args, offsets, fids, None))

    with pytest.raises(NotImplementedError, match="tile_size=16"):
        rasterize_to_pixels(m2d, conics, colors, opas, w, h, 8, offsets, fids, deterministic=True)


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
    res = ops.isect_tiles(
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


def test_deterministic_rejects_unsupported_configurations():
    """Paths that still accumulate gradients atomically raise instead of running silently."""
    means, quats, scales, logit_opa, sh, viewmat, K = _scene(64, 32, 32, 2)
    opas = jax.nn.sigmoid(logit_opa)
    two_cams = jnp.concatenate([viewmat, viewmat])
    with pytest.raises(NotImplementedError, match="one image per call"):
        rasterization(
            means,
            quats,
            scales,
            opas,
            sh,
            two_cams,
            jnp.concatenate([K, K]),
            32,
            32,
            sh_degree=3,
            packed=False,
            deterministic=True,
        )
    with pytest.raises(NotImplementedError, match="absgrad"):
        rasterization(
            means,
            quats,
            scales,
            opas,
            sh,
            viewmat,
            K,
            32,
            32,
            sh_degree=3,
            packed=False,
            absgrad=True,
            deterministic=True,
        )
    pts = means[:16]
    for bad in ({"mode": "2dgs"}, {"absgrad": True}, {"pose_opt": True}, {"depth_loss": True}):
        with pytest.raises(ValueError, match="deterministic=True"):
            Trainer(
                create_splats_from_points(pts, jnp.full((16, 3), 0.5), sh_degree=1),
                TrainConfig(sh_degree=1, deterministic=True, **bad),
            )


@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_trainer_deterministic_runs_are_bitwise_identical(strategy: str):
    """Two trainers fed the same steps end with bit-identical parameters, through refinement."""
    rng = np.random.default_rng(123)
    pts = rng.uniform(-0.5, 0.5, size=(256, 3)).astype(np.float32)
    pts[:, 2] = rng.uniform(2.5, 4.0, size=256)
    cols = rng.uniform(0.1, 0.9, size=(256, 3)).astype(np.float32)
    vm = jnp.eye(4, dtype=jnp.float32)[None]
    K = jnp.array([[[64.0, 0.0, 24.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]]], jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 48, 48, 3)), jnp.float32)
    cfg = TrainConfig(
        max_steps=12,
        sh_degree=1,
        strategy=strategy,
        deterministic=True,  # type: ignore[arg-type]
        cap_max=320,
        use_bucketing=True,
        bucket_min_size=64,
    )
    trainers = []
    for _ in range(2):
        tr = Trainer(
            create_splats_from_points(jnp.asarray(pts), jnp.asarray(cols), sh_degree=1), cfg
        )
        tr.strategy.refine_start_iter = 4
        tr.strategy.refine_every = 4
        for s in range(12):
            tr.train_step(s, vm, K, tgt)
        tr.sync_bucket()
        trainers.append(tr)
    a, b = (tr.scene.splats for tr in trainers)
    for k in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        np.testing.assert_array_equal(_bits(a[k].get_value()), _bits(b[k].get_value()), err_msg=k)
