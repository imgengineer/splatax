# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pallas projection, radix sort, tile intersection, SH, and projection Adam."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._src.ops as ops
from _pallas_helpers import _backend_env, _make_scene, _rel_l2
from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, render
from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.train import AuxState, Batch, TrainConfig, _step, _train_step, create_state, train_step
from splatax.train._loss import loss_config
from splatax.train._pairs import empty_record
from splatax.train._pending import empty_updates
from splatax.train._render import render_config


@pytest.mark.gpu
@pytest.mark.pallas
def test_trainer_conic_vjp_thin_gaussian():
    """Check cancellation along the long axis against a float64 inverse VJP."""
    from splatax._src.pallas.projection import fully_fused_projection_pallas

    means = jnp.array([[0.0, 0.0, 1.0]], jnp.float32)
    quats = jnp.array([[1.0, 0.0, 0.0, 0.0]], jnp.float32)
    scales = jnp.array([[0.5, 1e-5, 0.01]], jnp.float32)
    rot = np.array([[0.8, -0.6], [0.6, 0.8]], dtype=np.float32)
    vm = jnp.eye(4, dtype=jnp.float32).at[:2, :2].set(rot)
    k = jnp.array([[1024, 0, 64], [0, 1024, 64], [0, 0, 1]], jnp.float32)

    def project(q, s):
        return fully_fused_projection_pallas(
            means,
            None,
            q,
            s,
            vm[None],
            k[None],
            128,
            128,
            compute_cam_grad=False,
            visible_only=True,
        )[3][0, 0]

    c, pullback = jax.vjp(project, quats, scales)
    # Use the saved FP32 conic so the reference isolates backward rounding.
    conic = np.asarray(c, np.float64)[[0, 1, 1, 2]].reshape(2, 2)
    assert np.linalg.cond(conic) > 1e5
    jac = 1024 * rot.astype(np.float64)
    sx, sy, _ = np.asarray(scales[0], np.float64)
    for xy in (np.float32(0.48), np.nextafter(np.float32(0.48), np.float32(1.0))):
        g = np.array([[0.64, xy], [xy, 0.36]], np.float32)
        dq, ds = pullback(jnp.array([g[0, 0], 2 * xy, g[1, 1]], jnp.float32))
        v = -jac.T @ (conic @ g @ conic) @ jac
        # At identity, only the z quaternion component rotates the projected axes.
        np.testing.assert_allclose(ds[0], [2 * sx * v[0, 0], 2 * sy * v[1, 1], 0], atol=1e-6)
        np.testing.assert_allclose(dq[0], [0, 0, 0, 4 * (sx**2 - sy**2) * v[0, 1]], atol=1e-6)


@pytest.mark.gpu
@pytest.mark.pallas
def test_trainer_projection_activations():
    """The fused projection must hand the same values and activated-space VJP to Adam."""
    from splatax._src.pallas._activations import prep_scales_opacities_pallas
    from splatax._src.pallas.projection import fully_fused_projection_pallas

    means, quats, scales, _, _, vm, ks, _ = _make_scene(seed=83, n=131, c=1)
    means = means.at[::7, 2].set(-1.0)
    means = means.at[5].set(jnp.array([100.0, 100.0, 2.0], jnp.float32))  # outside frustum
    log_scales = jnp.log(scales)
    logits = jnp.linspace(-6.0, 5.0, len(means), dtype=jnp.float32)
    # Straddle the 1/255 cull threshold and exercise both sigmoid branches.
    cutoff = -np.log(254.0)
    logits = logits.at[1:5].set(
        jnp.array([cutoff - 1e-4, cutoff + 1e-4, -100.0, 100.0], jnp.float32)
    )

    def run(fused):
        def loss(m, q, s, op):
            rad, xy, z, con, projected_op = fully_fused_projection_pallas(
                m,
                None,
                q,
                s,
                vm,
                ks,
                96,
                80,
                opacities=op,
                compute_cam_grad=False,
                defer_activation_bwd=fused,
            )
            opacity = projected_op if fused else op[None]
            opacity = jnp.where(jnp.all(rad > 0, axis=-1), opacity, 0.0)
            values = (xy, z, con, opacity)
            return sum(jnp.sum(v) for v in values), (rad, *values)

        raw = (log_scales, logits)
        inputs = raw if fused else prep_scales_opacities_pallas(*raw)
        return jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(means, quats, *inputs)

    expected = run(False)
    actual = run(True)
    assert jnp.any(expected[1][2]) and jnp.any(expected[1][3])
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(x).view(np.uint32), np.asarray(y).view(np.uint32))

    # Also verify calc_compensations=True with defer_activation_bwd=True (antialiased training).
    def run_aa(fused):
        def loss_aa(m, q, s, op):
            rad, xy, z, con, comp_or_op = fully_fused_projection_pallas(
                m,
                None,
                q,
                s,
                vm,
                ks,
                96,
                80,
                opacities=op,
                calc_compensations=True,
                compute_cam_grad=False,
                defer_activation_bwd=fused,
            )
            opacity = comp_or_op if fused else op[None] * comp_or_op
            opacity = jnp.where(jnp.all(rad > 0, axis=-1), opacity, 0.0)
            values = (xy, z, con, opacity)
            return sum(jnp.sum(v) for v in values), (rad, *values)

        raw = (log_scales, logits)
        inputs = raw if fused else prep_scales_opacities_pallas(*raw)
        return jax.value_and_grad(loss_aa, argnums=(0, 1, 2, 3), has_aux=True)(
            means, quats, *inputs
        )

    expected_aa = run_aa(False)
    actual_aa = run_aa(True)
    assert jnp.any(expected_aa[1][2]) and jnp.any(expected_aa[1][3])
    for x, y in zip(jax.tree.leaves(actual_aa), jax.tree.leaves(expected_aa), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6, equal_nan=False)
    # Dense fused projection zeros culled opacities (behind camera, out of frustum, low opacity).
    rad_raw, _, _, _, op_raw = fully_fused_projection_pallas(
        means,
        None,
        quats,
        log_scales,
        vm,
        ks,
        96,
        80,
        opacities=logits,
        compute_cam_grad=False,
        visible_only=False,
        defer_activation_bwd=True,
    )
    culled = ~jnp.all(rad_raw > 0, axis=-1)
    assert bool(culled[0, 0]) and bool(culled[0, 1]) and bool(culled[0, 5])
    np.testing.assert_array_equal(np.asarray(op_raw[culled]), 0.0)


def _train_two_steps(monkeypatch, config: TrainConfig, seed: int):
    """Train on two views in which a third of the Gaussians is invisible, with new compilations."""
    new_cache = functools.lru_cache(_step.compiled_step.__wrapped__)
    monkeypatch.setattr(_train_step, "compiled_step", new_cache)
    pts, _, _, _, _, vm, ks, _ = _make_scene(seed=seed, n=97, c=1)
    pts = pts.at[::3, 2].set(-1.0)
    gaussians = Gaussians.from_points(pts, jnp.full_like(pts, 0.5))
    # Clamp red for half the rows.
    gaussians = gaussians.replace(sh0=gaussians.sh0.at[1::2, :, 0].set(-3.0))
    target = jnp.full((1, 80, 96, 3), 0.25, jnp.float32)
    state, losses = create_state(gaussians, config), []
    for view in (vm, vm.at[0, 0, 3].set(1.5)):
        state, metrics = train_step(state, Batch(Cameras(view, ks, 96, 80), target))
        losses.append(metrics.loss)
    return losses, state.params, state.exp_avg, state.exp_avg_sq, state.stats


def _assert_leaves_close(actual, expected):
    """Equal up to the order of the atomic additions, which can round to the next short number."""
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        rtol = {jnp.bfloat16: 2**-7, jnp.float16: 2**-10}.get(x.dtype.type, 2e-4)
        np.testing.assert_allclose(x, y, rtol=rtol, atol=2e-6, equal_nan=False)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.usefixtures("tight_capacities")
def test_trainer_visible_only_projection(monkeypatch):
    """Poison culled rows: neither compact rasterization nor the Adam tail may use them."""
    from splatax._src.pallas import _mgpu, _sh_colors, isect, projection, rasterize

    orig_fwd = projection._proj_3dgs_fwd_pallas
    orig_bwd = projection._proj_3dgs_bwd_pallas
    calls = []
    orig_sh = _sh_colors.sh_colors_pallas
    orig_pack = rasterize._pack_aos_3dgs_pallas
    orig_raster = rasterize._backward_3dgs_pallas
    fused = []

    def is_visible(radii):
        return jnp.all(radii.reshape(-1, 2) > 0, axis=1)

    def poison(x, visible):
        return jnp.where(visible[:, None], x.reshape(len(visible), -1), jnp.nan).reshape(-1)

    def fwd(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        fused.append(kwargs["fuse_activations"])
        if kwargs.get("row_inputs") is not None:
            calls.append("rows")
            rows, depths, counts, words, tile_words = out
            has_tiles = _unpack_vis_words(tile_words, kwargs["N"])
            counts = jnp.where(has_tiles, counts, 0x7654321)
            return poison(rows, has_tiles), poison(depths, has_tiles), counts, words, tile_words
        if not kwargs.get("visible_only"):
            return out
        calls.append("fwd")
        rad, *values, counts, words = out
        return rad, *(poison(x, is_visible(rad)) for x in values), counts, words

    def bwd(*args, **kwargs):
        result = orig_bwd(*args, **kwargs)
        fused.append(kwargs["fuse_activations"])
        if kwargs.get("adam") is not None:
            calls.append("adam")
            return result  # the new state
        gm, gq, gs, gcov, gvm, *rest = result
        if kwargs.get("visible_only"):
            calls.append("bwd")
            visible = is_visible(args[6])
            return *(poison(x, visible) for x in (gm, gq, gs)), gcov, gvm, *rest
        return gm, gq, gs, gcov, gvm, *rest

    def sh_fwd(*args):
        rgb = orig_sh(*args)
        if isect._COMPACT_VIS_IDS_MIN == 65_536:
            calls.append("sh")
            return poison(rgb, is_visible(args[4])).reshape(rgb.shape)
        return rgb

    def pack(*args, **kwargs):
        if kwargs.get("sh3") is not None:
            calls.append("pack_sh3")
        return orig_pack(*args, **kwargs)

    def raster_bwd(*args, **kwargs):
        if kwargs["mask_sh_grad"]:
            calls.append("mask")
        return orig_raster(*args, **kwargs)

    def run(**settings):
        config = TrainConfig(bucket_min_size=65_536, **settings)
        out = _train_two_steps(monkeypatch, config, seed=91)
        assert set(fused) == {True}
        fused.clear()
        return out

    with _backend_env("pallas"):
        monkeypatch.setattr(projection, "_proj_3dgs_fwd_pallas", fwd)
        monkeypatch.setattr(projection, "_proj_3dgs_bwd_pallas", bwd)
        monkeypatch.setattr(_sh_colors, "sh_colors_pallas", sh_fwd)
        monkeypatch.setattr(rasterize, "_pack_aos_3dgs_pallas", pack)
        monkeypatch.setattr(rasterize, "_backward_3dgs_pallas", raster_bwd)
        absgrad = DefaultStrategy(absgrad=True)
        cases = [
            dict(),
            dict(scale_reg=0.01, opacity_reg=0.01),
            dict(strategy=MCMCStrategy(), scale_reg=0.01, opacity_reg=0.01),
            dict(antialiased=True),
            dict(antialiased=True, scale_reg=0.01, opacity_reg=0.01),
            dict(strategy=absgrad),
            dict(strategy=absgrad, antialiased=True, scale_reg=0.01, opacity_reg=0.01),
        ]
        refs = []
        for kw in cases:
            refs.append(run(**kw))
            assert not calls  # dense depth sort
        monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 65_536)
        # Without Blackwell instructions, other kernels evaluate the colors and pack the rows.
        for is_blackwell in {_mgpu._is_blackwell(), False}:
            with monkeypatch.context() as m:
                m.setattr(_mgpu, "_is_blackwell", lambda x=is_blackwell: x)
                out = run()
            assert set(calls) == {"adam", "mask"} | ({"rows"} if is_blackwell else {"fwd", "sh"})
            _assert_leaves_close(out, refs[0])
            calls.clear()
        project = {"rows"} if _mgpu._is_blackwell() else {"fwd", "sh"}
        for kw, ref in zip(cases[1:], refs[1:], strict=True):
            out = run(**kw)
            assert set(calls) == {"adam", "mask"} | project
            _assert_leaves_close(out, ref)
            calls.clear()
        # The statistics of the radii need the radii.
        sizes = dict(strategy=DefaultStrategy(refine_scale2d_stop_iter=100))
        out = run(**sizes)
        colors = "pack_sh3" if _mgpu._is_blackwell() else "sh"
        assert set(calls) == {"fwd", colors, "adam", "mask"}
        monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 1_000_000)
        _assert_leaves_close(out, run(**sizes))


def _pack_vis_words(visible: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_unpack_vis_words`, as int32."""
    bits = np.packbits(visible, bitorder="little")
    return np.pad(bits, (0, -len(bits) % 4)).view(np.int32)


def _unpack_vis_words(words: jax.Array, n_rows: int) -> jax.Array:
    """Bit ``j`` of word ``w`` -> row ``32 * w + j`` (one camera)."""
    bits = (words.reshape(-1, 1) >> jnp.arange(32, dtype=jnp.int32)) & 1
    return bits.reshape(-1)[:n_rows] != 0


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.usefixtures("tight_capacities")
def test_trainer_visible_only_projection_2dgs(monkeypatch):
    """2DGS: poison the culled rows of the projection and SH outputs and of the gradients; the
    compact trainer path must not read them."""
    from splatax._src.pallas import _mgpu, _sh_colors, isect, projection_2dgs, rasterize_2dgs

    orig_fwd = projection_2dgs._proj_2dgs_fwd_pallas
    orig_bwd = projection_2dgs._proj_2dgs_bwd_pallas
    orig_sh = _sh_colors.sh_colors_pallas
    orig_pack = rasterize_2dgs._pack_aos_2dgs_pallas
    orig_raster_bwd = rasterize_2dgs._backward_2dgs_pallas_fused
    calls = []

    def poison(x, vis):
        return jnp.where(vis[:, None], x.reshape(len(vis), -1), jnp.nan).reshape(-1)

    def fwd(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        if kwargs.get("row_inputs") is not None:
            calls.append("rows")
            rows, depths, counts, ellipses, words, tile_words = out
            has_tiles = _unpack_vis_words(tile_words, kwargs["N"])
            rows, depths, ellipses = (poison(x, has_tiles) for x in (rows, depths, ellipses))
            counts = jnp.where(has_tiles, counts, 0x7654321)
            return rows, depths, counts, ellipses, words, tile_words
        if not kwargs.get("visible_only"):
            return out
        calls.append("fwd")
        rad = out[0]
        words = out[-1]
        has_tc = kwargs.get("tile_count_spec") is not None
        mid_end = -2 if has_tc else -1
        vis = jnp.all(rad.reshape(-1, 2) > 0, axis=1)
        # Words that disagree with the radii poison every row.
        vis = vis & jnp.all(_unpack_vis_words(words, len(vis)) == vis)
        poisoned = tuple(poison(x, vis) for x in out[1:mid_end])
        return (rad, *poisoned, *out[mid_end:])

    def bwd(*args, **kwargs):
        result = orig_bwd(*args, **kwargs)
        if kwargs.get("adam") is not None:
            calls.append("adam")
            if not kwargs["needs_screen_grad"]:
                return result
            *state, screen = result
            return *state, poison(screen, _unpack_vis_words(kwargs["vis_words_1d"], kwargs["N"]))
        gm, gq, gs, gvm = result
        if not kwargs.get("visible_only"):
            return gm, gq, gs, gvm
        calls.append("bwd")
        vis = _unpack_vis_words(kwargs["vis_words_1d"], int(gm.size) // 3)
        return poison(gm, vis), poison(gq, vis), poison(gs, vis), gvm

    def sh_fwd(*args):
        rgb = orig_sh(*args)
        if isect._COMPACT_VIS_IDS_MIN != 65_536:
            return rgb
        calls.append("sh")
        return poison(rgb, jnp.all(args[4].reshape(-1, 2) > 0, axis=1)).reshape(rgb.shape)

    def pack(*args, **kwargs):
        if kwargs.get("sh3") is not None:
            calls.append("pack_sh3")
        return orig_pack(*args, **kwargs)

    def raster_bwd(*args, **kwargs):
        grads = orig_raster_bwd(*args, **kwargs)
        if kwargs.get("mask_sh_grad"):
            calls.append("mask")
        if not kwargs.get("zero_words"):
            return grads
        calls.append("zero_words")
        vis = _unpack_vis_words(kwargs["zero_radii_1d"], kwargs["m_count"])
        return grads._replace(rows=poison(grads.rows, vis), colors=poison(grads.colors, vis))

    def run(**settings):
        config = TrainConfig(method="2dgs", bucket_min_size=65_536, **settings)
        return _train_two_steps(monkeypatch, config, seed=92)

    with _backend_env("pallas"):
        monkeypatch.setattr(projection_2dgs, "_proj_2dgs_fwd_pallas", fwd)
        monkeypatch.setattr(projection_2dgs, "_proj_2dgs_bwd_pallas", bwd)
        monkeypatch.setattr(_sh_colors, "sh_colors_pallas", sh_fwd)
        monkeypatch.setattr(rasterize_2dgs, "_pack_aos_2dgs_pallas", pack)
        monkeypatch.setattr(rasterize_2dgs, "_backward_2dgs_pallas_fused", raster_bwd)
        geometry = dict(normal_loss_weight=0.05, dist_loss_weight=0.01)
        sizes = dict(strategy=DefaultStrategy(refine_scale2d_stop_iter=100))
        cases = [
            dict(),
            geometry,
            dict(strategy=MCMCStrategy(), **geometry),
            dict(strategy=DefaultStrategy(absgrad=True), **geometry),
            dict(scale_reg=0.01),
            sizes,
        ]
        refs = []
        for kw in cases:
            refs.append(run(**kw))
            assert not calls  # dense depth sort below _COMPACT_VIS_IDS_MIN rows
        monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 65_536)
        # Without Blackwell instructions, other kernels evaluate the colors and pack the rows.
        for is_blackwell in {_mgpu._is_blackwell(), False}:
            with monkeypatch.context() as m:
                m.setattr(_mgpu, "_is_blackwell", lambda x=is_blackwell: x)
                out = run(**cases[1])
            project = {"rows"} if is_blackwell else {"fwd", "sh"}
            assert set(calls) == {"adam", "mask", "zero_words"} | project
            (loss_a, p_a, *rest_a), (loss_r, p_r, *rest_r) = out, refs[1]
            _assert_leaves_close((loss_a, rest_a), (loss_r, rest_r))
            for actual, expected in zip(jax.tree.leaves(p_a), jax.tree.leaves(p_r), strict=True):
                np.testing.assert_allclose(actual, expected, rtol=0, atol=3.5e-3, equal_nan=False)
            calls.clear()
        project = {"rows"} if _mgpu._is_blackwell() else {"fwd", "sh"}
        for kw, ref in zip(cases, refs, strict=True):
            out = run(**kw)
            if kw is sizes and _mgpu._is_blackwell():
                project = {"fwd", "pack_sh3"}  # The statistics of the radii need the radii.
            assert set(calls) == {"adam", "mask", "zero_words"} | project
            # Atomic summation order can flip the sign of a near-zero quaternion gradient (turning
            # an isotropic surfel in its plane has none), and Adam's two steps then move it by
            # 1.7e-3 either way (also between two reference runs). The moments and statistics hold
            # the gradients linearly.
            (loss_a, p_a, *rest_a), (loss_r, p_r, *rest_r) = out, ref
            _assert_leaves_close((loss_a, rest_a), (loss_r, rest_r))
            for actual, expected in zip(jax.tree.leaves(p_a), jax.tree.leaves(p_r), strict=True):
                np.testing.assert_allclose(actual, expected, rtol=0, atol=3.5e-3, equal_nan=False)
            calls.clear()


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("clamp_rgb", [False, True])
def test_masked_sh3_rgb_matches_coalesced(clamp_rgb):
    """Preserve FMA order, the masked output and the partial last block."""
    from splatax._src.pallas._sh_fwd_kernels import _sh_rgb3_masked_pallas
    from splatax._src.pallas.sh import spherical_harmonics_pallas

    n = 269
    xyz, _, _, _, coeffs, vm, _, _ = _make_scene(seed=806, n=n, c=1)
    xyz = xyz.at[-1].set(0.0)  # zero-length view direction
    coeffs = coeffs.at[::2, 0, 0].set(-4.0)
    radii = jnp.ones((n, 2), jnp.int32).at[:32].set(0)
    radii = radii.at[32:64:2, 0].set(-1).at[64:96:3, 1].set(0)
    expected = spherical_harmonics_pallas(
        3, xyz, vm, coeffs, masks=jnp.all(radii > 0, axis=1)[None], clamp_rgb=clamp_rgb
    )
    got = _sh_rgb3_masked_pallas(
        xyz.reshape(-1),
        vm.reshape(-1),
        coeffs.reshape(-1),
        radii.reshape(-1),
        n,
        clamp_rgb,
        inline_vm=True,
    )
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint32), np.asarray(expected).reshape(-1).view(np.uint32)
    )


@pytest.mark.gpu
@pytest.mark.pallas
def test_trainer_compact_sh3_records():
    """Every live AoS field must match separate SH + packing, including gid and the culling limit."""
    from splatax._src.pallas._rasterize_3dgs_aux import _pack_aos_3dgs_pallas

    n = 269
    xyz, _, _, op, coeffs, vm, _, _ = _make_scene(seed=123, n=n, c=1)
    vm = vm.at[0, 0, 3].set(0.25)
    xyz = xyz.at[-1].set(jnp.array([-0.25, 0.0, 0.0]))  # zero-length direction
    sh0 = coeffs[:, :1].at[::2, 0, 0].set(-4.0)
    shn = coeffs[:, 1:]
    xy = xyz[:, :2].reshape(-1)
    con = jnp.tile(jnp.array([0.5, 0.125, 0.75], jnp.float32), n)

    @jax.jit
    def run(degree, count):
        ids = jnp.arange(n - 1, -1, -1, dtype=jnp.int32)
        ids = jnp.where(jnp.arange(n) < count, ids, -1)
        used = jnp.arange(15)[:, None] < (degree + 1) ** 2 - 1
        coeffs = sh0, jnp.where(used, shn, 0.0)
        rgb = ops.spherical_harmonics(3, xyz, vm, coeffs, clamp_rgb=True)

        def pack(colors, sh3=None):
            return _pack_aos_3dgs_pallas(
                xy,
                con,
                colors.reshape(-1),
                op,
                m_count=n,
                cdim=3,
                aos_stride=12,
                vis_order_1d=ids,
                vis_count_1d=count.reshape(1),
                gid_slot=9,
                sh3=sh3,
            ).reshape(n, 12)

        return pack(rgb), pack(
            sh0, (xyz.reshape(-1), vm.reshape(-1), shn.reshape(-1), degree.reshape(1))
        )

    with _backend_env("pallas"):
        for degree in range(4):
            for count in (0, 1, 257, n):
                ref, got = run(jnp.int32(degree), jnp.int32(count))
                np.testing.assert_array_equal(
                    np.asarray(got[:count]).view(np.uint32), np.asarray(ref[:count]).view(np.uint32)
                )

    with _backend_env("jax"), pytest.raises(ValueError, match="Pallas backend"):
        ops.rasterize_3dgs(
            xyz[None, :4, :2],
            con.reshape(1, n, 3)[:, :4],
            sh0[None, :4, 0],
            op[None, :4],
            16,
            16,
            16,
            jnp.zeros((1, 1, 1), jnp.int32),
            jnp.zeros((0,), jnp.int32),
            _pack_sh3=(
                xyz[:4].reshape(-1),
                vm.reshape(-1),
                shn[:4].reshape(-1),
                jnp.array([3], jnp.int32),
            ),
        )


def _projection_adam_step(params, m, v, rates, n: int, vm, ks, config: TrainConfig):
    """One step for the first ``n`` rows of the arrays, compiled anew."""
    cap = params["means"].shape[0]
    cameras, target = Cameras(vm, ks, 96, 80), jnp.full((1, 80, 96, 3), 0.4, jnp.float32)
    spec = _step.StepSpec(
        backend="pallas",
        render=render_config(
            config, cameras, 3, depth=None, geometry=False, max_intersections=65536
        ),
        loss=loss_config(config, 1.0, has_depth=False),
        capacity=cap,
        is_padded=True,
        num_cameras=1,
        height=80,
        width=96,
        has_stats=True,
        has_radii=True,
    )
    stats = [jnp.zeros(cap, jnp.float32) for _ in range(3)]
    inputs = _step.StepInputs(*[None] * len(_step.StepInputs._fields))._replace(
        learning_rates=rates,
        num_gaussians=jnp.int32(n),
        slot=jnp.int32(0),
        aux=AuxState(),
        record=empty_record(jax.devices()[0]),
    )
    pending = empty_updates(config, cap, 1, jax.devices()[0])[1:]
    return _step.compiled_step.__wrapped__(spec)(
        _step.StepState(*jax.tree.map(jnp.copy, (params, m, v)), pending, *stats),
        Batch(cameras, target),
        inputs,
    )


@pytest.mark.gpu
@pytest.mark.pallas
def test_trainer_projection_adam(monkeypatch):
    """Compare both complete steps on identical raster cotangents, including visible padding."""
    from splatax._src.pallas import isect, projection, rasterize

    n, cap = 259, 269  # partial last CTA; even the padding projects into the image
    xyz, q, s, _, sh, vm, ks, _ = _make_scene(seed=119, n=cap, c=1)
    params = {
        "quats": q,
        "shN": sh[:, 1:],
        "opacities": jnp.zeros((cap,), jnp.float32),
        "scales": jnp.log(s),
        "sh0": sh[:, :1],
        "means": xyz.at[:n:7, 2].set(-1.0),
    }
    m = {k: jnp.full_like(x, 0.03).at[2].set(0.0) for k, x in params.items()}
    v = {k: jnp.full_like(x, 0.01).at[2].set(0.0) for k, x in params.items()}
    # A single zero-state component in an otherwise nonzero vector must stay untouched.
    for state in (m, v):
        state["quats"] = state["quats"].at[1, 0].set(0.0)
    rates = np.array([0.007, 0.001, 0.05, 0.003, 0.002, 0.0001], np.float32)
    calls = []
    orig_bwd = projection._proj_3dgs_bwd_pallas

    def bwd(*args, **kw):
        calls.append(kw.get("adam") is not None)
        return orig_bwd(*args, **kw)

    def raster_grads(*args, **kw):
        # Avoid the order dependence of FP32 atomics; rows 1 and 2 have no cotangents.
        assert kw["mask_sh_grad"]
        g = jnp.linspace(-0.03, 0.03, cap * 3, dtype=jnp.float32).at[3:9].set(0.0)
        return g[: cap * 2].at[2:6].set(0.0), g, g, g[:cap], g[:1], g[:1]

    monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 1)
    monkeypatch.setattr(projection, "_proj_3dgs_bwd_pallas", bwd)
    monkeypatch.setattr(rasterize, "_backward_3dgs_pallas", raster_grads)
    render_3d = _step.render_3d

    def without_carriers(*args, options, **kw):
        return render_3d(*args, options=options._replace(projection_carriers=None), **kw)

    def run(fn):
        monkeypatch.setattr(_step, "render_3d", fn)
        return _projection_adam_step(params, m, v, rates, n, vm, ks, TrainConfig())

    with _backend_env("pallas"):
        expected, actual = run(without_carriers), run(render_3d)
    assert calls == [False, True]
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()
    for k in ("scales", "quats"):
        assert jnp.any(actual.state.params[k][1] != params[k][1])
        for old, new in zip(
            (params, m, v),
            (actual.state.params, actual.state.exp_avgs, actual.state.exp_avg_sqs),
            strict=True,
        ):
            np.testing.assert_array_equal(new[k][2], old[k][2])
            np.testing.assert_array_equal(new[k][:n:7], old[k][:n:7])
            np.testing.assert_array_equal(new[k][n:], old[k][n:])


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize(
    "scale_reg,opacity_reg,antialiased,absgrad",
    [
        (0.01, 0.01, False, False),
        (0.01, 0.01, True, False),
        (0.0, 0.0, False, True),
        (0.01, 0.01, True, True),
    ],
    ids=["reg", "reg+aa", "absgrad", "reg+aa+absgrad"],
)
def test_trainer_projection_adam_extended(
    monkeypatch, scale_reg, opacity_reg, antialiased, absgrad
):
    """Verify fused projection Adam + compact_vis + mask_sh_grad across reg, AA, and absgrad."""
    from splatax._src.pallas import isect, projection, rasterize

    n, cap = 259, 269
    xyz, q, s, _, sh, vm, ks, _ = _make_scene(seed=127, n=cap, c=1)
    params = {
        "quats": q,
        "shN": sh[:, 1:],
        "opacities": jnp.linspace(-1.5, 1.5, cap, dtype=jnp.float32),
        "scales": jnp.log(s),
        "sh0": jnp.abs(sh[:, :1]) + 1.0,
        "means": xyz.at[:n:7, 2].set(-1.0),
    }
    m = {k: jnp.full_like(x, 0.02).at[2].set(0.0) for k, x in params.items()}
    v = {k: jnp.full_like(x, 0.01).at[2].set(0.0) for k, x in params.items()}
    rates = np.array([0.007, 0.001, 0.05, 0.003, 0.002, 0.0001], np.float32)
    calls = []
    orig_bwd = projection._proj_3dgs_bwd_pallas

    def bwd(*args, **kw):
        calls.append(kw.get("adam") is not None)
        return orig_bwd(*args, **kw)

    def raster_grads(*args, **kw):
        g = jnp.linspace(-0.03, 0.03, cap * 3, dtype=jnp.float32).at[3:9].set(0.0)
        gm = g[: cap * 2].at[2:6].set(0.0)
        gop = g[:cap].at[1:3].set(0.0)
        # Keep invisible rows strictly zero on gop, matching dense rasterizer zeroing.
        gop = jnp.where(jnp.arange(cap) % 7 == 0, 0.0, gop)
        gop = jnp.where(jnp.arange(cap) >= n, 0.0, gop)
        gabs = jnp.abs(gm) * 1.5 if kw["compute_absgrad"] else g[:1]
        return gm, g, g, gop, g[:1], gabs

    monkeypatch.setattr(projection, "_proj_3dgs_bwd_pallas", bwd)
    monkeypatch.setattr(rasterize, "_backward_3dgs_pallas", raster_grads)

    config = TrainConfig(
        strategy=DefaultStrategy(absgrad=absgrad),
        antialiased=antialiased,
        opacity_reg=opacity_reg,
        scale_reg=scale_reg,
    )
    options = _step._options

    def run(fast: bool):
        with monkeypatch.context() as mp:
            mp.setattr(isect, "_COMPACT_VIS_IDS_MIN", 1 if fast else 1_000_000)
            if not fast:
                mp.setattr(_step.StepSpec, "fuses_projection", False)
                mp.setattr(_step, "_options", lambda s: options(s)._replace(visible_only=False))
            return _projection_adam_step(params, m, v, rates, n, vm, ks, config)

    with _backend_env("pallas"):
        expected, actual = run(False), run(True)
    assert calls == [False, True]
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6, equal_nan=False)
    # Padding rows [n, cap) must remain untouched even when scale_reg/opacity_reg > 0.
    for k in ("scales", "quats", "opacities"):
        for old, new in zip(
            (params, m, v),
            (actual.state.params, actual.state.exp_avgs, actual.state.exp_avg_sqs),
            strict=True,
        ):
            np.testing.assert_array_equal(new[k][n:], old[k][n:])
    if scale_reg > 0.0:
        # Invisible active rows (:n:7) must still move for scales due to scale_reg.
        assert jnp.any(actual.state.params["scales"][:n:7] != params["scales"][:n:7])
        # Invisible active rows must NOT move for quats.
        np.testing.assert_array_equal(actual.state.params["quats"][:n:7], params["quats"][:n:7])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cute", marks=pytest.mark.cute),
        pytest.param("pallas", marks=pytest.mark.pallas),
    ],
)
def test_compute_cam_grad_false_parity(backend: str):
    """_compute_cam_grad=False preserves all param grads and zeroes viewmats grad."""
    w, h = 80, 64
    for c in (1, 2):
        means, quats, scales, _opa, sh_c, viewmats, Ks, _bg = _make_scene(seed=7 + c, n=96, c=c)
        masks = jnp.ones((c, 96), dtype=jnp.bool_)

        def _proj_loss(m, q, s, vm, *, ccg: bool):
            rad, m2d, dep, con, _ = ops.project_3dgs(
                m,
                None,
                q,
                s,
                vm,
                Ks,
                w,
                h,
                _compute_cam_grad=ccg,
            )
            msk = jnp.all(rad > 0, axis=-1)
            return jnp.sum(
                jnp.where(msk[..., None], m2d * 0.1 + con[..., :2] * 0.2, 0.0)
            ) + jnp.sum(jnp.where(msk, dep * 0.05, 0.0))

        def _proj2d_loss(m, q, s, vm, *, ccg: bool):
            rad, m2d, dep, rt, nor = ops.project_2dgs(
                m,
                q,
                s,
                vm,
                Ks,
                w,
                h,
                _compute_cam_grad=ccg,
            )
            msk = jnp.all(rad > 0, axis=-1)
            return (
                jnp.sum(jnp.where(msk[..., None], m2d * 0.1, 0.0))
                + jnp.sum(jnp.where(msk, dep * 0.05, 0.0))
                + jnp.sum(jnp.where(msk[..., None, None], rt * 0.03, 0.0))
                + jnp.sum(jnp.where(msk[..., None], nor * 0.07, 0.0))
            )

        with _backend_env(backend):
            gm_t, gq_t, gs_t, gvm_t = jax.grad(
                lambda m, q, s, vm: _proj_loss(m, q, s, vm, ccg=True), argnums=(0, 1, 2, 3)
            )(means, quats, scales, viewmats)
            gm_f, gq_f, gs_f, gvm_f = jax.grad(
                lambda m, q, s, vm: _proj_loss(m, q, s, vm, ccg=False), argnums=(0, 1, 2, 3)
            )(means, quats, scales, viewmats)
            assert float(jnp.max(jnp.abs(gvm_t))) > 0.0
            assert float(jnp.max(jnp.abs(gvm_f))) == 0.0
            assert float(jnp.max(jnp.abs(gm_t - gm_f))) < 1e-5
            assert float(jnp.max(jnp.abs(gq_t - gq_f))) < 1e-5
            assert float(jnp.max(jnp.abs(gs_t - gs_f))) < 1e-5

            gm2_t, gq2_t, gs2_t, gvm2_t = jax.grad(
                lambda m, q, s, vm: _proj2d_loss(m, q, s, vm, ccg=True), argnums=(0, 1, 2, 3)
            )(means, quats, scales, viewmats)
            gm2_f, gq2_f, gs2_f, gvm2_f = jax.grad(
                lambda m, q, s, vm: _proj2d_loss(m, q, s, vm, ccg=False), argnums=(0, 1, 2, 3)
            )(means, quats, scales, viewmats)
            assert float(jnp.max(jnp.abs(gvm2_t))) > 0.0
            assert float(jnp.max(jnp.abs(gvm2_f))) == 0.0
            assert float(jnp.max(jnp.abs(gm2_t - gm2_f))) < 1e-5
            assert float(jnp.max(jnp.abs(gq2_t - gq2_f))) < 1e-5
            assert float(jnp.max(jnp.abs(gs2_t - gs2_f))) < 1e-5

            for deg in (0, 3):
                for split in (False, True):
                    c_arg = (sh_c[:, :1, :], sh_c[:, 1:, :]) if split else sh_c

                    def _sh_loss(m, vm, coef, *, _d=deg, ccg: bool):
                        out = ops.spherical_harmonics(
                            _d,
                            m,
                            vm,
                            coef,
                            masks=masks,
                            clamp_rgb=True,
                            _compute_cam_grad=ccg,
                        )
                        return jnp.sum(out * 0.25)

                    g_t = jax.grad(lambda m, vm, coef: _sh_loss(m, vm, coef, ccg=True), (0, 1, 2))(
                        means, viewmats, c_arg
                    )
                    g_f = jax.grad(lambda m, vm, coef: _sh_loss(m, vm, coef, ccg=False), (0, 1, 2))(
                        means, viewmats, c_arg
                    )
                    assert float(jnp.max(jnp.abs(g_f[1]))) == 0.0
                    assert float(jnp.max(jnp.abs(g_t[0] - g_f[0]))) < 1e-5
                    if split:
                        assert float(jnp.max(jnp.abs(g_t[2][0] - g_f[2][0]))) < 1e-5
                        assert float(jnp.max(jnp.abs(g_t[2][1] - g_f[2][1]))) < 1e-5
                    else:
                        assert float(jnp.max(jnp.abs(g_t[2] - g_f[2]))) < 1e-5


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_radix_sort_all_bit_widths():
    """Pallas radix sort matches CuTe bit-for-bit across 1/2/3-pass tile counts, empty, and ties."""
    from splatax._src.cute.isect import isect_tiles_cute
    from splatax._src.pallas.isect import isect_tiles_pallas

    rng = np.random.default_rng(701)
    ts = 16

    # Empty intersection case (cnt == 0)
    m_empty = jnp.zeros((1, 16, 2), dtype=jnp.float32)
    r_empty = jnp.zeros((1, 16, 2), dtype=jnp.int32)
    d_empty = jnp.ones((1, 16), dtype=jnp.float32)
    c_e = jax.jit(lambda: isect_tiles_cute(m_empty, r_empty, d_empty, ts, 8, 8))()
    p_e = jax.jit(lambda: isect_tiles_pallas(m_empty, r_empty, d_empty, ts, 8, 8))()
    for a, b in zip(c_e, p_e, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))

    m_count = 128
    for tw, th in ((2, 1), (8, 8), (16, 16), (60, 60), (256, 256), (500, 400)):
        w_px, h_px = tw * ts, th * ts
        m2d_np = np.stack([rng.uniform(0, w_px, m_count), rng.uniform(0, h_px, m_count)], axis=-1)[
            None
        ].astype(np.float32)
        # Inject duplicate coordinates and duplicate depths to stress tie stability.
        m2d_np[0, :16] = m2d_np[0, 0]
        dep_np = rng.uniform(0.5, 20.0, size=(1, m_count)).astype(np.float32)
        dep_np[0, :32] = 2.5
        rad = jnp.full((1, m_count, 2), 18, dtype=jnp.int32)
        m2d = jnp.asarray(m2d_np)
        dep = jnp.asarray(dep_np)
        c_res = jax.jit(
            lambda m=m2d, r=rad, d=dep, x=tw, y=th: isect_tiles_cute(m, r, d, ts, x, y)
        )()
        p_res = jax.jit(
            lambda m=m2d, r=rad, d=dep, x=tw, y=th: isect_tiles_pallas(m, r, d, ts, x, y)
        )()
        for ca, pa in zip(c_res, p_res, strict=True):
            assert np.array_equal(np.asarray(ca), np.asarray(pa))


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("tw,th,capacity", [(4, 4, 8193 * 16 + 3), (39, 35, 17 * 39 * 35 + 7)])
def test_isect_large_footprint_queue(tw, th, capacity):
    """Check repeated queue strides, partial scanline groups and a clipped last footprint."""
    from splatax._src.pallas.isect import isect_tiles_pallas

    n = 8193
    # Every ellipse covers the whole grid, including its corners.
    xy = jnp.zeros((1, n, 2), jnp.float32)
    radii = jnp.full((1, n, 2), 4096, jnp.int32)
    conics = jnp.broadcast_to(jnp.array([1e-6, 0.0, 1e-6], jnp.float32), (1, n, 3))
    ones = jnp.ones((1, n), jnp.float32)
    counts, keys, ids, pc, required = isect_tiles_pallas(
        xy,
        radii,
        ones,
        16,
        tw,
        th,
        sort=False,
        conics=conics,
        opacities=ones,
        max_isects=capacity,
        return_required=True,
    )
    area = tw * th
    size = min(capacity, n * area)
    np.testing.assert_array_equal(counts, area)
    assert int(pc[0]) == size and int(required[0]) == n * area
    # The short axis is traversed first, with x winning ties.
    tiles = np.arange(area).reshape(th, tw)
    order = (tiles.T if tw <= th else tiles).ravel()
    slots = np.arange(size)
    np.testing.assert_array_equal(keys[:size], order[slots % area])
    np.testing.assert_array_equal(ids[:size], slots // area)
    np.testing.assert_array_equal(keys[size:], np.uint32(0xFFFFFFFF))
    np.testing.assert_array_equal(ids[size:], -1)


@pytest.mark.gpu
@pytest.mark.pallas
def test_isect_inline_footprint_parity(monkeypatch):
    """3x3 inline tile-footprint encoding, SMEM coalesced emit, and iota radix sort must be bit-exact."""
    from splatax._src.pallas import isect

    rng = np.random.default_rng(2026)
    n = 4_321  # non-multiple of 256 / 2048 so partial tail CTAs are exercised
    w_px, h_px, ts = 192, 160, 16
    tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts

    # Mix invisible (cnt=0), tiny 1x1, elongated horizontal/vertical 1x2..3x3 (both is_y=True/False),
    # non-inline per-thread footprints and larger cooperative footprints.
    m2d = rng.uniform(0.0, 1.0, (1, n, 2)).astype(np.float32)
    m2d[..., 0] *= w_px
    m2d[..., 1] *= h_px
    depths = rng.uniform(0.5, 25.0, (1, n)).astype(np.float32)
    opa = rng.uniform(0.1, 0.99, (1, n)).astype(np.float32)
    rad = np.full((1, n, 2), 64, dtype=np.int32)
    rad[0, ::7] = 0  # invisible Gaussians

    # Build rotated/anisotropic conics across size regimes
    sx = np.full(n, 3.0, dtype=np.float32)
    sy = np.full(n, 3.0, dtype=np.float32)
    sx[1::4], sy[1::4] = 12.0, 4.0  # horizontal elongated (is_y=True)
    sx[2::4], sy[2::4] = 4.0, 12.0  # vertical elongated (is_y=False)
    sx[3::19], sy[3::19] = 28.0, 14.0  # medium (> 3x3)
    sx[::97], sy[::97] = 55.0, 45.0  # huge (>= 32 tiles)
    ang = rng.uniform(0.0, np.pi, n).astype(np.float32)
    ca, sa = np.cos(ang), np.sin(ang)
    ix, iy = 1.0 / (sx * sx), 1.0 / (sy * sy)
    c0 = ca * ca * ix + sa * sa * iy
    c1 = ca * sa * (ix - iy)
    c2 = sa * sa * ix + ca * ca * iy
    con = np.stack([c0, c1, c2], axis=-1)[None].astype(np.float32)

    m2d_j, rad_j, dep_j = jnp.asarray(m2d), jnp.asarray(rad), jnp.asarray(depths)
    con_j, opa_j = jnp.asarray(con), jnp.asarray(opa)

    # Lower compaction thresholds so inline_meta + compact_vis + onesweep all activate on n=4321
    monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 1024)
    max_isects = 65_536

    for compact_vis, det_perm in ((True, False), (False, False), (False, True)):
        kw = dict(
            conics=con_j,
            opacities=opa_j,
            max_isects=max_isects,
            skip_tail=True,
            return_pair_count=True,
            return_compact_vis=compact_vis,
            return_det_perm=det_perm,
        )
        # Default uses inline_meta=True; coalesced_emit=True disables inline_meta as reference.
        # The bound of the depths must not change the order.
        out_inl = jax.jit(
            lambda: isect.isect_tiles_pallas(m2d_j, rad_j, dep_j, ts, tw, th, min_depth=0.5, **kw)
        )()
        out_ref = jax.jit(
            lambda: isect.isect_tiles_pallas(
                m2d_j, rad_j, dep_j, ts, tw, th, coalesced_emit=True, **kw
            )
        )()
        cnt_i, keys_i, fids_i, pc_i = out_inl[:4]
        cnt_r, keys_r, fids_r, pc_r = out_ref[:4]
        np.testing.assert_array_equal(np.asarray(cnt_i), np.asarray(cnt_r))
        np.testing.assert_array_equal(np.asarray(pc_i), np.asarray(pc_r))
        pc = int(pc_i[0])
        assert pc > 0
        # Cover inline masks, both sides of the 16-pair cutoff, and longer spans.
        cnt_np = np.asarray(cnt_i).reshape(-1)
        assert (cnt_np == 0).any() and ((cnt_np >= 1) & (cnt_np <= 9)).any()
        assert ((cnt_np >= 10) & (cnt_np < 16)).any()
        assert ((cnt_np >= 16) & (cnt_np < 32)).any() and (cnt_np >= 32).any()
        np.testing.assert_array_equal(np.asarray(keys_i[:pc]), np.asarray(keys_r[:pc]))
        np.testing.assert_array_equal(np.asarray(fids_i[:pc]), np.asarray(fids_r[:pc]))
        if compact_vis:
            vids_i, vcnt_i = out_inl[4]
            vids_r, vcnt_r = out_ref[4]
            np.testing.assert_array_equal(np.asarray(vcnt_i), np.asarray(vcnt_r))
            vc = int(vcnt_i[0])
            np.testing.assert_array_equal(np.asarray(vids_i[:vc]), np.asarray(vids_r[:vc]))

    # The rows of the rasterizers give the same lists as their conics. With the bits of the
    # Gaussians that have tiles, the other counts and depths are not used.
    kw = dict(max_isects=max_isects, skip_tail=True, return_pair_count=True)
    log2e = 1.4426950408889634
    scaled = con * np.float32([-0.5 * log2e, -log2e, -0.5 * log2e])
    conics = jnp.asarray(scaled * np.float32([-2 / log2e, -1 / log2e, -2 / log2e]))
    lists = isect.isect_tiles_pallas(
        m2d_j, rad_j, dep_j, ts, tw, th, conics=conics, opacities=opa_j, **kw
    )
    for stride in (8, 12):
        rows = np.concatenate([m2d, scaled, opa[..., None], np.zeros((1, n, stride - 6))], axis=-1)
        rows = jnp.asarray(rows, jnp.float32)
        counts = np.asarray(
            isect._count_tiles_pallas(
                rows.reshape(-1), rad_j.reshape(-1), jnp.zeros(1), jnp.zeros(1), n_entries=n,
                tile_size=ts, tile_width=tw, tile_height=th, use_accutile=True, inline_meta=True,
                row_stride=stride,
            )
        )  # fmt: skip
        has_tiles = counts != 0
        from_rows = isect.isect_tiles_pallas(
            jnp.zeros((1, n, 2)), jnp.zeros(1, jnp.int32),
            jnp.where(has_tiles, dep_j, jnp.nan), ts, tw, th, packed_aos=rows,
            precomputed_counts=(jnp.where(has_tiles, counts, 0x7654321)[None], True),
            tile_words=jnp.asarray(_pack_vis_words(has_tiles)), min_depth=0.5, **kw,
        )  # fmt: skip
        pc = int(lists[3][0])
        assert int(from_rows[3][0]) == pc > 0
        for x, y in zip(from_rows[1:3], lists[1:3], strict=True):
            np.testing.assert_array_equal(x[:pc], y[:pc])


@pytest.mark.gpu
@pytest.mark.pallas
def test_projection_vis_words_partial_warp():
    """Visibility words cover a partial last warp (N % 32 != 0) and several cameras exactly."""
    from splatax._src.pallas.projection import fully_fused_projection_pallas

    rng = np.random.default_rng(7)
    w_px, h_px = 96, 64
    for n in (45, 160, 333):
        means = jnp.asarray(
            np.stack(
                [rng.uniform(-1.5, 1.5, n), rng.uniform(-1.0, 1.0, n), rng.uniform(-1.0, 6.0, n)],
                axis=-1,
            ),
            jnp.float32,
        )
        quats = jnp.asarray(rng.standard_normal((n, 4)), jnp.float32)
        scales = jnp.asarray(np.exp(rng.uniform(-3.5, -1.2, (n, 3))), jnp.float32)
        opacities = jnp.asarray(rng.uniform(0.002, 0.98, (n,)), jnp.float32)
        vms = np.stack([np.eye(4, dtype=np.float32)] * 3)
        vms[1, 0, 3], vms[2, 1, 3] = 0.3, -0.2
        k = np.array([[90.0, 0.0, w_px / 2.0], [0.0, 90.0, h_px / 2.0], [0.0, 0.0, 1.0]])
        Ks = jnp.asarray(np.broadcast_to(k.astype(np.float32), (3, 3, 3)).copy())
        out = fully_fused_projection_pallas(
            means,
            None,
            quats,
            scales,
            jnp.asarray(vms),
            Ks,
            w_px,
            h_px,
            opacities=opacities,
            tile_count_spec=(16, 6, 4, False),
        )
        vis = np.all(np.asarray(out[0]) > 0, axis=-1)
        assert 0 < vis.sum() < vis.size
        bits = np.zeros((3, -(-n // 32) * 32), np.uint64)
        bits[:, :n] = vis
        words = (bits.reshape(3, -1, 32) << np.arange(32, dtype=np.uint64)).sum(-1)
        np.testing.assert_array_equal(np.asarray(out[6]).view(np.uint32), words.astype(np.uint32))


def _raw_gaussians(n: int, seed: int):
    """Trainable values of Gaussians, some behind the camera or too transparent, and the camera."""
    rng = np.random.default_rng(seed)
    low, high = [-1.5, -1.0, -1.0], [1.5, 1.0, 6.0]
    values = (
        rng.uniform(low, high, (n, 3)),
        rng.standard_normal((n, 4)),
        rng.uniform(-4.5, -1.0, (n, 3)),
        rng.uniform(-7.0, 4.0, n),
    )
    view = np.eye(4, dtype=np.float32)
    view[0, 3] = 0.3
    K = np.array([[90.0, 0.0, 48.0], [0.0, 90.0, 32.0], [0.0, 0.0, 1.0]], np.float32)
    return *(jnp.asarray(x, jnp.float32) for x in values), jnp.asarray(view), jnp.asarray(K)


def _raw_colors(n: int, degree: int):
    """Trainable coefficients, and all of degree 3 with zeros above ``degree``."""
    rng = np.random.default_rng(degree)
    sh0 = jnp.asarray(rng.normal(size=(n, 1, 3)), jnp.float32)
    shN = jnp.asarray(0.3 * rng.normal(size=(n, 15, 3)), jnp.float16)
    used = jnp.arange(15)[:, None] < (degree + 1) ** 2 - 1
    return sh0, shN, (sh0, jnp.where(used, shN.astype(jnp.float32), 0.0))


def _with_padding(means, logits, seen: np.ndarray, num: int):
    """Replace the Gaussians after the first ``num`` ones by those of a padding.

    A projection to rows does not read the groups of 32 Gaussians after the first ``num``, which
    would be visible here. The other ones are transparent, as in the padding of a training.
    """
    index = jnp.arange(len(means))
    hidden, is_last_group = index >= num, index // 32 == (num - 1) // 32
    logits = jnp.where(hidden, jnp.where(is_last_group, -20.0, 1.0), logits)
    means = jnp.where(hidden[:, None], means[int(np.argmax(seen))], means)
    return means, logits, seen & ~np.asarray(hidden)


def _in_groups(rows: np.ndarray) -> np.ndarray:
    """All rows of the groups of 32 in which one is set."""
    return np.repeat(np.bitwise_or.reduceat(rows, np.arange(0, len(rows), 32)), 32)[: len(rows)]


def _assert_same_bits(actual, expected):
    actual, expected = (np.asarray(x, np.float32).view(np.uint32) for x in (actual, expected))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("degree", [0, 2, 3])
@pytest.mark.parametrize("n,antialiased", [(77, False), (160, True), (333, False)])
def test_projection_to_rows(n, antialiased, degree):
    """The rows equal those of separate kernels for the projection, the colors and the packing."""
    from splatax._src.pallas._rasterize_3dgs_aux import _pack_aos_3dgs_pallas
    from splatax._src.pallas.projection import fully_fused_projection_pallas, project_rows_pallas

    means, quats, log_scales, logits, view, K = _raw_gaussians(n, seed=n)
    sh0, shN, coeffs = _raw_colors(n, degree)
    num, spec = n - 40, (16, 6, 4, False)
    options = dict(calc_compensations=antialiased, tile_count_spec=spec)
    radii, means2d, depths, conics, opacities, _, _ = fully_fused_projection_pallas(
        means, None, quats, log_scales, view[None], K[None], 96, 64,
        opacities=logits, defer_activation_bwd=True, compute_cam_grad=False, **options,
    )  # fmt: skip
    with _backend_env("pallas"):
        colors = ops.spherical_harmonics(3, means, view[None], coeffs, clamp_rgb=True)
    expected = _pack_aos_3dgs_pallas(
        *(x.reshape(-1) for x in (means2d, conics, colors, opacities)),
        m_count=n,
        cdim=3,
        aos_stride=12,
    ).reshape(n, 12)

    seen = np.asarray(jnp.all(radii[0] > 0, axis=-1))
    means, logits, seen = _with_padding(means, logits, seen, num)
    rows, z, counts, vis_words, tile_words = project_rows_pallas(
        means, quats, log_scales, logits, sh0, shN, jnp.int32(degree), view[None], K[None], 96, 64,
        num_gaussians=jnp.int32(num), eps2d=0.3, near_plane=0.01, far_plane=1e10,
        radius_clip=0.0, **options,
    )  # fmt: skip
    has_tiles = np.asarray(_unpack_vis_words(tile_words, n))
    np.testing.assert_array_equal(vis_words[0], _pack_vis_words(seen))
    assert 0.1 * n < has_tiles.sum() <= seen.sum() < n and not np.any(has_tiles & ~seen)
    written = _in_groups(has_tiles)
    np.testing.assert_array_equal(counts[0][written] > 0, has_tiles[written])
    np.testing.assert_array_equal(z[0][has_tiles], depths[0][has_tiles])
    _assert_same_bits(rows[0][has_tiles], expected[has_tiles])
    np.testing.assert_array_equal(rows[0][written & ~has_tiles], 0.0)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("n,degree,has_depth", [(77, 3, False), (333, 0, True), (4321, 2, True)])
def test_projection_to_rows_2dgs(monkeypatch, n, degree, has_depth):
    """The rows, ellipses and tile lists of surfels equal those of separate kernels."""
    from splatax._src.constants import FILTER_INV_SQUARE_2DGS
    from splatax._src.pallas import isect
    from splatax._src.pallas.projection_2dgs import (
        fully_fused_projection_2dgs_pallas,
        project_rows_2dgs_pallas,
    )

    monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 1024)
    means, quats, log_scales, logits, view, K = _raw_gaussians(n, seed=n)
    sh0, shN, coeffs = _raw_colors(n, degree)
    num = n - 40
    is_inline = isect.should_use_inline_meta_3dgs(n, 1, 6, 4)
    assert is_inline == (n > 1024)
    options = dict(tile_count_spec=(16, 6, 4, is_inline))
    outputs = fully_fused_projection_2dgs_pallas(
        means, quats, log_scales, view[None], K[None], 96, 64, ell_opacities=logits,
        ell_include_lp_pad=False, defer_activation_bwd=True, **options,
    )  # fmt: skip
    seen = np.asarray(jnp.all(outputs[0][0] > 0, axis=-1))
    with _backend_env("pallas"):
        colors = ops.spherical_harmonics(3, means, view[None], coeffs, clamp_rgb=True)[0]
    means, logits, seen = _with_padding(means, logits, seen, num)
    rows, z, counts, ellipses, vis_words, tile_words = project_rows_2dgs_pallas(
        means, quats, log_scales, logits, sh0, shN, jnp.int32(degree), view[None], K[None], 96, 64,
        num_gaussians=jnp.int32(num), near_plane=0.01, far_plane=1e10, radius_clip=0.0,
        has_depth=has_depth, **options,
    )  # fmt: skip

    radii, means2d, depths, transforms, normals, centers, conics, opacities, all_counts = (
        np.asarray(x[0]) for x in outputs
    )
    has_tiles = seen & (all_counts != 0)
    np.testing.assert_array_equal(vis_words[0], _pack_vis_words(seen))
    np.testing.assert_array_equal(tile_words[0], _pack_vis_words(has_tiles))
    assert 0.1 * n < has_tiles.sum() <= seen.sum() < n
    np.testing.assert_array_equal(z[0][has_tiles], depths[has_tiles])
    written = _in_groups(has_tiles)
    np.testing.assert_array_equal(counts[0][written], np.where(has_tiles, all_counts, 0)[written])
    values = [transforms.reshape(n, 9), means2d, opacities[:, None], normals, colors]
    if has_depth:
        values.append(depths[:, None])
    expected = np.concatenate(values, axis=1)
    expected = np.pad(expected, ((0, 0), (0, rows.shape[-1] - expected.shape[1])))
    _assert_same_bits(rows[0][has_tiles], expected[has_tiles])
    expected = np.concatenate([centers, conics, radii.view(np.float32)], axis=1)
    _assert_same_bits(ellipses[0][has_tiles][:, :7], expected[has_tiles])

    # The lists only hold the surfels with tiles. What the kernel does not write is not used.
    options = dict(
        max_isects=65_536, skip_tail=True, return_pair_count=True,
        lp_filter_inv_sq=FILTER_INV_SQUARE_2DGS,
    )  # fmt: skip
    lists = isect.isect_tiles_pallas(
        *(jnp.asarray(x)[None] for x in (means2d, radii * seen[:, None], depths)), 16, 6, 4,
        conics=jnp.asarray(conics)[None], opacities=jnp.asarray(opacities)[None],
        ell_means2d=jnp.asarray(centers)[None], **options,
    )  # fmt: skip
    from_rows = isect.isect_tiles_pallas(
        jnp.zeros((1, n, 2)), jnp.zeros(1, jnp.int32), jnp.where(has_tiles, z, jnp.nan), 16, 6, 4,
        packed_aos=jnp.where(has_tiles[:, None], rows, jnp.nan),
        ellipses=jnp.where(has_tiles[:, None], ellipses, jnp.nan),
        precomputed_counts=(jnp.where(has_tiles, counts, 0x7654321), is_inline),
        tile_words=tile_words, min_depth=0.01, **options,
    )  # fmt: skip
    num_pairs = int(lists[3][0])
    assert int(from_rows[3][0]) == num_pairs > has_tiles.sum()
    for x, y in zip(from_rows[1:3], lists[1:3], strict=True):
        np.testing.assert_array_equal(x[:num_pairs], y[:num_pairs])


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("kind", ["3dgs", "2dgs", "inference"])
def test_projected_tile_counts_match_the_rows(kind):
    """The tile lists are computed from the rows, whose conics are rounded once more.

    The search ends at neighboring positions between which a Gaussian reaches one more tile, or one
    less. There, the last bit of the conic can decide.
    """
    from splatax._src.constants import FILTER_INV_SQUARE_2DGS
    from splatax._src.pallas._inference_proj import infer_proj_sh_pallas
    from splatax._src.pallas.isect import _count_tiles_pallas
    from splatax._src.pallas.projection import project_rows_pallas
    from splatax._src.pallas.projection_2dgs import project_rows_2dgs_pallas

    sizes, num_x, spec = np.linspace(4.0, 40.0, 150), 401, (16, 32, 32, False)
    n, unused = len(sizes) * num_x, jnp.zeros((1,), jnp.float32)
    scales = np.repeat(np.float32(np.float16(sizes / 512)), num_x)[:, None].repeat(3, axis=1)
    quats = np.tile(np.float32([1, 0, 0, 0]), (n, 1))
    view = jnp.eye(4, dtype=jnp.float32)
    K = jnp.asarray([[512, 0, 256], [0, 512, 256], [0, 0, 1]], jnp.float32)

    @jax.jit
    def count(x):
        """Numbers of tiles from the projection and from its rows."""
        means = jnp.stack([x, jnp.zeros(n), jnp.ones(n)], axis=-1)
        splats = means, quats, jnp.log(scales), jnp.zeros(n), jnp.zeros((n, 1, 3))
        camera = jnp.zeros((n, 15, 3), jnp.float16), jnp.int32(0), view[None], K[None], 512, 512
        planes = dict(near_plane=0.01, far_plane=1e10, radius_clip=0.0)
        grid = dict(n_entries=n, tile_size=16, tile_width=32, tile_height=32, use_accutile=True)
        if kind == "2dgs":
            rows, _, counts, ellipses, *_ = project_rows_2dgs_pallas(
                *splats, *camera, num_gaussians=jnp.int32(n), tile_count_spec=spec,
                has_depth=False, **planes,
            )  # fmt: skip
            means2d, opacities = rows[0, :, 9:11], rows[0, :, 11]
            centers, conics, radii = jnp.split(ellipses[0, :, :7], (2, 5), axis=1)
            of_rows = _count_tiles_pallas(
                means2d.reshape(-1), radii.reshape(-1).view(jnp.int32), conics.reshape(-1),
                opacities, ell_m2d_1d=centers.reshape(-1), lp_filter_inv_sq=FILTER_INV_SQUARE_2DGS,
                **grid,
            )  # fmt: skip
            return counts.reshape(-1), of_rows
        if kind == "inference":
            packed = jnp.concatenate([quats, scales, jnp.full((n, 1), 0.5)], axis=-1)
            radii, *_, rows, counts = infer_proj_sh_pallas(
                means.T, packed.astype(jnp.float16), jnp.zeros((n, 3), jnp.float16), view, K, 512,
                512, scene_sh_degree=0, eff_sh_degree=0, color_mode=0, return_aos=True,
                tile_count_spec=spec,
            )  # fmt: skip
        else:
            rows, _, counts, *_ = project_rows_pallas(
                *splats, *camera, num_gaussians=jnp.int32(n), tile_count_spec=spec, eps2d=0.3,
                calc_compensations=False, **planes,
            )  # fmt: skip
            radii = jnp.ones((n, 2), jnp.int32)
        of_rows = _count_tiles_pallas(
            rows.reshape(-1), radii.reshape(-1), unused, unused, row_stride=rows.shape[-1], **grid
        )
        return counts.reshape(-1), of_rows

    # Positions as the integers of their bits, first over the width of one tile.
    first, last = (np.full(len(sizes), np.float32(x).view(np.int32)) for x in (0.03, 0.0625))
    for _ in range(3):
        steps = np.linspace(0, 1, num_x) * (last - first)[:, None]
        bits = first[:, None] + np.round(steps).astype(np.int32)
        counts, of_rows = count(jnp.asarray(bits.view(np.float32).reshape(-1)))
        np.testing.assert_array_equal(counts, of_rows)
        changes = np.diff(np.asarray(counts).reshape(bits.shape), axis=1) != 0
        assert changes.any(axis=1).mean() > 0.8
        at = changes.argmax(axis=1)
        middle = np.take_along_axis(bits, at[:, None], axis=1)[:, 0]
        width = np.maximum((last - first) // num_x, num_x // 2)
        first, last = middle - width, middle + width


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("n", [1, 2048, 40_001])
def test_compaction_with_words(n):
    """With words, the counts of entries without tiles are not used."""
    from splatax._src.pallas._isect_compact import _compact_vis_depth_pallas

    rng = np.random.default_rng(n)
    has_tiles = rng.random(n) < 0.3
    has_tiles[0] = True
    counts = rng.integers(1, 9, n).astype(np.int32)
    depths = jnp.asarray(rng.uniform(0.5, 25.0, n), jnp.float32)
    *expected, num = _compact_vis_depth_pallas(
        jnp.asarray(np.where(has_tiles, counts, 0)), depths, n, emit_compact_meta=True
    )
    *actual, num_with_words = _compact_vis_depth_pallas(
        jnp.asarray(counts),
        depths,
        n,
        emit_compact_meta=True,
        words=jnp.asarray(_pack_vis_words(has_tiles)),
    )
    num = int(num.reshape(()))
    assert num == int(num_with_words.reshape(())) == has_tiles.sum()
    np.testing.assert_array_equal(expected[1][:num], np.flatnonzero(has_tiles))
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(x[:num], y[:num])
    # With a bound for the depths, the keys are the distances to the power of two below it.
    keys = _compact_vis_depth_pallas(jnp.asarray(counts), depths, n, min_depth=0.4)[0]
    from_bound = np.asarray(depths).view(np.uint32) - np.float32(0.25).view(np.uint32)
    np.testing.assert_array_equal(keys, from_bound)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("n,c", [(45, 1), (160, 3), (333, 1)])
def test_projection_2dgs_vis_words_and_visible_only(n, c):
    """2DGS words match the radii (partial last warp, several cameras); visible-only rows and
    their gradients equal the fully written projection."""
    from splatax._src.pallas.projection_2dgs import fully_fused_projection_2dgs_pallas

    rng = np.random.default_rng(n + c)
    w_px, h_px = 96, 64
    means = jnp.asarray(
        np.stack(
            [rng.uniform(-1.5, 1.5, n), rng.uniform(-1.0, 1.0, n), rng.uniform(-1.0, 6.0, n)],
            axis=-1,
        ),
        jnp.float32,
    )
    quats = jnp.asarray(rng.standard_normal((n, 4)), jnp.float32)
    scales = jnp.asarray(np.exp(rng.uniform(-3.5, -1.2, (n, 3))), jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.002, 0.98, (n,)), jnp.float32)
    vms = np.stack([np.eye(4, dtype=np.float32)] * c)
    vms[1:, 0, 3] = 0.3
    k = np.array([[90.0, 0.0, w_px / 2.0], [0.0, 90.0, h_px / 2.0], [0.0, 0.0, 1.0]])
    Ks = jnp.asarray(np.broadcast_to(k.astype(np.float32), (c, 3, 3)).copy())

    def project(m, q, s, fast):
        return fully_fused_projection_2dgs_pallas(
            m,
            q,
            s,
            jnp.asarray(vms),
            Ks,
            w_px,
            h_px,
            compute_cam_grad=False,
            ell_opacities=opacities,
            visible_only=fast,
            vis_words=fast,
        )

    ref, ref_vjp = jax.vjp(lambda m, q, s: project(m, q, s, False), means, quats, scales)
    out, out_vjp = jax.vjp(lambda m, q, s: project(m, q, s, True), means, quats, scales)
    vis = np.all(np.asarray(ref[0]) > 0, axis=-1)
    assert 0 < vis.sum() < vis.size
    np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(ref[0]))
    bits = np.zeros((c, -(-n // 32) * 32), np.uint64)
    bits[:, :n] = vis
    words = (bits.reshape(c, -1, 32) << np.arange(32, dtype=np.uint64)).sum(-1)
    np.testing.assert_array_equal(np.asarray(out[7]).view(np.uint32), words.astype(np.uint32))
    for a, b in zip(out[1:7], ref[1:7], strict=True):
        np.testing.assert_array_equal(np.asarray(a)[vis], np.asarray(b)[vis])
    cots = [jnp.zeros_like(ref[0])] + [
        jnp.asarray(rng.standard_normal(x.shape), jnp.float32) for x in ref[1:5]
    ]
    cots += [jnp.zeros_like(x) for x in ref[5:]]
    g_ref = ref_vjp(tuple(cots))
    g_out = out_vjp((*cots, jnp.zeros(out[7].shape, jax.dtypes.float0)))
    # With one camera the gradients of culled rows are left unwritten. Several cameras add
    # their gradients atomically (in no fixed order), so a sum whose per-camera terms cancel
    # can differ by a rounding step of the largest term.
    rows = vis[0] if c == 1 else np.ones(n, bool)
    for a, b in zip(g_out, g_ref, strict=True):
        b_rows = np.asarray(b)[rows]
        np.testing.assert_allclose(
            np.asarray(a)[rows],
            b_rows,
            rtol=0 if c == 1 else 1e-5,
            atol=0 if c == 1 else 1e-6 * float(np.abs(b_rows).max()),
        )


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_fused_projection_3dgs_count_tiles_parity():
    """Fused projection_3dgs_fwd + count_tiles is bit-exact on counts/outputs and matches VJP."""
    from splatax._src.pallas.isect import _count_tiles_pallas, isect_tiles_pallas
    from splatax._src.pallas.projection import fully_fused_projection_pallas

    rng = np.random.default_rng(1201)
    n, w_px, h_px, ts = 512, 96, 64, 16
    tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
    means = jnp.asarray(
        np.stack(
            [
                rng.uniform(-1.5, 1.5, n),
                rng.uniform(-1.0, 1.0, n),
                rng.uniform(0.5, 6.0, n),
            ],
            axis=-1,
        ),
        jnp.float32,
    )
    quats = jnp.asarray(rng.standard_normal((n, 4)), jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(np.exp(rng.uniform(-3.5, -1.2, (n, 3))), jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.002, 0.98, (n,)), jnp.float32)
    vm0 = np.eye(4, dtype=np.float32)
    vm1 = np.eye(4, dtype=np.float32)
    vm1[0, 3] = 0.2
    viewmats = jnp.asarray(np.stack([vm0, vm1], axis=0))
    Ks = jnp.asarray(
        np.broadcast_to(
            np.array(
                [[90.0, 0.0, w_px / 2.0], [0.0, 90.0, h_px / 2.0], [0.0, 0.0, 1.0]], np.float32
            ),
            (2, 3, 3),
        ).copy()
    )
    # Build explicit symmetric 3x3 covars for the use_covars=True check.
    a_mat = rng.standard_normal((n, 3, 3)).astype(np.float32) * 0.04
    covars = jnp.asarray(
        np.einsum("nij,nkj->nik", a_mat, a_mat) + np.eye(3, dtype=np.float32) * 1e-4
    )

    for inline_meta in (False, True):
        for calc_comp in (False, True):
            for cam_model in ("pinhole", "ortho"):
                for defer_act in (False, True):
                    vm_c = viewmats[:1] if defer_act else viewmats
                    k_c = Ks[:1] if defer_act else Ks
                    c_cnt = 1 if defer_act else 2
                    sc_in = jnp.log(scales) if defer_act else scales
                    op_in = jnp.log(opacities / (1.0 - opacities)) if defer_act else opacities
                    ref = fully_fused_projection_pallas(
                        means,
                        None,
                        quats,
                        sc_in,
                        vm_c,
                        k_c,
                        w_px,
                        h_px,
                        calc_compensations=calc_comp,
                        camera_model=cam_model,
                        opacities=op_in,
                        defer_activation_bwd=defer_act,
                    )
                    fused = fully_fused_projection_pallas(
                        means,
                        None,
                        quats,
                        sc_in,
                        vm_c,
                        k_c,
                        w_px,
                        h_px,
                        calc_compensations=calc_comp,
                        camera_model=cam_model,
                        opacities=op_in,
                        defer_activation_bwd=defer_act,
                        tile_count_spec=(ts, tw, th, inline_meta),
                    )
                    assert len(fused) == 7
                    for r_arr, f_arr in zip(ref, fused[:5], strict=True):
                        np.testing.assert_array_equal(np.asarray(f_arr), np.asarray(r_arr))
                    # Visibility words: bit j of word w is radii[32 * w + j] > 0 on both axes.
                    vis = np.all(np.asarray(ref[0]) > 0, axis=-1)
                    bits = np.zeros((c_cnt, -(-n // 32) * 32), np.uint64)
                    bits[:, :n] = vis
                    words = (bits.reshape(c_cnt, -1, 32) << np.arange(32, dtype=np.uint64)).sum(-1)
                    np.testing.assert_array_equal(
                        np.asarray(fused[6]).view(np.uint32), words.astype(np.uint32)
                    )
                    if defer_act:
                        opa_bc = ref[4]
                    else:
                        opa_bc = jnp.broadcast_to(opacities[None], (c_cnt, n))
                        if calc_comp:
                            opa_bc = opa_bc * ref[4]
                    ref_cnt = _count_tiles_pallas(
                        ref[1].reshape(-1),
                        ref[0].reshape(-1),
                        ref[3].reshape(-1),
                        opa_bc.reshape(-1),
                        n_entries=c_cnt * n,
                        tile_size=ts,
                        tile_width=tw,
                        tile_height=th,
                        use_accutile=True,
                        inline_meta=inline_meta,
                    ).reshape(c_cnt, n)
                    np.testing.assert_array_equal(np.asarray(fused[5]), np.asarray(ref_cnt))

                    # Verify isect_tiles_pallas with precomputed_counts matches unfused bit-for-bit.
                    isect_ref = isect_tiles_pallas(
                        ref[1],
                        ref[0],
                        ref[2],
                        ts,
                        tw,
                        th,
                        conics=ref[3],
                        opacities=opa_bc,
                        return_pair_count=True,
                    )
                    isect_pre = isect_tiles_pallas(
                        fused[1],
                        fused[0],
                        fused[2],
                        ts,
                        tw,
                        th,
                        conics=fused[3],
                        opacities=opa_bc,
                        return_pair_count=True,
                        precomputed_counts=(fused[5], inline_meta),
                    )
                    for a_r, a_p in zip(isect_ref, isect_pre, strict=True):
                        np.testing.assert_array_equal(np.asarray(a_p), np.asarray(a_r))

    # Explicit covars path + bit-exact counts.
    ref_cov = fully_fused_projection_pallas(
        means, covars, None, None, viewmats[:1], Ks[:1], w_px, h_px, opacities=opacities
    )
    fused_cov = fully_fused_projection_pallas(
        means,
        covars,
        None,
        None,
        viewmats[:1],
        Ks[:1],
        w_px,
        h_px,
        opacities=opacities,
        tile_count_spec=(ts, tw, th, True),
    )
    ref_cov_cnt = _count_tiles_pallas(
        ref_cov[1].reshape(-1),
        ref_cov[0].reshape(-1),
        ref_cov[3].reshape(-1),
        opacities.reshape(-1),
        n_entries=n,
        tile_size=ts,
        tile_width=tw,
        tile_height=th,
        use_accutile=True,
        inline_meta=True,
    ).reshape(1, n)
    np.testing.assert_array_equal(np.asarray(fused_cov[5]), np.asarray(ref_cov_cnt))

    # Empty N=0 edge case.
    empty_out = fully_fused_projection_pallas(
        jnp.zeros((0, 3), jnp.float32),
        None,
        jnp.zeros((0, 4), jnp.float32),
        jnp.zeros((0, 3), jnp.float32),
        viewmats[:1],
        Ks[:1],
        w_px,
        h_px,
        opacities=jnp.zeros((0,), jnp.float32),
        tile_count_spec=(ts, tw, th, True),
    )
    assert len(empty_out) == 7 and empty_out[5].shape == (1, 0)
    assert empty_out[6].shape == (1, 0)

    # Full VJP gradient parity between fused and unfused projection.
    def _proj_loss(m, q, s, vm, fused_flag: bool):
        out = fully_fused_projection_pallas(
            m,
            None,
            q,
            s,
            vm,
            Ks,
            w_px,
            h_px,
            calc_compensations=True,
            opacities=opacities,
            tile_count_spec=(ts, tw, th, True) if fused_flag else None,
        )
        return (
            jnp.sum(out[1] ** 2)
            + jnp.sum(out[2] ** 2)
            + jnp.sum(out[3] ** 2)
            + jnp.sum(out[4] ** 2)
        )

    g_ref = jax.jit(jax.grad(_proj_loss, argnums=(0, 1, 2, 3)), static_argnums=(4,))(
        means, quats, scales, viewmats, False
    )
    g_fus = jax.jit(jax.grad(_proj_loss, argnums=(0, 1, 2, 3)), static_argnums=(4,))(
        means, quats, scales, viewmats, True
    )
    for gr, gf in zip(g_ref, g_fus, strict=True):
        np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=1e-6, atol=1e-6)

    # The renderer uses the fused counts: compare it with the CuTe and JAX back ends.
    cols = jnp.asarray(rng.uniform(0.05, 0.95, (n, 3)), jnp.float32)
    gaussians = ActivatedGaussians(means, quats, scales, opacities)
    cameras = Cameras(viewmats, Ks, w_px, h_px)
    for calc_comp in (False, True):
        images = []
        for backend in ("pallas", "cute", "jax"):
            with _backend_env(backend):
                out = render(gaussians, cameras, RenderConfig(antialiased=calc_comp), colors=cols)
            images.append((out.rgb, out.alpha))
        (p_rgb, p_alp), (c_rgb, c_alp), (j_rgb, j_alp) = images
        np.testing.assert_allclose(np.asarray(p_rgb), np.asarray(c_rgb), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(p_alp), np.asarray(c_alp), rtol=1e-5, atol=1e-5)
        assert _rel_l2(p_rgb, j_rgb) < 5e-5
        assert _rel_l2(p_alp, j_alp) < 5e-5


@pytest.mark.gpu
@pytest.mark.pallas
def test_radix_sort_with_more_partitions_than_blocks():
    """The blocks take several partitions, and add up the counts of more than a thousand others."""
    from splatax._src.pallas._pair_sort_onesweep import _radix_sort_pairs_onesweep_pallas

    n, capacity = 2_500_000, 2_621_440
    rng = np.random.default_rng(1203)
    keys = np.zeros(capacity, np.uint32)
    keys[:n] = rng.integers(0, 1 << 28, n, dtype=np.uint32)
    keys[: n // 2] &= 0xFFFF  # with equal keys
    _, order = _radix_sort_pairs_onesweep_pallas(
        jnp.asarray(keys),
        jnp.zeros(capacity, jnp.int32),
        jnp.array([n], jnp.int32),
        capacity,
        4,
        7,
        implicit_iota_vals=True,
        return_keys=False,
    )
    np.testing.assert_array_equal(order[:n], np.argsort(keys[:n], kind="stable"))


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("dtype", [jnp.uint16, jnp.uint32, jnp.int64])
@pytest.mark.parametrize("n", [0, 1, 127, 128, 1151, 1152, 10_495, 10_496, 200_000])
def test_tile_offsets(n, dtype):
    """A tile starts at its first pair, and one without pairs where the next tile does."""
    from splatax._src.pallas.isect import isect_offset_encode_pallas

    images, th, tw = 2, 21, 37
    n_tiles = images * th * tw
    rng = np.random.default_rng(n)
    tiles = np.sort(rng.choice(rng.choice(n_tiles, n_tiles // 2, replace=False), n))
    expected = np.searchsorted(tiles, np.arange(n_tiles)).reshape(images, th, tw)
    keys = (tiles // (th * tw) << (th * tw - 1).bit_length()) | tiles % (th * tw)
    # The keys after the pairs do not count.
    padded = np.concatenate([keys, rng.integers(0, 1 << 11, 300)])
    if dtype == jnp.int64:  # The depth is in the lower half.
        padded = (padded << 32) | rng.integers(0, 1 << 32, padded.size)
    with jax.enable_x64(dtype == jnp.int64):
        padded = jnp.asarray(padded, dtype)
        count = jnp.array([n], jnp.int32)
        offsets = isect_offset_encode_pallas(padded, images, tw, th, pair_count=count)
        np.testing.assert_array_equal(offsets, expected)
        if n > 0:
            offsets = isect_offset_encode_pallas(padded[:n], images, tw, th)
            np.testing.assert_array_equal(offsets, expected)


@pytest.mark.gpu
@pytest.mark.pallas
def test_isect_block_scan_partial_and_reused_scratch():
    """Exercise the carry and shared-memory reuse across 1024-block scan iterations."""
    from splatax._src.pallas._pair_sort_scan import _scan_block_sums_pallas

    chunk = 2048
    n_blocks = 2051
    rng = np.random.default_rng(448)
    sums = rng.integers(0, 100_000, n_blocks + 1, dtype=np.int32)
    sums[::3] = 0
    expected = np.r_[np.int32(0), np.cumsum(sums[:-1], dtype=np.int32)]

    @jax.jit
    def scan(x, n):
        return _scan_block_sums_pallas(x, n, n_blocks * chunk, chunk, capacity=7_000_000)

    for blocks in (0, 1, 127, 128, 129, 1023, 1024, 1025, n_blocks):
        active = max(0, blocks * chunk - 7)
        prefix, total, stored = scan(jnp.asarray(sums), jnp.array([active], dtype=jnp.int32))
        np.testing.assert_array_equal(np.asarray(prefix)[: blocks + 1], expected[: blocks + 1])
        assert int(total) == expected[blocks]
        assert int(stored) == min(expected[blocks], 7_000_000)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("first", [0, 5, 33, 700, 1030])
def test_block_scan_holds_large_sums(first):
    """From ``first`` on, the sums would wrap around at ``2**31`` and again at ``2**32``."""
    from splatax._src.constants import MAX_ISECTS
    from splatax._src.pallas._pair_sort_scan import _scan_block_sums_pallas

    n_blocks, chunk = 1500, 2048
    sums = np.random.default_rng(first).integers(0, 1000, n_blocks + 1)
    sums[first::7] = [3 << 30, 1 << 29, MAX_ISECTS] + [1 << 27] * (len(sums[first::7]) - 3)
    expected = np.minimum(np.r_[0, np.cumsum(sums[:-1])], MAX_ISECTS + 1)
    blocks = jnp.asarray(sums.astype(np.uint32).view(np.int32))
    count = jnp.array([n_blocks * chunk], jnp.int32)
    prefix, total, stored = _scan_block_sums_pallas(blocks, count, n_blocks * chunk, chunk)
    np.testing.assert_array_equal(prefix, expected)
    assert int(total) == int(stored) == MAX_ISECTS + 1


@pytest.mark.gpu
@pytest.mark.pallas
def test_isect_radix_sort_packed_ranks_and_implicit_iota_parity():
    """Packed 8-bit ranks and Pass-0 implicit iota match stable lexsort on OneSweep & standard paths."""
    from splatax._src.pallas._pair_sort_onesweep import _radix_sort_pairs_onesweep_pallas
    from splatax._src.pallas.pair_sort import _radix_sort_pairs_pallas

    rng = np.random.default_rng(1202)
    for n_items, n_alloc in ((137, 256), (4321, 5000), (9001, 10240)):
        keys_np = np.zeros(n_alloc, dtype=np.uint32)
        vals_np = np.zeros(n_alloc, dtype=np.int32)
        keys_np[:n_items] = rng.integers(0, 1 << 31, size=n_items, dtype=np.uint32)
        # Inject duplicate keys to verify strict stability across 8-bit rank packing.
        keys_np[: min(64, n_items)] = keys_np[0]
        keys_np[:n_items:31] = keys_np[0]
        vals_np[:n_items] = rng.integers(0, 100_000, size=n_items, dtype=np.int32)

        order_exp = np.argsort(keys_np[:n_items], kind="stable")
        ref_k = keys_np[:n_items][order_exp]
        ref_v = vals_np[:n_items][order_exp]
        ref_iota = order_exp.astype(np.int32)

        keys_j = jnp.asarray(keys_np)
        vals_j = jnp.asarray(vals_np)
        pc_j = jnp.array([n_items], dtype=jnp.int32)

        # 1. OneSweep with explicit values and with Pass-0 implicit_iota_vals=True.
        ok1, ov1 = jax.jit(
            lambda k, v, p: _radix_sort_pairs_onesweep_pallas(
                k, v, p, n_alloc, 4, 8, implicit_iota_vals=False
            )
        )(keys_j, vals_j, pc_j)
        np.testing.assert_array_equal(np.asarray(ok1)[:n_items], ref_k)
        np.testing.assert_array_equal(np.asarray(ov1)[:n_items], ref_v)

        ok2, ov2 = jax.jit(
            lambda k, v, p: _radix_sort_pairs_onesweep_pallas(
                k, v, p, n_alloc, 4, 8, implicit_iota_vals=True
            )
        )(keys_j, vals_j, pc_j)
        np.testing.assert_array_equal(np.asarray(ok2)[:n_items], ref_k)
        np.testing.assert_array_equal(np.asarray(ov2)[:n_items], ref_iota)

        # Three or more passes always dispatch to OneSweep. Use two 8-bit passes
        # on tile keys to exercise the standard histogram / scan / scatter path.
        tile_keys = keys_np.astype(np.uint16)
        order_exp = np.argsort(tile_keys[:n_items], kind="stable")
        ref_k = tile_keys[:n_items][order_exp]
        ref_v = vals_np[:n_items][order_exp]
        ref_iota = order_exp.astype(np.int32)
        keys_j = jnp.asarray(tile_keys)
        sk1, sv1 = jax.jit(
            lambda k, v, p: _radix_sort_pairs_pallas(
                k, v, p, n_alloc, 1 << 16, implicit_iota_vals=False
            )
        )(keys_j, vals_j, pc_j)
        np.testing.assert_array_equal(np.asarray(sk1)[:n_items], ref_k)
        np.testing.assert_array_equal(np.asarray(sv1)[:n_items], ref_v)

        sk2, sv2 = jax.jit(
            lambda k, v, p: _radix_sort_pairs_pallas(
                k, v, p, n_alloc, 1 << 16, implicit_iota_vals=True
            )
        )(keys_j, vals_j, pc_j)
        np.testing.assert_array_equal(np.asarray(sk2)[:n_items], ref_k)
        np.testing.assert_array_equal(np.asarray(sv2)[:n_items], ref_iota)
