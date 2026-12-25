# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests covering P0 correctness fixes across optimizers, rendering, Trainer, and examples."""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from PIL import Image

from splatax._src.backend import cute_available, pallas_available
from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
from splatax._src.ops.projection import project_2dgs, project_3dgs
from splatax._src.ops.queries import indices_in_range_2dgs, indices_in_range_3dgs
from splatax._src.rendering.gaussians_2d import rasterization_2dgs
from splatax._src.rendering.gaussians_3d import rasterization
from splatax.densify import split as strategy_split
from splatax.losses import fused_l1_ssim_loss, identity_distance
from splatax.nn import DeformationTable, DeformNetwork
from splatax.optim import SelectiveAdam, selective_adam
from splatax.profile import main as profile_main, profiler, timeit
from splatax.train import TrainConfig, Trainer, create_splats_from_points


def _make_scene_tensors(B: int = 1, C: int = 2, N: int = 16, sh_degree: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    prefix = (B,) if B > 1 else ()
    means = rng.uniform(-0.6, 0.6, size=(*prefix, N, 3)).astype(np.float32)
    means[..., 2] = rng.uniform(2.5, 4.5, size=(*prefix, N)).astype(np.float32)
    quats = rng.standard_normal((*prefix, N, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    scales = rng.uniform(0.06, 0.14, size=(*prefix, N, 3)).astype(np.float32)
    opacities = rng.uniform(0.3, 0.85, size=(*prefix, N)).astype(np.float32)
    K_sh = (sh_degree + 1) ** 2
    sh0 = rng.uniform(-0.5, 0.5, size=(*prefix, N, 1, 3)).astype(np.float32)
    shN = rng.uniform(-0.1, 0.1, size=(*prefix, N, K_sh - 1, 3)).astype(np.float32)

    viewmats = np.broadcast_to(np.eye(4, dtype=np.float32), (*prefix, C, 4, 4)).copy()
    for ci in range(C):
        viewmats[..., ci, 0, 3] = (ci - 0.5 * (C - 1)) * 0.25
    Ks = np.broadcast_to(
        np.array([[48.0, 0.0, 16.0], [0.0, 48.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        (*prefix, C, 3, 3),
    ).copy()
    return (
        jnp.asarray(means),
        jnp.asarray(quats),
        jnp.asarray(scales),
        jnp.asarray(opacities),
        jnp.asarray(sh0),
        jnp.asarray(shN),
        jnp.asarray(viewmats),
        jnp.asarray(Ks),
    )


def test_selective_adam_schedule_advances_step():
    sched = optax.exponential_decay(init_value=1.0, transition_steps=1, decay_rate=0.5)
    tx = selective_adam(learning_rate=sched)
    p = jnp.ones((4, 3), dtype=jnp.float32)
    g = jnp.ones((4, 3), dtype=jnp.float32)
    vis = jnp.array([True, False, True, False])
    st = tx.init(p)
    assert int(st.step) == 0

    u0, st1 = tx.update(g, st, p, visibility=vis)
    u1, st2 = tx.update(g, st1, p, visibility=vis)
    assert int(st1.step) == 1
    assert int(st2.step) == 2
    # Decayed LR at step 1 must yield strictly smaller magnitude updates than step 0.
    assert float(jnp.abs(u1[0, 0])) < float(jnp.abs(u0[0, 0]))
    assert jnp.all(u0[1] == 0.0) and jnp.all(u1[1] == 0.0)

    # Stateful SelectiveAdam also increments its step counter.
    param = nnx.Param(jnp.ones((4, 3), dtype=jnp.float32))
    opt = SelectiveAdam([param], lr=1e-2)
    opt.step(visibility=vis, grads=g)
    opt.step(visibility=vis, grads=g)
    assert float(opt.state[opt._param_key(param)]["step"]) == pytest.approx(2.0)


def test_identity_distance_zero_diff_finite_grad():
    eye = jnp.eye(3, 4, dtype=jnp.float32).reshape(1, 12, 1, 1, 1)
    grid_zero = jnp.broadcast_to(eye, (2, 12, 2, 2, 2))
    val, grad = jax.value_and_grad(lambda x: jnp.sum(identity_distance(x)))(grid_zero)
    assert float(val) == pytest.approx(0.0)
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(jnp.max(jnp.abs(grad))) == pytest.approx(0.0)

    grid_pert = grid_zero + 0.1
    val_p, grad_p = jax.value_and_grad(lambda x: jnp.sum(identity_distance(x)))(grid_pert)
    assert np.isfinite(float(val_p)) and float(val_p) > 0.0
    assert bool(jnp.all(jnp.isfinite(grad_p))) and float(jnp.max(jnp.abs(grad_p))) > 0.0


def test_fused_l1_ssim_loss_non_f32_target():
    rng = np.random.default_rng(7)
    pred = jnp.asarray(rng.uniform(0.0, 1.0, size=(32, 32, 3)), dtype=jnp.float32)
    tgt_f32 = jnp.asarray(rng.uniform(0.0, 1.0, size=(32, 32, 3)), dtype=jnp.float32)
    tgt_f16 = tgt_f32.astype(jnp.float16)

    l32, g32 = jax.value_and_grad(fused_l1_ssim_loss)(pred, tgt_f32)
    l16, g16 = jax.value_and_grad(fused_l1_ssim_loss)(pred, tgt_f16)
    assert np.isfinite(float(l16)) and bool(jnp.all(jnp.isfinite(g16)))
    np.testing.assert_allclose(np.asarray(l16), np.asarray(l32), atol=2e-3)
    np.testing.assert_allclose(np.asarray(g16), np.asarray(g32), atol=2e-3)


def test_deform_network_1d_opacities_and_table_split_order():
    net = DeformNetwork(feature_dim=8, hidden_dim=16, num_layers=2, rngs=nnx.Rngs(0))
    n = 10
    means = jnp.zeros((n, 3), dtype=jnp.float32)
    quats = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4))
    opas_1d = jnp.linspace(-1.0, 1.0, n, dtype=jnp.float32)
    opas_2d = opas_1d[:, None]
    t = jnp.zeros((n, 1), dtype=jnp.float32)
    feats = jnp.ones((n, 8), dtype=jnp.float32)

    m1, q1, o1 = net(means, quats, opas_1d, t, feats)
    m2, q2, o2 = net(means, quats, opas_2d, t, feats)
    assert o1.shape == (n,)
    assert o2.shape == (n, 1)
    np.testing.assert_allclose(np.asarray(o1), np.asarray(o2[:, 0]))
    np.testing.assert_allclose(np.asarray(m1), np.asarray(m2))
    np.testing.assert_allclose(np.asarray(q1), np.asarray(q2))

    # DeformationTable.split child ordering must match strategy.ops.split (tiled, not interleaved).
    tbl = DeformationTable(6)
    tbl.set_indices(jnp.array([1, 4]), True)  # mask = [F, T, F, F, T, F]
    sel_mask = jnp.array([False, True, True, False, True, False])  # indices [1, 2, 4] -> [T, F, T]
    tbl.split(jnp.where(sel_mask)[0], factor=2)

    params = {
        "means": nnx.Param(jnp.zeros((6, 3), dtype=jnp.float32)),
        "scales": nnx.Param(jnp.full((6, 3), -3.0, dtype=jnp.float32)),
        "quats": nnx.Param(
            jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (6, 4))
        ),
        "opacities": nnx.Param(jnp.zeros((6,), dtype=jnp.float32)),
    }
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in params.items()}
    state = {
        "dynamic_mask": jnp.array([False, True, False, False, True, False]),
        "rng_key": jax.random.PRNGKey(0),
    }
    strategy_split(params, opts, state, sel_mask)
    np.testing.assert_array_equal(np.asarray(tbl.mask), np.asarray(state["dynamic_mask"]))


def test_profile_timeit_sync_and_cli_jit(monkeypatch, tmp_path):
    profiler.clear()
    monkeypatch.setenv("TIMEIT", "1")

    @timeit("p0_test_fn")
    def _work(x):
        return jnp.sum(x * x)

    out = _work(jnp.ones((64, 64), dtype=jnp.float32))
    assert float(out) == pytest.approx(4096.0)
    assert "p0_test_fn" in profiler and profiler["p0_test_fn"] > 0.0

    means, quats, scales, opacities, sh0, shN, viewmats, Ks = _make_scene_tensors(
        B=1, C=1, N=8, sh_degree=1
    )
    payload = {
        "means": np.asarray(means),
        "quats": np.asarray(quats),
        "scales": np.asarray(scales),
        "opacities": np.asarray(opacities),
        "colors": np.asarray(jnp.concatenate([sh0, shN], axis=-2)),
        "viewmats": np.asarray(viewmats),
        "Ks": np.asarray(Ks),
        "width": 32,
        "height": 32,
        "sh_degree": 1,
        "packed": False,
    }
    pkl_path = tmp_path / "capture.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(payload, f)

    profile_main(["--input", str(pkl_path), "--warmup", "1", "--iterations", "2"])


def _available_backends() -> list[str]:
    backends = ["jax"]
    if cute_available():
        backends.append("cute")
    if pallas_available():
        backends.append("pallas")
    return backends


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("mode", ["3dgs", "2dgs", "eval3d"])
def test_broadcast_backgrounds_and_masks_fwd_bwd(monkeypatch, backend, mode):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    means, quats, scales, opacities, sh0, shN, viewmats, Ks = _make_scene_tensors(
        B=1, C=2, N=12, sh_degree=1, seed=11
    )
    colors = jnp.concatenate([sh0, shN], axis=-2)
    bg_1d = jnp.array([0.2, 0.4, 0.6], dtype=jnp.float32)
    bg_2d = jnp.broadcast_to(bg_1d[None, :], (2, 3))

    def _run_loss(bg):
        if mode == "2dgs":
            rc, _, _, _, _, _, _ = rasterization_2dgs(
                means,
                quats,
                scales,
                opacities,
                colors,
                viewmats,
                Ks,
                32,
                32,
                sh_degree=1,
                packed=False,
                tile_size=16,
                backgrounds=bg,
            )
        else:
            rc, _, _ = rasterization(
                means,
                quats,
                scales,
                opacities,
                colors,
                viewmats,
                Ks,
                32,
                32,
                sh_degree=1,
                packed=False,
                tile_size=16,
                with_ut=(mode == "eval3d"),
                with_eval3d=(mode == "eval3d"),
                backgrounds=bg,
            )
        return jnp.sum(rc)

    val_1d, grad_1d = jax.value_and_grad(_run_loss)(bg_1d)
    val_2d, grad_2d = jax.value_and_grad(_run_loss)(bg_2d)
    assert grad_1d.shape == (3,)
    np.testing.assert_allclose(np.asarray(val_1d), np.asarray(val_2d), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(grad_1d), np.asarray(jnp.sum(grad_2d, axis=0)), rtol=1e-4, atol=1e-4
    )

    # Invalid background shape must raise ValueError rather than reading OOB on GPU.
    with pytest.raises(ValueError):
        _run_loss(jnp.zeros((5, 3), dtype=jnp.float32))


def test_multiscene_batched_packed_sh_3dgs_and_2dgs():
    means, quats, scales, opacities, sh0, shN, viewmats, Ks = _make_scene_tensors(
        B=2, C=2, N=12, sh_degree=2, seed=23
    )
    colors = jnp.concatenate([sh0, shN], axis=-2)

    rc_dense, ra_dense, _ = rasterization(
        means, quats, scales, opacities, colors, viewmats, Ks, 32, 32, sh_degree=2, packed=False
    )
    rc_pack, ra_pack, _ = rasterization(
        means, quats, scales, opacities, colors, viewmats, Ks, 32, 32, sh_degree=2, packed=True
    )
    rc_tup, _, _ = rasterization(
        means,
        quats,
        scales,
        opacities,
        (sh0, shN),
        viewmats,
        Ks,
        32,
        32,
        sh_degree=2,
        packed=True,
    )
    assert rc_pack.shape == (2, 2, 32, 32, 3)
    np.testing.assert_allclose(np.asarray(rc_pack), np.asarray(rc_dense), atol=1e-4)
    np.testing.assert_allclose(np.asarray(rc_tup), np.asarray(rc_dense), atol=1e-4)
    np.testing.assert_allclose(np.asarray(ra_pack), np.asarray(ra_dense), atol=1e-4)

    rc2_dense, _, _, _, _, _, _ = rasterization_2dgs(
        means, quats, scales, opacities, colors, viewmats, Ks, 32, 32, sh_degree=2, packed=False
    )
    rc2_pack, _, _, _, _, _, _ = rasterization_2dgs(
        means, quats, scales, opacities, colors, viewmats, Ks, 32, 32, sh_degree=2, packed=True
    )
    np.testing.assert_allclose(np.asarray(rc2_pack), np.asarray(rc2_dense), atol=1e-4)


@pytest.mark.parametrize("render", [rasterization, rasterization_2dgs])
def test_packed_camera_features_and_tile_metadata_match_dense(render):
    means, quats, scales, opacities, sh0, shN, viewmats, Ks = _make_scene_tensors(
        B=2, C=2, N=12, sh_degree=2, seed=23
    )
    # Each camera has different colors. Culling a row also changes the packed IDs.
    means = means.at[0, 0, 2].set(-1.0)
    dc = jnp.stack([sh0, sh0 + 0.1], axis=1)
    rest = jnp.stack([shN, -shN], axis=1)
    background = jnp.full((2, 2, 3), 0.25)

    def loss(colors, packed):
        out = render(
            means,
            quats,
            scales,
            opacities,
            (colors, rest),
            viewmats,
            Ks,
            33,
            27,
            sh_degree=2,
            packed=packed,
            render_mode="RGB+ED",
            backgrounds=background,
            max_isects=320,
        )
        return out[0][..., :3].sum(), (out[0], out[1], out[-1])

    (_, (rgbd, alpha, meta)), grad = jax.value_and_grad(loss, has_aux=True)(dc, True)
    (_, (ref, ref_alpha, ref_meta)), ref_grad = jax.value_and_grad(loss, has_aux=True)(dc, False)
    np.testing.assert_allclose(rgbd, ref, atol=1e-4)
    np.testing.assert_allclose(alpha, ref_alpha, atol=1e-5)
    np.testing.assert_allclose(grad, ref_grad, rtol=1e-4, atol=1e-4)
    assert meta["isect_offsets"].shape == (2, 2, 2, 3)
    for key in ("isect_offsets", "isect_ids", "pair_count", "max_isects_required"):
        np.testing.assert_array_equal(meta[key], ref_meta[key])
    count = int(meta["pair_count"][0])
    assert not bool(meta["isect_overflow"]) and 0 < count < 320
    assert jnp.all(meta["flatten_ids"][count:] == -1)


def test_chunked_absgrad_accumulates_all_chunks():
    means, quats, scales, opacities, _, _, viewmats, Ks = _make_scene_tensors(
        B=1, C=1, N=12, sh_degree=0, seed=31
    )
    rng = np.random.default_rng(31)
    feats_4ch = jnp.asarray(rng.uniform(0.1, 0.9, size=(12, 4)), dtype=jnp.float32)

    def _run_absgrad(channel_chunk: int):
        carrier = jnp.zeros((1, 12, 2), dtype=jnp.float32)

        def _loss(c_arg):
            rc, _, _ = rasterization(
                means,
                quats,
                scales,
                opacities,
                feats_4ch,
                viewmats,
                Ks,
                32,
                32,
                packed=False,
                absgrad=True,
                channel_chunk=channel_chunk,
                means2d_grad_carrier=c_arg,
            )
            # Only supervise channels 0..1 (chunk 0 when channel_chunk=2).
            return jnp.sum(rc[..., :2])

        return jax.grad(_loss)(carrier)

    g_single = _run_absgrad(channel_chunk=4)
    g_chunked = _run_absgrad(channel_chunk=2)
    assert float(jnp.sum(jnp.abs(g_chunked))) > 0.0
    np.testing.assert_allclose(np.asarray(g_chunked), np.asarray(g_single), rtol=1e-4, atol=1e-4)


def test_rasterize_to_indices_in_range_ignores_neg1_sentinels():
    means, quats, scales, opacities, _, _, viewmats, Ks = _make_scene_tensors(
        B=1, C=1, N=8, sh_degree=0, seed=41
    )
    radii, means2d, depths, conics, _ = project_3dgs(
        means, None, quats, scales, viewmats, Ks, 32, 32, packed=False
    )
    _, isect_ids, flatten_ids = intersect_tiles(means2d, radii, depths, 16, 2, 2, sort=True)
    offsets = encode_tile_offsets(isect_ids, 1, 2, 2).reshape(1, 2, 2)
    padded_fids = jnp.concatenate([flatten_ids, jnp.full((8,), -1, dtype=jnp.int32)])

    trans = jnp.ones((1, 32, 32), dtype=jnp.float32)
    g_ref, p_ref, i_ref = indices_in_range_3dgs(
        0, 4, trans, means2d, conics, opacities[None], 32, 32, 16, offsets, flatten_ids
    )
    g_pad, p_pad, i_pad = indices_in_range_3dgs(
        0, 4, trans, means2d, conics, opacities[None], 32, 32, 16, offsets, padded_fids
    )
    np.testing.assert_array_equal(np.asarray(g_pad), np.asarray(g_ref))
    np.testing.assert_array_equal(np.asarray(p_pad), np.asarray(p_ref))
    np.testing.assert_array_equal(np.asarray(i_pad), np.asarray(i_ref))

    r2, m2, d2, rt2, _ = project_2dgs(means, quats, scales, viewmats, Ks, 32, 32, packed=False)
    _, ids2, fids2 = intersect_tiles(m2, r2, d2, 16, 2, 2, sort=True)
    off2 = encode_tile_offsets(ids2, 1, 2, 2).reshape(1, 2, 2)
    padded_fids2 = jnp.concatenate([fids2, jnp.full((8,), -1, dtype=jnp.int32)])
    g2_ref, p2_ref, i2_ref = indices_in_range_2dgs(
        0, 4, trans, m2, rt2, opacities[None], 32, 32, 16, off2, fids2
    )
    g2_pad, p2_pad, i2_pad = indices_in_range_2dgs(
        0, 4, trans, m2, rt2, opacities[None], 32, 32, 16, off2, padded_fids2
    )
    np.testing.assert_array_equal(np.asarray(g2_pad), np.asarray(g2_ref))
    np.testing.assert_array_equal(np.asarray(p2_pad), np.asarray(p2_ref))
    np.testing.assert_array_equal(np.asarray(i2_pad), np.asarray(i2_ref))


def test_public_jit_meta_tail_safe_and_2dgs_mixed_precision():
    means, quats, scales, opacities, sh0, shN, viewmats, Ks = _make_scene_tensors(
        B=1, C=1, N=12, sh_degree=1, seed=51
    )
    colors = jnp.concatenate([sh0, shN], axis=-2)

    @jax.jit
    def _jit_3d(m, q, s, o, c):
        return rasterization(m, q, s, o, c, viewmats, Ks, 32, 32, sh_degree=1, packed=False)

    _, _, meta3 = _jit_3d(means, quats, scales, opacities, colors)
    assert "pair_count" in meta3
    pc3 = int(jnp.asarray(meta3["pair_count"]).reshape(-1)[0])
    fids3 = np.asarray(meta3["flatten_ids"])
    if pc3 < fids3.shape[0]:
        assert np.all(fids3[pc3:] == -1)

    # 2DGS with fp32 means + fp16 colors under @jax.jit must not read uninitialized tail.
    @jax.jit
    def _jit_2d_fp16(m, q, s, o, c_f16):
        return rasterization_2dgs(
            m, q, s, o, c_f16, viewmats, Ks, 32, 32, sh_degree=None, packed=False
        )

    c_f16 = jnp.full((12, 3), 0.5, dtype=jnp.float16)
    rc2, ra2, _, _, _, _, meta2 = _jit_2d_fp16(means, quats, scales, opacities, c_f16)
    assert bool(jnp.all(jnp.isfinite(rc2))) and bool(jnp.all(jnp.isfinite(ra2)))
    assert "pair_count" in meta2
    pc2 = int(jnp.asarray(meta2["pair_count"]).reshape(-1)[0])
    fids2 = np.asarray(meta2["flatten_ids"])
    if pc2 < fids2.shape[0]:
        assert np.all(fids2[pc2:] == -1)


def test_trainer_packed_default_2dgs_geom_and_3dgut_warning():
    rng = np.random.default_rng(61)
    n = 24
    pts = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 4.0, size=(n,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[48.0, 0.0, 16.0], [0.0, 48.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 32, 32, 3)), dtype=jnp.float32)

    # 1. packed=True + DefaultStrategy must not crash with KeyError.
    scene_p = create_splats_from_points(pts, cols, sh_degree=1)
    tr_p = Trainer(
        scene_p,
        TrainConfig(mode="3dgs", sh_degree=1, packed=True, strategy="default", use_jit=False),
    )
    st0 = tr_p.train_step(0, viewmats, Ks, tgt)
    assert np.isfinite(st0["loss"])
    assert float(jnp.sum(tr_p.strategy_state["grad2d"])) > 0.0

    # 2. mode="2dgs" sets key_for_gradient="gradient_2dgs" and supports normal + dist losses.
    for use_jit in (False, True):
        scene_2d = create_splats_from_points(pts, cols, sh_degree=1)
        tr_2d = Trainer(
            scene_2d,
            TrainConfig(
                mode="2dgs",
                sh_degree=1,
                strategy="default",
                normal_loss_weight=0.05,
                dist_loss_weight=0.01,
                use_jit=use_jit,
            ),
        )
        assert tr_2d.strategy.key_for_gradient == "gradient_2dgs"
        st_2d = tr_2d.train_step(0, viewmats, Ks, tgt)
        assert np.isfinite(st_2d["loss"]) and float(st_2d["loss"]) > 0.0

    # 3. mode="3dgut" + strategy="default" warns user to use strategy="mcmc".
    scene_ut = create_splats_from_points(pts, cols, sh_degree=1)
    with pytest.warns(UserWarning, match="strategy='mcmc'"):
        Trainer(scene_ut, TrainConfig(mode="3dgut", sh_degree=1, strategy="default"))


def _write_mini_colmap_dir(root: Path) -> Path:
    sparse = root / "sparse" / "0"
    imgs = root / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    imgs.mkdir(parents=True, exist_ok=True)

    arr = np.full((32, 32, 3), 128, dtype=np.uint8)
    Image.fromarray(arr).save(imgs / "img0.png")

    (sparse / "cameras.txt").write_text("1 PINHOLE 32 32 48.0 48.0 16.0 16.0\n", encoding="utf-8")
    (sparse / "images.txt").write_text(
        "1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 img0.png\n0.0 0.0 -1\n",
        encoding="utf-8",
    )
    pts_lines = [
        f"{i + 1} {0.1 * ((i % 4) - 1.5):.3f} {0.1 * ((i // 4) - 1.5):.3f} 3.0 120 140 160 0.1\n"
        for i in range(12)
    ]
    (sparse / "points3D.txt").write_text("".join(pts_lines), encoding="utf-8")
    return root


def test_examples_colmap_loading_packed_and_ssim_layout(tmp_path):
    examples_dir = str(Path(__file__).resolve().parent.parent / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)

    from dynamic_surgical_trainer import Config as DynamicConfig, run_dynamic_training
    from simple_trainer import Config as SimpleConfig, run_training
    from simple_trainer_2dgs import Config2DGS, run_training_2dgs

    colmap_dir = _write_mini_colmap_dir(tmp_path / "colmap_scene")

    res_3d = run_training(
        SimpleConfig(
            data_type="colmap",
            data_dir=colmap_dir,
            resolution=1,
            packed=True,
            max_steps=2,
            sh_degree=1,
            log_every=1,
            result_dir=tmp_path / "out_3d",
            save_ply=False,
        )
    )
    assert np.isfinite(res_3d["loss"])
    assert -1.0 <= res_3d["ssim"] <= 1.0

    res_2d = run_training_2dgs(
        Config2DGS(
            data_dir=colmap_dir,
            resolution=1,
            max_steps=2,
            sh_degree=1,
            log_every=1,
            result_dir=tmp_path / "out_2d",
            save_ply=False,
        )
    )
    assert np.isfinite(res_2d["loss"])
    assert -1.0 <= res_2d["ssim"] <= 1.0

    res_4d = run_dynamic_training(
        DynamicConfig(
            coarse_steps=2,
            fine_steps=2,
            log_every=2,
            width=32,
            height=32,
            init_max_points=64,
        )
    )
    assert np.isfinite(res_4d["loss"])


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_backend_respects_float64_dtype(monkeypatch):
    if not cute_available():
        pytest.skip("CUDA/CUTLASS unavailable")
    monkeypatch.setenv("SPLATAX_BACKEND", "cute")
    from splatax._src.backend import use_cute

    assert use_cute(jnp.float32) is True
    assert use_cute(jnp.float64) is False
    assert use_cute(jnp.float16) is False
    # Make sure os import is used / env restored cleanly by monkeypatch
    assert os.environ["SPLATAX_BACKEND"] == "cute"
