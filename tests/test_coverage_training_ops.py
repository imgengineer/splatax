# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests covering back-end selection, strategy, training, and Pallas extras."""

from __future__ import annotations

import builtins
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from splatax._src import backend
from splatax.cameras import Cameras
from splatax.data import ColmapCamera, Frame
from splatax.densify import DefaultStrategy
from splatax.nn import _image_modules as tmods
from splatax.optim import SelectiveAdam
from splatax.rendering._common import Rendered
from splatax.train import (
    TrainConfig,
    Trainer,
    _checkpoint as checkpoint,
    _trainer as tr_mod,
    create_splats_from_points,
)
from splatax.train._loss import LossConfig
from splatax.train._step import build_compiled_train_step
from splatax.train._step_types import StepInputs, StepSpec, StepState, TrainBatch


def _has_cuda_sm90() -> bool:
    if jax.default_backend() != "gpu":
        return False
    devs = jax.devices("gpu")
    cc = getattr(devs[0], "compute_capability", "0.0") if devs else "0.0"
    parts = tuple(int(p) for p in str(cc).split(".")[:2])
    return parts >= (9, 0)


# ---------------------------------------------------------------------------
# splatax._src.backend
# ---------------------------------------------------------------------------


def test_backend_detection_and_selection(monkeypatch):
    orig_import = builtins.__import__
    try:
        monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

        def block_cutlass(name, *a, **kw):
            if name.startswith("cutlass"):
                raise ImportError("no cutlass")
            return orig_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", block_cutlass)
        backend.cute_available.cache_clear()
        assert backend.cute_available() is False

        fake_cutlass = types.ModuleType("cutlass")
        fake_cutlass_jax = types.ModuleType("cutlass.jax")
        monkeypatch.setattr(builtins, "__import__", orig_import)
        monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
        monkeypatch.setitem(sys.modules, "cutlass.jax", fake_cutlass_jax)
        backend.cute_available.cache_clear()
        assert backend.cute_available() is True

        def block_mosaic(name, *a, **kw):
            if "mosaic" in name or name == "jax.pallas":
                raise ImportError("no mosaic")
            return orig_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", block_mosaic)
        backend.pallas_available.cache_clear()
        assert backend.pallas_available() is False

        monkeypatch.setattr(builtins, "__import__", orig_import)
        fake_pl = types.ModuleType("jax.pallas")
        fake_pl.mosaic_gpu = types.ModuleType("jax.pallas.mosaic_gpu")
        monkeypatch.setitem(sys.modules, "jax.pallas", fake_pl)
        monkeypatch.setitem(sys.modules, "jax.pallas.mosaic_gpu", fake_pl.mosaic_gpu)
        monkeypatch.setattr(
            jax, "devices", lambda kind=None: [SimpleNamespace(compute_capability="8.6")]
        )
        backend.pallas_available.cache_clear()
        assert backend.pallas_available() is False
        backend.cute_available.cache_clear()
        assert backend.cute_available() is True

        monkeypatch.setattr(  # Turing, for example the T4: older than CuTe supports
            jax, "devices", lambda kind=None: [SimpleNamespace(compute_capability="7.5")]
        )
        backend.cute_available.cache_clear()
        assert backend.cute_available() is False

        monkeypatch.setattr(
            jax, "devices", lambda kind=None: (_ for _ in ()).throw(RuntimeError("x"))
        )
        backend.pallas_available.cache_clear()
        assert backend.pallas_available() is True

        monkeypatch.setattr(backend, "pallas_available", lambda: False)
        monkeypatch.setattr(backend, "cute_available", lambda: False)
        monkeypatch.setenv("SPLATAX_BACKEND", "pallas")
        with pytest.raises(RuntimeError, match="Pallas GPU is unavailable"):
            backend.use_pallas()
        monkeypatch.setenv("SPLATAX_BACKEND", "cute")
        with pytest.raises(RuntimeError, match="CUTLASS is unavailable"):
            backend.use_cute()
        monkeypatch.setenv("SPLATAX_BACKEND", "invalid_backend")
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            backend.use_pallas()
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            backend.use_cute()
        monkeypatch.setenv("SPLATAX_BACKEND", "jax")
        assert backend.use_pallas() is False and backend.use_cute() is False
        with pytest.raises(NotImplementedError, match="deterministic=True"):
            backend.require_deterministic_fallback("test_op")
    finally:
        monkeypatch.undo()
        backend.cute_available.cache_clear()
        backend.pallas_available.cache_clear()


# ---------------------------------------------------------------------------
# splatax.strategy.default
# ---------------------------------------------------------------------------


def test_default_strategy_extract_update_grow_prune_and_reset():
    strat = DefaultStrategy(
        absgrad=True,
        refine_scale2d_stop_iter=1000,
        grow_grad2d=0.0002,
        grow_scale3d=0.05,
        grow_scale2d=0.2,
        prune_opa=0.1,
        prune_scale3d=0.5,
        prune_scale2d=0.8,
        reset_every=100,
    )
    params = {
        "means": jnp.zeros((3, 3), dtype=jnp.float32),
        "scales": jnp.log(jnp.array([[0.01, 0.01, 0.01], [0.2, 0.2, 0.2], [0.9, 0.9, 0.9]])),
        "quats": jnp.tile(jnp.array([[1.0, 0.0, 0.0, 0.0]]), (3, 1)),
        "opacities": jnp.array([2.0, 2.0, -5.0], dtype=jnp.float32),
    }
    opts = {k: SelectiveAdam([params[k]], lr=1e-3) for k in params}
    state = strat.initialize_state(scene_scale=1.0)

    with pytest.raises(KeyError):
        strat.step_pre_backward(params, opts, state, 0, {})
    retained = {"flag": False}
    shim = SimpleNamespace(
        retain_grad=lambda: retained.__setitem__("flag", True),
        absgrad=np.ones((1, 3, 2), dtype=np.float32) * 0.01,
        grad=np.ones((1, 3, 2), dtype=np.float32) * 0.02,
    )
    strat.step_pre_backward(params, opts, state, 0, {"means2d": shim})
    assert retained["flag"] is True
    assert strat._extract_grads({"means2d": shim}).shape == (1, 3, 2)
    assert strat._extract_grads({"means2d_absgrad": shim.absgrad}).shape == (1, 3, 2)
    shim_grad_only = SimpleNamespace(grad=shim.grad)
    assert strat._extract_grads({"means2d": shim_grad_only}).shape == (1, 3, 2)
    with pytest.raises(KeyError, match="Missing 2D gradient"):
        strat._extract_grads({})
    with pytest.raises(KeyError, match="Missing required key"):
        strat._update_state(params, state, {"width": 16})

    # Packed update with 4D grads + batch_ids + radii tracking, and with 2D grads.
    strat._update_state(
        params,
        state,
        {
            "width": 16,
            "height": 16,
            "n_cameras": 1,
            "radii": jnp.array([[4, 4], [10, 10]], dtype=jnp.float32),
            "gaussian_ids": jnp.array([0, 1], dtype=jnp.int32),
            "camera_ids": jnp.array([0, 0], dtype=jnp.int32),
            "batch_ids": jnp.array([0, 0], dtype=jnp.int32),
            "means2d_grad": jnp.ones((1, 1, 3, 2), dtype=jnp.float32) * 0.05,
        },
        packed=True,
    )
    strat._update_state(
        params,
        state,
        {
            "width": 16,
            "height": 16,
            "n_cameras": 1,
            "radii": jnp.array([[4, 4]], dtype=jnp.float32),
            "gaussian_ids": jnp.array([0], dtype=jnp.int32),
            "means2d_grad": jnp.ones((1, 2), dtype=jnp.float32) * 0.05,
        },
        packed=True,
    )
    # Dense update with refine_scale2d_stop_iter > 0.
    strat._update_state(
        params,
        state,
        {
            "width": 16,
            "height": 16,
            "n_cameras": 1,
            "radii": jnp.array([[[2, 2], [6, 6], [15, 15]]], dtype=jnp.float32),
            "means2d_grad": jnp.ones((1, 3, 2), dtype=jnp.float32) * 0.05,
        },
        packed=False,
    )
    n_dupli, n_split = strat._grow_gs(params, opts, state, step=10)
    assert n_dupli >= 1 and n_split >= 1
    n_pruned = strat._prune_gs(params, opts, state, step=200)
    assert n_pruned >= 1
    assert strat._refine_and_reset_fused(
        params, opts, state, step=200, should_refine=False, should_reset=True
    ) == (0, 0, 0)


# ---------------------------------------------------------------------------
# splatax.training modules, checkpoint, _step fused tail, and trainer helpers/CLI
# ---------------------------------------------------------------------------


def test_training_modules_checkpoint_step_and_trainer_cli(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="positive"):
        tmods.CameraOptModule(0)
    cam_opt = tmods.CameraOptModule(2)
    cam_opt.random_init(0.05, jax.random.key(0))
    c2w = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (1, 4, 4))
    assert cam_opt(c2w, jnp.array([0])).shape == (1, 4, 4)
    assert float(cam_opt.reg_loss()) > 0.0
    cam_opt.zero_init()
    assert float(cam_opt.reg_loss()) == 0.0

    with pytest.raises(ValueError, match="positive"):
        tmods.BilateralGrid(0)
    with pytest.raises(ValueError, match="positive"):
        tmods.PPISP(0, 1)
    ppisp = tmods.PPISP(1, 2)
    rgb = jnp.full((1, 4, 4, 3), 0.5, dtype=jnp.float32)
    assert ppisp(rgb, jnp.array([0]), jnp.array([0])).shape == (1, 4, 4, 3)
    assert float(ppisp.regularization_loss()) == 0.0

    @dataclass
    class _DC:
        p: Path
        i: np.int32
        f: np.float32
        other: object

    enc = checkpoint._to_jsonable(_DC(tmp_path, np.int32(3), np.float32(1.5), object()))
    assert enc["p"] == str(tmp_path) and enc["i"] == 3 and isinstance(enc["other"], str)
    ck = tmp_path / "ckpt"
    ck.mkdir()
    with pytest.raises(FileExistsError):
        checkpoint.save_checkpoint(ck, splats={"means": jnp.zeros((1, 3))}, overwrite=False)

    # _BucketSyncDict & _xla_deterministic_ops_enabled.
    counts = {"r": 0, "w": 0}
    bd = tr_mod._BucketSyncDict(
        {"a": 1, "b": 2},
        on_read=lambda: counts.__setitem__("r", counts["r"] + 1),
        on_write=lambda: counts.__setitem__("w", counts["w"] + 1),
    )
    _ = list(bd.items()), list(bd.values()), bd.copy()
    bd["c"] = 3
    bd.update({"d": 4})
    assert bd.setdefault("e", 5) == 5
    assert bd.pop("e") == 5
    bd.popitem()
    bd.clear()
    assert counts["r"] >= 3 and counts["w"] >= 5

    monkeypatch.setenv("XLA_FLAGS", "--foo=bar --xla_gpu_deterministic_ops=true")
    assert tr_mod._xla_deterministic_ops_enabled() is True
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops=0")
    assert tr_mod._xla_deterministic_ops_enabled() is False

    # Exercise build_compiled_train_step fused-tail + dynamic_sh_degree + dynamic_2d_weights wiring.
    fake_sa = types.ModuleType("splatax._src.pallas.selective_adam")
    fake_sa.prep_scales_opacities_pallas = lambda sc, op: (jnp.exp(sc), jax.nn.sigmoid(op))

    def fake_tail(p_tup, g_tup, m_tup, v_tup, *, grad2d, count, radii_stat, **kw):
        del g_tup, kw
        return p_tup, m_tup, v_tup, grad2d, count, radii_stat

    fake_sa.selective_adam_trainer_tail_pallas = fake_tail
    fake_sa.selective_adam_fused6_pallas = lambda p, g, m, v, vis, lr, b1, b2, eps: (p, m, v)
    for module in ("selective_adam", "_adam_tail"):
        monkeypatch.setitem(sys.modules, f"splatax._src.pallas.{module}", fake_sa)

    def fake_render_2d(splats, cameras, config, **kw):
        del cameras, config, kw
        s = sum(
            jnp.sum(x)
            for x in (splats.means, splats.quats, splats.scales, splats.opacities, splats.sh0)
        )
        normals = jnp.zeros((1, 16, 16, 3), dtype=jnp.float32)
        return Rendered(
            image=jnp.full((1, 16, 16, 4), 0.5, dtype=jnp.float32) + s * 1e-4,
            alpha=jnp.ones((1, 16, 16, 1), dtype=jnp.float32),
            radii=jnp.ones((1, 2, 2), dtype=jnp.int32),
            required=jnp.int32(1),
            overflow=jnp.bool_(False),
            normals=normals,
            depth_normals=normals,
            distortion=jnp.zeros((1, 16, 16, 1), dtype=jnp.float32),
            sh_colors=jnp.zeros((1, 2, 3), dtype=jnp.float32),
        )

    monkeypatch.setattr("splatax.train._step.render_2d", fake_render_2d)
    opt_hp = tuple(
        (k, 0.9, 0.999, 1e-15) for k in ("means", "scales", "quats", "opacities", "sh0", "shN")
    )
    step_fn = build_compiled_train_step(
        spec=StepSpec(
            cap=2,
            cameras=1,
            height=16,
            width=16,
            sh_degree=1,
            use_2d_geometry=True,
            dynamic_sh_degree=True,
            update_default_stats=True,
            need_radii_stat=True,
            is_bucketed=True,
            opt_hparams=opt_hp,
        ),
        cfg=TrainConfig(mode="2dgs", sh_degree=1),
        loss_cfg=LossConfig(ssim_lambda=0.2, opacity_reg=0.01, scale_reg=0.01),
        fused6_backend="pallas",
    )
    params = {
        "means": jnp.zeros((2, 3), dtype=jnp.float32),
        "scales": jnp.full((2, 3), -2.0, dtype=jnp.float32),
        "quats": jnp.tile(jnp.array([[1.0, 0.0, 0.0, 0.0]]), (2, 1)),
        "opacities": jnp.zeros((2,), dtype=jnp.float32),
        "sh0": jnp.zeros((2, 1, 3), dtype=jnp.float32),
        "shN": jnp.zeros((2, 3, 3), dtype=jnp.float32),
    }
    zeros = jax.tree.map(jnp.zeros_like, params)
    lrs = {k: jnp.float32(1e-3) for k in params}
    out = step_fn(
        StepState(
            jax.tree.map(jnp.copy, params),
            jax.tree.map(jnp.copy, zeros),
            jax.tree.map(jnp.copy, zeros),
            *(jnp.zeros(2) for _ in range(3)),
        ),
        TrainBatch(
            Cameras(jnp.eye(4)[None], jnp.eye(3)[None], 16, 16), jnp.full((1, 16, 16, 3), 0.5)
        ),
        StepInputs(
            lrs=lrs,
            n_active=jnp.int32(2),
            geometry_weights=(jnp.float32(0.05), jnp.float32(0.01)),
            sh_degree=jnp.int32(0),
        ),
    )
    assert out.loss.shape == ()

    # train() loop forwarding (view_ids, distortion, export, and iterator close on error) + main() CLI.
    img_p = tmp_path / "0.png"
    Image.fromarray(np.full((8, 8, 3), 127, dtype=np.uint8)).save(img_p)
    cam = ColmapCamera(
        np.eye(4, dtype=np.float32),
        10.0,
        10.0,
        4.0,
        4.0,
        8,
        8,
        camera_model="fisheye",
        radial_coeffs=np.zeros((4,), dtype=np.float32),
        tangential_coeffs=np.zeros((2,), dtype=np.float32),
    )
    frame = Frame(image_path=img_p, camera=cam, image_id=0)
    pts = jnp.array([[0, 0, 2], [1, 0, 2], [0, 1, 2], [0, 0, 3]], dtype=jnp.float32)
    cols = jnp.full((4, 3), 0.5, dtype=jnp.float32)
    seen_kw = []
    exported = []
    monkeypatch.setattr(
        Trainer,
        "train_step",
        lambda self, step, vm, K, tgt, **kw: (
            seen_kw.append(kw),
            {"loss": 0.1, "num_gaussians": 4},
        )[1],
    )
    monkeypatch.setattr(Trainer, "export", lambda self, path: exported.append(Path(path)))
    tr_mod.train(
        [frame],
        pts,
        cols,
        TrainConfig(max_steps=1, mode="3dgut", pose_opt=True, num_workers=0, cache_images=True),
        output_ply=tmp_path / "out.ply",
    )
    assert seen_kw and seen_kw[0]["camera_model"] == "fisheye" and "image_ids" in seen_kw[0]
    assert exported == [tmp_path / "out.ply"]

    monkeypatch.setattr(
        Trainer,
        "train_step",
        lambda self, *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        tr_mod.train([frame], pts, cols, TrainConfig(max_steps=1, num_workers=0, cache_images=True))

    calls = []
    monkeypatch.setattr(tr_mod, "load_colmap_images", lambda *a, **kw: [frame])
    monkeypatch.setattr(tr_mod, "load_colmap_points", lambda *a, **kw: (pts, cols))
    monkeypatch.setattr(tr_mod, "train", lambda *a, **kw: calls.append(kw))
    tr_mod.main([str(tmp_path), "--steps", "1", "--output", str(tmp_path / "a.ply")])
    fake_parser = SimpleNamespace(points=np.asarray(pts), points_rgb=np.full((4, 3), 128, np.uint8))
    monkeypatch.setattr(tr_mod, "ColmapParser", lambda *a, **kw: fake_parser)
    monkeypatch.setattr(
        tr_mod,
        "ColmapDataset",
        lambda *a, **kw: SimpleNamespace(to_frames=lambda: [frame]),
    )
    tr_mod.main(
        [
            str(tmp_path),
            "--factor",
            "2",
            "--test-every",
            "2",
            "--checkpoint-dir",
            str(tmp_path / "ck"),
            "--steps",
            "2",
        ]
    )
    assert len(calls) == 2 and calls[1]["save_steps"][-1] == 2 and calls[1]["eval_steps"] == (2,)


def test_trainer_bucket_and_post_modes(tmp_path):
    """Cover bucket refine_stop transition, evaluate guards, and eager post ops."""
    img_p = tmp_path / "0.png"
    Image.fromarray(np.full((8, 8, 3), 127, dtype=np.uint8)).save(img_p)
    pts = jnp.array([[0, 0, 2], [1, 0, 2], [0, 1, 2], [0, 0, 3]], dtype=jnp.float32)
    cols = jnp.full((4, 3), 0.5, dtype=jnp.float32)
    tr_b = Trainer(
        create_splats_from_points(pts, cols, sh_degree=0),
        TrainConfig(max_steps=4, sh_degree=0, use_bucketing=True, bucket_min_size=4),
    )
    vm1 = jnp.eye(4, dtype=jnp.float32)[None]
    K1 = jnp.array([[[20.0, 0.0, 4.0], [0.0, 20.0, 4.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt1 = jnp.full((1, 8, 8, 3), 0.5, dtype=jnp.float32)
    with pytest.raises(ValueError, match="val_frames must be non-empty"):
        tr_b.evaluate([])
    tr_b.strategy.refine_stop_iter = 2
    tr_b.strategy.refine_scale2d_stop_iter = 2
    tr_b.train_step(1, vm1, K1, tgt1)
    tr_b.train_step(2, vm1, K1, tgt1)  # triggers bucket_stop_stats_hit flush
    tr_b.evaluate(
        [
            Frame(
                image_path=img_p,
                camera=ColmapCamera(np.eye(4, dtype=np.float32), 20.0, 20.0, 4.0, 4.0, 8, 8),
            )
        ],
        lpips_fn=lambda a, b: jnp.float32(0.0),
    )

    for post_mode in ("bilateral_grid", "ppisp"):
        tr_post = Trainer(
            create_splats_from_points(pts, cols, sh_degree=0),
            TrainConfig(
                sh_degree=0,
                use_jit=False,
                post_processing=post_mode,  # type: ignore[arg-type]
                tile_size=8,
            ),
            num_views=1,
            num_cameras=1,
        )
        tr_post.train_step(0, vm1, K1, tgt1, image_ids=jnp.array([0]), camera_ids=jnp.array([0]))


# ---------------------------------------------------------------------------
# Lightweight GPU tests for Pallas silhouette conics, dynamic SH & cache reuse
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda_sm90(), reason="Requires sm_90+ CUDA GPU for Pallas Mosaic GPU")
def test_pallas_3dgut_pinhole_conics_and_dynamic_sh_cache(monkeypatch):
    from splatax._src.pallas._conics import (
        conics_from_2dgs_pallas,
        conics_from_3dgut_pinhole_pallas,
    )
    from splatax._src.pallas.sh import spherical_harmonics_pallas

    monkeypatch.setenv("SPLATAX_BACKEND", "pallas")

    # Empty fast paths.
    em0, ec0 = conics_from_2dgs_pallas(
        jnp.zeros((1, 0, 2)),
        jnp.zeros((1, 0, 2), jnp.int32),
        jnp.zeros((1, 0, 3, 3)),
        jnp.zeros((1, 0)),
    )
    assert em0.shape == (1, 0, 2) and ec0.shape == (1, 0, 3)
    um0, uc0 = conics_from_3dgut_pinhole_pallas(
        jnp.zeros((0, 3)),
        jnp.zeros((0, 4)),
        jnp.zeros((0, 3)),
        jnp.eye(4)[None],
        jnp.eye(3)[None],
        jnp.zeros((1, 0, 2)),
        jnp.zeros((1, 0, 2), jnp.int32),
        jnp.zeros((1, 0)),
    )
    assert um0.shape == (1, 0, 2) and uc0.shape == (1, 0, 3)

    # Batched (B=2, C=2, N=4) exercising std, near-z=0, opa>1, zero-quat, and skewed K fallbacks.
    means = jnp.broadcast_to(
        jnp.array(
            [[0.0, 0.0, 3.0], [0.0, 0.0, 0.05], [0.1, -0.1, 2.5], [0.0, 0.0, 2.0]], jnp.float32
        ),
        (2, 4, 3),
    )
    quats = jnp.broadcast_to(
        jnp.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            jnp.float32,
        ),
        (2, 4, 4),
    )
    scales = jnp.full((2, 4, 3), 0.1, dtype=jnp.float32)
    vm = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (2, 2, 4, 4))
    K_std = jnp.array([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], jnp.float32)
    K_skew = jnp.array([[40.0, 2.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], jnp.float32)
    Ks = jnp.broadcast_to(jnp.stack([K_std, K_skew], axis=0), (2, 2, 3, 3))
    m2d = jnp.full((2, 2, 4, 2), 16.0, dtype=jnp.float32)
    rad = jnp.full((2, 2, 4, 2), 8, dtype=jnp.int32).at[0, 0, 3].set(0)
    opa = jnp.broadcast_to(jnp.array([0.8, 0.8, 1.4, 0.8], jnp.float32), (2, 2, 4))
    um, uc = conics_from_3dgut_pinhole_pallas(means, quats, scales, vm, Ks, m2d, rad, opa)
    assert um.shape == (2, 2, 4, 2) and uc.shape == (2, 2, 4, 3)

    # active_degree validation requires defer_bwd=True.
    with pytest.raises(ValueError, match="defer_bwd=True"):
        spherical_harmonics_pallas(
            1,
            means[0],
            vm[0, :1],
            (jnp.zeros((4, 1, 3)), jnp.zeros((4, 3, 3))),
            radii_mask=rad[0, :1],
            active_degree=jnp.int32(0),
            defer_bwd=False,
        )

    # Progressive SH warmup shares 1 compiled JIT step; 2DGS dynamic_2d_weights shares 1 step.
    pts = jnp.array([[0, 0, 2], [0.2, 0, 2], [0, 0.2, 2], [0.1, 0.1, 2.5]], dtype=jnp.float32)
    cols = jnp.full((4, 3), 0.5, dtype=jnp.float32)
    tgt = jnp.full((1, 16, 16, 3), 0.5, dtype=jnp.float32)
    tr = Trainer(
        create_splats_from_points(pts, cols, sh_degree=2),
        TrainConfig(sh_degree=2, sh_degree_interval=1, use_bucketing=False),
    )
    for st in (0, 1, 2):
        tr.train_step(st, vm[0, :1], K_std[None], tgt)
    assert len(tr._jit_step_cache) == 1

    tr2d = Trainer(
        create_splats_from_points(pts, cols, sh_degree=1),
        TrainConfig(
            mode="2dgs",
            sh_degree=1,
            sh_degree_interval=1,
            normal_loss_weight=0.05,
            normal_start_iter=1,
            dist_loss_weight=0.01,
            dist_start_iter=2,
            use_bucketing=False,
        ),
    )
    tr2d.train_step(2, vm[0, :1], K_std[None], tgt)
    tr2d.train_step(3, vm[0, :1], K_std[None], tgt)
    assert len(tr2d._jit_step_cache) == 1
