# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests covering core utilities, CLI helpers, metrics, losses, pose math, and distributed."""

from __future__ import annotations

import builtins
import os
import pickle
import subprocess
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from splatax import Cameras, Gaussians, RenderConfig, ops, profile, render, viewer
from splatax.data import (
    ColmapCamera,
    EndoNeRFDataset,
    EndoNeRFParser,
    knn_scale_init,
    multi_frame_depth_unprojection,
)
from splatax.densify import compute_relocation
from splatax.losses import (
    FusedGaussianLosses,
    LinearLambdaScheduler,
    _masks as regularizers,
    bce_clipped,
    bilateral_grid_drift_loss,
    binocular_disparity_l1,
    cross_entropy_loss,
    depth_inverse_mse,
    gaussian_scale_reg,
    huber_loss,
    log_l1,
    masked_l1,
    masked_ssim,
    normal_cosine_loss,
    pearson_depth_loss,
    reduce_mean,
    reduce_quantile,
    reduce_sum,
    relu_sum,
    smooth_l1_loss,
    total_variation_temporal,
    weights_reg,
)
from splatax.losses._losses import _apply_loss_fn, _masked_lidar_loss
from splatax.metrics import _metrics as metrics
from splatax.nn import _hexplane as hexplane
from splatax.train import TwoStageScheduler, enable_compilation_cache


def _tiny_gaussians(sh_degree: int = 0) -> Gaussians:
    return Gaussians(
        means=jnp.array([[0.0, 0.0, 2.0], [0.2, -0.1, 2.5], [-0.2, 0.2, 3.0], [0.1, 0.1, 2.2]]),
        quats=jnp.tile(jnp.array([[1.0, 0.0, 0.0, 0.0]]), (4, 1)),
        log_scales=jnp.full((4, 3), -2.0),
        logit_opacities=jnp.full((4,), 1.0),
        sh0=jnp.zeros((4, 1, 3)),
        shN=jnp.zeros((4, (sh_degree + 1) ** 2 - 1, 3)),
    )


def _tiny_cam(w: int = 16, h: int = 16) -> ColmapCamera:
    return ColmapCamera(
        world_to_camera=np.eye(4, dtype=np.float32),
        fx=20.0,
        fy=20.0,
        cx=w / 2.0,
        cy=h / 2.0,
        width=w,
        height=h,
    )


# ---------------------------------------------------------------------------
# splatax.viewer
# ---------------------------------------------------------------------------


def test_viewer_camera_initial_renderer_server_and_main(tmp_path, monkeypatch, capsys):
    cam = viewer.view_camera([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -2.0], 1.0, 16 / 9, 16, 16)
    assert cam.width == 16 and cam.height == 16

    gaussians = _tiny_gaussians()
    pos, look, up, fov = viewer.initial_view(gaussians)
    assert pos.shape == (3,) and look.shape == (3,) and up[1] == -1.0 and fov > 0

    monkeypatch.setattr(viewer, "load_colmap_images", lambda *a, **kw: [])
    with pytest.raises(ValueError, match="no registered cameras"):
        viewer.initial_view(gaussians, scene=tmp_path)

    fake_frame = SimpleNamespace(image_path=tmp_path / "a.png", camera=cam)
    monkeypatch.setattr(viewer, "load_colmap_images", lambda *a, **kw: [fake_frame])
    cpos, clook, cup, cfov = viewer.initial_view(gaussians, scene=tmp_path)
    assert cpos.shape == (3,) and clook.shape == (3,) and cup.shape == (3,) and cfov > 0

    renderer = viewer.SplatViewRenderer(gaussians)
    for mode in viewer.VIEW_MODES:
        img = renderer.render(cam, mode=mode)
        assert img.shape == (16, 16, 3) and img.dtype == np.uint8

    # Lightweight fake viser server/client to drive Viewer lifecycle.
    class FakeHandle:
        def __init__(self, value=None):
            self.value = value
            self.content = ""
            self.cbs = []

        def on_update(self, cb):
            self.cbs.append(cb)
            return cb

        def on_click(self, cb):
            self.cbs.append(cb)
            return cb

    class FakeClient:
        def __init__(self, cid: int):
            self.client_id = cid
            self.images = []
            self.flushed = 0
            self.reset_handle = None
            self.status_handle = None
            self.camera = SimpleNamespace(
                wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                position=np.array([0.0, 0.0, -2.0], dtype=np.float32),
                look_at=np.zeros(3, dtype=np.float32),
                up_direction=np.array([0.0, -1.0, 0.0], dtype=np.float32),
                fov=1.0,
                aspect=1.0,
                on_update=lambda cb: cb,
            )
            self.scene = SimpleNamespace(
                set_background_image=lambda img, **kw: self.images.append((img, kw))
            )
            self.gui = SimpleNamespace(
                add_dropdown=lambda label, options, initial_value: FakeHandle(initial_value),
                add_button=self._add_btn,
                add_markdown=self._add_md,
            )

        def _add_btn(self, label):
            del label
            self.reset_handle = FakeHandle()
            return self.reset_handle

        def _add_md(self, text):
            self.status_handle = FakeHandle(text)
            return self.status_handle

        def atomic(self):
            return nullcontext()

        def flush(self):
            self.flushed += 1
            v_ref[0].stop()

    class FakeServer:
        def __init__(self):
            self.scene = SimpleNamespace(
                world_axes=SimpleNamespace(visible=True),
                set_up_direction=lambda up: None,
            )
            self.initial_camera = SimpleNamespace()
            self.gui = SimpleNamespace(add_markdown=lambda text: None)
            self.connect_cb = None
            self.disconnect_cb = None
            self.clients: dict[int, FakeClient] = {}
            self.stopped = False

        def on_client_connect(self, cb):
            self.connect_cb = cb
            return cb

        def on_client_disconnect(self, cb):
            self.disconnect_cb = cb
            return cb

        def get_clients(self):
            return self.clients

        def get_port(self):
            return 8123

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(renderer, "render", lambda c, mode="RGB": np.zeros((4, 4, 3), np.uint8))
    srv = FakeServer()
    v = viewer.Viewer(srv, renderer, (pos, look, up, fov), "640x360")
    v_ref = [v]
    c1, c2 = FakeClient(1), FakeClient(2)
    srv.clients = {1: c1}
    srv.connect_cb(c2)  # disconnected before render loop reads pending -> skipped
    srv.connect_cb(c1)
    c1.reset_handle.cbs[0](None)
    v.run()
    assert c1.flushed == 1 and "Render + readback" in c1.status_handle.content and srv.stopped
    srv.disconnect_cb(c1)
    assert 1 not in v.pending

    # A view that cannot be rendered is reported to its client, and the other clients go on.
    images = iter([None, np.zeros((4, 4, 3), np.uint8)])

    def fail_first(c, mode="RGB"):
        image = next(images)
        if image is None:
            raise RuntimeError("out of memory")
        return image

    monkeypatch.setattr(renderer, "render", fail_first)
    v_ref[0] = v = viewer.Viewer(srv, renderer, (pos, look, up, fov), "640x360")
    c1, c2 = FakeClient(1), FakeClient(2)
    srv.clients = {1: c1, 2: c2}
    srv.connect_cb(c1)
    srv.connect_cb(c2)
    v.run()
    assert "out of memory" in c1.status_handle.content and not c1.images
    assert len(c2.images) == 1

    # CLI main() with stubbed loader and server raising KeyboardInterrupt in Viewer.run().
    monkeypatch.setattr(viewer, "load_ply", lambda p: gaussians)
    monkeypatch.setattr(viewer.viser, "ViserServer", lambda **kw: FakeServer())
    monkeypatch.setattr(viewer.Viewer, "run", lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
    viewer.main([str(tmp_path / "model.ply"), "--resolution", "640x360"])
    assert "http://127.0.0.1:8123" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# splatax.profile
# ---------------------------------------------------------------------------


def test_profile_timers_and_captures(tmp_path, monkeypatch, capsys):
    # timeit disabled & enabled (context manager + decorator).
    profile.profiler.clear()
    monkeypatch.setenv("TIMEIT", "0")
    with profile.timeit("off"):
        pass

    @profile.timeit("off_fn")
    def _id(x):
        return x

    assert _id(jnp.float32(1.0)) == 1.0
    assert "off" not in profile.profiler and "off_fn" not in profile.profiler

    monkeypatch.setenv("TIMEIT", "1")
    with profile.timeit("on"):
        _ = jnp.ones((2,)) + 1.0

    @profile.timeit("on_fn")
    def _inc(x):
        return x + 1.0

    _inc(jnp.ones((2,)))
    assert profile.profiler["on"] >= 0.0 and profile.profiler["on_fn"] >= 0.0

    # _parse_capture_spec variants and error path.
    monkeypatch.setenv("SPLATAX_CAPTURE_DIR", str(tmp_path))
    abs_p = tmp_path / "abs.pkl"
    parsed = profile._parse_capture_spec(f" , rel:2, mid:1:3, {abs_p}:0:4:2")
    assert parsed[0] == (tmp_path / "rel.pkl", range(0, 2, 1))
    assert parsed[1] == (tmp_path / "mid.pkl", range(1, 3, 1))
    assert parsed[2] == (abs_p, range(0, 4, 2))
    with pytest.raises(ValueError, match="Invalid capture spec"):
        profile._parse_capture_spec("bad_only")

    # capture_inputs disabled and enabled.
    monkeypatch.delenv("TEST_CAP_ENV", raising=False)

    def raw_fn(a, b=2):
        return a + b

    assert profile.capture_inputs(envvar="TEST_CAP_ENV")(raw_fn) is raw_fn
    monkeypatch.setenv("TEST_CAP_ENV", "cap:0:1")
    wrapped = profile.capture_inputs(envvar="TEST_CAP_ENV")(raw_fn)
    assert int(wrapped(jnp.int32(3))) == 5
    assert int(wrapped(jnp.int32(4))) == 6
    dumps = list(tmp_path.glob("cap_p*.pkl"))
    assert len(dumps) == 1

    # CLI main(): describe.
    in_file = tmp_path / "replay.pkl"
    gaussians = jax.tree.map(np.asarray, _tiny_gaussians())
    with in_file.open("wb") as f:
        pickle.dump({"gaussians": gaussians, "config": RenderConfig(method="2dgs")}, f)
    profile.main(["--input", str(in_file), "--describe"])
    out = capsys.readouterr().out
    assert "['gaussians'].means: (4, 3) float32" in out and "RenderConfig(method='2dgs'" in out


@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
def test_profile_captures_and_replays_a_render(method, tmp_path, monkeypatch, capsys):
    """Calls with default arguments, alone and inside jax.grad. Inside jit there is nothing to save."""
    monkeypatch.setenv("TEST_CAP_ENV", f"{tmp_path / 'cap'}:2")
    captured = profile.capture_inputs(envvar="TEST_CAP_ENV")(render)
    gaussians, cameras = _tiny_gaussians(sh_degree=1), _tiny_cam().to_cameras()
    config = RenderConfig(method=method)

    def loss(gaussians):
        return jnp.sum(captured(gaussians, cameras, config).rgb)

    with pytest.warns(UserWarning, match=r"inside jax\.jit"):
        jax.jit(loss)(gaussians)
    assert not list(tmp_path.iterdir())
    captured(gaussians, cameras, config)
    jax.grad(loss)(gaussians)
    captures = sorted(tmp_path.glob("cap_p*.pkl"))
    assert len(captures) == 2
    for path in captures:
        with path.open("rb") as f:
            inputs = pickle.load(f)
        assert inputs["config"] == config and inputs["background"] is None
        assert (inputs["cameras"].width, inputs["cameras"].height) == (16, 16)
        jax.tree.map(np.testing.assert_array_equal, inputs["gaussians"], gaussians)

    for option in ("--grad", "--no-grad"):
        profile.main(["--input", str(captures[0]), "--warmup", "1", "--iterations", "1", option])
        assert f"grad={option == '--grad'}" in capsys.readouterr().out


def test_profile_capture_variables(tmp_path):
    """The two environment variables are read when splatax is imported."""
    code = """
import jax.numpy as jnp
import splatax
gaussians = splatax.ActivatedGaussians(
    jnp.array([[0.0, 0.0, 2.0]]), jnp.array([[1.0, 0.0, 0.0, 0.0]]), jnp.full((1, 3), 0.1), jnp.ones(1)
)
K = jnp.array([[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]])
cameras = splatax.Cameras(jnp.eye(4)[None], K[None], 16, 16)
splatax.render(gaussians, cameras, colors=jnp.ones((1, 3)))
"""
    env = {
        **os.environ,
        "SPLATAX_CAPTURE_DIR": str(tmp_path),
        "SPLATAX_CAPTURE_RENDER": "capture:1",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    assert [p.name.split("_p")[0] for p in tmp_path.iterdir()] == ["capture"]


# ---------------------------------------------------------------------------
# splatax.metrics
# ---------------------------------------------------------------------------


def test_metrics_validation_npz_formats_and_export(tmp_path, monkeypatch):
    img = jnp.ones((16, 16, 3), dtype=jnp.float32) * 0.5
    with pytest.raises(ValueError, match="shapes must match"):
        metrics.psnr(img, img[:8])
    mask = jnp.ones((16, 16, 1), dtype=jnp.float32)
    assert float(metrics.psnr(img, img, mask=mask)) > 90.0

    with pytest.raises(ValueError, match="shapes must match"):
        metrics.ssim(img, img[:8])
    assert float(metrics.ssim(img[None], img[None], window_size=5)) == pytest.approx(1.0, abs=1e-4)
    with pytest.raises(ValueError, match="Expected 3D"):
        metrics.ssim(img[None, None], img[None, None])

    with pytest.raises(ValueError, match="Unknown LPIPS net"):
        metrics.default_lpips_weights_path("bad")  # type: ignore[arg-type]

    missing = tmp_path / "missing.npz"
    with pytest.raises(FileNotFoundError):
        metrics._resolve_weights_path("alex", missing)
    monkeypatch.setenv("SPLATAX_LPIPS_ALEX_WEIGHTS", str(missing))
    with pytest.raises(FileNotFoundError):
        metrics._resolve_weights_path("alex", None)
    monkeypatch.delenv("SPLATAX_LPIPS_ALEX_WEIGHTS")
    monkeypatch.setenv("SPLATAX_LPIPS_WEIGHTS", str(missing))
    with pytest.raises(FileNotFoundError):
        metrics._resolve_weights_path("alex", None)
    real_npz = tmp_path / "dummy.npz"
    np.savez(real_npz, foo=np.array([1.0]))
    monkeypatch.setenv("SPLATAX_LPIPS_WEIGHTS", str(real_npz))
    assert metrics._resolve_weights_path("alex", None) == real_npz
    monkeypatch.delenv("SPLATAX_LPIPS_WEIGHTS")
    with pytest.raises(ValueError, match="Unrecognized LPIPS weights archive"):
        metrics._parse_pretrained_npz(real_npz, "alex")

    # Format 1 (torchvision features.* without explicit arch -> inferred alex vs mismatch vgg).
    f1_alex = tmp_path / "alex_f1.npz"
    d1 = {}
    in_c = 3
    for _, convs in metrics._ALEX_TORCH_STAGES:
        for fi, _, _ in convs:
            d1[f"features.{fi}.weight"] = np.zeros((2, in_c, 1, 1), np.float32)
            d1[f"features.{fi}.bias"] = np.zeros((2,), np.float32)
            in_c = 2
    np.savez(f1_alex, **d1)
    # The backbone without the learned channel weights gave values that are not LPIPS.
    with pytest.raises(ValueError, match="lin0_weight"):
        metrics.LPIPS("alex", weights_path=f1_alex)
    np.savez(f1_alex, **d1, **{f"lin{s}_weight": np.ones((2,), np.float32) for s in range(5)})
    assert len(metrics._parse_pretrained_npz(f1_alex, "alex")) == 5

    # Format 2 (structured multi-conv stages with explicit pool_kernel <= 0, > 0, and default).
    f2 = tmp_path / "alex_f2.npz"
    np.savez(
        f2,
        stage0_conv0_weight=np.zeros((2, 3, 1, 1), np.float32),
        stage0_conv0_bias=np.zeros((2,), np.float32),
        stage0_pool_kernel=np.array(0),
        stage1_conv0_weight=np.zeros((2, 2, 1, 1), np.float32),
        stage1_conv0_bias=np.zeros((2,), np.float32),
        stage1_pool_kernel=np.array(2),
        stage2_conv0_weight=np.zeros((2, 2, 1, 1), np.float32),
        stage2_conv0_bias=np.zeros((2,), np.float32),
        stage3_conv0_weight=np.zeros((2, 2, 1, 1), np.float32),
        stage3_conv0_bias=np.zeros((2,), np.float32),
        **{f"lin{s}_weight": np.ones((2,), np.float32) for s in range(4)},
    )
    st2 = metrics._parse_pretrained_npz(f2, "alex")
    assert len(st2) == 4 and st2[0].pool_kernel is None and st2[1].pool_kernel == 2

    # Format 3 (legacy flat single-conv stages with SAME pad).
    f3 = tmp_path / "alex_f3.npz"
    np.savez(
        f3,
        conv0_weight=np.zeros((2, 3, 3, 3), np.float32),
        conv0_bias=np.zeros((2,), np.float32),
        lin0_weight=np.ones((2,), np.float32),
    )
    st3 = metrics._parse_pretrained_npz(f3, "alex")
    assert len(st3) == 1 and st3[0].convs[0].padding == "SAME"
    lp_f3 = metrics.LPIPS("alex", weights_path=f3)
    assert lp_f3.is_pretrained and lp_f3.backend_name == "pretrained"
    assert float(lp_f3(img[None], img[None])) == pytest.approx(0.0, abs=1e-6)

    # LPIPS input validation errors.
    with pytest.raises(ValueError, match="Unknown LPIPS net"):
        metrics.LPIPS("bad", backend="gabor")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown LPIPS backend"):
        metrics.LPIPS("alex", backend="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shapes must match"):
        lp_f3(img, img[:8])
    with pytest.raises(ValueError, match="Expected 3D"):
        lp_f3(img[None, None], img[None, None])
    with pytest.raises(ValueError, match="3-channel RGB"):
        lp_f3(img[..., :2], img[..., :2])

    # export_torch_lpips_weights error + fake lpips module (both .features and .slice1..5).
    with pytest.raises(ValueError, match="Unknown LPIPS net"):
        metrics.export_torch_lpips_weights("bad")  # type: ignore[arg-type]

    orig_import = builtins.__import__

    def no_lpips(name, *a, **kw):
        if name == "lpips":
            raise ImportError("no lpips")
        return orig_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_lpips)
    with pytest.raises(ImportError, match="export_torch_lpips_weights"):
        metrics.export_torch_lpips_weights("alex")
    monkeypatch.setattr(builtins, "__import__", orig_import)

    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    def make_conv(oc, ic):
        return SimpleNamespace(
            weight=FakeTensor(np.zeros((oc, ic, 1, 1))),
            bias=FakeTensor(np.zeros((oc,))),
        )

    def make_fake_lpips(use_features: bool):
        mod = types.ModuleType("lpips")

        def _ctor(net="alex", verbose=False):
            del verbose
            spec = metrics._ALEX_TORCH_STAGES if net == "alex" else metrics._VGG_TORCH_STAGES
            max_idx = max(fi for _, cs in spec for fi, _, _ in cs)
            layers = [make_conv(2, 3 if i == 0 else 2) for i in range(max_idx + 1)]
            if use_features:
                backbone = SimpleNamespace(features=layers)
            else:
                backbone = SimpleNamespace(
                    slice1=layers[:2],
                    slice2=layers[2:4],
                    slice3=layers[4:7],
                    slice4=layers[7:9],
                    slice5=layers[9:],
                )
            attrs = {"net": backbone}
            for s in range(5):
                attrs[f"lin{s}"] = SimpleNamespace(
                    model=[None, SimpleNamespace(weight=FakeTensor(np.ones((1, 2, 1, 1))))]
                )
            return SimpleNamespace(**attrs)

        mod.LPIPS = _ctor
        return mod

    monkeypatch.setitem(sys.modules, "lpips", make_fake_lpips(True))
    out_feat = metrics.export_torch_lpips_weights("alex", tmp_path / "exp_feat.npz")
    assert out_feat.exists()
    monkeypatch.setitem(sys.modules, "lpips", make_fake_lpips(False))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    out_slice = metrics.export_torch_lpips_weights("alex")
    assert out_slice.exists()


# ---------------------------------------------------------------------------
# splatax.losses & losses_fused & regularizers
# ---------------------------------------------------------------------------


def test_losses_fused_and_regularizers(tmp_path):
    p = jnp.array([0.2, 1.5, -0.5], dtype=jnp.float32)
    t = jnp.array([0.0, 0.0, 0.5], dtype=jnp.float32)
    assert huber_loss(p, t, delta=0.5).shape == (3,)
    np.testing.assert_allclose(smooth_l1_loss(p, t, beta=0.0), jnp.abs(p - t))
    assert smooth_l1_loss(p, t, beta=0.5).shape == (3,)
    logits = jnp.array([[1.0, 2.0], [3.0, 0.0]], dtype=jnp.float32)
    assert cross_entropy_loss(logits, jnp.array([1, 0])).shape == (2,)
    assert cross_entropy_loss(logits, jnp.array([[0.2, 0.8], [0.9, 0.1]])).shape == (2,)
    assert bce_clipped(jnp.array([0.0, 1.0]), jnp.array([0.0, 1.0])).shape == (2,)

    with pytest.raises(ValueError, match="shapes must match"):
        masked_l1(p, p[:2], jnp.ones_like(p))
    with pytest.raises(ValueError, match="shapes must match"):
        masked_ssim(jnp.zeros((1, 3, 4, 4)), jnp.zeros((1, 3, 4, 5)), jnp.ones((1, 1, 4, 4)))
    with pytest.raises(ValueError, match="shapes must match"):
        binocular_disparity_l1(p, p[:2])

    d1 = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    assert float(pearson_depth_loss(d1, d1 * 2.0 + 1.0)) == pytest.approx(0.0, abs=1e-5)
    assert float(pearson_depth_loss(d1, d1, mask=jnp.array([1, 0, 0, 0]))) == 0.0
    with pytest.raises(ValueError, match="shapes must match"):
        pearson_depth_loss(d1, d1[:2])

    with pytest.raises(ValueError, match="Unknown loss_fn"):
        _apply_loss_fn("nope", p, t)
    np.testing.assert_allclose(_apply_loss_fn(lambda a, b: a - b, p, t), p - t)
    with pytest.raises(ValueError, match="shapes must match"):
        _masked_lidar_loss(p, p[:2], None, "l1")

    assert float(jnp.sum(depth_inverse_mse(jnp.array([1.0, 2.0]), jnp.array([1.0, 2.0])))) == 0.0
    assert float(log_l1(jnp.array(1.0), jnp.array(1.0))) == 0.0
    n = jnp.array([[0.0, 0.0, 1.0]], dtype=jnp.float32)
    assert float(normal_cosine_loss(n, n)[0]) == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError, match="matching"):
        normal_cosine_loss(n, jnp.zeros((1, 2)))
    assert float(relu_sum(jnp.array([0.1, 1.5]), 0.5)) == pytest.approx(1.0)
    assert float(weights_reg([jnp.ones((2, 3)), jnp.ones((2, 3))], dim=1)) == pytest.approx(3.0)

    assert float(total_variation_temporal(jnp.ones((1, 1, 2, 2, 2)), jnp.ones((1,)))[0]) == 0.0
    tvt = total_variation_temporal(jnp.zeros((3, 1, 2, 2, 2)), jnp.ones((2,)))
    assert tvt.shape == (2,)

    with pytest.raises(ValueError, match="update_frequency"):
        LinearLambdaScheduler(0, 10, 1.0, update_frequency=0)
    with pytest.raises(ValueError, match="strictly greater"):
        LinearLambdaScheduler(10, 10, 1.0)
    with pytest.raises(ValueError, match="total_stages|update_frequency"):
        LinearLambdaScheduler(0, 5, 1.0, update_frequency=10)

    assert float(reduce_mean(d1)) == pytest.approx(2.5)
    with pytest.raises(ValueError, match="floating point"):
        reduce_mean(d1, mask=jnp.ones_like(d1))
    with pytest.raises(ValueError, match="quantile"):
        reduce_quantile(d1, 0.0)
    assert float(reduce_quantile(d1, 0.1)) == 0.0
    assert float(reduce_quantile(d1, 0.5)) == pytest.approx(1.5)
    assert float(reduce_sum(d1)) == pytest.approx(10.0)
    assert gaussian_scale_reg(jnp.ones((2, 3)), visibility=jnp.array([1.0, 0.0])).sum() == 3.0
    assert bilateral_grid_drift_loss([]).shape == (0,)

    mod = FusedGaussianLosses(z_scale_threshold=0.5)
    out = mod.forward(
        jnp.ones((2, 3)),
        jnp.ones((2,)),
        jnp.array([0.2, 1.0]),
        jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        jnp.array([2.0, 2.0, 2.0]),
        visibility=jnp.array([1.0, 0.0]),
    )
    assert float(out[0][1].sum()) == 0.0 and float(out[2][1]) == pytest.approx(0.5)
    assert (
        float(
            mod(
                jnp.ones((2, 3)), jnp.ones((2,)), jnp.zeros((2,)), jnp.zeros((2, 3)), jnp.ones((3,))
            )[0].sum()
        )
        == 6.0
    )

    # Regularizers.
    with pytest.raises(ValueError, match="4D"):
        regularizers.compute_tv_loss_targeted(jnp.zeros((4, 4, 3)))
    assert float(regularizers.compute_tv_loss_targeted(jnp.ones((1, 3, 4, 4)))) == 0.0
    with pytest.raises(ValueError, match="positive odd int"):
        regularizers.dilate_mask(jnp.ones((4, 4)), kernel_size=2)
    with pytest.raises(ValueError, match="2D, 3D, or 4D"):
        regularizers.dilate_mask(jnp.ones((4,)))
    assert regularizers.dilate_mask(jnp.ones((1, 4, 4))).shape == (1, 4, 4)
    assert regularizers.dilate_mask(jnp.ones((1, 1, 4, 4))).shape == (1, 1, 4, 4)
    m_path = tmp_path / "mask_rgb.png"
    Image.fromarray(np.full((4, 4, 3), 255, dtype=np.uint8)).save(m_path)
    inv = regularizers.create_invisible_mask([m_path, np.ones((4, 4), dtype=np.float32)])
    assert float(jnp.min(inv)) == 1.0
    with pytest.raises(TypeError, match="Expected Array or path"):
        regularizers.create_invisible_mask([123])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="shape mismatch"):
        regularizers.create_invisible_mask([np.zeros((4, 4)), np.zeros((4, 5))])
    with pytest.raises(ValueError, match="non-empty"):
        regularizers.create_invisible_mask([])


# ---------------------------------------------------------------------------
# hexplane, point clouds, depth maps, schedulers, relocation, endonerf
# ---------------------------------------------------------------------------


def test_knn_scale_init_under_jit_is_exact():
    """Away from the origin, the traced version used to be wrong by a large factor."""
    pts = np.random.default_rng(0).uniform(-1.0, 1.0, (3000, 3)).astype(np.float32) + 50.0
    np.testing.assert_allclose(jax.jit(knn_scale_init)(pts), knn_scale_init(pts), atol=1e-3)


def test_hexplane_init_utils_and_misc(tmp_path):
    # HexPlane 2D/3D grid sampling + validation branches.
    g2 = jnp.ones((2, 4, 4), dtype=jnp.float32)
    c2 = jnp.array([[0.0, 0.0], [0.5, -0.5]], dtype=jnp.float32)
    assert hexplane._grid_sample_wrapper(g2, c2, align_corners=False).shape == (2, 2)
    g3 = jnp.ones((1, 2, 3, 4, 4), dtype=jnp.float32)
    c3 = jnp.array([[0.0, 0.0, 0.0], [0.5, -0.5, 0.25]], dtype=jnp.float32)
    assert hexplane._grid_sample_wrapper(g3, c3, align_corners=True).shape == (2, 2)
    assert hexplane._grid_sample_wrapper(g3, c3, align_corners=False).shape == (2, 2)
    with pytest.raises(NotImplementedError):
        hexplane._grid_sample_wrapper(g3, jnp.zeros((2, 4)))
    from flax import nnx

    with pytest.raises(ValueError, match="in_dim"):
        hexplane._init_grid_param(2, 4, 2, [4, 4], nnx.Rngs(0))
    with pytest.raises(ValueError, match="grid_nd"):
        hexplane._init_grid_param(5, 4, 2, [4, 4, 4, 4], nnx.Rngs(0))
    hp = hexplane.HexPlaneField(
        planes_config={
            "grid_dimensions": 2,
            "input_coordinate_dim": 4,
            "output_coordinate_dim": 2,
            "resolution": [2, 2, 2, 2],
        },
        multires=[1],
    )
    with pytest.raises(ValueError, match="last dim must be 4"):
        hp.forward(jnp.zeros((2, 3), dtype=jnp.float32))

    # init_utils edge cases + traced JAX chunked kNN fallback.
    imgs_u8 = np.full((2, 2, 2, 3), 255, dtype=np.uint8)
    deps = np.zeros((2, 2, 2), dtype=np.float32)
    masks = np.ones((2, 2, 2), dtype=np.uint8)
    poses_4 = np.broadcast_to(np.eye(4, dtype=np.float32), (2, 4, 4))
    ks_3 = np.broadcast_to(_tiny_cam(2, 2).K, (2, 3, 3))
    with pytest.raises(ValueError, match="leading frame count"):
        multi_frame_depth_unprojection(imgs_u8[:1], deps, masks, poses_4, ks_3)
    ex, er = multi_frame_depth_unprojection(imgs_u8, deps, masks, poses_4, ks_3)
    assert ex.shape == (0, 3) and er.shape == (0, 3)
    deps[1, 0, 0] = 2.0
    ux, ur = multi_frame_depth_unprojection(imgs_u8, deps, masks, poses_4, ks_3)
    assert ux.shape == (1, 3) and float(ur[0, 0]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="greater than k"):
        knn_scale_init(jnp.zeros((2, 3)), k=3)
    pts_knn = jnp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=jnp.float32)
    np.testing.assert_allclose(
        jax.jit(lambda x: knn_scale_init(x, k=2, chunk_size=2))(pts_knn),
        knn_scale_init(pts_knn, k=2),
        atol=1e-5,
    )

    # Ray depth, and a normal map without neighbors.
    cameras = Cameras(jnp.eye(4)[None], jnp.asarray(_tiny_cam(2, 2).K)[None], 2, 2)
    depth = jnp.ones((1, 2, 2, 1))
    points = ops.depth_to_points(depth, cameras, ray_depth=True)
    np.testing.assert_allclose(jnp.linalg.norm(points, axis=-1), 1.0, rtol=1e-6)
    assert not jnp.any(ops.depth_to_normals(depth, cameras))

    # TwoStageScheduler & compute_relocation sanity.
    with pytest.raises(ValueError):
        TwoStageScheduler(-1, 5)
    sched = TwoStageScheduler(2, 5, coarse_frame_index=0)
    assert sched.step(0, 3).stage == "coarse" and sched.step(3, 3).stage == "fine"
    for bad_args in ((-1, 3), (0, 0)):
        with pytest.raises(ValueError):
            sched.step(*bad_args)
    with pytest.raises(ValueError):
        TwoStageScheduler(1, 1, coarse_frame_index=5).step(0, 3)
    binoms = jnp.array([[1, 0], [1, 1]], dtype=jnp.float32)
    no, ns = compute_relocation(jnp.array([0.5]), jnp.ones((1, 3)), jnp.array([2]), binoms)
    assert no.shape == (1,) and ns.shape == (1, 3)

    # EndoNeRF validation branches.
    with pytest.raises(FileNotFoundError):
        EndoNeRFParser(tmp_path / "absent")
    ed = tmp_path / "endo"
    ed.mkdir()
    with pytest.raises(NotImplementedError):
        EndoNeRFParser(ed, dataset_type="scared")
    with pytest.raises(ValueError, match="unknown dataset_type"):
        EndoNeRFParser(ed, dataset_type="other")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError, match="poses_bounds"):
        EndoNeRFParser(ed)
    np.save(ed / "poses_bounds.npy", np.zeros((1, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        EndoNeRFParser(ed)
    pb = np.zeros((2, 17), dtype=np.float32)
    for i in range(2):
        p35 = np.zeros((3, 5), dtype=np.float32)
        p35[:, :3] = np.eye(3)
        p35[:, 4] = [4.0, 4.0, 10.0]
        pb[i, :15] = p35.reshape(-1)
    np.save(ed / "poses_bounds.npy", pb)
    for sub in ("images", "depth", "masks"):
        (ed / sub).mkdir()
    with pytest.raises(ValueError, match="has 0 files"):
        EndoNeRFParser(ed)
    for i in range(2):
        Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(ed / "images" / f"{i:06d}.png")
        Image.fromarray(np.ones((4, 4), np.uint8)).save(ed / "depth" / f"{i:06d}.png")
        Image.fromarray(np.full((4, 4, 3), 128, np.uint8)).save(ed / "masks" / f"{i:06d}.png")
    with pytest.raises(ValueError, match="binary"):
        EndoNeRFParser(ed)
    for i in range(2):
        Image.fromarray(np.full((4, 4, 3), 255, np.uint8)).save(ed / "masks" / f"{i:06d}.png")
    parser = EndoNeRFParser(ed, test_every=2)
    assert len(EndoNeRFDataset(parser, "video")) == 2
    assert EndoNeRFDataset(parser, "train")[0]["mask"].shape == (4, 4)
    with pytest.raises(ValueError, match="unknown split"):
        EndoNeRFDataset(parser, "val")


def test_enable_compilation_cache(tmp_path, monkeypatch):
    """The cache goes to a private per-user directory, honors the opt-out and a configured dir."""
    import os
    import warnings

    from jax.experimental.compilation_cache import compilation_cache as jax_cc

    keys = ("jax_compilation_cache_dir", "jax_persistent_cache_min_compile_time_secs")
    saved = {k: getattr(jax.config, k) for k in keys}
    for env in ("SPLATAX_COMPILATION_CACHE", "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    try:
        jax.config.update("jax_compilation_cache_dir", None)
        monkeypatch.setenv("SPLATAX_COMPILATION_CACHE", "off")
        assert enable_compilation_cache() is None
        assert jax.config.jax_compilation_cache_dir is None
        monkeypatch.delenv("SPLATAX_COMPILATION_CACHE")

        path = enable_compilation_cache()
        assert path == str(tmp_path / "xdg" / "splatax" / "jax")
        assert jax.config.jax_compilation_cache_dir == path
        assert os.stat(path).st_mode & 0o777 == 0o700
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.02

        # An already configured directory is kept.
        assert enable_compilation_cache(tmp_path / "other") == path

        jax.config.update("jax_compilation_cache_dir", None)
        shared = tmp_path / "shared"
        shared.mkdir()
        shared.chmod(0o777)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert enable_compilation_cache(shared) is None
        assert any("other users can write" in str(w.message) for w in caught)
        assert jax.config.jax_compilation_cache_dir is None
    finally:
        for k, v in saved.items():
            jax.config.update(k, v)
        jax_cc.reset_cache()
