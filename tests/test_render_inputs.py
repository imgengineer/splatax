# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Depth modes, backgrounds, feature layouts and other inputs of ``splatax.render``."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env
from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, render
from splatax._src.ops import intersection
from splatax._src.pair_report import PairReports
from splatax.nn import correct_poses
from splatax.rendering._render import render_view

W, H, N, C = 40, 24, 24, 2
_GPU_BACKENDS = [
    pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
    pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
]


@pytest.fixture(params=["jax", *_GPU_BACKENDS])
def backend(request):
    with _backend_env(request.param):
        yield request.param


def _gaussians(seed: int = 0) -> tuple[ActivatedGaussians, np.ndarray]:
    """Gaussians and one color for each."""
    rng = np.random.default_rng(seed)
    gaussians = ActivatedGaussians(
        means=rng.uniform(-0.8, 0.8, (N, 3)).astype(np.float32),
        quats=rng.normal(size=(N, 4)).astype(np.float32),
        scales=rng.uniform(0.05, 0.2, (N, 3)).astype(np.float32),
        opacities=rng.uniform(0.3, 0.9, (N,)).astype(np.float32),
    )
    return gaussians, rng.uniform(0.0, 1.0, (N, 3)).astype(np.float32)


def _cameras() -> Cameras:
    viewmats = np.tile(np.eye(4, dtype=np.float32), (C, 1, 1))
    viewmats[:, 2, 3] = 4.0
    viewmats[1, 0, 3] = 0.1
    K = np.array([[36.0, 0.0, W / 2], [0.0, 36.0, H / 2], [0.0, 0.0, 1.0]], dtype=np.float32)
    return Cameras(viewmats, np.tile(K, (C, 1, 1)), W, H)


_BACKGROUND = np.array([[0.7, 0.2, 0.1], [0.3, 0.9, 0.4]], dtype=np.float32)


@pytest.mark.parametrize("method", ["3dgs", "2dgs", "3dgut"])
def test_depth_has_no_background(backend, method):
    (gaussians, colors), cameras = _gaussians(), _cameras()
    for depth in ("accumulated", "expected"):
        for ray_depth in (False, True) if method == "3dgut" else (False,):
            for color in (False, True):
                config = RenderConfig(method=method, color=color, depth=depth, ray_depth=ray_depth)
                kw = {"colors": colors} if color else {}
                plain = render(gaussians, cameras, config, **kw)
                assert np.min(plain.alpha) == 0.0
                if not color:
                    alone = plain.depth
                    continue
                out = render(gaussians, cameras, config, **kw, background=_BACKGROUND)
                for image in (out.depth, alone):
                    np.testing.assert_allclose(image, plain.depth, rtol=1e-5, atol=1e-5)
                want = plain.rgb + (1.0 - plain.alpha) * _BACKGROUND[:, None, None]
                np.testing.assert_allclose(out.rgb, want, atol=1e-5)


def test_background_needs_one_value_per_channel():
    (gaussians, colors), cameras = _gaussians(), _cameras()
    extras = np.full((N, 2), 0.5, dtype=np.float32)
    for bad in (_BACKGROUND[:, :1], np.zeros((C, 4), np.float32)):
        for method in ("3dgs", "2dgs", "3dgut"):
            for depth in (None, "expected"):
                config = RenderConfig(method=method, depth=depth)
                with pytest.raises(ValueError, match="background needs one value for each"):
                    render(gaussians, cameras, config, colors=colors, background=bad)
    for method in ("3dgs", "2dgs", "3dgut"):
        config = RenderConfig(method=method, color=False, depth="accumulated")
        with pytest.raises(ValueError, match="background needs color or extras"):
            render(gaussians, cameras, config, background=_BACKGROUND)

    # Extras have a zero background unless one is given for them.
    config = RenderConfig(depth="accumulated")
    kw = {"colors": colors, "extras": extras}
    out = render(gaussians, cameras, config, **kw, background=_BACKGROUND)
    want = np.broadcast_to(0.5 * out.alpha, (C, H, W, 2))
    np.testing.assert_allclose(out.extras, want, atol=1e-6)
    full = np.concatenate([_BACKGROUND, np.full((C, 2), 0.5, np.float32)], axis=-1)
    out = render(gaussians, cameras, config, **kw, background=full)
    np.testing.assert_allclose(out.extras, 0.5, atol=1e-6)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"method": "3DGS"}, "method="),
        ({"depth": "median"}, "depth="),
        ({"projection": "eval3d"}, "projection="),
        ({"depth_order": "radius"}, "depth_order="),
        ({"tile_size": 12}, "tile_size=12"),
        ({"method": "3dgut", "tile_size": 4}, "tile_size=4"),
        ({"max_intersections": 0}, "max_intersections"),
        ({"channel_chunk": 0}, "channel_chunk"),
        ({"ray_depth": True, "depth": "expected"}, "ray_depth needs method '3dgut'"),
        ({"ray_depth": True, "method": "3dgut"}, "ray_depth needs depth"),
        ({"normals": True}, "normals needs method '2dgs' or '3dgut'"),
        ({"distortion": True, "method": "3dgut"}, "distortion needs method '2dgs'"),
        ({"median_depth": True}, "median_depth needs method '2dgs'"),
        ({"antialiased": True, "method": "2dgs"}, "antialiased needs method '3dgs'"),
        ({"antialiased": True, "projection": "ut"}, "antialiased needs projection='ewa'"),
        ({"projection": "ut", "method": "2dgs"}, "projection needs method"),
        ({"depth_order": "distance"}, "depth_order='distance' needs projection='ut'"),
        ({"deterministic": True, "method": "2dgs"}, "deterministic needs method='3dgs'"),
        ({"axis_name": "dp", "method": "3dgut"}, "axis_name needs method='3dgs'"),
        ({"axis_name": "dp", "deterministic": True}, "does not go together"),
    ],
)
def test_settings_that_do_not_go_together_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        RenderConfig(**settings)


def test_inputs_that_a_method_does_not_take_are_rejected():
    (gaussians, colors), cameras = _gaussians(), _cameras()
    fisheye = cameras.replace(model="fisheye")
    distorted = cameras.replace(radial_coeffs=np.full((C, 2), 0.1, np.float32))
    covariances = np.tile(0.01 * np.eye(3, dtype=np.float32), (N, 1, 1))
    for config, bad_cameras, kw, message in (
        (RenderConfig(method="2dgs"), fisheye, {}, "needs pinhole cameras"),
        (RenderConfig(method="2dgs"), distorted, {}, "needs pinhole cameras"),
        (RenderConfig(method="2dgs"), cameras, {"extras": colors}, "neither extras"),
        (RenderConfig(method="2dgs"), cameras, {"covariances": covariances}, "neither extras"),
        (RenderConfig(), distorted, {}, "need the unscented transform"),
        (RenderConfig(method="3dgut"), cameras, {"covariances": covariances}, "covariances need"),
    ):
        with pytest.raises(ValueError, match=message):
            render(gaussians, bad_cameras, config, colors=colors, **kw)
    assert render(gaussians, fisheye, colors=colors).rgb.shape == (C, H, W, 3)
    assert jnp.any(render(gaussians, cameras, colors=colors, covariances=covariances).alpha > 0)


def test_spherical_harmonics_are_not_colors():
    (gaussians, _), cameras = _gaussians(), _cameras()
    coeffs = np.random.default_rng(1).normal(size=(N, 16, 3)).astype(np.float32)
    for method in ("3dgs", "2dgs", "3dgut"):
        with pytest.raises(ValueError, match="Expected values of shape"):
            render(gaussians, cameras, RenderConfig(method=method), colors=coeffs)


@pytest.mark.parametrize("method", ["3dgs", "2dgs", "3dgut"])
def test_batch_of_scenes(backend, method):
    """Every scene has its own Gaussians. All of them can share colors and cameras."""
    scenes, cameras = [_gaussians(seed)[0] for seed in range(2)], _cameras()
    if method == "3dgut":
        radial = np.array([[0.05, 0.01], [-0.05, 0.0]], dtype=np.float32)
        cameras = cameras.replace(radial_coeffs=radial, tangential_coeffs=radial[::-1] / 5)
    coeffs = 0.3 * np.random.default_rng(1).normal(size=(N, 9, 3)).astype(np.float32)
    scenes = [s.replace(sh0=coeffs[:, :1], shN=coeffs[:, 1:]) for s in scenes]
    gaussians = jax.tree.map(lambda *x: jnp.stack(x), *scenes)
    own = jax.tree.map(lambda x: np.stack([x, x[::-1]]), cameras)
    config = RenderConfig(method=method)

    def loss(means, gaussians, cameras):
        out = render(gaussians.replace(means=means), cameras, config)
        return jnp.sum(out.rgb**2), out

    grad = jax.grad(loss, has_aux=True)
    for batch in (own, cameras):
        grads, out = grad(gaussians.means, gaussians, batch)
        assert out.rgb.shape == (2, C, H, W, 3)
        for i, scene in enumerate(scenes):
            single = jax.tree.map(lambda x, i=i: x[i], own) if batch is own else cameras
            want_grads, want = grad(jnp.asarray(scene.means), scene, single)
            np.testing.assert_allclose(out.rgb[i], want.rgb, atol=1e-5)
            np.testing.assert_allclose(out.alpha[i], want.alpha, atol=1e-5)
            atol = 1e-3 * np.abs(want_grads).max()
            np.testing.assert_allclose(grads[i], want_grads, atol=atol)
    with pytest.raises(ValueError, match="Cameras for a batch"):
        render(scenes[0], own, config)


@pytest.mark.parametrize("backend_name", _GPU_BACKENDS)
def test_ut_without_rays_warns_about_missing_gradients(backend_name):
    """The unscented projection has no gradient on the GPU. "3dgut" gets it along the rays."""
    (gaussians, colors), cameras = _gaussians(), _cameras()
    ewa_rasterizer = RenderConfig(projection="ut")

    def loss(geometry, colors, config):
        return jnp.sum(render(gaussians.replace(**geometry), cameras, config, colors=colors).rgb)

    geometry = {k: jnp.asarray(getattr(gaussians, k)) for k in ("means", "quats", "scales")}
    grad = jax.jit(jax.grad(loss), static_argnums=2)
    with _backend_env(backend_name):
        with pytest.warns(UserWarning, match="method='3dgut'"):
            grads = grad(geometry, colors, ewa_rasterizer)
        assert all(not np.any(g) for g in grads.values())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loss(geometry, colors, ewa_rasterizer)  # rendering alone needs no gradient
            jax.grad(loss, argnums=1)(geometry, jnp.asarray(colors), ewa_rasterizer)
            grads = jax.grad(loss)(geometry, colors, RenderConfig(method="3dgut"))
        assert all(np.any(g) for g in grads.values())


@pytest.mark.parametrize("kind", ["classic", "antialiased", "2dgs", "ut", "3dgut"])
def test_gaussians_that_are_not_finite_change_no_gradient(backend, kind):
    """They are not rendered, and used to make the gradients of the cameras NaN."""
    config = {
        "classic": RenderConfig(depth="accumulated"),
        "antialiased": RenderConfig(depth="accumulated", antialiased=True),
        "2dgs": RenderConfig(depth="accumulated", method="2dgs"),
        "ut": RenderConfig(depth="accumulated", projection="ut"),
        "3dgut": RenderConfig(depth="accumulated", method="3dgut"),
    }[kind]
    (gaussians, _), rng = _gaussians(), np.random.default_rng(1)
    coeffs = 0.3 * rng.normal(size=(N, 4, 3)).astype(np.float32)
    gaussians.opacities[0] = 0.0
    gaussians.means[0] = 0.0  # in front of a camera, where the covariance is diagonal
    gaussians = gaussians.replace(sh0=coeffs[:, :1], shN=coeffs[:, 1:])
    weights = jnp.asarray(rng.normal(size=(C, H, W, 4)).astype(np.float32))

    def loss(gaussians, cameras):
        out = render(gaussians, cameras, config)
        return jnp.sum(jnp.concatenate([out.rgb, out.depth], axis=-1) * weights)

    grad = jax.jit(jax.grad(loss, argnums=(0, 1)))
    gaussians, cameras = jax.tree.map(jnp.asarray, (gaussians, _cameras()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the unscented projection has no GPU gradient
        want = grad(gaussians, cameras)
        bad = [("means", np.nan), ("means", np.inf), ("quats", np.nan), ("scales", np.nan)]
        bad += [("scales", 1e20), ("scales", 1e12)] if kind in ("classic", "antialiased") else []
        for name, value in bad:
            changed = getattr(gaussians, name).at[0].set(value)
            got = grad(gaussians.replace(**{name: changed}), cameras)
            for (path, w), g in zip(
                jax.tree.leaves_with_path(want), jax.tree.leaves(got), strict=True
            ):
                where = f"{name}={value}: {jax.tree_util.keystr(path)}"
                assert np.all(np.isfinite(g)), where
                others = slice(1, None) if path[0].idx == 0 else slice(None)
                # On a GPU, the order of additions varies. It changes the UT gradients of the pure
                # JAX backend by up to 2e-5 of the largest one, also with the same inputs.
                atol = 1e-4 * np.abs(w[others]).max()
                np.testing.assert_allclose(g[others], w[others], atol=atol, err_msg=where)


@pytest.mark.parametrize("kind", ["3dgs", "2dgs", "3dgut", "distance", "ray_depth"])
@pytest.mark.parametrize("backend_name", _GPU_BACKENDS)
def test_gradients_of_one_view(backend_name, kind):
    """They agree with pure JAX, also in memory that contains other values before."""
    config = {
        "3dgs": RenderConfig(depth="expected"),
        "2dgs": RenderConfig(depth="expected", method="2dgs"),
        "3dgut": RenderConfig(depth="expected", method="3dgut"),
        "distance": RenderConfig(depth="expected", method="3dgut", depth_order="distance"),
        "ray_depth": RenderConfig(depth="expected", method="3dgut", ray_depth=True),
    }[kind]
    (gaussians, colors), cameras = _gaussians(), _cameras()
    view = cameras.replace(viewmats=cameras.viewmats[1:], Ks=cameras.Ks[1:])

    def loss(gaussians, motion):
        # The entries of a view matrix have no defined gradient, the motions of a camera do.
        camera = correct_poses(motion, view, jnp.zeros((1,), jnp.int32))
        out = render(gaussians, camera, config, colors=colors)
        return jnp.mean(out.rgb**2) + jnp.mean(out.depth)

    grad = jax.grad(loss, argnums=(0, 1))
    inputs = jax.tree.map(jnp.asarray, gaussians), jnp.zeros((1, 9))
    with _backend_env("jax"):
        want = grad(*inputs)
    for array in [jnp.full((2**k,), jnp.nan) for k in range(5, 25)]:
        jax.block_until_ready(array).delete()  # The kernels get this memory again.
    with _backend_env(backend_name):
        got = grad(*inputs)
    for (path, w), g in zip(jax.tree.leaves_with_path(want), jax.tree.leaves(got), strict=True):
        atol = 1e-3 * float(jnp.abs(w).max())
        np.testing.assert_allclose(g, w, atol=atol, err_msg=jax.tree_util.keystr(path))


def test_render_runs_under_vmap(backend):
    """A batch of scenes made with ``jax.vmap`` gives the images and gradients of single ones."""
    if backend == "cute":
        pytest.skip("The CuTe kernels take batches of scenes, not jax.vmap")
    scenes, cameras = [_gaussians(seed)[0] for seed in range(2)], _cameras()
    colors = _gaussians()[1]
    config = RenderConfig(max_intersections=4096)

    def loss(gaussians):
        out = render(gaussians, cameras, config, colors=colors)
        return jnp.sum(out.rgb**2), out.rgb

    grad = jax.value_and_grad(loss, has_aux=True)
    (_, images), grads = jax.vmap(grad)(jax.tree.map(lambda *x: jnp.stack(x), *scenes))
    for i, scene in enumerate(scenes):
        (_, image), single = grad(scene)
        np.testing.assert_allclose(images[i], image, atol=1e-5)
        for a, b in zip(jax.tree.leaves(grads), jax.tree.leaves(single), strict=True):
            np.testing.assert_allclose(a[i], b, rtol=1e-3, atol=1e-3)


_VIEWS = {
    "colors": {},
    "lower degree": {"sh_degree": 1},
    "antialiased": {"antialiased": True},
    "with depth": {"depth": "expected"},
    "only depth": {"depth": "accumulated", "color": False},
    "small tiles": {"tile_size": 8},
    "surfels": {"method": "2dgs"},
    "surfels with all": {
        "method": "2dgs",
        "depth": "expected",
        "normals": True,
        "distortion": True,
        "median_depth": True,
    },
}


def _model(n: int) -> tuple[Gaussians, Cameras]:
    rng = np.random.default_rng(n)
    points = rng.uniform(-1.0, 1.0, (n, 3)) * [1.6, 1.0, 1.0]
    gaussians = Gaussians.from_points(points, rng.uniform(0.0, 1.0, (n, 3)), sh_degree=3)
    size = 0.12 if n < 1000 else 0.03
    normal = {"quats": (n, 4), "logit_opacities": (n,), "shN": (n, 15, 3)}
    arrays = {name: rng.normal(size=shape) for name, shape in normal.items()}
    arrays["shN"] *= 0.15
    arrays["log_scales"] = np.log(size * rng.uniform(0.3, 1.6, (n, 3)))
    arrays = {name: jnp.asarray(x, dtype=jnp.float32) for name, x in arrays.items()}
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, 3] = 0.05, -0.04, 3.2
    K = np.array([[200.0, 0.0, 130.0], [0.0, 200.0, 85.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return gaussians.replace(**arrays), Cameras(viewmat[None], K[None], 260, 170)


@pytest.mark.parametrize("backend_name", _GPU_BACKENDS)
@pytest.mark.parametrize(
    ("view", "n"), [("colors", 100), ("surfels", 100), *((name, 20_011) for name in _VIEWS)]
)
def test_views_without_a_gradient_are_the_same(backend_name, view, n):
    """Then the projection kernel activates the parameters and evaluates the colors."""
    config = RenderConfig(**_VIEWS[view], max_intersections=1 << 18)
    gaussians, cameras = _model(n)
    background = jnp.array([0.2, 0.5, 0.9]) if config.color else None
    with _backend_env(backend_name):
        expected, _ = jax.vjp(
            lambda g: render(g, cameras, config, background=background), gaussians
        )
        out = render(gaussians, cameras, config, background=background)
        operations = str(jax.make_jaxpr(lambda g: render_view(g, cameras, config))(gaussians))
    assert ("logistic" in operations) == (backend_name == "cute" and config.method == "2dgs")
    assert float(expected.alpha.max()) > 0.5
    for name in ("rgb", "alpha", "depth", "median_depth", "normals", "distortion"):
        image, reference = getattr(out, name), getattr(expected, name)
        assert (image is None) == (reference is None)
        if image is not None:
            np.testing.assert_allclose(image, reference, atol=1e-4, err_msg=name)
    assert not out.overflow
    assert out.required_intersections == expected.required_intersections


@pytest.mark.parametrize("backend_name", _GPU_BACKENDS)
@pytest.mark.parametrize("kind", ["half precision", "degree 0", "fisheye", "two cameras"])
def test_views_that_the_projection_kernel_cannot_shade(backend_name, kind):
    gaussians, cameras = _model(100)
    if kind == "half precision":
        gaussians = gaussians.replace(sh0=gaussians.sh0.astype(jnp.float16))
    elif kind == "degree 0":
        gaussians = gaussians.replace(shN=gaussians.shN[:, :0])
    elif kind == "fisheye":
        cameras = cameras.replace(model="fisheye")
    else:
        cameras = cameras.replace(
            viewmats=jnp.tile(cameras.viewmats, (2, 1, 1)), Ks=jnp.tile(cameras.Ks, (2, 1, 1))
        )
    names = ("means", "quats", "scales", "opacities", "sh0", "shN")
    activated = ActivatedGaussians(*(getattr(gaussians, name) for name in names))
    with _backend_env(backend_name):
        rgb, expected = (render(g, cameras).rgb for g in (gaussians, activated))
    assert float(expected.max()) > 0.5
    np.testing.assert_allclose(rgb, expected, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("kind", ["3dgs", "surfels", "activated", "3dgut", "none", "silent"])
def test_kernel_reports_the_pairs(monkeypatch, kind):
    """``render`` learns the number of pairs from a kernel, or from the results without one."""
    reports, wait = [], PairReports.wait

    def recorded(*args):
        reports.append(wait(*args))
        return reports[-1]

    monkeypatch.setattr(PairReports, "wait", recorded)
    gaussians, cameras = _model(101)
    if kind == "activated":
        names = ("means", "quats", "scales", "opacities", "sh0", "shN")
        gaussians = ActivatedGaussians(*(getattr(gaussians, name) for name in names))
    elif kind == "none":
        gaussians = jax.tree.map(lambda x: x[:0], gaussians)
    elif kind == "silent":
        monkeypatch.setattr(intersection, "report_pairs", lambda count, required: count)
        cameras = cameras.replace(width=264)  # another program than that of "3dgs"
    config = RenderConfig(method={"surfels": "2dgs", "3dgut": "3dgut"}.get(kind, "3dgs"))
    with _backend_env("pallas"):
        out = render(gaussians, cameras, config)
    pairs = int(out.required_intersections)
    assert reports == [None if kind == "silent" else pairs]
    assert not out.overflow and (pairs > 0) == (kind != "none")


@pytest.mark.gpu
@pytest.mark.pallas
def test_threads_render_at_the_same_time():
    gaussians, cameras = _model(20_011)
    viewmats = jnp.asarray(cameras.viewmats)
    views = [cameras.replace(viewmats=viewmats.at[0, 2, 3].set(2.4 + 0.2 * i)) for i in range(12)]
    with _backend_env("pallas"):
        expected = [render(gaussians, view) for view in views]
        with ThreadPoolExecutor(4) as pool:
            for _ in range(5):
                outs = list(pool.map(lambda view: render(gaussians, view), views))
    for out, reference in zip(outs, expected, strict=True):
        assert out.required_intersections == reference.required_intersections
        np.testing.assert_array_equal(out.rgb, reference.rgb)


def test_views_that_need_more_memory_are_rendered_again(backend):
    """The first call reserves memory for its own view. A closer one has more intersections."""
    (gaussians, colors), cameras = _gaussians(), _cameras()
    far = cameras.replace(
        viewmats=cameras.viewmats + np.eye(4, k=1, dtype=np.float32) * [0, 0, 0, 40]
    )
    config = RenderConfig(info=True)
    small = render(gaussians, far, config, colors=colors)
    out = render(gaussians, cameras, config, colors=colors)
    assert int(out.required_intersections) > int(small.required_intersections)
    assert not out.overflow and not small.overflow
    enough = dataclasses.replace(config, max_intersections=8192)
    np.testing.assert_allclose(
        out.rgb, render(gaussians, cameras, enough, colors=colors).rgb, atol=1e-6
    )
    few = dataclasses.replace(config, max_intersections=10)
    cut = render(gaussians, cameras, few, colors=colors)
    assert cut.overflow and int(cut.required_intersections) == int(out.required_intersections)


def test_distributed_rendering():
    """The devices of the mapped axis render all Gaussians together."""
    script = """
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P
from splatax import ActivatedGaussians, Cameras, RenderConfig, render

n = 8
rng = np.random.default_rng(0)
gaussians = ActivatedGaussians(
    jnp.asarray(rng.uniform(-0.5, 0.5, (n, 3)) + [0.0, 0.0, 3.0], jnp.float32),
    jnp.tile(jnp.array([[1.0, 0.0, 0.0, 0.0]]), (n, 1)),
    jnp.full((n, 3), 0.1),
    jnp.full((n,), 0.5),
)
colors = jnp.asarray(rng.uniform(size=(n, 3)), jnp.float32)
K = jnp.array([[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]])
cameras = Cameras(jnp.tile(jnp.eye(4), (2, 1, 1)).at[1, 0, 3].set(0.2), jnp.tile(K, (2, 1, 1)), 16, 16)

def image(axis):
    return jax.jit(
        jax.shard_map(
            lambda g, v, c: render(g, v, RenderConfig(axis_name=axis), colors=c).rgb,
            mesh=Mesh(jax.devices(), ("gpus",)),
            in_specs=P("gpus"),
            out_specs=P("gpus"),
        )
    )(gaussians, cameras, colors)

single = render(gaussians, cameras, colors=colors).rgb
assert jnp.any(single[0] != single[1])
assert jnp.allclose(image("gpus"), single, atol=1e-5)
try:
    image("dp")
except NameError as e:
    assert "dp" in str(e), e
else:
    raise AssertionError("an axis that is not mapped was accepted")
print("AXIS_OK")
"""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert "AXIS_OK" in proc.stdout, proc.stderr
