# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Render modes, backgrounds, feature layouts and other inputs of the rendering functions."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env
from splatax._src.rendering.gaussians_2d import rasterization_2dgs, rasterization_2dgs_inria_wrapper
from splatax._src.rendering.gaussians_3d import rasterization, rasterization_inria_wrapper

W, H, N, C = 40, 24, 24, 2
_GPU_BACKENDS = [
    pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
    pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
]


@pytest.fixture(params=["jax", *_GPU_BACKENDS])
def backend(request):
    with _backend_env(request.param):
        yield request.param


def _scene(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    viewmats = np.tile(np.eye(4, dtype=np.float32), (C, 1, 1))
    viewmats[:, 2, 3] = 4.0
    viewmats[1, 0, 3] = 0.1
    K = np.array([[36.0, 0.0, W / 2], [0.0, 36.0, H / 2], [0.0, 0.0, 1.0]], dtype=np.float32)
    return {
        "means": rng.uniform(-0.8, 0.8, (N, 3)).astype(np.float32),
        "quats": rng.normal(size=(N, 4)).astype(np.float32),
        "scales": rng.uniform(0.05, 0.2, (N, 3)).astype(np.float32),
        "opacities": rng.uniform(0.3, 0.9, (N,)).astype(np.float32),
        "colors": rng.uniform(0.0, 1.0, (N, 3)).astype(np.float32),
        "viewmats": viewmats,
        "Ks": np.tile(K, (C, 1, 1)),
        "width": W,
        "height": H,
    }


_BACKGROUND = np.array([[0.7, 0.2, 0.1], [0.3, 0.9, 0.4]], dtype=np.float32)


@pytest.mark.parametrize("eval3d", [False, True])
def test_depth_channels_have_no_background(backend, eval3d):
    scene, kw = _scene(), {"packed": False, "with_ut": eval3d, "with_eval3d": eval3d}
    modes = ["D", "ED", "RGB+ED"] + (["d", "Ed", "RGB-Ed"] if eval3d else [])
    for mode in modes:
        plain, alpha, _ = rasterization(**scene, render_mode=mode, **kw)
        image, _, _ = rasterization(**scene, render_mode=mode, backgrounds=_BACKGROUND, **kw)
        assert np.min(alpha) == 0.0
        np.testing.assert_allclose(image[..., -1], plain[..., -1], rtol=1e-5, atol=1e-5)
        if mode.startswith("RGB"):
            want = plain[..., :3] + (1.0 - alpha) * _BACKGROUND[:, None, None]
            np.testing.assert_allclose(image[..., :3], want, atol=1e-5)


def test_background_needs_one_value_per_channel():
    scene, signals = _scene(), np.full((N, 2), 0.5, dtype=np.float32)
    for bad in (_BACKGROUND[:, :1], np.zeros((C, 4), np.float32)):
        for render in (rasterization, rasterization_2dgs):
            for mode in ("RGB", "RGB+ED"):
                with pytest.raises(ValueError, match="backgrounds"):
                    render(**scene, render_mode=mode, backgrounds=bad, packed=False)
    with pytest.raises(ValueError, match="backgrounds"):
        rasterization_2dgs(**scene, render_mode="D", backgrounds=_BACKGROUND)

    # Extra signals have a zero background unless one is given for them.
    kw = {"extra_signals": signals, "packed": False, "render_mode": "RGB+D"}
    _, alpha, meta = rasterization(**scene, backgrounds=_BACKGROUND, **kw)
    np.testing.assert_allclose(
        meta["render_extra_signals"], np.broadcast_to(0.5 * alpha, (C, H, W, 2)), atol=1e-6
    )
    full = np.concatenate([_BACKGROUND, np.full((C, 2), 0.5, np.float32)], axis=-1)
    _, _, meta = rasterization(**scene, backgrounds=full, **kw)
    np.testing.assert_allclose(meta["render_extra_signals"], 0.5, atol=1e-6)


def test_unknown_render_mode_is_rejected():
    for render in (rasterization, rasterization_2dgs):
        for mode in ("rgb", "depth", "RGBD"):
            with pytest.raises(ValueError, match="render_mode"):
                render(**_scene(), render_mode=mode, packed=False)


def test_2dgs_renders_projection_depth_in_hit_distance_modes(backend):
    """gsplat's 2DGS accepts the hit-distance names, renders depth and returns no depth normals."""
    scene = _scene()
    for hit_mode, mode in (("d", "D"), ("Ed", "ED"), ("RGB-d", "RGB+D"), ("RGB-Ed", "RGB+ED")):
        got = rasterization_2dgs(**scene, render_mode=hit_mode)
        want = rasterization_2dgs(**scene, render_mode=mode)
        np.testing.assert_allclose(got[0], want[0], atol=1e-5)
        assert got[3] is None


def test_sh_coefficients_need_a_degree():
    scene = _scene()
    scene["colors"] = np.random.default_rng(1).normal(size=(N, 16, 3)).astype(np.float32)
    for render in (rasterization, rasterization_2dgs):
        for packed in (False, True):
            with pytest.raises(ValueError, match="sh_degree"):
                render(**scene, packed=packed)
    scene["colors"] = (scene["colors"][:, :1], scene["colors"][:, 1:])
    with pytest.raises(ValueError, match="sh_degree"):
        rasterization(**scene, packed=False)


@pytest.mark.parametrize("render", [rasterization, rasterization_2dgs])
def test_scenes_of_a_batch_share_sh_coefficients(backend, render):
    scenes = [_scene(0), _scene(1)]
    batch = {k: np.stack([s[k] for s in scenes]) for k in ("means", "quats", "scales", "opacities")}
    batch |= {k: np.stack([scenes[0][k]] * 2) for k in ("viewmats", "Ks")}
    coeffs = 0.3 * np.random.default_rng(1).normal(size=(N, 9, 3)).astype(np.float32)
    kw = {"colors": coeffs, "sh_degree": 2, "width": W, "height": H}
    dense = render(**batch, **kw, packed=False)[0]
    packed = render(**batch, **kw, packed=True)[0]
    np.testing.assert_allclose(packed, dense, atol=1e-5)
    single = render(**{**scenes[1], **kw}, packed=True)[0]
    np.testing.assert_allclose(packed[1], single, atol=1e-5)


@pytest.mark.parametrize("backend_name", _GPU_BACKENDS)
def test_ut_without_eval3d_warns_about_missing_gradients(backend_name):
    """The GPU projections of 3DGUT are not differentiable; Eval3D supplies the gradients."""
    scene = _scene()

    def loss(params, eval3d):
        kw = {"packed": False, "with_ut": True, "with_eval3d": eval3d}
        return jnp.sum(rasterization(**{**scene, **params}, **kw)[0])

    geometry = {k: jnp.asarray(scene[k]) for k in ("means", "quats", "scales")}
    with _backend_env(backend_name):
        with pytest.warns(UserWarning, match="with_eval3d=True"):
            grads = jax.jit(jax.grad(loss), static_argnums=1)(geometry, False)
        assert all(not np.any(g) for g in grads.values())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loss(geometry, False)  # rendering alone needs no gradient
            jax.grad(loss)({"colors": jnp.asarray(scene["colors"])}, False)
            grads = jax.grad(loss)(geometry, True)
        assert all(np.any(g) for g in grads.values())


@pytest.mark.parametrize("kind", ["classic", "antialiased", "2dgs", "ut", "ut+eval3d"])
def test_gaussians_that_are_not_finite_change_no_gradient(backend, kind):
    """They are not rendered, and used to make the gradients of the cameras NaN."""
    render = rasterization_2dgs if kind == "2dgs" else rasterization
    kw = {"with_ut": kind.startswith("ut"), "with_eval3d": kind == "ut+eval3d"}
    kw |= {"rasterize_mode": "antialiased"} if kind == "antialiased" else {}
    kw = {} if kind == "2dgs" else kw
    scene, rng = _scene(), np.random.default_rng(1)
    scene["colors"] = 0.3 * rng.normal(size=(N, 4, 3)).astype(np.float32)
    scene["opacities"][0] = 0.0
    scene["means"][0] = 0.0  # in front of a camera, where the covariance is diagonal
    weights = jnp.asarray(rng.normal(size=(C, H, W, 4)).astype(np.float32))

    def loss(params):
        scene_kw = {**scene, **params, "sh_degree": 1, "render_mode": "RGB+D", "packed": False}
        return jnp.sum(render(**scene_kw, **kw)[0] * weights)

    grad = jax.jit(jax.grad(loss))
    params = {k: jnp.asarray(v) for k, v in scene.items() if isinstance(v, np.ndarray)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # with_ut without Eval3D has no GPU gradients
        want = grad(params)
        bad = [("means", np.nan), ("means", np.inf), ("quats", np.nan), ("scales", np.nan)]
        bad += [("scales", 1e20), ("scales", 1e12)] if kind in ("classic", "antialiased") else []
        for name, value in bad:
            got = grad({**params, name: params[name].at[0].set(value)})
            for key in got:
                assert np.all(np.isfinite(got[key])), (name, value, key)
                shared = slice(None) if key in ("viewmats", "Ks") else slice(1, None)
                # On a GPU, the order of additions varies. It changes the UT gradients of the pure
                # JAX backend by up to 2e-5 of the largest one, also with the same inputs.
                atol = 1e-4 * np.abs(want[key][shared]).max()
                np.testing.assert_allclose(
                    got[key][shared], want[key][shared], atol=atol, err_msg=name
                )


@pytest.mark.parametrize("render", [rasterization_inria_wrapper, rasterization_2dgs_inria_wrapper])
def test_inria_wrappers_accept_packed(render):
    want = render(**_scene())[0]
    for packed in (False, True):
        np.testing.assert_allclose(render(**_scene(), packed=packed)[0], want, atol=1e-6)


def test_distributed_rendering_needs_the_mapped_axis():
    """A wrong or missing axis name used to render each device's own Gaussians only."""
    script = """
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
from splatax import rasterization

n = 8
arrays = (
    jnp.tile(jnp.array([[0.0, 0.0, 3.0]]), (n, 1)),
    jnp.tile(jnp.array([[1.0, 0.0, 0.0, 0.0]]), (n, 1)),
    jnp.full((n, 3), 0.1),
    jnp.full((n,), 0.5),
    jnp.full((n, 3), 0.5),
    jnp.tile(jnp.eye(4), (2, 1, 1)),
    jnp.tile(jnp.array([[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]]), (2, 1, 1)),
)

def render(axis):
    return jax.jit(
        jax.shard_map(
            lambda *a: rasterization(
                *a, 16, 16, packed=False, distributed=True, distributed_axis_name=axis
            )[0],
            mesh=Mesh(jax.devices(), ("gpus",)),
            in_specs=P("gpus"),
            out_specs=P("gpus"),
        )
    )(*arrays)

for axis in ("dp", None):  # a wrong name, and none although no usual name is mapped
    try:
        render(axis)
    except ValueError as e:
        assert "distributed_axis_name" in str(e), e
    else:
        raise AssertionError(f"axis {axis!r} was accepted")
single = rasterization(*arrays, 16, 16, packed=False)[0]
assert jnp.allclose(render("gpus"), single, atol=1e-5)
# Without a mapped axis there is one device, which holds the whole scene.
assert jnp.allclose(
    rasterization(*arrays, 16, 16, packed=False, distributed=True)[0], single, atol=1e-6
)
print("AXIS_OK")
"""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert "AXIS_OK" in proc.stdout, proc.stderr
