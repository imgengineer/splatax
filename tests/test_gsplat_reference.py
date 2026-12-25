# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Every backend against values computed by gsplat 1.6.0 (``data/make_gsplat_reference.py``)."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env, _rel_l2
from splatax import ActivatedGaussians, RenderConfig, ops, render
from splatax.cameras import Cameras, FThetaLens, FThetaPolynomialType, ShutterType
from splatax.rendering._common import StepOptions
from splatax.rendering._gaussians_2d import render_2d
from splatax.train import Batch, TrainConfig
from splatax.train._loss import image_loss, loss_config

_REFERENCE = np.load(Path(__file__).parent / "data" / "reference_gsplat.npz")
_PARAMS = ("means", "quats", "scales", "opacities", "colors")


@pytest.fixture(
    params=[
        "jax",
        pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
        pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
    ]
)
def backend(request):
    with _backend_env(request.param):
        yield request.param


def _section(name: str) -> dict[str, np.ndarray]:
    return {k[len(name) + 1 :]: v for k, v in _REFERENCE.items() if k.startswith(name + "/")}


def _splats(params: dict) -> ActivatedGaussians:
    means, quats, scales, opacities, colors = (params[k] for k in _PARAMS)
    return ActivatedGaussians(means, quats, scales, opacities, colors, colors[:, :0])


def _cameras(ref: dict, **lens) -> Cameras:
    return Cameras(jnp.asarray(ref["viewmats"]), jnp.asarray(ref["Ks"]), 48, 40, **lens)


@pytest.mark.parametrize("tile_size", [16, 8])  # fused and generic kernels
def test_2dgs_matches_gsplat(backend, tile_size):
    """Image, gradients and the statistic that decides which surfels are densified.

    Half of the surfels are smaller than a pixel. gsplat renders them with a low-pass filter and
    leaves them out of the statistic.
    """
    ref = _section("surfels")
    config = RenderConfig(method="2dgs", tile_size=tile_size)

    def loss(params, perturbation):
        out = render(_splats(params), _cameras(ref), config, means2d_perturbation=perturbation)
        return jnp.sum(out.rgb * ref["weight"]), out.rgb

    params = {k: jnp.asarray(ref[k]) for k in _PARAMS}
    perturbation = jnp.zeros((1, len(ref["means"]), 2), dtype=jnp.float32)
    (_, image), (grads, statistic) = jax.jit(
        jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
    )(params, perturbation)
    want = _section(f"surfels/tile{tile_size}")
    np.testing.assert_allclose(image, want["image"], atol=2e-5)
    for name in _PARAMS:
        assert _rel_l2(grads[name], want[f"grad_{name}"]) < 1e-4, name
    assert np.mean(np.all(want["statistic"] == 0.0, axis=-1)) > 0.4
    assert _rel_l2(statistic, want["statistic"]) < 1e-4


@pytest.mark.parametrize("depth", ["expected", "accumulated"])
@pytest.mark.parametrize("fused", [False, True])
def test_2dgs_normal_loss_matches_gsplat(backend, fused, depth):
    """The normal loss of training and its gradient, which also flows through the depth normals."""
    if fused and backend == "jax":
        pytest.skip("the pure JAX backend has no fused geometry loss")
    ref = _section("normal_loss")
    # With a target equal to the image, 1 - SSIM and its gradient vanish. Only the normal loss is left.
    settings = TrainConfig(ssim_lambda=1.0, normal_loss_depth=depth)
    config = RenderConfig(method="2dgs", depth=depth, normals=True, distortion=True)
    options = StepOptions(camera_space_normals=True, depth_normals=not fused, raw_depth=fused)

    def loss(params):
        cameras = _cameras(ref)
        out = render_2d(_splats(params), cameras, config, options=options)
        target = jax.lax.stop_gradient(out.image[..., :3])
        return image_loss(
            out,
            Batch(cameras, target),
            loss_config(settings, 1.0, has_depth=False),
            post_params=None,
            geometry_weights=(1.0, 0.0),
            geometry_backend=backend if fused else None,
        )

    value, grads = jax.jit(jax.value_and_grad(loss))({k: jnp.asarray(ref[k]) for k in _PARAMS})
    want = _section(f"normal_loss/{depth}")
    np.testing.assert_allclose(value, want["loss"], rtol=1e-5)
    for name in _PARAMS:
        np.testing.assert_allclose(
            grads[name], want[f"grad_{name}"], atol=1e-3 * np.abs(want["grad_means"]).max()
        )


@pytest.mark.parametrize(
    "camera,lens",
    [
        ("pinhole", {}),
        ("shutter", {"shutter": ShutterType.ROLLING_TOP_TO_BOTTOM}),
        ("distorted", {}),
        ("ortho", {"model": "ortho"}),
        ("fisheye", {"model": "fisheye"}),
        (
            "ftheta",
            {
                "model": "ftheta",
                "ftheta": FThetaLens(
                    reference_poly=FThetaPolynomialType.ANGLE_TO_PIXELDIST,
                    pixeldist_to_angle_poly=(0, 0, 0, 0, 0, 0),
                    angle_to_pixeldist_poly=(0, 25, 0, -2, 0, 0),
                    max_angle=0.5,
                    linear_cde=(1.01, 0.01, 0.02),
                ),
            },
        ),
    ],
)
def test_unscented_projection_matches_gsplat(backend, camera, lens):
    """Gaussians across the image border have sigma points on both sides of the culling margin."""
    ref, want = _section("unscented"), _section(f"unscented/{camera}")
    names = {"viewmats_rs": "viewmats_end"}
    lens = lens | {
        names.get(k, k): jnp.asarray(v)
        for k, v in want.items()
        if k not in ("radii", "means2d", "Ks")
    }
    cameras = _cameras({"viewmats": ref["viewmats"], "Ks": want.get("Ks", ref["Ks"])}, **lens)
    p = ops.project_3dgut(*(jnp.asarray(ref[k]) for k in ("means", "quats", "scales")), cameras)
    np.testing.assert_allclose(p.radii, want["radii"], atol=1, rtol=1e-2)
    visible = np.all(want["radii"] > 0, axis=-1)
    np.testing.assert_array_equal(np.all(np.asarray(p.radii) > 0, axis=-1), visible)
    np.testing.assert_allclose(p.means2d[visible], want["means2d"][visible], atol=5e-3)


def test_3dgut_image_matches_gsplat(backend):
    ref = _section("unscented")
    splats = _splats({k: jnp.asarray(ref[k]) for k in _PARAMS})
    image = render(splats, _cameras(ref), RenderConfig(method="3dgut")).rgb
    np.testing.assert_allclose(image, ref["image"], atol=2e-3)
