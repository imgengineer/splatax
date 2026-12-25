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
from splatax._src.cameras import FThetaCameraDistortionParameters, RollingShutterType
from splatax._src.ops.projection import project_3dgut
from splatax._src.rendering.gaussians_2d import rasterization_2dgs
from splatax._src.rendering.gaussians_3d import rasterization
from splatax.train._loss import LossConfig, image_loss
from splatax.train._step_types import TrainBatch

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


def _render(fn, ref: dict, params: dict, height: int = 40, width: int = 48, **kw):
    args = (params[k] for k in _PARAMS)
    return fn(*args, ref["viewmats"], ref["Ks"], width, height, sh_degree=0, packed=False, **kw)


@pytest.mark.parametrize("tile_size", [16, 8])  # fused and generic kernels
def test_2dgs_matches_gsplat(backend, tile_size):
    """Image, gradients and the statistic that decides which surfels are densified.

    Half of the surfels are smaller than a pixel. gsplat renders them with a low-pass filter and
    leaves them out of the statistic.
    """
    ref = _section("surfels")

    def loss(params, carrier):
        out = _render(
            rasterization_2dgs, ref, params, tile_size=tile_size, gradient_2dgs_carrier=carrier
        )
        return jnp.sum(out[0] * ref["weight"]), out[0]

    params = {k: jnp.asarray(ref[k]) for k in _PARAMS}
    carrier = jnp.zeros((1, len(ref["means"]), 2), dtype=jnp.float32)
    (_, image), (grads, statistic) = jax.jit(
        jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
    )(params, carrier)
    want = _section(f"surfels/tile{tile_size}")
    np.testing.assert_allclose(image, want["image"], atol=2e-5)
    for name in _PARAMS:
        assert _rel_l2(grads[name], want[f"grad_{name}"]) < 1e-4, name
    assert np.mean(np.all(want["statistic"] == 0.0, axis=-1)) > 0.4
    assert _rel_l2(statistic, want["statistic"]) < 1e-4


@pytest.mark.parametrize("depth", ["expected", "accumulated"])
@pytest.mark.parametrize("fused", [False, True])
def test_2dgs_normal_loss_matches_gsplat(backend, fused, depth):
    """The Trainer's normal loss and its gradient, which also flows through the depth normals."""
    if fused and backend == "jax":
        pytest.skip("the pure JAX backend has no fused geometry loss")
    ref = _section("normal_loss")
    # With a target equal to the image, 1 - SSIM and its gradient vanish. Only the normal loss is left.
    cfg = LossConfig(ssim_lambda=1.0, opacity_reg=0.0, scale_reg=0.0, normal_loss_depth=depth)

    def loss(params):
        out = _render(
            rasterization_2dgs,
            ref,
            params,
            render_mode=cfg.geometry_render_mode,
            distloss=True,
            _camera_space_normals=True,
            _skip_depth_normal=fused,
        )
        target = jax.lax.stop_gradient(out[0][..., :3])
        return image_loss(
            out,
            TrainBatch(jnp.asarray(ref["viewmats"]), jnp.asarray(ref["Ks"]), target),
            cfg,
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
    "camera,model,kw",
    [
        ("pinhole", "pinhole", {}),
        ("shutter", "pinhole", {"rolling_shutter": RollingShutterType.ROLLING_TOP_TO_BOTTOM}),
        ("distorted", "pinhole", {}),
        ("ortho", "ortho", {}),
        ("fisheye", "fisheye", {}),
        (
            "ftheta",
            "ftheta",
            {
                "ftheta_coeffs": FThetaCameraDistortionParameters(
                    reference_poly=1,
                    angle_to_pixeldist_poly=[0, 25, 0, -2, 0, 0],
                    max_angle=0.5,
                    linear_cde=[1.01, 0.01, 0.02],
                )
            },
        ),
    ],
)
def test_unscented_projection_matches_gsplat(backend, camera, model, kw):
    """Gaussians across the image border have sigma points on both sides of the culling margin."""
    ref, want = _section("unscented"), _section(f"unscented/{camera}")
    kw = kw | {k: jnp.asarray(v) for k, v in want.items() if k not in ("radii", "means2d")}
    params = {k: jnp.asarray(ref[k]) for k in ("means", "quats", "scales", "viewmats", "Ks")}
    radii, means2d, *_ = project_3dgut(
        **{**params, **kw}, opacities=None, width=48, height=40, camera_model=model
    )
    np.testing.assert_allclose(radii, want["radii"], atol=1, rtol=1e-2)
    visible = np.all(want["radii"] > 0, axis=-1)
    np.testing.assert_array_equal(np.all(np.asarray(radii) > 0, axis=-1), visible)
    np.testing.assert_allclose(means2d[visible], want["means2d"][visible], atol=5e-3)


def test_3dgut_image_matches_gsplat(backend):
    ref = _section("unscented")
    params = {k: jnp.asarray(ref[k]) for k in _PARAMS}
    image, *_ = _render(rasterization, ref, params, with_ut=True, with_eval3d=True)
    np.testing.assert_allclose(image, ref["image"], atol=2e-3)
