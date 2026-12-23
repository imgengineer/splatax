# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Write ``reference_gsplat.npz``, the gsplat values that ``test_gsplat_reference.py`` checks.

Needs a CUDA GPU and gsplat 1.6.0 (commit 512d366), which splatax itself does not depend on::

    python tests/data/make_gsplat_reference.py

The file holds the inputs next to the outputs, so the tests do not depend on a random generator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization, rasterization_2dgs
from gsplat.cuda._wrapper import (
    FThetaCameraDistortionParameters,
    RollingShutterType,
    fully_fused_projection_with_ut,
)

WIDTH, HEIGHT, FOCAL = 48, 40, 45.0
PARAMS = ("means", "quats", "scales", "opacities", "colors")


def _camera() -> dict[str, np.ndarray]:
    a, b = 0.4, 0.1
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    view = np.eye(4)
    view[:3, :3] = rz @ rx
    K = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]])
    return {"viewmats": view[None], "Ks": K[None]}


def _gaussians(rng, n: int, size_px, z_range, opacity, margin: float = 1.0) -> dict:
    """Random Gaussians whose standard deviation covers ``size_px`` pixels."""
    cam = _camera()
    z = rng.uniform(*z_range, n)
    half = np.array([WIDTH, HEIGHT]) / (2 * FOCAL) * margin
    pts = np.stack(
        [rng.uniform(-half[0], half[0], n) * z, rng.uniform(-half[1], half[1], n) * z, z], 1
    )
    quats = rng.normal(size=(n, 4))
    return {
        "means": pts @ cam["viewmats"][0, :3, :3],
        "quats": quats / np.linalg.norm(quats, axis=1, keepdims=True),
        "scales": size_px[:, None] * z[:, None] / FOCAL * rng.uniform(0.5, 1.0, (n, 3)),
        "opacities": rng.uniform(*opacity, n),
        "colors": rng.uniform(-1.5, 1.5, (n, 1, 3)),
        **cam,
    }


def _tensors(scene: dict) -> dict[str, torch.Tensor]:
    out = {k: torch.tensor(v, dtype=torch.float32, device="cuda") for k, v in scene.items()}
    for k in PARAMS:
        out[k].requires_grad_(True)
    return out


def _render(fn, t: dict, **kw):
    args = (t[k] for k in (*PARAMS, "viewmats", "Ks"))
    return fn(*args, width=WIDTH, height=HEIGHT, sh_degree=0, packed=False, **kw)


def _grads(t: dict) -> dict[str, torch.Tensor]:
    return {f"grad_{k}": t[k].grad for k in PARAMS if t[k].grad is not None}


def surfels(rng) -> dict:
    """2DGS image, gradients and densification statistic for surfels from 0.1 to 10 pixels."""
    scene = _gaussians(rng, 300, 10 ** rng.uniform(-1, 1, 300), (3, 8), (0.1, 0.6))
    scene["weight"] = rng.normal(size=(1, HEIGHT, WIDTH, 3))
    result = {}
    for tile_size in (16, 8):
        t = _tensors(scene)
        out = _render(rasterization_2dgs, t, tile_size=tile_size)
        out[-1]["gradient_2dgs"].retain_grad()
        (out[0] * t["weight"]).sum().backward()
        values = {"image": out[0], "statistic": out[-1]["gradient_2dgs"].grad, **_grads(t)}
        result |= {f"tile{tile_size}/{k}": v for k, v in values.items()}
    return {**t, **result}


def normal_loss(rng) -> dict:
    """Normal consistency loss of ``examples/simple_trainer_2dgs.py`` with both kinds of depth."""
    front = _gaussians(rng, 80, rng.uniform(1.5, 5, 80), (3, 5), (0.2, 0.9))
    # Large, half-transparent surfels behind them cover every pixel (gsplat's gradient is NaN where
    # nothing is hit) and let alpha vary, which is where the two kinds of depth differ.
    back = _gaussians(rng, 40, rng.uniform(8, 16, 40), (6, 7), (0.1, 0.4), margin=1.4)
    back["quats"][:, 0], back["quats"][:, 1:] = 1.0, 0.25 * back["quats"][:, 1:]
    scene = {k: np.concatenate([front[k], back[k]]) if k in PARAMS else front[k] for k in front}
    result = {}
    for name, mode in (("accumulated", "RGB+D"), ("expected", "RGB+ED")):
        t = _tensors(scene)
        _, alphas, normals, normals_from_depth, *_ = _render(
            rasterization_2dgs, t, render_mode=mode
        )
        normals_from_depth = normals_from_depth.reshape(1, HEIGHT, WIDTH, 3) * alphas.detach()
        loss = (1 - (normals * normals_from_depth).sum(dim=-1)).mean()
        loss.backward()
        result |= {f"{name}/{k}": v for k, v in {"loss": loss, **_grads(t)}.items()}
        if name == "expected":
            result |= {**t, "normals": normals, "alphas": alphas}
    return result


def unscented(rng) -> dict:
    """3DGUT projection of Gaussians inside, across and outside the image border."""
    scene = _gaussians(rng, 200, 10 ** rng.uniform(-0.5, 1.2, 200), (2, 6), (0.2, 0.9), margin=1.5)
    end_of_exposure = scene["viewmats"].copy()
    end_of_exposure[0, :3, 3] = (0.3, -0.2, 0.1)
    off_center = [[[25, 0, 8], [0, 25, 8], [0, 0, 1]]]
    cameras = {
        "pinhole": {},
        "shutter": {"viewmats_rs": end_of_exposure},
        "distorted": {
            "radial_coeffs": [[0.1, -0.05, 0.02, 0.03, 0.01, 0.005]],
            "tangential_coeffs": [[0.004, -0.003]],
            "thin_prism_coeffs": [[0.002, 0.001, -0.002, 0.003]],
        },
        "ortho": {"Ks": [[[8, 0, 24], [0, 8, 20], [0, 0, 1]]]},
        "fisheye": {"Ks": off_center, "radial_coeffs": [[0.05, -0.02, 0.01, 0.002]]},
        "ftheta": {"Ks": off_center},
    }
    t = _tensors(scene)
    result = {**t, "image": _render(rasterization, t, with_ut=True, with_eval3d=True)[0]}
    for name, kw in cameras.items():
        kw = {k: torch.tensor(v, dtype=torch.float32, device="cuda") for k, v in kw.items()}
        result |= {f"{name}/{k}": v for k, v in kw.items()}
        kw = {"Ks": t["Ks"], "camera_model": "pinhole", **kw}
        # What is not an array is repeated in the test.
        if name == "shutter":
            kw["rolling_shutter"] = RollingShutterType.ROLLING_TOP_TO_BOTTOM
        if name in ("ortho", "fisheye", "ftheta"):
            kw["camera_model"] = name
        if name == "ftheta":
            kw["ftheta_coeffs"] = FThetaCameraDistortionParameters(
                reference_poly=1,
                angle_to_pixeldist_poly=[0, 25, 0, -2, 0, 0],
                max_angle=0.5,
                linear_cde=[1.01, 0.01, 0.02],
            )
        # No opacities: gsplat would shrink the radii by the opacity compensation, unlike splatax.
        means, quats, scales = (t[k].detach() for k in ("means", "quats", "scales"))
        radii, means2d, *_ = fully_fused_projection_with_ut(
            means, quats, scales, None, t["viewmats"], width=WIDTH, height=HEIGHT, **kw
        )
        result |= {f"{name}/radii": radii, f"{name}/means2d": means2d}
    return result


def main() -> None:
    arrays = {}
    for seed, section in enumerate((surfels, normal_loss, unscented)):
        for name, value in section(np.random.default_rng(seed)).items():
            value = value.detach().cpu().numpy()
            assert np.isfinite(value).all(), f"{section.__name__}/{name}"
            arrays[f"{section.__name__}/{name}"] = value
    np.savez_compressed(Path(__file__).with_name("reference_gsplat.npz"), **arrays)


if __name__ == "__main__":
    main()
