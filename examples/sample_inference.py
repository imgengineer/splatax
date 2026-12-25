# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Render a Gaussian scene from multiple viewpoints using Stage + GaussianInferenceRenderer.

Demonstrates:
1. Loading a PLY file, ``.npz`` checkpoint, or built-in synthetic test scene into
   :class:`splatax.scene.GaussianScene` + :class:`splatax.stage.Stage`.
2. Packing into :class:`splatax.GaussianInferenceScene` with SH3
   compression modes (``"none"``, ``"32b"``, ``"16b"``) and rendering with
   :class:`splatax.GaussianInferenceRenderer`.

Usage:
    uv run python examples/sample_inference.py --output_dir results/inference_demo
    uv run python examples/sample_inference.py --ply model.ply --sh_compression 32b
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from PIL import Image

from splatax._src.rendering.gaussians_3d import rasterization
from splatax._src.rendering.inference_renderer import GaussianInferenceRenderer
from splatax._src.scene.gaussian_scene import GaussianScene
from splatax._src.scene.inference_scene import GaussianInferenceScene
from splatax.io import load_ply_to_splats


def _make_synthetic_scene(num_gaussians: int = 2000, sh_degree: int = 3, seed: int = 42):
    """Build a colorful synthetic 3D Gaussian scene for zero-setup inference demos."""
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    means = jax.random.uniform(k1, (num_gaussians, 3), minval=-1.2, maxval=1.2)
    quats = jax.random.normal(k2, (num_gaussians, 4))
    quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    scales = jnp.log(jax.random.uniform(k3, (num_gaussians, 3), minval=0.02, maxval=0.08))
    opacities = jax.scipy.special.logit(
        jax.random.uniform(k4, (num_gaussians,), minval=0.3, maxval=0.95)
    )
    num_bases = (sh_degree + 1) ** 2
    sh0 = jax.random.normal(k5, (num_gaussians, 1, 3)) * 0.5
    shN = jax.random.normal(k5, (num_gaussians, num_bases - 1, 3)) * 0.1

    splats = {
        "means": nnx.Param(means),
        "quats": nnx.Param(quats),
        "scales": nnx.Param(scales),
        "opacities": nnx.Param(opacities),
        "sh0": nnx.Param(sh0),
        "shN": nnx.Param(shN),
    }
    return GaussianScene.from_splats(splats, id="synthetic_scene"), sh_degree


def load_scene(ply_path: Path | None, ckpt_path: Path | None) -> tuple[GaussianScene, int]:
    """Load a :class:`GaussianScene` from ``.ply``, ``.npz`` checkpoint, or synthetic fallback."""
    if ply_path is not None:
        raw = load_ply_to_splats(ply_path)
    elif ckpt_path is not None:
        data = np.load(ckpt_path)
        raw = {k: jnp.asarray(data[k]) for k in data.files}
    else:
        return _make_synthetic_scene()

    splats = {k: nnx.Param(jnp.asarray(v, dtype=jnp.float32)) for k, v in raw.items()}
    sh_degree = 0
    if "shN" in raw:
        sh_degree = math.isqrt(int(raw["shN"].shape[1]) + 1) - 1
    elif "colors" in raw and raw["colors"].ndim == 3:
        sh_degree = math.isqrt(int(raw["colors"].shape[1])) - 1
    return GaussianScene.from_splats(splats, id="loaded_scene"), sh_degree


def _orbit_cameras(num_views: int, width: int, height: int, radius: float = 4.0):
    """Generate a ring of pinhole cameras looking at the origin."""
    focal = 0.8 * float(width)
    K = jnp.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )
    cams = []
    for i in range(num_views):
        az = 2.0 * math.pi * i / max(num_views, 1)
        eye = np.array([radius * math.sin(az), 0.3, radius * math.cos(az)], dtype=np.float32)
        forward = -eye / np.linalg.norm(eye)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        cam_up = np.cross(right, forward)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = -cam_up
        c2w[:3, 2] = forward
        c2w[:3, 3] = eye
        viewmat = jnp.asarray(np.linalg.inv(c2w), dtype=jnp.float32)
        cams.append((f"orbit_{i:02d}", viewmat, K))
    return cams


def _render(*, splats, viewmat, K, width, height, sh_degree):
    means = splats["means"].get_value()
    quats = splats["quats"].get_value()
    scales = jnp.exp(splats["scales"].get_value())
    opacities = jax.nn.sigmoid(splats["opacities"].get_value())
    if "colors" in splats:
        colors = splats["colors"].get_value()
    else:
        colors = jnp.concatenate([splats["sh0"].get_value(), splats["shN"].get_value()], axis=1)
    return rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=sh_degree,
        packed=False,
    )


def run_inference_demo(
    ply: Path | None = None,
    ckpt: Path | None = None,
    output_dir: Path | None = None,
    width: int = 320,
    height: int = 240,
    num_views: int = 4,
    sh_compression: str = "32b",
) -> dict[str, float]:
    """Run the GaussianInferenceRenderer demo and return quality/speed metrics."""
    scene, sh_degree = load_scene(ply, ckpt)

    inf_scene = GaussianInferenceScene.from_gaussian_scene(
        scene,
        id="inference_scene",
        sh_compression=sh_compression if sh_degree == 3 else "none",
    )
    renderer = GaussianInferenceRenderer(inf_scene)

    sh_bytes = (
        int(renderer._sh_compressed[0].nbytes + renderer._sh_compressed[1].nbytes)
        if renderer._sh_compressed is not None
        else int(inf_scene.colors_packed.nbytes)
    )
    print(
        f"Loaded {scene.num_gaussians()} Gaussians (sh_degree={sh_degree}, "
        f"sh_compression={inf_scene.sh_compression_mode.value}, "
        f"SH payload={sh_bytes / max(scene.num_gaussians(), 1):.1f} B/Gaussian)"
    )

    cams = _orbit_cameras(num_views, width, height)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    psnrs: list[float] = []
    t0 = time.perf_counter()
    for name, viewmat, K in cams:
        ref_rgb, _ref_alpha, _ = _render(
            splats=scene.splats,
            viewmat=viewmat,
            K=K,
            width=width,
            height=height,
            sh_degree=sh_degree,
        )
        ret = renderer.render(
            viewmat=viewmat,
            K=K,
            width=width,
            height=height,
            sh_degree=sh_degree,
        )
        rgbt = ret.frame[0].astype(jnp.float32)
        inf_rgb = rgbt[..., :3]
        mse = float(jnp.mean((jnp.clip(ref_rgb[0], 0.0, 1.0) - jnp.clip(inf_rgb, 0.0, 1.0)) ** 2))
        psnr = -10.0 * math.log10(max(mse, 1e-10))
        psnrs.append(psnr)

        if output_dir is not None:
            rgb_u8 = np.clip(np.asarray(inf_rgb) * 255.0, 0, 255).astype(np.uint8)
            alpha_u8 = np.clip((1.0 - np.asarray(rgbt[..., 3])) * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(rgb_u8).save(output_dir / f"{name}.png")
            Image.fromarray(alpha_u8).save(output_dir / f"{name}_alpha.png")

    elapsed = time.perf_counter() - t0
    renderer.release()
    mean_psnr = float(np.mean(psnrs)) if psnrs else 0.0
    print(
        f"Rendered {num_views} views in {elapsed:.3f}s | "
        f"Mean PSNR vs FP32 Stage: {mean_psnr:.2f} dB"
    )
    return {
        "mean_psnr": mean_psnr,
        "elapsed_s": elapsed,
        "sh_bytes_per_gaussian": sh_bytes / max(scene.num_gaussians(), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a scene with Stage & InferenceRenderer.")
    parser.add_argument("--ply", type=Path, default=None, help="Path to Gaussian .ply file")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to .npz checkpoint")
    parser.add_argument("--output_dir", type=Path, default=Path("results/inference"))
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--num_views", type=int, default=4)
    parser.add_argument("--sh_compression", choices=["none", "32b", "16b"], default="32b")
    args = parser.parse_args()

    run_inference_demo(
        ply=args.ply,
        ckpt=args.ckpt,
        output_dir=args.output_dir,
        width=args.width,
        height=args.height,
        num_views=args.num_views,
        sh_compression=args.sh_compression,
    )


if __name__ == "__main__":
    main()
