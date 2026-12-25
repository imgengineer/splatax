# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Render a Gaussian scene from multiple viewpoints with packed Gaussians.

Loads a PLY file or an ``.npz`` file with the parameters, or makes up a scene, packs it with
:func:`splatax.inference.pack` (spherical harmonics of degree 3 can be compressed to 32 or 16 bytes),
and compares :func:`splatax.inference.render` with :func:`splatax.render`.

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
from PIL import Image

from splatax import Cameras, Gaussians, RenderConfig, inference, render
from splatax.io import load_ply


def _make_synthetic_scene(
    num_gaussians: int = 2000, sh_degree: int = 3, seed: int = 42
) -> Gaussians:
    """Build a colorful synthetic 3D Gaussian scene for zero-setup inference demos."""
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(seed), 5)
    return Gaussians(
        means=jax.random.uniform(k1, (num_gaussians, 3), minval=-1.2, maxval=1.2),
        quats=jax.random.normal(k2, (num_gaussians, 4)),
        log_scales=jnp.log(jax.random.uniform(k3, (num_gaussians, 3), minval=0.02, maxval=0.08)),
        logit_opacities=jax.scipy.special.logit(
            jax.random.uniform(k4, (num_gaussians,), minval=0.3, maxval=0.95)
        ),
        sh0=jax.random.normal(k5, (num_gaussians, 1, 3)) * 0.5,
        shN=jax.random.normal(k5, (num_gaussians, (sh_degree + 1) ** 2 - 1, 3)) * 0.1,
    )


def load_gaussians(ply_path: Path | None, ckpt_path: Path | None) -> Gaussians:
    """Load a PLY file or the parameters in an ``.npz`` file, or make up a scene."""
    if ply_path is not None:
        return load_ply(ply_path)
    if ckpt_path is None:
        return _make_synthetic_scene()
    data = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in np.load(ckpt_path).items()}
    if "colors" in data:  # all spherical harmonics in one array
        data["sh0"], data["shN"] = data["colors"][:, :1], data["colors"][:, 1:]
    names = ("means", "quats", "scales", "opacities", "sh0", "shN")
    return Gaussians(*(data[name] for name in names))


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
        cams.append((f"orbit_{i:02d}", Cameras(viewmat[None], K[None], width, height)))
    return cams


def run_inference_demo(
    ply: Path | None = None,
    ckpt: Path | None = None,
    output_dir: Path | None = None,
    width: int = 320,
    height: int = 240,
    num_views: int = 4,
    sh_compression: str = "32b",
) -> dict[str, float]:
    """Render the scene with full and with reduced precision and return quality/speed metrics."""
    gaussians = load_gaussians(ply, ckpt)
    n, sh_degree = gaussians.num_gaussians, min(gaussians.sh_degree, 3)
    packed = inference.pack(
        gaussians,
        sh_degree=sh_degree,
        sh_compression=sh_compression if sh_degree == 3 else "none",
    )
    sh_bytes = packed.colors.nbytes
    if packed.sh_scales is not None:
        sh_bytes += packed.sh_scales.nbytes
    print(
        f"Loaded {n} Gaussians (sh_degree={sh_degree}, sh_compression={packed.sh_compression}, "
        f"SH payload={sh_bytes / max(n, 1):.1f} B/Gaussian)"
    )

    cams = _orbit_cameras(num_views, width, height)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    psnrs: list[float] = []
    t0 = time.perf_counter()
    for name, cameras in cams:
        reference = render(gaussians, cameras, RenderConfig(sh_degree=sh_degree)).rgb[0]
        rgbt = inference.render(packed, cameras).rgbt[0].astype(jnp.float32)
        inf_rgb = rgbt[..., :3]
        mse = float(jnp.mean((jnp.clip(reference, 0.0, 1.0) - jnp.clip(inf_rgb, 0.0, 1.0)) ** 2))
        psnr = -10.0 * math.log10(max(mse, 1e-10))
        psnrs.append(psnr)

        if output_dir is not None:
            rgb_u8 = np.clip(np.asarray(inf_rgb) * 255.0, 0, 255).astype(np.uint8)
            alpha_u8 = np.clip((1.0 - np.asarray(rgbt[..., 3])) * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(rgb_u8).save(output_dir / f"{name}.png")
            Image.fromarray(alpha_u8).save(output_dir / f"{name}_alpha.png")

    elapsed = time.perf_counter() - t0
    mean_psnr = float(np.mean(psnrs)) if psnrs else 0.0
    print(f"Rendered {num_views} views in {elapsed:.3f}s | Mean PSNR vs FP32: {mean_psnr:.2f} dB")
    return {
        "mean_psnr": mean_psnr,
        "elapsed_s": elapsed,
        "sh_bytes_per_gaussian": sh_bytes / max(n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a scene with packed Gaussians.")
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
