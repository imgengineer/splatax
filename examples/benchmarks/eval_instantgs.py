# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Score InstantGS renders and the same model rendered by splatax on the same test views.

Run after InstantGS train.py with --eval and render.py with the default image format.
For example, with pretrained LPIPS weights installed for splatax, run

    python examples/benchmarks/eval_instantgs.py output/counter --output counter.json

Optionally pass --splatax-ply to score a second model in the original COLMAP coordinate
system. Use the same images, resolution and every eighth view for validation in both runs.
Compare the entries ending in _u8 with instantgs_png to give both renderers 8-bit precision.
The other PLY entries use floating-point images as in splatax.train.evaluate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from PIL import Image

from splatax import io, render
from splatax.data import load_colmap_images
from splatax.metrics import LPIPS, compute_image_metrics


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def compare(model: Path, lpips: LPIPS, splatax_ply: Path | None = None) -> dict:
    """Evaluate both renderers with one metric implementation and verify each reference image."""
    config = json.loads((model / "config.json").read_text())
    if not config["eval"]:
        raise ValueError("InstantGS must train with --eval to leave out every eighth view.")
    step = config["iterations"]
    test = model / "test" / f"ours_{step}"
    frames = load_colmap_images(
        config["source_path"], config["images"], resolution=config["resolution"]
    )[::8]
    names = [f"{i:05d}.png" for i in range(len(frames))]
    for folder in ("gt", "renders"):
        if not frames or sorted(p.name for p in (test / folder).glob("*.png")) != names:
            raise ValueError(
                f"Expected {len(frames)} numbered validation images in {test / folder}"
            )

    ply = model / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
    models = {"instantgs_ply": io.load_ply(ply)}
    if splatax_ply is not None:
        models["splatax_ply"] = io.load_ply(splatax_ply)
    background = jnp.ones(3, jnp.float32) if config["white_background"] else None
    scores: dict[str, list[dict[str, float]]] = {key: [] for key in ("instantgs_png", *models)}
    for key in models:
        scores[f"{key}_u8"] = []
    for name, frame in zip(names, frames, strict=True):
        gt = _rgb(test / "gt" / name)
        if not np.array_equal(gt, frame.load_rgb()):
            raise ValueError(
                f"Reference {name} differs from {frame.image_path}. Check the split and resolution."
            )
        pixels = _rgb(test / "renders" / name)
        if pixels.shape != gt.shape:
            raise ValueError(
                f"Render {name} has shape {pixels.shape}, expected {gt.shape} from the reference."
            )
        target = jnp.asarray(gt, jnp.float32) / 255
        native = jnp.asarray(pixels, jnp.float32) / 255
        scores["instantgs_png"].append(compute_image_metrics(native, target, lpips_fn=lpips))
        camera = frame.camera.to_cameras()
        for key, gaussians in models.items():
            out = render(gaussians, camera, background=background)
            assert out.rgb is not None
            rgb = jnp.clip(out.rgb[0], 0, 1)
            scores[key].append(compute_image_metrics(rgb, target, lpips_fn=lpips))
            rounded = jnp.floor(rgb * 255 + 0.5) / 255
            scores[f"{key}_u8"].append(compute_image_metrics(rounded, target, lpips_fn=lpips))

    return {
        "source": config["source_path"],
        "images": config["images"],
        "resolution": config["resolution"],
        "instantgs_iterations": step,
        "num_frames": len(frames),
        "lpips_net": lpips.net,
        "lpips_backend": lpips.backend_name,
        "num_gaussians": {key: len(g.means) for key, g in models.items()},
        "metrics": {
            key: {m: float(np.mean([row[m] for row in rows])) for m in rows[0]}
            for key, rows in scores.items()
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="InstantGS output directory")
    parser.add_argument("--splatax-ply", type=Path, help="Optional unnormalized splatax model")
    parser.add_argument("--lpips-net", choices=("alex", "vgg"), default="alex")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    lpips = LPIPS(args.lpips_net, backend="pretrained")
    result = compare(args.model, lpips, args.splatax_ply)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
