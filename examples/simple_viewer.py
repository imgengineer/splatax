# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Interactive Viser viewer for 3DGS, 2DGS, 3DGUT, and compressed Inference scenes.

Unifies gsplat's ``simple_viewer.py``, ``simple_viewer_2dgs.py``, and
``simple_viewer_3dgut.py`` on JAX + CuTe DSL + Viser.

Usage:
    uv run python examples/simple_viewer.py --ply scene.ply --mode 3dgs
    uv run python examples/simple_viewer.py --ply scene.ply --mode 2dgs
    uv run python examples/simple_viewer.py --ply scene.ply --mode 3dgut
    uv run python examples/simple_viewer.py --mode inference --sh_compression 32b
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from threading import Event, Lock
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import viser

from splatax import Gaussians, RenderConfig, inference, render
from splatax.data import ColmapCamera
from splatax.io import load_ply
from splatax.viewer import RESOLUTIONS, initial_view, view_camera

ViewerMode = Literal["3dgs", "2dgs", "3dgut", "inference"]


def _synthetic_gaussians(num_points: int = 2000, sh_degree: int = 3) -> Gaussians:
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(42), 5)
    return Gaussians(
        means=jax.random.uniform(k1, (num_points, 3), minval=-1.0, maxval=1.0),
        quats=jax.random.normal(k2, (num_points, 4)),
        log_scales=jnp.log(jax.random.uniform(k3, (num_points, 3), minval=0.02, maxval=0.07)),
        logit_opacities=jax.scipy.special.logit(
            jax.random.uniform(k4, (num_points,), minval=0.35, maxval=0.95)
        ),
        sh0=jax.random.normal(k5, (num_points, 1, 3)) * 0.5,
        shN=jax.random.normal(k5, (num_points, (sh_degree + 1) ** 2 - 1, 3)) * 0.1,
    )


def load_gaussians(ply: Path | None, ckpt: Path | None) -> Gaussians:
    """Load a PLY file or the parameters in an ``.npz`` file, or make up a scene."""
    if ply is not None:
        return load_ply(ply)
    if ckpt is None:
        return _synthetic_gaussians()
    data = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in np.load(ckpt).items()}
    if "colors" in data:  # all spherical harmonics in one array
        data["sh0"], data["shN"] = data["colors"][:, :1], data["colors"][:, 1:]
    names = ("means", "quats", "scales", "opacities", "sh0", "shN")
    return Gaussians(*(data[name] for name in names))


class UnifiedViewerRenderer:
    """Renders 3DGS / 2DGS / 3DGUT / Inference frames for the Viser viewer."""

    def __init__(
        self,
        gaussians: Gaussians,
        mode: ViewerMode = "3dgs",
        sh_compression: Literal["none", "32b", "16b"] = "32b",
    ) -> None:
        self.mode = mode
        self.gaussians = gaussians
        self.sh_degree = gaussians.sh_degree
        self.num_gaussians = gaussians.num_gaussians
        if mode == "inference":
            self.sh_degree = min(self.sh_degree, 3)
            self.packed = inference.pack(
                gaussians,
                sh_degree=self.sh_degree,
                sh_compression=sh_compression if self.sh_degree == 3 else "none",
            )

    def render(
        self,
        camera: ColmapCamera,
        display: str = "RGB",
        sh_degree: int | None = None,
    ) -> np.ndarray:
        deg = self.sh_degree if sh_degree is None else min(sh_degree, self.sh_degree)
        if self.mode == "inference":
            out = inference.render(self.packed, camera.to_cameras(), RenderConfig(sh_degree=deg))
            rgbt = np.asarray(out.rgbt[0], dtype=np.float32)
            img = 1.0 - rgbt[..., 3:] if display == "Alpha" else rgbt[..., :3]
        else:
            config = RenderConfig(
                method=self.mode,
                sh_degree=deg,
                depth="expected" if display == "Expected Depth" else None,
                normals=display == "Normals",
            )
            out = render(self.gaussians, camera.to_cameras(), config)
            images = {"Normals": out.normals, "Alpha": out.alpha, "Expected Depth": out.depth}
            img = np.asarray(images.get(display, out.rgb)[0], dtype=np.float32)
            if display == "Normals":
                img = img * 0.5 + 0.5
            elif display == "Expected Depth":
                img = img / max(float(np.percentile(img, 99.0)), 1e-6)
        img = np.broadcast_to(img, (*img.shape[:-1], 3))
        return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive splatax Viser viewer.")
    parser.add_argument("--ply", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--scene", type=Path, default=None, help="Optional COLMAP scene dir")
    parser.add_argument(
        "--normalize", action="store_true", help="The model was trained with --normalize"
    )
    parser.add_argument("--mode", choices=["3dgs", "2dgs", "3dgut", "inference"], default="3dgs")
    parser.add_argument("--sh_compression", choices=["none", "32b", "16b"], default="32b")
    parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="0.0.0.0 also accepts other machines"
    )
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    gaussians = load_gaussians(args.ply, args.ckpt)
    renderer = UnifiedViewerRenderer(gaussians, mode=args.mode, sh_compression=args.sh_compression)
    init_pos, init_look, init_up, init_fov = initial_view(
        gaussians, scene=args.scene, normalize=args.normalize
    )

    server = viser.ViserServer(host=args.host, port=args.port)
    res_dropdown = server.gui.add_dropdown(
        "Resolution", options=list(RESOLUTIONS.keys()), initial_value="640x360"
    )
    display_opts = (
        ["RGB", "Expected Depth", "Alpha", "Normals"]
        if args.mode == "2dgs"
        else ["RGB", "Expected Depth", "Alpha"]
    )
    display_dropdown = server.gui.add_dropdown("Display", options=display_opts, initial_value="RGB")
    sh_slider = server.gui.add_slider(
        "SH Degree", min=0, max=max(renderer.sh_degree, 0), step=1, initial_value=renderer.sh_degree
    )
    fps_text = server.gui.add_text("Render FPS", initial_value="0.0", disabled=True)

    lock = Lock()
    dirty = Event()
    dirty.set()

    @res_dropdown.on_update
    @display_dropdown.on_update
    @sh_slider.on_update
    def _mark_dirty(_event):
        dirty.set()

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle) -> None:
        client.camera.position = init_pos
        client.camera.look_at = init_look
        client.camera.up_direction = init_up
        client.camera.fov = init_fov

        @client.camera.on_update
        def _on_cam(_cam):
            dirty.set()

        dirty.set()

    print(
        f"splatax viewer ({args.mode}, {renderer.num_gaussians} Gaussians) "
        f"listening on http://{args.host}:{args.port}"
    )
    try:
        while True:
            if not dirty.wait(timeout=0.05):
                continue
            dirty.clear()
            clients = list(server.get_clients().values())
            w, h = RESOLUTIONS[res_dropdown.value]
            with lock:
                for client in clients:
                    t0 = time.perf_counter()
                    cam = view_camera(
                        client.camera.wxyz,
                        client.camera.position,
                        client.camera.fov,
                        client.camera.aspect,
                        w,
                        h,
                    )
                    try:
                        frame = renderer.render(
                            cam, display=display_dropdown.value, sh_degree=int(sh_slider.value)
                        )
                    except Exception as exc:  # the next change of the view may render again
                        traceback.print_exc()
                        fps_text.value = f"Rendering failed: {exc}"
                        continue
                    client.scene.set_background_image(frame, format="jpeg")
                    dt = max(time.perf_counter() - t0, 1e-6)
                    fps_text.value = f"{1.0 / dt:.1f}"
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
