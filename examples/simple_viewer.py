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
import math
import time
import traceback
from pathlib import Path
from threading import Event, Lock
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import viser
from flax import nnx

from splatax._src.rendering.gaussians_2d import rasterization_2dgs
from splatax._src.rendering.gaussians_3d import rasterization
from splatax._src.rendering.inference_renderer import GaussianInferenceRenderer
from splatax._src.scene.gaussian_scene import GaussianScene
from splatax._src.scene.inference_scene import GaussianInferenceScene
from splatax.data import ColmapCamera
from splatax.io import load_ply_to_splats
from splatax.viewer import RESOLUTIONS, initial_view, view_camera

ViewerMode = Literal["3dgs", "2dgs", "3dgut", "inference"]


def _synthetic_splats(num_points: int = 2000, sh_degree: int = 3) -> dict[str, jax.Array]:
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    means = jax.random.uniform(k1, (num_points, 3), minval=-1.0, maxval=1.0)
    quats = jax.random.normal(k2, (num_points, 4))
    quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    scales = jnp.log(jax.random.uniform(k3, (num_points, 3), minval=0.02, maxval=0.07))
    opacities = jax.scipy.special.logit(
        jax.random.uniform(k4, (num_points,), minval=0.35, maxval=0.95)
    )
    sh0 = jax.random.normal(k5, (num_points, 1, 3)) * 0.5
    shN = jax.random.normal(k5, (num_points, (sh_degree + 1) ** 2 - 1, 3)) * 0.1
    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "sh0": sh0,
        "shN": shN,
    }


def load_splats(ply: Path | None, ckpt: Path | None) -> dict[str, jax.Array]:
    if ply is not None:
        return load_ply_to_splats(ply)
    if ckpt is not None:
        data = np.load(ckpt)
        return {k: jnp.asarray(data[k], dtype=jnp.float32) for k in data.files}
    return _synthetic_splats()


class UnifiedViewerRenderer:
    """Renders 3DGS / 2DGS / 3DGUT / Inference frames for the Viser viewer."""

    def __init__(
        self,
        splats: dict[str, jax.Array],
        mode: ViewerMode = "3dgs",
        sh_compression: str = "32b",
    ) -> None:
        self.mode = mode
        self.means = jnp.asarray(splats["means"], dtype=jnp.float32)
        raw_q = jnp.asarray(splats["quats"], dtype=jnp.float32)
        self.quats = raw_q / jnp.maximum(jnp.linalg.norm(raw_q, axis=-1, keepdims=True), 1e-12)
        self.scales = jnp.exp(jnp.asarray(splats["scales"], dtype=jnp.float32))
        self.opacities = jax.nn.sigmoid(jnp.asarray(splats["opacities"], dtype=jnp.float32))
        if "colors" in splats:
            self.colors = jnp.asarray(splats["colors"], dtype=jnp.float32)
        else:
            self.colors = jnp.concatenate(
                [
                    jnp.asarray(splats["sh0"], dtype=jnp.float32),
                    jnp.asarray(splats["shN"], dtype=jnp.float32),
                ],
                axis=1,
            )
        self.sh_degree = math.isqrt(int(self.colors.shape[1])) - 1
        self.num_gaussians = int(self.means.shape[0])

        self._inf_renderer: GaussianInferenceRenderer | None = None
        if mode == "inference":
            scene = GaussianScene.from_splats(
                {k: nnx.Param(jnp.asarray(v, dtype=jnp.float32)) for k, v in splats.items()},
                id="viewer_scene",
            )
            inf_scene = GaussianInferenceScene.from_gaussian_scene(
                scene,
                id="viewer_inf_scene",
                sh_compression=sh_compression if self.sh_degree == 3 else "none",
            )
            self._inf_renderer = GaussianInferenceRenderer(inf_scene)

    def render(
        self,
        camera: ColmapCamera,
        display: str = "RGB",
        sh_degree: int | None = None,
    ) -> np.ndarray:
        deg = self.sh_degree if sh_degree is None else min(sh_degree, self.sh_degree)
        viewmats = jnp.asarray(camera.viewmat[None], dtype=jnp.float32)
        Ks = jnp.asarray(camera.K[None], dtype=jnp.float32)

        if self.mode == "inference":
            assert self._inf_renderer is not None
            rgbt = self._inf_renderer.render(
                viewmat=viewmats[0],
                K=Ks[0],
                width=camera.width,
                height=camera.height,
                sh_degree=deg,
            ).frame[0]
            if display == "Alpha":
                alpha = 1.0 - np.asarray(rgbt[..., 3], dtype=np.float32)
                img = np.repeat(alpha[..., None], 3, axis=-1)
            else:
                img = np.asarray(rgbt[..., :3], dtype=np.float32)
            return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)

        if self.mode == "2dgs":
            render_mode = "RGB+ED" if display == "Expected Depth" else "RGB"
            renders, alphas, normals, _surf_normals, _distort, _median, _meta = rasterization_2dgs(
                means=self.means,
                quats=self.quats,
                scales=self.scales,
                opacities=self.opacities,
                colors=self.colors,
                viewmats=viewmats,
                Ks=Ks,
                width=camera.width,
                height=camera.height,
                sh_degree=deg,
                render_mode=render_mode,
                packed=False,
            )
            if display == "Normals":
                img = np.asarray(normals[0], dtype=np.float32) * 0.5 + 0.5
            elif display == "Alpha":
                img = np.repeat(np.asarray(alphas[0], dtype=np.float32), 3, axis=-1)
            elif display == "Expected Depth":
                d = np.asarray(renders[0, ..., 3], dtype=np.float32)
                hi = float(np.percentile(d, 99.0)) if d.size else 1.0
                img = np.repeat(np.clip(d / max(hi, 1e-6), 0.0, 1.0)[..., None], 3, axis=-1)
            else:
                img = np.asarray(renders[0, ..., :3], dtype=np.float32)
            return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)

        use_ut = self.mode == "3dgut"
        render_mode = "RGB+ED" if display == "Expected Depth" else "RGB"
        renders, alphas, _meta = rasterization(
            means=self.means,
            quats=self.quats,
            scales=self.scales,
            opacities=self.opacities,
            colors=self.colors,
            viewmats=viewmats,
            Ks=Ks,
            width=camera.width,
            height=camera.height,
            sh_degree=deg,
            render_mode=render_mode,
            packed=False,
            with_ut=use_ut,
            with_eval3d=use_ut,
        )
        if display == "Alpha":
            img = np.repeat(np.asarray(alphas[0], dtype=np.float32), 3, axis=-1)
        elif display == "Expected Depth":
            d = np.asarray(renders[0, ..., 3], dtype=np.float32)
            hi = float(np.percentile(d, 99.0)) if d.size else 1.0
            img = np.repeat(np.clip(d / max(hi, 1e-6), 0.0, 1.0)[..., None], 3, axis=-1)
        else:
            img = np.asarray(renders[0, ..., :3], dtype=np.float32)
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

    splats = load_splats(args.ply, args.ckpt)
    renderer = UnifiedViewerRenderer(splats, mode=args.mode, sh_compression=args.sh_compression)
    init_pos, init_look, init_up, init_fov = initial_view(
        splats, scene=args.scene, normalize=args.normalize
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
