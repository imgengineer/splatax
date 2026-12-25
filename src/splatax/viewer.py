# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Browse a Gaussian PLY model with viser and the splatax rasterizer."""

from __future__ import annotations

import argparse
import contextlib
import math
import traceback
from functools import partial
from pathlib import Path
from threading import Event, Lock
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import viser
import viser.transforms as tf

from ._src.rendering.gaussians_3d import rasterization
from ._src.rendering.tiles import _render_with_retry
from .data._colmap import ColmapDataset, ColmapParser, load_colmap_images
from .data._loading import ColmapCamera
from .io._ply import load_ply_to_splats

RESOLUTIONS: dict[str, tuple[int, int]] = {
    "640x360": (640, 360),
    "960x540": (960, 540),
    "1280x720": (1280, 720),
    "1920x1080": (1920, 1080),
}

VIEW_MODES: tuple[str, ...] = ("RGB", "Expected Depth", "Alpha")


def view_camera(wxyz, position, fov: float, aspect: float, width: int, height: int) -> ColmapCamera:
    """Convert viser's OpenCV camera-to-world pose to a :class:`ColmapCamera`."""
    rotation = tf.SO3(np.asarray(wxyz)).as_matrix().T
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ np.asarray(position, dtype=np.float32)
    focal = 0.5 / np.tan(fov / 2.0)
    return ColmapCamera(
        world_to_camera=transform,
        fx=float(width * focal / aspect),
        fy=float(height * focal),
        cx=float(width / 2.0),
        cy=float(height / 2.0),
        width=int(width),
        height=int(height),
    )


def initial_view(
    splats: dict[str, jax.Array],
    scene: Path | None = None,
    images: str = "images",
    normalize: bool = False,
):
    """Use the first COLMAP camera when provided, otherwise fit scene bounds.

    ``normalize`` must be set for a model trained with ``--normalize``, whose coordinates are not
    those of the COLMAP files.
    """
    xyz = np.asarray(splats["means"])
    low, high = np.quantile(xyz, [0.05, 0.95], axis=0)
    center = (low + high) / 2.0
    distance = max(float(np.linalg.norm(high - low)), 0.01)
    if scene is None:
        return (
            center - np.array([0.0, 0.0, distance]),
            center,
            np.array([0.0, -1.0, 0.0]),
            math.pi / 3.0,
        )
    if normalize:
        parser = ColmapParser(scene, normalize=True, images_dir=images)
        frames = ColmapDataset(parser, split="all").to_frames()
    else:
        frames = load_colmap_images(scene, images, resolution=-1)
    if not frames:
        raise ValueError("scene has no registered cameras")
    camera = frames[0].camera
    position = np.asarray(camera.center)
    rotation = np.asarray(camera.world_to_camera)[:3, :3]
    fov = 2.0 * np.arctan(camera.height / (2.0 * float(camera.fy)))
    return position, position + rotation[2] * distance, -rotation[1], float(fov)


class SplatViewRenderer:
    """Renders activated splats from a :class:`ColmapCamera` to uint8 RGB."""

    def __init__(self, splats: dict[str, jax.Array]) -> None:
        self.means = jnp.asarray(splats["means"], dtype=jnp.float32)
        raw_q = jnp.asarray(splats["quats"], dtype=jnp.float32)
        self.quats = raw_q / jnp.maximum(jnp.linalg.norm(raw_q, axis=-1, keepdims=True), 1e-12)
        self.scales = jnp.exp(jnp.asarray(splats["scales"], dtype=jnp.float32))
        self.opacities = jax.nn.sigmoid(jnp.asarray(splats["opacities"], dtype=jnp.float32))
        sh0 = jnp.asarray(splats["sh0"], dtype=jnp.float32)
        shN = jnp.asarray(splats["shN"], dtype=jnp.float32)
        self.colors = jnp.concatenate([sh0, shN], axis=1)
        self.sh_degree = math.isqrt(int(self.colors.shape[1])) - 1
        self.num_gaussians = int(self.means.shape[0])
        self._jit_cache: dict[tuple[int, int, str], object] = {}
        self._max_isects: int | None = None

    def _get_render_fn(self, width: int, height: int, mode: str):
        key = (width, height, mode)
        fn = self._jit_cache.get(key)
        if fn is None:
            render_mode = "RGB+ED" if mode == "Expected Depth" else "RGB"
            sh_degree = self.sh_degree

            @partial(jax.jit, static_argnames=("max_isects",))
            def _render_impl(means, quats, scales, opacities, colors, viewmats, Ks, *, max_isects):
                renders, alphas, meta = rasterization(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    colors=colors,
                    viewmats=viewmats,
                    Ks=Ks,
                    width=width,
                    height=height,
                    sh_degree=sh_degree,
                    packed=False,
                    render_mode=render_mode,
                    max_isects=max_isects,
                )
                if mode == "Alpha":
                    img = jnp.repeat(alphas[0], 3, axis=-1)
                elif mode == "Expected Depth":
                    depth = renders[0, :, :, 3:4]
                    d_max = jnp.maximum(jnp.max(depth), 1e-6)
                    img = jnp.repeat(depth / d_max, 3, axis=-1)
                else:
                    img = renders[0, :, :, :3]
                img_u8 = jnp.clip(jnp.round(img * 255.0), 0.0, 255.0).astype(jnp.uint8)
                return img_u8, meta["max_isects_required"], meta["isect_overflow"]

            fn = _render_impl
            self._jit_cache[key] = fn
        return fn

    def render(self, camera: ColmapCamera, mode: str = "RGB") -> np.ndarray:
        width, height = int(camera.width), int(camera.height)
        args = (
            self.means,
            self.quats,
            self.scales,
            self.opacities,
            self.colors,
            jnp.asarray(camera.viewmat[None], dtype=jnp.float32),
            jnp.asarray(camera.K[None], dtype=jnp.float32),
        )
        img_u8, self._max_isects = _render_with_retry(
            self._get_render_fn(width, height, mode), *args, max_isects=self._max_isects
        )
        return np.asarray(jax.device_get(img_u8))


class Viewer:
    """Coalesce camera events and serialize GPU renders across viser clients."""

    def __init__(
        self,
        server: viser.ViserServer,
        renderer: SplatViewRenderer,
        initial,
        resolution: str,
    ):
        self.server = server
        self.renderer = renderer
        self.pending: dict[int, tuple] = {}
        self.lock, self.wake, self.stopped = Lock(), Event(), Event()
        position, look_at, up, fov = initial

        server.scene.world_axes.visible = False
        server.scene.set_up_direction(up)
        server.initial_camera.position = position
        server.initial_camera.look_at = look_at
        server.initial_camera.up = up
        server.initial_camera.fov = fov
        server.initial_camera.near = 0.2
        server.initial_camera.far = 1000.0
        server.gui.add_markdown(
            f"**{renderer.num_gaussians:,} Gaussians** · SH{renderer.sh_degree}"
        )

        @server.on_client_connect
        def connect(client):
            size = client.gui.add_dropdown(
                "Resolution", options=tuple(RESOLUTIONS), initial_value=resolution
            )
            mode_dd = client.gui.add_dropdown("Mode", options=VIEW_MODES, initial_value="RGB")
            reset = client.gui.add_button("Reset view")
            status = client.gui.add_markdown("Preparing view…")

            def request(_=None):
                camera = client.camera
                width, height = RESOLUTIONS[size.value]
                snapshot = view_camera(
                    camera.wxyz.copy(),
                    camera.position.copy(),
                    camera.fov,
                    camera.aspect,
                    width,
                    height,
                )
                with self.lock:
                    self.pending[client.client_id] = (
                        client,
                        snapshot,
                        mode_dd.value,
                        status,
                    )
                    self.wake.set()

            client.camera.on_update(request)
            size.on_update(request)
            mode_dd.on_update(request)

            @reset.on_click
            def reset_view(_):
                with client.atomic():
                    client.camera.position = position
                    client.camera.look_at = look_at
                    client.camera.up_direction = up
                    client.camera.fov = fov
                request()

            request()

        @server.on_client_disconnect
        def disconnect(client):
            with self.lock:
                self.pending.pop(client.client_id, None)

    def stop(self) -> None:
        self.stopped.set()
        self.wake.set()

    def run(self) -> None:
        try:
            while not self.stopped.is_set():
                self.wake.wait()
                with self.lock:
                    requests = list(self.pending.values())
                    self.pending.clear()
                    self.wake.clear()
                for client, camera, mode, status in requests:
                    if client.client_id not in self.server.get_clients():
                        continue
                    t0 = perf_counter()
                    try:
                        image = self.renderer.render(camera, mode=mode)
                    except Exception as exc:  # must not end the service for the other clients
                        traceback.print_exc()
                        status.content = f"Rendering failed: {exc}"
                        continue
                    t1 = perf_counter()
                    client.scene.set_background_image(image, format="jpeg", jpeg_quality=90)
                    client.flush()
                    t2 = perf_counter()
                    status.content = (
                        f"Render + readback: **{(t1 - t0) * 1000:.1f} ms**  \n"
                        f"JPEG + queue: **{(t2 - t1) * 1000:.1f} ms**"
                    )
        finally:
            self.server.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to a 3DGS .ply file")
    parser.add_argument(
        "--scene", type=Path, help="Use the first COLMAP camera as the initial view"
    )
    parser.add_argument("--images", default="images")
    parser.add_argument(
        "--normalize", action="store_true", help="The model was trained with --normalize"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--resolution", choices=tuple(RESOLUTIONS), default="1280x720")
    args = parser.parse_args(argv)

    splats = load_ply_to_splats(str(args.model))
    renderer = SplatViewRenderer(splats)
    initial = initial_view(splats, args.scene, args.images, args.normalize)
    server = viser.ViserServer(host=args.host, port=args.port, label="splatax", verbose=False)
    print(f"Viewer: http://{args.host}:{server.get_port()}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        Viewer(server, renderer, initial, args.resolution).run()


if __name__ == "__main__":
    main()
