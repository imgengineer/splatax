# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Browse a Gaussian PLY model in the browser with viser."""

from __future__ import annotations

import argparse
import contextlib
import math
import traceback
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
from typing import Literal, NamedTuple, get_args

import jax
import jax.numpy as jnp
import numpy as np
import viser
import viser.transforms as tf

from . import inference
from ._src.cameras import Cameras
from .data._colmap import ColmapDataset, ColmapParser, load_colmap_images
from .data._loading import ColmapCamera
from .gaussians import Gaussians
from .inference._sh_codec import SHCompression
from .io._ply import load_ply
from .rendering import RenderConfig
from .rendering._capacity import render_compiled
from .rendering._render import render_view

ViewerMethod = Literal["3dgs", "2dgs"]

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
    gaussians: Gaussians,
    scene: Path | None = None,
    images: str = "images",
    normalize: bool = False,
):
    """Use the first COLMAP camera when provided, otherwise fit scene bounds.

    ``normalize`` must be set for a model trained with ``--normalize``, whose coordinates are not
    those of the COLMAP files.
    """
    xyz = np.asarray(gaussians.means)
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


class _Screen(NamedTuple):
    """Image ``[H, W, 3]`` for the screen, and what :func:`render_compiled` needs."""

    image: jax.Array
    overflow: jax.Array
    required_intersections: jax.Array


def _render_screen(x: tuple[Gaussians, Cameras], config: RenderConfig, mode: str) -> _Screen:
    """Render to uint8, with the largest depth in white."""
    out = render_view(*x, config)
    images = {"RGB": out.rgb, "Expected Depth": out.depth, "Alpha": out.alpha}
    image = images[mode]
    assert image is not None
    image = image[0]
    if mode == "Expected Depth":
        image = image / jnp.maximum(jnp.max(image), 1e-6)
    image = jnp.broadcast_to(image, (*image.shape[:-1], 3))
    image = jnp.clip(jnp.round(image * 255.0), 0.0, 255.0).astype(jnp.uint8)
    return _Screen(image, out.overflow, out.required_intersections)


class SplatViewRenderer:
    """Renders a model for a :class:`ColmapCamera` to uint8 RGB."""

    def __init__(
        self,
        gaussians: Gaussians,
        *,
        method: ViewerMethod = "3dgs",
        antialiased: bool = False,
        fast_inference: bool = False,
        sh_compression: SHCompression = "none",
    ) -> None:
        if method not in get_args(ViewerMethod):
            raise ValueError(f"method must be one of {get_args(ViewerMethod)}, got {method!r}")
        if antialiased and method != "3dgs":
            raise ValueError("antialiased requires method='3dgs'")
        if fast_inference and method != "3dgs":
            raise ValueError("fast_inference requires method='3dgs'")
        if fast_inference and antialiased:
            raise ValueError("fast_inference does not support antialiased=True")
        if sh_compression != "none" and not fast_inference:
            raise ValueError("sh_compression requires fast_inference=True")
        self.gaussians = gaussians
        self.method: ViewerMethod = method
        self.antialiased = bool(antialiased)
        self.fast_inference = bool(fast_inference)
        self.sh_compression: SHCompression = sh_compression
        self.sh_degree = gaussians.sh_degree
        self.num_gaussians = gaussians.num_gaussians
        self.packed = (
            inference.pack(gaussians, sh_compression=sh_compression) if fast_inference else None
        )

    def render(self, camera: ColmapCamera, mode: str = "RGB") -> np.ndarray:
        if self.packed is not None and mode in ("RGB", "Alpha"):
            rgbt = np.asarray(
                inference.render(
                    self.packed, camera.to_cameras(), RenderConfig(), dtype=jnp.float16
                ).rgbt[0],
                dtype=np.float32,
            )
            img = rgbt[..., :3] if mode == "RGB" else np.repeat(1.0 - rgbt[..., 3:4], 3, axis=-1)
            return np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8)
        config = RenderConfig(method=self.method, antialiased=self.antialiased)
        if mode == "Expected Depth":
            config = RenderConfig(
                method=self.method, antialiased=self.antialiased, color=False, depth="expected"
            )
        x = (self.gaussians, camera.to_cameras())
        return np.asarray(render_compiled(_render_screen, x, config, mode).image)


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
        tags = [f"**{renderer.num_gaussians:,} Gaussians**", f"SH{renderer.sh_degree}"]
        if renderer.method != "3dgs":
            tags.append(renderer.method.upper())
        if renderer.antialiased:
            tags.append("AA")
        if renderer.fast_inference:
            tags.append(
                f"FP16 ({renderer.sh_compression})" if renderer.sh_compression != "none" else "FP16"
            )
        server.gui.add_markdown(" · ".join(tags))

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
    parser.add_argument(
        "--mode",
        choices=get_args(ViewerMethod),
        default="3dgs",
        help="Renderer mode (default: 3dgs)",
    )
    parser.add_argument(
        "--antialiased",
        action="store_true",
        help="Enable Mip-Splatting antialiasing (3dgs only)",
    )
    parser.add_argument(
        "--fast-inference",
        action="store_true",
        help="Pack the model with splatax.inference for faster FP16 RGB/Alpha rendering (3dgs only)",
    )
    parser.add_argument(
        "--sh-compression",
        choices=get_args(SHCompression),
        default="none",
        help="SH3 compression mode for --fast-inference (default: none)",
    )
    args = parser.parse_args(argv)

    gaussians = load_ply(args.model)
    try:
        renderer = SplatViewRenderer(
            gaussians,
            method=args.mode,
            antialiased=args.antialiased,
            fast_inference=args.fast_inference,
            sh_compression=args.sh_compression,
        )
    except ValueError as exc:
        parser.error(str(exc))
    initial = initial_view(gaussians, args.scene, args.images, args.normalize)
    server = viser.ViserServer(host=args.host, port=args.port, label="splatax", verbose=False)
    print(f"Viewer: http://{args.host}:{server.get_port()}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        Viewer(server, renderer, initial, args.resolution).run()


if __name__ == "__main__":
    main()
