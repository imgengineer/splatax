# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Gaussians that move with time, for videos of deforming tissue (G-SHARP recipe).

A HexPlane field and a small network, both Flax NNX modules, map the position of a Gaussian and the
time to its motion. They are trained together with the Gaussians in one compiled step:

- The initial Gaussians come from the depth maps (:func:`splatax.data.multi_frame_depth_unprojection`).
- The coarse stage fits the first frame without motion. The fine stage trains on all frames
  (:class:`splatax.train.TwoStageScheduler`).
- The losses leave out the surgical tools, and compare the rendered depth to that of the stereo
  camera.

Usage:
    uv run python examples/dynamic_surgical_trainer.py --coarse_steps 10 --fine_steps 20
"""

from __future__ import annotations

import argparse
import functools
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx, serialization
from jax import Array
from PIL import Image

from splatax import Cameras, Gaussians, RenderConfig, RenderOutput, render
from splatax.data import (
    DatasetType,
    EndoNeRFDataset,
    EndoNeRFParser,
    multi_frame_depth_unprojection,
)
from splatax.densify import DefaultStats, DefaultStrategy, bucket_capacity, pad, unpad
from splatax.losses import (
    binocular_disparity_l1,
    compute_tv_loss_targeted,
    masked_l1,
    masked_ssim,
    pearson_depth_loss,
)
from splatax.metrics import psnr
from splatax.nn import DeformNetwork, HexPlaneField, plane_smoothness, time_l1, time_smoothness
from splatax.optim import selective_adam
from splatax.train import TwoStageScheduler


@dataclass
class Config:
    data_dir: Path | None = None
    dataset_type: DatasetType = "endonerf"
    test_every: int = 8
    max_frames: int = 0
    coarse_steps: int = 10
    fine_steps: int = 20
    num_frames: int = 6
    width: int = 64
    height: int = 64
    init_max_points: int = 512
    init_scale_multiplier: float = 1.0
    init_opacity: float = 0.2
    hex_bounds: float = 1.6
    hex_output_dim: int = 16
    hex_resolution: tuple[int, int, int, int] = (16, 16, 16, 8)
    hex_multires: tuple[int, ...] = (1, 2)
    deform_hidden_dim: int = 32
    deform_num_layers: int = 2
    lambda_l1: float = 0.8
    lambda_ssim: float = 0.2
    lambda_depth: float = 0.5
    lambda_tv: float = 1e-3
    lambda_plane_smooth: float = 1e-4
    lambda_time_smooth: float = 1e-4
    lambda_time_l1: float = 1e-4
    lr_means: float = 1.6e-4
    lr_quats: float = 1e-3
    lr_scales: float = 5e-3
    lr_opacities: float = 5e-2
    lr_colors: float = 2.5e-3
    lr_hexplane: float = 5e-3
    lr_deform_mlp: float = 1.6e-4
    depth_mode: Literal["binocular", "monocular"] = "binocular"
    result_dir: Path = Path("results/dynamic_surgical_trainer")
    save_ckpt: bool = False
    save_gif: bool = False
    log_every: int = 5
    seed: int = 42


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class Frames(NamedTuple):
    """``T`` frames of a video, or a single one without the leading axis.

    ``masks`` is false where a surgical tool hides the tissue.
    """

    images: Array  # (T, H, W, 3)
    depths: Array  # (T, H, W)
    masks: Array  # (T, H, W)
    viewmats: Array  # (T, 4, 4)
    Ks: Array  # (T, 3, 3)
    times: Array  # (T,)


def synthetic_frames(num_frames: int, height: int, width: int) -> Frames:
    """A waving surface with a tool in the lower right corner."""
    K = jnp.array([[1.1 * width, 0, width / 2], [0, 1.1 * width, height / 2], [0, 0, 1]])
    viewmat = jnp.eye(4).at[2, 3].set(2.5)
    y, x = jnp.meshgrid(jnp.linspace(-1, 1, height), jnp.linspace(-1, 1, width), indexing="ij")
    frames = []
    for i in range(num_frames):
        phase = 2.0 * math.pi * i / num_frames
        depth = 2.4 + 0.15 * jnp.sin(2.0 * x + phase) * jnp.cos(2.0 * y)
        rgb = [
            0.6 + 0.25 * jnp.sin(3.0 * x + phase),
            0.35 + 0.15 * jnp.cos(3.0 * y),
            0.4 + 0.2 * jnp.sin(2.0 * (x + y)),
        ]
        mask = ~((x > 0.65) & (y > 0.65))
        frames.append(Frames(jnp.stack(rgb, -1), depth, mask, viewmat, K, i / num_frames))
    return jax.tree.map(lambda *x: jnp.stack(x), *frames)


def load_frames(cfg: Config) -> tuple[Frames, Frames | None, Array]:
    """The training and test frames, and training depths without outliers."""
    if cfg.data_dir is None:
        frames = synthetic_frames(cfg.num_frames, cfg.height, cfg.width)
        return frames, None, frames.depths
    parser = EndoNeRFParser(
        data_dir=cfg.data_dir, dataset_type=cfg.dataset_type, test_every=cfg.test_every
    )
    dataset = EndoNeRFDataset(parser, split="video")  # all frames in the order of time

    def stacked(indices: list[int]) -> Frames:
        samples = [dataset[i] for i in indices]

        def stack(name: str) -> Array:
            return jnp.asarray(np.stack([s[name] for s in samples]), dtype=jnp.float32)

        names = ("image", "depth", "mask", "viewmat", "K", "time")
        frames = Frames(*(stack(name) for name in names))
        return frames._replace(masks=frames.masks > 0.5)

    train, test = parser.train_idxs, parser.test_idxs
    if not train:
        raise ValueError(f"EndoNeRF train split at {cfg.data_dir} is empty.")
    if cfg.max_frames > 0:
        train = train[: cfg.max_frames]
        test = [i for i in test if i < train[-1]]
    frames = stacked(train)
    # As in gsplat: outliers of the stereo depth would stretch the scene and the HexPlane field.
    depths = jnp.minimum(frames.depths, 1.5 * float(parser.bounds.max()))
    return frames, stacked(test) if test else None, depths


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class Deformation(nnx.Module):
    """Moves Gaussians to where they are at the time ``t``."""

    def __init__(self, cfg: Config, bounds: float, rngs: nnx.Rngs) -> None:
        self.hexplane = HexPlaneField(
            bounds=bounds,
            planes_config={
                "grid_dimensions": 2,
                "input_coordinate_dim": 4,
                "output_coordinate_dim": cfg.hex_output_dim,
                "resolution": list(cfg.hex_resolution),
            },
            multires=cfg.hex_multires,
            rngs=rngs,
        )
        self.network = DeformNetwork(
            feature_dim=self.hexplane.feat_dim,
            hidden_dim=cfg.deform_hidden_dim,
            num_layers=cfg.deform_num_layers,
            rngs=rngs,
        )

    def __call__(self, gaussians: Gaussians, t: Array) -> Gaussians:
        times = jnp.full((gaussians.num_gaussians, 1), t, dtype=jnp.float32)
        features = self.hexplane(jnp.concatenate([gaussians.means, times], axis=-1))
        means, quats, logit_opacities = self.network(
            gaussians.means, gaussians.quats, gaussians.logit_opacities, times, features
        )
        return gaussians.replace(means=means, quats=quats, logit_opacities=logit_opacities)


class Model(NamedTuple):
    """Gaussians, the logits of their colors ``(N, 3)``, and their motion, if there is one."""

    gaussians: Gaussians
    colors: Array
    deformation: Deformation | None


def initial_model(cfg: Config, frames: Frames, depths: Array) -> Model:
    points, colors = multi_frame_depth_unprojection(
        images=frames.images,
        depths=depths,
        masks=frames.masks,
        poses=jnp.linalg.inv(frames.viewmats),
        intrinsics=frames.Ks,
        max_points=cfg.init_max_points,
        key=jax.random.key(cfg.seed),
    )
    gaussians = Gaussians.from_points(
        points, colors, opacity=cfg.init_opacity, scale=cfg.init_scale_multiplier
    )
    bounds = max(cfg.hex_bounds, 2.0 * float(jnp.max(jnp.abs(points))) + 0.1)
    deformation = Deformation(cfg, bounds, nnx.Rngs(cfg.seed))
    # The colors do not depend on the direction, so there are no spherical harmonics.
    return Model(gaussians.replace(sh0=None, shN=None), colors, deformation)


def render_frame(
    model: Model, frame: Frames, *, means2d_perturbation: Array | None = None, **settings
) -> RenderOutput:
    """Render the Gaussians for a single frame."""
    gaussians = model.gaussians
    if model.deformation is not None:
        gaussians = model.deformation(gaussians, frame.times)
    height, width = frame.images.shape[:2]
    return render(
        gaussians,
        Cameras(frame.viewmats[None], frame.Ks[None], width, height),
        RenderConfig(depth="expected", **settings),
        colors=jax.nn.sigmoid(model.colors),
        means2d_perturbation=means2d_perturbation,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class State(NamedTuple):
    """What a step changes. The arrays of the first three fields are padded to a capacity."""

    params: tuple[Gaussians, Array]
    opt_state: Any
    stats: DefaultStats
    networks: nnx.State
    networks_opt_state: Any


class Metrics(NamedTuple):
    loss: Array
    required_intersections: Array
    overflow: Array


def make_train_step(cfg: Config, strategy: DefaultStrategy, graphdef: nnx.GraphDef, constants):
    """Compiled function for one step, and one that makes the state for the first step."""
    optimizer = selective_adam(
        (
            Gaussians(
                means=cfg.lr_means,
                quats=cfg.lr_quats,
                log_scales=cfg.lr_scales,
                logit_opacities=cfg.lr_opacities,
            ),
            cfg.lr_colors,
        )
    )
    networks_optimizer = optax.partition(
        {"hexplane": optax.adam(cfg.lr_hexplane), "network": optax.adam(cfg.lr_deform_mlp)},
        lambda networks: nnx.State({name: name for name in networks}),
    )

    def loss_fn(params, networks, means2d_perturbation, frame: Frames, is_fine, max_intersections):
        deformation, loss = None, 0.0
        if is_fine:
            deformation = nnx.merge(graphdef, networks, constants)
            temporal = deformation.hexplane.temporal_planes()
            loss = (
                cfg.lambda_plane_smooth * plane_smoothness(deformation.hexplane.spatial_planes())
                + cfg.lambda_time_smooth * time_smoothness(temporal)
                + cfg.lambda_time_l1 * time_l1(temporal)
            )
        out = render_frame(
            Model(*params, deformation),
            frame,
            means2d_perturbation=means2d_perturbation,
            max_intersections=max_intersections,
            info=True,
        )
        rgb, depth, mask = out.rgb[0], out.depth[0, ..., 0], frame.masks[..., None]
        loss += cfg.lambda_l1 * masked_l1(rgb, frame.images, mask)
        loss += cfg.lambda_ssim * masked_ssim(
            *(jnp.moveaxis(x, -1, 0) for x in (rgb, frame.images, mask))
        )
        is_binocular = cfg.depth_mode == "binocular"
        depth_loss = binocular_disparity_l1 if is_binocular else pearson_depth_loss
        loss += cfg.lambda_depth * depth_loss(depth, frame.depths, frame.masks)
        # Fill in smooth depth behind the tools.
        loss += cfg.lambda_tv * compute_tv_loss_targeted(
            depth[None, None], ~frame.masks[None, None]
        )
        return loss, out

    @functools.partial(
        jax.jit, static_argnames=("is_fine", "max_intersections"), donate_argnames="state"
    )
    def train_step(
        state: State, frames: Frames, i: int, *, is_fine: bool, max_intersections: int | None
    ) -> tuple[State, Metrics]:
        params, opt_state, stats, networks, networks_opt_state = state
        perturbation = jnp.zeros((1, params[0].num_gaussians, 2))
        (loss, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(
            params,
            networks,
            perturbation,
            jax.tree.map(lambda x: x[i], frames),
            is_fine,
            max_intersections,
        )
        radii = out.info.radii
        updates, opt_state = optimizer.update(
            grads[0], opt_state, visibility=jnp.all(radii[0] > 0, axis=-1)
        )
        params = optax.apply_updates(params, updates)
        if is_fine:
            updates, networks_opt_state = networks_optimizer.update(grads[1], networks_opt_state)
            networks = optax.apply_updates(networks, updates)
        height, width = frames.images.shape[1:3]
        stats = strategy.accumulate(stats, grads[2], radii, width=width, height=height)

        # Without enough memory for the (tile, Gaussian) pairs, the image is incomplete. Keep the
        # old state then, so that the step can be repeated.
        new_state = jax.tree.map(
            lambda new, old: jnp.where(out.overflow, old, new),
            State(params, opt_state, stats, networks, networks_opt_state),
            state,
        )
        return new_state, Metrics(loss, out.required_intersections, out.overflow)

    def init(model: Model, networks: nnx.State) -> State:
        params = (model.gaussians, model.colors)
        stats, networks_opt_state = strategy.init(params), networks_optimizer.init(networks)
        return State(params, optimizer.init(params), stats, networks, networks_opt_state)

    return init, train_step


def padded(state: State) -> State:
    """``state`` with invisible Gaussians up to a capacity that many numbers of them share."""
    capacity = bucket_capacity(state.params[0].num_gaussians)
    params, others = pad(state.params, state[1:3], capacity)
    return State(params, *others, *state[3:])


def run_dynamic_training(cfg: Config) -> dict[str, float]:
    frames, test_frames, depths = load_frames(cfg)
    model = initial_model(cfg, frames, depths)
    graphdef, networks, constants = nnx.split(model.deformation, nnx.Param, ...)
    strategy = DefaultStrategy()
    init, train_step = make_train_step(cfg, strategy, graphdef, constants)
    state = padded(init(model, networks))
    n = model.gaussians.num_gaussians

    scheduler = TwoStageScheduler(coarse_steps=cfg.coarse_steps, fine_steps=cfg.fine_steps)
    total_steps = cfg.coarse_steps + cfg.fine_steps
    key = jax.random.key(cfg.seed)
    max_intersections = None
    loss = 0.0
    t0 = time.perf_counter()
    for step in range(total_steps):
        schedule = scheduler.step(step, len(frames.images))
        overflow = True
        while overflow:
            state, metrics = train_step(
                state,
                frames,
                schedule.frame_index,
                is_fine=schedule.stage == "fine",
                max_intersections=max_intersections,
            )
            overflow = bool(metrics.overflow)
            if overflow:
                # A compiled function has a fixed capacity for the (tile, Gaussian) pairs.
                required = int(metrics.required_intersections)
                max_intersections = 1 << (required - 1).bit_length()
        if strategy.refines_at(step) or strategy.resets_at(step):
            step_key = jax.random.fold_in(key, step)
            params, opt_state, stats, _ = strategy.refine(step, *unpad(state[:3], n), step_key)
            n = params[0].num_gaussians
            state = padded(State(params, opt_state, stats, *state[3:]))

        loss = float(metrics.loss)
        if (step + 1) % max(cfg.log_every, 1) == 0 or step == 0 or step == total_steps - 1:
            print(
                f"4DGS [{schedule.stage:6s}] Step {step + 1:4d}/{total_steps} | "
                f"frame={schedule.frame_index} | N={n} | Loss={loss:.4f}"
            )
    print(f"4DGS training finished in {time.perf_counter() - t0:.2f}s | Final Loss={loss:.4f}")

    result = {"loss": loss, "num_gaussians": float(n)}
    deformation = nnx.merge(graphdef, state.networks, constants) if cfg.fine_steps > 0 else None
    model = Model(*unpad(state.params, n), deformation)
    if test_frames is not None:
        errors = []
        for frame in unstacked(test_frames):
            rgb = jnp.clip(render_frame(model, frame).rgb[0], 0.0, 1.0)
            errors.append(float(psnr(rgb, frame.images, mask=frame.masks[..., None])))
        result["val_psnr"] = float(np.mean(errors))
        print(f"Val ({len(errors)} frames) | PSNR={result['val_psnr']:.2f} dB")
    if cfg.save_ckpt:
        save_model(cfg.result_dir / "model.msgpack", model)
        print(f"Saved the model to {cfg.result_dir / 'model.msgpack'}")
    if cfg.save_gif:
        shown = unstacked(frames) + ([] if test_frames is None else unstacked(test_frames))
        images = []
        for frame in sorted(shown, key=lambda frame: float(frame.times)):
            rgb = np.asarray(jnp.clip(render_frame(model, frame).rgb[0], 0.0, 1.0))
            images.append(Image.fromarray((255.0 * rgb).astype(np.uint8)))
        cfg.result_dir.mkdir(parents=True, exist_ok=True)
        path = cfg.result_dir / "preview.gif"
        images[0].save(path, save_all=True, append_images=images[1:], duration=100, loop=0)
        print(f"Saved {len(images)} frames to {path}")
    return result


def unstacked(frames: Frames) -> list[Frames]:
    return [jax.tree.map(lambda x, i=i: x[i], frames) for i in range(len(frames.images))]


def save_model(path: Path, model: Model) -> None:
    """Write the Gaussians, their colors and the parameters of the deformation."""
    networks = {
        "/".join(map(str, name)): np.asarray(param.get_value())
        for name, param in nnx.to_flat_state(nnx.state(model.deformation, nnx.Param))
    }
    arrays = serialization.to_state_dict(model._replace(deformation=networks))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.msgpack_serialize(jax.device_get(arrays)))


def load_model(path: Path, model: Model) -> Model:
    """The model of :func:`save_model`. ``model`` is an untrained one with the same settings."""
    saved = serialization.msgpack_restore(path.read_bytes())
    graphdef, networks, constants = nnx.split(model.deformation, nnx.Param, ...)
    networks = nnx.map_state(
        lambda name, param: param.replace(saved["deformation"]["/".join(map(str, name))]), networks
    )
    gaussians = serialization.from_state_dict(model.gaussians, saved["gaussians"])
    return Model(gaussians, saved["colors"], nnx.merge(graphdef, networks, constants))


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic 4DGS surgical trainer in JAX + Flax NNX.")
    parser.add_argument(
        "--data_dir", type=Path, default=None, help="Path to EndoNeRF capture directory."
    )
    parser.add_argument("--dataset_type", choices=["endonerf", "scared"], default="endonerf")
    parser.add_argument("--test_every", type=int, default=8)
    parser.add_argument("--max_frames", type=int, default=0, help="Cap frames loaded (0 = all).")
    parser.add_argument("--coarse_steps", type=int, default=10)
    parser.add_argument("--fine_steps", type=int, default=20)
    parser.add_argument(
        "--init_max_points",
        type=int,
        default=512,
        help="Largest number of initial Gaussians (default: 512, in gsplat 50000)",
    )
    parser.add_argument("--num_frames", type=int, default=6)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--depth_mode", choices=["binocular", "monocular"], default="binocular")
    parser.add_argument("--result_dir", type=Path, default=Path("results/dynamic_surgical_trainer"))
    parser.add_argument(
        "--save_ckpt",
        action="store_true",
        help="Save the Gaussians, the HexPlane field and the deformation network to "
        "<result_dir>/model.msgpack",
    )
    parser.add_argument(
        "--save_gif", action="store_true", help="Render all frames to <result_dir>/preview.gif"
    )
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_dynamic_training(Config(**vars(args)))


if __name__ == "__main__":
    main()
