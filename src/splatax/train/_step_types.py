# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Named JAX pytrees passed between the trainer and its compiled steps."""

from __future__ import annotations

from typing import Any, Literal, NamedTuple

import numpy as np
import optax
from jax import Array


class StepSpec(NamedTuple):
    """Hashable, static configuration of one compiled step."""

    cap: int
    cameras: int
    height: int
    width: int
    sh_degree: int
    opt_hparams: tuple[tuple[str, float, float, float], ...]
    update_default_stats: bool
    need_radii_stat: bool
    is_bucketed: bool
    max_isects: int | None = None
    mcmc_noise: tuple[float, float] | None = None
    use_2d_geometry: bool = False
    dynamic_sh_degree: bool = False
    shn_moment_mode: Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"] = "float32"
    camera_model: str = "pinhole"
    has_aux: bool = False
    depth_samples: int = 0
    tile_sampling: bool = False
    shn_gate: bool = False


class TrainBatch(NamedTuple):
    viewmats: Array
    Ks: Array
    target_rgb: Array
    image_ids: Array | None = None
    camera_ids: Array | None = None
    radial_coeffs: Array | None = None
    tangential_coeffs: Array | None = None
    depth_points: Array | None = None
    depth_values: Array | None = None
    mask: Array | None = None


class LossInputs(NamedTuple):
    """Trainable values and gradient carriers for the unfused loss."""

    params: dict[str, Array]
    means2d: Array | None
    gradient_2dgs: Array | None
    pose_embeds: Array | None
    post_params: Any


class StepState(NamedTuple):
    """Only these arrays are donated to the compiled step."""

    params: dict[str, Array]
    exp_avgs: dict[str, Array]
    exp_avg_sqs: dict[str, Array]
    grad2d: Array
    count: Array
    radii: Array


class AuxState(NamedTuple):
    pose_embeds: Array | None = None
    pose_opt_state: Any = None
    post_params: Any = None
    post_opt_state: Any = None

    def apply_gradients(
        self,
        pose_grad: Any,
        post_grad: Any,
        *,
        pose_tx: optax.GradientTransformation | None,
        post_tx: optax.GradientTransformation | None,
    ) -> AuxState:
        pose, pose_state = self.pose_embeds, self.pose_opt_state
        post, post_state = self.post_params, self.post_opt_state
        if pose_tx is not None:
            updates, pose_state = pose_tx.update(pose_grad, pose_state, pose)
            pose = optax.apply_updates(pose, updates)
        if post_tx is not None:
            updates, post_state = post_tx.update(post_grad, post_state, post)
            post = optax.apply_updates(post, updates)
        return AuxState(pose, pose_state, post, post_state)


class StepInputs(NamedTuple):
    """Per-step values. Disabled options are None and add no JAX array leaves."""

    lrs: Array | np.ndarray | dict[str, Array]
    n_active: Array
    mcmc_noise_scale: Array | np.ndarray | None = None
    mcmc_rng_key: Array | None = None
    aux: AuxState | None = None
    geometry_weights: tuple[Array, Array] | None = None
    sh_degree: Array | None = None
    shn_sr_seed: Array | None = None
    tile_bwd_keep: Array | None = None
    tile_bwd_seed: Array | None = None
    shn_v_thr: Array | None = None
    pending_isects: Array | None = None


class StepOutput(NamedTuple):
    loss: Array
    state: StepState
    mcmc_rng_key: Array | None
    isect_stat: Array
    aux: AuxState | None
