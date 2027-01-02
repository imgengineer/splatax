# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Rendering, loss, gradients, optimizer and statistics of a training step in one program."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from .._src.compilation import CONCURRENT, jit
from .._src.constants import TRANSMITTANCE_THRESHOLD
from .._src.numerics import (
    NO_AUTOTUNING,
    REPRODUCIBLE,
    _f32_to_bf16_sr,
    _f32_to_f16_sr,
    pack_moments,
    unpack_moments,
)
from .._src.ops.adam import adam
from .._src.pure_jax.sh import _camera_offsets
from ..densify._ops_mcmc import _inject_noise_means
from ..gaussians import ActivatedGaussians
from ..nn import correct_poses
from ..optim._selective_adam import _rmsprop_row
from ..rendering._common import Rendered, StepOptions, projection_carriers
from ..rendering._config import RenderConfig
from ..rendering._gaussians_2d import render_2d
from ..rendering._gaussians_3d import render_3d
from ._batch import Batch, joined
from ._config import B1, B2, EPS, Storage
from ._entropy import penalize_entropy
from ._loss import LossConfig, image_loss, regularization
from ._state import NAMES, AuxState, pose_optimizer, post_optimizer

_Params = dict[str, Array]


class StepSpec(NamedTuple):
    """What a step is compiled for.

    Attributes:
        backend: Kernels of the optimizer.
        render: Settings of the renderer.
        loss: Settings of the loss.
        capacity: Number of rows of the arrays.
        is_padded: Whether the number of Gaussians can be smaller.
        num_cameras: Number of images.
        height: Height of the images.
        width: Width of the images.
        num_depths: Number of depth samples of each image.
        copies_images: Whether the images are in ``pinned_host`` memory, and a kernel copies them.
        fuses_cameras: Whether the kernels of the projection take all cameras of the step at once.
        has_aux: Whether the images need more than a pinhole camera and the image loss.
        has_stats: Whether to update the statistics of the strategy,
        has_radii: and the largest radii among them.
        has_entropy: Whether the step takes the scheduled opacity penalty rates.
        noise: Opacity parameters ``(t, k)`` of the exploration noise.
        pose_opt: Learning rate and weight decay of the pose corrections.
        post_opt: Learning rate of the color corrections.
        storage: Types of the parameters and moments, see ``TrainConfig.storage``.
        dynamic_sh_degree: Whether ``StepInputs.sh_degree`` lowers the degree of ``render``.
        shn_gate: Whether to leave out rows of ``shN`` with small second moments.
        tile_sampling: Whether only some tiles pass on their gradient.
        min_transmittance: See ``TrainConfig.min_transmittance``.
    """

    backend: Literal["pallas", "cute", "jax"]
    render: RenderConfig
    loss: LossConfig
    capacity: int
    is_padded: bool
    num_cameras: int
    height: int
    width: int
    num_depths: int = 0
    copies_images: bool = False
    fuses_cameras: bool = False
    has_aux: bool = False
    has_stats: bool = False
    has_radii: bool = False
    has_entropy: bool = False
    noise: tuple[float, float] | None = None
    pose_opt: tuple[float, float] | None = None
    post_opt: float | None = None
    storage: Storage = "float32"
    dynamic_sh_degree: bool = False
    shn_gate: bool = False
    tile_sampling: bool = False
    min_transmittance: float = TRANSMITTANCE_THRESHOLD

    @property
    def defers_shN(self) -> bool:
        """Whether the step leaves the update of ``shN`` to a later one, see ``PendingUpdates``."""
        return self.backend != "jax" and bool(self.render.sh_degree)

    @property
    def fuses_projection(self) -> bool:
        """Whether the projection kernel takes logarithmic scales and opacity logits."""
        methods = {"pallas": ("3dgs", "2dgs"), "cute": ("3dgs",), "jax": ()}[self.backend]
        takes_cameras = self.num_cameras == 1 or self.fuses_cameras
        return self.render.method in methods and takes_cameras and not self.has_aux


class StepState(NamedTuple):
    """Arrays whose memory the step takes over for the new ones.

    ``pending`` holds the arrays of ``PendingUpdates`` with ``StepSpec.defers_shN``. The statistics
    have one element if they are not in use.
    """

    params: _Params
    exp_avgs: _Params
    exp_avg_sqs: _Params
    pending: tuple[Array, Array, Array] | None
    grad2d: Array
    count: Array
    radii: Array


class StepInputs(NamedTuple):
    """Values of one step. Those of options that are off are ``None``."""

    learning_rates: np.ndarray
    num_gaussians: Array
    slot: np.int32 | None
    noise_scale: np.ndarray | None
    key: Array | None
    aux: AuxState
    geometry_weights: tuple[Array, Array] | None
    sh_degree: Array | None
    rounding_seed: Array | None
    tile_keep_ratio: Array | None
    tile_seed: Array | None
    shn_threshold: Array | None
    record: Array
    image_memory: Array | tuple[Array, ...] | None = None
    opacity_entropy: Array | None = None


class StepOutput(NamedTuple):
    loss: Array
    state: StepState
    key: Array | None
    record: Array
    aux: AuxState


@functools.lru_cache(maxsize=32)
def compiled_step(
    spec: StepSpec,
) -> Callable[[StepState, tuple[Batch, ...], StepInputs], StepOutput]:
    """The step for ``spec``, which JAX compiles at the first call or in ``compile_soon``."""
    options: dict[str, Any] = dict(REPRODUCIBLE if spec.render.deterministic else NO_AUTOTUNING)
    if spec.copies_images:
        options |= CONCURRENT  # The copy runs next to other kernels.
    step = functools.partial(_compiled_step, spec)
    return jit(step, donate_argnums=(0,), compiler_options=options)


def _compiled_step(
    spec: StepSpec, state: StepState, batches: tuple[Batch, ...], inputs: StepInputs
) -> StepOutput:
    is_active = None
    if spec.is_padded:
        is_active = jnp.arange(spec.capacity, dtype=jnp.int32) < inputs.num_gaussians
    batch = joined(batches)
    if spec.copies_images:
        batch, inputs = _with_image_memory(batch, inputs)
    update = _update if spec.backend == "jax" else _fused_update
    loss, state, record, aux_grads = update(spec, state, batch, inputs, is_active)
    aux = _updated_aux(spec, inputs.aux, aux_grads)
    key = None
    if spec.noise is not None:
        state.params["means"], key = _noisy_means(spec, state.params, inputs, is_active)
    return StepOutput(loss, state, key, record, aux)


def _with_image_memory(batch: Batch, inputs: StepInputs) -> tuple[Batch, StepInputs]:
    """Reserve memory for the images, which nothing else uses until the loss is computed."""
    from .._src.pallas._mgpu import mgpu_empty

    cameras = batch.cameras
    memory = jax.tree.map(lambda x: mgpu_empty(x.shape, x.dtype, after=()), batch.target_rgb)
    # XLA allocates it before the first kernel, which needs the cameras.
    memory, viewmats = jax.lax.optimization_barrier((memory, cameras.viewmats))
    batch = batch._replace(cameras=cameras.replace(viewmats=viewmats))
    return batch, inputs._replace(image_memory=memory)


class _AuxGrads(NamedTuple):
    pose_embeds: Array | None
    post_params: Any


def _updated_aux(spec: StepSpec, aux: AuxState, grads: _AuxGrads) -> AuxState:
    if spec.pose_opt is not None:
        updates, opt_state = pose_optimizer(*spec.pose_opt).update(
            grads.pose_embeds, aux.pose_opt_state, aux.pose_embeds
        )
        embeds = optax.apply_updates(aux.pose_embeds, updates)
        aux = aux._replace(pose_embeds=embeds, pose_opt_state=opt_state)
    if spec.post_opt is not None:
        updates, opt_state = post_optimizer(spec.post_opt).update(
            grads.post_params, aux.post_opt_state, aux.post_params
        )
        params = optax.apply_updates(aux.post_params, updates)
        aux = aux._replace(post_params=params, post_opt_state=opt_state)
    return aux


def _noisy_means(
    spec: StepSpec, params: _Params, inputs: StepInputs, is_active: Array | None
) -> tuple[Array, Array]:
    """Means with the exploration noise, and the next random key. The scale 0 changes neither."""
    assert spec.noise is not None and inputs.noise_scale is not None and inputs.key is not None
    (t, k), scale, key = spec.noise, inputs.noise_scale, inputs.key
    means, scales = params["means"], params["scales"]
    quats, opacities = params["quats"], params["opacities"]
    if spec.backend != "jax":
        if spec.backend == "pallas":
            from .._src.pallas._mcmc_noise import mcmc_inject_noise_pallas as add_noise
        else:
            from .._src.cute._adam_tail import mcmc_inject_noise_cute as add_noise

        next_key, subkey = jax.random.split(key)
        seed = jax.random.bits(subkey, shape=(2,), dtype=jnp.uint32)
        # The kernel itself does nothing for the scale 0. Inside a `lax.cond`, XLA would copy the
        # means instead of overwriting them.
        rows = inputs.num_gaussians if spec.is_padded else None
        means = add_noise(means, scales, quats, opacities, seed, scale, rows, t=t, k=k)
        return means, jax.lax.cond(scale > 0.0, lambda: next_key, lambda: key)

    def noisy(means: Array, key: Array) -> tuple[Array, Array]:
        next_key, subkey = jax.random.split(key)
        means = _inject_noise_means(
            means, scales, quats, opacities, subkey, scale, t=t, k=k, active_mask=is_active
        )
        return means, next_key

    return jax.lax.cond(scale > 0.0, noisy, lambda means, key: (means, key), means, key)


def _options(spec: StepSpec) -> StepOptions:
    is_2dgs = spec.render.method == "2dgs"
    has_poses = spec.pose_opt is not None
    has_geometry = is_2dgs and spec.render.normals
    return StepOptions(
        camera_grad=has_poses,
        # This part of the gradient is below 1 %, and the kernels would need `shN` once more.
        direction_grad=False,
        alpha_grad=False,
        # Regularized scales have a gradient even if the Gaussian is not visible. Only the kernels
        # that update them together with the projection take care of that.
        visible_only=spec.backend != "jax"
        and spec.render.method != "3dgut"
        and (spec.loss.scale_reg == 0.0 or (spec.fuses_projection and spec.render.sh_degree != 0)),
        camera_space_normals=is_2dgs and not has_poses,
        depth_normals=has_geometry and not _fuses_geometry_loss(spec),
        raw_depth=_fuses_geometry_loss(spec),
        min_transmittance=spec.min_transmittance,
    )


def _fuses_geometry_loss(spec: StepSpec) -> bool:
    return (
        spec.render.method == "2dgs"
        and spec.render.normals
        and spec.backend != "jax"
        and spec.num_cameras == 1
        and spec.num_depths == 0
        and spec.pose_opt is None
    )


def _loss(
    spec: StepSpec, out: Rendered, batch: Batch, inputs: StepInputs, post_params: Any
) -> Array:
    if inputs.image_memory is not None:
        from .._src.pallas._host_copy import copy_from_host_pallas

        # The projection needs the whole bandwidth of the memory, so the copy starts later, when the
        # number of pairs is known. The kernels after that wait more for each other than for memory.
        sources, structure = jax.tree.flatten(batch.target_rgb)
        images = [out.required.reshape(1)]
        for source, memory in zip(sources, jax.tree.leaves(inputs.image_memory), strict=True):
            images.append(copy_from_host_pallas(source, memory, after=images[-1]))
        batch = batch._replace(target_rgb=jax.tree.unflatten(structure, images[1:]))
    tile_sampling = None
    if spec.tile_sampling:
        assert inputs.tile_keep_ratio is not None and inputs.tile_seed is not None
        assert spec.render.tile_size is not None
        tile_sampling = (inputs.tile_keep_ratio, inputs.tile_seed, spec.render.tile_size)
    return image_loss(
        out,
        batch,
        spec.loss,
        post_params=post_params,
        geometry_weights=inputs.geometry_weights,
        geometry_backend=spec.backend if _fuses_geometry_loss(spec) else None,
        accepts_depth=spec.backend in ("pallas", "cute")
        and out.image.shape[-1] == 4
        and spec.loss.post_processing == "none"
        and not spec.tile_sampling,
        tile_sampling=tile_sampling,
    )


def _pair_record(out: Rendered, record: Array) -> Array:
    """Add the number of pairs of a step to ``record``, see ``PairBuffer``."""
    required = out.required.astype(jnp.int32)
    overflow = out.overflow.astype(jnp.int32)
    # Keep an overflow of one step until the host reads the record.
    required = jnp.maximum(required, jnp.where(record[1], record[0], 0))
    return jnp.stack([required, overflow | record[1]])


class _FusedInputs(NamedTuple):
    """Arguments of the loss that :func:`_fused_update` differentiates.

    Their gradients are what the optimizer kernels take: with ``StepSpec.fuses_projection``, those
    with respect to the projected values, to which ``projection`` adds zeros.
    """

    params: _Params
    scales: Array
    opacities: Array
    means2d: Array
    colors: Array | None
    pose_embeds: Array | None
    post_params: Any
    projection: tuple[Array, ...] | None


def _fused_update(
    spec: StepSpec, state: StepState, batch: Batch, inputs: StepInputs, is_active: Array | None
) -> tuple[Array, StepState, Array, _AuxGrads]:
    """Update the parameters with the kernels of a GPU, which also end the backward pass."""
    projection_optimizer: Any
    if spec.backend == "cute":
        from .._src.cute._activations import prep_scales_opacities_cute as activate
        from .._src.cute._adam_tail import selective_adam_trainer_tail_cute as optimizer
        from .._src.cute.projection import _projection_adam_cute as projection_optimizer
    else:
        from .._src.pallas._activations import prep_scales_opacities_pallas as activate
        from .._src.pallas._adam_tail import selective_adam_trainer_tail_pallas as optimizer
        from .._src.pallas.projection import _projection_adam_pallas as projection_optimizer

    params, exp_avgs, exp_avg_sqs = state.params, state.exp_avgs, state.exp_avg_sqs
    config = spec.render
    is_2dgs = config.method == "2dgs"
    render: Any = render_2d if is_2dgs else render_3d
    assert config.sh_degree is not None

    raw = spec.fuses_projection
    scales, opacities = params["scales"], params["opacities"]
    if not raw:
        scales, opacities = activate(scales, opacities)
    # The optimizer kernels only need the gradients of the colors.
    fuses_sh = params["shN"].size > 0
    has_one_camera, size = spec.num_cameras == 1, (spec.num_cameras, spec.capacity)
    options = _options(spec)._replace(
        raw_activations=raw,
        # Only the statistics of the strategy can need the radii.
        num_gaussians=None if spec.has_radii else inputs.num_gaussians,
        active_sh_degree=inputs.sh_degree,
        shN_gate=None
        if inputs.shn_threshold is None
        else (exp_avg_sqs["shN"], inputs.shn_threshold),
    )

    def loss_fn(args: _FusedInputs):
        cameras = batch.cameras
        if spec.pose_opt is not None:
            cameras = correct_poses(args.pose_embeds, cameras, batch.image_ids)
        arrays = params | args.params
        gaussians = ActivatedGaussians(
            arrays["means"],
            arrays["quats"],
            args.scales,
            args.opacities,
            arrays["sh0"],
            arrays["shN"],
        )
        out = render(
            gaussians,
            cameras,
            config,
            means2d_perturbation=args.means2d,
            options=options._replace(
                projection_carriers=args.projection, color_carrier=args.colors
            ),
        )
        # The optimizer kernel adds the gradients of the regularization.
        loss = regularization(
            _loss(spec, out, batch, inputs, args.post_params),
            spec.loss,
            jax.lax.stop_gradient(args.scales),
            jax.lax.stop_gradient(args.opacities),
            activated=not raw,
            is_active=is_active,
            num_gaussians=inputs.num_gaussians,
        )
        record = _pair_record(out, inputs.record)
        offsets = _camera_offsets(cameras.viewmats, cameras.viewmats_end)
        return loss, (record, offsets, out.radii, out.sh_colors, out.projected, out.vis_words)

    args = _FusedInputs(
        params={name: params[name] for name in ("means", "quats", *(() if fuses_sh else ("sh0",)))},
        scales=scales,
        opacities=opacities,
        means2d=jnp.zeros((*size, 2), dtype=jnp.float32),
        colors=jnp.zeros((*size, 3), dtype=jnp.float32) if fuses_sh else None,
        pose_embeds=inputs.aux.pose_embeds,
        post_params=inputs.aux.post_params,
        projection=projection_carriers(config, spec.backend, *size[::-1])
        if raw and fuses_sh
        else None,
    )
    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(args)
    record, offsets, radii, sh_colors, projected, vis_words = aux
    # The general multi-camera path below reduces visibility to one bit per Gaussian.
    camera_words = vis_words
    g_params, g_opacities = grads.params, grads.opacities
    if fuses_sh:
        # The optimizer kernel adds the constant factor.
        g_params["sh0"] = grads.colors

    num_gaussians = inputs.num_gaussians
    seed = jnp.int32(0) if inputs.rounding_seed is None else inputs.rounding_seed
    g_means2d, grad_rows = grads.means2d, None
    if projected is not None:
        # The renderer did not go back through the projection. This kernel does, and updates the
        # quaternions and scales, and that of Pallas also the means.
        cameras = batch.cameras
        rows = num_gaussians if spec.is_padded else jnp.int32(spec.capacity)
        common: dict[str, Any] = {
            "n_active": rows,
            "rounding_seed": seed,
            "lrs": inputs.learning_rates,
            "b1": B1,
            "b2": B2,
            "eps": EPS,
            "scale_reg": spec.loss.scale_reg,
            "vis_words": vis_words,
        }
        if is_2dgs:
            from .._src.pallas.projection_2dgs import _projection_2dgs_adam_pallas

            surfel_rows, g_opacities = grads.projection
            # The rasterizer already has the absolute gradients.
            needs_screen_grad = spec.has_stats and not config.absgrad
            screen, params, exp_avgs, exp_avg_sqs = _projection_2dgs_adam_pallas(
                params,
                exp_avgs,
                exp_avg_sqs,
                cameras.viewmats,
                cameras.Ks,
                radii,
                surfel_rows,
                width=spec.width,
                height=spec.height,
                has_geometry_grad=config.depth is not None,
                needs_screen_grad=needs_screen_grad,
                **common,
            )
            g_params["means"] = None
            if screen is not None:
                g_means2d = screen
        else:
            common |= {
                "width": spec.width,
                "height": spec.height,
                "calc_comp": config.antialiased,
                "eps2d": config.eps2d,
            }
            state_and_camera = (
                params,
                exp_avgs,
                exp_avg_sqs,
                cameras.viewmats,
                cameras.Ks,
                radii,
            )
            if spec.backend == "cute":
                g_conics, g_opacities = grads.projection[:2]
                g_params["means"], g_opacities, params, exp_avgs, exp_avg_sqs = (
                    projection_optimizer(
                        *state_and_camera,
                        g_means2d=grads.projection[2] if config.absgrad else g_means2d,
                        g_conics=g_conics,
                        g_opacities=g_opacities,
                        conics=projected[0],
                        **common,
                    )
                )
            else:
                # The kernel at the end of the step reads the other gradients from the rows.
                grad_rows, params, exp_avgs, exp_avg_sqs = projection_optimizer(
                    *state_and_camera,
                    grads.projection[0],
                    needs_screen_grad=spec.has_stats and not config.absgrad,
                    **common,
                )
                g_params["means"] = g_params["sh0"] = g_opacities = None

    stats = state.grad2d, state.count, state.radii
    color_grads = visible = pending = None
    if state.pending is not None:
        color_grads, visible, old_offsets = state.pending
        offsets = old_offsets.at[inputs.slot].set(offsets)
    if has_one_camera or grad_rows is not None:
        pending = None if color_grads is None else (color_grads, visible, inputs.slot)
    else:
        # The kernel does the following itself for one camera.
        is_visible = _is_visible(radii, is_active)
        bits = _packed_bits(is_visible)
        vis_words = jnp.bitwise_or.reduce(bits, axis=0)
        if fuses_sh:
            g_colors = (
                jnp.where(is_visible[..., None], grads.colors, 0.0)
                if sh_colors is None
                else jnp.where(sh_colors > 0.0, grads.colors, 0.0)
            )
            g_params["sh0"], sh_colors = jnp.sum(g_colors, axis=0)[:, None], None
            if color_grads is not None and visible is not None:
                color_grads = color_grads.at[inputs.slot].set(g_colors.astype(jnp.bfloat16))
                visible = visible.at[inputs.slot].set(bits)
        if spec.has_stats:
            stats = _accumulated(spec, stats, g_means2d, radii, is_visible)
    fuses_stats = spec.has_stats and (has_one_camera or grad_rows is not None)
    gradients = {**g_params, "scales": grads.scales, "opacities": g_opacities}
    new_params, new_avgs, new_avg_sqs, grad2d, count, max_radii, new_pending = optimizer(
        *map(_without_shN, (params, gradients, exp_avgs, exp_avg_sqs)),
        scales_act=None if raw else scales,
        opacities_act=None if raw else opacities,
        radii=radii,
        raw_2d=g_means2d if fuses_stats else jnp.zeros((1,), dtype=jnp.float32),
        grad2d=stats[0],
        count=stats[1],
        radii_stat=stats[2],
        n_active=num_gaussians,
        lrs=inputs.learning_rates,
        b1=B1,
        b2=B2,
        eps=EPS,
        # The loss is the mean over the images, and the statistics are for each of them.
        scale_x=spec.width / 2.0 * spec.num_cameras,
        scale_y=spec.height / 2.0 * spec.num_cameras,
        inv_max_wh=1.0 / max(spec.width, spec.height),
        fuse_stats=fuses_stats,
        need_radii_stat=spec.has_radii and has_one_camera,
        is_bucketed=spec.is_padded,
        sh_colors=sh_colors,
        # Without the colors, the rasterizer has applied the derivative of their clamping.
        sh_grad_masked=fuses_sh and sh_colors is None,
        projection_updated=projected is not None,
        scale_reg=spec.loss.scale_reg if projected is None else 0.0,
        opacity_reg=spec.loss.opacity_reg,
        vis_words=vis_words,
        pending=pending,
        rounding_seed=seed,
        **(
            {}
            if grad_rows is None
            else {
                "grad_rows": grad_rows,
                "absgrad": config.absgrad,
                "num_cameras": spec.num_cameras,
            }
        ),
    )
    if new_pending is not None:
        color_grads, visible = new_pending
    state = StepState(
        _named((*new_params, params["shN"])),
        _named((*new_avgs, exp_avgs["shN"])),
        _named((*new_avg_sqs, exp_avg_sqs["shN"])),
        None if color_grads is None or visible is None else (color_grads, visible, offsets),
        grad2d,
        count,
        max_radii,
    )
    if inputs.opacity_entropy is not None:
        state = penalize_entropy(
            state, inputs.opacity_entropy, inputs.num_gaussians, radii, camera_words
        )
    return loss, state, record, _AuxGrads(grads.pose_embeds, grads.post_params)


def _without_shN(arrays: _Params) -> tuple[Array, Array, Array, Array, Array]:
    """The arrays that the kernel at the end of the step takes, in its order."""
    means, scales, quats, opacities, sh0 = (arrays[name] for name in NAMES[:5])
    return means, scales, quats, opacities, sh0


def _named(arrays: tuple[Array, ...]) -> _Params:
    return dict(zip(NAMES, arrays, strict=True))


def _is_visible(radii: Array, is_active: Array | None) -> Array:
    """Whether each camera sees each Gaussian, ``(C, N)``."""
    is_visible = jnp.all(radii > 0, axis=-1)
    return is_visible if is_active is None else is_visible & is_active


def _packed_bits(x: Array) -> Array:
    """Booleans ``(C, N)`` as the bits of int32, ``(C, ceil(N / 32))``."""
    padded = jnp.pad(x, ((0, 0), (0, -x.shape[1] % 32))).reshape(x.shape[0], -1, 32)
    bits = padded.astype(jnp.uint32) << jnp.arange(32, dtype=jnp.uint32)
    return jax.lax.bitcast_convert_type(jnp.sum(bits, axis=-1, dtype=jnp.uint32), jnp.int32)


def _accumulated(
    spec: StepSpec,
    stats: tuple[Array, Array, Array],
    g_means2d: Array,
    radii: Array,
    is_visible: Array,
) -> tuple[Array, Array, Array]:
    """The statistics after a step, as in ``DefaultStrategy.accumulate``."""
    grad2d, count, max_radii = stats
    size = np.array([spec.width, spec.height], dtype=np.float32)
    scaled = g_means2d * jnp.asarray(size / 2.0 * spec.num_cameras)
    norms = jnp.where(is_visible, jnp.linalg.norm(scaled, axis=-1), 0.0)
    grad2d = grad2d + jnp.sum(norms, axis=0)
    count = count + jnp.sum(is_visible.astype(jnp.float32), axis=0)
    if spec.has_radii:
        largest = jnp.max(jnp.where(is_visible, jnp.max(radii, axis=-1), 0), axis=0)
        fraction = largest.astype(jnp.float32) * (1.0 / max(spec.width, spec.height))
        max_radii = jnp.maximum(max_radii, fraction)
    return grad2d, count, max_radii


class _Inputs(NamedTuple):
    """Arguments of the loss that :func:`_update` differentiates."""

    params: _Params
    means2d: Array
    pose_embeds: Array | None
    post_params: Any


def _update(
    spec: StepSpec, state: StepState, batch: Batch, inputs: StepInputs, is_active: Array | None
) -> tuple[Array, StepState, Array, _AuxGrads]:
    """Update the parameters without the kernels of a GPU."""
    render: Any = render_2d if spec.render.method == "2dgs" else render_3d
    old_params = {name: x.astype(jnp.float32) for name, x in state.params.items()}

    def loss_fn(args: _Inputs):
        params, cameras = args.params, batch.cameras
        if spec.pose_opt is not None:
            cameras = correct_poses(args.pose_embeds, cameras, batch.image_ids)
        gaussians = ActivatedGaussians(
            params["means"],
            params["quats"],
            jnp.exp(params["scales"]),
            jax.nn.sigmoid(params["opacities"]),
            params["sh0"],
            params["shN"],
        )
        out = render(
            gaussians,
            cameras,
            spec.render,
            means2d_perturbation=args.means2d,
            options=_options(spec),
        )
        loss = regularization(
            _loss(spec, out, batch, inputs, args.post_params),
            spec.loss,
            params["scales"],
            params["opacities"],
            activated=False,
            is_active=is_active,
            num_gaussians=inputs.num_gaussians,
        )
        return loss, (out.radii, _pair_record(out, inputs.record))

    args = _Inputs(
        params=old_params,
        means2d=jnp.zeros((spec.num_cameras, spec.capacity, 2), dtype=jnp.float32),
        pose_embeds=inputs.aux.pose_embeds,
        post_params=inputs.aux.post_params,
    )
    (loss, (radii, record)), grads = jax.value_and_grad(loss_fn, has_aux=True)(args)

    is_visible = _is_visible(radii, is_active)
    # The regularization also moves the Gaussians that no camera sees.
    is_dense = {"scales": spec.loss.scale_reg > 0, "opacities": spec.loss.opacity_reg > 0}
    params, exp_avgs, exp_avg_sqs = {}, {}, {}
    for i, name in enumerate(NAMES):
        rows = is_active if is_dense.get(name) else jnp.any(is_visible, axis=0)
        param, grad, rate = old_params[name], grads.params[name], inputs.learning_rates[i]
        m, v = state.exp_avgs[name], state.exp_avg_sqs[name]
        if v.shape != param.shape:
            assert spec.render.sh_degree is not None
            active = max(3 * ((spec.render.sh_degree + 1) ** 2 - 1), 1)
            param, v = _rmsprop_row(param, grad, v, rows, rate, B2, EPS, active)
        elif v.dtype == jnp.uint16:
            assert inputs.rounding_seed is not None and rows is not None
            param, new_m, new_v = adam(param, grad, *unpack_moments(v), rows, rate, B1, B2, EPS)
            v = jnp.where(rows[:, None, None], pack_moments(new_m, new_v, inputs.rounding_seed), v)
        else:
            dtype = v.dtype
            param, m, v = adam(param, grad, m, v, rows, rate, B1, B2, EPS)
            if dtype == jnp.bfloat16:
                assert inputs.rounding_seed is not None
                m, v = m.astype(dtype), _f32_to_bf16_sr(v, inputs.rounding_seed)
        if state.params[name].dtype == jnp.float16:
            assert inputs.rounding_seed is not None
            param = _f32_to_f16_sr(param, inputs.rounding_seed)
        params[name], exp_avgs[name], exp_avg_sqs[name] = param, m, v

    stats = state.grad2d, state.count, state.radii
    if spec.has_stats:
        stats = _accumulated(spec, stats, grads.means2d, radii, is_visible)
    state = StepState(params, exp_avgs, exp_avg_sqs, None, *stats)
    if inputs.opacity_entropy is not None:
        state = penalize_entropy(state, inputs.opacity_entropy, inputs.num_gaussians, radii)
    return loss, state, record, _AuxGrads(grads.pose_embeds, grads.post_params)
