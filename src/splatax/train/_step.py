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

from .._src.compilation import jit
from .._src.numerics import REPRODUCIBLE, _f32_to_bf16_sr
from .._src.ops.adam import adam
from .._src.pure_jax.sh import _camera_offsets
from ..densify._ops_mcmc import _inject_noise_means
from ..gaussians import ActivatedGaussians
from ..nn import correct_poses
from ..optim._selective_adam import MomentStorage, _selective_adam_row_v_jax
from ..rendering._common import Rendered, StepOptions
from ..rendering._config import RenderConfig
from ..rendering._gaussians_2d import render_2d
from ..rendering._gaussians_3d import render_3d
from ._batch import Batch
from ._config import B1, B2, EPS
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
        has_aux: Whether the images need more than a pinhole camera and the image loss.
        has_stats: Whether to update the statistics of the default strategy,
        has_radii: and the largest radii among them.
        noise: Opacity parameters ``(t, k)`` of the exploration noise.
        pose_opt: Learning rate and weight decay of the pose corrections.
        post_opt: Learning rate of the color corrections.
        shN_moments: Storage of the moments of ``shN``.
        dynamic_sh_degree: Whether ``StepInputs.sh_degree`` lowers the degree of ``render``.
        shn_gate: Whether to leave out rows of ``shN`` with small second moments.
        tile_sampling: Whether only some tiles pass on their gradient.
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
    has_aux: bool = False
    has_stats: bool = False
    has_radii: bool = False
    noise: tuple[float, float] | None = None
    pose_opt: tuple[float, float] | None = None
    post_opt: float | None = None
    shN_moments: MomentStorage = "float32"
    dynamic_sh_degree: bool = False
    shn_gate: bool = False
    tile_sampling: bool = False

    @property
    def fuses_optimizer(self) -> bool:
        """Whether one kernel computes the last part of the gradients and updates the parameters."""
        return self.backend != "jax" and self.num_cameras == 1 and self.pose_opt is None

    @property
    def defers_shN(self) -> bool:
        """Whether the step leaves the update of ``shN`` to a later one, see ``PendingUpdates``."""
        return self.fuses_optimizer and bool(self.render.sh_degree)

    @property
    def fuses_projection(self) -> bool:
        """Whether the projection kernel takes logarithmic scales and opacity logits."""
        methods = {"pallas": ("3dgs", "2dgs"), "cute": ("3dgs",), "jax": ()}[self.backend]
        return self.render.method in methods and not self.has_aux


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


class StepOutput(NamedTuple):
    loss: Array
    state: StepState
    key: Array | None
    record: Array
    aux: AuxState


@functools.lru_cache(maxsize=32)
def compiled_step(spec: StepSpec) -> Callable[[StepState, Batch, StepInputs], StepOutput]:
    """The step for ``spec``, which JAX compiles at the first call or in ``compile_soon``."""
    options = REPRODUCIBLE if spec.render.deterministic else None
    step = functools.partial(_compiled_step, spec)
    return jit(step, donate_argnums=(0,), compiler_options=options)


def _compiled_step(
    spec: StepSpec, state: StepState, batch: Batch, inputs: StepInputs
) -> StepOutput:
    is_active = None
    if spec.is_padded:
        is_active = jnp.arange(spec.capacity, dtype=jnp.int32) < inputs.num_gaussians
    update = _fused_update if spec.fuses_optimizer else _update
    loss, state, record, aux_grads = update(spec, state, batch, inputs, is_active)
    aux = _updated_aux(spec, inputs.aux, aux_grads)
    key = None
    if spec.noise is not None:
        state.params["means"], key = _noisy_means(spec, state.params, inputs, is_active)
    return StepOutput(loss, state, key, record, aux)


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
        accepts_depth=spec.backend == "pallas"
        and out.image.shape[-1] == 4
        and spec.loss.post_processing == "none"
        and not spec.tile_sampling
        and abs(spec.loss.ssim_lambda - 0.2) < 1e-7,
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
    post_params: Any
    projection: tuple[Array, ...] | None


def _projection_zeros(spec: StepSpec) -> tuple[Array, ...]:
    """Zeros for ``StepOptions.projection_carriers``."""
    trailing: tuple[tuple[int, ...], ...] = ((3,), ())
    if spec.render.method == "2dgs":
        trailing = ((2,), (3, 3), (), (), (3,))
    elif spec.render.absgrad:
        trailing = ((3,), (), (2,))
    return tuple(jnp.zeros((1, spec.capacity, *shape), dtype=jnp.float32) for shape in trailing)


def _fused_update(
    spec: StepSpec, state: StepState, batch: Batch, inputs: StepInputs, is_active: Array | None
) -> tuple[Array, StepState, Array, _AuxGrads]:
    """Update the parameters with a kernel that also ends the backward pass."""
    if spec.backend == "cute":
        from .._src.cute._adam_tail import selective_adam_trainer_tail_cute as optimizer
        from .._src.cute.projection import _projection_adam_cute as projection_optimizer
        from .._src.cute.selective_adam import prep_scales_opacities_cute as activate
    else:
        from .._src.pallas._adam_tail import selective_adam_trainer_tail_pallas as optimizer
        from .._src.pallas.projection import _projection_adam_pallas as projection_optimizer
        from .._src.pallas.selective_adam import prep_scales_opacities_pallas as activate

    params, exp_avgs, exp_avg_sqs = state.params, state.exp_avgs, state.exp_avg_sqs
    config, cameras = spec.render, batch.cameras
    is_2dgs = config.method == "2dgs"
    render: Any = render_2d if is_2dgs else render_3d
    assert config.sh_degree is not None

    raw = spec.fuses_projection
    scales, opacities = params["scales"], params["opacities"]
    if not raw:
        scales, opacities = activate(scales, opacities)
    # The optimizer kernel only needs the gradient of the colors.
    fuses_sh = params["shN"].size > 0
    options = _options(spec)._replace(
        raw_activations=raw,
        defer_sh_grad=fuses_sh,
        active_sh_degree=inputs.sh_degree,
        shN_gate=None
        if inputs.shn_threshold is None
        else (exp_avg_sqs["shN"], inputs.shn_threshold),
    )

    def loss_fn(args: _FusedInputs):
        gaussians = ActivatedGaussians(
            args.params["means"],
            args.params["quats"],
            args.scales,
            args.opacities,
            args.params["sh0"],
            args.params["shN"],
        )
        out = render(
            gaussians,
            cameras,
            config,
            means2d_perturbation=args.means2d,
            options=options._replace(projection_carriers=args.projection),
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
        return loss, (out.radii, record, out.sh_colors, out.projected, out.vis_words)

    args = _FusedInputs(
        params={name: params[name] for name in ("means", "quats", "sh0", "shN")},
        scales=scales,
        opacities=opacities,
        means2d=jnp.zeros((1, spec.capacity, 2), dtype=jnp.float32),
        post_params=inputs.aux.post_params,
        projection=_projection_zeros(spec) if raw and fuses_sh else None,
    )
    (loss, (radii, record, sh_colors, projected, vis_words)), grads = jax.value_and_grad(
        loss_fn, has_aux=True
    )(args)
    g_params, g_opacities = grads.params, grads.opacities

    num_gaussians = inputs.num_gaussians
    if projected is not None:
        # The renderer did not go back through the projection. This kernel does, and updates the
        # quaternions and scales.
        rows = num_gaussians if spec.is_padded else jnp.int32(spec.capacity)
        common: dict[str, Any] = {
            "n_active": rows,
            "lrs": inputs.learning_rates,
            "b1": B1,
            "b2": B2,
            "eps": EPS,
            "scale_reg": spec.loss.scale_reg,
            "vis_words": vis_words,
        }
        if is_2dgs:
            from .._src.pallas.projection_2dgs import _projection_2dgs_adam_pallas

            ray_transforms, means2d = projected
            g_means2d, g_transforms, g_opacities, g_depths, g_normals = grads.projection
            g_params["means"], params, exp_avgs, exp_avg_sqs = _projection_2dgs_adam_pallas(
                params,
                exp_avgs,
                exp_avg_sqs,
                cameras.viewmats,
                cameras.Ks,
                radii,
                ray_transforms,
                means2d,
                g_means2d,
                g_depths,
                g_transforms,
                g_normals,
                has_dep_grad=config.depth is not None,
                has_nor_grad=config.depth is not None,
                **common,
            )
        else:
            (conics,) = projected
            g_conics, g_opacities = grads.projection[:2]
            g_params["means"], g_opacities, params, exp_avgs, exp_avg_sqs = projection_optimizer(
                params,
                exp_avgs,
                exp_avg_sqs,
                cameras.viewmats,
                cameras.Ks,
                radii,
                conics,
                grads.projection[2] if config.absgrad else grads.means2d,
                g_conics,
                g_opacities=g_opacities,
                width=spec.width,
                height=spec.height,
                calc_comp=config.antialiased,
                **common,
            )

    pending = None
    if state.pending is not None:
        assert inputs.slot is not None
        color_grads, visible, offsets = state.pending
        pending = (color_grads, visible, inputs.slot)
        offset = _camera_offsets(cameras.viewmats, cameras.viewmats_end)[0]
        offsets = offsets.at[inputs.slot].set(offset)
    gradients = {**g_params, "scales": grads.scales, "opacities": g_opacities}
    new_params, new_avgs, new_avg_sqs, grad2d, count, max_radii, new_pending = optimizer(
        _in_order(params)[:5],
        _in_order(gradients)[:5],
        _in_order(exp_avgs)[:5],
        _in_order(exp_avg_sqs)[:5],
        scales_act=None if raw else scales,
        opacities_act=None if raw else opacities,
        radii=radii,
        raw_2d=grads.means2d if spec.has_stats else jnp.zeros((1,), dtype=jnp.float32),
        grad2d=state.grad2d,
        count=state.count,
        radii_stat=state.radii,
        n_active=num_gaussians,
        lrs=inputs.learning_rates,
        b1=B1,
        b2=B2,
        eps=EPS,
        scale_x=spec.width / 2.0,
        scale_y=spec.height / 2.0,
        inv_max_wh=1.0 / max(spec.width, spec.height),
        fuse_stats=spec.has_stats,
        need_radii_stat=spec.has_radii,
        is_bucketed=spec.is_padded,
        sh_colors=sh_colors,
        # Without the colors, the rasterizer has applied the derivative of their clamping.
        sh_grad_masked=fuses_sh and sh_colors is None,
        projection_updated=projected is not None,
        scale_reg=spec.loss.scale_reg if projected is None else 0.0,
        opacity_reg=spec.loss.opacity_reg,
        vis_words=vis_words,
        pending=pending,
    )
    state = StepState(
        _named((*new_params, params["shN"])),
        _named((*new_avgs, exp_avgs["shN"])),
        _named((*new_avg_sqs, exp_avg_sqs["shN"])),
        None if new_pending is None else (*new_pending, offsets),
        grad2d,
        count,
        max_radii,
    )
    return loss, state, record, _AuxGrads(None, grads.post_params)


def _in_order(arrays: _Params) -> tuple[Array, Array, Array, Array, Array, Array]:
    """The arrays as the kernels take them."""
    means, scales, quats, opacities, sh0, shN = (arrays[name] for name in NAMES)
    return means, scales, quats, opacities, sh0, shN


def _named(arrays: tuple[Array, ...]) -> _Params:
    return dict(zip(NAMES, arrays, strict=True))


class _Inputs(NamedTuple):
    """Arguments of the loss that :func:`_update` differentiates."""

    params: _Params
    means2d: Array
    pose_embeds: Array | None
    post_params: Any


def _update(
    spec: StepSpec, state: StepState, batch: Batch, inputs: StepInputs, is_active: Array | None
) -> tuple[Array, StepState, Array, _AuxGrads]:
    """Update the parameters after the backward pass."""
    render: Any = render_2d if spec.render.method == "2dgs" else render_3d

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
        params=state.params,
        means2d=jnp.zeros((spec.num_cameras, spec.capacity, 2), dtype=jnp.float32),
        pose_embeds=inputs.aux.pose_embeds,
        post_params=inputs.aux.post_params,
    )
    (loss, (radii, record)), grads = jax.value_and_grad(loss_fn, has_aux=True)(args)

    radii = radii.astype(jnp.float32)
    is_visible = jnp.all(radii > 0.0, axis=-1)
    if is_active is not None:
        is_visible = is_visible & is_active
    params, exp_avgs, exp_avg_sqs = _optimized(
        spec, state, grads.params, inputs, jnp.any(is_visible, axis=0), is_active
    )

    grad2d, count, max_radii = state.grad2d, state.count, state.radii
    if spec.has_stats:
        # As in `DefaultStrategy.accumulate`.
        size = np.array([spec.width, spec.height], dtype=np.float32)
        scaled = grads.means2d * jnp.asarray(size / 2.0 * spec.num_cameras)
        norms = jnp.where(is_visible, jnp.linalg.norm(scaled, axis=-1), 0.0)
        grad2d = grad2d + jnp.sum(norms, axis=0)
        count = count + jnp.sum(is_visible.astype(jnp.float32), axis=0)
        if spec.has_radii:
            largest = jnp.where(is_visible, jnp.max(radii, axis=-1), 0.0)
            fraction = jnp.max(largest, axis=0) * (1.0 / max(spec.width, spec.height))
            max_radii = jnp.maximum(max_radii, fraction)
    state = StepState(params, exp_avgs, exp_avg_sqs, None, grad2d, count, max_radii)
    return loss, state, record, _AuxGrads(grads.pose_embeds, grads.post_params)


def _optimized(
    spec: StepSpec,
    state: StepState,
    grads: _Params,
    inputs: StepInputs,
    is_visible: Array,
    is_active: Array | None,
) -> tuple[_Params, _Params, _Params]:
    """New parameters and moments of the visible Gaussians."""
    # The regularization also moves the Gaussians that no camera sees.
    is_dense = {"scales": spec.loss.scale_reg > 0, "opacities": spec.loss.opacity_reg > 0}
    new: tuple[_Params, _Params, _Params] = ({}, {}, {})
    names = list(NAMES)
    if spec.backend != "jax" and not any(is_dense.values()):
        if spec.backend == "cute":
            from .._src.cute.selective_adam import selective_adam_fused6_cute as fused_adam
        else:
            from .._src.pallas.selective_adam import selective_adam_fused6_pallas as fused_adam

        groups, names = [state.params, grads, state.exp_avgs, state.exp_avg_sqs], []
        if spec.shN_moments != "float32":
            # The kernel does not know this storage, and only updates the other parameters.
            empty = jnp.zeros((spec.capacity, 0, 3), dtype=jnp.float32)
            groups, names = [group | {"shN": empty} for group in groups], ["shN"]
        params, gradients, avgs, avg_sqs = map(_in_order, groups)
        updated = fused_adam(
            params, gradients, avgs, avg_sqs, is_visible, inputs.learning_rates, B1, B2, EPS
        )
        new = _named(updated[0]), _named(updated[1]), _named(updated[2])

    for name in names:
        rows = is_active if is_dense.get(name) else is_visible
        rate = inputs.learning_rates[NAMES.index(name)]
        param, grad = state.params[name], grads[name]
        m, v = state.exp_avgs[name], state.exp_avg_sqs[name]
        if name == "shN" and spec.shN_moments in ("bfloat16_row", "rmsprop_row"):
            assert spec.render.sh_degree is not None
            active = max(3 * ((spec.render.sh_degree + 1) ** 2 - 1), 1)
            param, m, v = _selective_adam_row_v_jax(
                param, grad, m, v, rows, rate, B1, B2, EPS, active_elems=active
            )
        else:
            m32, v32 = m.astype(jnp.float32), v.astype(jnp.float32)
            param, m32, v32 = adam(param, grad, m32, v32, rows, rate, B1, B2, EPS)
            if v.dtype == jnp.bfloat16:
                assert inputs.rounding_seed is not None
                v32 = _f32_to_bf16_sr(v32, inputs.rounding_seed)
            m, v = m32.astype(m.dtype), v32
        for group, x in zip(new, (param, m, v), strict=True):
            group[name] = x
    return new
