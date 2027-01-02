# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""The state that training steps take and return."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from .._src.backend import use_pallas
from .._src.compilation import zeros
from .._src.pytree import PyTreeNode, field
from ..densify import (
    DefaultStats,
    DefaultStrategy,
    FastStrategy,
    MCMCStrategy,
    bucket_capacity,
)
from ..densify._ops_mcmc import num_new_gaussians
from ..densify._padding import resized, resized_gaussians
from ..gaussians import Gaussians
from ..nn._bilateral_grid import _initial_bilateral_grid
from ..nn._pose_correction import _initial_pose_embeds
from ..nn._ppisp import _initial_ppisp_params
from ..optim._selective_adam import MomentStorage, moment_specs
from ._config import Storage, TrainConfig
from ._pairs import PairBuffer, empty_record
from ._pending import PendingUpdates, apply_updates


class AuxState(NamedTuple):
    """Corrections of the training images that are optimized together with the Gaussians.

    Attributes:
        pose_embeds: Corrections of the camera poses for :func:`splatax.nn.correct_poses`, with
            ``TrainConfig.pose_opt``.
        pose_opt_state: State of their optimizer.
        post_params: Parameters for :func:`splatax.nn.apply_bilateral_grid` or
            :func:`splatax.nn.apply_ppisp`, with ``TrainConfig.post_processing``.
        post_opt_state: State of their optimizer.
    """

    pose_embeds: Array | None = None
    pose_opt_state: Any = None
    post_params: Any = None
    post_opt_state: Any = None


class TrainState(PyTreeNode):
    """Model, optimizer and strategy between two training steps.

    An immutable pytree that :func:`create_state` makes and :func:`train_step` maps to the next one.
    All arrays with one row per Gaussian are padded to the same capacity with
    ``TrainConfig.use_bucketing``. Only their first ``num_gaussians`` rows are meaningful, which
    :attr:`gaussians` returns.

    Attributes:
        step: Number of steps so far.
        num_gaussians: Number of Gaussians.
        params: Trained parameters, padded, in the types of ``TrainConfig.storage``.
        exp_avg: First moments of Adam, padded.
        exp_avg_sq: Second moments of Adam, padded. With the storage ``"compact"``, those of ``shN``
            are codes for both moments, and ``exp_avg`` has none for it.
        pending: Gradients of the last steps that are missing in ``shN`` and its moments, see
            ``TrainConfig.shN_update_every``. :attr:`gaussians` includes them.
        stats: Statistics of the strategy, padded. Arrays that are not in use have one element.
        key: Random key of the strategy.
        aux: Corrections of the training images.
        extras: Further arrays with one row per Gaussian, padded with zeros. A new Gaussian gets a
            copy of the row of the one it comes from.
        shn_threshold: Second moment up to which the row of ``shN`` is left out, see
            ``TrainConfig.shn_active_ratio``. Negative if all are in use.
        sorted_at: Step after which the Gaussians were last sorted along a space-filling curve, or
            -1. This speeds up the rendering of large scenes.
        planned_capacity: Number of rows that the arrays get when they are full, or 0 if there is
            no plan yet. On a GPU, other threads already compile for it.
        pairs: Memory for the (tile, Gaussian) pairs.
        config: Settings.
        scene_scale: Size of the scene, which multiplies the learning rate of the positions and the
            size thresholds of the strategy.
    """

    step: int
    num_gaussians: int
    params: Gaussians
    exp_avg: Gaussians
    exp_avg_sq: Gaussians
    pending: PendingUpdates
    stats: DefaultStats
    key: Array
    aux: AuxState
    extras: dict[str, Array]
    shn_threshold: float
    sorted_at: int
    planned_capacity: int
    pairs: PairBuffer
    config: TrainConfig = field(pytree_node=False)
    scene_scale: float = field(pytree_node=False)

    @property
    def gaussians(self) -> Gaussians:
        """The trained Gaussians, in new float32 arrays that later training steps leave alone."""
        device = array_device(self.params.means)
        return jax.tree.map(
            lambda x: jax.device_put(resized(np.asarray(x), self.num_gaussians), device),
            rendered_gaussians(self),
        )


#: Names of the parameters in the compiled step, its kernels and the checkpoints, in the order of
#: the learning rates, and the fields of :class:`~splatax.Gaussians`.
FIELDS = {
    "means": "means",
    "scales": "log_scales",
    "quats": "quats",
    "opacities": "logit_opacities",
    "sh0": "sh0",
    "shN": "shN",
}
NAMES = tuple(FIELDS)


def to_dict(gaussians: Gaussians) -> dict[str, Array]:
    return {name: getattr(gaussians, field) for name, field in FIELDS.items()}


def from_dict(arrays: Mapping[str, Array]) -> Gaussians:
    return Gaussians(**{field: arrays[name] for name, field in FIELDS.items()})


def array_device(x: Array) -> jax.Device:
    """The device of an array that is not sharded."""
    return next(iter(x.sharding.device_set))


def up_to_date(state: TrainState, *, donate: bool = False) -> TrainState:
    """``state`` after the updates of ``shN`` that wait in ``state.pending``.

    With ``donate``, the new state takes over the memory of the old one.
    """
    if state.pending.num_steps == 0:
        return state
    params, exp_avgs, exp_avg_sqs = map(to_dict, (state.params, state.exp_avg, state.exp_avg_sq))
    apply_updates(state.pending, params, exp_avgs, exp_avg_sqs, state.shn_threshold, donate=donate)
    return state.replace(
        params=from_dict(params),
        exp_avg=from_dict(exp_avgs),
        exp_avg_sq=from_dict(exp_avg_sqs),
        pending=state.pending._replace(numbers=()) if donate else PendingUpdates(),
    )


def rendered_gaussians(state: TrainState) -> Gaussians:
    """The float32 parameters without the rows of ``shN`` that ``shn_active_ratio`` leaves out."""
    params = (state := up_to_date(state)).params
    assert params.shN is not None
    params = params.replace(shN=params.shN.astype(jnp.float32))
    if state.shn_threshold >= 0.0:
        assert state.exp_avg_sq.shN is not None
        active = state.exp_avg_sq.shN > jnp.float32(state.shn_threshold)
        params = params.replace(shN=jnp.where(active, params.shN, jnp.float32(0.0)))
    return params


def first_capacity(config: TrainConfig, n: int, step: int, device: jax.Device) -> int:
    """Number of rows for the ``n`` Gaussians before step ``step`` of a training.

    On a GPU, where unused rows take almost no time, it leaves room for the Gaussians that the
    strategy will add, so that the arrays do not have to grow at once.
    """
    strategy, stop = config.strategy, min(config.strategy.refine_stop_iter, config.max_steps)
    if config.use_bucketing and device.platform == "gpu":
        if isinstance(strategy, MCMCStrategy):
            for s in range(step, stop):
                if strategy.refines_at(s):
                    n += num_new_gaussians(n, strategy.cap_max)
            return max(-(-n // 1024) * 1024, config.bucket_min_size)
        if isinstance(strategy, FastStrategy):
            # A split creates at most one extra row per Gaussian. Small scenes and
            # short runs may never be able to reach the configured limit.
            first = max(step, strategy.refine_start_iter + 1)
            every = strategy.refine_every
            for s in range(-(-first // every) * every, stop, every):
                if n >= strategy.cap_max:
                    break
                if not strategy.prune_fraction or s % strategy.prune_every:
                    n = min(2 * n, strategy.cap_max)
            return max(-(-n // 1024) * 1024, config.bucket_min_size)
        if max(step, strategy.refine_start_iter) < stop:
            n = max(n, min(4 * n, 1 << 20, most_gaussians(strategy)))
    return training_capacity(config, n)


def most_gaussians(strategy: DefaultStrategy | FastStrategy | MCMCStrategy) -> int:
    """Number of Gaussians up to which the strategy adds more."""
    if isinstance(strategy, DefaultStrategy):
        return 1 << 31 if strategy.grow_budget_max is None else strategy.grow_budget_max
    return strategy.cap_max


def training_capacity(config: TrainConfig, n: int, previous: int = 0) -> int:
    """Number of rows for ``n`` Gaussians.

    ``previous`` stays while more than 1/16 of it is used, and with ``FastStrategy`` as long as it
    suffices, because a short training has no time to compile again.
    """
    if not config.use_bucketing:
        return n
    is_fixed = isinstance(config.strategy, FastStrategy)
    if (0 if is_fixed else previous // 16) < n <= previous:
        return previous
    return bucket_capacity(n, min_size=config.bucket_min_size, step=config.bucket_step)


def final_capacity(config: TrainConfig, n: int, previous: int) -> int:
    """Number of rows when the strategy adds no more Gaussians."""
    if isinstance(config.strategy, FastStrategy):
        return previous
    return min(training_capacity(config, n), previous)


def uses_stats(config: TrainConfig, step: int) -> bool:
    """Whether step ``step`` collects statistics for the strategy."""
    strategy = config.strategy
    return not isinstance(strategy, MCMCStrategy) and step < strategy.refine_stop_iter


def uses_radii(config: TrainConfig, step: int) -> bool:
    """Whether they include the largest radius of each Gaussian in the images."""
    strategy = config.strategy
    return (
        isinstance(strategy, DefaultStrategy)
        and strategy.refine_scale2d_stop_iter > 0
        and uses_stats(config, step)
    )


def empty_stats(
    config: TrainConfig, step: int, capacity: int, device: jax.Device, num_initial: int
) -> DefaultStats:
    """Statistics of no steps, for step ``step``."""

    has_stats = uses_stats(config, step)
    is_used = (has_stats, has_stats, uses_radii(config, step))
    specs = [((capacity if used else 1,), jnp.float32) for used in is_used]
    grad2d, count, radii = zeros(device, *specs)
    return DefaultStats(grad2d, count, radii, num_initial)


def pose_optimizer(learning_rate: float, weight_decay: float) -> optax.GradientTransformation:
    return optax.adamw(learning_rate, weight_decay=weight_decay, eps=1e-15)


def post_optimizer(learning_rate: float) -> optax.GradientTransformation:
    return optax.adam(learning_rate, eps=1e-15)


def post_learning_rate(config: TrainConfig) -> float:
    is_grid = config.post_processing == "bilateral_grid"
    return config.bilateral_grid_lr if is_grid else config.ppisp_lr


def _initial_aux(config: TrainConfig, num_views: int, num_cameras: int) -> AuxState:
    pose = post = pose_state = post_state = None
    if config.pose_opt:
        pose = _initial_pose_embeds(num_views)
        pose_state = pose_optimizer(config.pose_opt_lr, config.pose_opt_reg).init(pose)
    if config.post_processing == "bilateral_grid":
        post = _initial_bilateral_grid(num_views, config.bilateral_grid_shape)
    elif config.post_processing == "ppisp":
        post = _initial_ppisp_params(num_cameras, num_views)
    if post is not None:
        post_state = post_optimizer(post_learning_rate(config)).init(post)
    return AuxState(pose, pose_state, post, post_state)


def _check_platform(config: TrainConfig) -> None:
    """Raise or warn if ``config`` asks for something that this computer cannot do."""
    if config.deterministic:
        # The bilateral grid, 2DGS and 3DGUT still accumulate gradients with float atomics.
        unsupported = []
        if config.method != "3dgs":
            unsupported.append(f"method={config.method!r}")
        if config.post_processing == "bilateral_grid":
            unsupported.append("post_processing='bilateral_grid'")
        if unsupported:
            raise ValueError(
                "deterministic=True supports method='3dgs' without post_processing="
                f"'bilateral_grid'; got {', '.join(unsupported)}"
            )
    if config.shn_active_ratio < 1.0 and not use_pallas(jnp.float32):
        warnings.warn(
            "TrainConfig.shn_active_ratio has no effect: only the Pallas backend can drop "
            "higher-order SH coefficients during training.",
            UserWarning,
            stacklevel=3,
        )
    if config.method == "3dgut" and not isinstance(config.strategy, MCMCStrategy):
        warnings.warn(
            f"{type(config.strategy).__name__} does not add Gaussians with method='3dgut', which "
            "has no gradient for the projected centers. Use MCMCStrategy.",
            UserWarning,
            stacklevel=3,
        )


def create_state(
    gaussians: Gaussians,
    config: TrainConfig = TrainConfig(),
    *,
    scene_scale: float = 1.0,
    num_views: int = 1,
    num_cameras: int = 1,
    extras: Mapping[str, Array] | None = None,
) -> TrainState:
    """State before the first :func:`train_step`.

    Args:
        gaussians: Initial Gaussians, for example of :meth:`splatax.Gaussians.from_points`. They
            are copied.
        config: Settings.
        scene_scale: Size of the scene, which multiplies the learning rate of the positions and the
            size thresholds of the strategy. :func:`train_and_evaluate` uses 1.1 times the largest
            distance of a camera from the mean camera position.
        num_views: Number of training images, for corrections of each image.
        num_cameras: Number of cameras that took them, for corrections of each camera.
        extras: Further arrays with one row per Gaussian that follow the Gaussians through the
            densification, such as labels.
    """
    _check_platform(config)
    n = gaussians.means.shape[0]
    if gaussians.means.ndim != 2 or n == 0:
        raise ValueError(f"Training needs Gaussians of shape (N, 3), got {gaussians.means.shape}")
    if gaussians.sh0 is None or not config.sh_degree <= gaussians.sh_degree <= 4:
        raise ValueError(
            f"TrainConfig.sh_degree={config.sh_degree} needs Gaussians with spherical harmonics "
            "coefficients of this degree, or of a higher one up to 4"
        )
    if gaussians.shN is None:
        gaussians = gaussians.replace(shN=np.zeros((n, 0, 3), dtype=np.float32))
    specs, *moments = stored_shapes(gaussians, config.storage)
    params = jax.tree.map(lambda x, s: np.asarray(x, dtype=s.dtype), gaussians, specs)
    moments = jax.tree.map(lambda s: np.zeros(s.shape, s.dtype), moments)
    device = array_device(jnp.asarray(gaussians.means))
    capacity = first_capacity(config, n, 0, device)
    return place_state(
        TrainState(
            step=0,
            num_gaussians=n,
            params=params,
            exp_avg=moments[0],
            exp_avg_sq=moments[1],
            pending=PendingUpdates(),
            stats=empty_stats(config, 0, capacity, device, n),
            # The default seed (42) gives key(0).
            key=jax.random.key(config.seed ^ 42),
            aux=_initial_aux(config, max(num_views, 1), max(num_cameras, 1)),
            extras={name: np.asarray(x) for name, x in (extras or {}).items()},
            shn_threshold=-1.0,
            sorted_at=-1,
            planned_capacity=0,
            pairs=PairBuffer(empty_record(device)),
            config=config,
            scene_scale=float(scene_scale),
        ),
        device,
    )


def stored_shapes(params: Gaussians, storage: Storage) -> tuple[Gaussians, Gaussians, Gaussians]:
    """Shapes and types of the parameters and of their first and second moments."""
    others: MomentStorage = "float32" if storage == "float32" else "bfloat16"
    of_shN: dict[Storage, MomentStorage] = {
        "compact": "packed",
        "rmsprop_row": "rmsprop_row",
    }
    specs = {}
    for name, x in vars(params).items():
        spec = jax.ShapeDtypeStruct(x.shape, jnp.float32)
        if name != "shN":
            specs[name] = spec, *moment_specs(spec, others)
            continue
        dtype = jnp.float32 if storage == "float32" else jnp.float16
        moments = moment_specs(spec, of_shN.get(storage, others))
        specs[name] = jax.ShapeDtypeStruct(x.shape, dtype), *moments
    first, second, third = (Gaussians(**{k: s[i] for k, s in specs.items()}) for i in range(3))
    return first, second, third


def place_state(state: TrainState, device: jax.Device) -> TrainState:
    """Pad the NumPy arrays of ``state`` to its capacity and move everything to ``device``.

    The new arrays do not share memory with the old ones, because the training steps overwrite them.
    They are committed to the device from the beginning, because the results of a compiled step are:
    JAX would compile it again for the second step otherwise.
    """
    n = state.num_gaussians
    capacity = first_capacity(state.config, n, state.step, device)
    for name, x in state.extras.items():
        if x.shape[:1] != (n,):
            raise ValueError(f"extras[{name!r}] needs {n} rows, one per Gaussian, got {x.shape}")

    def put(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.device_put(x, device), tree)

    def zero_padded(tree: Any) -> Any:
        return put(jax.tree.map(lambda x: resized(x, capacity), tree))

    return state.replace(
        params=put(resized_gaussians(state.params, capacity)),
        exp_avg=zero_padded(state.exp_avg),
        exp_avg_sq=zero_padded(state.exp_avg_sq),
        key=put(state.key),
        aux=put(state.aux),
        extras=zero_padded(state.extras),
    )
