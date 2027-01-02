# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Settings of the training."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Literal, get_args

import numpy as np

from ..data._loading import DEFAULT_NUM_WORKERS
from ..densify import DefaultStrategy, FastStrategy, MCMCStrategy
from ..rendering._config import DepthMode, RenderMethod
from ._scaling import StepScaler

PostProcessing = Literal["none", "bilateral_grid", "ppisp"]
Storage = Literal["compact", "float32", "rmsprop_row"]

#: Decay rates of the two Adam moments, and what is added to the root of the second one.
B1, B2, EPS = 0.9, 0.999, 1e-15


def _parse_step_schedule_arg(
    spec: str, *, field_name: str, value_name: str
) -> tuple[tuple[int, int], ...]:
    """Parse a comma-separated ``until_step:<value>`` schedule string."""
    text = spec.strip()
    if not text:
        return ()
    pairs: list[tuple[int, int]] = []
    for raw_item in text.split(","):
        item = raw_item.strip()
        parts = item.split(":")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(
                f"Invalid {field_name} entry {raw_item!r}; expected 'until_step:{value_name}'"
            )
        try:
            until_step = int(parts[0].strip())
            value = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid {field_name} entry {raw_item!r}; step and {value_name} must be integers"
            ) from exc
        if until_step < 0 or value < 1:
            raise ValueError(
                f"{field_name} entries must satisfy until_step >= 0 and {value_name} >= 1, "
                f"got {(until_step, value)!r}"
            )
        pairs.append((until_step, value))
    return tuple(sorted(pairs, key=lambda pair: pair[0]))


def parse_resolution_schedule_arg(spec: str) -> tuple[tuple[int, int], ...]:
    """Parse a comma-separated ``until_step:factor`` resolution schedule string.

    An empty or whitespace-only string returns ``()``. For example, ``"4000:4,10000:2"``
    returns ``((4000, 4), (10000, 2))``. Raises ``ValueError`` on malformed entries or
    values outside ``until_step >= 0`` and ``factor >= 1``.
    """
    return _parse_step_schedule_arg(spec, field_name="resolution_schedule", value_name="factor")


def parse_batch_schedule_arg(spec: str) -> tuple[tuple[int, int], ...]:
    """Parse a comma-separated ``until_step:num_images`` batch schedule string.

    An empty or whitespace-only string returns ``()``. For example, ``"800:4,1000:2"``
    returns ``((800, 4), (1000, 2))``. Raises ``ValueError`` on malformed entries or
    values outside ``until_step >= 0`` and ``num_images >= 1``.
    """
    return _parse_step_schedule_arg(spec, field_name="batch_schedule", value_name="num_images")


@dataclasses.dataclass(frozen=True, kw_only=True)
class TrainConfig:
    """Settings of :func:`create_state`, :func:`train_step` and :func:`train_and_evaluate`.

    Immutable and hashable. ``dataclasses.replace(config, ...)`` returns a changed copy. A learning
    rate of 0 keeps parameters as they are.

    Attributes:
        method: ``"3dgs"``, ``"2dgs"`` or ``"3dgut"``, see :class:`~splatax.RenderConfig`. Cameras
            with lens distortion or a rolling shutter always render with ``"3dgut"``.
        strategy: How the number of Gaussians changes: :class:`~splatax.densify.DefaultStrategy`,
            :class:`~splatax.densify.MCMCStrategy` or, for short trainings,
            :class:`~splatax.densify.FastStrategy`. With ``"3dgut"``, only the second one adds
            Gaussians.
        max_steps: Number of steps of :func:`train_and_evaluate`, and length of the decays of the
            learning rates.
        batch_schedule: Pairs ``(until_step, num_images)``. :func:`train_and_evaluate` trains with
            the ``num_images`` of the first pair with ``step < until_step``, and with one image per
            step after the last pair. The images need the same size. The loss is their mean, and all
            learning rates are multiplied by their number divided by the largest one.
        sh_degree: Highest degree of the spherical harmonics (SH) that represent the colors.
        sh_degree_interval: Steps between the activations of two SH degrees, starting with
            degree 0.
        init_opacity: Opacity of the initial Gaussians. Used by :func:`train_and_evaluate` only.
        init_scale: Factor on the initial scales, which are the RMS distances of the points to
            their three nearest neighbors. Used by :func:`train_and_evaluate` only.
        means_lr: Learning rate of the positions, multiplied by the ``scene_scale`` of
            :func:`create_state`.
        means_lr_final: Learning rate of the positions after an exponential decay over
            ``max_steps``, also multiplied by the scene scale. ``None`` keeps ``means_lr``.
        means_lr_delay_steps: Length of a warm-up of the decaying learning rate in steps.
        means_lr_delay_mult: Factor on the learning rate at the start of this warm-up.
        scales_lr: Learning rate of the logarithmic scales.
        scales_lr_final: Learning rate of the scales after an exponential decay over ``max_steps``.
            ``None`` keeps ``scales_lr``.
        opacities_lr: Learning rate of the opacity logits.
        opacities_lr_final: The same as ``scales_lr_final`` for the opacity logits.
        quats_lr: Learning rate of the quaternions.
        quats_lr_final: The same as ``scales_lr_final`` for the quaternions.
        sh0_lr: Learning rate of the SH coefficients of degree 0.
        shN_lr: Learning rate of the SH coefficients of higher degrees, ``shN``.
        storage: Types of the arrays between two steps. The steps compute with float32.
            ``"compact"`` keeps ``shN`` as float16 with both Adam moments together in 16 bits, and
            the other moments as bfloat16. Values that change little in a step are rounded up or
            down at random, so that they do not stop. ``"float32"`` rounds nothing and takes 2.4
            times the memory for degree 3. ``"rmsprop_row"`` has only one second moment per Gaussian
            for all of ``shN``, which takes the least memory.
        shN_update_every: Number of steps after which the GPU back ends update ``shN``, from 1 to
            32. They then apply the updates of all these steps in one pass over the memory, which
            is much faster. The images in between show coefficients that are up to this number of
            steps old. The gradients that wait take 6 bytes per Gaussian and image. With ``C``
            images per step, the number of steps is therefore ``shN_update_every // C``, at least 1.
        shn_active_ratio: Fraction of the Gaussians whose ``shN`` is rendered and trained: those
            with the largest second moments. Values below 1 require the storage ``"rmsprop_row"``
            and have an effect only on the Pallas backend with one camera per step.
        shn_active_start_iter: First step with this selection.
        shn_active_update_every: Steps between two updates of its threshold.
        resolution_schedule: Pairs ``(until_step, factor)``. The images are downsampled by the
            ``factor`` of the first pair with ``step < until_step``, unless a side would become
            shorter than 16 pixels.
        tile_bwd_keep_ratio: Expected fraction of the screen tiles that pass on their gradient.
            Tiles with a large gradient are kept more often.
        tile_bwd_start_iter: First step with this sampling.
        tile_bwd_stop_iter: First step after this sampling. ``None`` samples until the end.
        min_transmittance: The training leaves out what lies behind the Gaussian at which the
            transmittance of a pixel would fall to this. Larger values take less time. Supported
            across all backends for ``"3dgs"`` (on Pallas, for tiles of 16 pixels).
        adam_bias_correction: Whether to correct the bias of the Adam moments.
        ssim_lambda: Weight of the SSIM term in the image loss
            ``(1 - ssim_lambda) * L1 + ssim_lambda * (1 - SSIM) + l2_lambda * L2``.
        ssim_window: Width of the window of SSIM in pixels, an odd number.
        l2_lambda: Weight of the mean squared error in the image loss.
        opacity_reg: Weight of the mean opacity in the loss.
        opacity_entropy: Weight of the entropy of visible opacities with ``FastStrategy``.
            Applied separately from Adam's moments on alternate steps during the first half
            of each period after a periodic prune, until splitting ends. Zero disables it.
        scale_reg: Weight of the mean scale in the loss.
        normal_loss_weight: Weight of the loss between the rendered normals and the normals of the
            depth map. ``"2dgs"`` only.
        normal_loss_depth: Depth map that these normals are computed from, ``"expected"`` or
            ``"accumulated"``.
        normal_start_iter: Step after which the normal loss is active, or 0 for all steps.
        dist_loss_weight: Weight of the depth distortion loss. ``"2dgs"`` only.
        dist_start_iter: Step after which the distortion loss is active, or 0 for all steps.
        near: Smallest rendered depth. ``None`` selects 0.2 for ``"2dgs"`` and 0.01 otherwise.
        far: Largest rendered depth. ``None`` selects 200 for ``"2dgs"`` and 1e10 otherwise.
        depth_loss: Whether to compare the rendered depth with the sparse depths of the
            :class:`Batch`: the L1 distance of the inverse depths times the scene scale.
        depth_lambda: Weight of the depth loss.
        pose_opt: Whether to optimize a correction of the camera pose of every training image.
        pose_opt_lr: Learning rate of the pose corrections.
        pose_opt_reg: Weight decay of the pose corrections.
        post_processing: Color correction of the renders in the loss: ``"none"``,
            ``"bilateral_grid"`` (see :class:`~splatax.nn.BilateralGrid`) or ``"ppisp"`` (see
            :class:`~splatax.nn.PPISP`).
        bilateral_grid_shape: Number of grid cells in x, y and luminance.
        bilateral_grid_lr: Learning rate of the bilateral grids.
        bilateral_grid_tv_weight: Weight of the total variation of the grids in the loss.
        ppisp_lr: Learning rate of the PPISP parameters.
        ppisp_reg_weight: Factor on the regularization of :class:`~splatax.nn.PPISPConfig` in the
            loss.
        lpips_net: Network of the LPIPS metric in :func:`evaluate`, ``"alex"`` or ``"vgg"``.
        eval_color_correct: Whether :func:`evaluate` also reports the metrics of color-corrected
            renders.
        antialiased: Whether to use the antialiasing of Mip-Splatting. ``"3dgs"`` only.
        tile_size: Side length of the screen tiles in pixels.
        seed: Seed of the image order in :func:`train_and_evaluate` and of the random numbers of
            the strategy, the tile sampling and the rounding of ``storage``.
        deterministic: Whether to use bitwise-reproducible gradients. ``"3dgs"`` only, see
            :class:`~splatax.RenderConfig`.
        use_bucketing: Whether to pad the arrays to a capacity (see
            :func:`splatax.densify.bucket_capacity`), so that a new number of Gaussians does not
            always need a new compilation.
        bucket_min_size: Smallest capacity.
        bucket_step: Distance between the capacities. ``None`` selects powers of two and, for large
            scenes, quarters between them.
        cache_images: Whether to keep the decoded images in host memory. ``"auto"`` does so up to
            4 GiB. Used by :func:`train_and_evaluate` only.
        num_workers: Number of processes that load images otherwise. Used by
            :func:`train_and_evaluate` only.
        normalize: Whether the input cameras and points were normalized (``None``: unknown).
            Training does not use it. It is stored in checkpoints, which can then only be resumed
            in the same frame.
    """

    method: RenderMethod = "3dgs"
    strategy: DefaultStrategy | FastStrategy | MCMCStrategy = DefaultStrategy()
    max_steps: int = 30_000
    batch_schedule: tuple[tuple[int, int], ...] = ()
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opacity: float = 0.1
    init_scale: float = 1.0
    means_lr: float = 1.6e-4
    means_lr_final: float | None = None
    means_lr_delay_steps: int = 0
    means_lr_delay_mult: float = 1.0
    scales_lr: float = 5e-3
    scales_lr_final: float | None = None
    opacities_lr: float = 5e-2
    opacities_lr_final: float | None = None
    quats_lr: float = 1e-3
    quats_lr_final: float | None = None
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20.0
    storage: Storage = "compact"
    shN_update_every: int = 10
    shn_active_ratio: float = 1.0
    shn_active_start_iter: int = 15_000
    shn_active_update_every: int = 500
    resolution_schedule: tuple[tuple[int, int], ...] = ()
    tile_bwd_keep_ratio: float = 1.0
    tile_bwd_start_iter: int = 0
    tile_bwd_stop_iter: int | None = None
    min_transmittance: float = 1e-4
    adam_bias_correction: bool = True
    ssim_lambda: float = 0.2
    ssim_window: int = 11
    l2_lambda: float = 0.0
    opacity_reg: float = 0.0
    opacity_entropy: float = 0.0
    scale_reg: float = 0.0
    normal_loss_weight: float = 0.0
    normal_loss_depth: DepthMode = "expected"
    normal_start_iter: int = 0
    dist_loss_weight: float = 0.0
    dist_start_iter: int = 0
    near: float | None = None
    far: float | None = None
    depth_loss: bool = False
    depth_lambda: float = 1e-2
    pose_opt: bool = False
    pose_opt_lr: float = 1e-5
    pose_opt_reg: float = 1e-6
    post_processing: PostProcessing = "none"
    bilateral_grid_shape: tuple[int, int, int] = (16, 16, 8)
    bilateral_grid_lr: float = 2e-3
    bilateral_grid_tv_weight: float = 10.0
    ppisp_lr: float = 2e-3
    ppisp_reg_weight: float = 1.0
    lpips_net: Literal["alex", "vgg"] = "alex"
    eval_color_correct: bool = False
    antialiased: bool = False
    tile_size: int = 16
    seed: int = 42
    deterministic: bool = False
    use_bucketing: bool = True
    bucket_min_size: int = 1024
    bucket_step: int | None = None
    cache_images: bool | Literal["auto"] = "auto"
    num_workers: int = DEFAULT_NUM_WORKERS
    normalize: bool | None = None

    def __post_init__(self) -> None:
        # Tuples keep the settings hashable. Sort stably by step so equal cutoffs keep order.
        for name in ("resolution_schedule", "batch_schedule"):
            pairs = tuple(
                sorted(((int(s), int(x)) for s, x in getattr(self, name)), key=lambda pair: pair[0])
            )
            object.__setattr__(self, name, pairs)
            if any(until < 0 or x < 1 for until, x in pairs):
                what = "factor" if name == "resolution_schedule" else "num_images"
                raise ValueError(
                    f"{name} entries must be (until_step >= 0, {what} >= 1), got {pairs}"
                )
        object.__setattr__(self, "bilateral_grid_shape", tuple(self.bilateral_grid_shape))

        choices: dict[str, tuple[Any, ...]] = {
            "method": get_args(RenderMethod),
            "storage": get_args(Storage),
            "normal_loss_depth": get_args(DepthMode),
            "post_processing": get_args(PostProcessing),
            "sh_degree": (0, 1, 2, 3, 4),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if not isinstance(self.strategy, (DefaultStrategy, FastStrategy, MCMCStrategy)):
            raise ValueError(
                "strategy must be a DefaultStrategy, a FastStrategy or an MCMCStrategy, got "
                f"{self.strategy!r}"
            )
        if not math.isfinite(self.opacity_entropy) or self.opacity_entropy < 0:
            raise ValueError("opacity_entropy must be finite and nonnegative")
        if self.opacity_entropy and not isinstance(self.strategy, FastStrategy):
            raise ValueError("opacity_entropy requires FastStrategy")
        if self.ssim_window < 1 or self.ssim_window % 2 == 0:
            raise ValueError(f"ssim_window must be odd and positive, got {self.ssim_window}")
        if not 1 <= self.shN_update_every <= 32:
            raise ValueError(f"shN_update_every must be in [1, 32], got {self.shN_update_every}")
        for name in ("shn_active_ratio", "tile_bwd_keep_ratio", "min_transmittance"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {getattr(self, name)}")
        if self.shn_active_ratio < 1.0 and self.storage != "rmsprop_row":
            raise ValueError("shn_active_ratio < 1 requires storage='rmsprop_row'")
        if self.normal_loss_depth == "accumulated" and self.depth_loss:
            raise ValueError("depth_loss=True requires normal_loss_depth='expected'")
        if self.antialiased and self.method != "3dgs":
            raise ValueError(f"antialiased=True requires method='3dgs', got {self.method!r}")

    def scaled_steps(self, factor: float) -> TrainConfig:
        """Return the settings for a training that lasts ``factor`` times as many steps.

        As in gsplat, multiply step numbers by the factor and truncate towards zero.
        This scales the total, SH degree interval and strategy schedule, plus splatax
        training phases. Rates, image counts, thresholds and Gaussian limits stay fixed.
        Pass the original, unscaled settings once, including when resuming a checkpoint.
        """
        scale = StepScaler(factor)
        total = scale.total(self.max_steps)
        if factor == 1:
            return self
        return dataclasses.replace(
            self,
            max_steps=total,
            sh_degree_interval=scale.period(self.sh_degree_interval),
            strategy=scale.strategy(self.strategy),
            means_lr_delay_steps=scale(self.means_lr_delay_steps),
            batch_schedule=scale.schedule(self.batch_schedule),
            resolution_schedule=scale.schedule(self.resolution_schedule),
            shn_active_start_iter=scale(self.shn_active_start_iter),
            shn_active_update_every=scale.period(self.shn_active_update_every),
            tile_bwd_start_iter=scale(self.tile_bwd_start_iter),
            tile_bwd_stop_iter=None
            if self.tile_bwd_stop_iter is None
            else scale(self.tile_bwd_stop_iter),
        )

    @classmethod
    def fast(
        cls, max_steps: int = 1000, *, fewer_gaussians: bool = False, **settings: Any
    ) -> TrainConfig:
        """Settings of a short training with the quality of the default one of 30,000 steps.

        They follow `InstantGS <https://arxiv.org/abs/2612.29510>`_. A step trains with four images,
        and near the end with two. The images are small at first. The loss compares them with a
        small window of SSIM and the squared error, the learning rates are higher and fall faster,
        and :class:`~splatax.densify.FastStrategy` adds the Gaussians.

        Args:
            max_steps: Number of steps, with which all other points in time scale.
            fewer_gaussians: Limit growth to 1.9 million and raise the split threshold.
                Increase the image resolution and SH degree earlier, emphasize SSIM, and
                adjust the learning rates of colors and opacities. Reduce opacity entropy
                after periodic pruning, then prune by importance at 75% of training.
            settings: Other fields of this class. A supplied strategy replaces the preset strategy.
        """

        def at(fraction: float) -> int:
            return max(round(fraction * max_steps), 1)

        strategy = FastStrategy(
            refine_start_iter=at(0.06),
            refine_stop_iter=at(0.7),
            refine_every=at(0.04),
            prune_every=5 * at(0.04),
        )
        defaults: dict[str, Any] = {
            "strategy": strategy,
            "batch_schedule": ((at(0.8), 4), (max_steps, 2)),
            "resolution_schedule": ((at(0.4), 4), (at(0.6), 2)),
            "sh_degree_interval": at(0.2),
            "init_opacity": 0.2,
            "means_lr_final": 5e-6,
            "scales_lr": 0.04,
            "scales_lr_final": 0.01,
            "opacities_lr_final": 0.01,
            "quats_lr": 4e-3,
            "quats_lr_final": 2e-3,
            "shN_lr": 1e-3,
            "ssim_lambda": 0.65,
            "ssim_window": 3,
            "l2_lambda": 6.0,
            "min_transmittance": 1e-3,
        }
        if fewer_gaussians:
            defaults.update(
                strategy=dataclasses.replace(
                    strategy,
                    cap_max=1_900_000,
                    grow_grad2d=0.00055,
                    final_prune_iter=at(0.75) if at(0.75) < max_steps else None,
                    final_prune_opa=0.03,
                    final_prune_metric="importance",
                ),
                opacity_entropy=0.03,
                resolution_schedule=((at(0.3), 4), (at(0.55), 2)),
                sh_degree_interval=at(0.15),
                sh0_lr=3.5e-3,
                shN_lr=1.5e-3,
                opacities_lr_final=0.02,
                ssim_lambda=0.8,
            )
        return cls(max_steps=max_steps, **defaults | settings)


def means_learning_rate(config: TrainConfig, scene_scale: float, step: int) -> float:
    """Learning rate of the positions at step ``step``: log-linear decay with a sine warm-up."""
    first = config.means_lr * scene_scale
    if config.means_lr_final is None:
        return first
    delay = 1.0
    if config.means_lr_delay_steps > 0:
        fraction = min(max(step / config.means_lr_delay_steps, 0.0), 1.0)
        mult = config.means_lr_delay_mult
        delay = mult + (1.0 - mult) * math.sin(0.5 * math.pi * fraction)
    return delay * _decayed(config, first, config.means_lr_final * scene_scale, step)


def _decayed(config: TrainConfig, first: float, last: float | None, step: int) -> float:
    """Learning rate at step ``step`` with an exponential decay from ``first`` to ``last``."""
    if last is None or (first <= 0.0 and last <= 0.0):
        return first
    t = min(max(step / max(config.max_steps, 1), 0.0), 1.0)
    return math.exp(math.log(max(first, 1e-30)) * (1.0 - t) + math.log(max(last, 1e-30)) * t)


def learning_rates(config: TrainConfig, means_lr: float, step: int) -> np.ndarray:
    """Learning rates of the parameters in the order of ``NAMES``, with the bias correction."""
    rates = [
        means_lr,
        _decayed(config, config.scales_lr, config.scales_lr_final, step),
        _decayed(config, config.quats_lr, config.quats_lr_final, step),
        _decayed(config, config.opacities_lr, config.opacities_lr_final, step),
        config.sh0_lr,
        config.shN_lr,
    ]
    if config.batch_schedule:
        factor = num_images(config, step) / max(n for _, n in config.batch_schedule)
        rates = [rate * factor for rate in rates]
    if config.adam_bias_correction:
        second = math.sqrt(1.0 - B2 ** (step + 1))
        first = [1.0 - B1 ** (step + 1)] * len(rates)
        if config.storage == "rmsprop_row":
            first[-1] = 1.0  # There are no first moments.
        rates = [rate * (second / f) for rate, f in zip(rates, first, strict=True)]
    return np.asarray(rates, dtype=np.float32)


def num_images(config: TrainConfig, step: int) -> int:
    """Number of images of step ``step``."""
    return next((n for until, n in config.batch_schedule if step < until), 1)


def downsampling(config: TrainConfig, step: int) -> int:
    """Factor by which the images of step ``step`` are downsampled."""
    return next((f for until, f in config.resolution_schedule if step < until), 1)


def current_sh_degree(config: TrainConfig, step: int) -> int:
    """Degree of the spherical harmonics at step ``step``."""
    return min(step // max(config.sh_degree_interval, 1), config.sh_degree)


def random_seed(config: TrainConfig, step: int, factor: int) -> np.int32:
    """Another seed for each step."""
    return np.uint32((step ^ (config.seed * factor)) & 0xFFFFFFFF).astype(np.int32)


def geometry_weights(config: TrainConfig, step: int) -> tuple[float, float]:
    """Weights of the normal and the distortion loss at step ``step``."""
    if config.method != "2dgs":
        return 0.0, 0.0
    normal, dist = config.normal_loss_weight, config.dist_loss_weight
    if 0 < config.normal_start_iter and step <= config.normal_start_iter:
        normal = 0.0
    if 0 < config.dist_start_iter and step <= config.dist_start_iter:
        dist = 0.0
    return max(float(normal), 0.0), max(float(dist), 0.0)
