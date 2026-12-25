# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Coarse-to-fine schedule for the training of dynamic scenes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TwoStageScheduleStep:
    """Schedule entry returned by :meth:`TwoStageScheduler.step`.

    Attributes:
        stage: ``"coarse"`` or ``"fine"``.
        frame_index: Index of the frame to train on at this step.
        shuffle: ``False`` in the coarse stage and ``True`` in the fine stage.
    """

    stage: str  # "coarse" or "fine"
    frame_index: int
    shuffle: bool


class TwoStageScheduler:
    """Which frame of a dynamic scene each step trains on.

    The coarse stage fits a single frame, and the fine stage all of them.

    Args:
        coarse_steps: Number of steps of the coarse stage.
        fine_steps: Number of steps of the fine stage.
        coarse_frame_index: Frame of the coarse stage.
    """

    def __init__(
        self,
        coarse_steps: int,
        fine_steps: int,
        coarse_frame_index: int = 0,
    ) -> None:
        if coarse_steps < 0 or fine_steps < 0:
            raise ValueError("coarse_steps and fine_steps must be nonnegative")
        self.coarse_steps = int(coarse_steps)
        self.fine_steps = int(fine_steps)
        self.coarse_frame_index = int(coarse_frame_index)

    def step(self, global_step: int, num_frames: int) -> TwoStageScheduleStep:
        """Return the stage, frame index and shuffle flag for ``global_step``.

        Steps before ``coarse_steps`` belong to the coarse stage and use
        ``coarse_frame_index`` with ``shuffle=False``. Every later step belongs to the fine
        stage, with frame index ``(global_step - coarse_steps) % num_frames`` and
        ``shuffle=True``; ``fine_steps`` does not end the fine stage.

        Raises:
            ValueError: If ``global_step`` is negative, ``num_frames`` is not positive, or
                ``coarse_frame_index`` is outside ``[0, num_frames)``.
        """
        if global_step < 0:
            raise ValueError(f"global_step must be nonnegative, got {global_step}")
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        if not (0 <= self.coarse_frame_index < num_frames):
            raise ValueError(
                f"coarse_frame_index {self.coarse_frame_index} out of range [0, {num_frames})"
            )
        if global_step < self.coarse_steps:
            return TwoStageScheduleStep(
                stage="coarse",
                frame_index=self.coarse_frame_index,
                shuffle=False,
            )
        return TwoStageScheduleStep(
            stage="fine",
            frame_index=(global_step - self.coarse_steps) % num_frames,
            shuffle=True,
        )


__all__ = ["TwoStageScheduleStep", "TwoStageScheduler"]
