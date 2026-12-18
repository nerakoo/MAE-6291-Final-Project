# Adapted for standalone V2 evaluation. Package imports are local.
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Mixed-batch dispatch for modular Infinigen task rewards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .motion_contact_reward import (
    MotionContactRewardProfile,
    MotionContactRewardStateMachine,
)
from .reward_state import (
    GraspRewardProfile,
    GraspRewardSignals,
    GraspRewardStateMachine,
    SettleConfig,
)
from .schema import TaskSpec

_GRASP_BACKENDS = frozenset(
    {
        "grasp_pick",
        "grasp_lift",
        "grasp_hold",
        "placeholder_pick",
    }
)
_MOTION_CONTACT_BACKENDS = frozenset(
    {
        "contacted_planar_move",
        "touch_contact_hold",
    }
)


@dataclass(frozen=True)
class TaskRewardSignals(GraspRewardSignals):
    """Superset of signals consumed by every modular task reward."""

    com_pos_m: ArrayLike


@dataclass(frozen=True)
class TaskRewardStep:
    """Unified task result returned to the environment reward hooks."""

    ready: NDArray[np.bool_]
    became_ready: NDArray[np.bool_]
    baseline_from_settled_window: NDArray[np.bool_]
    initialization_frames: NDArray[np.int64]
    settle_streak: NDArray[np.int64]
    bottom_baseline_m: NDArray[np.float64]
    root_baseline_m: NDArray[np.float64]
    com_baseline_m: NDArray[np.float64]
    com_baseline_xyz_m: NDArray[np.float64]
    height_delta_m: NDArray[np.float64]
    segment_peak_height_m: NDArray[np.float64]
    displacement_xyz_m: NDArray[np.float64]
    horizontal_displacement_m: NDArray[np.float64]
    fingertip_contact: NDArray[np.bool_]
    movement_contact_qualified: NDArray[np.bool_]
    moved_with_contact: NDArray[np.bool_]
    stable_frame: NDArray[np.bool_]
    frame_condition_met: NDArray[np.bool_]
    consecutive_success_frames: NDArray[np.int64]
    required_success_frames: NDArray[np.int64]
    height_threshold_m: NDArray[np.float64]
    distance_threshold_m: NDArray[np.float64]
    newly_successful: NDArray[np.bool_]
    success: NDArray[np.bool_]
    terminated: NDArray[np.bool_]
    reward: NDArray[np.float64]


class TaskRewardStateMachine:
    """Preserve grasp logic while dispatching mixed task batches.

    Both specialized state machines observe every slot so their initialization
    clocks stay aligned.  Only the state selected by ``TaskSpec.reward_backend``
    contributes reward, termination, and task diagnostics for a slot.
    """

    def __init__(
        self,
        specs: Sequence[TaskSpec],
        *,
        settle_config: SettleConfig,
        grasp_profiles: Mapping[str, GraspRewardProfile],
        motion_contact_profiles: Mapping[str, MotionContactRewardProfile],
    ) -> None:
        if not specs:
            raise ValueError("Task reward state requires at least one task spec")
        self.num_envs = len(specs)
        self.settle_config = settle_config
        self._specs = list(specs)
        self.grasp_state = GraspRewardStateMachine(
            self._mapped_grasp_verbs(self._specs),
            settle_config=settle_config,
            profiles=grasp_profiles,
        )
        self.motion_contact_state = MotionContactRewardStateMachine(
            self._mapped_motion_contact_verbs(self._specs),
            settle_config=settle_config,
            profiles=motion_contact_profiles,
        )
        self._refresh_masks()

    @property
    def specs(self) -> tuple[TaskSpec, ...]:
        """Return the active immutable task vector."""

        return tuple(self._specs)

    @property
    def ready(self) -> NDArray[np.bool_]:
        """Return selected-backend readiness for each environment."""

        return self._select(
            self.grasp_state.ready,
            self.motion_contact_state.ready,
        )

    @property
    def consecutive_success_frames(self) -> NDArray[np.int64]:
        """Return selected-backend success streaks."""

        return self._select(
            self.grasp_state.consecutive_success_frames,
            self.motion_contact_state.consecutive_success_frames,
        )

    @property
    def success(self) -> NDArray[np.bool_]:
        """Return selected-backend latched success."""

        return self._select(
            self.grasp_state.success,
            self.motion_contact_state.success,
        )

    @property
    def bottom_baseline_m(self) -> NDArray[np.float64]:
        """Return bottom-height baselines collected by the grasp state."""

        return self.grasp_state.bottom_baseline_m

    @property
    def root_baseline_m(self) -> NDArray[np.float64]:
        """Return root-height baselines collected by the grasp state."""

        return self.grasp_state.root_baseline_m

    @property
    def com_baseline_m(self) -> NDArray[np.float64]:
        """Return COM-height baselines collected by the grasp state."""

        return self.grasp_state.com_baseline_m

    @property
    def com_baseline_xyz_m(self) -> NDArray[np.float64]:
        """Return complete COM baselines collected by the motion state."""

        return self.motion_contact_state.com_baseline_xyz_m

    @property
    def segment_peak_height_m(self) -> NDArray[np.float64]:
        """Return grasp-segment peak heights."""

        return self.grasp_state.segment_peak_height_m

    @property
    def _baseline_from_settled_window(self) -> NDArray[np.bool_]:
        return self._select(
            self.grasp_state._baseline_from_settled_window,
            self.motion_contact_state._baseline_from_settled_window,
        )

    @property
    def _initialization_frames(self) -> NDArray[np.int64]:
        return self._select(
            self.grasp_state._initialization_frames,
            self.motion_contact_state._initialization_frames,
        )

    @property
    def _settle_streak(self) -> NDArray[np.int64]:
        return self._select(
            self.grasp_state._settle_streak,
            self.motion_contact_state._settle_streak,
        )

    def set_specs(self, specs: Sequence[TaskSpec]) -> None:
        """Replace the full task vector and clear all task state."""

        if len(specs) != self.num_envs:
            raise ValueError("Task spec count must match num_envs")
        self._specs = list(specs)
        self._refresh_masks()
        indices = np.arange(self.num_envs, dtype=np.int64)
        self.grasp_state.reset(
            indices,
            verbs=self._mapped_grasp_verbs(self._specs),
        )
        self.motion_contact_state.reset(
            indices,
            verbs=self._mapped_motion_contact_verbs(self._specs),
        )

    def reset(self, env_indices: int | Sequence[int] | None = None) -> None:
        """Reset selected slots without changing their task specifications."""

        indices = self._normalize_indices(env_indices)
        specs = [self._specs[index] for index in indices]
        self.grasp_state.reset(
            indices,
            verbs=self._mapped_grasp_verbs(specs),
        )
        self.motion_contact_state.reset(
            indices,
            verbs=self._mapped_motion_contact_verbs(specs),
        )

    def step(
        self,
        signals: TaskRewardSignals,
        *,
        evaluate_success: bool = True,
    ) -> TaskRewardStep:
        """Advance both specialized states and select results per slot."""

        grasp = self.grasp_state.step(
            signals,
            evaluate_success=evaluate_success,
        )
        motion = self.motion_contact_state.step(
            signals,
            evaluate_success=evaluate_success,
        )

        height_delta = grasp.height_delta_m.copy()
        segment_peak = grasp.segment_peak_height_m.copy()
        height_threshold = np.full(self.num_envs, np.nan, dtype=np.float64)
        distance_threshold = np.full(self.num_envs, np.nan, dtype=np.float64)
        required_frames = np.zeros(self.num_envs, dtype=np.int64)
        displacement_xyz = motion.displacement_xyz_m.copy()
        horizontal_displacement = motion.horizontal_displacement_m.copy()
        fingertip_contact = motion.fingertip_contact.copy()
        movement_qualified = motion.movement_contact_qualified.copy()
        moved_with_contact = motion.moved_with_contact.copy()
        stable_frame = motion.stable_frame.copy()

        for index, spec in enumerate(self._specs):
            if self._grasp_mask[index]:
                profile = self.grasp_state._profiles[self.grasp_state.verbs[index]]
                height_threshold[index] = profile.height_threshold_m
                required_frames[index] = profile.consecutive_frames
                displacement_xyz[index] = np.nan
                horizontal_displacement[index] = np.nan
                fingertip_contact[index] = False
                movement_qualified[index] = False
                moved_with_contact[index] = False
                stable_frame[index] = False
            else:
                profile = self.motion_contact_state._profiles[
                    self.motion_contact_state.verbs[index]
                ]
                distance_threshold[index] = profile.displacement_threshold_m
                required_frames[index] = profile.consecutive_frames
                height_delta[index] = np.nan
                segment_peak[index] = np.nan

        return TaskRewardStep(
            ready=self._select(grasp.ready, motion.ready),
            became_ready=self._select(grasp.became_ready, motion.became_ready),
            baseline_from_settled_window=self._select(
                grasp.baseline_from_settled_window,
                motion.baseline_from_settled_window,
            ),
            initialization_frames=self._select(
                grasp.initialization_frames,
                motion.initialization_frames,
            ),
            settle_streak=self._select(
                grasp.settle_streak,
                motion.settle_streak,
            ),
            bottom_baseline_m=grasp.bottom_baseline_m,
            root_baseline_m=grasp.root_baseline_m,
            com_baseline_m=grasp.com_baseline_m,
            com_baseline_xyz_m=motion.com_baseline_xyz_m,
            height_delta_m=height_delta,
            segment_peak_height_m=segment_peak,
            displacement_xyz_m=displacement_xyz,
            horizontal_displacement_m=horizontal_displacement,
            fingertip_contact=fingertip_contact,
            movement_contact_qualified=movement_qualified,
            moved_with_contact=moved_with_contact,
            stable_frame=stable_frame,
            frame_condition_met=self._select(
                grasp.frame_condition_met,
                motion.frame_condition_met,
            ),
            consecutive_success_frames=self._select(
                grasp.consecutive_success_frames,
                motion.consecutive_success_frames,
            ),
            required_success_frames=required_frames,
            height_threshold_m=height_threshold,
            distance_threshold_m=distance_threshold,
            newly_successful=self._select(
                grasp.newly_successful,
                motion.newly_successful,
            ),
            success=self._select(grasp.success, motion.success),
            terminated=self._select(grasp.terminated, motion.terminated),
            reward=self._select(grasp.reward, motion.reward),
        )

    def is_grasp_slot(self, env_index: int) -> bool:
        """Return whether one slot uses the strict grasp backend."""

        return bool(self._grasp_mask[env_index])

    def _refresh_masks(self) -> None:
        grasp_mask = []
        for spec in self._specs:
            if spec.reward_backend in _GRASP_BACKENDS:
                grasp_mask.append(True)
            elif spec.reward_backend in _MOTION_CONTACT_BACKENDS:
                grasp_mask.append(False)
            else:
                raise ValueError(
                    "Unsupported modular Infinigen reward backend "
                    f"{spec.reward_backend!r} for {spec.key}"
                )
        self._grasp_mask = np.asarray(grasp_mask, dtype=np.bool_)

    def _select(
        self,
        grasp_values: NDArray,
        motion_values: NDArray,
    ) -> NDArray:
        grasp_array = np.asarray(grasp_values)
        motion_array = np.asarray(motion_values)
        if grasp_array.shape != motion_array.shape:
            raise ValueError(
                "Task reward backends returned incompatible shapes: "
                f"{grasp_array.shape} vs {motion_array.shape}"
            )
        mask = self._grasp_mask
        if grasp_array.ndim > 1:
            mask = mask.reshape((self.num_envs,) + (1,) * (grasp_array.ndim - 1))
        return np.where(mask, grasp_array, motion_array)

    def _normalize_indices(
        self,
        env_indices: int | Sequence[int] | None,
    ) -> NDArray[np.int64]:
        if env_indices is None:
            return np.arange(self.num_envs, dtype=np.int64)
        indices = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        if indices.size == 0:
            return indices
        if np.any(indices < 0) or np.any(indices >= self.num_envs):
            raise IndexError(
                f"env_indices must be in [0, {self.num_envs}); got {indices.tolist()}"
            )
        return indices

    @staticmethod
    def _mapped_grasp_verbs(specs: Sequence[TaskSpec]) -> list[str]:
        return [
            spec.instruction_verb if spec.reward_backend in _GRASP_BACKENDS else "pick"
            for spec in specs
        ]

    @staticmethod
    def _mapped_motion_contact_verbs(specs: Sequence[TaskSpec]) -> list[str]:
        return [
            spec.instruction_verb
            if spec.reward_backend in _MOTION_CONTACT_BACKENDS
            else "touch"
            for spec in specs
        ]
