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

"""Isaac-independent rewards for contact and target-motion instructions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .reward_state import SettleConfig


class MotionContactMode(str, Enum):
    """Physical success mode used by a motion/contact instruction."""

    PLANAR_MOVE = "planar_move"
    TOUCH = "touch"


@dataclass(frozen=True)
class MotionContactRewardProfile:
    """Thresholds for one motion/contact instruction."""

    mode: MotionContactMode
    displacement_threshold_m: float
    consecutive_frames: int

    def __post_init__(self) -> None:
        if self.displacement_threshold_m <= 0.0:
            raise ValueError("displacement_threshold_m must be positive")
        if self.consecutive_frames <= 0:
            raise ValueError("consecutive_frames must be positive")


_PLANAR_MOVE_PROFILE = MotionContactRewardProfile(
    MotionContactMode.PLANAR_MOVE,
    displacement_threshold_m=0.15,
    consecutive_frames=10,
)
_TOUCH_PROFILE = MotionContactRewardProfile(
    MotionContactMode.TOUCH,
    displacement_threshold_m=0.03,
    consecutive_frames=20,
)

MOTION_CONTACT_REWARD_PROFILES = MappingProxyType(
    {
        "move": _PLANAR_MOVE_PROFILE,
        "bring": _PLANAR_MOVE_PROFILE,
        "push": _PLANAR_MOVE_PROFILE,
        "pull": _PLANAR_MOVE_PROFILE,
        "touch": _TOUCH_PROFILE,
    }
)

_DISTANCE_COMPARISON_ATOL_M = 1.0e-9


@dataclass(frozen=True)
class MotionContactRewardSignals:
    """Precomputed physical signals for one control frame."""

    com_pos_m: ArrayLike
    linear_speed_mps: ArrayLike
    angular_speed_radps: ArrayLike
    table_contact: ArrayLike
    position_delta_m: ArrayLike
    orientation_delta_deg: ArrayLike
    left_finger_contact: ArrayLike
    right_finger_contact: ArrayLike


@dataclass(frozen=True)
class MotionContactRewardStep:
    """State and outputs after one 15 Hz control frame."""

    ready: NDArray[np.bool_]
    became_ready: NDArray[np.bool_]
    baseline_from_settled_window: NDArray[np.bool_]
    initialization_frames: NDArray[np.int64]
    settle_streak: NDArray[np.int64]
    com_baseline_xyz_m: NDArray[np.float64]
    displacement_xyz_m: NDArray[np.float64]
    horizontal_displacement_m: NDArray[np.float64]
    fingertip_contact: NDArray[np.bool_]
    movement_contact_qualified: NDArray[np.bool_]
    moved_with_contact: NDArray[np.bool_]
    stable_frame: NDArray[np.bool_]
    frame_condition_met: NDArray[np.bool_]
    consecutive_success_frames: NDArray[np.int64]
    newly_successful: NDArray[np.bool_]
    success: NDArray[np.bool_]
    terminated: NDArray[np.bool_]
    reward: NDArray[np.float64]


def get_motion_contact_reward_profile(verb: str) -> MotionContactRewardProfile:
    """Return the immutable reward profile for a supported instruction."""

    normalized = str(verb).strip().lower()
    try:
        return MOTION_CONTACT_REWARD_PROFILES[normalized]
    except KeyError as exc:
        supported = ", ".join(MOTION_CONTACT_REWARD_PROFILES)
        raise ValueError(
            f"unsupported motion/contact verb {verb!r}; expected one of: {supported}"
        ) from exc


class MotionContactRewardStateMachine:
    """Track touch and contact-qualified planar-motion success.

    Initialization uses the same settle contract as the strict grasp reward:
    seven consecutive stable frames establish the axis-wise median COM
    baseline, while frame 15 is the exact fallback baseline.

    Touch requires continuous single-or-bilateral fingertip contact while the
    target remains within 3 cm of its initial 3-D COM position.  Move, bring,
    push, and pull share one target-free contract: the object must reach at
    least 15 cm of world-XY displacement on a frame with fingertip contact,
    then remain at least 15 cm away, table-supported, and stable for 10 frames.
    """

    def __init__(
        self,
        verbs: str | Sequence[str],
        *,
        num_envs: int | None = None,
        settle_config: SettleConfig | None = None,
        profiles: Mapping[str, MotionContactRewardProfile] | None = None,
    ) -> None:
        self.settle_config = settle_config or SettleConfig()
        self._profiles = dict(MOTION_CONTACT_REWARD_PROFILES)
        if profiles is not None:
            unknown = set(profiles) - set(self._profiles)
            if unknown:
                raise ValueError(
                    f"Unknown motion/contact reward profiles: {sorted(unknown)}"
                )
            self._profiles.update(profiles)
        self._verbs = self._normalize_initial_verbs(verbs, num_envs)
        self.num_envs = len(self._verbs)

        self._ready = np.zeros(self.num_envs, dtype=np.bool_)
        self._baseline_from_settled_window = np.zeros(self.num_envs, dtype=np.bool_)
        self._initialization_frames = np.zeros(self.num_envs, dtype=np.int64)
        self._settle_streak = np.zeros(self.num_envs, dtype=np.int64)
        self._com_baseline_xyz_m = np.full((self.num_envs, 3), np.nan, dtype=np.float64)
        self._success_frames = np.zeros(self.num_envs, dtype=np.int64)
        self._moved_with_contact = np.zeros(self.num_envs, dtype=np.bool_)
        self._previous_horizontal_displacement_m = np.full(
            self.num_envs,
            np.nan,
            dtype=np.float64,
        )
        self._success = np.zeros(self.num_envs, dtype=np.bool_)
        self._settled_com_windows: list[list[NDArray[np.float64]]] = [
            [] for _ in range(self.num_envs)
        ]

    @property
    def verbs(self) -> tuple[str, ...]:
        """Configured verb for every environment."""

        return tuple(self._verbs)

    @property
    def ready(self) -> NDArray[np.bool_]:
        """Return a copy of the baseline-ready flags."""

        return self._ready.copy()

    @property
    def consecutive_success_frames(self) -> NDArray[np.int64]:
        """Return current consecutive success streaks."""

        return self._success_frames.copy()

    @property
    def success(self) -> NDArray[np.bool_]:
        """Return latched task success."""

        return self._success.copy()

    @property
    def moved_with_contact(self) -> NDArray[np.bool_]:
        """Return whether each target reached its threshold under contact."""

        return self._moved_with_contact.copy()

    @property
    def com_baseline_xyz_m(self) -> NDArray[np.float64]:
        """Return initialized target COM baselines."""

        return self._com_baseline_xyz_m.copy()

    def reset(
        self,
        env_indices: int | Sequence[int] | None = None,
        *,
        verbs: str | Sequence[str] | None = None,
    ) -> None:
        """Reset selected environments and optionally assign new verbs."""

        indices = self._normalize_indices(env_indices)
        if verbs is not None:
            replacements = self._normalize_replacement_verbs(verbs, len(indices))
            for index, verb in zip(indices, replacements, strict=True):
                self._verbs[index] = verb

        self._ready[indices] = False
        self._baseline_from_settled_window[indices] = False
        self._initialization_frames[indices] = 0
        self._settle_streak[indices] = 0
        self._com_baseline_xyz_m[indices] = np.nan
        self._success_frames[indices] = 0
        self._moved_with_contact[indices] = False
        self._previous_horizontal_displacement_m[indices] = np.nan
        self._success[indices] = False
        for index in indices:
            self._settled_com_windows[index].clear()

    def step(
        self,
        signals: MotionContactRewardSignals,
        *,
        evaluate_success: bool = True,
    ) -> MotionContactRewardStep:
        """Advance all environments by one 15 Hz control frame."""

        com_pos = self._float_matrix3(signals.com_pos_m, "com_pos_m")
        linear_speed = self._float_vector(signals.linear_speed_mps, "linear_speed_mps")
        angular_speed = self._float_vector(
            signals.angular_speed_radps, "angular_speed_radps"
        )
        table_contact = self._bool_vector(signals.table_contact, "table_contact")
        position_delta = self._float_vector(
            signals.position_delta_m, "position_delta_m"
        )
        orientation_delta = self._float_vector(
            signals.orientation_delta_deg, "orientation_delta_deg"
        )
        left_contact = self._bool_vector(
            signals.left_finger_contact, "left_finger_contact"
        )
        right_contact = self._bool_vector(
            signals.right_finger_contact, "right_finger_contact"
        )
        fingertip_contact = left_contact | right_contact

        ready_before_step = self._ready.copy()
        became_ready = np.zeros(self.num_envs, dtype=np.bool_)
        stable = self._stable_frame(
            com_pos=com_pos,
            linear_speed=linear_speed,
            angular_speed=angular_speed,
            table_contact=table_contact,
            position_delta=position_delta,
            orientation_delta=orientation_delta,
        )

        for index in np.flatnonzero(~ready_before_step):
            self._initialization_frames[index] += 1
            if stable[index]:
                self._settle_streak[index] += 1
                self._settled_com_windows[index].append(com_pos[index].copy())
            else:
                self._settle_streak[index] = 0
                self._settled_com_windows[index].clear()

            if self._settle_streak[index] >= self.settle_config.consecutive_frames:
                self._com_baseline_xyz_m[index] = np.median(
                    np.stack(self._settled_com_windows[index], axis=0),
                    axis=0,
                )
                self._baseline_from_settled_window[index] = True
                self._ready[index] = True
                became_ready[index] = True
            elif (
                self._initialization_frames[index]
                >= self.settle_config.max_initialization_frames
            ):
                self._com_baseline_xyz_m[index] = com_pos[index]
                self._baseline_from_settled_window[index] = False
                self._ready[index] = True
                became_ready[index] = True

        displacement_xyz = np.full(self.num_envs, np.nan, dtype=np.float64)
        displacement_xy = np.full(self.num_envs, np.nan, dtype=np.float64)
        ready_indices = np.flatnonzero(self._ready)
        if ready_indices.size:
            delta = com_pos[ready_indices] - self._com_baseline_xyz_m[ready_indices]
            displacement_xyz[ready_indices] = np.linalg.norm(delta, axis=1)
            displacement_xy[ready_indices] = np.linalg.norm(delta[:, :2], axis=1)
        self._previous_horizontal_displacement_m[became_ready] = displacement_xy[
            became_ready
        ]

        finite_xyz = np.isfinite(displacement_xyz)
        finite_xy = np.isfinite(displacement_xy)
        movement_contact_qualified = np.zeros(self.num_envs, dtype=np.bool_)
        frame_condition_met = np.zeros(self.num_envs, dtype=np.bool_)
        required_frames = np.zeros(self.num_envs, dtype=np.int64)

        for index, verb in enumerate(self._verbs):
            profile = self._profiles[verb]
            required_frames[index] = profile.consecutive_frames
            if (
                not evaluate_success
                or not ready_before_step[index]
                or self._success[index]
            ):
                continue

            if profile.mode is MotionContactMode.TOUCH:
                frame_condition_met[index] = bool(
                    fingertip_contact[index]
                    and finite_xyz[index]
                    and displacement_xyz[index]
                    <= (profile.displacement_threshold_m + _DISTANCE_COMPARISON_ATOL_M)
                )
                continue

            previous_distance = self._previous_horizontal_displacement_m[index]
            crossed_threshold = bool(
                finite_xy[index]
                and displacement_xy[index]
                >= (profile.displacement_threshold_m - _DISTANCE_COMPARISON_ATOL_M)
                and (
                    not np.isfinite(previous_distance)
                    or previous_distance
                    < (profile.displacement_threshold_m - _DISTANCE_COMPARISON_ATOL_M)
                )
            )
            movement_contact_qualified[index] = bool(
                crossed_threshold and fingertip_contact[index]
            )
            if movement_contact_qualified[index]:
                self._moved_with_contact[index] = True

            frame_condition_met[index] = bool(
                self._moved_with_contact[index]
                and finite_xy[index]
                and displacement_xy[index]
                >= (profile.displacement_threshold_m - _DISTANCE_COMPARISON_ATOL_M)
                and stable[index]
            )

        if evaluate_success:
            update_previous = self._ready & finite_xy
            self._previous_horizontal_displacement_m[update_previous] = displacement_xy[
                update_previous
            ]

        if evaluate_success:
            eligible = ready_before_step & (~self._success)
            failed = eligible & (~frame_condition_met)
            self._success_frames[failed] = 0
            self._success_frames[frame_condition_met] += 1
            newly_successful = (
                frame_condition_met
                & (~self._success)
                & (self._success_frames >= required_frames)
            )
            self._success |= newly_successful
        else:
            newly_successful = np.zeros(self.num_envs, dtype=np.bool_)

        return MotionContactRewardStep(
            ready=self._ready.copy(),
            became_ready=became_ready,
            baseline_from_settled_window=self._baseline_from_settled_window.copy(),
            initialization_frames=self._initialization_frames.copy(),
            settle_streak=self._settle_streak.copy(),
            com_baseline_xyz_m=self._com_baseline_xyz_m.copy(),
            displacement_xyz_m=displacement_xyz,
            horizontal_displacement_m=displacement_xy,
            fingertip_contact=fingertip_contact,
            movement_contact_qualified=movement_contact_qualified,
            moved_with_contact=self._moved_with_contact.copy(),
            stable_frame=stable,
            frame_condition_met=frame_condition_met,
            consecutive_success_frames=self._success_frames.copy(),
            newly_successful=newly_successful,
            success=self._success.copy(),
            terminated=self._success.copy(),
            reward=newly_successful.astype(np.float64),
        )

    def _stable_frame(
        self,
        *,
        com_pos: NDArray[np.float64],
        linear_speed: NDArray[np.float64],
        angular_speed: NDArray[np.float64],
        table_contact: NDArray[np.bool_],
        position_delta: NDArray[np.float64],
        orientation_delta: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        finite = (
            np.isfinite(com_pos).all(axis=1)
            & np.isfinite(linear_speed)
            & np.isfinite(angular_speed)
            & np.isfinite(position_delta)
            & np.isfinite(orientation_delta)
        )
        return (
            finite
            & table_contact
            & (linear_speed < self.settle_config.linear_speed_max_mps)
            & (angular_speed < self.settle_config.angular_speed_max_radps)
            & (position_delta < self.settle_config.position_delta_max_m)
            & (orientation_delta < self.settle_config.orientation_delta_max_deg)
        )

    def _float_vector(self, values: ArrayLike, name: str) -> NDArray[np.float64]:
        array = np.asarray(values, dtype=np.float64)
        return self._broadcast_vector(array, name).astype(np.float64, copy=False)

    def _bool_vector(self, values: ArrayLike, name: str) -> NDArray[np.bool_]:
        array = np.asarray(values)
        vector = self._broadcast_vector(array, name)
        if np.issubdtype(vector.dtype, np.floating):
            return (np.isfinite(vector) & (vector != 0.0)).astype(np.bool_)
        return vector.astype(np.bool_, copy=False)

    def _float_matrix3(
        self,
        values: ArrayLike,
        name: str,
    ) -> NDArray[np.float64]:
        array = np.asarray(values, dtype=np.float64)
        if array.size == 3:
            row = array.reshape(1, 3)
            return np.repeat(row, self.num_envs, axis=0)
        if array.size != self.num_envs * 3:
            raise ValueError(
                f"{name} has {array.size} values; expected 3 or {self.num_envs * 3}"
            )
        return array.reshape(self.num_envs, 3)

    def _broadcast_vector(
        self,
        array: NDArray[np.generic],
        name: str,
    ) -> NDArray[np.generic]:
        if array.size == 1:
            return np.full(self.num_envs, array.reshape(-1)[0], dtype=array.dtype)
        if array.size != self.num_envs:
            raise ValueError(
                f"{name} has {array.size} values; expected 1 or {self.num_envs}"
            )
        return array.reshape(self.num_envs)

    @staticmethod
    def _normalize_initial_verbs(
        verbs: str | Sequence[str],
        num_envs: int | None,
    ) -> list[str]:
        if num_envs is not None and num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if isinstance(verbs, str):
            count = 1 if num_envs is None else num_envs
            normalized = verbs.strip().lower()
            get_motion_contact_reward_profile(normalized)
            return [normalized] * count

        values = [str(verb).strip().lower() for verb in verbs]
        if not values:
            raise ValueError("verbs must not be empty")
        if num_envs is not None and len(values) != num_envs:
            raise ValueError(f"received {len(values)} verbs for num_envs={num_envs}")
        for verb in values:
            get_motion_contact_reward_profile(verb)
        return values

    @staticmethod
    def _normalize_replacement_verbs(
        verbs: str | Sequence[str],
        count: int,
    ) -> list[str]:
        if isinstance(verbs, str):
            normalized = verbs.strip().lower()
            get_motion_contact_reward_profile(normalized)
            return [normalized] * count
        values = [str(verb).strip().lower() for verb in verbs]
        if len(values) != count:
            raise ValueError(
                f"received {len(values)} replacement verbs for {count} envs"
            )
        for verb in values:
            get_motion_contact_reward_profile(verb)
        return values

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
