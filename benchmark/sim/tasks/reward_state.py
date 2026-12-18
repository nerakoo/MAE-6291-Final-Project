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

"""Isaac-independent state machine for strict Infinigen grasp rewards.

The environment is responsible for calculating physical signals such as
contacts, relative slip, velocities, and object heights.  This module only
tracks initialization baselines and consecutive success frames on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


class HeightMetric(str, Enum):
    """Height measurement used by a grasp reward profile."""

    BOTTOM = "bottom"
    ROOT = "root"
    COM = "com"


@dataclass(frozen=True)
class GraspRewardProfile:
    """Success threshold for one grasp instruction verb."""

    height_metric: HeightMetric
    height_threshold_m: float
    consecutive_frames: int
    peak_height_threshold_m: float | None = None

    def __post_init__(self) -> None:
        if self.height_threshold_m <= 0.0:
            raise ValueError("height_threshold_m must be positive")
        if self.consecutive_frames <= 0:
            raise ValueError("consecutive_frames must be positive")
        if (
            self.peak_height_threshold_m is not None
            and self.peak_height_threshold_m < self.height_threshold_m
        ):
            raise ValueError(
                "peak_height_threshold_m must be at least height_threshold_m"
            )


_PICK_PROFILE = GraspRewardProfile(HeightMetric.COM, 0.02, 20, 0.05)
_LIFT_PROFILE = GraspRewardProfile(HeightMetric.COM, 0.02, 20, 0.05)
_HOLD_PROFILE = GraspRewardProfile(HeightMetric.COM, 0.02, 20, 0.05)

GRASP_REWARD_PROFILES = MappingProxyType(
    {
        "pick": _PICK_PROFILE,
        "get": _PICK_PROFILE,
        "grab": _PICK_PROFILE,
        "lift": _LIFT_PROFILE,
        "hold": _HOLD_PROFILE,
    }
)

# Only compensates for subtraction round-off at exact decimal thresholds.
_HEIGHT_COMPARISON_ATOL_M = 1e-9


@dataclass(frozen=True)
class SettleConfig:
    """Initialization rules measured at the 15 Hz control frequency."""

    consecutive_frames: int = 7
    max_initialization_frames: int = 15
    linear_speed_max_mps: float = 0.02
    angular_speed_max_radps: float = 0.20
    position_delta_max_m: float = 0.001
    orientation_delta_max_deg: float = 1.0

    def __post_init__(self) -> None:
        if self.consecutive_frames <= 0:
            raise ValueError("consecutive_frames must be positive")
        if self.max_initialization_frames < self.consecutive_frames:
            raise ValueError(
                "max_initialization_frames must be at least consecutive_frames"
            )
        limits = (
            self.linear_speed_max_mps,
            self.angular_speed_max_radps,
            self.position_delta_max_m,
            self.orientation_delta_max_deg,
        )
        if any(limit <= 0.0 for limit in limits):
            raise ValueError("settling limits must be positive")


@dataclass(frozen=True)
class GraspRewardSignals:
    """Precomputed signals for one control frame.

    Every field accepts either one scalar or a flat batch with one value per
    environment.  Scalars are broadcast across the configured batch.
    """

    bottom_z_m: ArrayLike
    root_z_m: ArrayLike
    com_z_m: ArrayLike
    linear_speed_mps: ArrayLike
    angular_speed_radps: ArrayLike
    table_contact: ArrayLike
    position_delta_m: ArrayLike
    orientation_delta_deg: ArrayLike
    left_finger_contact: ArrayLike
    right_finger_contact: ArrayLike
    no_slip: ArrayLike


@dataclass(frozen=True)
class GraspRewardStep:
    """State and outputs after one 15 Hz control frame."""

    ready: NDArray[np.bool_]
    became_ready: NDArray[np.bool_]
    baseline_from_settled_window: NDArray[np.bool_]
    initialization_frames: NDArray[np.int64]
    settle_streak: NDArray[np.int64]
    bottom_baseline_m: NDArray[np.float64]
    root_baseline_m: NDArray[np.float64]
    com_baseline_m: NDArray[np.float64]
    height_delta_m: NDArray[np.float64]
    frame_condition_met: NDArray[np.bool_]
    consecutive_success_frames: NDArray[np.int64]
    segment_peak_height_m: NDArray[np.float64]
    newly_successful: NDArray[np.bool_]
    success: NDArray[np.bool_]
    terminated: NDArray[np.bool_]
    reward: NDArray[np.float64]


def get_grasp_reward_profile(verb: str) -> GraspRewardProfile:
    """Return the immutable reward profile for a supported grasp verb."""

    normalized = str(verb).strip().lower()
    try:
        return GRASP_REWARD_PROFILES[normalized]
    except KeyError as exc:
        supported = ", ".join(GRASP_REWARD_PROFILES)
        raise ValueError(
            f"unsupported grasp verb {verb!r}; expected one of: {supported}"
        ) from exc


class GraspRewardStateMachine:
    """Track strict grasp success for one or more environments.

    Initialization lasts at most 15 control frames.  Seven consecutive stable
    frames establish median bottom/root/COM baselines.  If that never happens,
    the values from frame 15 become the fallback baselines.  Reward evaluation
    begins on the control frame after a baseline is established.

    All five grasp verbs use the same reward contract: COM displacement and
    bilateral finger contact must remain valid above 2 cm for 20 consecutive
    frames, with a 5 cm peak in that uninterrupted segment.  Table contact and
    no-slip remain observable diagnostics but do not gate these verbs.
    """

    def __init__(
        self,
        verbs: str | Sequence[str],
        *,
        num_envs: int | None = None,
        settle_config: SettleConfig | None = None,
        profiles: Mapping[str, GraspRewardProfile] | None = None,
    ) -> None:
        self.settle_config = settle_config or SettleConfig()
        self._profiles = dict(GRASP_REWARD_PROFILES)
        if profiles is not None:
            unknown = set(profiles) - set(self._profiles)
            if unknown:
                raise ValueError(f"Unknown grasp reward profiles: {sorted(unknown)}")
            self._profiles.update(profiles)
        self._verbs = self._normalize_initial_verbs(verbs, num_envs)
        self.num_envs = len(self._verbs)

        self._ready = np.zeros(self.num_envs, dtype=np.bool_)
        self._baseline_from_settled_window = np.zeros(self.num_envs, dtype=np.bool_)
        self._initialization_frames = np.zeros(self.num_envs, dtype=np.int64)
        self._settle_streak = np.zeros(self.num_envs, dtype=np.int64)
        self._bottom_baseline_m = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._root_baseline_m = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._com_baseline_m = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._success_frames = np.zeros(self.num_envs, dtype=np.int64)
        self._segment_peak_height_m = np.zeros(self.num_envs, dtype=np.float64)
        self._success = np.zeros(self.num_envs, dtype=np.bool_)
        self._settled_bottom_windows: list[list[float]] = [
            [] for _ in range(self.num_envs)
        ]
        self._settled_root_windows: list[list[float]] = [
            [] for _ in range(self.num_envs)
        ]
        self._settled_com_windows: list[list[float]] = [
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
        """Return a copy of current strict-success streaks."""

        return self._success_frames.copy()

    @property
    def success(self) -> NDArray[np.bool_]:
        """Return a copy of latched success flags."""

        return self._success.copy()

    @property
    def bottom_baseline_m(self) -> NDArray[np.float64]:
        """Return a copy of initialized bottom-height baselines."""

        return self._bottom_baseline_m.copy()

    @property
    def root_baseline_m(self) -> NDArray[np.float64]:
        """Return a copy of initialized root-height baselines."""

        return self._root_baseline_m.copy()

    @property
    def com_baseline_m(self) -> NDArray[np.float64]:
        """Return a copy of initialized center-of-mass height baselines."""

        return self._com_baseline_m.copy()

    @property
    def segment_peak_height_m(self) -> NDArray[np.float64]:
        """Return the peak height reached in each active grasp segment."""

        return self._segment_peak_height_m.copy()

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
        self._bottom_baseline_m[indices] = np.nan
        self._root_baseline_m[indices] = np.nan
        self._com_baseline_m[indices] = np.nan
        self._success_frames[indices] = 0
        self._segment_peak_height_m[indices] = 0.0
        self._success[indices] = False
        for index in indices:
            self._settled_bottom_windows[index].clear()
            self._settled_root_windows[index].clear()
            self._settled_com_windows[index].clear()

    def step(
        self,
        signals: GraspRewardSignals,
        *,
        evaluate_success: bool = True,
    ) -> GraspRewardStep:
        """Advance all environments by one 15 Hz control frame.

        Set ``evaluate_success=False`` while establishing initialization
        baselines.  This still advances settling for not-ready environments,
        but it cannot accumulate or clear a grasp-success streak for
        environments whose baselines became ready earlier in the batch.
        """

        bottom_z = self._float_vector(signals.bottom_z_m, "bottom_z_m")
        root_z = self._float_vector(signals.root_z_m, "root_z_m")
        com_z = self._float_vector(signals.com_z_m, "com_z_m")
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
        # Validate/broadcast the diagnostic signal even though the current
        # five grasp profiles intentionally do not gate on no-slip.
        self._bool_vector(signals.no_slip, "no_slip")

        ready_before_step = self._ready.copy()
        became_ready = np.zeros(self.num_envs, dtype=np.bool_)
        stable = self._stable_initialization_frame(
            bottom_z=bottom_z,
            root_z=root_z,
            com_z=com_z,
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
                self._settled_bottom_windows[index].append(float(bottom_z[index]))
                self._settled_root_windows[index].append(float(root_z[index]))
                self._settled_com_windows[index].append(float(com_z[index]))
            else:
                self._settle_streak[index] = 0
                self._settled_bottom_windows[index].clear()
                self._settled_root_windows[index].clear()
                self._settled_com_windows[index].clear()

            if self._settle_streak[index] >= self.settle_config.consecutive_frames:
                self._bottom_baseline_m[index] = float(
                    np.median(self._settled_bottom_windows[index])
                )
                self._root_baseline_m[index] = float(
                    np.median(self._settled_root_windows[index])
                )
                self._com_baseline_m[index] = float(
                    np.median(self._settled_com_windows[index])
                )
                self._baseline_from_settled_window[index] = True
                self._ready[index] = True
                became_ready[index] = True
            elif (
                self._initialization_frames[index]
                >= self.settle_config.max_initialization_frames
            ):
                self._bottom_baseline_m[index] = bottom_z[index]
                self._root_baseline_m[index] = root_z[index]
                self._com_baseline_m[index] = com_z[index]
                self._baseline_from_settled_window[index] = False
                self._ready[index] = True
                became_ready[index] = True

        height_delta = np.full(self.num_envs, np.nan, dtype=np.float64)
        height_threshold = np.zeros(self.num_envs, dtype=np.float64)
        peak_height_threshold = np.full(self.num_envs, np.nan, dtype=np.float64)
        required_frames = np.zeros(self.num_envs, dtype=np.int64)
        for index, verb in enumerate(self._verbs):
            profile = self._profiles[verb]
            height_threshold[index] = profile.height_threshold_m
            if profile.peak_height_threshold_m is not None:
                peak_height_threshold[index] = profile.peak_height_threshold_m
            required_frames[index] = profile.consecutive_frames
            if not self._ready[index]:
                continue
            if profile.height_metric is HeightMetric.BOTTOM:
                height_delta[index] = bottom_z[index] - self._bottom_baseline_m[index]
            elif profile.height_metric is HeightMetric.ROOT:
                height_delta[index] = root_z[index] - self._root_baseline_m[index]
            else:
                height_delta[index] = com_z[index] - self._com_baseline_m[index]

        finite_height = np.isfinite(height_delta)
        if evaluate_success:
            frame_condition_met = (
                ready_before_step
                & (~self._success)
                & left_contact
                & right_contact
                & finite_height
                & (height_delta > height_threshold)
            )

            eligible = ready_before_step & (~self._success)
            failed = eligible & (~frame_condition_met)
            self._success_frames[failed] = 0
            self._segment_peak_height_m[failed] = 0.0
            self._success_frames[frame_condition_met] += 1
            self._segment_peak_height_m[frame_condition_met] = np.maximum(
                self._segment_peak_height_m[frame_condition_met],
                height_delta[frame_condition_met],
            )

            peak_requirement_met = ~np.isfinite(peak_height_threshold) | (
                self._segment_peak_height_m
                >= (peak_height_threshold - _HEIGHT_COMPARISON_ATOL_M)
            )
            newly_successful = (
                frame_condition_met
                & (~self._success)
                & (self._success_frames >= required_frames)
                & peak_requirement_met
            )
            self._success |= newly_successful
        else:
            frame_condition_met = np.zeros(self.num_envs, dtype=np.bool_)
            newly_successful = np.zeros(self.num_envs, dtype=np.bool_)
        reward = newly_successful.astype(np.float64)

        return GraspRewardStep(
            ready=self._ready.copy(),
            became_ready=became_ready,
            baseline_from_settled_window=(self._baseline_from_settled_window.copy()),
            initialization_frames=self._initialization_frames.copy(),
            settle_streak=self._settle_streak.copy(),
            bottom_baseline_m=self._bottom_baseline_m.copy(),
            root_baseline_m=self._root_baseline_m.copy(),
            com_baseline_m=self._com_baseline_m.copy(),
            height_delta_m=height_delta,
            frame_condition_met=frame_condition_met,
            consecutive_success_frames=self._success_frames.copy(),
            segment_peak_height_m=self._segment_peak_height_m.copy(),
            newly_successful=newly_successful,
            success=self._success.copy(),
            terminated=self._success.copy(),
            reward=reward,
        )

    def _stable_initialization_frame(
        self,
        *,
        bottom_z: NDArray[np.float64],
        root_z: NDArray[np.float64],
        com_z: NDArray[np.float64],
        linear_speed: NDArray[np.float64],
        angular_speed: NDArray[np.float64],
        table_contact: NDArray[np.bool_],
        position_delta: NDArray[np.float64],
        orientation_delta: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        finite = (
            np.isfinite(bottom_z)
            & np.isfinite(root_z)
            & np.isfinite(com_z)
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

    def _broadcast_vector(
        self, array: NDArray[np.generic], name: str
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
        verbs: str | Sequence[str], num_envs: int | None
    ) -> list[str]:
        if num_envs is not None and num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if isinstance(verbs, str):
            count = 1 if num_envs is None else num_envs
            get_grasp_reward_profile(verbs)
            return [verbs.strip().lower()] * count

        values = [str(verb).strip().lower() for verb in verbs]
        if not values:
            raise ValueError("verbs must not be empty")
        if num_envs is not None and len(values) != num_envs:
            raise ValueError(f"received {len(values)} verbs for num_envs={num_envs}")
        for verb in values:
            get_grasp_reward_profile(verb)
        return values

    @staticmethod
    def _normalize_replacement_verbs(
        verbs: str | Sequence[str], count: int
    ) -> list[str]:
        if isinstance(verbs, str):
            normalized = verbs.strip().lower()
            get_grasp_reward_profile(normalized)
            return [normalized] * count
        values = [str(verb).strip().lower() for verb in verbs]
        if len(values) != count:
            raise ValueError(
                f"received {len(values)} replacement verbs for {count} envs"
            )
        for verb in values:
            get_grasp_reward_profile(verb)
        return values

    def _normalize_indices(
        self, env_indices: int | Sequence[int] | None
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
