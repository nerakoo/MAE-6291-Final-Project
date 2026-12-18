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

"""IsaacLab integration for modular Infinigen task rewards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from .motion_contact_reward import (
    MotionContactMode,
    MotionContactRewardProfile,
)
from .reward_state import (
    GraspRewardProfile,
    HeightMetric,
    SettleConfig,
)
from .schema import TaskSpec
from .signal_math import no_slip_between_frames, no_slip_from_reference
from .signals import (
    ContactMetadata,
    StrictGraspSignalCollector,
    TargetSignals,
    pose_delta,
)
from .task_reward_state import (
    TaskRewardSignals,
    TaskRewardStateMachine,
    TaskRewardStep,
)


def _get(config: Mapping[str, Any] | Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    getter = getattr(config, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(config, key, default)


def _nested(config: Mapping[str, Any] | Any, *keys: str, default: Any) -> Any:
    value = config
    for key in keys:
        value = _get(value, key, None)
        if value is None:
            return default
    return value


def _height_metric(value: Any) -> HeightMetric:
    """Deserialize the human-readable height reference used by YAML configs."""
    normalized = str(value).strip().lower()
    aliases = {
        "bottom": HeightMetric.BOTTOM,
        "root": HeightMetric.ROOT,
        "com": HeightMetric.COM,
        "center_of_mass": HeightMetric.COM,
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        expected = ", ".join(sorted(aliases))
        raise ValueError(
            f"Unsupported grasp height_reference {value!r}; expected one of: {expected}"
        ) from exc


def deserialize_task_specs(
    values: Sequence[TaskSpec | Mapping[str, Any]],
) -> list[TaskSpec]:
    """Deserialize one task specification per local environment."""
    return [
        value if isinstance(value, TaskSpec) else TaskSpec.from_dict(value)
        for value in values
    ]


def set_active_task_specs(
    env,
    values: Sequence[TaskSpec | Mapping[str, Any]],
) -> None:
    """Attach validated task specifications to an IsaacLab environment."""
    specs = deserialize_task_specs(values)
    if len(specs) != env.num_envs:
        raise ValueError(
            f"Received {len(specs)} task specs for {env.num_envs} environments"
        )
    env._infinigen_task_specs = specs
    runtime = getattr(env, "_strict_grasp_runtime", None)
    if runtime is not None:
        runtime.set_specs(specs)


def active_task_specs(env) -> list[TaskSpec]:
    """Return active task specs, defaulting to legacy behavior."""
    specs = getattr(env, "_infinigen_task_specs", None)
    if specs is None:
        return []
    return list(specs)


def uses_strict_grasp(env) -> bool:
    """Return whether this run uses the new strict or placeholder reward."""
    specs = active_task_specs(env)
    return bool(specs) and all(spec.reward_backend != "legacy_grasp" for spec in specs)


class StrictGraspRuntime:
    """Own physical signals and modular task rewards for one process.

    The historical class name remains stable for existing environment hooks.
    Internally, reward backends are dispatched per environment slot, allowing
    grasp and motion/contact instructions to coexist in one sampled batch.
    """

    def __init__(self, env) -> None:
        specs = active_task_specs(env)
        if len(specs) != env.num_envs:
            raise RuntimeError(
                "Strict task specs must be assigned before runtime setup"
            )
        config = getattr(env, "_infinigen_task_config", {})
        metadata = getattr(env, "_strict_contact_metadata", None)
        if not isinstance(metadata, ContactMetadata):
            raise RuntimeError("Strict contact metadata was not prepared")

        self.env = env
        self.config = config
        self.specs = specs
        self.collector = StrictGraspSignalCollector(
            env,
            metadata,
            contact_force_min_n=float(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "contact_force_min_n",
                    default=0.001,
                )
            ),
            gripper_body_name=str(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "gripper_body_name",
                    default="base_link",
                )
            ),
        )
        settle = SettleConfig(
            consecutive_frames=int(
                _nested(
                    config,
                    "reward",
                    "settle",
                    "stable_frames",
                    default=7,
                )
            ),
            max_initialization_frames=int(
                _nested(
                    config,
                    "reward",
                    "settle",
                    "max_initialization_frames",
                    default=15,
                )
            ),
            linear_speed_max_mps=float(
                _nested(
                    config,
                    "reward",
                    "settle",
                    "linear_velocity_max_mps",
                    default=0.02,
                )
            ),
            angular_speed_max_radps=float(
                _nested(
                    config,
                    "reward",
                    "settle",
                    "angular_velocity_max_radps",
                    default=0.20,
                )
            ),
            position_delta_max_m=float(
                _nested(
                    config,
                    "reward",
                    "settle",
                    "position_delta_max_m",
                    default=0.001,
                )
            ),
            orientation_delta_max_deg=float(
                _nested(
                    config,
                    "reward",
                    "settle",
                    "rotation_delta_max_deg",
                    default=1.0,
                )
            ),
        )
        pick_profile = GraspRewardProfile(
            _height_metric(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "height_reference",
                    default="center_of_mass",
                )
            ),
            float(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "sustained_height_m",
                    default=0.02,
                )
            ),
            int(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "required_frames",
                    default=20,
                )
            ),
            float(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "pick_peak_height_m",
                    default=0.05,
                )
            ),
        )
        lift_profile = GraspRewardProfile(
            pick_profile.height_metric,
            float(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "sustained_height_m",
                    default=0.02,
                )
            ),
            int(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "lift_frames",
                    default=20,
                )
            ),
            float(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "lift_peak_height_m",
                    default=0.05,
                )
            ),
        )
        hold_profile = GraspRewardProfile(
            pick_profile.height_metric,
            float(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "sustained_height_m",
                    default=0.02,
                )
            ),
            int(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "hold_frames",
                    default=20,
                )
            ),
            float(
                _nested(
                    config,
                    "reward",
                    "grasp",
                    "hold_peak_height_m",
                    default=0.05,
                )
            ),
        )
        planar_profile = MotionContactRewardProfile(
            MotionContactMode.PLANAR_MOVE,
            float(
                _nested(
                    config,
                    "reward",
                    "motion_contact",
                    "horizontal_distance_m",
                    default=0.15,
                )
            ),
            int(
                _nested(
                    config,
                    "reward",
                    "motion_contact",
                    "stable_frames",
                    default=10,
                )
            ),
        )
        touch_profile = MotionContactRewardProfile(
            MotionContactMode.TOUCH,
            float(
                _nested(
                    config,
                    "reward",
                    "motion_contact",
                    "touch_max_displacement_m",
                    default=0.03,
                )
            ),
            int(
                _nested(
                    config,
                    "reward",
                    "motion_contact",
                    "touch_contact_frames",
                    default=20,
                )
            ),
        )
        self.state = TaskRewardStateMachine(
            specs,
            settle_config=settle,
            grasp_profiles={
                "pick": pick_profile,
                "get": pick_profile,
                "grab": pick_profile,
                "lift": lift_profile,
                "hold": hold_profile,
            },
            motion_contact_profiles={
                "move": planar_profile,
                "bring": planar_profile,
                "push": planar_profile,
                "pull": planar_profile,
                "touch": touch_profile,
            },
        )
        self._previous_signals: TargetSignals | None = None
        self._reference_relative_pos = torch.zeros(env.num_envs, 3, device=env.device)
        self._reference_relative_quat = torch.zeros(env.num_envs, 4, device=env.device)
        self._reference_valid = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self._last_step_id: int | None = None
        self._last_result: TaskRewardStep | None = None
        self._last_no_slip: torch.Tensor | None = None
        self._last_position_delta_m: torch.Tensor | None = None
        self._last_rotation_delta_deg: torch.Tensor | None = None

    def set_specs(self, specs: Sequence[TaskSpec]) -> None:
        """Assign a complete new task vector."""
        if len(specs) != self.env.num_envs:
            raise ValueError("Task spec count must match env.num_envs")
        self.specs = list(specs)
        self.state.set_specs(specs)

    def invalidate_assets(self) -> None:
        """Invalidate views and state after an asset-pool hot-swap."""
        self.collector.invalidate()
        self._previous_signals = None
        self._reference_valid.zero_()
        self._last_step_id = None
        self._last_result = None
        self._last_no_slip = None
        self._last_position_delta_m = None
        self._last_rotation_delta_deg = None

    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        """Reset reward state for selected environments."""
        if env_ids is None:
            indices = list(range(self.env.num_envs))
        elif isinstance(env_ids, torch.Tensor):
            indices = [int(value) for value in env_ids.detach().cpu().tolist()]
        else:
            indices = [int(value) for value in env_ids]
        self.state.reset(indices)
        if indices:
            index_tensor = torch.tensor(
                indices, dtype=torch.long, device=self.env.device
            )
            self._reference_valid[index_tensor] = False
        self._previous_signals = None
        self._last_step_id = None
        self._last_result = None
        self._last_no_slip = None
        self._last_position_delta_m = None
        self._last_rotation_delta_deg = None

    def _step_physics_control_frame(self) -> None:
        for _ in range(int(self.env.cfg.decimation)):
            self.env.sim.step(render=False)
            self.env.scene.update(dt=float(self.env.physics_dt))

    def settle_after_full_reset(self) -> TargetSignals:
        """Observe at most 15 control frames, then lock initialization baselines."""
        self.reset()
        # Frame 0 is an immediate reference observation.  It is not one of the
        # 15 initialization control frames and does not enter the median window.
        previous = self.collector.collect()
        current = previous
        max_frames = self.state.settle_config.max_initialization_frames
        for _ in range(max_frames):
            self._step_physics_control_frame()
            current = self.collector.collect()
            position_delta, rotation_delta = pose_delta(current, previous)
            self.state.step(
                self._reward_signals(
                    current,
                    no_slip=torch.ones(
                        self.env.num_envs,
                        dtype=torch.bool,
                        device=self.env.device,
                    ),
                    position_delta=position_delta,
                    rotation_delta_deg=rotation_delta,
                ),
                evaluate_success=False,
            )
            previous = current
            if self.state.ready.all():
                break

        if not self.state.ready.all():
            raise RuntimeError("Strict grasp baseline initialization did not complete")
        self._previous_signals = current
        self._reference_valid.zero_()
        self._last_step_id = None
        self._last_result = None
        self._last_no_slip = None
        self._last_position_delta_m = None
        self._last_rotation_delta_deg = None
        return current

    def _compute_no_slip(self, signals: TargetSignals) -> torch.Tensor:
        def valid_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
            return torch.isfinite(quaternion).all(dim=-1) & (
                torch.linalg.vector_norm(quaternion, dim=-1) > 1.0e-8
            )

        bilateral = (
            signals.left_finger_contact
            & signals.right_finger_contact
            & (~signals.table_contact)
        )
        no_slip = torch.zeros_like(bilateral)
        current_quaternion_valid = valid_quaternion(signals.gripper_relative_quat)

        newly_latched = bilateral & (~self._reference_valid) & current_quaternion_valid
        if newly_latched.any():
            self._reference_relative_pos[newly_latched] = signals.gripper_relative_pos[
                newly_latched
            ]
            self._reference_relative_quat[newly_latched] = (
                signals.gripper_relative_quat[newly_latched]
            )
            self._reference_valid[newly_latched] = True
            no_slip[newly_latched] = True

        tracked = bilateral & self._reference_valid & (~newly_latched)
        valid_tracked = (
            tracked
            & current_quaternion_valid
            & valid_quaternion(self._reference_relative_quat)
        )
        if self._previous_signals is not None:
            valid_tracked &= valid_quaternion(
                self._previous_signals.gripper_relative_quat
            )

        if valid_tracked.any():
            if self._previous_signals is None:
                per_frame = torch.ones(
                    int(valid_tracked.sum().item()),
                    dtype=torch.bool,
                    device=bilateral.device,
                )
            else:
                per_frame, _, _ = no_slip_between_frames(
                    self._previous_signals.gripper_relative_pos[valid_tracked],
                    self._previous_signals.gripper_relative_quat[valid_tracked],
                    signals.gripper_relative_pos[valid_tracked],
                    signals.gripper_relative_quat[valid_tracked],
                    max_translation_delta_m=float(
                        _nested(
                            self.config,
                            "reward",
                            "grasp",
                            "slip_per_frame_translation_m",
                            default=0.002,
                        )
                    ),
                    max_rotation_delta_rad=np.deg2rad(
                        float(
                            _nested(
                                self.config,
                                "reward",
                                "grasp",
                                "slip_per_frame_rotation_deg",
                                default=2.0,
                            )
                        )
                    ),
                )
            cumulative, _, _ = no_slip_from_reference(
                self._reference_relative_pos[valid_tracked],
                self._reference_relative_quat[valid_tracked],
                signals.gripper_relative_pos[valid_tracked],
                signals.gripper_relative_quat[valid_tracked],
                max_translation_drift_m=float(
                    _nested(
                        self.config,
                        "reward",
                        "grasp",
                        "slip_total_translation_m",
                        default=0.010,
                    )
                ),
                max_rotation_drift_rad=np.deg2rad(
                    float(
                        _nested(
                            self.config,
                            "reward",
                            "grasp",
                            "slip_total_rotation_deg",
                            default=10.0,
                        )
                    )
                ),
            )
            no_slip[valid_tracked] = per_frame & cumulative

        failed_or_detached = (~bilateral) | (~no_slip)
        self._reference_valid[failed_or_detached] = False
        return no_slip

    def _reward_signals(
        self,
        signals: TargetSignals,
        *,
        no_slip: torch.Tensor,
        position_delta: torch.Tensor,
        rotation_delta_deg: torch.Tensor,
    ) -> TaskRewardSignals:
        def cpu(value: torch.Tensor):
            return value.detach().cpu().numpy()

        return TaskRewardSignals(
            bottom_z_m=cpu(signals.bottom_z_w),
            root_z_m=cpu(signals.root_pos_w[:, 2]),
            com_z_m=cpu(signals.com_pos_w[:, 2]),
            linear_speed_mps=cpu(
                torch.linalg.vector_norm(signals.linear_velocity_w, dim=-1)
            ),
            angular_speed_radps=cpu(
                torch.linalg.vector_norm(signals.angular_velocity_w, dim=-1)
            ),
            table_contact=cpu(signals.table_contact),
            position_delta_m=cpu(position_delta),
            orientation_delta_deg=cpu(rotation_delta_deg),
            left_finger_contact=cpu(signals.left_finger_contact),
            right_finger_contact=cpu(signals.right_finger_contact),
            no_slip=cpu(no_slip),
            com_pos_m=cpu(signals.com_pos_w),
        )

    def update_once(self) -> TaskRewardStep:
        """Update exactly once for the current IsaacLab control step."""
        step_id = int(self.env.common_step_counter)
        if self._last_step_id == step_id and self._last_result is not None:
            return self._last_result

        signals = self.collector.collect()
        position_delta, rotation_delta = pose_delta(
            signals,
            self._previous_signals,
        )
        no_slip = self._compute_no_slip(signals)
        result = self.state.step(
            self._reward_signals(
                signals,
                no_slip=no_slip,
                position_delta=position_delta,
                rotation_delta_deg=rotation_delta,
            )
        )
        self._previous_signals = signals
        self._last_no_slip = no_slip.detach().clone()
        self._last_position_delta_m = position_delta.detach().clone()
        self._last_rotation_delta_deg = rotation_delta.detach().clone()
        self._last_step_id = step_id
        self._last_result = result
        return result


def get_or_create_strict_runtime(env) -> StrictGraspRuntime:
    """Return the strict runtime attached to an IsaacLab environment."""
    runtime = getattr(env, "_strict_grasp_runtime", None)
    if runtime is None:
        runtime = StrictGraspRuntime(env)
        env._strict_grasp_runtime = runtime
    return runtime


def settle_strict_task_after_reset(env) -> None:
    """Run strict baseline initialization after a synchronized full reset."""
    if uses_strict_grasp(env):
        get_or_create_strict_runtime(env).settle_after_full_reset()


def reset_task_runtime(env, env_ids: torch.Tensor) -> None:
    """Reset strict state when IsaacLab applies its reset event."""
    runtime = getattr(env, "_strict_grasp_runtime", None)
    if runtime is not None:
        runtime.reset(env_ids)


def invalidate_task_runtime(env) -> None:
    """Discard strict task views after an asset-pool hot-swap."""
    runtime = getattr(env, "_strict_grasp_runtime", None)
    if runtime is not None:
        runtime.invalidate_assets()
