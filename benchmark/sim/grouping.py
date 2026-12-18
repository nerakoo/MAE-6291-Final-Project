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

"""GRPO grouping topology helpers for the Infinigen environment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from enum import Enum
from numbers import Integral
from typing import Any


class GrpoGroupingMode(str, Enum):
    """Supported ways to assemble simulator slots into GRPO groups."""

    NONE = "none"
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


def _config_get(config: Mapping[str, Any] | Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    getter = getattr(config, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(config, key, default)


def _parse_legacy_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
    raise ValueError(f"{field_name} must be boolean-like; got {value!r}")


def parse_grpo_grouping_mode(
    value: str | GrpoGroupingMode | None = None,
    *,
    vertical_grouping: Any = False,
) -> GrpoGroupingMode:
    """Parse an explicit mode, falling back to the legacy vertical switch.

    An explicit mode always takes precedence. This lets a migrated
    ``grpo_grouping_mode: horizontal`` configuration coexist temporarily with
    an older ``vertical_grouping`` field while the old field is removed.
    """
    if value is None:
        return (
            GrpoGroupingMode.VERTICAL
            if _parse_legacy_bool(vertical_grouping, "vertical_grouping")
            else GrpoGroupingMode.NONE
        )
    if isinstance(value, GrpoGroupingMode):
        return value
    if isinstance(value, bool):
        return GrpoGroupingMode.VERTICAL if value else GrpoGroupingMode.NONE
    try:
        return GrpoGroupingMode(str(value).strip().lower())
    except ValueError as exc:
        expected = ", ".join(mode.value for mode in GrpoGroupingMode)
        raise ValueError(
            f"Unsupported GRPO grouping mode {value!r}; expected one of: {expected}"
        ) from exc


def resolve_grpo_grouping_mode(
    config: Mapping[str, Any] | Any | None,
) -> GrpoGroupingMode:
    """Resolve the new mode field with backward-compatible legacy fallback."""
    explicit = _config_get(config, "grpo_grouping_mode", None)
    if explicit is None:
        explicit = _config_get(config, "grouping_mode", None)
    legacy = _config_get(config, "vertical_grouping", False)
    return parse_grpo_grouping_mode(explicit, vertical_grouping=legacy)


def resolve_runtime_grpo_grouping_mode(
    environ: Mapping[str, str] | None = None,
) -> GrpoGroupingMode:
    """Resolve the subprocess mode with compatibility for the two old flags."""
    runtime_env = os.environ if environ is None else environ
    explicit = runtime_env.get("RLINF_GRPO_GROUPING_MODE")
    if explicit is not None:
        return parse_grpo_grouping_mode(explicit)
    if _parse_legacy_bool(
        runtime_env.get("TEST_GRPO_VERTICAL_ASSET_POOL", "0"),
        "TEST_GRPO_VERTICAL_ASSET_POOL",
    ):
        return GrpoGroupingMode.VERTICAL
    if _parse_legacy_bool(
        runtime_env.get("TEST_GRPO_GROUP_ASSET_POOL", "0"),
        "TEST_GRPO_GROUP_ASSET_POOL",
    ):
        return GrpoGroupingMode.HORIZONTAL
    return GrpoGroupingMode.NONE


def validate_grpo_grouping_topology(
    *,
    mode: str | GrpoGroupingMode,
    num_processes: int,
    num_envs_per_process: int,
    group_size: int,
    actor_split_num: int = 1,
) -> GrpoGroupingMode:
    """Validate a process/env topology and return its normalized mode."""
    normalized_mode = parse_grpo_grouping_mode(mode)
    dimensions = {
        "num_processes": num_processes,
        "num_envs_per_process": num_envs_per_process,
        "group_size": group_size,
        "actor_split_num": actor_split_num,
    }
    for name, value in dimensions.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be positive integer; got {value!r}")

    num_processes = int(num_processes)
    num_envs_per_process = int(num_envs_per_process)
    group_size = int(group_size)
    actor_split_num = int(actor_split_num)

    if normalized_mode is GrpoGroupingMode.NONE:
        return normalized_mode
    if normalized_mode is GrpoGroupingMode.HORIZONTAL:
        if num_envs_per_process % group_size != 0:
            raise ValueError(
                "Horizontal GRPO grouping requires num_envs_per_process to be "
                "divisible by group_size; got "
                f"num_envs_per_process={num_envs_per_process}, "
                f"group_size={group_size}."
            )
    elif num_processes != group_size:
        raise ValueError(
            "Vertical GRPO grouping requires num_processes == group_size; got "
            f"num_procs={num_processes}, group_size={group_size}."
        )

    batch_size = num_processes * num_envs_per_process
    if batch_size % actor_split_num != 0:
        raise ValueError(
            "GRPO grouping requires batch_size to be divisible by actor_split_num; "
            f"got batch_size={batch_size}, actor_split_num={actor_split_num}."
        )
    actor_batch_size = batch_size // actor_split_num
    if actor_batch_size % group_size != 0:
        raise ValueError(
            "GRPO grouping would split a group across actor ranks; got "
            f"actor_batch_size={actor_batch_size}, group_size={group_size}, "
            f"actor_split_num={actor_split_num}."
        )
    return normalized_mode


def logical_grpo_group_ids(
    *,
    mode: str | GrpoGroupingMode,
    num_processes: int,
    num_envs_per_process: int,
    group_size: int,
) -> tuple[int, ...]:
    """Return one logical group id for every proc-major environment slot."""
    normalized_mode = validate_grpo_grouping_topology(
        mode=mode,
        num_processes=num_processes,
        num_envs_per_process=num_envs_per_process,
        group_size=group_size,
    )
    if normalized_mode is GrpoGroupingMode.NONE:
        return tuple(range(num_processes * num_envs_per_process))
    if normalized_mode is GrpoGroupingMode.VERTICAL:
        return tuple(
            local_env
            for _process_index in range(num_processes)
            for local_env in range(num_envs_per_process)
        )

    groups_per_process = num_envs_per_process // group_size
    return tuple(
        process_index * groups_per_process + local_env // group_size
        for process_index in range(num_processes)
        for local_env in range(num_envs_per_process)
    )


def group_major_batch_indices(
    *,
    mode: str | GrpoGroupingMode,
    num_processes: int,
    num_envs_per_process: int,
    group_size: int,
    actor_split_num: int = 1,
) -> tuple[int, ...]:
    """Return a proc-major-to-group-major batch permutation.

    Horizontal groups are already contiguous in the proc-major simulator batch,
    so their permutation is the identity. Vertical groups interleave the same
    local environment slot across all simulator processes.
    """
    normalized_mode = validate_grpo_grouping_topology(
        mode=mode,
        num_processes=num_processes,
        num_envs_per_process=num_envs_per_process,
        group_size=group_size,
        actor_split_num=actor_split_num,
    )
    if normalized_mode is not GrpoGroupingMode.VERTICAL:
        return tuple(range(num_processes * num_envs_per_process))
    return tuple(
        process_index * num_envs_per_process + local_env
        for local_env in range(num_envs_per_process)
        for process_index in range(num_processes)
    )
