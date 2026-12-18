# Adapted for standalone V2 evaluation. Package imports are local.
"""Configuration, deterministic sampling and rendering for Infinigen tasks."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from benchmark.sim.grouping import (
    GrpoGroupingMode,
    logical_grpo_group_ids,
    parse_grpo_grouping_mode,
)

from .instructions import build_instruction
from .registry import (
    GROUP_VERBS,
    normalize_family,
    normalize_group,
    normalize_verb,
    resolve_task_spec,
)
from .schema import SamplingStrategy, TaskConfig, TaskFamily, TaskGroup, TaskSpec


def _config_get(config: Mapping[str, Any] | Any, key: str, default: Any) -> Any:
    """Read a key from a mapping-like configuration object."""
    if config is None:
        return default
    getter = getattr(config, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(config, key, default)


def _normalize_strategy(value: str | SamplingStrategy) -> SamplingStrategy:
    if isinstance(value, SamplingStrategy):
        return value
    try:
        return SamplingStrategy(str(value).strip().lower())
    except ValueError as exc:
        expected = ", ".join(item.value for item in SamplingStrategy)
        raise ValueError(
            f"Unsupported task sampling strategy {value!r}; expected one of: {expected}"
        ) from exc


def _normalize_sequence(value: Any, field_name: str) -> tuple[Any, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{field_name} must be a non-empty sequence")
    normalized = tuple(value)
    if not normalized:
        raise ValueError(f"{field_name} must be a non-empty sequence")
    return normalized


def parse_task_config(config: Mapping[str, Any] | Any | None) -> TaskConfig:
    """Parse and validate task selection from a mapping-like object.

    Missing configuration resolves to the legacy-compatible default pick task.
    For non-default families, a missing verb list enables every registered verb
    in the selected group. Verb entries for disabled groups are allowed so one
    YAML mapping can be reused while toggling ``enabled_groups``.

    Args:
        config: Dict, OmegaConf-like object, :class:`TaskConfig`, or ``None``.

    Returns:
        Fully normalized immutable task configuration.
    """
    if isinstance(config, TaskConfig):
        return config

    family = normalize_family(_config_get(config, "family", TaskFamily.DEFAULT.value))
    raw_groups = _config_get(config, "enabled_groups", None)
    if raw_groups is None:
        groups = (TaskGroup.GRASP,)
    else:
        groups = tuple(
            normalize_group(value)
            for value in _normalize_sequence(raw_groups, "enabled_groups")
        )
    if len(set(groups)) != len(groups):
        raise ValueError("enabled_groups must not contain duplicates")

    raw_enabled_verbs = _config_get(config, "enabled_verbs", {}) or {}
    if not isinstance(raw_enabled_verbs, Mapping):
        raise ValueError("enabled_verbs must be a mapping from group to verbs")

    configured_verbs: dict[TaskGroup, tuple[str, ...]] = {}
    for raw_group, raw_verbs in raw_enabled_verbs.items():
        group = normalize_group(raw_group)
        verbs = tuple(
            normalize_verb(group, value)
            for value in _normalize_sequence(
                raw_verbs,
                f"enabled_verbs.{group.value}",
            )
        )
        if len(set(verbs)) != len(verbs):
            raise ValueError(f"enabled_verbs.{group.value} must not contain duplicates")
        configured_verbs[group] = verbs

    enabled_verbs: dict[TaskGroup, tuple[str, ...]] = {}
    for group in groups:
        if group in configured_verbs:
            enabled_verbs[group] = configured_verbs[group]
        elif family is TaskFamily.DEFAULT:
            enabled_verbs[group] = ("pick",)
        else:
            enabled_verbs[group] = GROUP_VERBS[group]

    raw_sampling = _config_get(config, "sampling", {}) or {}
    strategy_default = (
        SamplingStrategy.FIXED.value
        if family is TaskFamily.DEFAULT
        else SamplingStrategy.UNIFORM_GROUP_THEN_VERB.value
    )
    strategy = _normalize_strategy(
        _config_get(raw_sampling, "strategy", strategy_default)
    )
    seed = int(_config_get(raw_sampling, "seed", 0))

    parsed = TaskConfig(
        family=family,
        enabled_groups=groups,
        enabled_verbs=enabled_verbs,
        sampling_strategy=strategy,
        seed=seed,
    )
    _validate_resolvable_tasks(parsed)
    return parsed


def _validate_resolvable_tasks(config: TaskConfig) -> None:
    """Resolve every selected task once so configuration fails fast."""
    for group in config.enabled_groups:
        for verb in config.enabled_verbs[group]:
            resolve_task_spec(config.family, group, verb)

    if config.sampling_strategy is SamplingStrategy.FIXED:
        task_count = sum(
            len(config.enabled_verbs[group]) for group in config.enabled_groups
        )
        if task_count != 1:
            raise ValueError(
                "The fixed sampling strategy requires exactly one enabled task"
            )


class TaskManager:
    """Resolve deterministic task assignments without simulator dependencies."""

    def __init__(self, config: Mapping[str, Any] | Any | TaskConfig | None = None):
        """Initialize the task manager.

        Args:
            config: Task-selection configuration. ``None`` selects the
                legacy-compatible default pick task.
        """
        self.config = parse_task_config(config)
        self._sample_index = 0
        self._round_robin_tasks = tuple(
            resolve_task_spec(self.config.family, group, verb)
            for group in self.config.enabled_groups
            for verb in self.config.enabled_verbs[group]
        )

    def reset_sampling(self) -> None:
        """Reset the stateful convenience sampler to its first item."""
        self._sample_index = 0

    def resolve(self, group: str | TaskGroup, verb: str) -> TaskSpec:
        """Resolve a specific task under this manager's configured family."""
        return resolve_task_spec(self.config.family, group, verb)

    def sample_for_slot(self, slot_index: int, round_index: int = 0) -> TaskSpec:
        """Sample one task deterministically for a logical environment slot.

        Args:
            slot_index: Non-negative logical environment index.
            round_index: Non-negative rollout/reset round.

        Returns:
            Resolved task specification.
        """
        if slot_index < 0 or round_index < 0:
            raise ValueError("slot_index and round_index must be non-negative")

        strategy = self.config.sampling_strategy
        if strategy is SamplingStrategy.FIXED:
            return self._round_robin_tasks[0]
        if strategy is SamplingStrategy.ROUND_ROBIN:
            index = round_index * max(1, len(self.config.enabled_groups)) + slot_index
            return self._round_robin_tasks[index % len(self._round_robin_tasks)]

        # Derive a call-order-independent RNG for reproducible distributed use.
        mixed_seed = (
            int(self.config.seed)
            + (round_index + 1) * 1_000_003
            + (slot_index + 1) * 10_009
        )
        rng = random.Random(mixed_seed)
        group = rng.choice(self.config.enabled_groups)
        verb = rng.choice(self.config.enabled_verbs[group])
        return resolve_task_spec(self.config.family, group, verb)

    def sample_for_slots(
        self,
        num_slots: int,
        round_index: int = 0,
    ) -> list[TaskSpec]:
        """Sample one deterministic task for each logical environment slot."""
        if num_slots <= 0:
            raise ValueError("num_slots must be positive")
        return [
            self.sample_for_slot(slot_index, round_index)
            for slot_index in range(num_slots)
        ]

    def sample_vertical(
        self,
        num_processes: int,
        num_envs_per_process: int,
        round_index: int = 0,
    ) -> list[list[TaskSpec]]:
        """Build a proc-major assignment with synchronized vertical GRPO groups.

        Each process receives the same per-local-slot task vector. Consequently,
        ``process_i/local_slot_j`` shares a task with every other process at
        ``local_slot_j``.
        """
        return self.sample_grouped(
            mode=GrpoGroupingMode.VERTICAL,
            num_processes=num_processes,
            num_envs_per_process=num_envs_per_process,
            group_size=num_processes,
            round_index=round_index,
        )

    def sample_horizontal(
        self,
        num_processes: int,
        num_envs_per_process: int,
        group_size: int,
        round_index: int = 0,
    ) -> list[list[TaskSpec]]:
        """Build proc-major assignments shared by contiguous local groups."""
        return self.sample_grouped(
            mode=GrpoGroupingMode.HORIZONTAL,
            num_processes=num_processes,
            num_envs_per_process=num_envs_per_process,
            group_size=group_size,
            round_index=round_index,
        )

    def sample_grouped(
        self,
        *,
        mode: str | GrpoGroupingMode,
        num_processes: int,
        num_envs_per_process: int,
        group_size: int,
        round_index: int = 0,
    ) -> list[list[TaskSpec]]:
        """Sample one task per logical group, then expand to proc-major slots."""
        normalized_mode = parse_grpo_grouping_mode(mode)
        group_ids = logical_grpo_group_ids(
            mode=normalized_mode,
            num_processes=num_processes,
            num_envs_per_process=num_envs_per_process,
            group_size=group_size,
        )
        group_count = max(group_ids) + 1
        group_specs = self.sample_for_slots(group_count, round_index)
        flat_specs = [group_specs[group_id] for group_id in group_ids]
        return [
            flat_specs[
                process_index * num_envs_per_process : (process_index + 1)
                * num_envs_per_process
            ]
            for process_index in range(num_processes)
        ]

    def sample(self) -> TaskSpec:
        """Return the next task from the stateful convenience sampler."""
        spec = self.sample_for_slot(self._sample_index, round_index=0)
        self._sample_index += 1
        return spec

    @staticmethod
    def build_instruction(spec: TaskSpec, category: str) -> str:
        """Render the instruction using the target manifest category."""
        return build_instruction(spec, category)
