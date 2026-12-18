# Adapted for standalone V2 evaluation. Package imports are local.
"""Typed task contracts for the Infinigen environment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class _StringEnum(str, Enum):
    """Enum whose string representation is its serialized value."""

    def __str__(self) -> str:
        return self.value


class TaskFamily(_StringEnum):
    """Top-level Infinigen task families."""

    DEFAULT = "default"
    ACKNOWLEDGE = "acknowledge"
    SPATIAL = "spatial"


class TaskGroup(_StringEnum):
    """Physical-operation groups shared by task families."""

    GRASP = "grasp"
    MOVE = "move"
    CONTACT = "contact"
    PLACEMENT = "placement"
    POSE = "pose"


class TaskImplementation(_StringEnum):
    """Implementation state of a resolved task."""

    COMPATIBILITY = "compatibility"
    IMPLEMENTED = "implemented"
    PLACEHOLDER = "placeholder"


class SamplingStrategy(_StringEnum):
    """Supported task sampling strategies."""

    FIXED = "fixed"
    UNIFORM_GROUP_THEN_VERB = "uniform_group_then_verb"
    ROUND_ROBIN = "round_robin"


@dataclass(frozen=True)
class TaskSpec:
    """Resolved task semantics for one environment episode.

    ``family``, ``group`` and ``verb`` preserve the task requested by the
    configuration. ``instruction_verb`` and ``reward_backend`` describe the
    behavior currently executed. This distinction makes unfinished tasks
    explicit instead of silently presenting them as implemented.
    """

    family: TaskFamily
    group: TaskGroup
    verb: str
    instruction_verb: str
    reward_backend: str
    implementation: TaskImplementation

    @property
    def key(self) -> str:
        """Return the stable requested-task identifier."""
        return f"{self.family.value}/{self.group.value}/{self.verb}"

    @property
    def is_implemented(self) -> bool:
        """Return whether the requested task has a formal implementation."""
        return self.implementation is TaskImplementation.IMPLEMENTED

    @property
    def is_placeholder(self) -> bool:
        """Return whether execution is using the explicit placeholder task."""
        return self.implementation is TaskImplementation.PLACEHOLDER

    @property
    def is_compatibility(self) -> bool:
        """Return whether this is the legacy-compatible default task."""
        return self.implementation is TaskImplementation.COMPATIBILITY

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable task representation."""
        return {
            "family": self.family.value,
            "group": self.group.value,
            "verb": self.verb,
            "instruction_verb": self.instruction_verb,
            "reward_backend": self.reward_backend,
            "implementation": self.implementation.value,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskSpec":
        """Construct a task specification from serialized values.

        Args:
            value: Mapping produced by :meth:`to_dict`.

        Returns:
            Reconstructed immutable task specification.
        """
        return cls(
            family=TaskFamily(str(value["family"])),
            group=TaskGroup(str(value["group"])),
            verb=str(value["verb"]),
            instruction_verb=str(value["instruction_verb"]),
            reward_backend=str(value["reward_backend"]),
            implementation=TaskImplementation(str(value["implementation"])),
        )


@dataclass(frozen=True)
class TaskConfig:
    """Validated task-selection configuration used by :class:`TaskManager`."""

    family: TaskFamily
    enabled_groups: tuple[TaskGroup, ...]
    enabled_verbs: Mapping[TaskGroup, tuple[str, ...]]
    sampling_strategy: SamplingStrategy
    seed: int
