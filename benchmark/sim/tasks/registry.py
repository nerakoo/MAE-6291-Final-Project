# Adapted for standalone V2 evaluation. Package imports are local.
"""Task registry and implementation routing for Infinigen."""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

from .schema import TaskFamily, TaskGroup, TaskImplementation, TaskSpec

GRASP_VERBS: Final[tuple[str, ...]] = ("pick", "get", "grab", "lift", "hold")
MOVE_VERBS: Final[tuple[str, ...]] = ("move", "bring", "center")
CONTACT_VERBS: Final[tuple[str, ...]] = (
    "push",
    "pull",
    "slide",
    "touch",
    "knock",
)
PLACEMENT_VERBS: Final[tuple[str, ...]] = (
    "place",
    "rest",
    "drop",
    "throw",
    "stack",
)
POSE_VERBS: Final[tuple[str, ...]] = ("rotate", "turn", "flip", "twist", "point")

GROUP_VERBS = MappingProxyType(
    {
        TaskGroup.GRASP: GRASP_VERBS,
        TaskGroup.MOVE: MOVE_VERBS,
        TaskGroup.CONTACT: CONTACT_VERBS,
        TaskGroup.PLACEMENT: PLACEMENT_VERBS,
        TaskGroup.POSE: POSE_VERBS,
    }
)

_GRASP_REWARD_BACKENDS: Final[dict[str, str]] = {
    "pick": "grasp_pick",
    "get": "grasp_pick",
    "grab": "grasp_pick",
    "lift": "grasp_lift",
    "hold": "grasp_hold",
}
_MOVE_REWARD_BACKENDS: Final[dict[str, str]] = {
    "move": "contacted_planar_move",
    "bring": "contacted_planar_move",
}
_CONTACT_REWARD_BACKENDS: Final[dict[str, str]] = {
    "push": "contacted_planar_move",
    "pull": "contacted_planar_move",
    "touch": "touch_contact_hold",
}


def normalize_family(value: str | TaskFamily) -> TaskFamily:
    """Normalize and validate a task-family value."""
    if isinstance(value, TaskFamily):
        return value
    try:
        return TaskFamily(str(value).strip().lower())
    except ValueError as exc:
        expected = ", ".join(item.value for item in TaskFamily)
        raise ValueError(
            f"Unsupported Infinigen task family {value!r}; expected one of: {expected}"
        ) from exc


def normalize_group(value: str | TaskGroup) -> TaskGroup:
    """Normalize and validate a task-group value."""
    if isinstance(value, TaskGroup):
        return value
    try:
        return TaskGroup(str(value).strip().lower())
    except ValueError as exc:
        expected = ", ".join(item.value for item in TaskGroup)
        raise ValueError(
            f"Unsupported Infinigen task group {value!r}; expected one of: {expected}"
        ) from exc


def normalize_verb(group: TaskGroup, value: str) -> str:
    """Normalize a verb and verify that it belongs to ``group``."""
    verb = str(value).strip().lower()
    if verb not in GROUP_VERBS[group]:
        expected = ", ".join(GROUP_VERBS[group])
        raise ValueError(
            f"Unsupported verb {value!r} for task group {group.value!r}; "
            f"expected one of: {expected}"
        )
    return verb


def verbs_for_group(group: str | TaskGroup) -> tuple[str, ...]:
    """Return the registered verbs for one operation group."""
    return GROUP_VERBS[normalize_group(group)]


def resolve_task_spec(
    family: str | TaskFamily,
    group: str | TaskGroup,
    verb: str,
) -> TaskSpec:
    """Resolve requested semantics to the currently available implementation.

    The default family preserves the existing ``pick`` task as a compatibility
    marker. Acknowledge formally implements all five grasp verbs plus
    move/bring and push/pull/touch. Every other valid request is retained in
    the returned key but executes an explicit placeholder ``pick`` task until
    its real instruction and reward are added.

    Args:
        family: Requested top-level task family.
        group: Requested physical-operation group.
        verb: Requested operation verb.

    Returns:
        Immutable resolved task specification.

    Raises:
        ValueError: If family, group or verb is unknown, or if ``default`` is
            configured as anything other than ``grasp/pick``.
    """
    normalized_family = normalize_family(family)
    normalized_group = normalize_group(group)
    normalized_verb = normalize_verb(normalized_group, verb)

    if normalized_family is TaskFamily.DEFAULT:
        if normalized_group is not TaskGroup.GRASP or normalized_verb != "pick":
            raise ValueError(
                "The default task family is the compatibility marker for "
                "grasp/pick only."
            )
        return TaskSpec(
            family=normalized_family,
            group=normalized_group,
            verb=normalized_verb,
            instruction_verb="pick",
            reward_backend="legacy_grasp",
            implementation=TaskImplementation.COMPATIBILITY,
        )

    if (
        normalized_family is TaskFamily.ACKNOWLEDGE
        and normalized_group is TaskGroup.GRASP
    ):
        return TaskSpec(
            family=normalized_family,
            group=normalized_group,
            verb=normalized_verb,
            instruction_verb=normalized_verb,
            reward_backend=_GRASP_REWARD_BACKENDS[normalized_verb],
            implementation=TaskImplementation.IMPLEMENTED,
        )

    if (
        normalized_family is TaskFamily.ACKNOWLEDGE
        and normalized_group is TaskGroup.MOVE
        and normalized_verb in _MOVE_REWARD_BACKENDS
    ):
        return TaskSpec(
            family=normalized_family,
            group=normalized_group,
            verb=normalized_verb,
            instruction_verb=normalized_verb,
            reward_backend=_MOVE_REWARD_BACKENDS[normalized_verb],
            implementation=TaskImplementation.IMPLEMENTED,
        )

    if (
        normalized_family is TaskFamily.ACKNOWLEDGE
        and normalized_group is TaskGroup.CONTACT
        and normalized_verb in _CONTACT_REWARD_BACKENDS
    ):
        return TaskSpec(
            family=normalized_family,
            group=normalized_group,
            verb=normalized_verb,
            instruction_verb=normalized_verb,
            reward_backend=_CONTACT_REWARD_BACKENDS[normalized_verb],
            implementation=TaskImplementation.IMPLEMENTED,
        )

    return TaskSpec(
        family=normalized_family,
        group=normalized_group,
        verb=normalized_verb,
        instruction_verb="pick",
        reward_backend="placeholder_pick",
        implementation=TaskImplementation.PLACEHOLDER,
    )


DEFAULT_TASK_SPEC: Final[TaskSpec] = resolve_task_spec(
    TaskFamily.DEFAULT,
    TaskGroup.GRASP,
    "pick",
)
