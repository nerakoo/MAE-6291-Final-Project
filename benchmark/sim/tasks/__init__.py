# Adapted for standalone V2 evaluation. Package imports are local.
"""Public task-layer API for the Infinigen environment."""

from .instructions import build_instruction, normalize_asset_name
from .manager import TaskManager, parse_task_config
from .registry import (
    CONTACT_VERBS,
    DEFAULT_TASK_SPEC,
    GRASP_VERBS,
    GROUP_VERBS,
    MOVE_VERBS,
    PLACEMENT_VERBS,
    POSE_VERBS,
    resolve_task_spec,
    verbs_for_group,
)
from .schema import (
    SamplingStrategy,
    TaskConfig,
    TaskFamily,
    TaskGroup,
    TaskImplementation,
    TaskSpec,
)

__all__ = [
    "CONTACT_VERBS",
    "DEFAULT_TASK_SPEC",
    "GRASP_VERBS",
    "GROUP_VERBS",
    "MOVE_VERBS",
    "PLACEMENT_VERBS",
    "POSE_VERBS",
    "SamplingStrategy",
    "TaskConfig",
    "TaskFamily",
    "TaskGroup",
    "TaskImplementation",
    "TaskManager",
    "TaskSpec",
    "build_instruction",
    "normalize_asset_name",
    "parse_task_config",
    "resolve_task_spec",
    "verbs_for_group",
]
