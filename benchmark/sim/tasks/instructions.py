# Adapted for standalone V2 evaluation. Package imports are local.
"""Category-conditioned natural-language instructions for Infinigen tasks."""

from __future__ import annotations

from typing import Final

from .schema import TaskSpec

_INSTRUCTION_TEMPLATES: Final[dict[str, str]] = {
    "pick": "pick up the {asset}",
    "get": "get the {asset}",
    "grab": "grab the {asset}",
    "lift": "lift the {asset}",
    "hold": "hold the {asset}",
    "move": "move the {asset}",
    "bring": "bring the {asset}",
    "push": "push the {asset}",
    "pull": "pull the {asset}",
    "touch": "touch the {asset}",
}
_LEADING_ARTICLES: Final[tuple[str, ...]] = ("a ", "an ", "the ", "some ")


def normalize_asset_name(category: str) -> str:
    """Normalize a required asset category for use in an instruction.

    Args:
        category: Human-readable manifest category.

    Returns:
        Non-empty category without a leading English article.

    Raises:
        ValueError: If category is not a non-empty string.
    """
    if not isinstance(category, str):
        raise ValueError("Asset category must be a non-empty string")
    normalized = " ".join(category.replace("_", " ").strip().split())
    if not normalized:
        raise ValueError("Asset category must be a non-empty string")
    folded = normalized.casefold()
    for article in _LEADING_ARTICLES:
        if folded.startswith(article):
            stripped = normalized[len(article) :].strip()
            if not stripped:
                raise ValueError("Asset category must be a non-empty string")
            return stripped
    return normalized


def build_instruction(spec: TaskSpec, category: str) -> str:
    """Build a category-conditioned instruction for a resolved task.

    Placeholder tasks deliberately use ``spec.instruction_verb == "pick"`` so
    their emitted language cannot be mistaken for an implemented operation.

    Args:
        spec: Resolved task specification.
        category: Active target asset category.

    Returns:
        Canonical lower-case imperative instruction.

    Raises:
        ValueError: If the resolved instruction verb has no registered template.
    """
    template = _INSTRUCTION_TEMPLATES.get(spec.instruction_verb)
    if template is None:
        raise ValueError(
            f"No instruction template for resolved verb {spec.instruction_verb!r}"
        )
    return template.format(asset=normalize_asset_name(category))
