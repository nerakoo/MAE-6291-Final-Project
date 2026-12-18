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

"""Deterministic asset-to-scene rotation for Infinigen training.

The schedule deliberately couples the selected asset variant and a slower
category cycle.  For ``k`` assets per category and ``S`` scenes, category
``c`` at step ``t`` prefers

``(c + t % k + t // k) % S``.

Using only ``(c + t) % S`` would make a fixed asset visit only three of six
scenes when ``k=4`` because ``gcd(4, 6)=2``.  The two-part phase below gives
every fixed asset all scenes in ``k * S`` steps.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar

AssetRecord = TypeVar("AssetRecord", bound=Mapping[str, object])


def static_asset_scene_rotation_enabled(
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Return whether the opt-in scene rotation is enabled."""
    environ = os.environ if environ is None else environ
    value = str(environ.get("RLINF_STATIC_ASSET_SCENE_ROTATION", "0")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def static_asset_scene_rotation_cycle_size(
    environ: Mapping[str, str] | None = None,
) -> int:
    """Return the number of selected variants in each category."""
    environ = os.environ if environ is None else environ
    raw_value = environ.get("RLINF_STATIC_ASSET_SCENE_ROTATION_CYCLE_SIZE", "4")
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "RLINF_STATIC_ASSET_SCENE_ROTATION_CYCLE_SIZE must be an integer"
        ) from exc
    if value <= 0:
        raise ValueError(
            "RLINF_STATIC_ASSET_SCENE_ROTATION_CYCLE_SIZE must be positive"
        )
    return value


def normalize_asset_category(value: object) -> str:
    """Return the benchmark-normalized category label."""
    if not isinstance(value, str):
        raise ValueError(f"Asset category must be a non-empty string; got {value!r}")
    normalized = " ".join(value.replace("_", " ").split()).casefold()
    if not normalized:
        raise ValueError("Asset category must be a non-empty string")
    return normalized


def scene_rotation_phase(*, step: int, assets_per_category: int) -> int:
    """Return the cross-product phase for one zero-based training step."""
    step = int(step)
    assets_per_category = int(assets_per_category)
    if step < 0:
        raise ValueError(f"step must be non-negative; got {step}")
    if assets_per_category <= 0:
        raise ValueError(
            f"assets_per_category must be positive; got {assets_per_category}"
        )
    asset_index = step % assets_per_category
    cycle = step // assets_per_category
    return asset_index + cycle


def preferred_scene_index(
    *,
    category_index: int,
    step: int,
    assets_per_category: int,
    num_scenes: int,
) -> int:
    """Return the preferred scene index for one category at one step."""
    category_index = int(category_index)
    num_scenes = int(num_scenes)
    if category_index < 0:
        raise ValueError(f"category_index must be non-negative; got {category_index}")
    if num_scenes <= 0:
        raise ValueError(f"num_scenes must be positive; got {num_scenes}")
    phase = scene_rotation_phase(
        step=step,
        assets_per_category=assets_per_category,
    )
    return (category_index + phase) % num_scenes


def balanced_scene_capacities(
    *,
    item_count: int,
    num_scenes: int,
    offset: int = 0,
) -> tuple[int, ...]:
    """Split any item count across scenes with a maximum difference of one."""
    item_count = int(item_count)
    num_scenes = int(num_scenes)
    offset = int(offset)
    if item_count < 0:
        raise ValueError(f"item_count must be non-negative; got {item_count}")
    if num_scenes <= 0:
        raise ValueError(f"num_scenes must be positive; got {num_scenes}")
    base, remainder = divmod(item_count, num_scenes)
    capacities = [base] * num_scenes
    for index in range(remainder):
        capacities[(offset + index) % num_scenes] += 1
    return tuple(capacities)


def _category_order(
    assets: Sequence[Mapping[str, object]],
    explicit_order: Sequence[str] | None,
) -> tuple[tuple[str, ...], dict[str, int]]:
    ordered: list[str] = []
    seen: set[str] = set()
    for raw_category in explicit_order or ():
        category = normalize_asset_category(raw_category)
        if category in seen:
            raise ValueError(f"category_order contains duplicate {category!r}")
        seen.add(category)
        ordered.append(category)
    for asset in assets:
        category = normalize_asset_category(asset.get("category"))
        if category not in seen:
            seen.add(category)
            ordered.append(category)
    return tuple(ordered), {category: index for index, category in enumerate(ordered)}


def assign_assets_to_scene_slots(
    assets: Sequence[AssetRecord],
    *,
    scene_keys: Sequence[object],
    step: int,
    assets_per_category: int,
    category_order: Sequence[str] | None = None,
) -> tuple[tuple[AssetRecord, ...], ...]:
    """Assign active asset records to balanced scene buckets.

    The first occurrence of each category is its coverage record and receives
    priority for the formula-defined scene.  Repeated records (for weighted
    refill capacity) prefer successive scenes and fill any remaining capacity
    deterministically.  The function supports arbitrary item counts; for
    example 17 assets over four scenes produce capacities ``5/4/4/4``.

    ``scene_keys`` are process-slot identifiers.  They must be unique so that
    slot coverage is also real scene coverage.
    """
    assets = tuple(assets)
    scene_keys = tuple(scene_keys)
    if not scene_keys:
        raise ValueError("scene_keys must contain at least one scene")
    if len(set(scene_keys)) != len(scene_keys):
        raise ValueError("scene_keys must be unique for cross-scene coverage")

    ordered_categories, category_indices = _category_order(assets, category_order)
    del ordered_categories
    phase = scene_rotation_phase(
        step=step,
        assets_per_category=assets_per_category,
    )
    capacities = balanced_scene_capacities(
        item_count=len(assets),
        num_scenes=len(scene_keys),
        offset=phase % len(scene_keys),
    )
    buckets: list[list[AssetRecord]] = [[] for _ in scene_keys]

    occurrence_by_category: dict[str, int] = {}
    indexed_assets = []
    for input_index, asset in enumerate(assets):
        category = normalize_asset_category(asset.get("category"))
        occurrence = occurrence_by_category.get(category, 0)
        occurrence_by_category[category] = occurrence + 1
        category_index = category_indices[category]
        preferred = preferred_scene_index(
            category_index=category_index,
            step=step,
            assets_per_category=assets_per_category,
            num_scenes=len(scene_keys),
        )
        if occurrence:
            preferred = (preferred + occurrence) % len(scene_keys)
        # Coverage records are placed before weighted repeats. Categories with
        # more repeats are handled first within each tier to avoid late packing
        # pressure while retaining deterministic output.
        indexed_assets.append(
            (
                occurrence > 0,
                -occurrence_by_category[category],
                input_index,
                preferred,
                asset,
            )
        )

    for _repeat, _pressure, input_index, preferred, asset in sorted(indexed_assets):
        del input_index
        available = [
            scene_index
            for scene_index, capacity in enumerate(capacities)
            if len(buckets[scene_index]) < capacity
        ]
        if not available:
            raise RuntimeError("Scene assignment exhausted capacity unexpectedly")
        scene_index = min(
            available,
            key=lambda candidate: (
                (candidate - preferred) % len(scene_keys),
                len(buckets[candidate]),
                candidate,
            ),
        )
        buckets[scene_index].append(asset)

    return tuple(tuple(bucket) for bucket in buckets)


def assign_asset_groups_to_scene_slots(
    assets: Sequence[AssetRecord],
    *,
    group_size: int,
    scene_keys: Sequence[object],
    step: int,
    assets_per_category: int,
    category_order: Sequence[str],
    mandatory_predicate: Callable[[Mapping[str, object]], bool] | None = None,
) -> tuple[tuple[AssetRecord, ...], ...]:
    """Assign complete category-diverse groups without splitting a group.

    The static sampler emits group-major records. Its round-robin mandatory
    coverage makes every mandatory category in one group prefer the same scene
    whenever the physical group count is a multiple of the scene count (the
    supported 6-GPU and 8-GPU layouts both have two groups per scene). Keeping
    those groups intact preserves the four-distinct-category local pool
    contract.

    Uneven group counts are still supported: scene capacities differ by at
    most one, and a full preferred bucket falls forward deterministically.
    """
    assets = tuple(assets)
    group_size = int(group_size)
    scene_keys = tuple(scene_keys)
    if group_size <= 0:
        raise ValueError(f"group_size must be positive; got {group_size}")
    if len(assets) % group_size:
        raise ValueError(
            f"Asset count {len(assets)} must be divisible by group_size={group_size}"
        )
    if not scene_keys:
        raise ValueError("scene_keys must contain at least one scene")
    if len(set(scene_keys)) != len(scene_keys):
        raise ValueError("scene_keys must be unique for cross-scene coverage")

    _, category_indices = _category_order(assets, category_order)
    phase = scene_rotation_phase(
        step=step,
        assets_per_category=assets_per_category,
    )
    groups = tuple(
        assets[start : start + group_size]
        for start in range(0, len(assets), group_size)
    )
    capacities = balanced_scene_capacities(
        item_count=len(groups),
        num_scenes=len(scene_keys),
        offset=phase % len(scene_keys),
    )
    scene_groups: list[list[tuple[AssetRecord, ...]]] = [[] for _ in scene_keys]

    if mandatory_predicate is None:
        from benchmark.sim.asset_sampling import (
            static_asset_record_metadata,
        )

        def _default_mandatory_predicate(asset: Mapping[str, object]) -> bool:
            return static_asset_record_metadata(asset)[1]

        mandatory_predicate = _default_mandatory_predicate

    for group_index, group in enumerate(groups):
        categories = [
            normalize_asset_category(asset.get("category")) for asset in group
        ]
        if len(set(categories)) != len(categories):
            raise ValueError(
                f"Asset group {group_index} repeats a category: {categories}"
            )
        preferred_scenes = {
            preferred_scene_index(
                category_index=category_indices[category],
                step=step,
                assets_per_category=assets_per_category,
                num_scenes=len(scene_keys),
            )
            for asset, category in zip(group, categories)
            if mandatory_predicate(asset)
        }
        if len(preferred_scenes) > 1:
            raise ValueError(
                "Static sampler group contains mandatory categories assigned to "
                f"different scenes: group={group_index}, scenes={preferred_scenes}"
            )
        preferred = (
            next(iter(preferred_scenes))
            if preferred_scenes
            else (group_index + phase) % len(scene_keys)
        )
        available = [
            scene_index
            for scene_index, capacity in enumerate(capacities)
            if len(scene_groups[scene_index]) < capacity
        ]
        scene_index = min(
            available,
            key=lambda candidate: (
                (candidate - preferred) % len(scene_keys),
                len(scene_groups[candidate]),
                candidate,
            ),
        )
        scene_groups[scene_index].append(group)

    return tuple(
        tuple(asset for group in bucket for asset in group) for bucket in scene_groups
    )


def flatten_scene_buckets(
    buckets: Sequence[Sequence[AssetRecord]],
) -> tuple[AssetRecord, ...]:
    """Flatten scene-major buckets into the proc-major spawn order."""
    return tuple(asset for bucket in buckets for asset in bucket)
