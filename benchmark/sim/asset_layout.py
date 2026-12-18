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

"""Sequential target-and-distractor layout planning for Infinigen tables."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence


class LayoutPlacementError(RuntimeError):
    """Raised when the requested asset layout cannot fit on the table."""


def asset_class_key(asset: Mapping[str, object]) -> str:
    """Return the required manifest category used for pool diversity."""
    raw_value = asset.get("category")
    if not isinstance(raw_value, str):
        raise ValueError(
            f"Asset {asset.get('uid', '<unknown>')!r} has no non-empty "
            "string category"
        )
    value = " ".join(raw_value.replace("_", " ").split()).casefold()
    if not value:
        raise ValueError(
            f"Asset {asset.get('uid', '<unknown>')!r} has no non-empty "
            "string category"
        )
    return value


def select_class_diverse_asset_window(
    assets: Sequence[Mapping[str, object]],
    *,
    start: int,
    count: int,
    group_size: int,
) -> list[Mapping[str, object]]:
    """Select a deterministic window with distinct categories per group.

    Categories advance round-robin in manifest order. Repeated visits to one
    category advance through that category's instances, so an asset manifest
    may be streamed indefinitely without padding or dropping records.
    """
    group_size = int(group_size)
    count = int(count)
    start = int(start)
    if count <= 0 or count % group_size != 0:
        raise ValueError(
            "Class-diverse asset window count must be a positive multiple "
            f"of group_size={group_size}"
        )
    if start % group_size != 0:
        raise ValueError(
            f"Class-diverse asset window start={start} is not aligned to "
            f"group_size={group_size}"
        )
    category_order: list[str] = []
    category_buckets: dict[str, list[Mapping[str, object]]] = {}
    for asset in assets:
        category = asset_class_key(asset)
        if category not in category_buckets:
            category_order.append(category)
            category_buckets[category] = []
        category_buckets[category].append(asset)
    if len(category_order) < group_size:
        raise ValueError(
            f"Asset pool has only {len(category_order)} categories, but "
            f"{group_size} distinct categories are required per preload group"
        )

    selected = []
    category_count = len(category_order)
    for absolute_index in range(start, start + count):
        category = category_order[absolute_index % category_count]
        bucket = category_buckets[category]
        category_instance_index = (absolute_index // category_count) % len(bucket)
        selected.append(bucket[category_instance_index])
    return selected


@dataclass(frozen=True)
class DistractorPlacementConfig:
    """Configuration for visible distractors around one target asset."""

    count: int = 0
    min_clearance_m: float = 0.10
    candidates_per_object: int = 128
    max_layout_restarts: int = 10
    random_yaw: bool = True

    @classmethod
    def from_mapping(
        cls, values: Mapping[str, object] | None
    ) -> DistractorPlacementConfig:
        """Build and validate a config from a Hydra-compatible mapping."""
        values = values or {}
        try:
            count = int(values.get("count", cls.count))
            min_clearance_m = float(values.get("min_clearance_m", cls.min_clearance_m))
            candidates_per_object = int(
                values.get("candidates_per_object", cls.candidates_per_object)
            )
            max_layout_restarts = int(
                values.get("max_layout_restarts", cls.max_layout_restarts)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "asset_placement.distractors contains a non-numeric value"
            ) from exc

        random_yaw = values.get("random_yaw", cls.random_yaw)
        if not isinstance(random_yaw, bool):
            raise ValueError("asset_placement.distractors.random_yaw must be a boolean")
        if count < 0:
            raise ValueError("asset_placement.distractors.count must be non-negative")
        if not math.isfinite(min_clearance_m) or min_clearance_m < 0:
            raise ValueError(
                "asset_placement.distractors.min_clearance_m must be finite "
                "and non-negative"
            )
        if candidates_per_object <= 0:
            raise ValueError(
                "asset_placement.distractors.candidates_per_object must be positive"
            )
        if max_layout_restarts <= 0:
            raise ValueError(
                "asset_placement.distractors.max_layout_restarts must be positive"
            )
        return cls(
            count=count,
            min_clearance_m=min_clearance_m,
            candidates_per_object=candidates_per_object,
            max_layout_restarts=max_layout_restarts,
            random_yaw=random_yaw,
        )

    @property
    def total_visible_assets(self) -> int:
        """Return one target plus the configured distractor count."""
        return self.count + 1

    def to_dict(self) -> dict[str, object]:
        """Return a process-safe representation for the Isaac worker."""
        return {
            "count": self.count,
            "min_clearance_m": self.min_clearance_m,
            "candidates_per_object": self.candidates_per_object,
            "max_layout_restarts": self.max_layout_restarts,
            "random_yaw": self.random_yaw,
        }


@dataclass(frozen=True)
class LocalFootprint:
    """Asset XY bounds relative to its root prim before yaw rotation."""

    min_x_m: float
    min_y_m: float
    max_x_m: float
    max_y_m: float

    def __post_init__(self) -> None:
        values = (self.min_x_m, self.min_y_m, self.max_x_m, self.max_y_m)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Asset footprint values must be finite")
        if self.min_x_m >= self.max_x_m or self.min_y_m >= self.max_y_m:
            raise ValueError("Asset footprint must have positive XY area")

    @property
    def corners(self) -> tuple[tuple[float, float], ...]:
        """Return the four local XY corners."""
        return (
            (self.min_x_m, self.min_y_m),
            (self.min_x_m, self.max_y_m),
            (self.max_x_m, self.min_y_m),
            (self.max_x_m, self.max_y_m),
        )


@dataclass(frozen=True)
class Aabb2D:
    """Axis-aligned XY bounds in world coordinates."""

    min_x_m: float
    min_y_m: float
    max_x_m: float
    max_y_m: float


@dataclass(frozen=True)
class AssetPose2D:
    """Planned root position and yaw for one asset."""

    x_m: float
    y_m: float
    yaw_rad: float
    world_aabb: Aabb2D


def rotated_footprint_aabb(
    footprint: LocalFootprint,
    *,
    x_m: float,
    y_m: float,
    yaw_rad: float,
) -> Aabb2D:
    """Return a conservative world AABB for a yaw-rotated local footprint."""
    cosine = math.cos(yaw_rad)
    sine = math.sin(yaw_rad)
    corners = [
        (
            x_m + cosine * local_x - sine * local_y,
            y_m + sine * local_x + cosine * local_y,
        )
        for local_x, local_y in footprint.corners
    ]
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]
    return Aabb2D(min(xs), min(ys), max(xs), max(ys))


def aabb_clearance(first: Aabb2D, second: Aabb2D) -> float:
    """Return edge-to-edge Euclidean clearance between two world AABBs."""
    dx = max(
        float(first.min_x_m) - float(second.max_x_m),
        float(second.min_x_m) - float(first.max_x_m),
        0.0,
    )
    dy = max(
        float(first.min_y_m) - float(second.max_y_m),
        float(second.min_y_m) - float(first.max_y_m),
        0.0,
    )
    return math.hypot(dx, dy)


def aabbs_overlap(first: Aabb2D, second: Aabb2D) -> bool:
    """Return whether two AABBs overlap with positive area."""
    return not (
        first.max_x_m <= second.min_x_m
        or second.max_x_m <= first.min_x_m
        or first.max_y_m <= second.min_y_m
        or second.max_y_m <= first.min_y_m
    )


def select_visible_asset_indices(
    *,
    pool_size: int,
    target_index: int,
    distractor_count: int,
    rng: random.Random,
) -> list[int]:
    """Return target first, followed by distinct non-target asset indices."""
    pool_size = int(pool_size)
    target_index = int(target_index)
    distractor_count = int(distractor_count)
    if pool_size <= 0:
        raise ValueError("Asset pool must contain at least one asset")
    if target_index < 0 or target_index >= pool_size:
        raise ValueError(
            f"Target index {target_index} is outside asset pool size {pool_size}"
        )
    if distractor_count < 0:
        raise ValueError("Distractor count must be non-negative")
    remaining_indices = [
        asset_index for asset_index in range(pool_size) if asset_index != target_index
    ]
    if len(remaining_indices) < distractor_count:
        raise ValueError(
            f"Target asset {target_index} has only {len(remaining_indices)} "
            f"distinct distractor candidates; {distractor_count} required"
        )
    return [
        target_index,
        *rng.sample(remaining_indices, distractor_count),
    ]


def choose_or_reuse_group_visible_indices(
    *,
    current_by_group: dict[int, tuple[int, ...]],
    call_cache: dict[int, tuple[int, ...]],
    group_index: int,
    full_group_reset: bool,
    pool_size: int,
    target_index: int,
    distractor_count: int,
    rng: random.Random,
) -> tuple[int, ...]:
    """Choose one visible identity tuple and reuse it across a GRPO group."""
    group_index = int(group_index)
    target_index = int(target_index)
    if group_index in call_cache:
        return call_cache[group_index]

    visible = current_by_group.get(group_index)
    if not full_group_reset and visible is not None:
        if (
            not visible
            or int(visible[0]) != target_index
            or len(visible) != int(distractor_count) + 1
            or len(set(visible)) != len(visible)
        ):
            raise RuntimeError(
                "Persisted GRPO group visible assets do not match the "
                "current target/distractor configuration"
            )
    else:
        visible = tuple(
            select_visible_asset_indices(
                pool_size=pool_size,
                target_index=target_index,
                distractor_count=distractor_count,
                rng=rng,
            )
        )
        current_by_group[group_index] = visible

    call_cache[group_index] = visible
    return visible


def _candidate_pose(
    *,
    footprint: LocalFootprint,
    table_xy_bounds: Sequence[float],
    rng: random.Random,
    random_yaw: bool,
) -> AssetPose2D | None:
    yaw_rad = rng.uniform(0.0, 2.0 * math.pi) if random_yaw else 0.0
    origin_aabb = rotated_footprint_aabb(footprint, x_m=0.0, y_m=0.0, yaw_rad=yaw_rad)
    table_min_x, table_min_y, table_max_x, table_max_y = table_xy_bounds
    # Both the asset root and its full rotated footprint must remain inside the
    # configured placement interval.
    root_min_x = max(
        float(table_min_x),
        float(table_min_x) - origin_aabb.min_x_m,
    )
    root_max_x = min(
        float(table_max_x),
        float(table_max_x) - origin_aabb.max_x_m,
    )
    root_min_y = max(
        float(table_min_y),
        float(table_min_y) - origin_aabb.min_y_m,
    )
    root_max_y = min(
        float(table_max_y),
        float(table_max_y) - origin_aabb.max_y_m,
    )
    if root_min_x > root_max_x or root_min_y > root_max_y:
        return None
    x_m = rng.uniform(root_min_x, root_max_x)
    y_m = rng.uniform(root_min_y, root_max_y)
    return AssetPose2D(
        x_m=x_m,
        y_m=y_m,
        yaw_rad=yaw_rad,
        world_aabb=rotated_footprint_aabb(footprint, x_m=x_m, y_m=y_m, yaw_rad=yaw_rad),
    )


def _minimum_clearance(candidate: AssetPose2D, placed: Sequence[AssetPose2D]) -> float:
    return min(
        aabb_clearance(candidate.world_aabb, other.world_aabb) for other in placed
    )


def _is_valid_candidate(
    candidate: AssetPose2D,
    placed: Sequence[AssetPose2D],
    min_clearance_m: float,
) -> bool:
    for other in placed:
        if aabbs_overlap(candidate.world_aabb, other.world_aabb):
            return False
        if (
            aabb_clearance(candidate.world_aabb, other.world_aabb) + 1e-9
            < min_clearance_m
        ):
            return False
    return True


def plan_sequential_asset_layout(
    *,
    table_xy_bounds: Sequence[float],
    footprints: Sequence[LocalFootprint],
    rng: random.Random,
    config: DistractorPlacementConfig,
) -> list[AssetPose2D]:
    """Place target randomly, then add distractors using max-min sampling.

    The first footprint is the target. Each later asset samples several legal
    candidates and keeps the candidate whose minimum clearance to all already
    placed assets is largest.
    """
    if len(table_xy_bounds) != 4:
        raise ValueError("table_xy_bounds must contain min_x, min_y, max_x, max_y")
    table_min_x, table_min_y, table_max_x, table_max_y = (
        float(value) for value in table_xy_bounds
    )
    if not all(
        math.isfinite(value)
        for value in (table_min_x, table_min_y, table_max_x, table_max_y)
    ):
        raise ValueError("table_xy_bounds values must be finite")
    if table_min_x >= table_max_x or table_min_y >= table_max_y:
        raise ValueError("table_xy_bounds must have positive XY area")
    if len(footprints) != config.total_visible_assets:
        raise ValueError(
            "Expected one target plus "
            f"{config.count} distractors, received {len(footprints)} footprints"
        )

    normalized_bounds = (table_min_x, table_min_y, table_max_x, table_max_y)
    failed_index = 0
    for _restart in range(config.max_layout_restarts):
        target = None
        for _ in range(config.candidates_per_object):
            target = _candidate_pose(
                footprint=footprints[0],
                table_xy_bounds=normalized_bounds,
                rng=rng,
                random_yaw=config.random_yaw,
            )
            if target is not None:
                break
        if target is None:
            failed_index = 0
            continue

        placed = [target]
        layout_failed = False
        for object_index, footprint in enumerate(footprints[1:], start=1):
            failed_index = object_index
            best_candidate = None
            best_score = -1.0
            for _ in range(config.candidates_per_object):
                candidate = _candidate_pose(
                    footprint=footprint,
                    table_xy_bounds=normalized_bounds,
                    rng=rng,
                    random_yaw=config.random_yaw,
                )
                if candidate is None or not _is_valid_candidate(
                    candidate, placed, config.min_clearance_m
                ):
                    continue
                score = _minimum_clearance(candidate, placed)
                if score > best_score:
                    best_candidate = candidate
                    best_score = score
            if best_candidate is None:
                layout_failed = True
                break
            placed.append(best_candidate)
        if not layout_failed:
            return placed

    raise LayoutPlacementError(
        "Unable to place one target plus "
        f"{config.count} distractors within table bounds {normalized_bounds}; "
        f"failed while placing object index {failed_index} after "
        f"{config.max_layout_restarts} layout restarts "
        f"(min_clearance_m={config.min_clearance_m}, "
        f"candidates_per_object={config.candidates_per_object})"
    )
