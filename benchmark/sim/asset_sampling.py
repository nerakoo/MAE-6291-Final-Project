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

"""Static weighted asset allocation for the Infinigen environment.

The weight plan is deliberately separate from the training configuration.  It
selects a release subset, fixes category/asset order and assigns a positive
sampling weight to every selected asset.  Weights only affect which assets are
allocated to extra candidate slots and later refill resets; they never touch
rewards, advantages or losses.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import yaml

_WEIGHT_FIELD = "_rlinf_static_sampling_weight"
_MANDATORY_FIELD = "_rlinf_static_sampling_mandatory"
_COVERAGE_ROUNDS_FIELD = "_rlinf_static_sampling_coverage_rounds"


def normalize_asset_category(value: object) -> str:
    """Normalize one required benchmark category for comparisons."""
    if not isinstance(value, str):
        raise ValueError("Asset category must be a non-empty string")
    normalized = " ".join(value.replace("_", " ").split()).casefold()
    if not normalized:
        raise ValueError("Asset category must be a non-empty string")
    return normalized


@dataclass(frozen=True)
class StaticAssetWeight:
    """One selected asset and its immutable allocation weight."""

    uid: str
    category: str
    static_weight: float


@dataclass(frozen=True)
class StaticAssetSamplingPlan:
    """Validated, ordered static sampling plan loaded from YAML."""

    source_path: str
    categories: tuple[str, ...]
    assets_by_category: tuple[tuple[StaticAssetWeight, ...], ...]

    @property
    def assets(self) -> tuple[StaticAssetWeight, ...]:
        """Return all selected assets in category-major plan order."""
        return tuple(asset for bucket in self.assets_by_category for asset in bucket)


def static_asset_sampling_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether the opt-in static weighted sampler is enabled."""
    environ = os.environ if environ is None else environ
    value = str(environ.get("RLINF_STATIC_ASSET_SAMPLING", "0")).strip().lower()
    enabled = value in {"1", "true", "yes", "on"}
    if enabled:
        mode = str(
            environ.get("RLINF_STATIC_ASSET_SAMPLING_MODE", "static_weighted")
        ).strip()
        if mode != "static_weighted":
            raise ValueError(
                "RLINF_STATIC_ASSET_SAMPLING_MODE must be 'static_weighted' "
                f"when enabled; got {mode!r}"
            )
    return enabled


def static_asset_sampling_weights_path(
    environ: Mapping[str, str] | None = None,
) -> str:
    """Return the configured external weight-plan path or fail explicitly."""
    environ = os.environ if environ is None else environ
    path = str(environ.get("RLINF_STATIC_ASSET_WEIGHTS_FILE", "")).strip()
    if not path:
        raise ValueError(
            "RLINF_STATIC_ASSET_WEIGHTS_FILE is required when "
            "RLINF_STATIC_ASSET_SAMPLING is enabled"
        )
    return path


def static_asset_sampling_seed(environ: Mapping[str, str] | None = None) -> int:
    """Return the deterministic allocation seed."""
    environ = os.environ if environ is None else environ
    raw_value = environ.get("RLINF_STATIC_ASSET_SAMPLING_SEED", "42")
    try:
        return int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("RLINF_STATIC_ASSET_SAMPLING_SEED must be an integer") from exc


def static_asset_record_metadata(
    asset: Mapping[str, object],
) -> tuple[float, bool, int]:
    """Return weight, mandatory flag and global coverage rounds for a record."""
    weight = _record_weight(asset)
    mandatory = bool(asset.get(_MANDATORY_FIELD, False))
    try:
        coverage_rounds = int(asset.get(_COVERAGE_ROUNDS_FIELD, 0))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Asset {asset.get('uid')!r} has invalid mandatory coverage rounds"
        ) from exc
    if coverage_rounds < 0:
        raise ValueError("Static asset mandatory coverage rounds must be non-negative")
    return weight, mandatory, coverage_rounds


def load_static_asset_sampling_plan(
    path: str | os.PathLike[str],
) -> StaticAssetSamplingPlan:
    """Load the ordered ``categories[*].assets[*]`` weight-plan schema."""
    source_path = Path(path).expanduser()
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Static asset weight plan does not exist: {source_path}"
        )
    with source_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream) or {}
    if not isinstance(payload, Mapping):
        raise ValueError("Static asset weight plan root must be a mapping")
    categories_value = payload.get("categories")
    if not isinstance(categories_value, list) or not categories_value:
        raise ValueError(
            "Static asset weight plan requires a non-empty categories list"
        )

    category_names: list[str] = []
    category_buckets: list[tuple[StaticAssetWeight, ...]] = []
    seen_categories: set[str] = set()
    seen_uids: set[str] = set()
    for category_index, category_record in enumerate(categories_value):
        if not isinstance(category_record, Mapping):
            raise ValueError(f"categories[{category_index}] must be a mapping")
        raw_category = category_record.get("category")
        category = normalize_asset_category(raw_category)
        if category in seen_categories:
            raise ValueError(f"Static asset plan repeats category {category!r}")
        seen_categories.add(category)

        assets_value = category_record.get("assets")
        if not isinstance(assets_value, list) or not assets_value:
            raise ValueError(
                f"Static asset plan category {category!r} requires a non-empty assets list"
            )
        bucket: list[StaticAssetWeight] = []
        for asset_index, asset_record in enumerate(assets_value):
            if not isinstance(asset_record, Mapping):
                raise ValueError(
                    f"categories[{category_index}].assets[{asset_index}] must be a mapping"
                )
            uid_value = asset_record.get("uid")
            if not isinstance(uid_value, str) or not uid_value.strip():
                raise ValueError(
                    f"categories[{category_index}].assets[{asset_index}].uid "
                    "must be a non-empty string"
                )
            uid = uid_value.strip()
            if uid in seen_uids:
                raise ValueError(f"Static asset plan repeats uid {uid!r}")
            seen_uids.add(uid)

            asset_category = normalize_asset_category(asset_record.get("category"))
            if asset_category != category:
                raise ValueError(
                    f"Static asset {uid!r} category {asset_category!r} does not "
                    f"match parent category {category!r}"
                )
            raw_weight = asset_record.get("static_weight")
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Static asset {uid!r} static_weight must be numeric"
                ) from exc
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"Static asset {uid!r} static_weight must be finite and positive"
                )
            bucket.append(
                StaticAssetWeight(
                    uid=uid,
                    category=category,
                    static_weight=weight,
                )
            )
        category_names.append(category)
        category_buckets.append(tuple(bucket))

    return StaticAssetSamplingPlan(
        source_path=str(source_path.resolve()),
        categories=tuple(category_names),
        assets_by_category=tuple(category_buckets),
    )


def apply_static_asset_sampling_plan(
    assets: Sequence[Mapping[str, object]],
    plan: StaticAssetSamplingPlan,
) -> list[dict[str, object]]:
    """Filter and reorder a source manifest according to ``plan``."""
    manifest_by_uid: dict[str, Mapping[str, object]] = {}
    for asset in assets:
        uid_value = asset.get("uid")
        if not isinstance(uid_value, str) or not uid_value.strip():
            raise ValueError("Source asset manifest contains an invalid uid")
        uid = uid_value.strip()
        if uid in manifest_by_uid:
            raise ValueError(f"Source asset manifest repeats uid {uid!r}")
        manifest_by_uid[uid] = asset

    selected: list[dict[str, object]] = []
    for planned in plan.assets:
        source = manifest_by_uid.get(planned.uid)
        if source is None:
            raise ValueError(
                f"Static asset {planned.uid!r} is missing from the loaded source manifest"
            )
        source_category = normalize_asset_category(source.get("category"))
        if source_category != planned.category:
            raise ValueError(
                f"Static asset {planned.uid!r} category {planned.category!r} "
                f"does not match source manifest category {source_category!r}"
            )
        record = dict(source)
        record[_WEIGHT_FIELD] = planned.static_weight
        selected.append(record)
    return selected


def _record_weight(asset: Mapping[str, object]) -> float:
    try:
        weight = float(asset.get(_WEIGHT_FIELD, 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Asset {asset.get('uid')!r} has an invalid static weight"
        ) from exc
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError(
            f"Asset {asset.get('uid')!r} static weight must be finite and positive"
        )
    return weight


def _weighted_choice_index(weights: Sequence[float], rng: random.Random) -> int:
    total = float(sum(weights))
    if not math.isfinite(total) or total <= 0:
        raise ValueError(
            "Static asset sampling weights must have a positive finite sum"
        )
    threshold = rng.random() * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += float(weight)
        if threshold < cumulative:
            return index
    return len(weights) - 1


def select_static_asset_window(
    assets: Sequence[Mapping[str, object]],
    *,
    shard_index: int,
    count: int,
    group_size: int,
    rng_seed: int,
) -> list[dict[str, object]]:
    """Build one category-covering, group-diverse weighted candidate window.

    Exactly one candidate per selected category is marked mandatory.  The
    selected instance rotates by ``shard_index`` inside that category.  Any
    remaining candidate slots are sampled by static weight, while keeping
    categories distinct inside every local candidate group.
    """
    shard_index = int(shard_index)
    count = int(count)
    group_size = int(group_size)
    if shard_index < 0:
        raise ValueError("Static asset shard_index must be non-negative")
    if count <= 0 or group_size <= 0 or count % group_size != 0:
        raise ValueError(
            "Static asset window count must be a positive multiple of group_size"
        )

    category_order: list[str] = []
    category_buckets: dict[str, list[Mapping[str, object]]] = {}
    for asset in assets:
        category = normalize_asset_category(asset.get("category"))
        if category not in category_buckets:
            category_order.append(category)
            category_buckets[category] = []
        category_buckets[category].append(asset)
        _record_weight(asset)

    category_count = len(category_order)
    if category_count < group_size:
        raise ValueError(
            f"Static asset plan has {category_count} categories, but "
            f"group_size={group_size} distinct categories are required"
        )
    if category_count > count:
        raise ValueError(
            f"Static asset window has {count} slots and cannot cover all "
            f"{category_count} selected categories in one step"
        )

    mandatory_assets: list[Mapping[str, object]] = []
    for category in category_order:
        bucket = category_buckets[category]
        mandatory_assets.append(bucket[shard_index % len(bucket)])

    group_count = count // group_size
    groups: list[list[tuple[Mapping[str, object], bool]]] = [
        [] for _ in range(group_count)
    ]
    for index, asset in enumerate(mandatory_assets):
        groups[index % group_count].append((asset, True))

    rng = random.Random(int(rng_seed) + 1_000_003 * shard_index)
    for group in groups:
        while len(group) < group_size:
            used_categories = {
                normalize_asset_category(asset.get("category")) for asset, _ in group
            }
            candidates = [
                asset
                for asset in mandatory_assets
                if normalize_asset_category(asset.get("category"))
                not in used_categories
            ]
            candidate_weights = [_record_weight(asset) for asset in candidates]
            chosen = candidates[_weighted_choice_index(candidate_weights, rng)]
            group.append((chosen, False))

    coverage_rounds = math.ceil(category_count / group_count)
    selected: list[dict[str, object]] = []
    for group in groups:
        for asset, mandatory in group:
            record = dict(asset)
            record[_MANDATORY_FIELD] = bool(mandatory)
            record[_COVERAGE_ROUNDS_FIELD] = int(coverage_rounds)
            selected.append(record)
    return selected


def select_static_weighted_target_index(
    *,
    reset_count: int,
    weights: Sequence[float],
    mandatory_indices: Sequence[int],
    coverage_rounds: int,
    rng: random.Random,
) -> int:
    """Select each local mandatory target once, then sample by weight."""
    reset_count = int(reset_count)
    coverage_rounds = int(coverage_rounds)
    if reset_count < 0:
        raise ValueError("Static asset reset_count must be non-negative")
    if coverage_rounds < 0:
        raise ValueError("Static asset coverage_rounds must be non-negative")
    if not weights:
        raise ValueError("Static asset target selection requires at least one weight")
    normalized_weights = [float(weight) for weight in weights]
    if any(not math.isfinite(weight) or weight <= 0 for weight in normalized_weights):
        raise ValueError("Static asset target weights must be finite and positive")
    indices = [int(index) for index in mandatory_indices]
    if any(index < 0 or index >= len(weights) for index in indices):
        raise ValueError("Static asset mandatory index is outside the local pool")
    if len(indices) > coverage_rounds:
        raise ValueError(
            "Static asset local mandatory count exceeds the declared global "
            "coverage rounds"
        )
    if reset_count < len(indices):
        return indices[reset_count]
    return _weighted_choice_index(normalized_weights, rng)
