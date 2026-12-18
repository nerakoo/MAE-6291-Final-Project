# Adapted for standalone V2 evaluation. Package imports are local.
# Copyright 2025 The RLinf Authors.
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

"""Deterministic placement and audit metadata for opt-in SFT collection.

Simulator state returned here is provenance only. It must not enter policy input.
"""

from __future__ import annotations

import math
import os
from typing import Any, MutableMapping, Sequence

COLLECTION_FLAG = "RLINF_COLLECTION_GRID"
POSITION_COUNT = 20
GRID_COLUMNS = 5
GRID_ROWS = 4


def prepare_collection_reset(
    env: Any, seed: int | None, environ: MutableMapping[str, str] | None = None
) -> None:
    """Select a fixed grid cell and reset placement RNGs when collection is enabled."""
    values = os.environ if environ is None else environ
    if values.get(COLLECTION_FLAG) != "1":
        return
    seeds = list(seed) if isinstance(seed, (list, tuple)) else [seed]
    if not seeds or any(
        s is None or isinstance(s, bool) or int(s) < 0 for s in seeds
    ):
        raise ValueError("Collection resets require nonnegative integer layout seeds.")
    seeds = [int(s) for s in seeds]
    # A sequence gives one layout seed per local env, so each env can run a
    # different fixed position in the same batch. Env e then uses exactly the
    # placement RNG and grid cell it would get from a scalar reset with seeds[e].
    env._collection_layout_seeds = seeds if len(seeds) > 1 else None
    env._collection_position_index = seeds[0] % POSITION_COUNT
    env._collection_layout_seed = seeds[0]
    env._asset_rngs = None
    values["TEST_ASSET_RNG_SEED"] = str(seeds[0])


def collection_layout_seed_for(env: Any, env_index: int) -> int:
    seeds = getattr(env, "_collection_layout_seeds", None)
    if seeds:
        return int(seeds[int(env_index)])
    return int(env._collection_layout_seed)


def collection_position_for(env: Any, env_index: int) -> int:
    seeds = getattr(env, "_collection_layout_seeds", None)
    if seeds:
        return int(seeds[int(env_index)]) % POSITION_COUNT
    return int(env._collection_position_index)


def collection_grid_xy(
    bounds: Sequence[float], position_index: int
) -> tuple[float, float]:
    """Return one of 20 cell centers within the native central 40% placement window.

    The existing target-only env-file layout samples this same central window.
    Stratification makes all 20 XY locations distinct without success-based resampling.
    Bounds use the environment's [min_x, min_y, base_z, max_x, max_y, max_z] order.
    """
    if len(bounds) < 5 or not all(math.isfinite(float(v)) for v in bounds):
        raise ValueError(
            "Collection placement bounds must be finite and have >=5 values."
        )
    if not 0 <= position_index < POSITION_COUNT:
        raise ValueError("Collection position index must be in [0, 20).")
    x0, y0, x1, y1 = map(float, (bounds[0], bounds[1], bounds[3], bounds[4]))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Collection table bounds must have positive XY extent.")
    column, row = position_index % GRID_COLUMNS, position_index // GRID_COLUMNS
    u = 0.3 + 0.4 * (column + 0.5) / GRID_COLUMNS
    v = 0.3 + 0.4 * (row + 0.5) / GRID_ROWS
    return x0 + u * (x1 - x0), y0 + v * (y1 - y0)
