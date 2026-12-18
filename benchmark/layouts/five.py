"""Add one irrelevant object to an immutable four-object native reset.

Only reset/layout geometry is read. Policy results never enter this module.
Original slots, assets, XY/yaw, target and reference roles are preserved exactly.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter

import numpy as np

from . import four as native
from .common import (
    ASSET_IDS,
    MIN_GAP_M,
    MIN_VISIBLE_PX,
    NAMES,
    REACH_M,
    instruction,
)

NUM_OBJECTS = 5
PAIR_POSITION_TOL_M = 0.005
PAIR_ORIENTATION_TOL_DEG = 3.0
VERSION = "paired_fifth_distractor_v1"


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _seed(seed: int, variant: int) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{VERSION}/{int(seed)}/{int(variant)}".encode()).digest()[:8], "big"
    )


def _slot_map(info):
    return {int(s["slot"]): s for s in info["slots"]}


def _quat_angle(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm <= 1e-12 or not np.isfinite(norm):
        return math.inf
    return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(a, b))) / norm)))


def _hull(points) -> np.ndarray:
    points = sorted(set(tuple(float(x) for x in p) for p in np.asarray(points)[:, :2]))
    if len(points) < 3:
        raise ValueError("Degenerate physical footprint")

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    low, high = [], []
    for p in points:
        while len(low) >= 2 and cross(low[-2], low[-1], p) <= 0:
            low.pop()
        low.append(p)
    for p in reversed(points):
        while len(high) >= 2 and cross(high[-2], high[-1], p) <= 0:
            high.pop()
        high.append(p)
    return np.asarray(low[:-1] + high[:-1])


def _predicted_box(info, slot, x, y, yaw):
    """Resting bbox at the native planner's predicted table-contact height."""
    box = np.asarray(_slot_map(info)[int(slot)]["local_box"], float)
    center = (box.min(axis=0) + box.max(axis=0)) / 2
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    com = native.predicted_com(info, slot, x, y, yaw)
    return box @ rot.T + com - center @ rot.T


def _inside_table(poly, tb) -> bool:
    return bool(
        np.all(poly[:, 0] >= tb[0])
        and np.all(poly[:, 0] <= tb[3])
        and np.all(poly[:, 1] >= tb[1])
        and np.all(poly[:, 1] <= tb[4])
    )


def _semantic_check(layout, case):
    slots, assets, roles = layout["slots"], layout["assets"], layout["roles"]
    if len(slots) != 5 or len(set(slots)) != 5 or len(assets) != 5:
        raise ValueError("Exactly five distinct native instance slots are required")
    if assets[4] in assets[:4]:
        raise ValueError("The fifth object category must differ from all original four")
    if assets[roles["target"]] != case["target"] or layout["target"] != slots[roles["target"]]:
        raise ValueError("Target instance changed")
    if case["subtype"] in ("a", "c1", "c2", "d") and len(set(assets)) != 5:
        raise ValueError("Named-object tasks require distinct object categories")
    counts = Counter(NAMES[a] for a in assets)
    named = ["target"] if case["subtype"] == "a" else []
    if case["subtype"] in ("c1", "c2", "d"):
        named.append("x")
    if case["subtype"] == "d":
        named.append("y")
    for role in named:
        uid = case[role]
        if assets[roles[role]] != uid or counts[NAMES[uid]] != 1:
            raise ValueError("Language binding is not unique: " + role)


def validate_parent(info, case, parent_reset):
    """Validate pairing and env-slot geometry without reading policy outcomes."""
    parent_case, layout = parent_reset["case"], parent_reset["layout"]
    for key in ("scene", "subtype", "index", "target", "x", "y", "template"):
        if case.get(key) != parent_case.get(key):
            raise ValueError("Paired case field differs: " + key)
    if len(layout["slots"]) != 4 or len(set(layout["slots"])) != 4:
        raise ValueError("Parent must be a four-instance native reset")
    for key in ("assets", "xy", "yaw"):
        if len(layout[key]) != 4:
            raise ValueError("Malformed parent layout: " + key)
    if len(parent_reset["reset_state"]["placed"]) != 4:
        raise ValueError("Parent reset must contain all four settled bodies")
    if [int(row["slot"]) for row in parent_reset["reset_state"]["placed"]] != layout["slots"]:
        raise ValueError("Parent placed order differs from native layout order")
    if "layout_seed" not in layout:
        raise ValueError("Parent reset lacks its physical reset seed")
    parent_info = parent_reset["static_info"]
    for key in ("table_bounds", "base_pos"):
        if not np.allclose(info[key], parent_info[key], atol=1e-5, rtol=0):
            raise ValueError("Current environment does not match parent batch slot: " + key)
    for key in ("K", "R", "pos"):
        if not np.allclose(
            info["external_cam"][key], parent_info["external_cam"][key], atol=1e-5, rtol=0
        ):
            raise ValueError("Paired camera calibration changed: " + key)
    available = _slot_map(info)
    for slot, uid in zip(layout["slots"], layout["assets"]):
        if available[int(slot)]["uid"] != uid:
            raise ValueError("Native asset pool identity changed")
    text = instruction(case["subtype"], case["template"], case["target"], case.get("x"), case.get("y"))
    if case.get("instruction", text) != text or parent_case.get("instruction", text) != text:
        raise ValueError("Paired instruction differs from native template")
    return layout


def extend_layout(
    info: dict,
    case: dict,
    parent_reset: dict,
    seed: int,
    variant: int = 0,
    tries: int = 4096,
    planning_scale: float = native.PLAN_SAFETY,
) -> dict | None:
    """Append a deterministic fifth object; return None on bounded infeasibility.

    The first four commands are immutable. Native 1.3x planning margins are
    retained. We additionally check against observed parent COMs at native 1x
    margins, since a paired parent's accepted margin need not retain 1.3x slack.
    """
    if planning_scale not in (1.0, native.PLAN_SAFETY):
        raise ValueError("Planning scale must be native slack 1.3 or native acceptance 1.0")
    base = validate_parent(info, case, parent_reset)
    rng = random.Random(_seed(seed, variant))
    available = _slot_map(info)
    eligible = sorted(
        s for s, row in available.items() if row["uid"] in ASSET_IDS and row["uid"] not in base["assets"]
    )
    if not eligible:
        raise ValueError("No semantically distinct fifth asset in the native pool")
    tb, cam = info["table_bounds"], info["external_cam"]
    original_prints = [
        native.footprint(available[s]["local_box"], *xy, yaw)
        for s, xy, yaw in zip(base["slots"], base["xy"], base["yaw"])
    ]
    original_gap = min(
        native.polygon_gap(original_prints[i], original_prints[j])
        for i in range(4)
        for j in range(i + 1, 4)
    )
    if original_gap < MIN_GAP_M - 1e-9:
        raise ValueError("Parent original planned geometry violates the native gap")
    observed_prints = [_hull(row["box"]) for row in parent_reset["reset_state"]["placed"]]
    original_predicted = np.stack(
        [
            native.predicted_com(info, s, *xy, yaw)
            for s, xy, yaw in zip(base["slots"], base["xy"], base["yaw"])
        ]
    )
    parent_coms = np.asarray([row["com"] for row in parent_reset["reset_state"]["placed"]], float)
    u0, u1, v0, v1 = native.REGION
    for attempt in range(int(tries)):
        slot = rng.choice(eligible)
        x = tb[0] + rng.uniform(u0, u1) * (tb[3] - tb[0])
        y = tb[1] + rng.uniform(v0, v1) * (tb[4] - tb[1])
        yaw = rng.uniform(0, 2 * math.pi)
        reach = math.hypot(x - info["base_pos"][0], y - info["base_pos"][1])
        if not REACH_M[0] <= reach <= REACH_M[1]:
            continue
        fp = native.footprint(available[slot]["local_box"], x, y, yaw)
        if not _inside_table(fp, tb):
            continue
        planned_gaps = [native.polygon_gap(fp, p) for p in original_prints]
        if min(planned_gaps) < MIN_GAP_M:
            continue
        observed_gaps = [native.polygon_gap(fp, p) for p in observed_prints]
        if min(observed_gaps) < MIN_GAP_M:
            continue
        fifth = native.predicted_com(info, slot, x, y, yaw)
        coms = np.vstack([original_predicted, fifth])
        uv, depth = native.project(cam, coms)
        if not np.all(depth > 0) or not all(
            native.in_image(cam, p, native.IMAGE_BORDER_PX + 10) for p in uv
        ):
            continue
        good, evidence = native.label_ok(case["subtype"], uv, base["roles"], planning_scale)
        if not good:
            continue
        actual_uv, _ = native.project(cam, np.vstack([parent_coms, fifth]))
        good_observed, observed_evidence = native.label_ok(
            case["subtype"], actual_uv, base["roles"], 1.0
        )
        if not good_observed:
            continue
        bbox_uv, bbox_depth = native.project(cam, _predicted_box(info, slot, x, y, yaw))
        if not np.all(bbox_depth > 0) or not all(
            native.in_image(cam, p, native.IMAGE_BORDER_PX) for p in bbox_uv
        ):
            continue
        result = copy.deepcopy(base)
        for key, value in (
            ("slots", slot),
            ("assets", available[slot]["uid"]),
            ("xy", [float(x), float(y)]),
            ("yaw", float(yaw)),
        ):
            result[key].append(value)
        result.setdefault("rest_pose", {}).setdefault("rest_quat_wxyz", []).append(
            available[slot].get("rest_quat_wxyz")
        )
        result.update(
            num_objects=5,
            paired_layout=True,
            layout_mode="paired_append",
            planning_scale=float(planning_scale),
            extension_seed=int(seed),
            fifth_layout_variant=int(variant),
            layout_variant=int(variant),
            extension_tries=attempt + 1,
            predicted_uv=uv.tolist(),
            predicted_evidence=evidence,
        )
        result["pairing"] = dict(
            version=VERSION,
            paired_layout=True,
            planning_scale=float(planning_scale),
            parent_layout_sha256=digest(base),
            parent_layout_seed=int(base["layout_seed"]),
            parent_layout_variant=int(base.get("layout_variant", 0)),
            unchanged_prefix_fields=["slots", "assets", "xy", "yaw", "roles", "target"],
            prefix_pose_rule="exact_original_four_native_input_commands",
            fifth_slot=slot,
            fifth_asset=available[slot]["uid"],
            extension_seed=int(seed),
            fifth_layout_variant=int(variant),
            variant_seed=_seed(seed, variant),
            planned_gap_m=planned_gaps,
            gap_to_parent_settled_bbox_m=observed_gaps,
            fifth_reach_m=reach,
            fifth_bbox_uv=bbox_uv.tolist(),
            parent_observed_com_label=observed_evidence,
            pair_position_tolerance_m=PAIR_POSITION_TOL_M,
            pair_orientation_tolerance_degrees=PAIR_ORIENTATION_TOL_DEG,
        )
        _semantic_check(result, case)
        return result
    return None


def verify_settled(
    layout: dict, case: dict, parent_reset: dict, row: dict, info: dict
) -> tuple[bool, dict]:
    """Validate five objects before actions, including unchanged-parent tolerances."""
    base = validate_parent(info, case, parent_reset)
    _semantic_check(layout, case)
    paired = layout.get("paired_layout", True)
    mode = layout.get("layout_mode", "paired_append")
    if not isinstance(paired, bool) or mode != ("paired_append" if paired else "unpaired_relayout"):
        raise ValueError("Explicit layout pairing mode is malformed")
    for key in ("slots", "assets", "xy", "yaw") if paired else ("slots", "assets"):
        if layout[key][:4] != base[key]:
            raise ValueError("Original four input poses/instances were changed: " + key)
    if layout["roles"] != base["roles"] or layout["target"] != base["target"]:
        raise ValueError("Original target or reference roles changed")
    placed = row["placed"]
    if len(placed) != 5 or [int(p["slot"]) for p in placed] != layout["slots"]:
        raise ValueError("Child did not return all five placed instances in order")
    visible = row.get("ann", {}).get("external_object_pixels")
    coms = np.asarray([p["com"] for p in placed], float)
    cam = row.get("cams", {}).get("external", info["external_cam"])
    _, ev = native.verify_layout(layout, case["subtype"], coms, visible, cam)
    reasons = list(ev["reasons"])
    if visible is None or len(visible) != 5:
        reasons.append("five_object_visibility_missing")
    elif min(visible) < MIN_VISIBLE_PX and "object_hidden" not in reasons:
        reasons.append("object_hidden")
    if not np.isfinite(coms).all():
        reasons.append("nonfinite_settled_com")
    table_top = info["table_bounds"][2] - 0.03
    if min(float(p["com"][2]) for p in placed) < table_top - 0.02:
        reasons.append("object_off_table")
    positions, angles, com_delta = [], [], []
    for current, parent in zip(placed[:4], parent_reset["reset_state"]["placed"]):
        positions.append(float(np.linalg.norm(np.asarray(current["pos"]) - parent["pos"])))
        angles.append(_quat_angle(current["quat_wxyz"], parent["quat_wxyz"]))
        com_delta.append(float(np.linalg.norm(np.asarray(current["com"]) - parent["com"])))
    pair_ok = max(positions) <= PAIR_POSITION_TOL_M and max(angles) <= PAIR_ORIENTATION_TOL_DEG
    if paired and not pair_ok:
        reasons.append("paired_original_pose_changed")
    available = _slot_map(info)
    planned_prints = [
        native.footprint(available[s]["local_box"], *xy, yaw)
        for s, xy, yaw in zip(layout["slots"], layout["xy"], layout["yaw"])
    ]
    planned_gaps = [
        native.polygon_gap(planned_prints[i], planned_prints[j])
        for i in range(5)
        for j in range(i + 1, 5)
    ]
    if min(planned_gaps) < MIN_GAP_M - 1e-9:
        reasons.append("planned_five_object_gap")
    planned_reach = [
        math.hypot(xy[0] - info["base_pos"][0], xy[1] - info["base_pos"][1]) for xy in layout["xy"]
    ]
    if any(not REACH_M[0] <= value <= REACH_M[1] for value in planned_reach):
        reasons.append("planned_object_out_of_reach")
    prints = [_hull(p["box"]) for p in placed]
    fifth_gaps = [native.polygon_gap(prints[4], prints[i]) for i in range(4)]
    if min(fifth_gaps) < MIN_GAP_M:
        reasons.append("fifth_physical_gap")
    fifth_pos = placed[4]["pos"]
    reach = math.hypot(fifth_pos[0] - info["base_pos"][0], fifth_pos[1] - info["base_pos"][1])
    if not REACH_M[0] <= reach <= REACH_M[1]:
        reasons.append("fifth_out_of_reach")
    if not _inside_table(prints[4], info["table_bounds"]):
        reasons.append("fifth_bbox_outside_table")
    bbox_uv, bbox_depth = native.project(cam, placed[4]["box"])
    if not np.all(bbox_depth > 0) or not all(
        native.in_image(cam, p, native.IMAGE_BORDER_PX) for p in bbox_uv
    ):
        reasons.append("fifth_bbox_outside_image")
    original_realized_gaps = [
        {"i": i, "j": j, "gap_m": native.polygon_gap(prints[i], prints[j])}
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    ev.update(
        reasons=sorted(set(reasons)),
        num_objects=5,
        paired_layout=paired,
        layout_mode=mode,
        planned_pair_gaps_m=planned_gaps,
        planned_object_reach_m=planned_reach,
        planning_scale=layout.get("planning_scale", native.PLAN_SAFETY),
        semantic_bindings_unique=True,
        fifth_gap_m=fifth_gaps,
        fifth_reach_m=reach,
        fifth_bbox_uv=bbox_uv.tolist(),
        original_realized_pair_gaps=original_realized_gaps,
        original_gap_policy="reported_only_as_in_native_four_object_baseline",
        pairing=dict(
            position_error_m=positions,
            orientation_error_degrees=angles,
            com_error_m=com_delta,
            max_position_error_m=max(positions),
            max_orientation_error_degrees=max(angles),
            within_tolerance=pair_ok,
            tolerance_enforced=paired,
            position_tolerance_m=PAIR_POSITION_TOL_M,
            orientation_tolerance_degrees=PAIR_ORIENTATION_TOL_DEG,
            parent_layout_sha256=digest(base),
        ),
    )
    return not reasons, ev
