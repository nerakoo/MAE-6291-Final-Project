"""Count-generic validation for fresh layouts, independent of earlier episodes.

Frozen helper imports supply pure bbox/projection geometry only. No prior layout,
asset combination, pose, physical seed or policy outcome enters these checks.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import four as native
from .common import ASSET_IDS, MIN_GAP_M, MIN_VISIBLE_PX, NAMES, REACH_M, instruction
from .five import _hull, _inside_table, _predicted_box, _slot_map

VERSION = "fresh_count_generic_geometry_v1"


def semantic_check(layout, case, num_objects):
    if not isinstance(num_objects, int) or num_objects < 4:
        raise ValueError("Object count must be an integer >=4")
    if layout.get("num_objects") != num_objects or layout.get("generation_mode") != "fresh_seeded":
        raise ValueError("Fresh layout generation identity mismatch")
    if any(k in layout for k in ("parent_reset", "parent_layout_sha256", "paired_layout", "pairing")):
        raise ValueError("Fresh layout cannot carry parent/paired provenance")
    for key in ("slots", "assets", "xy", "yaw"):
        if len(layout[key]) != num_objects:
            raise ValueError("Wrong object count: " + key)
    slots, assets, roles = layout["slots"], layout["assets"], layout["roles"]
    if len(set(slots)) != num_objects:
        raise ValueError("Native instance slots must be unique")
    if any(uid not in ASSET_IDS for uid in assets) or max(Counter(assets).values()) > 2:
        raise ValueError("Native pool permits only two instances per registered asset")
    if (
        not np.isfinite(np.asarray(layout["xy"], float)).all()
        or not np.isfinite(np.asarray(layout["yaw"], float)).all()
    ):
        raise ValueError("Nonfinite fresh object poses")
    if np.asarray(layout["xy"]).shape != (num_objects, 2):
        raise ValueError("Malformed XY array")
    subtype = case["subtype"]
    if subtype not in ("a", "b0", "b1", "c1", "c2", "d"):
        raise ValueError("Unregistered native task")
    expected_roles = (
        {"target"}
        | ({"x"} if subtype in ("c1", "c2", "d") else set())
        | ({"y"} if subtype == "d" else set())
    )
    if set(roles) != expected_roles or any(
        not isinstance(i, int) or not 0 <= i < num_objects for i in roles.values()
    ):
        raise ValueError("Native role indices are malformed")
    if len(set(roles.values())) != len(roles):
        raise ValueError("Target/reference roles require different instances")
    if assets[roles["target"]] != case["target"] or layout["target"] != slots[roles["target"]]:
        raise ValueError("Target UID/slot differs from case")
    if subtype in ("a", "c1", "c2", "d") and len(set(assets)) != num_objects:
        raise ValueError("Named-object tasks require distinct categories")
    named = ["target"] if subtype == "a" else []
    if subtype in ("c1", "c2", "d"):
        named.append("x")
    if subtype == "d":
        named.append("y")
    counts = Counter(NAMES[a] for a in assets)
    for role in named:
        if assets[roles[role]] != case[role] or counts[NAMES[case[role]]] != 1:
            raise ValueError("Ambiguous named object: " + role)
    text = instruction(subtype, case["template"], case["target"], case.get("x"), case.get("y"))
    if case.get("instruction", text) != text:
        raise ValueError("Instruction differs from registered native template")
    if int(layout["layout_seed"]) != int(case["eval_layout_seed"]):
        raise ValueError("Fresh layout must use its case physical seed")


def planned_checks(info, case, layout, num_objects):
    semantic_check(layout, case, num_objects)
    available = _slot_map(info)
    for slot, uid in zip(layout["slots"], layout["assets"]):
        if available[int(slot)]["uid"] != uid:
            raise ValueError("Physical slot does not match declared asset")
    footprints = [
        native.footprint(available[s]["local_box"], *xy, yaw)
        for s, xy, yaw in zip(layout["slots"], layout["xy"], layout["yaw"])
    ]
    gaps = [
        native.polygon_gap(footprints[i], footprints[j])
        for i in range(num_objects)
        for j in range(i + 1, num_objects)
    ]
    if min(gaps) < MIN_GAP_M - 1e-9:
        raise ValueError("Fresh layout violates native planned footprint gap")
    reach = [math.hypot(xy[0] - info["base_pos"][0], xy[1] - info["base_pos"][1]) for xy in layout["xy"]]
    if any(not REACH_M[0] <= r <= REACH_M[1] for r in reach):
        raise ValueError("Fresh layout violates native reach range")
    tb = info["table_bounds"]
    forward = np.asarray(
        [(tb[0] + tb[3]) / 2 - info["base_pos"][0], (tb[1] + tb[4]) / 2 - info["base_pos"][1]]
    )
    forward = forward / np.linalg.norm(forward)
    left = np.asarray([-forward[1], forward[0]])
    target_lateral = float(
        (np.asarray(layout["xy"][layout["roles"]["target"]]) - np.asarray(info["base_pos"])[:2]) @ left
    )
    if target_lateral > native.TARGET_MAX_LEFT_M:
        raise ValueError("Fresh target violates native lateral reach bound")
    for i in range(num_objects):
        if not _inside_table(footprints[i], info["table_bounds"]):
            raise ValueError("Fresh planned bbox outside table")
        box = _predicted_box(info, layout["slots"][i], *layout["xy"][i], layout["yaw"][i])
        uv, depth = native.project(info["external_cam"], box)
        if not np.all(depth > 0) or not all(
            native.in_image(info["external_cam"], p, native.IMAGE_BORDER_PX) for p in uv
        ):
            raise ValueError("Fresh planned bbox outside image")
    coms = np.stack(
        [
            native.predicted_com(info, s, *xy, yaw)
            for s, xy, yaw in zip(layout["slots"], layout["xy"], layout["yaw"])
        ]
    )
    uv, depth = native.project(info["external_cam"], coms)
    if not np.all(depth > 0) or not all(
        native.in_image(info["external_cam"], p, native.IMAGE_BORDER_PX + 10) for p in uv
    ):
        raise ValueError("Fresh COM outside native planned image margin")
    scale = float(layout.get("planning_scale", 1.0))
    if scale not in (1.0, native.PLAN_SAFETY):
        raise ValueError("Unregistered planning scale")
    ok, evidence = native.label_ok(case["subtype"], uv, layout["roles"], scale)
    if not ok:
        raise ValueError("All-object answer violates planning margin")
    native_ok, native_evidence = native.label_ok(case["subtype"], uv, layout["roles"], 1.0)
    if not native_ok:
        raise ValueError("All-object answer violates native acceptance")
    return dict(
        passed=True,
        num_objects=num_objects,
        generation_mode="fresh_seeded",
        minimum_planned_gap_m=min(gaps),
        planned_pair_gaps_m=gaps,
        planned_reach_m=reach,
        planned_target_lateral_m=target_lateral,
        predicted_com_uv=uv.tolist(),
        planning_scale=scale,
        planning_label=evidence,
        native_label=native_evidence,
        post_settle_validation_required=True,
        prior_layouts_used=False,
        policy_outcomes_consulted=False,
    )


def verify_settled(layout, case, row, info, num_objects):
    checks = planned_checks(info, case, layout, num_objects)
    placed = row["placed"]
    if len(placed) != num_objects or [int(p["slot"]) for p in placed] != layout["slots"]:
        raise ValueError("Child did not return all fresh object slots in order")
    visible = row.get("ann", {}).get("external_object_pixels")
    coms = np.asarray([p["com"] for p in placed], float)
    cam = row.get("cams", {}).get("external", info["external_cam"])
    _, evidence = native.verify_layout(layout, case["subtype"], coms, visible, cam)
    reasons = list(evidence["reasons"])
    if visible is None or len(visible) != num_objects:
        reasons.append("object_count_visibility_missing")
    elif min(visible) < MIN_VISIBLE_PX:
        reasons.append("object_hidden")
    if not np.isfinite(coms).all():
        reasons.append("nonfinite_settled_com")
    table_top = info["table_bounds"][2] - 0.03
    if min(float(p["com"][2]) for p in placed) < table_top - 0.02:
        reasons.append("object_off_table")
    prints = [_hull(p["box"]) for p in placed]
    gaps = [
        native.polygon_gap(prints[i], prints[j])
        for i in range(num_objects)
        for j in range(i + 1, num_objects)
    ]
    # Keep native planned-gap acceptance unchanged. Settled pair gaps are
    # diagnostics only; imposing the planned threshold again would change the task.
    reach = [
        math.hypot(p["pos"][0] - info["base_pos"][0], p["pos"][1] - info["base_pos"][1]) for p in placed
    ]
    if any(not REACH_M[0] <= r <= REACH_M[1] for r in reach):
        reasons.append("settled_out_of_reach")
    bbox_uv = []
    for i, p in enumerate(placed):
        if not _inside_table(prints[i], info["table_bounds"]):
            reasons.append("settled_bbox_outside_table")
        uv, depth = native.project(cam, p["box"])
        bbox_uv.append(uv.tolist())
        if not np.all(depth > 0) or not all(native.in_image(cam, x, native.IMAGE_BORDER_PX) for x in uv):
            reasons.append("settled_bbox_outside_image")
    evidence.update(
        reasons=sorted(set(reasons)),
        num_objects=num_objects,
        generation_mode="fresh_seeded",
        planned_pair_gaps_m=checks["planned_pair_gaps_m"],
        planned_object_reach_m=checks["planned_reach_m"],
        settled_pair_gaps_m=gaps,
        settled_gap_policy="diagnostic_only_native_planned_gap_acceptance",
        settled_reach_m=reach,
        settled_bbox_uv=bbox_uv,
        planning_scale=layout.get("planning_scale", 1.0),
        semantic_bindings_unique=True,
        geometry_acceptance="native_labels_and_thresholds_all_fresh_objects",
        prior_layouts_used=False,
    )
    return not reasons, evidence
