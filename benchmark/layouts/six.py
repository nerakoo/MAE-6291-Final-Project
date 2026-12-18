"""Fresh deterministic six-object layouts, independent of all prior episodes.

All six identities and poses are sampled from new case/variant seeds. Only task
target/reference categories and fixed environment geometry constrain sampling.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from . import four as native
from .common import ASSET_IDS, MARGINS, MIN_GAP_M, REACH_M

VERSION = "fresh_six_constructive_v1"
NUM_OBJECTS = 6


def _seed(seed, variant):
    return int.from_bytes(
        hashlib.sha256(f"{VERSION}/{int(seed)}/{int(variant)}".encode()).digest()[:8], "big"
    )


def _pool(info, slot, rng, is_target=False, count=1024):
    """Generate independently valid physical poses; vectorize cheap geometry."""
    entry = info["slots"][slot]
    box = np.asarray(entry["local_box"], float)
    lo, hi = box.min(axis=0), box.max(axis=0)
    center = (lo + hi) / 2
    tb, cam = info["table_bounds"], info["external_cam"]
    u0, u1, v0, v1 = native.REGION
    # Surplus candidates keep the candidate pool broad after image/reach filters.
    size = count * 3
    xy = np.column_stack(
        (
            rng.uniform(tb[0] + u0 * (tb[3] - tb[0]), tb[0] + u1 * (tb[3] - tb[0]), size),
            rng.uniform(tb[1] + v0 * (tb[4] - tb[1]), tb[1] + v1 * (tb[4] - tb[1]), size),
        )
    )
    yaw = rng.uniform(0, 2 * math.pi, size)
    co, si = np.cos(yaw), np.sin(yaw)
    offset = np.column_stack((co * center[0] - si * center[1], si * center[0] + co * center[1]))
    com_xy = xy + offset
    com = np.column_stack((com_xy, np.full(size, tb[2] - 0.03 + center[2] - lo[2])))
    uv, depth = native.project(cam, com)
    reach = np.linalg.norm(xy - np.asarray(info["base_pos"])[:2], axis=1)
    mask = (reach >= REACH_M[0]) & (reach <= REACH_M[1]) & (depth > 0)
    umin, vmin, umax, vmax = native.image_content_box(cam)
    border = native.IMAGE_BORDER_PX + 10
    mask &= (
        (uv[:, 0] >= umin + border)
        & (uv[:, 0] <= umax - border)
        & (uv[:, 1] >= vmin + border)
        & (uv[:, 1] <= vmax - border)
    )
    corners = np.asarray([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    fp = np.stack(
        (
            corners[None, :, 0] * co[:, None] - corners[None, :, 1] * si[:, None] + xy[:, None, 0],
            corners[None, :, 0] * si[:, None] + corners[None, :, 1] * co[:, None] + xy[:, None, 1],
        ),
        axis=-1,
    )
    mask &= (fp[:, :, 0].min(axis=1) >= tb[0]) & (fp[:, :, 0].max(axis=1) <= tb[3])
    mask &= (fp[:, :, 1].min(axis=1) >= tb[1]) & (fp[:, :, 1].max(axis=1) <= tb[4])
    # Keep every body's projected bounding box inside the actual RGB content.
    # Visibility is separately checked after physics with native segmentation.
    local = box[None, :, :]
    world = np.stack(
        (
            local[:, :, 0] * co[:, None] - local[:, :, 1] * si[:, None] + xy[:, None, 0],
            local[:, :, 0] * si[:, None] + local[:, :, 1] * co[:, None] + xy[:, None, 1],
            np.broadcast_to(local[:, :, 2] + tb[2] - 0.03 - lo[2], (size, len(box))),
        ),
        axis=-1,
    )
    bbox_uv, bbox_depth = native.project(cam, world.reshape(-1, 3))
    bbox_uv = bbox_uv.reshape(size, len(box), 2)
    bbox_depth = bbox_depth.reshape(size, len(box))
    b = native.IMAGE_BORDER_PX
    mask &= (
        (bbox_depth > 0).all(axis=1)
        & (bbox_uv[:, :, 0] >= umin + b).all(axis=1)
        & (bbox_uv[:, :, 0] <= umax - b).all(axis=1)
    )
    mask &= (bbox_uv[:, :, 1] >= vmin + b).all(axis=1) & (bbox_uv[:, :, 1] <= vmax - b).all(axis=1)
    if is_target:
        forward = np.asarray(
            [(tb[0] + tb[3]) / 2 - info["base_pos"][0], (tb[1] + tb[4]) / 2 - info["base_pos"][1]]
        )
        forward /= np.linalg.norm(forward)
        left = np.asarray([-forward[1], forward[0]])
        mask &= (xy - np.asarray(info["base_pos"])[:2]) @ left <= native.TARGET_MAX_LEFT_M
    keep = np.flatnonzero(mask)[:count]
    return {
        "xy": xy[keep],
        "yaw": yaw[keep],
        "com": com[keep],
        "uv": uv[keep],
        "fp": fp[keep],
        "center": com_xy[keep],
        "inradius": float(min(hi[:2] - lo[:2]) / 2),
        "radius": float(np.linalg.norm((hi[:2] - lo[:2]) / 2)),
    }


def _allowed(pool, index, chosen, pools, subtype, roles, scale):
    uv = pool["uv"]
    mask = np.ones(len(uv), bool)
    target = roles["target"]
    m = MARGINS
    # A body cannot have the required physical gap if its inscribed circle does not.
    for j, k in chosen.items():
        other = pools[j]
        mask &= (
            np.linalg.norm(pool["center"] - other["center"][k], axis=1)
            >= pool["inradius"] + other["inradius"] + MIN_GAP_M
        )
    if subtype in ("b0", "b1") and target in chosen and index != target:
        u = pools[target]["uv"][chosen[target], 0]
        mask &= (
            uv[:, 0] >= u + m["side_px"] * scale
            if subtype == "b0"
            else uv[:, 0] <= u - m["side_px"] * scale
        )
    if (
        subtype in ("c1", "c2")
        and roles["x"] in chosen
        and target in chosen
        and index not in (roles["x"], target)
    ):
        ref = pools[roles["x"]]["uv"][chosen[roles["x"]]]
        distance = np.linalg.norm(pools[target]["uv"][chosen[target]] - ref)
        other = np.linalg.norm(uv - ref, axis=1)
        if subtype == "c1":
            mask &= (other >= distance + m["dist_px"] * scale) & (
                other >= distance / (1 - m["dist_frac"] * scale)
            )
        else:
            mask &= (other <= distance - m["dist_px"] * scale) & (
                other <= distance * (1 - m["dist_frac"] * scale)
            )
    if subtype == "d" and roles["x"] in chosen and roles["y"] in chosen:
        x = pools[roles["x"]]["uv"][chosen[roles["x"]]]
        y = pools[roles["y"]]["uv"][chosen[roles["y"]]]
        ab = y - x
        norm2 = float(ab @ ab)
        t = (uv - x) @ ab / max(norm2, 1e-9)
        perp = np.abs(ab[0] * (uv[:, 1] - x[1]) - ab[1] * (uv[:, 0] - x[0])) / max(norm2, 1e-9)
        if index == target:
            half = 0.5 * (m["between_hi"] - m["between_lo"]) / scale
            mask &= (t >= 0.5 - half) & (t <= 0.5 + half) & (perp <= m["between_perp"] / scale)
        elif index not in (roles["x"], roles["y"]):
            mask &= ((t < m["between_lo"] - 0.2 * scale) | (t > m["between_hi"] + 0.2 * scale)) & (
                perp >= m["between_perp"] + 0.15 * scale
            )
    if subtype == "d" and index == roles["y"] and roles["x"] in chosen:
        ref = pools[roles["x"]]["uv"][chosen[roles["x"]]]
        mask &= np.linalg.norm(uv - ref, axis=1) >= m["between_min_xy_px"] * scale
    return np.flatnonzero(mask)


def _gap_ok(index, k, chosen, pools):
    pool = pools[index]
    for j, q in chosen.items():
        other = pools[j]
        distance = float(np.linalg.norm(pool["center"][k] - other["center"][q]))
        if distance >= pool["radius"] + other["radius"] + MIN_GAP_M:
            continue
        if native.polygon_gap(pool["fp"][k], other["fp"][q]) < MIN_GAP_M:
            return False
    return True


def choose_objects(info, case, rng):
    """Native category semantics, extended to six visible physical instances."""
    subtype = case["subtype"]
    assets = [case["target"]]
    roles = {"target": 0}
    if subtype in ("c1", "c2", "d"):
        roles["x"] = len(assets)
        assets.append(case["x"])
    if subtype == "d":
        roles["y"] = len(assets)
        assets.append(case["y"])
    if subtype in ("b0", "b1"):
        while len(assets) < NUM_OBJECTS:
            uid = ASSET_IDS[int(rng.integers(len(ASSET_IDS)))]
            if assets.count(uid) < 2:
                assets.append(uid)
    else:
        candidates = [uid for uid in ASSET_IDS if uid not in assets]
        assets.extend(
            str(uid) for uid in rng.choice(candidates, size=NUM_OBJECTS - len(assets), replace=False)
        )
    copies = {}
    slots = []
    for uid in assets:
        copy_index = copies.get(uid, 0)
        copies[uid] = copy_index + 1
        slots.append(native.slot_for(info, uid, copy_index))
    return assets, slots, roles


def plan_layout(info, case, seed, variant=0, tries=4096, planning_scale=1.0):
    """Sample fresh identities and use bounded role-aware geometric backtracking."""
    if planning_scale not in (1.0, 1.3):
        raise ValueError("Unregistered planning margin")
    rng = np.random.default_rng(_seed(seed, variant))
    assets, slots, roles = choose_objects(info, case, rng)
    target = roles["target"]
    subtype = case["subtype"]
    pools = [_pool(info, slot, rng, index == target) for index, slot in enumerate(slots)]
    if any(not len(pool["uv"]) for pool in pools):
        return None
    if subtype == "d":
        order = [roles["x"], roles["y"], target] + [
            i for i in range(NUM_OBJECTS) if i not in (roles["x"], roles["y"], target)
        ]
    elif subtype in ("c1", "c2"):
        order = [roles["x"], target] + [i for i in range(NUM_OBJECTS) if i not in (roles["x"], target)]
    else:
        order = [target] + [i for i in range(NUM_OBJECTS) if i != target]
    budget = [int(tries)]
    used = [0]

    def search(depth, chosen):
        if depth == NUM_OBJECTS:
            uv = np.stack([pools[i]["uv"][chosen[i]] for i in range(NUM_OBJECTS)])
            return dict(chosen) if native.label_ok(subtype, uv, roles, planning_scale)[0] else None
        if budget[0] <= 0:
            return None
        index = order[depth]
        candidates = _allowed(pools[index], index, chosen, pools, subtype, roles, planning_scale)
        # Every valid between target is sampled randomly. There is no preference
        # for exact midpoint, nor a fixed reference orientation/relative pose.
        candidates = rng.permutation(candidates)
        width = 48 if depth < 3 else 48
        for value in candidates[:width]:
            if budget[0] <= 0:
                break
            budget[0] -= 1
            used[0] += 1
            k = int(value)
            if not _gap_ok(index, k, chosen, pools):
                continue
            chosen[index] = k
            if any(
                not len(_allowed(pools[j], j, chosen, pools, subtype, roles, planning_scale))
                for j in order[depth + 1 :]
            ):
                del chosen[index]
                continue
            found = search(depth + 1, chosen)
            if found is not None:
                return found
            del chosen[index]
        return None

    found = search(0, {})
    if found is None:
        return None
    xy = [pools[i]["xy"][found[i]].tolist() for i in range(NUM_OBJECTS)]
    yaw = [float(pools[i]["yaw"][found[i]]) for i in range(NUM_OBJECTS)]
    uv = np.stack([pools[i]["uv"][found[i]] for i in range(NUM_OBJECTS)])
    good, evidence = native.label_ok(subtype, uv, roles, planning_scale)
    assert good
    return {
        "slots": slots,
        "assets": assets,
        "roles": roles,
        "xy": xy,
        "yaw": yaw,
        "target": slots[target],
        "num_objects": NUM_OBJECTS,
        "generation_mode": "fresh_seeded",
        "layout_seed": int(seed),
        "layout_variant": int(variant),
        "plan_seed": _seed(seed, variant),
        "plan_tries": used[0],
        "planning_scale": float(planning_scale),
        "predicted_uv": uv.tolist(),
        "predicted_evidence": evidence,
        "candidate_budget": int(tries),
        "planner_version": VERSION,
        "policy_outcomes_consulted": False,
        "identity_sampling": "new seed; named tasks six distinct categories; absolute-side tasks at most two copies per category",
        "rest_pose": {
            "rule": "lying_flat_smallest_dimension_vertical",
            "rest_quat_wxyz": [info["slots"][slot].get("rest_quat_wxyz") for slot in slots],
        },
    }
