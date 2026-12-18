"""SFT v2 layout planning and label verification (pure geometry, unit-testable).

Every spatial label is defined in the 224x224 external policy image by the
projected center of mass (COM) of each object. Planning predicts the projection
from the commanded pose; verification recomputes the label from the settled COMs
and only accepts layouts whose answer is unique with the agreed margins.
"""

from __future__ import annotations

import math
import random

import numpy as np

from .common import ASSET_IDS, COPIES, MARGINS, MIN_GAP_M, MIN_VISIBLE_PX, REACH_M

PLAN_SAFETY = 1.3  # planned margins must exceed the accepted margins by this factor
IMAGE_BORDER_PX = 6.0
REGION = (0.03, 0.97, 0.08, 0.92)
TARGET_MAX_LEFT_M = 0.22  # target's offset to the robot's left (base frame), see unsafe-motion analysis  # (u_lo, u_hi, v_lo, v_hi) fraction of placement bounds


# ------------------------------------------------------------------ geometry
def project(cam: dict, points_w) -> tuple[np.ndarray, np.ndarray]:
    """Same projection as the child (v2_support._project)."""
    k = np.asarray(cam["K"])
    r = np.asarray(cam["R"])
    p = np.asarray(cam["pos"])
    local = (np.atleast_2d(np.asarray(points_w, dtype=float)) - p) @ r
    z = local[:, 2]
    safe = np.where(z > 1e-6, z, np.nan)
    x = k[0, 0] * local[:, 0] / safe + k[0, 2]
    y = k[1, 1] * local[:, 1] / safe + k[1, 2]
    h, w = cam["height"], cam["width"]
    ratio = max(w / 224, h / 224)
    rh, rw = int(h / ratio), int(w / ratio)
    ph, pw = max(0, int((224 - rh) / 2)), max(0, int((224 - rw) / 2))
    u = x * rw / w + pw - 0.5
    v = y * rh / h + ph - 0.5
    return np.stack([u, v], axis=1), z


def image_content_box(cam: dict) -> tuple[float, float, float, float]:
    h, w = cam["height"], cam["width"]
    ratio = max(w / 224, h / 224)
    rh, rw = int(h / ratio), int(w / ratio)
    ph, pw = max(0, int((224 - rh) / 2)), max(0, int((224 - rw) / 2))
    return pw - 0.5, ph - 0.5, pw + rw - 0.5, ph + rh - 0.5


def in_image(cam: dict, uv, border: float = 0.0) -> bool:
    u0, v0, u1, v1 = image_content_box(cam)
    u, v = float(uv[0]), float(uv[1])
    return (
        math.isfinite(u)
        and math.isfinite(v)
        and u0 + border <= u <= u1 - border
        and v0 + border <= v <= v1 - border
    )


def footprint(local_box, x: float, y: float, yaw: float) -> np.ndarray:
    """Rotated XY rectangle (4x2) of the scaled local box at (x, y, yaw)."""
    box = np.asarray(local_box)
    lo, hi = box[:, :2].min(axis=0), box[:, :2].max(axis=0)
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    c, s = math.cos(yaw), math.sin(yaw)
    return corners @ np.array([[c, s], [-s, c]]) + [x, y]


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) or 1.0), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def _overlap(p, q) -> bool:
    for poly in (p, q):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa, qa = p @ axis, q @ axis
            if pa.max() < qa.min() or qa.max() < pa.min():
                return False
    return True


def polygon_gap(p: np.ndarray, q: np.ndarray) -> float:
    """Minimum distance between two convex polygons (0 if they overlap)."""
    if _overlap(p, q):
        return 0.0
    best = math.inf
    for poly, other in ((p, q), (q, p)):
        for point in poly:
            for i in range(len(other)):
                best = min(best, _seg_dist(point, other[i], other[(i + 1) % len(other)]))
    return best


# --------------------------------------------------------------------- labels
def side_label(uv: np.ndarray, side: str) -> tuple[int, float]:
    """Index of the leftmost/rightmost object and its lead (px) over the next one."""
    u = uv[:, 0] if side == "left" else -uv[:, 0]
    order = np.argsort(u)
    return int(order[0]), float(u[order[1]] - u[order[0]])


def distance_label(uv: np.ndarray, ref: int, mode: str) -> tuple[int, dict]:
    others = [i for i in range(len(uv)) if i != ref]
    d = {i: float(np.linalg.norm(uv[i] - uv[ref])) for i in others}
    ranked = sorted(others, key=lambda i: d[i], reverse=(mode == "far"))
    best, second = ranked[0], ranked[1]
    if mode == "near":
        lead_px = d[second] - d[best]
        frac = lead_px / max(d[second], 1e-6)  # best is at least frac closer than second
    else:
        lead_px = d[best] - d[second]
        frac = lead_px / max(d[best], 1e-6)  # second is at least frac closer than best
    return best, {"distances_px": {str(i): d[i] for i in others}, "lead_px": lead_px, "lead_frac": frac}


def between_params(uv: np.ndarray, x: int, y: int, i: int) -> tuple[float, float]:
    """(t along X->Y, perpendicular offset / |XY|) of object i."""
    a, b = uv[x], uv[y]
    ab = b - a
    length2 = float(np.dot(ab, ab)) or 1e-6
    t = float(np.dot(uv[i] - a, ab) / length2)
    perp = abs(float(ab[0] * (uv[i] - a)[1] - ab[1] * (uv[i] - a)[0])) / length2
    return t, perp


def label_ok(subtype: str, uv: np.ndarray, roles: dict, scale: float = 1.0) -> tuple[bool, dict]:
    """Check that roles["target"] is the unique answer with margins (x scale)."""
    m = MARGINS
    target = roles["target"]
    if subtype == "a":
        return True, {"rule": "category"}
    if subtype in ("b0", "b1"):
        best, lead = side_label(uv, "left" if subtype == "b0" else "right")
        ok = best == target and lead >= m["side_px"] * scale
        return ok, {
            "rule": "leftmost" if subtype == "b0" else "rightmost",
            "answer": best,
            "lead_px": lead,
        }
    if subtype in ("c1", "c2"):
        best, ev = distance_label(uv, roles["x"], "near" if subtype == "c1" else "far")
        ok = (
            best == target
            and ev["lead_px"] >= m["dist_px"] * scale
            and ev["lead_frac"] >= m["dist_frac"] * scale
        )
        return ok, {"rule": "nearest" if subtype == "c1" else "farthest", "answer": best, **ev}
    if subtype == "d":
        x, y = roles["x"], roles["y"]
        xy_px = float(np.linalg.norm(uv[y] - uv[x]))
        params = {i: between_params(uv, x, y, i) for i in range(len(uv)) if i not in (x, y)}
        lo, hi = m["between_lo"], m["between_hi"]
        mid = 0.5 * (lo + hi)
        # Planned layouts need slack inside the accepted window.
        half = 0.5 * (hi - lo) / scale
        t, perp = params[target]
        target_ok = mid - half <= t <= mid + half and perp <= m["between_perp"] / scale
        others_ok = True
        for i, (ti, pi) in params.items():
            if i == target:
                continue
            # The other object must clearly fail both conditions.
            far_t = ti < lo - 0.2 * scale or ti > hi + 0.2 * scale
            far_perp = pi >= m["between_perp"] + 0.15 * scale
            others_ok = others_ok and far_t and far_perp
        ok = target_ok and others_ok and xy_px >= m["between_min_xy_px"] * scale
        return ok, {
            "rule": "between",
            "xy_px": xy_px,
            "params": {str(i): {"t": v[0], "perp": v[1]} for i, v in params.items()},
        }
    raise ValueError(subtype)


# ------------------------------------------------------------------- planning
def slot_for(info: dict, uid: str, copy: int) -> int:
    for slot in info["slots"]:
        if slot["uid"] == uid and slot["slot"] == ASSET_IDS.index(uid) + 16 * copy:
            return slot["slot"]
    raise KeyError(uid)


def choose_objects(subtype: str, case: dict, rng: random.Random) -> tuple[list[str], dict]:
    """Assets on the table (order = object index) and roles (indices)."""
    target = case["target"]
    others = [u for u in ASSET_IDS if u != target]
    if subtype == "a":
        assets = [target] + rng.sample(others, 3)
        roles = {"target": 0}
    elif subtype in ("b0", "b1"):
        # Any assets, repeats allowed (at most COPIES of each, including the target).
        assets = [target]
        while len(assets) < 4:
            uid = rng.choice(ASSET_IDS)
            if assets.count(uid) < COPIES:
                assets.append(uid)
        roles = {"target": 0}
    elif subtype in ("c1", "c2"):
        x = case["x"]
        rest = [u for u in others if u != x]
        assets = [target, x] + rng.sample(rest, 2)
        roles = {"target": 0, "x": 1}
    elif subtype == "d":
        x, y = case["x"], case["y"]
        rest = [u for u in others if u not in (x, y)]
        assets = [target, x, y] + rng.sample(rest, 1)
        roles = {"target": 0, "x": 1, "y": 2}
    else:
        raise ValueError(subtype)
    return assets, roles


def predicted_com(info: dict, slot: int, x: float, y: float, yaw: float) -> np.ndarray:
    s = info["slots"][slot]
    box = np.asarray(s["local_box"])
    center = (box.min(axis=0) + box.max(axis=0)) / 2
    c, sn = math.cos(yaw), math.sin(yaw)
    offset = np.array([c * center[0] - sn * center[1], sn * center[0] + c * center[1]])
    table_top = info["table_bounds"][2] - 0.03
    z = table_top + (center[2] - box[:, 2].min())
    return np.array([x + offset[0], y + offset[1], z])


def plan_layout(info: dict, subtype: str, case: dict, seed: int, tries: int = 4000) -> dict | None:
    """Sample a layout whose predicted label is unique with PLAN_SAFETY slack."""
    rng = random.Random(seed)
    assets, roles = choose_objects(subtype, case, rng)
    copies, slots = {}, []
    for uid in assets:
        k = copies.get(uid, 0)
        copies[uid] = k + 1
        slots.append(slot_for(info, uid, k))
    tb = info["table_bounds"]
    cam = info["external_cam"]
    u0, u1, v0, v1 = REGION
    # Robot frame: forward = base -> table center; left = z x forward.
    bx, by = info["base_pos"][0], info["base_pos"][1]
    fwd = np.array([(tb[0] + tb[3]) / 2 - bx, (tb[1] + tb[4]) / 2 - by])
    fwd /= np.linalg.norm(fwd)
    left = np.array([-fwd[1], fwd[0]])
    target_index = roles["target"]
    for attempt in range(tries):
        xs, ys, yaws, prints = [], [], [], []
        ok = True
        for index, slot in enumerate(slots):
            placed = False
            for _ in range(60):
                x = tb[0] + rng.uniform(u0, u1) * (tb[3] - tb[0])
                y = tb[1] + rng.uniform(v0, v1) * (tb[4] - tb[1])
                yaw = rng.uniform(0, 2 * math.pi)
                reach = math.hypot(x - info["base_pos"][0], y - info["base_pos"][1])
                if not REACH_M[0] <= reach <= REACH_M[1]:
                    continue
                if index == target_index and float(np.dot([x - bx, y - by], left)) > TARGET_MAX_LEFT_M:
                    continue  # far-left targets drive the wrist into its joint limits (unsafe jumps)
                fp = footprint(info["slots"][slot]["local_box"], x, y, yaw)
                if all(polygon_gap(fp, other) >= MIN_GAP_M for other in prints):
                    xs.append(x)
                    ys.append(y)
                    yaws.append(yaw)
                    prints.append(fp)
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if not ok:
            continue
        coms = np.stack([predicted_com(info, s, x, y, a) for s, x, y, a in zip(slots, xs, ys, yaws)])
        uv, depth = project(cam, coms)
        if not all(in_image(cam, p, IMAGE_BORDER_PX + 10) for p in uv):
            continue
        good, evidence = label_ok(subtype, uv, roles, PLAN_SAFETY)
        if not good:
            continue
        return {
            "slots": slots,
            "assets": assets,
            "roles": roles,
            "xy": [[float(x), float(y)] for x, y in zip(xs, ys)],
            "yaw": [float(a) for a in yaws],
            "target": slots[roles["target"]],
            "plan_seed": seed,
            "plan_tries": attempt + 1,
            "predicted_uv": uv.tolist(),
            "predicted_evidence": evidence,
            "rest_pose": {
                "rule": "lying_flat_smallest_dimension_vertical",
                "rest_quat_wxyz": [info["slots"][s].get("rest_quat_wxyz") for s in slots],
            },
        }
    return None


def verify_layout(
    layout: dict, subtype: str, settled_coms, visible_px, cam: dict, planned_xy_tol_m: float = 0.04
) -> tuple[bool, dict]:
    """Accept a settled layout only if the label is unique and all objects are visible."""
    coms = np.asarray(settled_coms)
    uv, _ = project(cam, coms)
    roles = layout["roles"]
    ok, evidence = label_ok(subtype, uv, roles, 1.0)
    reasons = []
    if not ok:
        reasons.append("label_margin")
    if any(not in_image(cam, p, IMAGE_BORDER_PX) for p in uv):
        reasons.append("outside_image")
    if visible_px is not None and min(visible_px) < MIN_VISIBLE_PX:
        reasons.append("object_hidden")
    moved = [float(np.linalg.norm(coms[i, :2] - np.asarray(layout["xy"][i]))) for i in range(len(coms))]
    if max(moved) > planned_xy_tol_m + 0.06:
        reasons.append("settle_drift")
    return not reasons, {
        "settled_uv": uv.tolist(),
        "label": evidence,
        "reasons": reasons,
        "visible_px": visible_px,
        "settle_xy_offset_m": moved,
    }
