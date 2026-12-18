"""Plan identical collision-free, paired horizontal translations for dynamic A."""

import hashlib
import math

import numpy as np
from scipy.spatial import ConvexHull

from ..tasks import SCENES, groups
from .common import REACH_M
from .four import image_content_box, project


def hull(points):
    points = np.unique(np.asarray(points)[:, :2], axis=0)
    return points[ConvexHull(points).vertices]


def clearance(first, second):
    largest = -math.inf
    for poly in (first, second):
        edges = np.roll(poly, -1, axis=0) - poly
        normals = edges[:, ::-1] * [-1, 1]
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        a, b = first @ normals.T, second @ normals.T
        largest = max(largest, float(np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0)).max()))
    return largest


def plan(r, key):
    state, info = r["reset_state"], r["static_info"]
    target = r["layout"]["target"]
    placed = state["placed"]
    obj = next(p for p in placed if p["slot"] == target)
    box = hull(obj["box"])
    neighbor = [hull(p["box"]) for p in placed if p["slot"] != target]
    original = [clearance(box, p) for p in neighbor]
    tb = np.array(info["table_bounds"])
    origin = np.array(info["base_pos"][:2])
    fwd = (tb[:2] + tb[3:5]) / 2 - origin
    left = np.array([-fwd[1], fwd[0]]) / np.linalg.norm(fwd)
    pos = np.array(obj["pos"][:2])
    com = np.array(obj["com"])
    cam = info["external_cam"]
    border = image_content_box(cam)
    phase = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 2**32 * 2 * math.pi
    # Try well-separated directions first. Both timing conditions use exactly the selected path.
    for j in range(96):
        a = phase + 2 * math.pi * ((j * 37) % 96) / 96
        delta = 0.06 * np.array([math.cos(a), math.sin(a)])
        end = pos + delta
        if np.any(end < tb[:2] + 0.012) or np.any(end > tb[3:5] - 0.012):
            continue
        if not REACH_M[0] <= np.linalg.norm(end - origin) <= REACH_M[1] or (end - origin) @ left > 0.22:
            continue
        swept = hull(np.vstack((box, box + delta)))
        if any(
            clearance(swept, p) < min(0.012, gap) - 1e-7
            or (gap < 0.012 and clearance(box + delta, p) < min(0.012, gap + 0.004))
            for p, gap in zip(neighbor, original)
        ):
            continue
        projected, depth = project(cam, [com, com + np.r_[delta, 0.0]])
        x, y = projected[-1]
        if min(depth) <= 0 or not (
            border[0] + 6 < x < border[2] - 6 and border[1] + 6 < y < border[3] - 6
        ):
            continue
        return dict(
            delta=delta.tolist(),
            target=target,
            expected_com=com.tolist(),
            pixel_travel=float(np.linalg.norm(projected[1] - projected[0])),
        )
    raise ValueError("No six-centimeter path on " + key)


def motion(record):
    case = record["case"]
    scene, key = case["scene"], case["id"]
    n = len(record["layout"]["slots"])
    path = plan(record, f"motion-A/{n}/{key}")
    ids = [c["id"] for batch in groups(n, scene, True) for c in batch]
    ids.sort(key=lambda k: hashlib.sha256(("task-a-distance-v1/" + k).encode()).digest())
    cm = 4 + (ids.index(key) + sorted(SCENES).index(scene)) % 3
    path["delta"] = [v * cm / 6 for v in path["delta"]]
    path["distance_cm"] = cm
    return path
