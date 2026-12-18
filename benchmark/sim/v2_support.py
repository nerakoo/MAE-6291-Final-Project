# Adapted for standalone V2 evaluation. Package imports are local.
"""SFT v2 (multi-object spatial grasp) collection support. Runs in the Isaac child.

Privileged simulator state for layout placement, the scripted expert and dataset
annotations. Nothing here changes policy observations (RGB + joint state).

Image coordinates refer to the saved 224x224 policy images: the 288x512 camera
image is resized (aspect kept) to 126x224 and padded with 49 black rows at the
top and bottom (openpi resize_with_pad). Pixel coordinates use the pixel-index
convention: (0, 0) is the center of the top-left pixel.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .expert_support import _np, _quat_matrix, expert_state

OUT = 224


def _pad_geometry(height: int, width: int) -> tuple[int, int, int, int]:
    ratio = max(width / OUT, height / OUT)
    rh, rw = int(height / ratio), int(width / ratio)
    return rh, rw, max(0, int((OUT - rh) / 2)), max(0, int((OUT - rw) / 2))


def _views(env, e):
    paths = env._asset_pool_paths
    nested = isinstance(paths[0], (list, tuple))
    return (env._asset_views[e], paths[e]) if nested else (env._asset_views, paths)


def _captions(env, e):
    caps = env._asset_pool_captions
    return caps[e] if caps and isinstance(caps[0], list) else caps


# Categories kept in their native (USD) resting pose instead of the lying-flat rule.
REST_KEEP_NATIVE: set[str] = set()


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _rest(env, e: int, slot: int) -> dict:
    """Lying-flat resting pose: the smallest box dimension vertical (asset rests on its broadest face).

    Returns {"q": wxyz rotation applied before the yaw, "R": 3x3, "lift": origin height above the table}.
    """
    cache = getattr(env, "_v2_rest_cache", None)
    if cache is None:
        cache = env._v2_rest_cache = {}
    if (e, slot) not in cache:
        box = np.asarray(_local_scaled_box(env, e, slot))
        ext = box.max(axis=0) - box.min(axis=0)
        axis = int(np.argmin(ext))
        h = math.sqrt(0.5)
        if _captions(env, e)[slot] in REST_KEEP_NATIVE or axis == 2:
            q = [1.0, 0.0, 0.0, 0.0]
        elif axis == 0:
            q = [h, 0.0, h, 0.0]   # +90 deg about y: local x -> vertical
        else:
            q = [h, h, 0.0, 0.0]   # +90 deg about x: local y -> vertical
        R = _quat_matrix(q)
        rotated = (R @ box.T).T
        cache[(e, slot)] = {"q": q, "R": R.tolist(), "lift": float(-rotated[:, 2].min()),
                            "native_lift": float(-box[:, 2].min()), "axis": axis}
    return cache[(e, slot)]


def place_v2_layout(env, e: int, layout: dict, hidden_pos) -> None:
    """Place the planned objects of env e (others hidden) and set the target slot."""
    views, _ = _views(env, e)
    bounds = env._asset_table_bounds
    tb = bounds[e] if isinstance(bounds[0], (list, tuple)) else bounds
    placed = {int(s): (xy, yaw) for s, xy, yaw in zip(layout["slots"], layout["xy"], layout["yaw"])}
    zero_vel = torch.zeros(1, 6, device=env.device)
    for slot, view in enumerate(views):
        if slot not in placed:
            view.set_world_poses(positions=hidden_pos(e, slot))
            view.set_velocities(zero_vel)
            continue
        (x, y), yaw = placed[slot]
        rest = _rest(env, e, slot)
        z = (float(tb[2]) + max(float(env._asset_z_lifts[e][slot]), 0.0) + 0.005
             + rest["lift"] - rest["native_lift"])
        pos = torch.tensor([[float(x), float(y), z]], device=env.device, dtype=torch.float32)
        h = 0.5 * float(yaw)
        quat = torch.tensor([_qmul([math.cos(h), 0.0, 0.0, math.sin(h)], rest["q"])],
                            device=env.device, dtype=torch.float32)
        view.set_world_poses(positions=pos, orientations=quat)
        view.set_velocities(zero_vel)
    target = int(layout["target"])
    env._active_asset_idx[e] = target
    env._active_caption[e] = _captions(env, e)[target]
    if hasattr(env, "_reward_target_view"):
        del env._reward_target_view


# ---------------------------------------------------------------- static info
def _local_box(stage, path: str) -> np.ndarray:
    from pxr import Gf, Usd, UsdGeom

    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]) \
        .ComputeUntransformedBound(stage.GetPrimAtPath(path))
    box, matrix = bound.GetRange(), bound.GetMatrix()
    lo, hi = box.GetMin(), box.GetMax()
    out = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                c = matrix.Transform(Gf.Vec3d(x, y, z))
                out.append([float(c[0]), float(c[1]), float(c[2])])
    return np.asarray(out)


def _camera(env, name: str, e: int) -> dict:
    from isaaclab.utils.math import matrix_from_quat

    cam = env.scene[name]
    data = cam.data
    rot = matrix_from_quat(data.quat_w_ros[e:e + 1])[0]  # camera(ros: x right, y down, z fwd) -> world
    height, width = int(data.image_shape[0]), int(data.image_shape[1])
    return {"K": _np(data.intrinsic_matrices[e]).tolist(), "pos": _np(data.pos_w[e]).tolist(),
            "R": _np(rot).tolist(), "height": height, "width": width}


def static_info(env, payload=None) -> list[dict]:
    stage = env.sim.stage
    rows = []
    robot = env.scene["robot"]
    base = robot.data.body_names.index("panda_link0")
    base_pos = _np(robot.data.body_link_pos_w)[:, base]
    for e in range(env.num_envs):
        views, paths = _views(env, e)
        caps = _captions(env, e)
        bounds = env._asset_table_bounds
        tb = bounds[e] if isinstance(bounds[0], (list, tuple)) else bounds
        slots = []
        for slot, (view, path) in enumerate(zip(views, paths)):
            prim = stage.GetPrimAtPath(path)
            uid = prim.GetAttribute("custom:rlinf_asset_uid").Get() if prim.HasAttribute("custom:rlinf_asset_uid") else None
            scale = _np(view.get_local_scales())[0]
            rest = _rest(env, e, slot)
            native_box = np.asarray(_local_scaled_box(env, e, slot))
            slots.append({"slot": slot, "path": path, "uid": uid, "category": caps[slot],
                          "z_lift": float(env._asset_z_lifts[e][slot]), "scale": scale.tolist(),
                          # box in the resting frame (lying flat, before yaw): used by the planner
                          "local_box": (np.asarray(rest["R"]) @ native_box.T).T.tolist(),
                          "native_box": native_box.tolist(), "rest_quat_wxyz": rest["q"]})
        rows.append({"table_bounds": [float(v) for v in tb], "slots": slots,
                     "base_pos": base_pos[e].tolist(),
                     "external_cam": _camera(env, "external_cam", e)})
    return rows


def set_layouts(env, layouts) -> list:
    env._v2_layouts = layouts
    return [True] * env.num_envs


# ------------------------------------------------------------ per-step state
def _project(cam: dict, points_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points -> (u, v) in the 224 policy image (pixel-index), and depth."""
    k = np.asarray(cam["K"]); r = np.asarray(cam["R"]); p = np.asarray(cam["pos"])
    local = (np.atleast_2d(points_w) - p) @ r  # world -> camera (ros)
    z = local[:, 2]
    x = k[0, 0] * local[:, 0] / np.where(z > 1e-6, z, np.nan) + k[0, 2]
    y = k[1, 1] * local[:, 1] / np.where(z > 1e-6, z, np.nan) + k[1, 2]
    rh, rw, ph, pw = _pad_geometry(cam["height"], cam["width"])
    u = x * rw / cam["width"] + pw - 0.5
    v = y * rh / cam["height"] + ph - 0.5
    return np.stack([u, v], axis=1), z


def _seg_ids(cam, e: int, paths: list[str]) -> list[list[int]]:
    """Instance ids belonging to each prim subtree, from the annotator id map."""
    info = cam.data.info
    entry = info[e] if isinstance(info, (list, tuple)) else info
    seg_info = entry.get("instance_id_segmentation_fast", entry) if isinstance(entry, dict) else {}
    mapping = seg_info.get("idToLabels", {}) if isinstance(seg_info, dict) else {}
    result = [[] for _ in paths]
    for key, label in mapping.items():
        text = label if isinstance(label, str) else str(label)
        for i, path in enumerate(paths):
            if text == path or text.startswith(path + "/"):
                result[i].append(int(key))
    return result


def _mask_224(native: torch.Tensor) -> torch.Tensor:
    """Native HxW bool mask -> 224x224 bool mask with the policy image geometry."""
    import torch.nn.functional as F

    h, w = native.shape
    rh, rw, ph, pw = _pad_geometry(h, w)
    small = F.interpolate(native[None, None].float(), size=(rh, rw), mode="bilinear",
                          align_corners=False)[0, 0] >= 0.5
    out = torch.zeros((OUT, OUT), dtype=torch.bool, device=native.device)
    out[ph:ph + rh, pw:pw + rw] = small
    return out


def _com_world(view) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos, quat = view.get_world_poses()
    pos = _np(pos)[0]; quat = _np(quat)[0]
    try:
        local = _np(view.get_coms()[0]).reshape(-1)[:3]
    except Exception:
        local = np.zeros(3)
    return pos + _quat_matrix(quat) @ local, pos, quat


def step_state(env, payload=None) -> list[dict]:
    """Expert state + annotation state for every env (one IPC round trip per step).

    payload: {"masks": bool, "counts": bool}. counts adds per-object visible pixel
    counts in the external image (used for the reset visibility check).
    """
    payload = payload or {}
    rows = expert_state(env)
    layouts = getattr(env, "_v2_layouts", None) or [None] * env.num_envs
    ext, wrist = env.scene["external_cam"], env.scene["wrist_cam"]
    robot = env.scene["robot"]
    base_index = list(robot.data.body_names).index("panda_link0")
    base_quat = _np(robot.data.body_link_quat_w)[:, base_index]
    from benchmark.sim.isaac_compat import isaaclab_uses_xyzw

    if isaaclab_uses_xyzw():
        base_quat = base_quat[..., [3, 0, 1, 2]]
    for e, row in enumerate(rows):
        row["base_quat_wxyz"] = base_quat[e].tolist()
    ext_seg = ext.data.output.get("instance_id_segmentation_fast")
    wrist_seg = wrist.data.output.get("instance_id_segmentation_fast")
    for e, row in enumerate(rows):
        layout = layouts[e]
        if layout is None:
            continue
        views, paths = _views(env, e)
        target = int(layout["target"])
        placed = []
        for slot in layout["slots"]:
            com, pos, quat = _com_world(views[int(slot)])
            corners = (_quat_matrix(quat) @ np.asarray(_local_scaled_box(env, e, int(slot))).T).T + pos
            placed.append({"slot": int(slot), "com": com.tolist(), "pos": pos.tolist(),
                           "quat_wxyz": quat.tolist(), "box": corners.tolist()})
        row["placed"] = placed
        tpos, tquat = views[target].get_world_poses()
        row["replay"] = {"joint_pos": _np(robot.data.joint_pos)[e].tolist(),
                         "target_pos": _np(tpos)[0].tolist(), "target_quat_raw": _np(tquat)[0].tolist()}
        row["neighbor_boxes"] = [p["box"] for p in placed if p["slot"] != target]
        target_com = next(p["com"] for p in placed if p["slot"] == target)
        row["target_com"] = target_com
        cams = {"external": _camera(env, "external_cam", e), "wrist": _camera(env, "wrist_cam", e)}
        row["cams"] = cams
        ann = {}
        for key, cam_obj, seg in (("external", ext, ext_seg), ("wrist", wrist, wrist_seg)):
            uv, depth = _project(cams[key], np.asarray([target_com]))
            ann[key + "_com_px"] = uv[0].tolist()
            ann[key + "_com_depth"] = float(depth[0])
            if seg is None:
                ann[key + "_valid"] = False
                continue
            seg_e = seg[e, ..., 0] if seg.ndim == 4 else seg[e]
            ids = _seg_ids(cam_obj, e, [paths[target]] + [paths[int(s)] for s in layout["slots"]])
            target_mask = torch.isin(seg_e, torch.tensor(ids[0] or [-1], device=seg_e.device, dtype=seg_e.dtype))
            m224 = _mask_224(target_mask)
            u, v = uv[0]
            inside = bool(np.isfinite(u) and np.isfinite(v) and depth[0] > 0)
            h, w = cams[key]["height"], cams[key]["width"]
            rh, rw, ph, pw = _pad_geometry(h, w)
            inside = inside and pw - 0.5 <= u <= pw + rw - 0.5 and ph - 0.5 <= v <= ph + rh - 0.5
            seen = False
            if inside:
                # Visible: the native pixel under the projected COM shows the target.
                xn = int(min(max((u + 0.5 - pw) * w / rw, 0), w - 1))
                yn = int(min(max((v + 0.5 - ph) * h / rh, 0), h - 1))
                seen = bool(target_mask[yn, xn].item())
            ann[key + "_valid"] = bool(inside and seen)
            ann[key + "_in_image"] = bool(inside)
            ann[key + "_target_pixels"] = int(m224.sum().item())
            if payload.get("masks", True):
                ann[key + "_mask_bits"] = np.packbits(m224.cpu().numpy().reshape(-1)).tobytes()
                other_ids = [i for group in ids[1:] for i in group if i not in ids[0]]
                others = torch.isin(seg_e, torch.tensor(other_ids or [-1], device=seg_e.device, dtype=seg_e.dtype))
                ann[key + "_others_bits"] = np.packbits(_mask_224(others).cpu().numpy().reshape(-1)).tobytes()
            if payload.get("counts") and key == "external":
                counts = []
                for slot_ids in ids[1:]:
                    mask = torch.isin(seg_e, torch.tensor(slot_ids or [-1], device=seg_e.device, dtype=seg_e.dtype))
                    counts.append(int(_mask_224(mask).sum().item()))
                ann["external_object_pixels"] = counts
        row["ann"] = ann
    return rows


def _local_scaled_box(env, e: int, slot: int):
    cache = getattr(env, "_v2_box_cache", None)
    if cache is None:
        cache = env._v2_box_cache = {}
    key = (e, slot)
    if key not in cache:
        views, paths = _views(env, e)
        scale = _np(views[slot].get_local_scales())[0]
        cache[key] = (_local_box(env.sim.stage, paths[slot]) * scale).tolist()
    return cache[key]
