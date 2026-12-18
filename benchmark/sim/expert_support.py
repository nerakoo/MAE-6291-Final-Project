# Adapted for standalone V2 evaluation. Package imports are local.
"""Privileged simulator state for a scripted (non-policy) grasp expert.

Runs in the Isaac child process. The returned values drive the scripted
controller only; they never enter policy observations or the saved dataset
observations (images + joint state stay exactly as in policy collection).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _np(value: Any) -> np.ndarray:
    if hasattr(value, "torch"):
        value = value.torch
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif not isinstance(value, np.ndarray):
        try:
            import warp as wp

            value = wp.to_torch(value).detach().cpu().numpy()
        except Exception:
            value = np.asarray(value)
    return np.asarray(value, dtype=np.float64)


def _target_view(raw_env, env_index: int):
    paths = raw_env._asset_pool_paths
    nested = isinstance(paths[0], (list, tuple))
    views = raw_env._asset_views[env_index] if nested else raw_env._asset_views
    idx = int(raw_env._active_asset_idx[env_index])
    return views[idx], (paths[env_index][idx] if nested else paths[idx])


def _quat_matrix(wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in wxyz)
    n = (w * w + x * x + y * y + z * z) ** 0.5 or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _local_box(raw_env, stage, path: str):
    """Prim-local bounding box (cached): min/max corners excluding the prim's own transform."""
    cache = getattr(raw_env, "_expert_local_boxes", None)
    if cache is None:
        cache = raw_env._expert_local_boxes = {}
    if path not in cache:
        from pxr import Usd, UsdGeom

        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        bound = bbox.ComputeUntransformedBound(stage.GetPrimAtPath(path))
        box, matrix = bound.GetRange(), bound.GetMatrix()
        corners = []
        lo, hi = box.GetMin(), box.GetMax()
        from pxr import Gf

        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                for z in (lo[2], hi[2]):
                    c = matrix.Transform(Gf.Vec3d(x, y, z))
                    corners.append([float(c[0]), float(c[1]), float(c[2])])
        cache[path] = np.asarray(corners)
    return cache[path]


def _world_box_corners(raw_env, stage, path, view, pos, quat_wxyz) -> list[list[float]]:
    """Eight world corners of the object box at its live physics pose."""
    local = _local_box(raw_env, stage, path)
    scale = _np(view.get_local_scales())[0]
    world = (_quat_matrix(quat_wxyz) @ (local * scale).T).T + np.asarray(pos)
    return world.tolist()


def _finger_prim_paths(raw_env, stage, e: int) -> dict:
    cache = getattr(raw_env, "_expert_finger_paths", None)
    if cache is None:
        cache = raw_env._expert_finger_paths = {}
    if e not in cache:
        from pxr import Usd

        root = stage.GetPrimAtPath(f"/World/envs/env_{e}/robot")
        found = {}
        for prim in Usd.PrimRange(root):
            name = prim.GetName()
            if name in ("left_inner_finger", "right_inner_finger") and name not in found:
                found[name] = prim.GetPath().pathString
        cache[e] = found
    return cache[e]


def _finger_corners(raw_env, stage, e, body_names, pos, quat) -> dict:
    """World corners of each inner finger's geometry box at its live body pose."""
    result = {}
    for name, path in _finger_prim_paths(raw_env, stage, e).items():
        local = _local_box(raw_env, stage, path)
        i = body_names.index(name)
        world = (_quat_matrix(quat[e, i]) @ local.T).T + pos[e, i]
        result[name] = world.tolist()
    return result


def _env_value(raw_env, name: str, e: int):
    value = getattr(raw_env, name, None)
    if value is None:
        return None
    try:
        return float(value[e])
    except Exception:
        return None


def _reward_state(raw_env, e: int) -> dict:
    runtime = getattr(raw_env, "_strict_grasp_runtime", None)
    state = getattr(runtime, "state", None)
    if state is not None:
        def pick(name, cast):
            try:
                return cast(np.asarray(getattr(state, name))[e])
            except Exception:
                return None
        return {"reward_backend": "strict",
                "success_frames": pick("consecutive_success_frames", int),
                "success": pick("success", bool),
                "reward_ready": pick("ready", bool),
                "segment_peak_m": pick("segment_peak_height_m", float)}
    return {"reward_backend": "legacy",
            "grasp_score": _env_value(raw_env, "_grasp_score", e),
            "max_consec_grasp": _env_value(raw_env, "_max_consec_grasp", e),
            "max_lift_frames": _env_value(raw_env, "_max_lift_frames_in_grasp", e)}


def expert_state(raw_env) -> list[dict]:
    """Per-env arm state, link8 Jacobian, finger-pad positions and target object pose/AABB."""
    robot = raw_env.scene["robot"]
    data = robot.data
    body_names = list(data.body_names)
    joint_names = list(data.joint_names)
    link8 = body_names.index("panda_link8")
    arm_cols = [joint_names.index(f"panda_joint{i}") for i in range(1, 8)]
    finger = joint_names.index("finger_joint")
    pads = [i for i, n in enumerate(body_names) if "inner_finger" in n and "pad" in n]
    if len(pads) < 2:
        pads = [i for i, n in enumerate(body_names) if "inner_finger" in n]
    jac = _np(data.body_link_jacobian_w)
    fixed_base = jac.shape[1] == len(body_names) - 1
    jrow = link8 - 1 if fixed_base else link8
    base_dofs = jac.shape[3] - len(joint_names)
    pos = _np(data.body_link_pos_w)
    quat = _np(data.body_link_quat_w)  # XYZW on Isaac Lab 3, WXYZ on 2.x
    from benchmark.sim.isaac_compat import isaaclab_uses_xyzw

    if isaaclab_uses_xyzw():
        quat = quat[..., [3, 0, 1, 2]]
    q = _np(data.joint_pos)
    stage = raw_env.sim.stage
    rows = []
    for e in range(raw_env.num_envs):
        view, path = _target_view(raw_env, e)
        obj_pos, obj_quat = view.get_world_poses()
        rows.append({
            "q_arm": q[e, arm_cols].tolist(),
            "finger": float(q[e, finger]),
            "link8_pos": pos[e, link8].tolist(),
            "base_pos": pos[e, body_names.index("panda_link0")].tolist(),
            "link8_quat_wxyz": quat[e, link8].tolist(),
            "jacobian_link8": jac[e, jrow][:, [base_dofs + c for c in arm_cols]].tolist(),
            "pad_pos": [pos[e, i].tolist() for i in pads],
            "pad_names": [body_names[i] for i in pads],
            "finger_corners": _finger_corners(raw_env, stage, e, body_names, pos, quat),
            "object_pos": _np(obj_pos)[0].tolist(),
            "object_quat_wxyz": _np(obj_quat)[0].tolist(),
            "object_box_corners": _world_box_corners(
                raw_env, stage, path, view, _np(obj_pos)[0], _np(obj_quat)[0]),
            # Native reward state: strict task runtime (bilateral contact, COM lift > 2 cm
            # for 20 frames, 5 cm peak), or the legacy grasp_score reward.
            **_reward_state(raw_env, e),
            "gripper_closed": float(q[e, finger] / (np.pi / 4)),
        })
    return rows
