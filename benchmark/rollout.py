"""Four parallel Isaac Sim episodes with the original input, motion and scoring rules."""

import os
import random
from types import SimpleNamespace

import numpy as np
import torch

from sft.inputs import ERASER_PROMPT, EXECUTE, REFRESH, condition

from .tasks import stable_seed

MAX_STEPS = 240
MAX_JOINT_JUMP_RAD = 0.12
MAX_OTHER_MOVE_M = 0.03
FRACTIONS = (0.15625, 0.34375, 0.34375, 0.15625)


def score_step(*, guard, joint_jump, other_move, native_success, truncated, final_step):
    """Same priority as v2_worker; native target success cannot override safety."""
    if guard:
        return False, "unsafe_action_guard"
    if joint_jump > MAX_JOINT_JUMP_RAD:
        return False, "unsafe_joint_jump"
    if other_move > MAX_OTHER_MOVE_M:
        return False, "other_object_moved"
    if native_success:
        return True, "success"
    if truncated or final_step:
        return False, "timeout"
    return None, None


def moved_others(start_row: dict, row: dict, target_slot: int) -> float:
    start = {p["slot"]: np.asarray(p["com"]) for p in start_row["placed"]}
    return max(
        [
            float(np.linalg.norm(np.asarray(p["com"]) - start[p["slot"]]))
            for p in row["placed"]
            if p["slot"] != target_slot
        ]
        or [0.0]
    )


def calibrated_tip(row):
    from scripted_expert import quat_matrix

    rotation = quat_matrix(row["link8_quat_wxyz"])
    origin = np.asarray(row["link8_pos"])
    corners = row["finger_corners"]
    assert set(corners) == {"left_inner_finger", "right_inner_finger"}
    tips = []
    for finger in corners.values():
        local = (np.asarray(finger) - origin) @ rotation
        assert local.shape == (8, 3)
        tips.append(local[np.argsort(local[:, 2])[-4:]].mean(axis=0))
    return SimpleNamespace(tcp_offset=np.mean(tips, axis=0) - [0, 0, 0.015])


def images(rows, key, original):
    frames = np.stack([np.frombuffer(row[key], np.uint8).reshape(224, 224, 3) for row in rows])
    return torch.as_tensor(frames, device=original.device, dtype=original.dtype)


def refresh(obs, rows):
    return {
        **obs,
        "main_images": images(rows, "main", obs["main_images"]),
        "wrist_images": images(rows, "wrist", obs["wrist_images"]),
    }


def query(env, obs, texts, mode, step, n, tips):
    """Only RGB, measured state and the current text reach the policy."""
    inputs = {key: obs[key] for key in ("main_images", "wrist_images", "states")}
    inputs["task_descriptions"] = list(texts)
    if mode == "baseline" or step % REFRESH:
        return inputs
    if mode == "eraser":
        rows = env.v2_call("eraser_external_only", {"count": n})
        inputs["main_images"] = images(rows, "image", obs["main_images"])
        inputs["task_descriptions"] = [ERASER_PROMPT] * len(texts)
        return inputs

    rows = env.v2_call("step_state", {"counts": False, "masks": False})
    for i, row in enumerate(rows):
        fields = {}
        if mode == "point":
            ann = row["ann"]
            for view in ("external", "wrist"):
                depth = ann[view + "_com_depth"]
                key = "target_com_px_" + view
                fields[key] = ann[view + "_com_px"]
                fields[key + "_valid"] = (
                    ann.get(view + "_in_image", False) and np.isfinite(depth) and depth > 0
                )
        elif mode == "vector":
            from scripted_expert import quat_matrix
            from v2_expert import tcp_world

            if step == 0:
                tips.append(calibrated_tip(row))
            delta = np.asarray(row["target_com"]) - tcp_world(tips[i], row)
            fields["tcp_to_target_base"] = (quat_matrix(row["base_quat_wxyz"]).T @ delta).astype(
                np.float32
            )
        _, inputs["task_descriptions"][i] = condition(mode, step, texts[i], fields)
    return inputs


def rollout(env, model, safety, records, obs, starts, mode, onset=0, plans=None):
    from rlinf.envs.action_utils import (
        guard_infinigen_action_chunk,
        prepare_actions_for_infinigen,
    )

    seed = stable_seed("batch-noise/" + "/".join(str(r["case_noise_seed"]) for r in records))
    if any(r["policy_noise_seed"] != seed for r in records):
        raise ValueError("Batch order differs from the recorded policy noise mapping")
    os.environ["RLINF_OPENPI_DETERMINISTIC_EVAL_NOISE"] = "1"
    os.environ["RLINF_OPENPI_EVAL_NOISE_SEED"] = str(seed)
    model._eval_noise_counter = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    texts = [r["case"]["instruction"] for r in records]
    layouts = [r["layout"] for r in records]
    results = [None] * 4
    held = [False] * 4
    last = obs["states"].clone().float()
    tips = []
    for step in range(MAX_STEPS):
        if step % EXECUTE == 0:
            inputs = query(env, obs, texts, mode, step, len(layouts[0]["slots"]), tips)
            with torch.inference_mode():
                raw, _ = model.predict_action_batch(inputs, mode="eval", compute_values=False)
            raw = torch.as_tensor(raw).detach().clone()
            if raw.shape != (4, EXECUTE, 8):
                raise ValueError(f"Unexpected action shape {raw.shape}")
            for i, outcome in enumerate(results):
                if outcome:
                    raw[i] = last[i].to(raw)
            safe, bad, _ = guard_infinigen_action_chunk(
                raw,
                last,
                num_action_chunks=EXECUTE,
                action_dim=8,
                max_abs=min(3.9, float(safety.max_abs)),
                joint_limits=safety.joint_limits,
                joint_limit_tolerance=float(safety.joint_limit_tolerance),
            )
            chunk = prepare_actions_for_infinigen(safe, "openpi", EXECUTE, 8, True)
            for i in range(4):
                if not results[i] and bad[i]:
                    results[i] = (False, "unsafe_action_guard", step)
            if all(results):
                break

        action = chunk[:, step % EXECUTE].clone().to(last.device)
        for i, outcome in enumerate(results):
            if outcome:
                action[i] = last[i]
        new, _, term, trunc, _ = env.step(action, auto_reset=False)
        last = action.detach().clone()
        t = step + 1
        if onset and 0 <= t - onset < len(FRACTIONS):
            slots = [
                {
                    "target": p["target"],
                    "z0": starts[i]["target_com"][2],
                    "active": not (held[i] or results[i] or term[i] or trunc[i]),
                    "increment": (np.asarray(p["delta"]) * FRACTIONS[t - onset]).tolist(),
                }
                for i, p in enumerate(plans)
            ]
            changes = env.v2_call("motion_a_targets", {"slots": slots})
            new = refresh(new, changes)
            for i, change in enumerate(changes):
                held[i] |= change["status"] == "already_lifted"

        rows = env.v2_call("step_state", {"masks": False})
        for i, row in enumerate(rows):
            if results[i]:
                continue
            jump = float((new["states"][i, :7] - obs["states"][i, :7]).abs().max())
            moved = moved_others(starts[i], row, layouts[i]["target"])
            success, reason = score_step(
                guard=False,
                joint_jump=jump,
                other_move=moved,
                native_success=bool(term[i]),
                truncated=bool(trunc[i]),
                final_step=t == MAX_STEPS,
            )
            if reason:
                results[i] = (success, reason, t)
        if all(results):
            break
        obs = new
    return results
