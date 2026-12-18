"""Shared input schedule and joint-action transforms for training and rollouts."""

import json

import numpy as np

MODES = ("baseline", "point", "vector", "eraser")
HORIZON, EXECUTE, REFRESH = 15, 8, 32
ERASER_PROMPT = "Pick up the target object retained in the edited external-camera image."


def point(fields, view):
    key = f"target_com_px_{view}"
    u, v = fields[key]
    valid = np.asarray(fields[key + "_valid"]).item()
    if valid and 0 <= u <= 223 and 0 <= v <= 223:
        return f"({u / 223:.3f}, {v / 223:.3f})"
    return "unavailable"


def condition(mode, step, instruction, fields):
    """Return the external camera key and prompt for this frame only."""
    if mode not in MODES:
        raise ValueError(f"Unknown interface {mode}")
    # Dense training frames inherit the schedule of their eight-step block.
    if mode == "baseline" or step % REFRESH >= EXECUTE:
        return "image", instruction
    if mode == "eraser":
        return "image_target_only", ERASER_PROMPT
    if mode == "point":
        prefix = (
            f"Target point (normalized xy): external={point(fields, 'external')}, "
            f"wrist={point(fields, 'wrist')}."
        )
    else:
        cm = np.asarray(fields["tcp_to_target_base"], dtype=float) * 100
        if cm.shape != (3,) or not np.isfinite(cm).all():
            raise ValueError("Expected a finite TCP-to-target vector in metres")
        shown = np.round(cm, 1)
        shown[shown == 0] = 0  # Avoid printing negative zero.
        xyz = ", ".join(f"{v:+.1f}" for v in shown)
        prefix = (
            f"Gripper-to-target offset (base XYZ, cm): [{xyz}].\nDistance: {np.linalg.norm(cm):.1f} cm."
        )
    return "image", f"{prefix}\n{instruction}"


class Droid:
    def __init__(self, checkpoint):
        path = checkpoint / "assets/droid/norm_stats.json"
        stats = json.loads(path.read_text())["norm_stats"]
        self.lo, self.span = {}, {}
        for key in ("state", "actions"):
            lo, hi = (np.asarray(stats[key][q][:8], np.float32) for q in ("q01", "q99"))
            self.lo[key] = lo
            self.span[key] = hi - lo + 1e-6

    def encode(self, state, prompt, tokenizer):
        state = (state - self.lo["state"]) / self.span["state"] * 2 - 1
        tokens, mask = tokenizer.tokenize(prompt, state)
        return {"state": np.pad(state, (0, 24)), "tokens": tokens.astype(np.int64), "mask": mask}

    def targets(self, state, actions):
        relative = actions.copy()
        relative[:, :7] -= state[:7]  # All 15 targets share one measured joint pose.
        scaled = (relative - self.lo["actions"]) / self.span["actions"] * 2 - 1
        return np.pad(scaled, ((0, 0), (0, 24)))

    def decode(self, state, predictions):
        actions = (predictions[:, :8] + 1) / 2 * self.span["actions"] + self.lo["actions"]
        actions[:, :7] += state[:7]
        return actions
