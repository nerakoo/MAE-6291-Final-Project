"""Run the original geometry planners and freeze only pre-action validated layouts."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..rollout import refresh
from ..sim.geometry import check_reset
from ..tasks import stable_seed
from . import five, four, geometry, relayout, six


def read_reset(root, case, slot, n, plan=None):
    path = root / case["id"].replace("/", "__") / "reset.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    if any(record["case"].get(k) != v for k, v in case.items()):
        raise ValueError(f"Case or seed mismatch in {path}")
    if record["batch_slot"] != slot or len(record["layout"]["slots"]) != n:
        raise ValueError(f"Wrong object count or batch slot in {path}")
    if plan and (
        plan["reset_sha256"] != hashlib.sha256(raw).hexdigest()
        or plan["layout"] != record["layout"]
        or plan["target"] != record["layout"]["target"]
    ):
        raise ValueError(f"Motion plan does not match {path}")
    return record


def candidates(n, info, case, parent=None):
    seed = case["eval_layout_seed"]
    if n == 4:
        for variant in range(40):
            key = seed if variant == 0 else stable_seed(f"eval-layout/{seed}/variant{variant}")
            layout = four.plan_layout(info, case["subtype"], case, key)
            if layout is not None:
                yield dict(layout, layout_seed=key, layout_variant=variant)
    elif n == 5:
        seed = stable_seed("eval/reasoning25k/20261206/objects5/extension/" + case["id"])
        # Prefer appending one distractor to the settled four-object case.
        for variant in (0, 1):
            for scale, tries in ((1.3, 512), (1.0, 2048)):
                layout = five.extend_layout(info, case, parent, seed, variant, tries, scale)
                if layout is not None:
                    yield layout
        for variant in range(8):
            layout = relayout.plan_unpaired_layout(info, case, parent, seed, variant, 4096)
            if layout is not None:
                yield layout
    elif n == 6:
        for variant in range(16):
            layout = six.plan_layout(info, case, seed, variant, 4096)
            if layout is not None:
                yield layout


def settle(env, info, batch, layouts, n, parents, poses=None):
    seeds = [c["eval_layout_seed"] for c in batch] if n == 6 else [l["layout_seed"] for l in layouts]
    env.v2_call("set_layouts", layouts)
    obs, _ = env.reset(seed=seeds)
    if poses is not None:
        obs = refresh(obs, env.v2_call("motion_a_restore", poses))
    rows = env.v2_call("step_state", {"counts": True, "masks": False})
    if poses is not None:
        for row, reference in zip(rows, poses, strict=True):
            for actual, expected in zip(row["placed"], reference, strict=True):
                if actual["slot"] != expected["slot"] or not np.allclose(
                    actual["box"], expected["box"], atol=3e-5, rtol=0
                ):
                    raise ValueError("Dynamic reset changed an initial pose")
    if n == 4:
        checks = check_reset(rows, layouts, info, [c["subtype"] for c in batch])
    elif n == 5:
        checks = [
            five.verify_settled(*args) for args in zip(layouts, batch, parents, rows, info, strict=True)
        ]
    else:
        checks = [
            geometry.verify_settled(*args, 6) for args in zip(layouts, batch, rows, info, strict=True)
        ]
    if len(checks) != 4 or bool(env.success_once.any()):
        raise RuntimeError("Invalid reset batch")
    return obs, rows, [ok for ok, _ in checks]


def serializable(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def prepare(env, info, batch, n, cache, parents=None):
    """Freeze a group together. A completed group is shared across modes and tracks."""
    directory = cache / f"objects{n}" / batch[0]["id"].replace("/", "__")
    if directory.exists():
        return [read_reset(directory, c, i, n) for i, c in enumerate(batch)]
    streams = [
        candidates(n, info[i], case, parents[i] if parents else None) for i, case in enumerate(batch)
    ]
    layouts = [None] * 4
    for _ in range(40):
        for i, stream in enumerate(streams):
            if layouts[i] is None:
                layouts[i] = next(stream, None)
                if layouts[i] is None:
                    raise RuntimeError(f"No valid layout for {batch[i]['id']}")
        _, rows, accepted = settle(env, info, batch, layouts, n, parents)
        if all(accepted):
            break
        for i, valid in enumerate(accepted):
            if not valid:
                layouts[i] = None
    else:
        raise RuntimeError("Settled layout verification exhausted before policy execution")

    seed = stable_seed("batch-noise/" + "/".join(str(c["eval_noise_seed"]) for c in batch))
    directory.parent.mkdir(exist_ok=True, parents=True)

    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp) / "cases"
        for i, case in enumerate(batch):
            record = {
                "case": case,
                "layout": layouts[i],
                "static_info": info[i],
                "reset_state": rows[i],
                "batch_slot": i,
                "case_noise_seed": case["eval_noise_seed"],
                "policy_noise_seed": seed,
            }
            path = staging / case["id"].replace("/", "__") / "reset.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(record, default=serializable))
        staging.rename(directory)
    return [read_reset(directory, c, i, n) for i, c in enumerate(batch)]


def reset(env, info, records, n, parents, dynamic):
    poses = [r["reset_state"]["placed"] for r in records] if dynamic else None
    obs, rows, accepted = settle(
        env, info, [r["case"] for r in records], [r["layout"] for r in records], n, parents, poses
    )
    if not all(accepted):
        raise RuntimeError("Frozen layout failed validation. No policy actions taken.")
    return obs, rows
