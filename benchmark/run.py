"""Replay one scene of the original Spatial Reasoning V2 benchmark."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sft.inputs import EXECUTE, MODES

from . import isaac
from .rollout import MAX_STEPS, refresh, rollout
from .tasks import SCENES, groups


def configure(scene, folder, checkpoint):
    from v2_common import configure as native_configure

    cfg, _ = native_configure(scene, folder, envs=4)
    cfg.paths.model = str(checkpoint)
    cfg.paths.norm_stats = str(checkpoint / "assets/droid/norm_stats.json")
    cfg.env.eval.max_episode_steps = MAX_STEPS
    cfg.env.eval.init_params.max_episode_steps = MAX_STEPS
    cfg.env.eval.max_steps_per_rollout_epoch = MAX_STEPS
    # Native v2 worker scores returned terminations. True would zero those flags.
    cfg.env.eval.ignore_terminations = False
    cfg.env.eval.auto_reset = False
    cfg.env.eval.is_eval = True
    cfg.env.eval.video_cfg.save_video = False
    cfg.env.eval.model_input_capture.enabled = False
    cfg.env.eval.trajectory_metadata_logging.enabled = False
    cfg.features.trajectory_metadata_logging = False
    cfg.features.fast_chunk_step = False
    cfg.rollout.model.is_lora = False
    cfg.rollout.model.add_value_head = False
    cfg.rollout.model.load_to_device = False
    cfg.rollout.model.num_action_chunks = EXECUTE
    cfg.rollout.model.num_steps = 10
    cfg.rollout.model.action_dim = 8
    cfg.rollout.model.openpi.config_name = "pi05_infinigen_jointpos"
    cfg.rollout.model.openpi.infinigen_droid_adapter = True
    cfg.rollout.model.openpi.action_chunk = EXECUTE
    cfg.rollout.model.openpi.num_steps = 10
    cfg.rollout.model.openpi.add_value_head = False
    return cfg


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


def reset(env, info, records, n, parents, dynamic):
    from v2_worker import check_reset

    cases = [r["case"] for r in records]
    layouts = [r["layout"] for r in records]
    seeds = [c["eval_layout_seed"] for c in cases] if n == 6 else [l["layout_seed"] for l in layouts]
    env.v2_call("set_layouts", layouts)
    obs, _ = env.reset(seed=seeds)
    if dynamic:
        poses = [r["reset_state"]["placed"] for r in records]
        obs = refresh(obs, env.v2_call("motion_a_restore", poses))
    rows = env.v2_call("step_state", {"counts": True, "masks": False})
    if dynamic:
        for row, reference in zip(rows, poses):
            for actual, expected in zip(row["placed"], reference, strict=True):
                if actual["slot"] != expected["slot"] or not np.allclose(
                    actual["box"], expected["box"], atol=3e-5, rtol=0
                ):
                    raise ValueError("Dynamic reset changed an initial pose")
    if n == 4:
        checks = check_reset(rows, layouts, info, [c["subtype"] for c in cases])
    elif n == 5:
        from layout5 import verify_settled

        checks = [verify_settled(*args) for args in zip(layouts, cases, parents, rows, info)]
    else:
        from layout6 import verify_settled

        checks = [verify_settled(*args) for args in zip(layouts, cases, rows, info)]
    if not all(ok for ok, _ in checks) or bool(env.success_once.any()):
        raise RuntimeError("Native reset checks failed. Stopping before policy inference.")
    return obs, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True, help="Native V2 project root")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--objects", type=int, choices=(4, 5, 6), required=True)
    parser.add_argument("--cases", type=Path, required=True, help="Original cases directory")
    parser.add_argument("--parents", type=Path, help="Four-object cases for five-object validation")
    parser.add_argument("--plans", type=Path, help="Use the dynamic A track with plans_variable.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    n = args.objects
    if n == 5 and not args.parents:
        parser.error("Five-object runs require --parents")
    if args.plans and n == 6:
        parser.error("Dynamic A uses four or five objects")
    plans = json.loads(args.plans.read_text())[str(n)] if args.plans else None

    root = args.runtime.resolve()
    scripts = root / "scripts"
    evaluation = scripts / "checkpoint_eval"
    paths = [root / "RLinf", scripts / "sft_collection", evaluation / "reasoning25k"]
    if n > 4:
        paths.append(evaluation / f"reasoning25k_objects{n}")
    sys.path[:0] = list(map(str, paths))
    isaac.install(n)
    from rlinf.envs.infinigen.infinigen_env import InfinigenEnv
    from rlinf.models import get_model
    from v2_worker import preflight

    args.out.mkdir(parents=True, exist_ok=False)
    cfg = configure(args.scene, args.out.resolve(), args.checkpoint.resolve())
    model = get_model(cfg.rollout.model)
    model.requires_grad_(False).eval().to("cuda:0")
    env = InfinigenEnv(cfg.env.eval, 4, 0, 1, None)
    counts = defaultdict(Counter)
    try:
        preflight(env)
        info = env.v2_call("static_info")
        with (args.out / "results.jsonl").open("x") as output:
            for batch in groups(n, args.scene, dynamic=bool(args.plans)):
                moves = [plans[c["id"]] for c in batch] if args.plans else [None] * 4
                records = [read_reset(args.cases, c, i, n, moves[i]) for i, c in enumerate(batch)]
                parents = (
                    [read_reset(args.parents, c, i, 4) for i, c in enumerate(batch)] if n == 5 else []
                )
                for onset in (0, 8, 24) if args.plans else (0,):
                    obs, starts = reset(env, info, records, n, parents, bool(args.plans))
                    results = rollout(
                        env,
                        model,
                        cfg.env.eval.action_adapter.safety_guard,
                        records,
                        obs,
                        starts,
                        args.mode,
                        onset,
                        moves,
                    )
                    for case, (ok, reason, steps) in zip(batch, results, strict=True):
                        counts[case["subtype"], onset][reason] += 1
                        row = {
                            "case_id": case["id"],
                            "mode": args.mode,
                            "objects": n,
                            "track": "dynamic" if args.plans else "static",
                            "onset": onset,
                            "strict_success": ok,
                            "reason": reason,
                            "steps": steps,
                        }
                        print(json.dumps(row), file=output, flush=True)
    finally:
        env.close()
    for (task, onset), outcomes in counts.items():
        rate = outcomes["success"] / sum(outcomes.values())
        print(f"{task.upper()} onset={onset} success={rate:.1%} {dict(outcomes)}")


if __name__ == "__main__":
    main()
