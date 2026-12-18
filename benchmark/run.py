"""Prepare or evaluate the original spatial grasping benchmark, one scene at a time."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from .tasks import ASSET_IDS, SCENES, groups


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="SpatialAct-Bench-Assets root")
    parser.add_argument("--scene", choices=SCENES, default=SCENES[0])
    parser.add_argument("--objects", type=int, choices=(4, 5, 6), default=4)
    parser.add_argument("--track", choices=("static", "dynamic"), default="static")
    parser.add_argument("--checkpoint", type=Path, help="Directory containing model.safetensors")
    parser.add_argument("--mode", choices=("baseline", "point", "vector", "eraser"))
    parser.add_argument("--cache", type=Path, default=Path("layout-cache"))
    parser.add_argument("--out", type=Path, help="New run directory")
    parser.add_argument("--batches", type=int, help="Limit to the first N batches of four")
    parser.add_argument("--cases", type=Path, help="Replay an existing flat directory of frozen cases")
    parser.add_argument(
        "--parents", type=Path, help="Original four-object cases for --cases with five objects"
    )
    parser.add_argument("--plans", type=Path, help="Optional original plans_variable.json for --cases")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--check", action="store_true", help="Verify local inputs without launching Isaac"
    )
    action.add_argument(
        "--prepare-only", action="store_true", help="Build the layout cache without a policy"
    )
    args = parser.parse_args()
    if (args.track == "dynamic" or args.plans) and args.objects == 6:
        parser.error("Dynamic A uses four or five objects")
    if args.plans:
        args.track = "dynamic"
    if args.cases and args.objects == 5 and not args.parents:
        parser.error("Archived five-object cases require --parents")
    if args.plans and not args.cases:
        parser.error("--plans requires --cases and --track dynamic")
    if args.batches is not None and args.batches < 1:
        parser.error("--batches must be positive")
    if not args.check and not args.out:
        parser.error("Choose a new --out directory")
    if not (args.check or args.prepare_only) and not (args.checkpoint and args.mode):
        parser.error("Evaluation needs both --checkpoint and --mode")
    return args


def check_files(args):
    assets = args.assets.resolve()
    metadata = assets / "spab_objects_v1.json"
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing {metadata}. See the asset download instructions in README.md.")
    objects = {obj["object_id"]: obj for obj in json.loads(metadata.read_text())["assets"]}
    paths = [assets / "scene" / args.scene / "scene.usdc"]
    paths.extend(assets / objects[uid]["geometry"]["usd_path"] for uid in ASSET_IDS)
    if args.checkpoint:
        paths.extend(
            [args.checkpoint / "model.safetensors", args.checkpoint / "assets/droid/norm_stats.json"]
        )
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty file: {path}")
        with path.open("rb") as file:
            if file.read(64).startswith(b"version https://git-lfs.github.com/"):
                raise ValueError(f"Git LFS pointer in place of actual contents: {path}")
    print(f"Verified {len(paths)} input files for {args.scene}.")


def main():
    args = arguments()
    check_files(args)
    if args.check:
        return
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from .layouts.build import prepare, read_reset, reset
    from .layouts.motion import motion
    from .rollout import rollout
    from .sim.geometry import preflight
    from .sim.session import Session

    n, dynamic = args.objects, args.track == "dynamic"
    plans = json.loads(args.plans.read_text())[str(n)] if args.plans else None
    args.out.mkdir(parents=True, exist_ok=False)
    env = Session(args.scene, args.assets.resolve(), args.out.resolve())
    counts = defaultdict(Counter)
    try:
        preflight(env)
        info = env.v2_call("static_info")
        if len(info) != 4 or any(len(row["slots"]) != 32 for row in info):
            raise RuntimeError("Expected four environments with 16 assets and two copies per asset")
        if not args.prepare_only:
            from sft.policy import Policy

            model = Policy(args.checkpoint, args.mode)
        for index, batch in enumerate(groups(n, args.scene, dynamic)):
            if args.batches and index >= args.batches:
                break
            parents = None
            if n == 5:
                parents = (
                    [read_reset(args.parents, c, i, 4) for i, c in enumerate(batch)]
                    if args.cases
                    else prepare(env, info, batch, 4, args.cache)
                )
            moves = [plans[c["id"]] for c in batch] if plans else [None] * 4
            records = (
                [read_reset(args.cases, c, i, n, moves[i]) for i, c in enumerate(batch)]
                if args.cases
                else prepare(env, info, batch, n, args.cache, parents)
            )
            if dynamic and not plans:
                moves = [motion(r) for r in records]
            if args.prepare_only:
                print(f"Prepared {batch[0]['id']} and three paired slots", flush=True)
                continue
            for onset in (0, 8, 24) if dynamic else (0,):
                obs, starts = reset(env, info, records, n, parents, dynamic)
                results = rollout(env, model, records, obs, starts, args.mode, onset, moves)
                with (args.out / "results.jsonl").open("a") as output:
                    for case, (ok, reason, steps) in zip(batch, results, strict=True):
                        counts[case["subtype"], onset][reason] += 1
                        row = {
                            "case_id": case["id"],
                            "mode": args.mode,
                            "objects": n,
                            "track": args.track,
                            "onset": onset,
                            "strict_success": ok,
                            "reason": reason,
                            "steps": steps,
                        }
                        print(json.dumps(row), file=output)
        for (task, onset), outcomes in counts.items():
            rate = outcomes["success"] / sum(outcomes.values())
            print(f"{task.upper()} onset={onset} success={rate:.1%} {dict(outcomes)}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
