# From Reasoning to Action

MAE 6291 final project by Nerako Li and Jingshuo Li.

We study how a high-level agent (System 2) can communicate a target to a vision-language-action policy (System 1). This repository contains the π0.5 training code and a compact replay runner for our original Isaac Sim spatial grasping benchmark.

## Interfaces

All four policies observe the current external and wrist RGB images and the measured seven arm joints and gripper state. At 15 Hz, the policy predicts 15 actions every eight control steps. It executes the first eight. At steps 0, 32, 64, … the selected interface supplies a fresh cue.

| Mode | Input on a cue step |
| --- | --- |
| `baseline` | Original instruction and both original images |
| `point` | Target center in each camera, prepended to the instruction as normalized image coordinates. Invalid projections use `unavailable`. |
| `vector` | Gripper-to-target offset in robot base XYZ and distance in centimeters, prepended to the instruction |
| `eraser` | External view rerendered with distractors hidden, original wrist view and the fixed target-only instruction |

Every intervening query uses the original instruction and current unedited images. The benchmark derives the cues from simulator annotations and rendering. The policy receives only the two images, state and text.

## Supervised fine-tuning

Run from the repository root in a Python 3.11 environment with the [OpenPI PyTorch setup](https://github.com/Physical-Intelligence/openpi/tree/c5dc4b9296a1a4739bf52828f28a579f12dce763#pytorch-support), including its Transformers replacement. Install `av`, `pyarrow`, `numpy` and `safetensors` in the same environment.

1. Restore both [Stage 2 part 1](https://huggingface.co/datasets/nerako/Spatial-Reasoning-VLA-SFT) and [part 2](https://huggingface.co/datasets/nerako/Spatial-Reasoning-VLA-SFT-Stage2-Part2) together using the dataset's restore instructions. The merged root contains `meta/`, `annotations/`, `data/` and `videos/`.
2. Place the [base checkpoint](https://huggingface.co/JSLdr/pi05-droid-jointpos-agentic-vla-v2) in `./base` with `model.safetensors` and `assets/droid/norm_stats.json`.
3. Choose one interface and a new output directory.

```bash
python -m sft.train --data ./stage2 --base ./base --mode eraser \
    --steps 25000 --batch-size 1 --accumulate 64 --out ./runs/eraser
```

The loader keeps complete 15-action windows within each episode. The first eight frames of each 32-frame training block use their own current cue. All seven joint targets are relative to the measured pose at the start of the window. The gripper command stays absolute.

The compact trainer uses one device and gradient accumulation. It saves final weights and DROID statistics. The original runs used distributed training. Supply `--split split.json` for a fixed training split with `{"train": [0, 1, ...]}` or `splits.train.episode_indices`. Without this file, a deterministic hash of scene and object arrangement holds out approximately 10% of the data. This fallback differs from the experiment split.

## Original benchmark

Run the case generator with standard Python to verify task counts and target balance.

```bash
python -m benchmark.tasks
```

| Track | Objects | Tasks and conditions |
| --- | --- | --- |
| Static | 4, 5, 6 | A named category, B0 leftmost, B1 rightmost, C1 nearest to a reference, C2 farthest from a reference, D between two references |
| Dynamic | 4, 5 | A on matched layouts, stationary or sliding from step 8 or 24 |

Each condition has 128 scheduled cases across `seed_86`, `seed_7986`, `seed_8473` and `seed_7944`. The original 16 assets, three instruction variants per task, batch order and noise seeds are preserved. Spatial relations use projected centers in the external image. Dynamic trials restore the recorded poses before each condition and replay the same 4, 5 or 6 cm path over four control steps.

### Closed-loop replay

The runner depends on the project's **native V2 runtime** with Isaac Sim, Isaac Lab, the RLinf Infinigen environment, `scripts/sft_collection` and the object-count adapters under `scripts/checkpoint_eval`. Run it inside that environment with one visible device and the original `SPATIAL_SFT_ASSETS` and `SPATIAL_SFT_DATA` settings. The runtime, [scene and object assets](https://huggingface.co/datasets/nerako/SpatialAct-Bench-Assets), [checkpoints](https://huggingface.co/nerako/pi05-agentic-vla-sft-checkpoints), reset snapshots and motion plans are external dependencies. This code-only release cannot replay the original scenes on its own.

Set `V2_ROOT` to the runtime checkout and `CKPT` to the matching checkpoint directory. Set `CASES4` to the original four-object `cases/` directory containing one `reset.json` per case. Use a fresh output directory for each run.

```bash
python -m benchmark.run --runtime "$V2_ROOT" --checkpoint "$CKPT" --mode eraser \
    --scene seed_86 --objects 4 --cases "$CASES4" --out ./runs/static4

python -m benchmark.run --runtime "$V2_ROOT" --checkpoint "$CKPT" --mode eraser \
    --scene seed_86 --objects 4 --cases "$CASES4" --plans ./plans_variable.json \
    --out ./runs/dynamic4
```

Repeat per scene and mode. For five objects, use the five-object cases and add `--parents "$CASES4"`. For six, use the six-object cases on the static track. A failed reset check stops the run. The runner never samples a replacement layout.

Success requires the native target-grasp signal within 240 steps, including step 240. An unsafe action, measured joint jump above 0.12 rad or distractor displacement above 3 cm takes precedence over success. Each run writes `results.jsonl` with one outcome per case and condition. Compare policies on matching case IDs, object counts, tracks and motion onsets.
