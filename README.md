# From Reasoning to Action

MAE 6291 final project by Nerako Li and Jingshuo Li.

How should a high-level agent (System 2) tell an action policy (System 1) which object to grasp? We compare four communication interfaces on the same tabletop tasks with π0.5.

## Benchmark

The runner builds the original Isaac Sim scenes, plans layouts and evaluates four parallel episodes at a time. It includes the project-specific simulator, reset checks, motion planner and grasp scorer. No private checkout, precomputed case directory or Slurm launcher is required.

| Track | Objects | Conditions |
| --- | --- | --- |
| Static | 4, 5, 6 | A named category, B0 leftmost, B1 rightmost, C1 nearest to a reference, C2 farthest from a reference, D between two references |
| Dynamic | 4, 5 | A on matched layouts, stationary or sliding from step 8 or 24 |

Each condition covers 128 cases across four scenes, with 16 target categories. Run this from the repository root with standard Python to check the case schedule and target balance. It does not load a policy or start Isaac Sim.

```bash
python -m benchmark.tasks
```

### Environment

Closed-loop runs require Linux, Python 3.11, an NVIDIA GPU suitable for Isaac Sim rendering and enough memory for the policy. Use the [Isaac Sim 5.1 binary distribution](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html). The project uses [Isaac Lab 0.48.8](https://github.com/RLinf/IsaacLab/tree/4246b6b4f4a3e74ee20e002ed7536b1c788d39f4) and the [OpenPI PyTorch backend](https://github.com/Physical-Intelligence/openpi/tree/c5dc4b9296a1a4739bf52828f28a579f12dce763). The commands below assume Bash, Git and [uv](https://docs.astral.sh/uv/).

```bash
export ISAAC_PATH=/absolute/path/to/isaac-sim
export DEPS="$HOME/mae6291-deps"
mkdir -p "$DEPS"
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Physical-Intelligence/openpi.git "$DEPS/openpi"
git -C "$DEPS/openpi" checkout c5dc4b9296a1a4739bf52828f28a579f12dce763
git clone https://github.com/RLinf/IsaacLab.git "$DEPS/IsaacLab"
git -C "$DEPS/IsaacLab" checkout 4246b6b4f4a3e74ee20e002ed7536b1c788d39f4

(cd "$DEPS/openpi" && GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11 --frozen --no-dev)
source "$DEPS/openpi/.venv/bin/activate"
uv pip install setuptools wheel toml scipy av pyarrow pyyaml 'huggingface_hub>=0.34,<1' \
    'transformers==4.53.2' 'numpy<2' 'torch==2.7.1' 'torchvision==0.22.1'
uv pip install --no-build-isolation -e "$DEPS/IsaacLab/source/isaaclab" \
    'transformers==4.53.2' 'torch==2.7.1' 'numpy<2'
cp -r "$DEPS/openpi/src/openpi/models_pytorch/transformers_replace/." \
    "$VIRTUAL_ENV/lib/python3.11/site-packages/transformers/"
source "$ISAAC_PATH/setup_conda_env.sh"
```

In a new shell, set the two paths and source the OpenPI virtual environment and the [Isaac Sim environment script](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/binaries_installation.html) again. The first policy load also downloads the PaliGemma tokenizer. The original cluster ran PyTorch 2.6.0. This installation uses the version pinned by upstream OpenPI.

### Assets and checkpoints

Request access to [SpatialAct-Bench-Assets](https://huggingface.co/datasets/nerako/SpatialAct-Bench-Assets) first. The authors review requests manually. After approval, authenticate with `hf auth login`. Keep each USD's textures and materials together. Training demonstrations are unnecessary for evaluation.

| Mode | 25k checkpoint on Hugging Face | Input on a cue step |
| --- | --- | --- |
| `baseline` | [Baseline](https://huggingface.co/nerako/pi05-agentic-vla-sft-checkpoints/tree/main/baseline/step-25000) | Original instruction and both original views |
| `point` | [Target point](https://huggingface.co/nerako/pi05-agentic-vla-sft-checkpoints/tree/main/target-point/step-25000) | Target center in each camera as normalized image coordinates, or `unavailable` |
| `vector` | [Gripper-to-target vector](https://huggingface.co/nerako/pi05-agentic-vla-sft-checkpoints/tree/main/gripper-to-target-vector/step-25000) | TCP-to-target XYZ offset in robot base coordinates and distance in centimeters |
| `eraser` | [Eraser](https://huggingface.co/nerako/pi05-agentic-vla-sft-checkpoints/tree/main/eraser-comparison/eraser/step-25000) | External view rerendered with distractors hidden, original wrist view and fixed instruction |

Download the benchmark subset and one policy. Change `MODE` to select another checkpoint.

```bash
export ASSETS="$DEPS/spatialact"
export MODE=eraser
CKPT=$(python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
from benchmark.tasks import ASSET_IDS, SCENES

snapshot_download("nerako/SpatialAct-Bench-Assets", repo_type="dataset",
    local_dir=os.environ["ASSETS"],
    allow_patterns=["spab_objects_v1.json", "LICENSE", "provenance/*"]
        + [f"assets/{uid}/*" for uid in ASSET_IDS]
        + [f"scene/{scene}/*" for scene in SCENES])
folder = {"baseline": "baseline", "point": "target-point",
          "vector": "gripper-to-target-vector", "eraser": "eraser-comparison/eraser"}[os.environ["MODE"]]
prefix = folder + "/step-25000"
weights = snapshot_download("nerako/pi05-agentic-vla-sft-checkpoints",
    allow_patterns=[f"{prefix}/{p}" for p in ("model.safetensors", "assets/droid/norm_stats.json",
                                             "training_config.json", "README.md")])
print(Path(weights) / prefix)
PY
)
export CKPT
```

### Run

The first command checks the input files without starting Isaac. The second runs four episodes with a policy. The last command evaluates all three motion conditions for one scene.

```bash
python -m benchmark.run --assets "$ASSETS" --checkpoint "$CKPT" --check
python -m benchmark.run --assets "$ASSETS" --checkpoint "$CKPT" --mode "$MODE" \
    --scene seed_86 --objects 4 --batches 1 --out "runs/$MODE-smoke"
python -m benchmark.run --assets "$ASSETS" --checkpoint "$CKPT" --mode "$MODE" \
    --scene seed_86 --objects 5 --track dynamic --out "runs/$MODE-dynamic5-seed86"
```

For the full matrix, omit `--batches` and repeat with `--scene` set to `seed_86`, `seed_7986`, `seed_8473` and `seed_7944`. Use a new output directory per run. The default track is `static`. Use `--prepare-only` without a checkpoint or mode to build layouts in Isaac Sim before loading a policy.

Keep the same `--cache` directory (default `layout-cache/`) across modes and tracks. The first run plans and validates layouts before inference. Five-object cases build on four-object resets. Six-object cases use independent seeds. Dynamic trials restore the same poses and replay the same 4, 5 or 6 cm path at both onsets. The generator preserves case IDs, prompts and seeds. Physics and rendering differences can change which candidates pass settlement checks. For exact historical inputs, `--cases`, `--parents` and `--plans` accept archived snapshots and motion plans.

The control rate is 15 Hz. Every eight steps the policy predicts 15 controls and executes the first eight. At steps 0, 32, 64, … simulator annotations or a rerender supply the selected cue. Intervening queries use current raw images and the original instruction. The policy only receives the two images, seven measured joints, gripper state and text.

Success requires the native contact and lift test within 240 steps, including step 240. The action guard, a measured joint jump above 0.12 rad or a distractor displacement above 3 cm overrides success. The runner writes one outcome per case and condition to `results.jsonl`. Compare policies on matching case IDs, object counts, tracks and motion onsets.

## Supervised fine-tuning

SFT uses the OpenPI environment and Transformers replacement above. It does not require Isaac Sim or scene assets. Restore [Stage 2 part 1](https://huggingface.co/datasets/nerako/Spatial-Reasoning-VLA-SFT) and [part 2](https://huggingface.co/datasets/nerako/Spatial-Reasoning-VLA-SFT-Stage2-Part2) together using the dataset card. Put the [base policy](https://huggingface.co/JSLdr/pi05-droid-jointpos-agentic-vla-v2) in `./base` with `model.safetensors` and `assets/droid/norm_stats.json`.

```bash
python -m sft.train --data ./stage2 --base ./base --mode eraser \
    --steps 25000 --batch-size 1 --accumulate 64 --out ./runs/eraser
```

The loader keeps complete 15-action windows inside each episode. The first eight frames of each 32-frame block use their own current cue. Joint targets share the measured pose at the start of the window. Gripper commands stay absolute.

The compact trainer uses single-device gradient accumulation and saves final weights and DROID statistics. The original training was distributed. Pass `--split split.json` with a `train` array of episode IDs or `splits.train.episode_indices` to reuse a fixed split. Otherwise, the loader holds out approximately 10% by scene and object arrangement. This fallback differs from the original split.

The environment under `benchmark/sim/` adapts the project's RLinf-based Isaac Sim implementation for standalone evaluation. See the bundled [license](benchmark/sim/LICENSE). Assets, checkpoints and demonstrations retain the terms on their respective Hugging Face pages.
