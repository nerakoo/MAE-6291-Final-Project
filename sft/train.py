"""Full-parameter π0.5 SFT on one device with gradient accumulation."""

import argparse
import math
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_model
from torch.utils.data import DataLoader

from .data import Windows
from .inputs import MODES
from .policy import load_policy, observation


def learning_rate(step, mode):
    warmup, peak, floor = 300, 1e-5, 1e-6
    decay = 30000 if mode in ("baseline", "eraser") else 25000
    if step < warmup:
        return peak * (step + 1) / (warmup + 1)
    progress = min(1, (step - warmup) / (decay - warmup))
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2


def batches(dataset, batch_size):
    if len(dataset) < batch_size:
        raise ValueError("Too few complete action windows for one microbatch")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    while True:
        yield from loader


def train(model, stream, args, device):
    model.train()
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(
        model.parameters(), betas=(0.9, 0.95), weight_decay=1e-10, foreach=False
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for step in range(args.steps):
        optimizer.param_groups[0]["lr"] = learning_rate(step, args.mode)
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for _ in range(args.accumulate):
            batch = next(stream)
            obs = observation(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                error = model(obs, batch["actions"].to(device))
                loss = error[..., :8].float().mean() / args.accumulate
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0:
            print(f"step={step + 1} loss={total.item():.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=64)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.accumulate) < 1:
        parser.error("Steps, batch size and accumulation must be positive")
    if args.out.exists():
        parser.error("Choose a new output directory")

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stats, tokenizer = load_policy(args.base, device)
    dataset = Windows(args.data, args.mode, stats, tokenizer, args.split)
    train(model, batches(dataset, args.batch_size), args, device)
    args.out.mkdir(parents=True)
    save_model(model, str(args.out / "model.safetensors"))
    norm = "assets/droid/norm_stats.json"
    (args.out / norm).parent.mkdir(parents=True)
    shutil.copyfile(args.base / norm, args.out / norm)


if __name__ == "__main__":
    main()
