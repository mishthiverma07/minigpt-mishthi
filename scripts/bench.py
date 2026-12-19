"""Week 3 workshop: measure which parts of the model cost what.

    python -m scripts.bench --config configs/tiny_tinystories.yaml --runs 20
    python -m scripts.bench --config configs/tiny_tinystories.yaml --kv-cache   # after implementing it

Reports:
  * forward-only vs forward+backward time per step
  * analytic FLOPs (6ND rule) vs measured tokens/sec -> "MFU" (model FLOPs utilisation)
  * memory: peak CUDA alloc if on GPU, RSS on CPU
This table is a required figure in your final report.
"""
from __future__ import annotations

import argparse
import time

import torch

from minigpt.config import describe, load_config, pick_device
from minigpt.model import build_model


def measure(model, x, y, runs: int, backward: bool, device: str) -> float:
    for _ in range(3):  # warmup
        if backward:
            _, loss = model(x, y)
            loss.backward()
            model.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():
                model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        if backward:
            _, loss = model(x, y)
            loss.backward()
            model.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():
                model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(args.device or cfg.train.device)
    cfg.model.vocab_size = cfg.model.vocab_size or 4096
    model = build_model(cfg.model).to(device)

    B, T = cfg.train.batch_size, cfg.model.block_size
    x = torch.randint(0, cfg.model.vocab_size, (B, T), device=device)
    y = torch.randint(0, cfg.model.vocab_size, (B, T), device=device)

    print(describe(cfg))
    print(f"device={device} batch={B} ctx={T} | params={model.n_params()/1e6:.3f}M")

    fwd = measure(model, x, y, args.runs, backward=False, device=device)
    fwdbwd = measure(model, x, y, args.runs, backward=True, device=device)
    tokens = B * T

    flops_fwd = 2 * model.n_params() * tokens
    flops_step = 3 * flops_fwd  # fwd + bwd ~= 3x fwd
    mfu = flops_step / fwdbwd / _peak_flops(device)

    print(f"\n{'phase':<12}{'sec/step':>12}{'tok/s':>12}{'TFLOP/s':>12}")
    print(f"{'forward':<12}{fwd:12.4f}{tokens/fwd:12.0f}{flops_fwd/fwd/1e12:12.3f}")
    print(f"{'fwd+bwd':<12}{fwdbwd:12.4f}{tokens/fwdbwd:12.0f}{flops_step/fwdbwd/1e12:12.3f}")
    print(f"\nMFU (approx): {mfu*100:.1f}%   [>20% on a small GPU is a good result]")
    if device == "cuda":
        print(f"peak CUDA mem: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print(
        "\nTry: (a) block_size 256 -> 512, (b) n_embd 192 -> 384, (c) batch 16 -> 32.\n"
        "Predict the change in tok/s BEFORE you run it, then check. That is the exercise."
    )


def _peak_flops(device: str) -> float:
    """Rough bf16 tensor-core peak by GPU name; returns inf-safe fallback."""
    if device != "cuda":
        return 5e11  # a guess for a modern x86 core-count CPU in bf16; label it as estimate
    name = torch.cuda.get_device_name(0).lower()
    table = {
        "h100": 990e12, "a100": 312e12, "l4": 121e12, "t4": 65e12,
        "v100": 125e12, "4090": 165e12, "3090": 71e12, "a10": 125e12,
    }
    for k, v in table.items():
        if k in name:
            return v
    return 100e12


if __name__ == "__main__":
    main()
