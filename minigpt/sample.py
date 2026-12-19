"""Sampling / evaluation utilities: perplexity on held-out text, top-k/top-p, timing.

    python -m scripts.sample --ckpt runs/tiny/best.pt --prompt "Once upon a time" --tokens 200
    python -m scripts.eval   --ckpt runs/tiny/best.pt --text-file data/eval_prompts.txt
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from minigpt.config import ModelConfig
from minigpt.model import build_model


@torch.no_grad()
def sample_text(model, tokenizer, prompt: str = "", max_new_tokens: int = 200, device: str = "cpu",
                temperature: float = 0.8, top_k: int | None = 40, top_p: float | None = None,
                seed: int | None = None) -> str:
    if seed is not None:
        torch.manual_seed(seed)
    ids = tokenizer.encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    model = model.to(device)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p)
    return tokenizer.decode(out[0].tolist())


@torch.no_grad()
def perplexity(model, tokenizer, text: str, device: str = "cpu", block_size: int = 256) -> float:
    """Bits-per-token AS WELL AS perplexity -- bits/token is comparable across tokenizers."""
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long, device=device)
    if len(ids) <= 1:
        return float("nan")
    nll_total, n_pred = 0.0, 0
    for start in range(0, len(ids) - 1, block_size):
        chunk = ids[start : start + block_size + 1]
        if len(chunk) < 2:
            break
        x, y = chunk[:-1].unsqueeze(0), chunk[1:].unsqueeze(0)
        logits, _ = model(x)
        nll_total += F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        n_pred += y.numel()
    return math.exp(nll_total / n_pred)


def bits_per_token(val_loss: float) -> float:
    """val_loss in nats -> bits per token. Report this, not just perplexity."""
    return val_loss / math.log(2)


def load_model_from_ckpt(ckpt_path: str, device: str = "cpu"):
    from minigpt.checkpoint import load_checkpoint

    ckpt = load_checkpoint(ckpt_path, map_location=device)
    cfg = ModelConfig(**ckpt["model_cfg"])
    model = build_model(cfg)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.to(device).eval()
    return model, cfg, ckpt
