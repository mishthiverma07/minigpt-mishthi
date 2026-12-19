"""Data pipeline: raw text -> token ids -> memory-mapped uint16 shards -> batches.

Why shards? Tokenising on every step is wasteful. Week 2
deliverable: run `scripts/prepare_data.py` once, then every training run reads
`.bin` files with np.memmap -- instant startup, tiny RAM footprint.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

DTYPE = np.uint16  # vocab must be < 65536 for this; true for all configs in this project


def prepare_shards(
    text: str,
    tokenizer,
    out_dir: str | Path,
    val_frac: float = 0.01,
    name: str = "train",
) -> tuple[int, int]:
    """Tokenise `text`, split off a validation tail, write <name>.bin / val.bin."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = np.array(tokenizer.encode(text), dtype=DTYPE)
    n_val = max(1, int(len(ids) * val_frac))
    train_ids, val_ids = ids[:-n_val], ids[-n_val:]

    train_ids.tofile(out_dir / f"{name}.bin")
    val_ids.tofile(out_dir / "val.bin")
    (out_dir / "meta.json").write_text(
        f'{{"vocab_size": {tokenizer.vocab_size}, "train_tokens": {len(train_ids)}, '
        f'"val_tokens": {len(val_ids)}, "tokenizer": "{getattr(tokenizer, "kind", "unknown")}"}}'
    )
    return len(train_ids), len(val_ids)


def load_tokens(data_dir: str | Path, split: str) -> np.memmap:
    path = Path(data_dir) / ("train.bin" if split == "train" else "val.bin")
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run:  python -m scripts.prepare_data --help"
        )
    return np.memmap(path, dtype=DTYPE, mode="r")


def get_batch(
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: str,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` random windows of length block_size; y is x shifted by one.

    Each sample is a next-token-prediction task: x = [t0..tT-1], y = [t1..tT].
    """
    if len(data) <= block_size + 1:
        raise ValueError(f"dataset too small ({len(data)} tokens) for block_size={block_size}")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if device.startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits: dict[str, np.memmap], cfg, device: str) -> dict[str, float]:
    """Average loss over `eval_iters` random batches per split. Model goes to eval mode."""
    model.eval()
    out = {}
    for split, data in splits.items():
        losses = torch.zeros(cfg.train.eval_iters)
        for k in range(cfg.train.eval_iters):
            x, y = get_batch(data, cfg.train.batch_size, cfg.model.block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def corpus_stats(text: str) -> dict:
    """Cheap numbers mentees should report in Week 1: chars vs tokens vs bytes."""
    return {
        "chars": len(text),
        "words": len(text.split()),
        "unique_chars": len(set(text)),
        "bytes_utf8": len(text.encode("utf-8")),
    }
