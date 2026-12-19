"""Checkpoint save/load + logging helpers."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import torch


def save_checkpoint(model, optimizer, cfg, step: int, best_val: float, out_dir: str | Path, tag: str = "ckpt"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from .config import config_to_dict

    path = out_dir / f"{tag}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "model_cfg": config_to_dict(cfg)["model"],
            "train_cfg": config_to_dict(cfg)["train"],
            "step": step,
            "best_val": best_val,
        },
        path,
    )
    (out_dir / "best.json").write_text(json.dumps({"step": step, "val": best_val}))
    return path


def load_checkpoint(path: str | Path, map_location: str = "cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    return ckpt


class CSVLogger:
    """Append-only CSV of every eval. Cheap alternative to W&B when offline."""

    FIELDS = ["iter", "train_loss", "val_loss", "lr", "tokens", "tok_per_s", "elapsed_s"]

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.DictWriter(f, self.FIELDS).writeheader()

    def log(self, **row):
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, self.FIELDS).writerow({k: row.get(k, "") for k in self.FIELDS})


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0
