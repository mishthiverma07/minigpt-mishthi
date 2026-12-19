"""Week 3/4: run an ablation sweep and collect one results table.

    python -m scripts.sweep --config configs/nano_char.yaml \
        --grid model.n_embd=64,96,128 --grid model.n_layer=2,4 \
        --max-iters 300 --runs 1

Writes sweeps/<name>/results.csv with one row per configuration:
config_id, params, val_loss, bits_per_token, minutes, tokens_seen.
This CSV *is* your Week 3 deliverable table (and the appendix of your report).

Rules of the game (put this in your report):
  * change ONE axis per sweep
  * fix the seed, epochs/tokens and tokenizer across arms
  * report bits/token, not just loss -- it is comparable across tokenizers
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import time
from pathlib import Path

from minigpt.config import load_config
from minigpt.sample import bits_per_token
from minigpt.train import train


def parse_grid(items: list[str]) -> dict[str, list[str]]:
    grid = {}
    for item in items:
        key, values = item.split("=", 1)
        grid[key] = values.split(",")
    return grid


def set_nested(cfg, dotted: str, raw: str):
    section, field = dotted.split(".", 1)
    sub = getattr(cfg, section)
    current = getattr(sub, field)
    setattr(sub, field, type(current)(raw) if not isinstance(current, bool) else raw.lower() in ("1", "true"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--grid", action="append", default=[], help="dotted.field=v1,v2 (repeatable)")
    ap.add_argument("--max-iters", type=int, default=300)
    ap.add_argument("--out", default="sweeps")
    args = ap.parse_args()

    base = load_config(args.config)
    grid = parse_grid(args.grid) or {"model.n_embd": ["64"]}
    keys = list(grid)
    out_dir = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    total = 1
    for v in grid.values():
        total *= len(v)
    print(f"sweeping {total} configurations over {keys}")

    for i, combo in enumerate(itertools.product(*grid.values())):
        cfg = copy.deepcopy(base)
        for k, val in zip(keys, combo):
            set_nested(cfg, k, val)
        cfg.train.max_iters = args.max_iters
        cfg.train.out_dir = str(out_dir / f"run{i:02d}")
        cfg.train.eval_interval = max(args.max_iters // 2, 1)
        print(f"\n===== run {i+1}/{total}: {dict(zip(keys, combo))} =====")
        res = train(cfg)
        from minigpt.model import build_model

        n_params = build_model(cfg.model).n_params()
        rows.append(
            {
                "config_id": f"run{i:02d}",
                **{k: v for k, v in zip(keys, combo)},
                "params_M": round(n_params / 1e6, 3),
                "val_loss": round(res["best_val"], 4),
                "bits_per_token": round(bits_per_token(res["best_val"]), 4),
                "tokens_seen": res["tokens_seen"],
                "minutes": round(res["minutes"], 2),
            }
        )

    path = out_dir / "results.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {path}")
    for r in sorted(rows, key=lambda r: r["val_loss"]):
        print(f"  {r['config_id']}  val={r['val_loss']:.4f}  bpw={r['bits_per_token']:.3f}  {r}")


if __name__ == "__main__":
    main()
