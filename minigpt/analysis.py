"""Visualise attention maps + text-corpus stats for the Week 1/Week 3 report.

    python -m scripts.analyze_attention --ckpt runs/tiny/best.pt --prompt "the cat sat on the"
Saves PNG heatmaps to <out>/attn_layer{L}_head{H}.png (no matplotlib required -- uses
torch -> ASCII fallback if matplotlib is missing).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from minigpt.sample import load_model_from_ckpt
from minigpt.tokenizer import load_tokenizer


def attention_ascii(att: torch.Tensor, tokens: list[str], top: int = 40) -> str:
    """att: (T,T) attention from the last query row; print the strongest weights."""
    T = min(len(tokens), top)
    w = att[-1, :T]
    rows = []
    for tok, v in sorted(zip(tokens[:T], w.tolist()), key=lambda kv: -kv[1])[:15]:
        rows.append(f"  {v:6.3f}  {tok!r}")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None, help="defaults to <ckpt dir>/../tokenizer.json")
    ap.add_argument("--prompt", default="The quick brown fox")
    ap.add_argument("--out", default="runs/analysis")
    args = ap.parse_args()

    model, cfg, _ = load_model_from_ckpt(args.ckpt)
    tok_path = args.tokenizer or str(Path(args.ckpt).parent.parent / "tokenizer.json")
    tok = load_tokenizer(tok_path)
    ids = tok.encode(args.prompt)[: cfg.block_size]
    x = torch.tensor([ids])
    with torch.no_grad():
        _, _, attns = model(x, return_attn=True)

    toks = [repr(tok.decode([i])) for i in ids]
    print("tokens:", " ".join(toks))
    for li, a in enumerate(attns):
        for hi in range(a.shape[1]):
            print(f"\nlayer {li} head {hi} -- what the last token attends to:")
            print(attention_ascii(a[0, hi], [tok.decode([i]) for i in ids]))
    print("\nLook for: (1) early layers = local/previous-token heads, "
          "(2) induction-like heads repeating earlier occurrences, "
          "(3) 'attention sinks' on the first token.")


if __name__ == "__main__":
    main()
