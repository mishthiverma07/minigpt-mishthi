"""Week 1 deliverable script: raw text -> tokenizer.json + train.bin / val.bin.

Examples
--------
# Shakespeare (works with the char tokenizer; tiny, fast)
python -m scripts.prepare_data --dataset shakespeare

# tiny local corpus (any .txt file/folder) with a BPE tokenizer
python -m scripts.prepare_data --text-file my_corpus.txt --tokenizer bpe --vocab-size 4096 \
    --out-dir data/mine

# TinyStories (needs: pip install datasets) -- the project default
python -m scripts.prepare_data --dataset tinystories --max-mb 20 --vocab-size 4096
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

from minigpt.data import corpus_stats, prepare_shards
from minigpt.tokenizer import BPETokenizer, CharTokenizer

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_shakespeare(cache_dir: Path) -> str:
    cache = cache_dir / "tinyshakespeare.txt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        print(f"downloading {SHAKESPEARE_URL}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, cache)
    return cache.read_text(encoding="utf-8")


def load_tinystories(max_mb: float | None = None) -> str:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(
            "TinyStories needs the `datasets` package:  pip install datasets\n"
            "Alternative: download a .txt from huggingface.co/datasets/roneneldan/TinyStories "
            "and pass --text-file."
        ) from e
    print("streaming roneneldan/TinyStories from the Hugging Face Hub ...")
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    parts, chars = [], 0
    limit = int(max_mb * 1024 * 1024 * 0.98) if max_mb else None
    for ex in ds:
        t = ex["text"]
        parts.append(t if t.endswith("\n") else t + "\n")
        chars += len(t)
        if limit and chars >= limit:
            break
    print(f"streamed {len(parts):,} stories / {chars/1e6:.1f} M chars")
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["shakespeare", "tinystories", "file"], default="shakespeare")
    ap.add_argument("--text-file", type=str, default=None, help="path to a .txt corpus (or folder of .txt)")
    ap.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    ap.add_argument("--vocab-size", type=int, default=4096, help="target vocab for BPE (char ignores it)")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--max-mb", type=float, default=None, help="cap corpus size in MB")
    ap.add_argument("--val-frac", type=float, default=0.01)
    args = ap.parse_args()

    t0 = time.time()
    if args.text_file:
        p = Path(args.text_file)
        text = "".join(f.read_text(encoding="utf-8") for f in sorted(p.rglob("*.txt"))) if p.is_dir() else p.read_text(encoding="utf-8")
        default_out = f"data/{p.stem}"
    elif args.dataset == "tinystories":
        text = load_tinystories(args.max_mb)
        default_out = "data/tinystories"
    else:
        text = load_shakespeare(Path("data/raw"))
        default_out = "data/shakespeare_char" if args.tokenizer == "char" else "data/shakespeare_bpe"

    if args.max_mb:
        text = text[: int(args.max_mb * 1024 * 1024)]

    out_dir = Path(args.out_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = corpus_stats(text)
    print("corpus:", json.dumps(stats))

    if args.tokenizer == "char":
        tok = CharTokenizer.train(text)
    else:
        print(f"training BPE with vocab_size={args.vocab_size} ... (this is the slow bit)")
        tok = BPETokenizer.train(text[: max(5_000_000, len(text) // 10)], vocab_size=args.vocab_size, verbose=True)

    tok.save(out_dir / "tokenizer.json")
    n_train, n_val = prepare_shards(text, tok, out_dir, val_frac=args.val_frac)

    ratio = stats["bytes_utf8"] / tok.vocab_size if tok.vocab_size else float("nan")
    print(f"tokenizer: {tok.kind} | vocab={tok.vocab_size}")
    print(f"tokens: train={n_train:,} val={n_val:,}")
    print(f"compression: {stats['bytes_utf8']/max(n_train+n_val,1):.2f} bytes/token "
          f"(higher is better; char-level is ~1.0)")
    print(f"wrote {out_dir}/tokenizer.json, train.bin, val.bin, meta.json in {time.time()-t0:.1f}s")
    print("\nNext:  python -m scripts.train --config configs/tiny_tinystories.yaml --dry-run")


if __name__ == "__main__":
    main()
