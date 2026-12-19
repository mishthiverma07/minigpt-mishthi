"""Sample from a checkpoint.

    python -m scripts.sample --ckpt runs/nano_char/last.pt --tokenizer data/shakespeare_char/tokenizer.json \
        --prompt "ROMEO:" --tokens 300 --temperature 0.8 --top-k 40

Week 3 exercise: sweep temperature / top-k / top-p and save ~5 samples per setting;
this becomes the "sampling study" section of your report.
"""
from __future__ import annotations

import argparse
import json

from minigpt.sample import bits_per_token, load_model_from_ckpt, perplexity, sample_text
from minigpt.tokenizer import load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--ppl-file", default=None, help="measure held-out perplexity on this text file")
    ap.add_argument("--json-out", default=None, help="append results to this jsonl file (Week 4 sweep)")
    args = ap.parse_args()

    model, cfg, ckpt = load_model_from_ckpt(args.ckpt)
    tok = load_tokenizer(args.tokenizer)
    print(f"checkpoint step={ckpt.get('step')} best_val={ckpt.get('best_val'):.4f}")

    results = []
    for i in range(args.n_samples):
        text = sample_text(
            model, tok, args.prompt, args.tokens, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p, seed=args.seed + i,
        )
        print(f"\n===== sample {i+1} (T={args.temperature} top_k={args.top_k} top_p={args.top_p}) =====")
        print(text)
        results.append({"sample": text, "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p})

    if args.ppl_file:
        held_out = open(args.ppl_file, encoding="utf-8").read()
        ppl = perplexity(model, tok, held_out, block_size=cfg.block_size)
        bits = bits_per_token(__import__("math").log(ppl))
        print(f"\nheld-out perplexity: {ppl:.2f} | {bits:.3f} bits/token")

    if args.json_out:
        with open(args.json_out, "a", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"appended {len(results)} rows to {args.json_out}")


if __name__ == "__main__":
    main()
