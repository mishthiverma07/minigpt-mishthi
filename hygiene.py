import json, hashlib, time
from pathlib import Path
import numpy as np
from datasets import load_dataset
from minigpt.tokenizer import BPETokenizer
from minigpt.data import corpus_stats

OUT = Path("data/tinystories_4k")
tok = BPETokenizer.from_file(OUT / "tokenizer.json")

ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
docs, chars, limit = [], 0, int(20 * 1024 * 1024 * 0.98)
for ex in ds:
    t = ex["text"]
    docs.append(t if t.endswith("\n") else t + "\n")
    chars += len(t)
    if chars >= limit: break
print("stories:", len(docs))

h = [hashlib.md5(d.encode()).hexdigest() for d in docs]
n_dup = len(h) - len(set(h))
print("duplicate docs:", n_dup, "rate: %.3f%%" % (100 * n_dup / len(docs)))

n_val_docs = max(1, int(len(docs) * 0.01))
train_docs, val_docs = docs[:-n_val_docs], docs[-n_val_docs:]
train_text, val_text = "".join(train_docs), "".join(val_docs)

span_total = span_hit = 0
docs_with_hit = set()
for k, d in enumerate(val_docs):
    for s in range(0, len(d) - 40, 40):
        span_total += 1
        if d[s:s+40] in train_text:
            span_hit += 1; docs_with_hit.add(k)
train_hashes = set(h[:-n_val_docs])
exact_overlap = sum(1 for x in h[-n_val_docs:] if x in train_hashes)
print(f"val docs: {len(val_docs)} | exact-duplicate val docs found in train: {exact_overlap}")
print(f"40-char spans checked: {span_total} | found in train: {span_hit} | val docs with >=1 hit: {len(docs_with_hit)}")

t0 = time.time()
tr = np.array(tok.encode(train_text), dtype=np.uint16)
va = np.array(tok.encode(val_text), dtype=np.uint16)
tr.tofile(OUT / "train.bin"); va.tofile(OUT / "val.bin")
print("encode time: %.1fs" % (time.time() - t0))

full = "".join(docs)
meta = dict(corpus_stats(full))
meta.update(vocab_size=tok.vocab_size, tokenizer="bpe", train_tokens=int(len(tr)), val_tokens=int(len(va)),
            n_stories=len(docs), n_val_stories=len(val_docs), split="document-level (last 1% of stories)",
            duplicate_docs=n_dup, exact_dup_val_in_train=exact_overlap,
            leak_spans_checked=span_total, leak_spans_found=span_hit,
            tokenizer_trained_on="first 5M chars of train corpus")
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
