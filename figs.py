import re, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from minigpt.tokenizer import BPETokenizer

D = Path("data/tinystories_4k")
tok = BPETokenizer.from_file(D / "tokenizer.json")
Path("report/figures").mkdir(parents=True, exist_ok=True)

# Fig 1: top-30 learned tokens by frequency in train.bin
train = np.fromfile(D / "train.bin", dtype=np.uint16)
counts = np.bincount(train, minlength=tok.vocab_size)
top = np.argsort(-counts[256:])[:30] + 256
labels = [ascii(tok.vocab[int(i)].decode("utf-8", errors="replace")) for i in top]
vals = [int(counts[i]) for i in top]
for l, v in zip(labels, vals): print(v, l)
fig, ax = plt.subplots(figsize=(8, 9))
ax.barh(labels[::-1], vals[::-1])
ax.set_xlabel("occurrences in train.bin (4.6M tokens)")
ax.set_title("Top 30 merged tokens learned by BPE-4k (TinyStories)")
plt.tight_layout(); plt.savefig("report/figures/w1_top_merges.png", dpi=150); plt.close()

# Fig 2: tokens per sentence, held-out val split
text = tok.decode(np.fromfile(D / "val.bin", dtype=np.uint16))
sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
bpe_len = [len(tok.encode(s)) for s in sents]
chr_len = [len(s) for s in sents]   # char-level = 1 token per character
bins = np.linspace(0, max(chr_len), 40)
plt.figure(figsize=(8, 5))
plt.hist(chr_len, bins=bins, alpha=0.6, label="char-level (mean %.1f)" % np.mean(chr_len))
plt.hist(bpe_len, bins=bins, alpha=0.6, label="BPE-4k (mean %.1f)" % np.mean(bpe_len))
plt.xlabel("tokens per sentence"); plt.ylabel("number of sentences")
plt.title("Tokens per sentence, held-out TinyStories (%d sentences)" % len(sents))
plt.legend(); plt.tight_layout()
plt.savefig("report/figures/w1_tokens_per_sentence.png", dpi=150)
print("sentences:", len(sents), "| mean char:", np.mean(chr_len), "| mean bpe:", np.mean(bpe_len))

# Prediction 2: same meaning, English vs Hindi
en = "The weather is very nice today."
hi = "आज मौसम बहुत अच्छा है।"
print("EN tokens:", len(tok.encode(en)), "| HI tokens:", len(tok.encode(hi)))
