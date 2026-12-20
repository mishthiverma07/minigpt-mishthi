import time
from pathlib import Path
from datasets import load_dataset
import tiktoken
from minigpt.tokenizer import BPETokenizer, CharTokenizer

def grab(split, nbytes):
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    out, n = [], 0
    for ex in ds:
        out.append(ex["text"]); n += len(ex["text"].encode("utf-8"))
        if n >= nbytes: break
    return "\n\n".join(out)

held = grab("validation", 200_000)
nbytes = len(held.encode("utf-8"))
char = CharTokenizer.train(grab("train", 1_000_000))
gpt2 = tiktoken.get_encoding("gpt2")

rows = []
def add(name, vocab, enc, dec):
    t0 = time.time(); ids = enc(held); dt = time.time() - t0
    rows.append((name, vocab, nbytes / len(ids), len(ids), dt, dec(ids) == held))

add("char (TinyStories)", char.vocab_size, char.encode, char.decode)
toks = {}
for name, folder in (("BPE-4k (yours)", "data/tinystories_4k"), ("BPE-8k (yours)", "data/tinystories_8k")):
    p = Path(folder) / "tokenizer.json"
    if p.exists():
        t = BPETokenizer.from_file(p); toks[name] = t
        add(name, t.vocab_size, t.encode, t.decode)
    else:
        print("SKIP", name, "(folder not found)")
add("tiktoken gpt2", gpt2.n_vocab, gpt2.encode, gpt2.decode)

lines = ["| Tokenizer | Vocab | bytes/token | tokens for %d B | encode time (s) | round-trip ok? |" % nbytes,
         "|---|---|---|---|---|---|"]
for n, v, bpt, nt, dt, ok in rows:
    lines.append(f"| {n} | {v} | {bpt:.2f} | {nt} | {dt:.2f} | {ok} |")

indic = {
 "Hindi": ["मेरा नाम मिष्ठी है।", "आज मौसम बहुत अच्छा है।", "मुझे कहानियाँ पढ़ना पसंद है।",
           "बच्चे पार्क में खेल रहे हैं।", "कल हम बाज़ार जाएँगे।", "यह किताब बहुत दिलचस्प है।", "मैं आईआईटी बॉम्बे में पढ़ती हूँ।"],
 "Tamil": ["என் பெயர் மிஷ்தி.", "இன்று வானிலை மிகவும் நன்றாக இருக்கிறது.", "எனக்கு கதைகள் படிக்க பிடிக்கும்.",
           "குழந்தைகள் பூங்காவில் விளையாடுகிறார்கள்.", "நாளை நாங்கள் கடைக்கு செல்வோம்.", "இந்த புத்தகம் மிகவும் சுவாரஸ்யமானது."],
 "Bengali": ["আমার নাম মিষ্ঠি।", "আজ আবহাওয়া খুব ভালো।", "আমি গল্প পড়তে ভালোবাসি।",
             "শিশুরা পার্কে খেলছে।", "আগামীকাল আমরা বাজারে যাব।", "এই বইটি খুব মজার।", "আমি আইআইটি বোম্বেতে পড়ি।"],
}
lines += ["", "| Language | #sent | UTF-8 bytes | " + " | ".join(f"{n} bytes/token" for n in list(toks) + ["tiktoken gpt2"]) + " |",
          "|---|---|---|" + "---|" * (len(toks) + 1)]
for lang, sents in indic.items():
    nb = sum(len(s.encode("utf-8")) for s in sents)
    cells = [f"{nb / sum(len(t.encode(s)) for s in sents):.2f}" for t in toks.values()]
    cells.append(f"{nb / sum(len(gpt2.encode(s)) for s in sents):.2f}")
    lines.append(f"| {lang} | {len(sents)} | {nb} | " + " | ".join(cells) + " |")

out = "\n".join(lines)
print(out)
Path("report").mkdir(exist_ok=True)
Path("report/w1_table.md").write_text(out, encoding="utf-8")
