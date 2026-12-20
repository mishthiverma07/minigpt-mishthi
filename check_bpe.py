import time
from pathlib import Path
from minigpt.tokenizer import BPETokenizer

text = Path("data/raw/input.txt").read_text(encoding="utf-8")
t0 = time.time()
tok = BPETokenizer.train(text, vocab_size=1024)
print("train time:", round(time.time() - t0, 1), "s, merges:", tok.n_merges)
print("shakespeare roundtrip:", tok.decode(tok.encode(text)) == text)
mix = "नमस्ते दुनिया 😀 def f(x): return x**2  \n\tindent"
print("hindi+emoji+code roundtrip:", tok.decode(tok.encode(mix)) == mix)
print("hello x3 ids:", len(tok.encode("hello hello hello")))
