from minigpt.tokenizer import BPETokenizer
for v in (257, 259):
    t = BPETokenizer.train("hello hello hello", vocab_size=v)
    print(v - 256, "merges ->", len(t.encode("hello hello hello")), "tokens", t.merges)
