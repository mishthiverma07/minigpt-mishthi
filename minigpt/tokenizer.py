"""Tokenizers for Week 1.

Two implementations:
  1. CharTokenizer  -- complete, boring, impossible to get wrong. Use it to get the
                       whole pipeline running end-to-end before you touch BPE.
  2. BPETokenizer   -- byte-level BPE, Week 1 deliverable. `_train` and `_merge` are
                       the parts you implement (marked 🧩 EXERCISE).

Save/load both with `.save(path)` / `.from_file(path)` so training runs are reproducible.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------- char-level
class CharTokenizer:
    """Maps each unique character to an id. OOV characters are dropped."""

    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}
        self.kind = "char"

    @classmethod
    def train(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str, allow_oov: bool = False) -> list[int]:
        if allow_oov:
            return [self.stoi.get(c, 0) for c in text]
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    # persistence -- same JSON shape as BPETokenizer so downstream code is agnostic
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"kind": "char", "chars": self.chars}))

    @classmethod
    def from_file(cls, path: str | Path) -> "CharTokenizer":
        d = json.loads(Path(path).read_text())
        return cls(d["chars"])


# ---------------------------------------------------------------- byte-level BPE
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte<->unicode map so everything is printable/debuggable."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class BPETokenizer:
    """A byte-level BPE tokenizer.

    Vocabulary layout (keep this fixed, other code assumes it):
        0 .. 255            : the 256 raw byte tokens
        256 .. 256+n_merges-1: merged tokens, in the order they were learned

    Training = repeatedly find the most frequent adjacent pair of ids and merge it.
    """

    def __init__(self, merges: list[tuple[int, int]], special_tokens: dict[str, int] | None = None):
        self.merges = [tuple(m) for m in merges]
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.special_tokens = special_tokens or {}
        self.kind = "bpe"
        self._rebuild_cache()

    # -------------------------------------------------------------- helpers
    def _rebuild_cache(self) -> None:
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]

    @property
    def n_merges(self) -> int:
        return len(self.merges)

    @property
    def vocab_size(self) -> int:
        return 256 + self.n_merges + len(self.special_tokens)

    # -------------------------------------------------------------- training
    # whitespace stays attached to the following word, so decode() is lossless
    _PAT = re.compile(r"\s*\S+|\s+")

    @classmethod
    def _split_words(cls, text: str) -> list[tuple[bytes, ...]]:
        """Pre-tokenise into 'words' (chunks) of raw bytes.

        Pretokenisation matters more than people think: it stops merges from
        crossing word boundaries, so "the cat" can never become one token that
        is useless in a new context. Rule used here: a chunk = optional leading
        whitespace + run of non-whitespace (GPT-2-ish). Good enough for a mini-GPT;
        the real GPT-2 regex is fancier (and in minbpe/tiktoken).
        """
        return [tuple(bytes([b]) for b in chunk.encode("utf-8")) for chunk in cls._PAT.findall(text)]

    @classmethod
    def train(cls, text: str, vocab_size: int = 1024, verbose: bool = False) -> "BPETokenizer":
        """Learn `vocab_size - 256` merges from `text`.

        🧩 EXERCISE (Week 1, core):
          1. turn the corpus into a Counter of words (use _split_words above)
          2. loop: count all adjacent pairs -> take the argmax -> record merge
                   -> rewrite every word with the new merge applied
          3. stop when len(merges) == vocab_size - 256
        The reference implementation is ~25 lines. Write it yourself; compare
        wall-clock time against `tokenizers` / `tiktoken` afterwards.
        """

        n_merges = vocab_size - 256
        if n_merges < 1:
            raise ValueError("vocab_size must be > 256")

        merges: list[tuple[int, int]] = []

        words = Counter()
        for w in cls._split_words(text):
            words[tuple(b[0] for b in w)] += 1

        for i in range(n_merges):
            pair_counts = Counter()
            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    pair_counts[pair] += freq
            if not pair_counts:
                break

            best = max(pair_counts, key=pair_counts.get)
            merges.append(best)
            new_id = 256 + i

            new_words = Counter()
            for word, freq in words.items():
                merged = []
                j = 0
                while j < len(word):
                    if j < len(word) - 1 and (word[j], word[j + 1]) == best:
                        merged.append(new_id)
                        j += 2
                    else:
                        merged.append(word[j])
                        j += 1
                new_words[tuple(merged)] += freq
            words = new_words

            if verbose and i % 100 == 0:
                print(f"merge {i}/{n_merges}: {best} -> {new_id}")

        return cls(merges)
    # -------------------------------------------------------------- encode/decode
    def _encode_word(self, word: tuple[bytes, ...]) -> list[int]:
        """Encode one pre-tokenised word by greedily applying learned merges.

        🧩 EXERCISE (Week 1): apply merges in rank order (lowest rank first -- that is
        what training did), repeatedly, until no pair in the current token list has a rank.
        """
        ids = [b[0] for b in word]
        if not self.merges:
            return ids

        while len(ids) >= 2:
            pairs = list(zip(ids, ids[1:]))
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            new_id = 256 + self.ranks[best]
            a, b = best
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in self._split_words(text):
            ids.extend(self._encode_word(word))
        # re-insert newlines that _split_words turned into tokens (they are byte tokens)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        bs = b"".join(self.vocab[int(i)] for i in ids if int(i) in self.vocab)
        return bs.decode("utf-8", errors="replace")

    # -------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "kind": "bpe",
                    "merges": [list(m) for m in self.merges],
                    "special_tokens": self.special_tokens,
                }
            )
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text())
        if d["kind"] != "bpe":
            raise ValueError(f"{path} is not a BPE tokenizer file")
        return cls([tuple(m) for m in d["merges"]], d.get("special_tokens"))


def load_tokenizer(path: str | Path):
    d = json.loads(Path(path).read_text())
    return CharTokenizer.from_file(path) if d["kind"] == "char" else BPETokenizer.from_file(path)
