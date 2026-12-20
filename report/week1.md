# Week 1 Report: Tokenization & Data Pipeline

## Setup
- Corpus: first 20.6M chars of TinyStories train stream (23,112 stories).
- BPE trained on the first 5M chars of this corpus; vocab 4096 and 8192, byte-level, own implementation.
- Split: document-level, last 1% of stories = val (231 stories). Tokens: train 4,603,878 / val 58,228 (BPE-4k).
- Comparison text: 200 KB (200,664 B) from the HF TinyStories *validation* split (never used for training).
- Hardware: laptop CPU (no GPU). Seed: BPE training has no random component, so the same corpus stream gives the same merges.

## Tokenizer comparison (held-out 200 KB)
| Tokenizer | Vocab | bytes/token | tokens | encode time (s) | round-trip ok? |
|---|---|---|---|---|---|
| char (TinyStories) | 77 | 1.00 | 200663 | 0.02 | False |
| BPE-4k (yours) | 4096 | 4.45 | 45113 | 0.60 | True |
| BPE-8k (yours) | 8192 | 4.81 | 41749 | 0.60 | True |
| tiktoken gpt2 | 50257 | 3.96 | 50623 | 0.03 | True |

Interpretation: BPE-4k compresses 4.45x vs 1.00 for char-level, so sequences are 4.4x shorter. Doubling vocab to 8k gives only ~7.5% fewer tokens (diminishing returns). My in-domain BPE beats gpt2 (3.96) despite a 12x smaller vocab because gpt2 was trained on general web text, not simple stories. Char round-trip is False because the char tokenizer silently drops characters not seen in its training sample, which is the motivation for byte-level BPE. Encode time includes pre-tokenisation; mine is pure Python, so ~20x slower than tiktoken.

## Indic text (6-7 sentences per language; small sample, sentences drafted with AI help)
| Language | #sent | UTF-8 bytes | BPE-4k bytes/token | BPE-8k bytes/token | gpt2 bytes/token |
|---|---|---|---|---|---|
| Hindi | 7 | 466 | 1.00 | 1.00 | 1.66 |
| Tamil | 6 | 536 | 1.00 | 1.00 | 1.00 |
| Bengali | 7 | 406 | 1.00 | 1.00 | 1.38 |

What this means for an Indic LLM: (1) My tokenizers, trained only on English, give 1.00 bytes/token, so every byte is its own token and a Devanagari character costs about 3 tokens. (2) Even gpt2 reaches only 1.00-1.66 on Indic text vs 3.96 on English, i.e. Indic costs roughly 2.4-4x more tokens per byte. (3) So the same context window holds far less Indic text and training and inference get more expensive per sentence. (4) An Indic LLM needs a tokenizer trained on Indic corpora (e.g. IndicCorpV2) with enough vocab; byte-level fallback guarantees nothing breaks but not efficiency.

## Data hygiene
- Duplicate stories (md5 of each story): 0 of 23,112 (0.000%).
- Document-level split: whole stories only; val never starts mid-story. The starter's prepare_shards cuts the last 1% of tokens, which can start mid-story; I re-split by story in hygiene.py.
- Exact-duplicate val stories found in train: 0.
- 40-char span check (non-overlapping spans, not every position): 222 of 6,264 spans (3.5%) appear in train; 142 of 231 val stories have at least one hit. I did not inspect the hits; likely shared boilerplate phrases, but this is not a strict "no overlap" proof.
- Stats are in data/tinystories_4k/meta.json.

## Figures
![top merges](figures/w1_top_merges.png)
What BPE learned: the 30 most frequent merged tokens are almost all common words with a leading space (' and', ' the', ' to', ' a', ' was'), then pronouns (' She', ' her', ' He', ' They'), plus the story name ' Lily' and ' said,'. Merges never cross word boundaries, so whitespace stays attached to the following word. Capitalised and lowercase forms are separate tokens (' She' vs ' she', ' The' vs ' the'), which wastes vocab slots.

![tokens per sentence](figures/w1_tokens_per_sentence.png)
Mean tokens per sentence: char 45.0 vs BPE 11.5 (about 3.9x shorter; 5,524 held-out sentences).

## Predictions
1. BPE-4k bytes/token ~3.0: ❌ Measured 4.45 (held-out). TinyStories has simple, repetitive English, so a few thousand merges already cover most common words.
2. Hindi takes more tokens than English: ✅ "The weather is very nice today." = 9 tokens vs "आज मौसम बहुत अच्छा है।" = 58 tokens (6.4x more). Measured per byte: 1.00 (Hindi) vs 4.45 (English), i.e. 4.4x more tokens per byte, and Devanagari is 3 bytes/char on top of that.
3. "hello hello hello" 1 merge -> 14 tokens, 3 merges -> 8 tokens: ✅ Merge chain h,e -> he -> hel -> hell; 17 -> 14 -> 8.
4. 4k -> 8k, epoch wall-clock goes down slightly: ❌. Token count fell only ~7.5%, not the ~20% I assumed. I did not measure epoch time this week (needs model training).
5. Tokenizer trained on val too: ✅ (reasoned, not run) val text would compress better than truly unseen text, so held-out numbers become optimistic (leakage).

## Why a word-level tokenizer breaks for Hindi
Hindi has rich inflection (करता/करती/करते/करेंगे ...), so the word vocabulary explodes and many valid forms are rare or unseen, which turns into <UNK> or a huge embedding table. Spelling variants, compounds, and transliterated English words make it worse. Byte-level BPE avoids all of this since nothing is out-of-vocabulary.

## Limitations
- Only a 20 MB TinyStories subset; BPE merges learned from its first 5M chars, so numbers may shift on the full corpus.
- Indic sample is tiny (6-7 sentences per language, drafted with AI help), so those bytes/token values are indicative, not precise.
- 40-char leakage check uses non-overlapping spans and I did not inspect the hits.
- Encode times are single runs on a laptop CPU.
- Epoch wall-clock for 4k vs 8k was not measured (needs model training).

## Reproduction
python -m scripts.prepare_data --dataset tinystories --max-mb 20 --tokenizer bpe --vocab-size 4096
python hygiene.py ; python compare.py ; python figs.py
Commit: <git rev-parse --short HEAD ka output>

## Notes
- Bug found in starter: `BPETokenizer` had no `kind` attribute, so `prepare_data` crashed at the print line; fixed with `self.kind = "bpe"`.
- Starter `prepare_shards` splits the last 1% of tokens (can start mid-story); I re-split by story in `hygiene.py`.
- AI assistance: Claude helped with the BPE `train` code and scripts. I reviewed the outputs and can explain the train loop.