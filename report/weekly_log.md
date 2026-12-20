# Week 1 Predictions (written before running experiments)

1. Bytes/token for BPE-4k on English TinyStories: ~3.0
   Reason: TinyStories has very simple, repetitive English, so common words
   and suffixes get merged. But with only 4k vocab, many words still split
   into 2-3 pieces. Bigger vocabs (GPT-2, 50k) compress more, so 4k should
   be lower than that and clearly above char-level (1.0). Not >=4.0.

2. Hindi vs English: Hindi will take more tokens, roughly 3-8x more.
   Reason: Devanagari characters are 3 bytes each in UTF-8. A tokenizer
   trained on English has almost no merges for those bytes, so each
   character becomes ~3 tokens, while English words become 1-2 tokens.

3. "hello hello hello" (17 bytes = 17 tokens before any merge)
   - after 1 merge: 14 tokens (a pair like (h,e) appears 3 times, so
     each merge saves 3 tokens)
   - after 3 merges: about 8 tokens (exact number depends on tie-breaking)

4. Vocab 4k -> 8k: wall-clock per epoch goes down slightly.
   Reason: ~20% fewer tokens to process per epoch, and attention/MLP cost
   is per token. But the embedding table and output layer (vocab x d_model)
   double, which cancels part of the gain. Net: small decrease.

5. Training the tokenizer on the validation split too = data leakage.
   Reason: merges would be learned from val text, so val text compresses
   better than truly unseen text. Reported val numbers (bytes/token, loss)
   become optimistic and the "held-out" claim is no longer valid.
   
Hours spent: 7
What I built: Own byte-level BPE (train/encode/decode, 14 tests green), TinyStories pipeline with document-level split, tokenizer comparison table, Indic analysis, hygiene checks, 2 figures, report/week1.md. https://github.com/mishthiverma07/minigpt-mishthi
What broke and how I fixed it: prepare_data crashed with AttributeError: 'BPETokenizer' has no attribute 'kind' (starter bug); added self.kind = "bpe". SSL download error fixed via git clone and retry.
Prediction I got wrong: Expected ~3.0 bytes/token for BPE-4k, got 4.45 on held-out TinyStories, because the text is simple and repetitive.
Open question for the mentor: Why does the starter hold out the last 1% of tokens (can start mid-story) instead of whole stories?
Next week's first step: notebooks/00_attention_scratch.py