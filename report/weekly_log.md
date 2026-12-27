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

# Week 2 Predictions (written before running)

1. Step-0 loss ~4.17 (ln 65). If it were 1.2, labels would be misaligned (model sees the token it must predict).
2. No causal mask: train loss goes down (b is wrong) toward ~0 because each position can read the target token. Val loss becomes meaningless for the same reason, the model is cheating, not learning language.
3. Attention (T^2*C) overtakes MLP (T*C^2) roughly when T > C, i.e. T around 192 (constants shift this somewhat).
4. Doubling n_layer roughly doubles block parameters (embeddings stay fixed), so total params go up a bit less than 2x. Loss improves only slightly per doubling at this scale.
5. temperature=0.1 gives repetition (near-greedy), temperature=2.0 gives word salad.

Week 2
Hours spent (target 6-8): 8
Branch / commit: week2 / 96d3a242

What I built (link to code):
- Attention implementation and shape annotations: notebooks/00_attention_scratch.py, minigpt/model.py
- Causality test: tests/test_my_causal.py
- Broken-mask experiment: scripts/broken_mask_experiment.py
- Sampling and attention analysis: scripts/sample.py, scripts/analyze_attention.py
- Reports and figures: report/week2.md, report/figures/
- GitHub: https://github.com/mishthiverma07/minigpt-mishthi/tree/week2

What broke, the smallest reproducer, and how I fixed it:
- Sampling with top_k=0 caused an IndexError because the code attempted to access the last element of an empty top-k result.
- Reproducer: run scripts/sample.py with --top-k 0.
- Fix: apply top-k filtering only when top_k is not None and top_k > 0.
- The attention plotting script also initially had an encoding issue; I saved it using UTF-8.

Prediction I got wrong (what I expected -> what happened -> why):
- I did not identify a clearly falsified Week 2 prediction from the experiments performed. The sampling prediction was supported by the outputs. The attention-versus-MLP cost and model-depth predictions were not independently benchmarked, so they remain unverified.

One number I trust (metric + tokenizer + eval split):
- Best validation loss: 1.7983, using the character-level tokenizer, on the held-out Shakespeare validation split of 11,153 tokens (best checkpoint at step 4900).

Open question for mentor:
- How can attention heads be interpreted more reliably across multiple prompts rather than drawing conclusions from one example?

Next week's first step:
- Review the Week 2 implementation and prepare the GitHub PR and demonstration video.

AI / external code assistance used (where, and how verified):
- Used Claude and ChatGPT for implementation guidance, debugging, PowerShell commands, experiment analysis and report drafting.
- Verified changes by running the project tests (15 passed in the targeted test run), checking the causal-mask perturbation experiment, generating 60 sampling outputs, and inspecting the generated figures and training logs.

