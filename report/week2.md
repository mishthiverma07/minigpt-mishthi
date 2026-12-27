# Week 2 Report: Attention & Character-Level GPT

## Setup

- Dataset: Shakespeare character-level corpus.
- Vocabulary size: 65 characters.
- Training tokens: 1,104,241.
- Validation tokens: 11,153.
- Tokenizer: character-level (no BPE).
- Model: decoder-only GPT with 4 Transformer blocks and 4 attention heads.
- Embedding dimension: 128; block size: 128.
- Batch size: 32; dropout: 0.0.
- Optimizer settings: learning rate 1e-3 to 1e-4, weight decay 0.1, gradient clipping 1.0.
- Training iterations: 5,000. Warmup: 100 iterations.
- Random seed: 1337.
- Checkpoint: runs/w2_char/best.pt.

## Architecture and shape derivations

Notation: B = batch size, T = sequence length, C = embedding dimension, H = number of heads, D = dimensions per head.

For this model:
- B = 32, T = 128, C = 128, H = 4, D = 32.
- Input token IDs: (B,T) = (32,128).
- Token and position embeddings: (B,T,C) = (32,128,128).
- Fused QKV projection: (B,T,3C) = (32,128,384).
- After splitting Q, K and V: each is (B,T,C) = (32,128,128).
- After splitting into heads and transposing: each is (B,H,T,D) = (32,4,128,32).
- Attention scores QK^T: (B,H,T,T) = (32,4,128,128).
- Attention weights multiplied by V: (B,H,T,D).
- Concatenating heads: (B,T,C) = (32,128,128).
- Final vocabulary logits: (B,T,vocab_size) = (32,128,65).

The attention scores are scaled by sqrt(D), then a lower-triangular causal mask is applied before softmax. This prevents a position from attending to future positions.

## Training results

The model was trained for 5,000 iterations.

| Step | Training loss | Validation loss |
|---|---:|---:|
| 4300 | 1.5817 | 1.8209 |
| 4400 | 1.5793 | 1.8163 |
| 4500 | 1.5655 | 1.8094 |
| 4600 | 1.5785 | 1.8229 |
| 4700 | 1.5523 | 1.8291 |
| 4800 | 1.5592 | 1.8001 |
| 4900 | 1.5587 | 1.7983 |
| 5000 | 1.5719 | 1.8215 |

- Best validation loss in the training log: 1.7983 at step 4900.
- Final validation loss at step 5000: 1.8215.
- Required validation loss <= 2.0: achieved.

Note: best.json contains the same best validation value but lists step 5000. The training log and checkpoint loader identify the best checkpoint as step 4900, so I use step 4900 for the best-loss result.

![Training and validation loss](figures/w2_loss.png)

The validation loss fluctuates slightly near the end rather than improving at every evaluation. The best recorded validation loss is below the assignment target.

## Sampling study

I generated 5 continuations for each of 12 combinations:

- Temperatures: 0.3, 0.7, 1.0, 1.4.
- Top-k values: 0, 10, 40.
- Prompt: "ROMEO:"
- Maximum generated length: 200 tokens.
- Total samples: 60.
- Output: sampling_grid.jsonl.

Observations:

1. Temperature 0.3: outputs are repetitive, with frequent repeated words and phrases.
2. Temperature 0.7: outputs become more varied and show some Shakespeare-like formatting, but many words and sentences remain incorrect.
3. Temperature 1.0: diversity increases, but spelling and sentence coherence deteriorate.
4. Temperature 1.4: outputs become highly noisy, with many malformed words and incoherent sequences.
5. Top-k changes do not always produce visibly different samples. Some outputs with top-k 0 and 40 are identical under the tested seeds, while top-k 10 sometimes changes the output.

Overall, temperature has a clear effect on diversity and coherence. Higher temperature is not automatically better: it increases randomness but can reduce readability.

## Attention analysis

I extracted attention weights from the trained model using the prompt:

"ROMEO: What is the matter?"

The model has 4 layers and 4 heads per layer, giving 16 attention maps.

![Attention heatmap](figures/attention_4x4.png)

The heatmap visualizes the attention weights for the 4 layers and 4 heads. Different heads show different attention distributions. Some heads place most of their attention on the most recent token, while others assign weight to earlier positions.

These observations are from one prompt and should not be treated as proof that a particular head always performs a specific linguistic function.

## Causality test and broken-mask experiment

I changed the token at position 5 while keeping all other input tokens unchanged.

First, I tested the original causal mask. The maximum absolute difference in logits at earlier positions (0 to 4) was:

- Causal mask: 0.0000000000

Then I temporarily disabled the causal mask in a separate, small test model.

- Broken mask: 0.0000218451

This demonstrates that the causal mask prevents future-token information from influencing earlier positions. When the mask is disabled, information can leak from the changed future token into earlier outputs.

![Broken mask causality experiment](figures/broken_mask_causality.png)

The experiment uses a small test model with 2 layers, 2 heads, embedding dimension 32 and block size 16. It does not modify the trained Shakespeare checkpoint.

## Predictions and reflections

1. Step-0 loss: predicted approximately ln(65) = 4.17. This was the expected baseline for random predictions over 65 characters.
2. No causal mask: predicted that the model could access future target tokens and therefore cheat during training. The perturbation experiment confirmed future-token leakage, although a separate full training run without a causal mask was not performed.
3. Attention versus MLP cost: predicted that attention's T^2*C cost becomes important around T comparable to C. This was a theoretical prediction, not a hardware profiling experiment.
4. Increasing the number of layers: predicted that parameter count would increase by slightly less than 2x when doubling layers, while embeddings remain fixed. A separate depth comparison was not performed.
5. Sampling: predicted that low temperature would cause repetition and high temperature would produce word salad. The generated samples supported this prediction.

## Files and deliverables

- Attention implementation: notebooks/00_attention_scratch.py
- Causality test: tests/test_my_causal.py
- Broken-mask experiment: scripts/broken_mask_experiment.py
- Sampling script: scripts/sample.py
- Attention analysis: scripts/analyze_attention.py
- Attention plotting: scripts/plot_attention.py
- Training configuration: configs/w2_char.yaml
- Model checkpoint: runs/w2_char/best.pt
- Training log: runs/w2_char/log.csv
- Sampling results: report/sampling_grid.jsonl
- Loss figure: report/figures/w2_loss.png
- Attention figure: report/figures/attention_4x4.png
- Broken-mask figure: report/figures/broken_mask_causality.png

## Limitations

- The Shakespeare model is small and trained for only 5,000 iterations.
- Generated text resembles Shakespeare's formatting but is not consistently grammatical or meaningful.
- Attention interpretations are based on a single prompt.
- The broken-mask test demonstrates information leakage but does not measure the effect of training a complete model without a causal mask.
- No controlled comparison of different model depths or hardware sequence-length performance was conducted.
