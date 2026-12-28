# Build Your Own Mini-GPT — WiDS 6.0 Starter Repo

A guided, four-week project to implement a GPT-style decoder-only transformer **from scratch**: tokenizer → data pipeline → attention → training → sampling → evaluation and demo.

> **Mentee note:** this repo is intentionally incomplete. Search for `🧩 TODO` and `NotImplementedError`; those are the learning tasks. Do not install or use Hugging Face `transformers` for model training. PyTorch is the only modelling framework.

## What you will build

- A character tokenizer and byte-level BPE tokenizer
- Token shards and batches that predict the next token
- A decoder-only GPT with causal multi-head self-attention, MLP, residual blocks and tied embeddings
- A reproducible training loop (AdamW groups, warmup/cosine LR, gradient accumulation, checkpoints)
- Sampling, loss/perplexity evaluation, and attention inspection
- A benchmark/sweep harness and optional Gradio demo

## Four-week path

| Week | Focus | Main artifact |
|---|---|---|
| 1 | Tokenizers + data | working BPE train/encode, data shards, tokenizer comparison |
| 2 | Transformer | shape-annotated attention, causal tests, Shakespeare checkpoint |
| 3 | Training + scaling | TinyStories model, controlled ablations, throughput/MFU table |
| 4 | Evaluation + shipping | sampling study, model card, demo, final report |

See the copy-paste-ready course pages in `../notion/` for objectives, resources, task instructions, rubrics and mentor notes.

## Quick start

Python 3.10–3.12 is recommended. Python 3.13 may work but package wheels vary by platform.

```bash
git clone https://github.com/mishthiverma07/minigpt-mishthi.git minigpt-mishthi
cd minigpt-mishthi
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
# or install the base dependencies from requirements.txt
pytest -q
```

Optional extras:
```bash
pip install -e ".[serve,track,fast-tok]"
# TinyStories data download helper (Week 3)
pip install datasets
```

## CPU smoke test (Week 1–2)

```bash
python -m scripts.prepare_data --dataset shakespeare --tokenizer char
python -m scripts.train --config configs/nano_char.yaml --dry-run
```

The initial loss should be close to `ln(vocab_size)`. For Shakespeare's 65-character vocabulary, that is about **4.17 nats/token**. The dry run executes one brief training/evaluation pass and exits.

## Train a small Shakespeare model

```bash
python -m scripts.prepare_data --dataset shakespeare --tokenizer char
python -m scripts.train --config configs/nano_char.yaml
```

Outputs are written under `runs/`; training config, seed, logs and checkpoint are recorded there. Generated data/checkpoints are ignored by Git. Do not commit large `.bin` shards or `.pt` checkpoints; include a script/config that regenerates them.

## TinyStories (Week 3)

```bash
pip install datasets
python -m scripts.prepare_data --dataset tinystories --max-mb 20 --tokenizer bpe --vocab-size 4096
python -m scripts.train --config configs/tiny_tinystories.yaml
```

TinyStories is streamed/downloaded from Hugging Face and requires Internet access and disk space. Start with the small cap above. The provided TinyStories config is a **reference configuration**, not a promise that every free GPU will finish in the same time or reach the same metric. Record actual hardware, data size, steps, seed and tokenizer with every result.

## Useful commands

```bash
pytest -q
python -m scripts.prepare_data --help
python -m scripts.train --help
python -m scripts.sample --help
python -m scripts.analyze_attention --help
python -m scripts.bench --help
python -m scripts.sweep --help
```

## Repo map

```text
minigpt/       model, tokenizer, data, config, training, checkpoint, sampling
configs/       small CPU smoke config + TinyStories reference config
scripts/       command-line entry points
notebooks/     guided attention-from-scratch exercise
 tests/        correctness guardrails; extend these with your own tests
data/          fixed prompts; generated corpora/shards are not committed
runs/          checkpoints and CSV logs (generated; not committed)
```

## Learning contract

1. Run tests before changing code; keep your own tests.
2. Make one controlled change per experiment; fix seed and token budget.
3. Report validation loss **with tokenizer**, and include bits/token (and bits/byte where possible).
4. Preserve bad samples and surprising results; explain them rather than hiding them.
5. Cite external code or AI assistance, and be ready to explain every submitted line.

## Limitations and safety

This is an educational, small language model—not a reliable assistant, factual source, or production system. It may generate repetitive, biased, incoherent, or harmful text. Do not use it for decisions about people or for safety-critical applications. Review the data and generated outputs before sharing the demo.

## License

Add the license required by your WiDS project host before publishing a fork. Do not assume dataset licenses grant rights to redistribute trained weights or corpus files.
