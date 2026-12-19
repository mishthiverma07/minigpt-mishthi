"""Week 4: a tiny Gradio demo so your model is something people can USE.

    pip install gradio
    python -m scripts.serve --ckpt runs/tiny/best.pt --tokenizer data/tinystories/tokenizer.json
"""
from __future__ import annotations

import argparse

from minigpt.sample import load_model_from_ckpt, sample_text
from minigpt.tokenizer import load_tokenizer


def build_ui(ckpt_path: str, tok_path: str):
    import gradio as gr

    model, cfg, ckpt = load_model_from_ckpt(ckpt_path)
    tok = load_tokenizer(tok_path)

    def generate(prompt, n_tokens, temperature, top_k, top_p):
        return sample_text(
            model, tok, prompt, int(n_tokens), temperature=float(temperature),
            top_k=int(top_k) if top_k else None, top_p=float(top_p) if top_p else None,
        )

    with gr.Blocks(title="Mini-GPT (WiDS 6.0)") as demo:
        gr.Markdown(
            f"# 🧠 Mini-GPT — {model.n_params()/1e6:.1f}M params\n"
            f"Trained from scratch on TinyStories. Checkpoint step **{ckpt.get('step')}**, "
            f"train val loss **{ckpt.get('best_val', float('nan')):.3f}**.\n\n"
            "*This model is ~1/10,000th the size of GPT-4. Manage your expectations. Politely.*"
        )
        with gr.Row():
            prompt = gr.Textbox(label="Prompt", value="Once upon a time", lines=3)
            out = gr.Textbox(label="Continuation", lines=10)
        with gr.Row():
            n_tokens = gr.Slider(20, 500, value=200, step=10, label="Max new tokens")
            temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature")
            top_k = gr.Slider(0, 200, value=40, step=5, label="Top-k (0 = off)")
            top_p = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Top-p (0 = off)")
        btn = gr.Button("Generate", variant="primary")
        btn.click(generate, [prompt, n_tokens, temperature, top_k, top_p], out)
        gr.Markdown(
            "### Known failure modes to document in your report\n"
            "- Repetition loops (typical below 10M params)\n"
            "- Grammatical drift after ~200 tokens\n"
            "- Hallucinated entities / no factual grounding\n"
            "- Context window hard-capped at block_size"
        )
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    ui = build_ui(args.ckpt, args.tokenizer)
    ui.launch(server_name="0.0.0.0", share=args.share)


if __name__ == "__main__":
    main()
