import torch
import matplotlib.pyplot as plt
from pathlib import Path

from minigpt.sample import load_model_from_ckpt
from minigpt.tokenizer import load_tokenizer

ckpt_path = "runs/w2_char/best.pt"
tokenizer_path = "data/shakespeare_char/tokenizer.json"
prompt = "ROMEO: What is the matter?"

model, cfg, _ = load_model_from_ckpt(ckpt_path)
tok = load_tokenizer(tokenizer_path)

ids = tok.encode(prompt)[:cfg.block_size]
x = torch.tensor([ids])

model.eval()
with torch.no_grad():
    _, _, attns = model(x, return_attn=True)

tokens = [repr(tok.decode([i])) for i in ids]

fig, axes = plt.subplots(
    len(attns), attns[0].shape[1],
    figsize=(16, 12)
)

for layer_idx, layer_attn in enumerate(attns):
    for head_idx in range(layer_attn.shape[1]):
        ax = axes[layer_idx, head_idx]
        matrix = layer_attn[0, head_idx].cpu().numpy()

        im = ax.imshow(matrix, cmap="viridis", aspect="auto")
        ax.set_title(f"Layer {layer_idx}, Head {head_idx}")
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=6)
        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens, fontsize=6)

fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
fig.suptitle("Attention Maps: 4 Layers × 4 Heads", fontsize=16)
fig.savefig("report/figures/attention_4x4.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("Saved: report/figures/attention_4x4.png")
