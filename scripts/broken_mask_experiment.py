import torch
import matplotlib.pyplot as plt
from pathlib import Path
from minigpt.config import ModelConfig
from minigpt.model import MiniGPT

cfg = ModelConfig(
    vocab_size=65,
    block_size=16,
    n_layer=2,
    n_head=2,
    n_embd=32,
    dropout=0.0,
    bias=False,
    norm="layernorm",
    pos_emb="learned",
    mlp_ratio=4.0,
    tie_embeddings=True,
)

torch.manual_seed(0)
model = MiniGPT(cfg).eval()

x1 = torch.randint(0, 65, (1, 16))
x2 = x1.clone()
x2[0, 5] = (x1[0, 5] + 1) % 65

with torch.no_grad():
    # Original causal mask
    logits1, _ = model(x1)
    logits2, _ = model(x2)

    causal_diff = (
        (logits1 - logits2).abs().amax(dim=-1).squeeze(0).cpu().numpy()
    )

    # Disable causal mask in this temporary model only
    for block in model.transformer.h:
        block.attn.mask.fill_(True)

    broken1, _ = model(x1)
    broken2, _ = model(x2)

    broken_diff = (
        (broken1 - broken2).abs().amax(dim=-1).squeeze(0).cpu().numpy()
    )

print("Causal mask:")
print(f"Earlier-position difference: {causal_diff[:5].max():.10f}")

print("\nBroken mask:")
print(f"Earlier-position difference: {broken_diff[:5].max():.10f}")

# Plot position-wise differences
positions = range(16)

plt.figure(figsize=(9, 5))
plt.plot(positions, causal_diff, marker="o", label="Causal mask")
plt.plot(positions, broken_diff, marker="s", label="Broken mask")
plt.axvline(5, linestyle="--", label="Changed token (position 5)")
plt.xlabel("Sequence position")
plt.ylabel("Maximum absolute logit difference")
plt.title("Effect of Future-Token Change on Model Outputs")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

Path("report/figures").mkdir(parents=True, exist_ok=True)
plt.savefig("report/figures/broken_mask_causality.png", dpi=200)
plt.close()

print("\nSaved: report/figures/broken_mask_causality.png")
