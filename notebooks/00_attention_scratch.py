"""Week 2, Exercise 2.1 -- attention from scratch, no nn.MultiheadAttention.

Run me:   python notebooks/00_attention_scratch.py
Then:     fill in the three 🧩 TODOs, re-run, and check every assertion passes.

Goal: by the end you can write the attention formula from memory and explain
every tensor shape in it. Nothing here trains; it is a shapes-and-maths warm-up.
"""
import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)


# ---------------------------------------------------------------- 1. softmax
def my_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax: subtract the max along `dim` first.

    🧩 TODO 1: implement it. No F.softmax allowed.
    """
    x_shifted = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x_shifted)
    return e / e.sum(dim=dim, keepdim=True)


x = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
assert torch.allclose(my_softmax(x), F.softmax(x, -1), atol=1e-6), "softmax mismatch"
print("✅ softmax matches PyTorch")

# Q: why subtract the max? What does softmax([1000, 1000]) do in float32 without it?
# A: (write your answer here -- you will be asked in the Week 2 sync)


# ---------------------------------------------------------------- 2. scaled dot-product
def scaled_dot_product_attention(q, k, v, causal: bool = True):
    """q,k,v: (B, H, T, D). Returns (out, weights).

    Steps:  scores = q @ k^T / sqrt(D)  ->  mask  ->  softmax  ->  @ v

    🧩 TODO 2: implement. Then explain in your notes why we divide by sqrt(D)
    and not by D (hint: variance of a dot product of D iid ~N(0,1) entries).
    """
    T = q.shape[-2]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    # scores = ...
    if causal:
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = my_softmax(scores, -1)
    out = weights @ v  # <-- keep this line, it should work once scores are right
    return out, weights


B, H, T, D = 2, 4, 6, 8
q, k, v = torch.randn(B, H, T, D), torch.randn(B, H, T, D), torch.randn(B, H, T, D)
out, w = scaled_dot_product_attention(q, k, v)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
assert torch.allclose(out, ref, atol=1e-5), f"attention mismatch (max diff {(out-ref).abs().max():.2e})"
assert torch.allclose(w.sum(-1), torch.ones(B, H, T), atol=1e-5), "weights must sum to 1"
print("✅ causal attention matches torch's fused kernel")

# Q: how many FLOPs does this cost for T=1024, D=64, B=1, H=12? Why is attention
#    called "quadratic" and the MLP "linear"? Write the two expressions side by side.


# ---------------------------------------------------------------- 3. multi-head split
def split_heads(x: torch.Tensor, n_head: int) -> torch.Tensor:
    """(B, T, C) -> (B, H, T, C/H). Implement with view + transpose.

    🧩 TODO 3: one line. Watch out: view needs contiguous memory first.
    """
    B, T, C = x.shape
    return x.view(B, T, n_head, C // n_head).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    B, H, T, D = x.shape
    return x.transpose(1, 2).contiguous().view(B, T, H * D)


y = split_heads(torch.arange(2 * 5 * 12, dtype=torch.float32).view(2, 5, 12), n_head=3)
assert y.shape == (2, 3, 5, 4), y.shape
assert torch.allclose(merge_heads(y), torch.arange(2 * 5 * 12, dtype=torch.float32).view(2, 5, 12))
print("✅ split/merge heads round-trips exactly")

# Q: what does head 0 see after splitting? Which 4 numbers of the 12-dim vector?
#    (print y[0, 0, 0] and compare to the original row to convince yourself.)


# ---------------------------------------------------------------- 4. the whole block
def mini_attn_block(x: torch.Tensor, n_head: int, proj: torch.Tensor, out_proj: torch.Tensor):
    """x: (B,T,C), proj: (C, 3C) fused qkv, out_proj: (C, C). Pre-norm residual."""
    B, T, C = x.shape
    h = F.layer_norm(x, (C,))
    qkv = h @ proj                              # (B,T,3C)
    q, k, v = qkv.split(C, dim=-1)
    q, k, v = (split_heads(t, n_head) for t in (q, k, v))
    a, _ = scaled_dot_product_attention(q, k, v)
    return x + merge_heads(a) @ out_proj


C, n_head = 12, 3
proj = torch.randn(C, 3 * C) * 0.02
out_proj = torch.randn(C, C) * 0.02
x = torch.randn(2, 5, C)
o = mini_attn_block(x, n_head, proj, out_proj)
assert o.shape == x.shape
print("✅ attention block preserves shape -> stackable")

print(
    "\nOnce all four checks pass you have, in ~60 lines, the core of every\n"
    "GPT ever trained. Now go read minigpt/model.py and map each function to a section here."
)
