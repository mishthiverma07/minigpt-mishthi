"""A small, readable GPT. ~300 lines, every shape annotated.

Read top-to-bottom; it is deliberately written in the same order as the paper
"Attention Is All You Need" and Karpathy's nanoGPT, minus the clever tricks.

Shape cheat-sheet (B=batch, T=time/context, C=n_embd, H=n_head, D=C/H):
    idx        (B, T)          int64 token ids
    tok_emb    (B, T, C)
    attn scores(B, H, T, T)    after softmax these are the attention weights
    logits     (B, T, vocab)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


# ------------------------------------------------------------------ blocks
class LayerNorm(nn.Module):
    """Standard LayerNorm over the last dim (has bias)."""

    def __init__(self, ndim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class RMSNorm(nn.Module):
    """🧩 EXERCISE (Week 3): implement RMSNorm -- divide by RMS, scale by a learned
    gain, no mean subtraction, no bias. See Zhang & Sennrich 2019 (arxiv 1910.07467).

    Hint:  x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
    Then set  model.norm: rmsnorm  in configs/*.yaml and confirm loss curves are similar.
    """

    def __init__(self, ndim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x):
        # TODO(Week 3): replace this pass-through with the RMSNorm formula.
        return x * self.weight


def build_norm(kind: str, ndim: int) -> nn.Module:
    return RMSNorm(ndim) if kind == "rmsnorm" else LayerNorm(ndim)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask.

    One fused Linear for q,k,v (faster than three) -- shapes are explained in the
    Week 2 walkthrough, slide "fused QKV".
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # causal mask, registered as a buffer so it follows .to(device)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool)).view(
                1, 1, cfg.block_size, cfg.block_size
            ),
            persistent=False,
        )

    def forward(self, x, return_attn: bool = False):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)                      # (B,T,C) each
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B,H,T,D)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)     # (B,H,T,T)
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)                                   # rows sum to 1
        att = self.attn_dropout(att)
        y = att @ v                                                    # (B,H,T,D)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                # (B,T,C)
        y = self.resid_dropout(self.c_proj(y))
        return (y, att) if return_attn else y


class MLP(nn.Module):
    """Position-wise feed-forward: C -> 4C -> C with GELU (GPT-2 style)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(cfg.mlp_ratio * cfg.n_embd)
        self.fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-norm transformer block: x = x + attn(ln(x)); x = x + mlp(ln(x)).

    🧩 EXERCISE (Week 3): make the block post-norm (x = ln(x + attn(x))) and compare
    how long training takes to become stable. Two-line change, big effect.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_1 = build_norm(cfg.norm, cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = build_norm(cfg.norm, cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, return_attn: bool = False):
        if return_attn:
            a, att = self.attn(self.ln_1(x), return_attn=True)
            x = x + a
            return x + self.mlp(self.ln_2(x)), att
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


# ------------------------------------------------------------------ model
class MiniGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),      # token embedding
                wpe=nn.Embedding(cfg.block_size, cfg.n_embd),      # learned positional embedding
                drop=nn.Dropout(cfg.dropout),
                h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
                ln_f=build_norm(cfg.norm, cfg.n_embd),
            )
        )
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # GPT-2 initialisation: residual-output projections scaled by 1/sqrt(2*n_layer)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        if cfg.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight
        self._init_pos_emb()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_pos_emb(self):
        """GPT-2 init: start with sinusoidal-ish structure instead of pure noise."""
        pos = torch.arange(self.cfg.block_size).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.cfg.n_embd, 2) * (-math.log(10000.0) / self.cfg.n_embd))
        pe = torch.zeros(self.cfg.block_size, self.cfg.n_embd)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        with torch.no_grad():
            self.transformer.wpe.weight.copy_(pe)

    # -------------------------------------------------------------- forward
    def forward(self, idx, targets=None, return_attn: bool = False):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence {T} > block_size {self.cfg.block_size}"
        x = self.transformer.wte(idx) + self.transformer.wpe(torch.arange(T, device=idx.device))
        x = self.transformer.drop(x)
        attns = []
        for block in self.transformer.h:
            if return_attn:
                x, a = block(x, return_attn=True)
                attns.append(a.detach())
            else:
                x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)                                        # (B,T,vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return (logits, loss, attns) if return_attn else (logits, loss)

    # -------------------------------------------------------------- utils
    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = None,
    ):
        """Autoregressive sampling.

        🧩 EXERCISE (Week 3): this recomputes the whole prefix every step (O(T^2) work).
        Implement a KV cache and measure tokens/sec before vs after.
        See kipp.ly/transformer-inference-arithmetic for the maths.
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)          # (B,vocab)
            if top_k is not None and top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
            if top_p is not None:
                logits = _top_p_filter(logits, top_p)
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

    def n_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel() + self.transformer.wte.weight.numel()
        return n

    def flops_per_token(self) -> int:
        """Rough 6N rule of thumb (fwd+bwd): 6 * params, ignores attention-score term."""
        return 6 * self.n_params()


def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep the smallest set of tokens whose mass >= p."""
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    cumulative = probs.cumsum(dim=-1)
    remove = cumulative - probs > p                      # keep at least one token
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, sorted_idx, sorted_logits)


def build_model(cfg: ModelConfig) -> MiniGPT:
    return MiniGPT(cfg)

