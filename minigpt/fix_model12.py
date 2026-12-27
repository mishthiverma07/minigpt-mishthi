from pathlib import Path

NEW = """    def forward(self, x, return_attn: bool = False):
        B, T, C = x.shape                                              # x: (B,T,C)
        qkv = self.c_attn(x)                                           # (B,T,3C) fused q,k,v projection
        assert qkv.shape == (B, T, 3 * C), qkv.shape                   # check the 3*C split
        q, k, v = qkv.split(C, dim=2)                                  # three (B,T,C) tensors
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B,T,H,D) -> (B,H,T,D)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B,H,T,D)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B,H,T,D)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)     # (B,H,T,D)@(B,H,D,T) -> (B,H,T,T), scaled by 1/sqrt(D)
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf")) # (B,H,T,T) future positions (upper triangle) -> -inf
        att = F.softmax(att, dim=-1)                                   # (B,H,T,T) each row sums to 1; -inf becomes weight 0
        att = self.attn_dropout(att)                                   # (B,H,T,T) dropout on attention weights
        y = att @ v                                                    # (B,H,T,T)@(B,H,T,D) -> (B,H,T,D) weighted avg of values
        y = y.transpose(1, 2).contiguous().view(B, T, C)               # (B,H,T,D)->(B,T,H,D)->(B,T,C) merge heads
        y = self.resid_dropout(self.c_proj(y))                         # (B,T,C) output projection + dropout
        return (y, att) if return_attn else y                          # att: (B,H,T,T) per layer"""

p = Path("minigpt/model.py")
lines = p.read_text(encoding="utf-8").splitlines()

cls = next(i for i, l in enumerate(lines) if l.startswith("class CausalSelfAttention"))
mlp = next(i for i, l in enumerate(lines) if l.startswith("class MLP"))
fwd = next(i for i in range(cls, mlp) if "def forward" in lines[i])

lines[fwd:mlp] = NEW.splitlines() + ["", ""]
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("replaced forward from line", fwd + 1, "up to line", mlp)