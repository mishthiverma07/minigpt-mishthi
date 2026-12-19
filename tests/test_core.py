"""Tests that pin down the maths. Run:  pytest -q

These are the guardrails. If a test fails, your experiment is measuring the wrong thing.
"""
import torch
import torch.nn.functional as F

from minigpt.config import ModelConfig
from minigpt.model import CausalSelfAttention, MiniGPT, _top_p_filter, build_model
from minigpt.tokenizer import BPETokenizer, CharTokenizer, bytes_to_unicode


def tiny_cfg(**kw):
    base = dict(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32)
    base.update(kw)
    return ModelConfig(**base)


# ---------------------------------------------------------------- tokenizer
def test_char_roundtrip():
    tok = CharTokenizer.train("hello world hello")
    text = "hello world"
    assert tok.decode(tok.encode(text)) == text


def test_byte_map_is_bijective():
    b2u = bytes_to_unicode()
    assert len(b2u) == 256 and len(set(b2u.values())) == 256


def test_bpe_roundtrip_with_known_merges():
    # merge ids 97 ('a') + 98 ('b') -> 256, i.e. 'ab' becomes one token
    tok = BPETokenizer([(97, 98)])
    ids = tok.encode("ab ab cab")
    assert tok.decode(ids) == "ab ab cab"
    assert 256 in ids


def test_bpe_two_merges_compose():
    tok = BPETokenizer([(97, 98), (256, 99)])  # ab, then 'abc'
    ids = tok.encode("abc")
    assert ids == [257]
    assert tok.decode(ids) == "abc"


# ---------------------------------------------------------------- model
def test_forward_shapes_and_loss():
    model = build_model(tiny_cfg())
    x = torch.randint(0, 64, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 64)
    assert loss.ndim == 0 and loss > 0


def test_initial_loss_is_close_to_uniform():
    """A well-initialised LM starts at ln(vocab) -- the sanity check everyone forgets."""
    cfg = tiny_cfg(vocab_size=256)
    model = build_model(cfg)
    x = torch.randint(0, 256, (4, 16))
    _, loss = model(x, x)
    expected = torch.log(torch.tensor(256.0))
    assert abs(loss.item() - expected.item()) < 0.5


def test_attention_is_causal():
    """Changing a future token must not change the past logits."""
    model = build_model(tiny_cfg()).eval()
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        a, _ = model(x)
        x2 = x.clone()
        x2[0, -1] = (x2[0, -1] + 1) % 64  # edit only the last position
        b, _ = model(x2)
    assert torch.allclose(a[0, :-1], b[0, :-1], atol=1e-6), "information leaked from the future!"
    assert not torch.allclose(a[0, -1], b[0, -1])


def test_attention_rows_sum_to_one():
    cfg = tiny_cfg(dropout=0.0)
    attn = CausalSelfAttention(cfg)
    _, att = attn(torch.randn(2, 16, 32), return_attn=True)
    sums = att.sum(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_attention_mask_blocks_future():
    cfg = tiny_cfg(dropout=0.0)
    attn = CausalSelfAttention(cfg)
    _, att = attn(torch.randn(1, 16, 32), return_attn=True)
    upper = torch.triu(torch.ones(16, 16), diagonal=1).bool()
    assert (att[0, :, upper] == 0).all(), "future positions must get exactly zero weight"


def test_top_p_keeps_mass():
    logits = torch.tensor([[5.0, 4.0, 0.5, -1.0]])
    filtered = _top_p_filter(logits, 0.9)
    kept = (filtered > -1e9).sum().item()
    assert 1 <= kept <= 4


def test_weight_tying():
    model = build_model(tiny_cfg(tie_embeddings=True))
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()


def test_generate_respects_block_size():
    cfg = tiny_cfg(block_size=8)
    model = build_model(cfg)
    idx = torch.randint(0, 64, (1, 8))
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (1, 13)


def test_param_count_matches_rough_formula():
    cfg = tiny_cfg(tie_embeddings=False)
    model = build_model(cfg)
    C, L, V = cfg.n_embd, cfg.n_layer, cfg.vocab_size
    per_layer = 4 * C * C + 2 * C * int(4 * C) + 2 * C  # attn + mlp + norms(biased=False -> +2C)
    expected = V * C + cfg.block_size * C + L * per_layer + 2 * C + V * C  # + final ln + head
    assert abs(model.n_params() - expected) / expected < 0.05


def test_loss_backward_reaches_all_params():
    model = build_model(tiny_cfg())
    x = torch.randint(0, 64, (2, 8))
    _, loss = model(x, x)
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert not no_grad, f"params without gradients: {no_grad}"
