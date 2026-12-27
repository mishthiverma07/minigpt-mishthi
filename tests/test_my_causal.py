import torch
from minigpt.config import ModelConfig
from minigpt.model import MiniGPT

def make():
    cfg = ModelConfig(vocab_size=65, block_size=16, n_layer=2, n_head=2, n_embd=32,
                      dropout=0.0, bias=False, norm="layernorm", pos_emb="learned",
                      mlp_ratio=4.0, tie_embeddings=True)
    torch.manual_seed(0)
    return MiniGPT(cfg).eval()

def test_changing_position_5_leaves_0_to_4_bit_identical():
    model = make()
    x1 = torch.randint(0, 65, (1, 16))
    x2 = x1.clone()
    x2[0, 5] = (x1[0, 5] + 1) % 65
    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)
    assert torch.equal(l1[:, :5], l2[:, :5])
    assert not torch.equal(l1[:, 5:], l2[:, 5:])
