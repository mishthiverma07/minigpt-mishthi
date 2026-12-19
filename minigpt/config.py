"""Tiny config system: YAML -> dataclass. Edit YAML, not code, when experimenting."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ModelConfig:
    # ---- vocabulary / sequence ----
    vocab_size: int = 50304          # set automatically from tokenizer; 50257 padded up is what GPT-2 does
    block_size: int = 256            # context length T
    # ---- shape ----
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    bias: bool = False               # modern LLMs drop bias terms
    # ---- normalization / activations ----
    norm: str = "layernorm"          # "layernorm" | "rmsnorm"
    pos_emb: str = "learned"         # "learned" | "rope"
    mlp_ratio: float = 4.0
    tie_embeddings: bool = True      # weight tying: lm_head.weight = wte.weight
    # ---- exercises toggles ----
    use_kv_cache: bool = False


@dataclass
class TrainConfig:
    out_dir: str = "runs/tiny"
    data_dir: str = "data/tinystories"
    # ---- optimisation ----
    batch_size: int = 16
    grad_accum_steps: int = 4        # effective batch = batch_size * grad_accum
    max_iters: int = 2000
    eval_interval: int = 200
    eval_iters: int = 50
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    # ---- runtime ----
    device: str = "auto"             # "auto" | "cpu" | "cuda" | "mps"
    dtype: str = "auto"              # "auto" | "float32" | "bfloat16" | "float16"
    compile: bool = False
    seed: int = 1337
    log_csv: bool = True


@dataclass
class Config:
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    train: TrainConfig = dataclasses.field(default_factory=TrainConfig)


def _from_dict(cls, d: dict):
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d.keys()) - set(fields.keys())
    if unknown:
        raise ValueError(f"Unknown keys in {cls.__name__}: {sorted(unknown)}")
    return cls(**d)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    return Config(
        model=_from_dict(ModelConfig, raw.get("model", {})),
        train=_from_dict(TrainConfig, raw.get("train", {})),
    )


def pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(requested: str, device: str) -> "torch.dtype":
    import torch

    if device == "cpu":
        return torch.bfloat16 if requested == "bfloat16" else torch.float32
    if requested != "auto":
        return getattr(torch, requested)
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def config_to_dict(cfg: Config) -> dict:
    return {
        "model": dataclasses.asdict(cfg.model),
        "train": dataclasses.asdict(cfg.train),
    }


def describe(cfg: Config) -> str:
    m = cfg.model
    per_layer = 4 * m.n_embd**2 + 2 * m.n_embd * int(m.mlp_ratio * m.n_embd)
    est = m.vocab_size * m.n_embd + m.n_layer * per_layer
    return (
        f"params(rough)≈{est/1e6:.2f}M | layers={m.n_layer} heads={m.n_head} "
        f"d_model={m.n_embd} ctx={m.block_size} vocab={m.vocab_size}"
    )
