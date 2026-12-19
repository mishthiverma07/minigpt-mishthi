"""Training loop. Deliberately explicit -- no Trainer, no Lightning.

    python -m scripts.train --config configs/nano_char.yaml
    python -m scripts.train --config configs/tiny_tinystories.yaml --dry-run

Every line you need to defend in your report lives here: optimiser groups,
LR schedule, gradient accumulation, clipping, eval, checkpointing.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from minigpt.checkpoint import CSVLogger, Timer, save_checkpoint
from minigpt.config import Config, describe, load_config, pick_device, pick_dtype
from minigpt.data import estimate_loss, get_batch, load_tokens
from minigpt.model import build_model
from minigpt.tokenizer import load_tokenizer


# ------------------------------------------------------------------ optimiser
def configure_optimizers(model, weight_decay: float, lr: float, betas: tuple[float, float]):
    """Decay 2-D params (matrices, embeddings), never decay 1-D params (norms, biases).

    This is the single change that most reliably buys free points on small models.
    """
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def get_lr(it: int, cfg: Config) -> float:
    """Linear warmup then cosine decay to min_lr. (Chinchilla / GPT-3 recipe.)"""
    t = cfg.train
    if it < t.warmup_iters:
        return t.lr * (it + 1) / t.warmup_iters
    if it > t.max_iters:
        return t.min_lr
    ratio = (it - t.warmup_iters) / max(1, t.max_iters - t.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return t.min_lr + coeff * (t.lr - t.min_lr)


# ------------------------------------------------------------------ main
def train(cfg: Config, dry_run: bool = False) -> dict:
    t0 = time.time()
    torch.manual_seed(cfg.train.seed)
    device = pick_device(cfg.train.device)
    dtype = pick_dtype(cfg.train.dtype, device)
    ctx = (
        torch.autocast(device_type="cuda", dtype=dtype)
        if device == "cuda" and dtype != torch.float32
        else torch.autocast("cpu", enabled=False)
    )

    # ---- data ----
    train_data = load_tokens(cfg.train.data_dir, "train")
    val_data = load_tokens(cfg.train.data_dir, "val")
    tok = load_tokenizer(Path(cfg.train.data_dir) / "tokenizer.json")
    if cfg.model.vocab_size == 0:
        cfg.model.vocab_size = tok.vocab_size
    if tok.vocab_size > cfg.model.vocab_size:
        raise ValueError(
            f"tokenizer vocab {tok.vocab_size} > cfg.model.vocab_size {cfg.model.vocab_size}"
        )

    # ---- model / opt ----
    model = build_model(cfg.model).to(device)
    if cfg.train.compile and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]
    optimizer = configure_optimizers(
        model, cfg.train.weight_decay, cfg.train.lr, (cfg.train.beta1, cfg.train.beta2)
    )
    print(describe(cfg))
    print(f"actual params: {model.n_params()/1e6:.3f}M | device={device} dtype={dtype}")
    print(f"tokens: train={len(train_data):,} val={len(val_data):,}")

    logger = CSVLogger(Path(cfg.train.out_dir) / "log.csv") if cfg.train.log_csv else None
    best_val = float("inf")
    history = []
    tokens_seen = 0
    timer = Timer()

    model.train()
    for it in range(cfg.train.max_iters + 1):
        lr = get_lr(it, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # ---- eval ----
        if it % cfg.train.eval_interval == 0 or it == cfg.train.max_iters:
            losses = estimate_loss(model, {"train": train_data, "val": val_data}, cfg, device)
            ppl = math.exp(losses["val"])
            print(
                f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| val_ppl {ppl:8.2f} | lr {lr:.2e} | {timer.elapsed():6.1f}s"
            )
            history.append({"iter": it, **losses, "lr": lr})
            if logger:
                logger.log(
                    iter=it,
                    train_loss=losses["train"],
                    val_loss=losses["val"],
                    lr=lr,
                    tokens=tokens_seen,
                    tok_per_s=tokens_seen / max(timer.elapsed(), 1e-9),
                    elapsed_s=round(timer.elapsed(), 1),
                )
            if losses["val"] < best_val and not dry_run:
                best_val = losses["val"]
                save_checkpoint(model, optimizer, cfg, it, best_val, cfg.train.out_dir, "best")
            if dry_run and it >= cfg.train.eval_interval:
                print("[dry-run] stopping early")
                break
            if not dry_run:
                save_checkpoint(model, optimizer, cfg, it, best_val, cfg.train.out_dir, "last")

        if it == cfg.train.max_iters:
            break

        # ---- gradient accumulation ----
        optimizer.zero_grad(set_to_none=True)
        for micro in range(cfg.train.grad_accum_steps):
            x, y = get_batch(train_data, cfg.train.batch_size, cfg.model.block_size, device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg.train.grad_accum_steps
            loss.backward()
            tokens_seen += x.numel()

        if cfg.train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()

    total = time.time() - t0
    print(f"done in {total/60:.1f} min | best val loss {best_val:.4f} | tokens seen {tokens_seen:,}")
    return {"best_val": best_val, "history": history, "tokens_seen": tokens_seen, "minutes": total / 60}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="run 1 eval interval then exit (smoke test)")
    ap.add_argument("--max-iters", type=int, default=None, help="override max_iters")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_iters:
        cfg.train.max_iters = args.max_iters
    train(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
