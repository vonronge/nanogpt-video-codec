"""Train a standard Karpathy-style nanoGPT on Tiny Shakespeare.

Auto-downloads Tiny Shakespeare (`input.txt`, ~1.1 MB) on first run, trains a
character-level GPT, and saves the checkpoint to `out/nanogpt_shakespeare.pt`.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any, Dict, Tuple
import urllib.request

import numpy as np
import torch

from model import GPT, GPTConfig

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def prepare_shakespeare_data(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    txt_path = data_dir / "input.txt"
    if not txt_path.exists() or txt_path.stat().st_size < 10_000:
        urllib.request.urlretrieve(SHAKESPEARE_URL, str(txt_path))
    text = txt_path.read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = len(ids)
    train_ids = ids[: int(n * 0.9)]
    val_ids = ids[int(n * 0.9) :]
    return train_ids, val_ids, {"vocab_size": len(chars), "stoi": stoi, "itos": itos}


def get_batch(
    split_ids: np.ndarray, block_size: int, batch_size: int, device: torch.device, rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    ix = rng.integers(0, len(split_ids) - block_size - 1, size=(batch_size,))
    x = torch.stack([torch.from_numpy(split_ids[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(split_ids[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_loss_and_bpc(
    model: GPT, val_ids: np.ndarray, *, block_size: int, device: torch.device, eval_batches: int = 24, batch_size: int = 16
) -> Dict[str, float]:
    """Deterministic validation cross-entropy loss, perplexity, and bits-per-character (bpc)."""
    model.eval()
    rng = np.random.default_rng(1337)
    losses = []
    for _ in range(eval_batches):
        xb, yb = get_batch(val_ids, block_size, batch_size, device, rng)
        _, loss = model(xb, yb)
        assert loss is not None
        losses.append(float(loss.item()))
    mean_loss = float(np.mean(losses))
    return {
        "val_loss": mean_loss,
        "val_ppl": float(math.exp(min(20.0, mean_loss))),
        "val_bpc": float(mean_loss / math.log(2.0)),
    }


def train_shakespeare_nanogpt(
    *,
    out_ckpt: Path = Path("out/nanogpt_shakespeare.pt"),
    data_dir: Path = Path("data"),
    n_layer: int = 6,
    n_head: int = 6,
    n_embd: int = 192,
    block_size: int = 128,
    max_iters: int = 600,
    batch_size: int = 32,
    lr: float = 2e-3,
    device_str: str = "auto",
) -> Tuple[GPT, np.ndarray, Dict[str, Any]]:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    torch.manual_seed(1337)
    train_ids, val_ids, meta = prepare_shakespeare_data(data_dir)
    cfg = GPTConfig(
        block_size=block_size,
        vocab_size=meta["vocab_size"],
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=0.0,
        bias=True,
    )
    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    rng = np.random.default_rng(42)

    t0 = time.time()
    model.train()
    for step in range(1, max_iters + 1):
        xb, yb = get_batch(train_ids, block_size, batch_size, device, rng)
        _, loss = model(xb, yb)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 150 == 0 or step == max_iters:
            print(f"[train] step {step:4d}/{max_iters} | train_loss={loss.item():.4f} | elapsed={time.time()-t0:.1f}s")

    metrics = evaluate_loss_and_bpc(model, val_ids, block_size=block_size, device=device)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg.__dict__,
            "vocab": meta,
            "val_metrics": metrics,
        },
        out_ckpt,
    )
    print(f"[train] Saved nanoGPT ({model.get_num_params():,} params) -> {out_ckpt} | val_loss={metrics['val_loss']:.4f} | val_bpc={metrics['val_bpc']:.3f}")
    return model, val_ids, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Train nanoGPT on Tiny Shakespeare.")
    ap.add_argument("--out", type=Path, default=Path("out/nanogpt_shakespeare.pt"))
    ap.add_argument("--max-iters", type=int, default=600)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=192)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    train_shakespeare_nanogpt(
        out_ckpt=args.out,
        max_iters=args.max_iters,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
