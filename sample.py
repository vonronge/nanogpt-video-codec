"""Sample Shakespeare text from Normal nanoGPT vs. H.264 (.mp4) vs. HEVC (.mp4) vs. AV1 (.ivf)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import GPT, GPTConfig
from train import evaluate_loss_and_bpc, prepare_shakespeare_data, train_shakespeare_nanogpt
from video_codec import compress_nanogpt_via_video_codec


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Shakespeare text from video-codec-compressed nanoGPT.")
    ap.add_argument("--ckpt", type=Path, default=Path("out/nanogpt_shakespeare.pt"))
    ap.add_argument("--codec", type=str, default="av1", choices=["normal", "h264", "hevc", "av1"])
    ap.add_argument("--qp", type=int, default=24)
    ap.add_argument("--no-gauge", action="store_true", help="Disable Proposition-1 Zero-Gather Gauge Alignment.")
    ap.add_argument("--prompt", type=str, default="ROMEO:\n")
    ap.add_argument("--tokens", type=int, default=240)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    if args.ckpt.exists():
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"])).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        _, val_ids, vocab = prepare_shakespeare_data(Path("data"))
    else:
        model, val_ids, vocab = train_shakespeare_nanogpt(out_ckpt=args.ckpt, device_str=args.device)

    if args.codec != "normal":
        model, stats = compress_nanogpt_via_video_codec(
            model,
            codec=args.codec,
            qp=args.qp,
            apply_gauge=not args.no_gauge,
            out_dir=args.ckpt.parent,
            tag="sample_nanogpt",
            allow_hw=(device.type == "cuda"),
        )
        ev = evaluate_loss_and_bpc(model, val_ids, block_size=model.config.block_size, device=device)
        print(
            f"[{args.codec.upper()}] {stats['effective_bpw']:.2f} bpw ({stats['compression_vs_fp16_x']:.2f}x vs FP16) | "
            f"SNR={stats['trunk_snr_db']:.2f} dB | val_ppl={ev['val_ppl']:.3f} | video={stats['video_path']}"
        )
    else:
        ev = evaluate_loss_and_bpc(model, val_ids, block_size=model.config.block_size, device=device)
        print(f"[NORMAL FP16] 16.00 bpw (1.00x) | val_ppl={ev['val_ppl']:.3f}")

    stoi, itos = vocab["stoi"], vocab["itos"]
    torch.manual_seed(2026)
    x = torch.tensor([[stoi.get(c, 0) for c in args.prompt]], dtype=torch.long, device=device)
    out_ids = model.generate(x, max_new_tokens=args.tokens, temperature=0.75, top_k=20)[0].tolist()
    print("-" * 72)
    print("".join(itos[int(i)] for i in out_ids))
    print("-" * 72)


if __name__ == "__main__":
    main()
