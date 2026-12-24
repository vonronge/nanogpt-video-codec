"""Head-to-head benchmark: Normal nanoGPT vs. H.264 (.mp4) vs. HEVC 10-bit (.mp4) vs. AV1 10-bit (.ivf),
plus Pillar-2 Normal 2D ConvNet vs. 136-Frame H.264 MP4 ConvNet vs. 38-Frame 10-Bit AV1 `.ivf` ConvNet.

Usage:
    python benchmark.py --device auto --out-dir out
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from av1_convnet import (
    execute_av1_38frame_convnet,
    execute_h264_136frame_convnet_baseline,
    fit_ridge_readout,
    load_mnist_subset,
)
from model import GPT, GPTConfig, apply_zero_gather_gauge, collect_nanogpt_weight_families
from train import evaluate_loss_and_bpc, prepare_shakespeare_data, train_shakespeare_nanogpt
from video_codec import (
    PersistentNVDECStreamer,
    compress_nanogpt_via_video_codec,
    probe_ffmpeg_hardware_codecs,
    quantize_nf4_zstd,
)


def sample_text(model: GPT, vocab_meta: Dict[str, Any], prompt: str = "ROMEO:\n", max_new_tokens: int = 160) -> str:
    stoi = vocab_meta["stoi"]
    itos = vocab_meta["itos"]
    dev = next(model.parameters()).device
    torch.manual_seed(2026)
    ids = [stoi.get(ch, 0) for ch in prompt]
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    y = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.75, top_k=20)[0].tolist()
    return "".join(itos[int(i)] for i in y)


class NormalPyTorchMicroConvNet(nn.Module):
    """Standard 2D ConvNet reference baseline on 28x28 MNIST digits."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 12, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(12, 24, kernel_size=3, padding=1)
        self.head = nn.Linear(24 * 7 * 7, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.max_pool2d(F.relu(self.conv1(x)), 2)
        h = F.max_pool2d(F.relu(self.conv2(h)), 2)
        return self.head(h.flatten(1))


def run_normal_pytorch_convnet(tr_x: np.ndarray, tr_y: np.ndarray, te_x: np.ndarray, te_y: np.ndarray, device: torch.device) -> float:
    torch.manual_seed(1337)
    net = NormalPyTorchMicroConvNet(10).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    x_tr = torch.from_numpy(tr_x[:, None, :, :].astype(np.float32) / 255.0).to(device)
    y_tr = torch.from_numpy(tr_y).to(device)
    x_te = torch.from_numpy(te_x[:, None, :, :].astype(np.float32) / 255.0).to(device)

    bsz = 128
    net.train()
    for _ in range(10):
        perm = torch.randperm(x_tr.size(0), device=device)
        for i0 in range(0, x_tr.size(0), bsz):
            idx = perm[i0 : i0 + bsz]
            loss = F.cross_entropy(net(x_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        preds = net(x_te).argmax(dim=-1).cpu().numpy()
    return 100.0 * float(np.mean(preds == te_y))


def run_full_benchmark(
    *,
    out_dir: Path = Path("out"),
    device_str: str = "auto",
    allow_hw: bool = True,
    max_iters: int = 750,
    skip_convnet: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    ckpt_path = out_dir / "nanogpt_shakespeare.pt"

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = GPTConfig(**ckpt["config"])
        base_model = GPT(cfg).to(device)
        base_model.load_state_dict(ckpt["model_state_dict"])
        _, val_ids, vocab_meta = prepare_shakespeare_data(Path("data"))
    else:
        base_model, val_ids, vocab_meta = train_shakespeare_nanogpt(
            out_ckpt=ckpt_path,
            max_iters=max_iters,
            n_layer=6,
            n_head=6,
            n_embd=192,
            block_size=128,
            device_str=str(device),
        )
    base_model.eval()

    # Verify Proposition-1 exact forward logit invariance before any compression
    gauge_test = copy.deepcopy(base_model)
    probe = torch.from_numpy(val_ids[:32].astype(np.int64)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits_pre, _ = gauge_test(probe)
    g_stats = apply_zero_gather_gauge(gauge_test)
    with torch.no_grad():
        logits_post, _ = gauge_test(probe)
    max_gauge_logit_diff = float(torch.max(torch.abs(logits_pre - logits_post)).item())

    base_eval = evaluate_loss_and_bpc(base_model, val_ids, block_size=base_model.config.block_size, device=device)
    base_sample = sample_text(base_model, vocab_meta)

    arms_results: List[Dict[str, Any]] = [
        {
            "arm": "0_Normal_FP16_Baseline",
            "codec": "fp16_raw",
            "bit_depth": 16,
            "apply_gauge": False,
            "effective_bpw": 16.0,
            "compression_vs_fp16_x": 1.0,
            "trunk_snr_db": None,
            **base_eval,
            "delta_val_ppl": 0.0,
            "sample_excerpt": base_sample[:140],
        }
    ]

    # Compare Normal vs. H.264 (naive 4:2:0 trap, unsorted H.264, gauge-aligned H.264), HEVC 10-bit, AV1 10-bit, and NF4+Zstd
    codec_configs = [
        ("1_H264_8b_Naive420_ChromaTrap", "h264", 22, True, False, True),
        ("2_H264_8b_Unsorted_RawY", "h264", 22, False, False, False),
        ("3_H264_8b_GaugeAligned_RawY", "h264", 22, True, False, False),
        ("4_H264_8b_GaugeAligned_TightQP30", "h264", 30, True, False, False),
        ("5_HEVC_10b_GaugeAligned_RawY", "hevc", 22, True, False, False),
        ("6_HEVC_10b_Lossless_RawY", "hevc", 0, True, True, False),
        ("7_AV1_10b_GaugeAligned_RawY", "av1", 26, True, False, False),
        ("8_AV1_10b_GaugeAligned_UltraLowQP38", "av1", 38, True, False, False),
    ]

    for arm_name, codec, qp, use_g, is_lossless, is_trap in codec_configs:
        dec_model, c_stats = compress_nanogpt_via_video_codec(
            base_model,
            codec=codec,
            qp=qp,
            apply_gauge=use_g,
            out_dir=out_dir,
            tag=arm_name.lower(),
            allow_hw=allow_hw,
            lossless=is_lossless,
            naive_chroma_pack_trap=is_trap,
        )
        ev = evaluate_loss_and_bpc(dec_model, val_ids, block_size=dec_model.config.block_size, device=device)
        samp = sample_text(dec_model, vocab_meta)
        arms_results.append(
            {
                "arm": arm_name,
                **c_stats,
                **ev,
                "delta_val_ppl": float(ev["val_ppl"] - base_eval["val_ppl"]),
                "sample_excerpt": samp[:140],
            }
        )

    # NF4 + Zstd baseline on identical gauge-aligned trunk weights
    nf4_model = copy.deepcopy(gauge_test)
    fams_nf4 = collect_nanogpt_weight_families(nf4_model)
    tot_bits = 0.0
    sq_s, sq_e = 0.0, 0.0
    tot_n = 0
    for fk, plist in fams_nf4.items():
        st = np.stack([p.detach().float().cpu().numpy() for p in plist], axis=0)
        rec_st, bpw_f, _ = quantize_nf4_zstd(st, group_size=64)
        tot_bits += bpw_f * float(st.size)
        tot_n += st.size
        sq_s += float(np.sum(st.astype(np.float64) ** 2))
        sq_e += float(np.sum((st.astype(np.float64) - rec_st.astype(np.float64)) ** 2))
        with torch.no_grad():
            for li, p in enumerate(plist):
                p.data.copy_(torch.from_numpy(rec_st[li]).to(device=p.device, dtype=p.dtype))
    nf4_bpw = tot_bits / max(1, tot_n)
    nf4_snr = 10.0 * math.log10((sq_s + 1e-12) / (sq_e + 1e-12)) if "math" in globals() else float(10.0 * np.log10((sq_s + 1e-12) / (sq_e + 1e-12)))
    nf4_ev = evaluate_loss_and_bpc(nf4_model, val_ids, block_size=nf4_model.config.block_size, device=device)
    arms_results.append(
        {
            "arm": "9_NF4_Group64_Zstd_Baseline",
            "codec": "nf4_zstd",
            "bit_depth": 4,
            "apply_gauge": True,
            "effective_bpw": float(nf4_bpw),
            "compression_vs_fp16_x": float(16.0 / nf4_bpw),
            "trunk_snr_db": float(nf4_snr),
            **nf4_ev,
            "delta_val_ppl": float(nf4_ev["val_ppl"] - base_eval["val_ppl"]),
            "sample_excerpt": sample_text(nf4_model, vocab_meta)[:140],
        }
    )

    # Persistent streamer smoke-benchmark on the saved AV1 `.ivf`
    av1_arm = next(a for a in arms_results if a["arm"] == "7_AV1_10b_GaugeAligned_RawY")
    with PersistentNVDECStreamer(
        Path(av1_arm["video_path"]),
        av1_arm["frame_hw"][0],
        av1_arm["frame_hw"][1],
        bit_depth=10,
        allow_hw=allow_hw,
    ) as streamer:
        streamed_y = streamer.read_y_frames(av1_arm["video_frames"])
        persistent_decoder = streamer.decoder
        assert streamed_y.shape[0] == av1_arm["video_frames"]

    # Pillar 2 comparison: Normal PyTorch ConvNet vs. 136-Frame H.264 MP4 ConvNet vs. 38-Frame 10-Bit AV1 `.ivf` ConvNet
    pillar2_results: Dict[str, Any] = {}
    if not skip_convnet:
        tr_x, tr_y, te_x, te_y = load_mnist_subset(n_train=4080, n_test=2040)
        normal_cnn_acc = run_normal_pytorch_convnet(tr_x, tr_y, te_x, te_y, device)

        # Tile 4080 train digits across 2 frames of 2040 tiles, and 2040 test digits in 1 single 1920x1152 frame!
        tr_f1, _ = execute_av1_38frame_convnet(tr_x[:2040])
        tr_f2, _ = execute_av1_38frame_convnet(tr_x[2040:4080])
        te_f_av1, av1_meta = execute_av1_38frame_convnet(te_x, out_ivf=out_dir / "mnist_2040tiles_av1_10b.ivf")
        av1_cnn_acc = fit_ridge_readout(np.concatenate([tr_f1, tr_f2], axis=0), tr_y, te_f_av1, te_y)

        h_tr1, _ = execute_h264_136frame_convnet_baseline(tr_x[:2040])
        h_tr2, _ = execute_h264_136frame_convnet_baseline(tr_x[2040:4080])
        h_te, h264_meta = execute_h264_136frame_convnet_baseline(te_x)
        h264_cnn_acc = fit_ridge_readout(np.concatenate([h_tr1, h_tr2], axis=0), tr_y, h_te, te_y)

        pillar2_results = {
            "parallel_tiles_per_frame": 2040,
            "normal_pytorch_convnet_acc_pct": normal_cnn_acc,
            "h264_8bit_136frame_convnet_acc_pct": h264_cnn_acc,
            "av1_10bit_38frame_convnet_acc_pct": av1_cnn_acc,
            "av1_vs_h264_acc_gain_pts": av1_cnn_acc - h264_cnn_acc,
            "av1_frame_reduction_vs_h264_x": 136.0 / 38.0,
            "av1_bitstream_meta": av1_meta,
            "h264_bitstream_meta": h264_meta,
        }

    summary = {
        "model": "nanoGPT-Shakespeare",
        "total_params": int(base_model.get_num_params(non_embedding=False)),
        "non_embedding_params": int(base_model.get_num_params(non_embedding=True)),
        "config": base_model.config.__dict__,
        "hardware_codecs_detected": probe_ffmpeg_hardware_codecs(allow_hw=allow_hw),
        "persistent_streamer_decoder": persistent_decoder,
        "proposition1_zero_gather_gauge": {
            "max_fp32_logit_diff": max_gauge_logit_diff,
            **g_stats,
        },
        "pillar1_nanogpt_storage_comparison": arms_results,
        "pillar2_mnist_convnet_comparison": pillar2_results,
    }

    out_json = out_dir / "nanogpt_video_codec_benchmark.json"
    txt = json.dumps(summary, indent=2)
    assert "\u2014" not in txt
    out_json.write_text(txt + "\n", encoding="utf-8")

    print("\n=== PILLAR 1: Normal nanoGPT vs. H.264 (.mp4) vs. HEVC 10-Bit (.mp4) vs. AV1 10-Bit (.ivf) ===")
    print(f"{'Arm':38s} | {'bpw':>6s} | {'Comp':>6s} | {'SNR(dB)':>8s} | {'ValPPL':>7s} | {'ValBPC':>6s}")
    print("-" * 84)
    for row in arms_results:
        snr_s = "   inf" if row["trunk_snr_db"] is None else f"{row['trunk_snr_db']:6.2f}"
        print(
            f"{row['arm']:38s} | {row['effective_bpw']:6.2f} | {row['compression_vs_fp16_x']:5.2f}x | "
            f"{snr_s:>8s} | {row['val_ppl']:7.3f} | {row['val_bpc']:6.3f}"
        )

    if pillar2_results:
        print("\n=== PILLAR 2: Normal 2D ConvNet vs. 136-Frame 8-Bit H.264 vs. 38-Frame 10-Bit AV1 (2,040 MNIST Tiles/Frame) ===")
        print(f"  Normal PyTorch 2D ConvNet (SM-executed):      {pillar2_results['normal_pytorch_convnet_acc_pct']:.2f}%")
        print(f"  8-Bit H.264 MP4 ConvNet (136 frames):         {pillar2_results['h264_8bit_136frame_convnet_acc_pct']:.2f}%")
        print(f"  10-Bit AV1 .ivf OBU ConvNet (38 frames):      {pillar2_results['av1_10bit_38frame_convnet_acc_pct']:.2f}% (+{pillar2_results['av1_vs_h264_acc_gain_pts']:.2f} pts vs H.264)")

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Normal nanoGPT vs. H.264, HEVC 10-bit, and AV1 10-bit Video Codecs.")
    ap.add_argument("--out-dir", type=Path, default=Path("out"))
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-hw", action="store_true", help="Force CPU software codecs instead of NVENC/NVDEC.")
    ap.add_argument("--max-iters", type=int, default=750)
    ap.add_argument("--skip-convnet", action="store_true")
    args = ap.parse_args()
    run_full_benchmark(
        out_dir=args.out_dir,
        device_str=args.device,
        allow_hw=not args.no_hw,
        max_iters=args.max_iters,
        skip_convnet=args.skip_convnet,
    )


if __name__ == "__main__":
    main()
