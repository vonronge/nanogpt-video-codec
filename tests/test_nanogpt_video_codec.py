"""Unit tests for nanogpt-video-codec (Pillar 1 Storage + Pillar 2 AV1 OBU ConvNet)."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from av1_convnet import execute_av1_38frame_convnet
from model import GPT, GPTConfig, apply_zero_gather_gauge
from video_codec import compress_nanogpt_via_video_codec, encode_decode_weight_video_stack


def test_proposition1_zero_gather_gauge_exact_invariance() -> None:
    torch.manual_seed(7)
    cfg = GPTConfig(block_size=32, vocab_size=65, n_layer=4, n_head=4, n_embd=64, dropout=0.0, bias=True)
    model = GPT(cfg).eval()
    x = torch.randint(0, 65, (2, 24), dtype=torch.long)
    with torch.no_grad():
        logits_before, _ = model(x)
    stats = apply_zero_gather_gauge(model)
    with torch.no_grad():
        logits_after, _ = model(x)
    max_diff = float(torch.max(torch.abs(logits_before - logits_after)).item())
    assert max_diff < 1e-4, f"Expected exact gauge invariance (<1e-4), got {max_diff}"
    assert stats["aligned_mlp_corr"] > stats["unaligned_mlp_corr"]


def test_normal_vs_h264_hevc_av1_and_chroma_trap(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = GPTConfig(block_size=32, vocab_size=65, n_layer=4, n_head=4, n_embd=64, dropout=0.0, bias=True)
    base = GPT(cfg).eval()

    m_trap, s_trap = compress_nanogpt_via_video_codec(
        base, codec="h264", qp=20, apply_gauge=True, out_dir=tmp_path, tag="trap", allow_hw=False, naive_chroma_pack_trap=True
    )
    m_h264, s_h264 = compress_nanogpt_via_video_codec(
        base, codec="h264", qp=20, apply_gauge=True, out_dir=tmp_path, tag="h264", allow_hw=False
    )
    m_av1, s_av1 = compress_nanogpt_via_video_codec(
        base, codec="av1", qp=22, apply_gauge=True, out_dir=tmp_path, tag="av1", allow_hw=False
    )
    assert s_h264["trunk_snr_db"] > s_trap["trunk_snr_db"] + 8.0
    assert s_av1["trunk_snr_db"] > 20.0

    # Verify Star-GOP 2-frame random-access seek
    rng = np.random.default_rng(3)
    base_sheet = rng.standard_normal((1, 64, 64)).astype(np.float32)
    stack = np.repeat(base_sheet, 6, axis=0) + 0.05 * rng.standard_normal((6, 64, 64)).astype(np.float32)
    rec, bpw, meta = encode_decode_weight_video_stack(stack, codec="av1", qp=24, allow_hw=False, star_gop=True)
    assert rec.shape == stack.shape
    assert meta["worst_case_seek_frames"] == 2
    assert bpw < 6.0


def test_av1_38frame_obu_convnet_conformance(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    patches = rng.integers(0, 255, size=(12, 28, 28), dtype=np.uint8)
    ivf = tmp_path / "mini_convnet.ivf"
    feats, meta = execute_av1_38frame_convnet(patches, canvas_w=256, canvas_h=128, out_ivf=ivf)
    assert feats.shape == (12, 6 * (256 + 32))
    assert meta["total_frames"] == 38
    assert meta["trace_headers_rc"] == 0
    assert meta["libdav1d_rc"] == 0
    assert ivf.exists() and ivf.stat().st_size > 1000
