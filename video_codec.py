"""Pillar 1: Hardware Video Codec Storage & Persistent NVDEC Streaming for nanoGPT.

Supports direct head-to-head comparison across:
- Normal uncompressed FP32 / FP16 nanoGPT weights
- 8-bit H.264 Raw-Y (`h264_nvenc` -> `h264_cuvid` or `libx264` -> native `h264`, `.mp4`)
- 8-bit H.264 Naive 4:2:0 Chroma-Packed trap ablation (`U/V` quarter-resolution corruption)
- 10-bit HEVC Main10 P010 Raw-Y (`hevc_nvenc` -> `hevc_cuvid` or `libx265`, `.mp4`)
- 10-bit HEVC RExt Lossless (`hevc_nvenc` -> `hevc_cuvid` or `libx265`, `.mp4`)
- 10-bit AV1 Main10 P010 Raw-Y (`av1_nvenc` -> `av1_cuvid` or `libsvtav1` -> `libdav1d`, `.ivf`)
- NF4 (4-bit NormalFloat, group=64) + Zstd baseline
- 1-Hop Star-GOP continual skill cartridges (`O(1)` 2-frame random-access seek)
- Persistent pre-warmed `NVDEC` streaming behind early transformer prelude layers
"""
from __future__ import annotations

import copy
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GPT, GPTConfig, apply_zero_gather_gauge, collect_nanogpt_weight_families

try:
    import zstandard as zstd  # type: ignore
except Exception:
    zstd = None


_NF4_LEVELS = np.asarray(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)

_CODEC_CAPS_CACHE: Optional[Dict[str, bool]] = None


def _ffmpeg_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["SVT_LOG"] = "1"
    return env


def compress_sidecar_bytes(payload: bytes) -> bytes:
    if zstd is not None:
        return zstd.ZstdCompressor(level=3).compress(payload)
    return zlib.compress(payload, level=6)


def probe_ffmpeg_hardware_codecs(allow_hw: bool = True) -> Dict[str, bool]:
    """Detect active NVENC / NVDEC hardware codecs in FFmpeg with automatic software fallback."""
    global _CODEC_CAPS_CACHE
    if not allow_hw:
        return {k: False for k in ("h264_nvenc", "hevc_nvenc", "av1_nvenc", "h264_cuvid", "hevc_cuvid", "av1_cuvid")}
    if _CODEC_CAPS_CACHE is not None:
        return dict(_CODEC_CAPS_CACHE)

    enc_txt = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=False).stdout
    dec_txt = subprocess.run(["ffmpeg", "-hide_banner", "-decoders"], capture_output=True, text=True, check=False).stdout
    caps = {k: False for k in ("h264_nvenc", "hevc_nvenc", "av1_nvenc", "h264_cuvid", "hevc_cuvid", "av1_cuvid")}

    if not torch.cuda.is_available():
        _CODEC_CAPS_CACHE = caps
        return dict(caps)

    with tempfile.TemporaryDirectory(prefix="vc_probe_") as td:
        td_p = Path(td)
        raw8 = td_p / "p8.yuv"
        raw10 = td_p / "p10.yuv"
        y8 = np.full((2, 256, 256), 128, dtype=np.uint8)
        uv8 = np.full((2, 128, 128), 128, dtype=np.uint8)
        raw8.write_bytes(b"".join(y8[i].tobytes() + uv8[i].tobytes() + uv8[i].tobytes() for i in range(2)))

        y10 = np.full((2, 256, 256), 512, dtype="<u2")
        uv10 = np.full((2, 128, 128), 512, dtype="<u2")
        raw10.write_bytes(b"".join(y10[i].tobytes() + uv10[i].tobytes() + uv10[i].tobytes() for i in range(2)))

        probes = [
            ("h264_nvenc", "h264_cuvid", "yuv420p", raw8, td_p / "t264.mp4"),
            ("hevc_nvenc", "hevc_cuvid", "yuv420p10le", raw10, td_p / "t265.mp4"),
            ("av1_nvenc", "av1_cuvid", "yuv420p10le", raw10, td_p / "tav1.ivf"),
        ]
        for enc_k, dec_k, pix, src_f, dst_f in probes:
            if enc_k in enc_txt:
                pe = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        pix,
                        "-s:v",
                        "256x256",
                        "-r",
                        "30",
                        "-i",
                        str(src_f),
                        "-c:v",
                        enc_k,
                        str(dst_f),
                    ],
                    capture_output=True,
                    check=False,
                    timeout=8.0,
                    env=_ffmpeg_env(),
                )
                if pe.returncode == 0 and dst_f.exists() and dst_f.stat().st_size > 0:
                    caps[enc_k] = True
                    if dec_k in dec_txt:
                        try:
                            pd = subprocess.run(
                                [
                                    "ffmpeg",
                                    "-hide_banner",
                                    "-loglevel",
                                    "error",
                                    "-c:v",
                                    dec_k,
                                    "-i",
                                    str(dst_f),
                                    "-f",
                                    "null",
                                    "-",
                                ],
                                capture_output=True,
                                check=False,
                                timeout=5.0,
                                env=_ffmpeg_env(),
                            )
                            caps[dec_k] = pd.returncode == 0
                        except subprocess.TimeoutExpired:
                            caps[dec_k] = False

    _CODEC_CAPS_CACHE = caps
    return dict(caps)


def _pack_raw_y_planar(y_frames: np.ndarray, *, bit_depth: int) -> bytes:
    """Pack `(T, H, W)` integer luma frames with neutral `U = V = 2^(b-1)` (`4:2:0` safe!)."""
    t_len, h, w = y_frames.shape
    chunks: List[bytes] = []
    if bit_depth == 8:
        uv = np.full((h // 2, w // 2), 128, dtype=np.uint8).tobytes()
        y_u8 = np.asarray(y_frames, dtype=np.uint8)
        for ti in range(t_len):
            chunks.append(y_u8[ti].tobytes())
            chunks.append(uv)
            chunks.append(uv)
    else:
        uv = np.full((h // 2, w // 2), 512, dtype="<u2").tobytes()
        y_u16 = np.asarray(y_frames, dtype="<u2")
        for ti in range(t_len):
            chunks.append(y_u16[ti].tobytes())
            chunks.append(uv)
            chunks.append(uv)
    return b"".join(chunks)


def _unpack_raw_y_planar(raw: bytes, t_len: int, h: int, w: int, *, bit_depth: int) -> np.ndarray:
    bps = 1 if bit_depth == 8 else 2
    dt = np.uint8 if bit_depth == 8 else "<u2"
    y_bytes = h * w * bps
    uv_bytes = (h // 2) * (w // 2) * bps
    stride = y_bytes + 2 * uv_bytes
    out = np.empty((t_len, h, w), dtype=np.uint16)
    for ti in range(t_len):
        off = ti * stride
        out[ti] = np.frombuffer(raw, dtype=dt, count=h * w, offset=off).reshape(h, w).astype(np.uint16)
    return out


def encode_decode_weight_video_stack(
    stack: np.ndarray,
    *,
    codec: str,
    qp: int,
    out_video_path: Optional[Path] = None,
    allow_hw: bool = True,
    lossless: bool = False,
    star_gop: bool = False,
    naive_chroma_pack_trap: bool = False,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Encode & decode a `(T, H, W)` float32 weight stack via H.264 (8-bit), HEVC (10-bit), or AV1 (10-bit).

    - `codec="h264"`: 8-bit `[0..255]` Raw-Y (`U=V=128`) in `.mp4` (`h264_nvenc`/`h264_cuvid` or `libx264`).
    - `codec="hevc"`: 10-bit `[0..1023]` Raw-Y (`U=V=512`) in `.mp4` (`hevc_nvenc`/`hevc_cuvid` or `libx265`).
    - `codec="av1"`: 10-bit `[0..1023]` Raw-Y (`U=V=512`) in `.ivf` (`av1_nvenc`/`av1_cuvid` or `libsvtav1`/`libdav1d`).
    """
    assert codec in ("h264", "hevc", "av1"), f"Unsupported codec={codec!r}"
    bit_depth = 8 if codec == "h264" else 10
    q_max = 255.0 if bit_depth == 8 else 1023.0
    q_int_max = 255 if bit_depth == 8 else 1023
    pix_fmt = "yuv420p" if bit_depth == 8 else "yuv420p10le"
    ext = ".ivf" if codec == "av1" else ".mp4"

    orig_t, orig_h, orig_w = stack.shape
    min_dim = 128 if allow_hw else 64
    pad_h = max(min_dim, ((orig_h + 15) // 16) * 16)
    pad_w = max(min_dim, ((orig_w + 15) // 16) * 16)
    work = (
        np.pad(stack, ((0, 0), (0, pad_h - orig_h), (0, pad_w - orig_w)), mode="edge")
        if (pad_h != orig_h or pad_w != orig_w)
        else stack.copy()
    )

    # Row-wise affine dynamic range calibration `(T, H, 1)` stored in FP16 sidecar
    r_min = np.min(work, axis=-1, keepdims=True).astype(np.float16)
    r_max = np.max(work, axis=-1, keepdims=True).astype(np.float16)
    span = np.maximum(r_max.astype(np.float32) - r_min.astype(np.float32), 1e-12)
    scale = (span / q_max).astype(np.float32)
    q_frames = np.clip(np.round((work - r_min.astype(np.float32)) / scale), 0, q_int_max).astype(np.uint16)
    sidecar_bytes = len(compress_sidecar_bytes(r_min.tobytes() + r_max.tobytes()))

    caps = probe_ffmpeg_hardware_codecs(allow_hw=allow_hw)

    with tempfile.TemporaryDirectory(prefix=f"nanogpt_{codec}_") as td:
        td_p = Path(td)

        def _transcode_segment(seg_q: np.ndarray, seg_path: Path) -> Tuple[np.ndarray, int, str, str]:
            nt, sh, sw = seg_q.shape
            raw_in = td_p / "in.yuv"

            if naive_chroma_pack_trap:
                # Deliberate 4:2:0 Chroma Trap demonstration: packs weights into quarter-res U/V planes!
                flat = seg_q.reshape(nt, -1)
                y_part = flat[:, : (sh * sw * 2) // 3]
                y_img = np.zeros((nt, sh, sw), dtype=np.uint8 if bit_depth == 8 else "<u2")
                y_img.reshape(nt, -1)[:, : y_part.shape[1]] = y_part
                uv_len = (sh // 2) * (sw // 2)
                u_img = np.zeros((nt, sh // 2, sw // 2), dtype=np.uint8 if bit_depth == 8 else "<u2")
                v_img = np.zeros((nt, sh // 2, sw // 2), dtype=np.uint8 if bit_depth == 8 else "<u2")
                rem = flat[:, y_part.shape[1] :]
                u_take = min(rem.shape[1], uv_len)
                u_img.reshape(nt, -1)[:, :u_take] = rem[:, :u_take]
                if rem.shape[1] > uv_len:
                    v_take = min(rem.shape[1] - uv_len, uv_len)
                    v_img.reshape(nt, -1)[:, :v_take] = rem[:, uv_len : uv_len + v_take]
                raw_in.write_bytes(
                    b"".join(y_img[i].tobytes() + u_img[i].tobytes() + v_img[i].tobytes() for i in range(nt))
                )
            else:
                raw_in.write_bytes(_pack_raw_y_planar(seg_q, bit_depth=bit_depth))

            base_in = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                pix_fmt,
                "-s:v",
                f"{sw}x{sh}",
                "-r",
                "30",
                "-i",
                str(raw_in),
            ]

            if codec == "h264":
                if caps["h264_nvenc"] and not lossless and sh >= 160 and sw >= 160:
                    enc_used = "h264_nvenc"
                    cmd_e = [*base_in, "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", str(qp), "-pix_fmt", pix_fmt, str(seg_path)]
                else:
                    enc_used = "libx264"
                    crf_v = "0" if lossless else str(qp)
                    cmd_e = [*base_in, "-c:v", "libx264", "-preset", "fast", "-crf", crf_v, "-pix_fmt", pix_fmt, str(seg_path)]
                dec_used = "h264_cuvid" if (caps["h264_cuvid"] and not lossless) else "h264"
                dec_flags = ["-c:v", "h264_cuvid"] if dec_used == "h264_cuvid" else []
            elif codec == "hevc":
                if caps["hevc_nvenc"] and sh >= 256 and sw >= 256:
                    enc_used = "hevc_nvenc"
                    if lossless:
                        cmd_e = [*base_in, "-c:v", "hevc_nvenc", "-preset", "p4", "-tune", "lossless", "-pix_fmt", pix_fmt, str(seg_path)]
                    else:
                        cmd_e = [*base_in, "-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", str(qp), "-pix_fmt", pix_fmt, str(seg_path)]
                else:
                    enc_used = "libx265"
                    x265_p = "lossless=1:log-level=none" if lossless else "log-level=none"
                    cmd_e = [*base_in, "-c:v", "libx265", "-preset", "fast", "-crf", str(qp), "-x265-params", x265_p, "-pix_fmt", pix_fmt, str(seg_path)]
                dec_used = "hevc_cuvid" if caps["hevc_cuvid"] else "hevc"
                dec_flags = ["-c:v", "hevc_cuvid"] if dec_used == "hevc_cuvid" else []
            else:
                if caps["av1_nvenc"] and not lossless and sh >= 256 and sw >= 256:
                    enc_used = "av1_nvenc"
                    nvenc_q = min(255, max(1, int(round(float(qp) * 3.85)))) if qp <= 63 else int(qp)
                    cmd_e = [*base_in, "-c:v", "av1_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", str(nvenc_q), "-pix_fmt", "p010le", str(seg_path)]
                elif lossless:
                    enc_used = "libaom-av1"
                    cmd_e = [*base_in, "-c:v", "libaom-av1", "-cpu-used", "8", "-usage", "realtime", "-aom-params", "lossless=1", "-pix_fmt", pix_fmt, str(seg_path)]
                else:
                    enc_used = "libsvtav1"
                    cmd_e = [*base_in, "-c:v", "libsvtav1", "-preset", "8", "-crf", str(qp), "-pix_fmt", pix_fmt, str(seg_path)]
                dec_used = "av1_cuvid" if caps["av1_cuvid"] else "libdav1d"
                dec_flags = ["-c:v", dec_used]

            pe = subprocess.run(cmd_e, capture_output=True, check=False, env=_ffmpeg_env())
            if pe.returncode != 0 and enc_used.endswith("_nvenc"):
                # Graceful fallback if NVENC session limit is saturated by co-resident processes
                return _transcode_fallback_sw(seg_q, seg_path, base_in, pix_fmt)

            assert pe.returncode == 0, f"FFmpeg encode failed ({enc_used}): {pe.stderr.decode()}"
            b_sz = int(seg_path.stat().st_size)

            pd = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", *dec_flags, "-i", str(seg_path), "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
                capture_output=True,
                check=False,
                env=_ffmpeg_env(),
            )
            if pd.returncode != 0 and dec_flags:
                dec_used = "software_fallback"
                pd = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(seg_path), "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"],
                    capture_output=True,
                    check=True,
                    env=_ffmpeg_env(),
                )
            assert pd.returncode == 0, f"FFmpeg decode failed ({dec_used})"

            if naive_chroma_pack_trap:
                bps = 1 if bit_depth == 8 else 2
                dt = np.uint8 if bit_depth == 8 else "<u2"
                y_b = sh * sw * bps
                uv_b = (sh // 2) * (sw // 2) * bps
                st = y_b + 2 * uv_b
                out_q = np.zeros_like(seg_q)
                flat_out = out_q.reshape(nt, -1)
                y_take = (sh * sw * 2) // 3
                for ti in range(nt):
                    off = ti * st
                    yb = np.frombuffer(pd.stdout, dtype=dt, count=sh * sw, offset=off).astype(np.uint16)
                    ub = np.frombuffer(pd.stdout, dtype=dt, count=(sh // 2) * (sw // 2), offset=off + y_b).astype(np.uint16)
                    vb = np.frombuffer(pd.stdout, dtype=dt, count=(sh // 2) * (sw // 2), offset=off + y_b + uv_b).astype(np.uint16)
                    # Nearest-neighbor upsample of 4:2:0 subsampled chroma shows severe 3/4 weight loss!
                    u_up = np.repeat(np.repeat(ub.reshape(sh // 2, sw // 2), 2, axis=0), 2, axis=1).reshape(-1)
                    flat_out[ti, :y_take] = yb[:y_take]
                    rem_n = flat_out.shape[1] - y_take
                    flat_out[ti, y_take:] = u_up[:rem_n]
                return out_q, b_sz, enc_used, dec_used

            dec_q = _unpack_raw_y_planar(pd.stdout, nt, sh, sw, bit_depth=bit_depth)
            return dec_q, b_sz, enc_used, dec_used

        def _transcode_fallback_sw(seg_q: np.ndarray, seg_path: Path, base_in: List[str], p_fmt: str) -> Tuple[np.ndarray, int, str, str]:
            if codec == "h264":
                enc_u = "libx264"
                cmd = [*base_in, "-c:v", "libx264", "-preset", "fast", "-crf", str(qp), "-pix_fmt", p_fmt, str(seg_path)]
            elif codec == "hevc":
                enc_u = "libx265"
                x_p = "lossless=1:log-level=none" if lossless else "log-level=none"
                cmd = [*base_in, "-c:v", "libx265", "-preset", "fast", "-crf", str(qp), "-x265-params", x_p, "-pix_fmt", p_fmt, str(seg_path)]
            else:
                enc_u = "libsvtav1"
                cmd = [*base_in, "-c:v", "libsvtav1", "-preset", "8", "-crf", str(qp), "-pix_fmt", p_fmt, str(seg_path)]
            subprocess.run(cmd, check=True, env=_ffmpeg_env(), stderr=subprocess.DEVNULL)
            b_sz = int(seg_path.stat().st_size)
            pd = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(seg_path), "-f", "rawvideo", "-pix_fmt", p_fmt, "-"],
                capture_output=True,
                check=True,
                env=_ffmpeg_env(),
            )
            return _unpack_raw_y_planar(pd.stdout, seg_q.shape[0], seg_q.shape[1], seg_q.shape[2], bit_depth=bit_depth), b_sz, enc_u, "software"

        target_vid = out_video_path if out_video_path is not None else (td_p / f"weights{ext}")
        target_vid.parent.mkdir(parents=True, exist_ok=True)

        if star_gop and orig_t > 2:
            anc_p = td_p / f"anchor{ext}"
            anc_q, anc_bytes, enc_u, dec_u = _transcode_segment(q_frames[:1], anc_p)
            dec_all = np.empty_like(q_frames)
            dec_all[0] = anc_q[0]
            tot_vid_bytes = anc_bytes
            for ti in range(1, orig_t):
                p_vid = target_vid if (ti == orig_t - 1 and out_video_path is not None) else (td_p / f"star_{ti}{ext}")
                pair_q, pair_b, _, _ = _transcode_segment(np.stack([q_frames[0], q_frames[ti]], axis=0), p_vid)
                dec_all[ti] = pair_q[1]
                tot_vid_bytes += max(24, pair_b - anc_bytes)
            seek_frames = 2
        else:
            dec_all, tot_vid_bytes, enc_u, dec_u = _transcode_segment(q_frames, target_vid)
            seek_frames = orig_t

    rec_pad = dec_all.astype(np.float32) * scale + r_min.astype(np.float32)
    rec = rec_pad[:, :orig_h, :orig_w]
    area_ratio = float(orig_h * orig_w) / float(pad_h * pad_w)
    eff_bytes = float(tot_vid_bytes + sidecar_bytes) * area_ratio
    bpw = (8.0 * eff_bytes) / float(stack.size)
    sq_sig = float(np.sum(stack.astype(np.float64) ** 2))
    sq_err = float(np.sum((stack.astype(np.float64) - rec.astype(np.float64)) ** 2))
    snr_db = 10.0 * math.log10((sq_sig + 1e-12) / (sq_err + 1e-12))

    return rec, bpw, {
        "codec": codec,
        "bit_depth": bit_depth,
        "encoder_used": enc_u,
        "decoder_used": dec_u,
        "video_bytes": tot_vid_bytes,
        "sidecar_bytes": sidecar_bytes,
        "bpw": bpw,
        "compression_vs_fp16_x": 16.0 / max(bpw, 1e-6),
        "snr_db": snr_db,
        "worst_case_seek_frames": seek_frames,
        "video_path": str(out_video_path) if out_video_path is not None else None,
    }


def quantize_nf4_zstd(stack: np.ndarray, group_size: int = 64) -> Tuple[np.ndarray, float, float]:
    """4-bit NormalFloat (`NF4`, group=64) + Zstd baseline returning `(reconstructed, bpw, snr_db)`."""
    flat = stack.astype(np.float32).reshape(-1)
    pad = (group_size - (flat.size % group_size)) % group_size
    flat_p = np.pad(flat, (0, pad)) if pad else flat
    groups = flat_p.reshape(-1, group_size)
    absmax = np.max(np.abs(groups), axis=-1, keepdims=True).astype(np.float16)
    af = np.maximum(absmax.astype(np.float32), 1e-12)
    normed = groups / af
    idx = np.argmin(np.abs(normed[:, :, None] - _NF4_LEVELS[None, None, :]), axis=-1).astype(np.uint8)
    packed = ((idx[:, 0::2] << 4) | idx[:, 1::2]).tobytes()
    comp_b = len(compress_sidecar_bytes(packed)) + len(compress_sidecar_bytes(absmax.tobytes()))
    rec = (_NF4_LEVELS[idx] * af).reshape(-1)[: flat.size].reshape(stack.shape)
    bpw = (8.0 * float(comp_b)) / float(stack.size)
    sq_sig = float(np.sum(stack.astype(np.float64) ** 2))
    sq_err = float(np.sum((stack.astype(np.float64) - rec.astype(np.float64)) ** 2))
    snr_db = 10.0 * math.log10((sq_sig + 1e-12) / (sq_err + 1e-12))
    return rec, bpw, snr_db


def _pack_families_unified(
    fams: Dict[str, np.ndarray], *, sheet_h: int, sheet_w: int
) -> Tuple[np.ndarray, List[Tuple[str, Tuple[int, int, int], int, int, int, int]]]:
    frames: List[np.ndarray] = []
    manifest: List[Tuple[str, Tuple[int, int, int], int, int, int, int]] = []
    for fk, arr in fams.items():
        tf, hf, wf = arr.shape
        nh = (hf + sheet_h - 1) // sheet_h
        nw = (wf + sheet_w - 1) // sheet_w
        hp, wp = nh * sheet_h, nw * sheet_w
        pad_arr = np.pad(arr, ((0, 0), (0, hp - hf), (0, wp - wf)), mode="edge") if (hp != hf or wp != wf) else arr
        s_idx = len(frames)
        for bh in range(nh):
            for bw_i in range(nw):
                tile_seq = pad_arr[:, bh * sheet_h : (bh + 1) * sheet_h, bw_i * sheet_w : (bw_i + 1) * sheet_w]
                for ti in range(tf):
                    frames.append(tile_seq[ti])
        manifest.append((fk, (tf, hf, wf), nh, nw, s_idx, len(frames)))
    return np.stack(frames, axis=0).astype(np.float32), manifest


def _unpack_families_unified(
    unified: np.ndarray,
    manifest: List[Tuple[str, Tuple[int, int, int], int, int, int, int]],
    *,
    sheet_h: int,
    sheet_w: int,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for fk, (tf, hf, wf), nh, nw, s_idx, _ in manifest:
        rec_p = np.empty((tf, nh * sheet_h, nw * sheet_w), dtype=np.float32)
        cur = s_idx
        for bh in range(nh):
            for bw_i in range(nw):
                rec_p[:, bh * sheet_h : (bh + 1) * sheet_h, bw_i * sheet_w : (bw_i + 1) * sheet_w] = unified[cur : cur + tf]
                cur += tf
        out[fk] = rec_p[:, :hf, :wf]
    return out


@torch.no_grad()
def compress_nanogpt_via_video_codec(
    base_model: GPT,
    *,
    codec: str = "av1",
    qp: int = 24,
    apply_gauge: bool = True,
    out_dir: Optional[Path] = None,
    tag: str = "nanogpt",
    allow_hw: bool = True,
    lossless: bool = False,
    naive_chroma_pack_trap: bool = False,
) -> Tuple[GPT, Dict[str, Any]]:
    """Clone `base_model`, optionally apply Proposition-1 Zero-Gather Gauge Alignment,
    encode all transformer trunk weight matrices into a single H.264 `.mp4`, HEVC `.mp4`,
    or AV1 `.ivf` video file, decode them back into the model, and return `(decoded_model, stats)`.
    """
    work_model = copy.deepcopy(base_model)
    work_model.eval()

    gauge_info = {"unaligned_mlp_corr": 0.0, "aligned_mlp_corr": 0.0}
    if apply_gauge:
        gauge_info = apply_zero_gather_gauge(work_model)

    fams_params = collect_nanogpt_weight_families(work_model)
    clean_fams = {
        fk: np.stack([p.detach().float().cpu().numpy() for p in plist], axis=0)
        for fk, plist in fams_params.items()
    }
    total_trunk_params = int(sum(a.size for a in clean_fams.values()))

    d = work_model.config.n_embd
    sheet_h = max(128 if allow_hw else 64, ((d + 15) // 16) * 16)
    sheet_w = sheet_h
    unified_in, manifest = _pack_families_unified(clean_fams, sheet_h=sheet_h, sheet_w=sheet_w)

    vid_path: Optional[Path] = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".ivf" if codec == "av1" else ".mp4"
        vid_path = out_dir / f"{tag}_{codec}{ext}"

    t0 = time.perf_counter()
    rec_unified, bpw_raw, v_meta = encode_decode_weight_video_stack(
        unified_in,
        codec=codec,
        qp=qp,
        out_video_path=vid_path,
        allow_hw=allow_hw,
        lossless=lossless,
        naive_chroma_pack_trap=naive_chroma_pack_trap,
    )
    transcode_sec = time.perf_counter() - t0
    rec_fams = _unpack_families_unified(rec_unified, manifest, sheet_h=sheet_h, sheet_w=sheet_w)

    sq_sig = 0.0
    sq_err = 0.0
    for fk, plist in fams_params.items():
        orig_a = clean_fams[fk].astype(np.float64)
        rec_a = rec_fams[fk].astype(np.float64)
        sq_sig += float(np.sum(orig_a ** 2))
        sq_err += float(np.sum((orig_a - rec_a) ** 2))
        for li, p in enumerate(plist):
            p.data.copy_(torch.from_numpy(rec_fams[fk][li]).to(device=p.device, dtype=p.dtype))

    exact_trunk_snr_db = 10.0 * math.log10((sq_sig + 1e-12) / (sq_err + 1e-12))
    active_ratio = float(total_trunk_params) / float(unified_in.size)
    eff_bytes = float(v_meta["video_bytes"] + v_meta["sidecar_bytes"]) * active_ratio
    eff_bpw = (8.0 * eff_bytes) / float(total_trunk_params)

    if out_dir is not None and vid_path is not None:
        meta_path = out_dir / f"{tag}_{codec}_meta.json"
        meta_payload = {
            "config": work_model.config.__dict__,
            "codec": codec,
            "qp": qp,
            "apply_gauge": apply_gauge,
            "video_file": vid_path.name,
            "trunk_params": total_trunk_params,
            "effective_bpw": eff_bpw,
            "compression_vs_fp16_x": 16.0 / max(eff_bpw, 1e-6),
            "trunk_snr_db": exact_trunk_snr_db,
            "encoder_used": v_meta["encoder_used"],
            "decoder_used": v_meta["decoder_used"],
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    return work_model, {
        "codec": codec,
        "bit_depth": v_meta["bit_depth"],
        "qp": qp,
        "apply_gauge": apply_gauge,
        "encoder_used": v_meta["encoder_used"],
        "decoder_used": v_meta["decoder_used"],
        "trunk_params": total_trunk_params,
        "video_frames": int(unified_in.shape[0]),
        "frame_hw": [int(unified_in.shape[1]), int(unified_in.shape[2])],
        "video_bytes": int(v_meta["video_bytes"]),
        "sidecar_bytes": int(v_meta["sidecar_bytes"]),
        "effective_bpw": eff_bpw,
        "compression_vs_fp16_x": 16.0 / max(eff_bpw, 1e-6),
        "trunk_snr_db": exact_trunk_snr_db,
        "transcode_sec": transcode_sec,
        "video_path": str(vid_path) if vid_path is not None else None,
        **gauge_info,
    }


class PersistentNVDECStreamer:
    """Pre-warmed persistent FFmpeg / NVDEC decoder session that eliminates per-batch CLI process spawn."""

    def __init__(self, video_path: Path, frame_h: int, frame_w: int, *, bit_depth: int = 10, allow_hw: bool = True) -> None:
        self.video_path = Path(video_path)
        self.frame_h = frame_h
        self.frame_w = frame_w
        self.bit_depth = bit_depth
        caps = probe_ffmpeg_hardware_codecs(allow_hw=allow_hw)
        ext = self.video_path.suffix.lower()
        if ext == ".ivf":
            self.decoder = "av1_cuvid" if caps["av1_cuvid"] else "libdav1d"
        else:
            self.decoder = "h264_cuvid" if (bit_depth == 8 and caps["h264_cuvid"]) else ("hevc_cuvid" if caps["hevc_cuvid"] else "native")
        self.pix_fmt = "yuv420p" if bit_depth == 8 else "yuv420p10le"
        bps = 1 if bit_depth == 8 else 2
        self.y_bytes = frame_h * frame_w * bps
        self.frame_stride = self.y_bytes + 2 * (frame_h // 2) * (frame_w // 2) * bps
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def start(self) -> None:
        dec_arg = ["-c:v", self.decoder] if self.decoder != "native" else []
        self._proc = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-stream_loop",
                "-1",
                *dec_arg,
                "-i",
                str(self.video_path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                self.pix_fmt,
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_ffmpeg_env(),
        )
        # Warm up decoder context by reading 1 frame so subsequent reads measure pure steady-state pipe throughput
        assert self._proc.stdout is not None
        _ = self._proc.stdout.read(self.frame_stride)

    def read_y_frames(self, n_frames: int) -> np.ndarray:
        assert self._proc is not None and self._proc.stdout is not None
        raw = self._proc.stdout.read(n_frames * self.frame_stride)
        return _unpack_raw_y_planar(raw, n_frames, self.frame_h, self.frame_w, bit_depth=self.bit_depth)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=3.0)
            except Exception:
                pass
            self._proc = None

    def __enter__(self) -> "PersistentNVDECStreamer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


_NF4_MIDPOINTS = (0.5 * (_NF4_LEVELS[:-1] + _NF4_LEVELS[1:])).astype(np.float32)


class GPUPowerMeter:
    """`20 Hz` hardware GPU power and energy meter (`pynvml` / `libnvidia-ml.so.1` / persistent `nvidia-smi`).

    Remains strictly disabled on CPU or when `enable_hw=False` so CPU runs never query host GPUs.
    """

    def __init__(self, *, enable_hw: bool, sample_hz: float = 20.0) -> None:
        self.sample_hz = float(sample_hz)
        self.interval_sec = 1.0 / max(1.0, self.sample_hz)
        self.available = False
        self.backend = "cpu_fallback"
        self.hw_energy_counter_supported = False
        self.idle_watts = 0.0
        self.idle_watts_std = 0.0
        self.idle_samples = 0

        self._samples: List[Tuple[float, float]] = []
        self._lock = threading.Lock()
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        self._smi_proc: Optional[subprocess.Popen[str]] = None
        self._latest_smi_watts: Optional[float] = None
        self._read_watts_fn: Any = None
        self._read_energy_mj_fn: Any = None

        if not enable_hw or not torch.cuda.is_available():
            return

        gpu_uuid: Optional[str] = None
        try:
            props = torch.cuda.get_device_properties(0)
            if hasattr(props, "uuid") and props.uuid:
                u_s = str(props.uuid)
                gpu_uuid = u_s if u_s.startswith("GPU-") else f"GPU-{u_s}"
        except Exception:
            gpu_uuid = None

        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = (
                pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode("utf-8") if isinstance(gpu_uuid, str) else gpu_uuid)
                if gpu_uuid
                else pynvml.nvmlDeviceGetHandleByIndex(0)
            )
            if float(pynvml.nvmlDeviceGetPowerUsage(handle)) > 0.0:
                self._read_watts_fn = lambda: float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
                try:
                    _ = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
                    self._read_energy_mj_fn = lambda: int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
                    self.hw_energy_counter_supported = True
                except Exception:
                    self._read_energy_mj_fn = None
                self.available = True
                self.backend = "pynvml_20hz"
        except Exception:
            pass

        if not self.available:
            try:
                nvml = ctypes.CDLL("libnvidia-ml.so.1")
                if nvml.nvmlInit_v2() == 0:
                    hc = ctypes.c_void_p()
                    rc_h = -1
                    if gpu_uuid:
                        try:
                            rc_h = nvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode("utf-8"), ctypes.byref(hc))
                        except Exception:
                            rc_h = -1
                    if rc_h != 0:
                        rc_h = nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(0), ctypes.byref(hc))
                    if rc_h == 0:
                        mw = ctypes.c_uint(0)
                        if nvml.nvmlDeviceGetPowerUsage(hc, ctypes.byref(mw)) == 0 and mw.value > 0:

                            def _read_w() -> float:
                                v = ctypes.c_uint(0)
                                return (float(v.value) / 1000.0) if nvml.nvmlDeviceGetPowerUsage(hc, ctypes.byref(v)) == 0 else 0.0

                            self._read_watts_fn = _read_w
                            try:
                                em = ctypes.c_ulonglong(0)
                                if nvml.nvmlDeviceGetTotalEnergyConsumption(hc, ctypes.byref(em)) == 0:

                                    def _read_e() -> int:
                                        ev = ctypes.c_ulonglong(0)
                                        return int(ev.value) if nvml.nvmlDeviceGetTotalEnergyConsumption(hc, ctypes.byref(ev)) == 0 else 0

                                    self._read_energy_mj_fn = _read_e
                                    self.hw_energy_counter_supported = True
                            except Exception:
                                self._read_energy_mj_fn = None
                            self.available = True
                            self.backend = "nvml_ctypes_20hz"
            except Exception:
                pass

        if self.available and self._read_watts_fn is not None:
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
            return

        smi_bin = shutil.which("nvidia-smi")
        if smi_bin is not None:
            try:
                proc = subprocess.Popen(
                    [
                        smi_bin,
                        *(["-i", gpu_uuid] if gpu_uuid else ["-i", "0"]),
                        "--query-gpu=power.draw",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        str(max(10, int(round(1000.0 * self.interval_sec)))),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdout is not None
                w0 = float(proc.stdout.readline().strip())
                if w0 > 0.0:
                    self._smi_proc = proc
                    self._latest_smi_watts = w0
                    with self._lock:
                        self._samples.append((time.perf_counter(), w0))
                    self._read_watts_fn = lambda: float(self._latest_smi_watts or 0.0)
                    self.available = True
                    self.backend = "nvidia_smi_stream_20hz"
                    self._thread = threading.Thread(target=self._smi_loop, daemon=True)
                    self._thread.start()
                else:
                    proc.kill()
            except Exception:
                if self._smi_proc is not None:
                    self._smi_proc.kill()
                    self._smi_proc = None

    def _poll_loop(self) -> None:
        while not self._stop:
            try:
                w = float(self._read_watts_fn())
                if w > 0.0:
                    with self._lock:
                        self._samples.append((time.perf_counter(), w))
                        if len(self._samples) > 20000:
                            del self._samples[:10000]
            except Exception:
                pass
            time.sleep(self.interval_sec)

    def _smi_loop(self) -> None:
        assert self._smi_proc is not None and self._smi_proc.stdout is not None
        for ln in self._smi_proc.stdout:
            if self._stop:
                break
            s = ln.strip()
            if not s:
                continue
            try:
                w = float(s)
                if w > 0.0:
                    self._latest_smi_watts = w
                    with self._lock:
                        self._samples.append((time.perf_counter(), w))
                        if len(self._samples) > 20000:
                            del self._samples[:10000]
            except ValueError:
                continue

    def calibrate_idle(self, duration_sec: float = 1.0) -> None:
        if not self.available:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        time.sleep(0.3)
        t0 = time.perf_counter()
        time.sleep(max(0.15, duration_sec))
        t1 = time.perf_counter()
        with self._lock:
            vals = [w for ts, w in self._samples if t0 <= ts <= t1]
        if not vals and self._read_watts_fn is not None:
            vals = [float(self._read_watts_fn())]
        arr = np.asarray(vals, dtype=np.float64)
        self.idle_watts = float(np.mean(arr)) if arr.size > 0 else 0.0
        self.idle_watts_std = float(np.std(arr)) if arr.size > 1 else 0.0
        self.idle_samples = int(arr.size)

    def measure(self, fn: Any, *, warmup_fn: Any = None, settle_sec: float = 0.2) -> Tuple[Any, Dict[str, Any]]:
        if not self.available:
            if warmup_fn is not None:
                warmup_fn()
            t0 = time.perf_counter()
            out = fn()
            dt = max(1e-6, time.perf_counter() - t0)
            return out, {
                "wall_sec": float(dt),
                "idle_gpu_watts": 0.0,
                "mean_active_watts": 0.0,
                "dynamic_watts": 0.0,
                "peak_active_watts": 0.0,
                "num_power_samples": 0,
                "total_joules": 0.0,
                "dynamic_joules": 0.0,
            }

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if settle_sec > 0.0:
            time.sleep(settle_sec)
        if warmup_fn is not None:
            warmup_fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        t0 = time.perf_counter()
        w0 = float(self._read_watts_fn()) if self._read_watts_fn is not None else self.idle_watts
        e0_mj = int(self._read_energy_mj_fn()) if self._read_energy_mj_fn is not None else 0
        out = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        w1 = float(self._read_watts_fn()) if self._read_watts_fn is not None else w0
        e1_mj = int(self._read_energy_mj_fn()) if self._read_energy_mj_fn is not None else 0

        dt = max(1e-6, t1 - t0)
        with self._lock:
            interior = [(ts, w) for ts, w in self._samples if t0 <= ts <= t1]
        pts = [(t0, w0), *interior, (t1, w1)]
        trapz_j = 0.0
        for (ta, wa), (tb, wb) in zip(pts[:-1], pts[1:]):
            if tb > ta:
                trapz_j += 0.5 * (wa + wb) * (tb - ta)
        if trapz_j <= 0.0:
            trapz_j = 0.5 * (w0 + w1) * dt
        if self.hw_energy_counter_supported and e1_mj > e0_mj and dt >= 0.4:
            pmu_j = float(e1_mj - e0_mj) / 1000.0
            if 0.5 * trapz_j <= pmu_j <= 2.0 * trapz_j:
                trapz_j = pmu_j

        mean_w = float(trapz_j / dt)
        dyn_w = float(max(0.0, mean_w - self.idle_watts))
        all_w = [w for _, w in interior] or [w0, w1]
        return out, {
            "wall_sec": float(dt),
            "idle_gpu_watts": float(self.idle_watts),
            "mean_active_watts": mean_w,
            "dynamic_watts": dyn_w,
            "peak_active_watts": float(max(all_w)),
            "num_power_samples": int(len(interior)) if interior else 2,
            "total_joules": float(trapz_j),
            "dynamic_joules": float(dyn_w * dt),
        }

    def meta_dict(self) -> Dict[str, Any]:
        return {
            "available": bool(self.available),
            "backend": self.backend,
            "sample_hz": float(self.sample_hz),
            "hw_energy_counter_supported": bool(self.hw_energy_counter_supported),
            "idle_gpu_watts": float(self.idle_watts),
            "idle_gpu_watts_std": float(self.idle_watts_std),
            "idle_calibration_samples": int(self.idle_samples),
        }

    def close(self) -> None:
        self._stop = True
        if self._smi_proc is not None:
            try:
                self._smi_proc.kill()
                self._smi_proc.wait(timeout=2.0)
            except Exception:
                pass
            self._smi_proc = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


class OnSMNF4Linear(nn.Module):
    """Weight-only `NF4` (`group=64` + `FP16` `absmax`) linear layer performing on-SM LUT dequantization every token."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor], lut256_pair: torch.Tensor, group_size: int = 64) -> None:
        super().__init__()
        self.out_features = int(weight.shape[0])
        self.in_features = int(weight.shape[1])
        self.numel = self.out_features * self.in_features
        self.group_size = group_size
        dev = weight.device
        dt = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.float32

        with torch.no_grad():
            wf = weight.detach().float().reshape(-1)
            pad = (group_size - (wf.numel() % group_size)) % group_size
            wf_p = F.pad(wf, (0, pad)) if pad else wf
            groups = wf_p.view(-1, group_size)
            absmax_h = groups.abs().amax(dim=-1, keepdim=True).to(torch.float16)
            af = absmax_h.float().clamp_min(1e-12)
            idx_u8 = torch.bucketize(groups / af, torch.from_numpy(_NF4_MIDPOINTS).to(device=dev)).to(torch.uint8)
            packed_u8 = ((idx_u8[:, 0::2] << 4) | idx_u8[:, 1::2]).contiguous()
            self.compressed_bytes = len(compress_sidecar_bytes(packed_u8.cpu().numpy().tobytes())) + len(
                compress_sidecar_bytes(absmax_h.cpu().numpy().tobytes())
            )

        self.register_buffer("packed_idx", packed_u8.to(device=dev, dtype=torch.int32), persistent=False)
        self.register_buffer("absmax", absmax_h.to(device=dev, dtype=dt), persistent=False)
        self.register_buffer("lut256_pair", lut256_pair.to(device=dev, dtype=dt), persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(device=dev, dtype=dt), persistent=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        deq_g = F.embedding(self.packed_idx, self.lut256_pair).view(-1, self.group_size) * self.absmax
        w_deq = deq_g.view(-1)[: self.numel].view(self.out_features, self.in_features)
        if w_deq.dtype != x.dtype:
            w_deq = w_deq.to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        return F.linear(x, w_deq, b)


def convert_nanogpt_to_onsm_nf4(gauge_aligned_model: GPT, *, dtype: torch.dtype) -> Tuple[GPT, float]:
    """Clone `gauge_aligned_model` (`dtype`) and replace all trunk linear layers with `OnSMNF4Linear`."""
    m = copy.deepcopy(gauge_aligned_model).to(dtype=dtype).eval()
    dev = next(m.parameters()).device
    idx_b = np.arange(256, dtype=np.uint8)
    lut256 = torch.from_numpy(
        np.stack([_NF4_LEVELS[(idx_b >> 4) & 0x0F], _NF4_LEVELS[idx_b & 0x0F]], axis=-1).astype(np.float32)
    ).to(device=dev, dtype=dtype)
    tot_b = 0
    tot_n = 0
    for blk in m.transformer.h:
        for parent, attr in ((blk.attn, "c_attn"), (blk.attn, "c_proj"), (blk.mlp, "c_fc"), (blk.mlp, "c_proj")):
            orig: nn.Linear = getattr(parent, attr)
            nf4_l = OnSMNF4Linear(orig.weight, orig.bias, lut256, group_size=64)
            tot_b += nf4_l.compressed_bytes
            tot_n += nf4_l.numel
            setattr(parent, attr, nf4_l)
    return m, (8.0 * float(tot_b)) / max(1.0, float(tot_n))
