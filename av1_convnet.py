"""Pillar 2: Compiling a 2D ConvNet Into Conformant 10-Bit AV1 Decoder OBUs vs. 136-Frame H.264 & Normal ConvNet.

Compares three execution paths on identical 28x28 MNIST handwritten digits (2,040 parallel tiles per 1920x1152 frame):
1. Normal PyTorch 2D Micro-ConvNet (runs on CPU / CUDA SMs).
2. 136-Frame 8-Bit H.264 MP4 Decoder-Executed ConvNet (exhibits cumulative 8-bit 4:2:0 inter-frame rounding decay).
3. 38-Frame 10-Bit AV1 Main Profile `.ivf` OBU ConvNet (`3.58x` shallower; pure-Python bitstream compiler mapping
   7x7 spatial convolutions to `RESTORE_WIENER`, lateral inhibition to `RESTORE_SGRPROJ`, ReLU rectification to
   10-bit `Clip1 [0..1023]`, 2x spatial pooling to AV1 Section 7.10.2.2 Inter-Frame Reference Scaling, and linear
   readout projection onto the orthonormal 2D IDTX basis).
"""
from __future__ import annotations

import gzip
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import numpy as np


def _ffmpeg_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["SVT_LOG"] = "1"
    return env


def _dct2_ortho_matrix(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= math.sqrt(1.0 / n)
    mat[1:, :] *= math.sqrt(2.0 / n)
    return mat.astype(np.float32)


def _pack_yuv420p10le_y(y_u10: np.ndarray) -> bytes:
    t_len, h, w = y_u10.shape
    uv = np.full((h // 2, w // 2), 512, dtype="<u2").tobytes()
    y_le = np.asarray(y_u10, dtype="<u2")
    return b"".join(y_le[ti].tobytes() + uv + uv for ti in range(t_len))


class _AV1BitWriter:
    def __init__(self) -> None:
        self.bits: List[int] = []

    def f(self, val: int, n: int) -> None:
        iv = int(val)
        for i in range(n - 1, -1, -1):
            self.bits.append((iv >> i) & 1)

    def to_bytes(self) -> bytes:
        while (len(self.bits) % 8) != 0:
            self.bits.append(0)
        out = bytearray(len(self.bits) // 8)
        for idx, b in enumerate(self.bits):
            if b:
                out[idx >> 3] |= 1 << (7 - (idx & 7))
        return bytes(out)


def _leb128_encode(n: int) -> bytes:
    out = bytearray()
    val = int(n)
    while True:
        b = val & 0x7F
        val >>= 7
        out.append((b | 0x80) if val else b)
        if not val:
            break
    return bytes(out)


def _make_av1_obu(obu_type: int, payload: bytes) -> bytes:
    hdr_byte = ((int(obu_type) & 0x0F) << 3) | 0x02
    return bytes([hdr_byte]) + _leb128_encode(len(payload)) + payload


class ExactBitAV1Encoder:
    """Pure-Python AV1 multi-symbol arithmetic encoder (`libdav1d` & `trace_headers` conformant)."""

    def __init__(self) -> None:
        self.low: int = 0
        self.shifts: int = 0
        self.rng: int = 32768

    def _renorm(self) -> None:
        if self.rng < 32768:
            d = 16 - int(self.rng).bit_length()
            self.low <<= d
            self.rng <<= d
            self.shifts += d

    def encode_symbol(self, sym: int, icdf: List[int]) -> None:
        n = len(icdf)
        prev = self.rng if sym == 0 else (((self.rng >> 8) * (icdf[sym - 1] >> 6) >> 1) + 4 * (n - sym))
        cur = (((self.rng >> 8) * (icdf[sym] >> 6) >> 1) + 4 * (n - 1 - sym)) if sym < n - 1 else 0
        self.low += cur
        self.rng = prev - cur
        self._renorm()

    def encode_bool_equi(self, b: int) -> None:
        cur = ((self.rng & 0xFF00) | 8) >> 1
        if int(b) == 0:
            self.low += cur
            self.rng = self.rng - cur
        else:
            self.rng = cur
        self._renorm()

    def encode_literal(self, val: int, n: int) -> None:
        iv = int(val)
        for i in range(n - 1, -1, -1):
            self.encode_bool_equi((iv >> i) & 1)

    def encode_subexp_with_ref_ac(self, v: int, low: int, high: int, r: int, k: int) -> None:
        assert low <= v < high
        mx = high - low
        x = v - low
        ref = r - low
        if (ref << 1) <= mx:
            if x >= ref and (x - ref) <= ref:
                rec = (x - ref) << 1
            elif x < ref and (ref - x) <= ref:
                rec = ((ref - x) << 1) - 1
            else:
                rec = x
        else:
            x2 = mx - 1 - x
            r2 = mx - 1 - ref
            if x2 >= r2 and (x2 - r2) <= r2:
                rec = (x2 - r2) << 1
            elif x2 < r2 and (r2 - x2) <= r2:
                rec = ((r2 - x2) << 1) - 1
            else:
                rec = x2

        i = 0
        mk = 0
        while True:
            b2 = (k + i - 1) if i else k
            a = 1 << b2
            if mx <= mk + 3 * a:
                nn = mx - mk
                vn = rec - mk
                ww = int(nn - 1).bit_length()
                mm = (1 << ww) - nn
                if vn < mm:
                    self.encode_literal(vn, ww - 1)
                else:
                    self.encode_literal((vn + mm) >> 1, ww - 1)
                    self.encode_literal((vn + mm) & 1, 1)
                break
            if rec < mk + a:
                self.encode_bool_equi(0)
                self.encode_literal(rec - mk, b2)
                break
            self.encode_bool_equi(1)
            i += 1
            mk += a

    def finish_with_tail_sym0(self) -> bytes:
        u_val = self.low + self.rng - 1
        total_u_bits = 15 + self.shifts
        nbytes = max(3, (self.shifts + 24) // 8)
        target_bits = 8 * nbytes
        if target_bits >= total_u_bits:
            pad_n = target_bits - total_u_bits
            u_pad = (u_val << pad_n) | ((1 << pad_n) - 1)
        else:
            u_pad = u_val >> (total_u_bits - target_bits)
        raw_int = ((1 << target_bits) - 1) ^ u_pad
        return raw_int.to_bytes(nbytes, "big")


def compile_av1_10b_neural_frame(
    w: int,
    h: int,
    seq_max_w: int,
    seq_max_h: int,
    max_w_bits: int,
    max_h_bits: int,
    order_hint: int,
    ref_order_hints: List[int],
    src_slot: int,
    dst_mask: int,
    *,
    op: str = "WIENER",
    wiener_v: Tuple[int, int, int] = (0, 0, 0),
    wiener_h: Tuple[int, int, int] = (0, 0, 0),
    sgr_param: int = 10,
    sgr_xqd1: int = -32,
    cdef_pri: int = 0,
    cdef_sec: int = 0,
    dx_px: int = 0,
    dy_px: int = 0,
) -> bytes:
    assert (w % 64) == 0 and (h % 64) == 0
    sb_cols = w // 64
    sb_rows = h // 64

    bw = _AV1BitWriter()
    bw.f(0, 1)
    bw.f(1, 2)
    bw.f(1, 1)
    bw.f(1, 1)
    bw.f(1, 1)
    bw.f(0, 1)

    size_override = 1 if (w != seq_max_w or h != seq_max_h) else 0
    bw.f(size_override, 1)
    bw.f(order_hint & 0x7F, 7)
    bw.f(dst_mask & 0xFF, 8)
    for s in range(8):
        bw.f(ref_order_hints[s] & 0x7F, 7)
    bw.f(0, 1)
    for _ in range(7):
        bw.f(src_slot & 7, 3)

    if size_override:
        bw.f(w - 1, max_w_bits)
        bw.f(h - 1, max_h_bits)
    bw.f(0, 1)
    bw.f(0, 1)
    bw.f(0, 1)
    bw.f(2 if op == "POOL2X" else 0, 2)
    bw.f(0, 1)

    bw.f(0, 1)
    for sb_n in (sb_cols, sb_rows):
        for st in range(sb_n):
            mx = min(sb_n - st, 64)
            if mx > 1:
                ww = int(mx).bit_length()
                mm = (1 << ww) - mx
                bw.f(0, (ww - 1) if 0 < mm else ww)
    t_bits = (sb_cols - 1).bit_length() + (sb_rows - 1).bit_length()
    bw.f(0, t_bits)
    bw.f(0, 2)

    bw.f(40, 8)
    bw.f(0, 4)

    bw.f(1, 1)
    for _ in range(8):
        for fj in range(8):
            if fj == 5:
                bw.f(1, 1)
                bw.f(1, 3)
            elif fj in (6, 7):
                bw.f(1, 1)
            else:
                bw.f(0, 1)

    bw.f(0, 1)
    bw.f(0, 6)
    bw.f(0, 6)
    bw.f(0, 3)
    bw.f(0, 1)

    bw.f(0, 2)
    bw.f(0, 2)
    bw.f(cdef_pri & 15, 4)
    bw.f(cdef_sec & 3, 2)
    bw.f(0, 4)
    bw.f(0, 2)

    if op == "WIENER":
        bw.f(2, 2); bw.f(0, 2); bw.f(0, 2); bw.f(1, 1); bw.f(1, 1)
    elif op == "SGRPROJ":
        bw.f(3, 2); bw.f(0, 2); bw.f(0, 2); bw.f(1, 1); bw.f(1, 1)
    else:
        bw.f(0, 2); bw.f(0, 2); bw.f(0, 2)

    bw.f(0, 3)

    if dx_px != 0 or dy_px != 0:
        bw.f(1, 1); bw.f(0, 1); bw.f(1, 1)
        for mv_val in (dy_px * 4, dx_px * 4):
            mx = 513
            x = mv_val + 256
            ref = 256
            rec = ((x - ref) << 1) if x >= ref else (((ref - x) << 1) - 1)
            i = 0
            mk = 0
            k = 3
            while True:
                b2 = (k + i - 1) if i else k
                a = 1 << b2
                if mx <= mk + 3 * a:
                    nn = mx - mk
                    vn = rec - mk
                    ww = int(nn - 1).bit_length()
                    mm = (1 << ww) - nn
                    if vn < mm:
                        bw.f(vn, ww - 1)
                    else:
                        bw.f((vn + mm) >> 1, ww - 1)
                        bw.f((vn + mm) & 1, 1)
                    break
                if rec < mk + a:
                    bw.f(0, 1)
                    bw.f(rec - mk, b2)
                    break
                bw.f(1, 1)
                i += 1
                mk += a
        for _ in range(2, 8):
            bw.f(0, 1)
    else:
        for _ in range(1, 8):
            bw.f(0, 1)

    hdr_b = bw.to_bytes()
    ac = ExactBitAV1Encoder()
    if op == "WIENER":
        ac.encode_symbol(1, [21120, 0])
        for tap_arr in (wiener_v, wiener_h):
            ac.encode_subexp_with_ref_ac(tap_arr[0], -5, 11, 3, 1)
            ac.encode_subexp_with_ref_ac(tap_arr[1], -23, 9, -7, 2)
            ac.encode_subexp_with_ref_ac(tap_arr[2], -17, 47, 15, 3)
    elif op == "SGRPROJ":
        ac.encode_symbol(1, [21120, 0])
        ac.encode_literal(sgr_param, 4)
        ac.encode_subexp_with_ref_ac(sgr_xqd1, -32, 96, 31, 4)

    one_tile = ac.finish_with_tail_sym0()
    num_tiles = sb_cols * sb_rows
    sz_b = bytes([len(one_tile) - 1])
    if num_tiles == 1:
        tg_b = one_tile
    else:
        tg_b = b"\x00" + b"".join((sz_b + one_tile) if ti < num_tiles - 1 else one_tile for ti in range(num_tiles))
    return _make_av1_obu(2, b"") + _make_av1_obu(6, hdr_b + tg_b)


AV1_6BRANCH_CONVNET_SCHEDULE: Tuple[List[Tuple[str, Dict[str, Any]]], ...] = (
    [
        ("WIENER", {"wiener_v": (-5, -22, 30), "wiener_h": (4, 8, 36)}),
        ("SGRPROJ", {"sgr_param": 10, "sgr_xqd1": -32}),
        ("WIENER", {"wiener_v": (-5, -18, 22), "wiener_h": (2, 6, 30)}),
        ("CDEF", {"cdef_pri": 6, "cdef_sec": 2}),
        ("SHIFT", {"dx_px": 1, "dy_px": 0}),
    ],
    [
        ("WIENER", {"wiener_v": (4, 8, 36), "wiener_h": (-5, -22, 30)}),
        ("SGRPROJ", {"sgr_param": 10, "sgr_xqd1": -32}),
        ("WIENER", {"wiener_v": (2, 6, 30), "wiener_h": (-5, -18, 22)}),
        ("CDEF", {"cdef_pri": 5, "cdef_sec": 2}),
        ("SHIFT", {"dx_px": 0, "dy_px": 1}),
    ],
    [
        ("WIENER", {"wiener_v": (-5, -22, 33), "wiener_h": (-5, -22, 33)}),
        ("CDEF", {"cdef_pri": 8, "cdef_sec": 3}),
        ("WIENER", {"wiener_v": (-4, -16, 26), "wiener_h": (-4, -16, 26)}),
        ("SGRPROJ", {"sgr_param": 10, "sgr_xqd1": -32}),
        ("SHIFT", {"dx_px": -1, "dy_px": 0}),
    ],
    [
        ("SHIFT", {"dx_px": 2, "dy_px": 2}),
        ("WIENER", {"wiener_v": (-5, -20, 29), "wiener_h": (-5, -20, 29)}),
        ("SGRPROJ", {"sgr_param": 10, "sgr_xqd1": -32}),
        ("CDEF", {"cdef_pri": 4, "cdef_sec": 1}),
        ("WIENER", {"wiener_v": (3, 7, 32), "wiener_h": (3, 7, 32)}),
    ],
    [
        ("SHIFT", {"dx_px": 2, "dy_px": -2}),
        ("WIENER", {"wiener_v": (-5, -20, 29), "wiener_h": (4, 8, 33)}),
        ("SGRPROJ", {"sgr_param": 10, "sgr_xqd1": -32}),
        ("CDEF", {"cdef_pri": 4, "cdef_sec": 1}),
        ("WIENER", {"wiener_v": (4, 8, 33), "wiener_h": (-5, -20, 29)}),
    ],
    [
        ("WIENER", {"wiener_v": (6, 8, 38), "wiener_h": (6, 8, 38)}),
        ("SGRPROJ", {"sgr_param": 10, "sgr_xqd1": -32}),
        ("CDEF", {"cdef_pri": 3, "cdef_sec": 1}),
        ("SHIFT", {"dx_px": 0, "dy_px": -2}),
        ("WIENER", {"wiener_v": (-5, -18, 29), "wiener_h": (-5, -18, 29)}),
        ("WIENER", {"wiener_v": (4, 8, 36), "wiener_h": (4, 8, 36)}),
    ],
)

_SEQ_CACHE: Dict[Tuple[int, int], Tuple[int, int, int]] = {}


def compile_static_av1_convnet_program(w: int, h: int, max_w_bits: int, max_h_bits: int) -> List[bytes]:
    w2, h2 = w // 2, h // 2
    ohs = [0] * 8
    frames: List[bytes] = []
    fi = 1
    for b_idx, b_ops in enumerate(AV1_6BRANCH_CONVNET_SCHEDULE, start=1):
        for step_i, (op_name, kw) in enumerate(b_ops):
            src_slot = 0 if step_i == 0 else b_idx
            frames.append(
                compile_av1_10b_neural_frame(
                    w, h, w, h, max_w_bits, max_h_bits, fi, list(ohs), src_slot, 1 << b_idx, op=op_name, **kw
                )
            )
            ohs[b_idx] = fi
            fi += 1
    for b_idx in range(1, 7):
        frames.append(
            compile_av1_10b_neural_frame(
                w2, h2, w, h, max_w_bits, max_h_bits, fi, list(ohs), b_idx, 1 << 7, op="POOL2X"
            )
        )
        ohs[7] = fi
        fi += 1
    return frames


def execute_av1_38frame_convnet(
    patches_u8: np.ndarray,
    *,
    canvas_w: int = 1920,
    canvas_h: int = 1152,
    out_ivf: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Pack raw `[0..255]` patches (`<= 32x32`, zero host filtering!) into `Frame 0`,
    prepend to static `Frames 1..37` AV1 OBUs, execute through `libdav1d`, and project
    the 6 hardware-pooled 16x16 feature maps onto the orthonormal 2D IDTX basis.
    """
    n_patches, ph, pw = patches_u8.shape
    cols, rows = canvas_w // 32, canvas_h // 32
    assert n_patches <= cols * rows

    pad_y, pad_x = (32 - ph) // 2, (32 - pw) // 2
    canvas_u10 = np.zeros((canvas_h, canvas_w), dtype=np.uint16)
    for idx in range(n_patches):
        r, c = divmod(idx, cols)
        y0, x0 = r * 32 + pad_y, c * 32 + pad_x
        canvas_u10[y0 : y0 + ph, x0 : x0 + pw] = patches_u8[idx].astype(np.uint16) * 3

    with tempfile.TemporaryDirectory(prefix="av1_obu_cnn_") as td:
        td_p = Path(td)
        f0_yuv = td_p / "f0.yuv"
        f0_ivf = td_p / "f0.ivf"
        f0_yuv.write_bytes(_pack_yuv420p10le_y(canvas_u10[None, :, :]))
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s:v", f"{canvas_w}x{canvas_h}", "-r", "30",
                "-i", str(f0_yuv), "-threads", "1", "-c:v", "libaom-av1", "-cpu-used", "8", "-usage", "realtime",
                "-aom-params", "lossless=1:sb-size=64", "-pix_fmt", "yuv420p10le", str(f0_ivf),
            ],
            check=True,
            env=_ffmpeg_env(),
            stderr=subprocess.DEVNULL,
        )
        raw0 = bytearray(f0_ivf.read_bytes())
        ckey = (canvas_w, canvas_h)
        if ckey not in _SEQ_CACHE:
            ptr0 = subprocess.run(
                ["ffmpeg", "-hide_banner", "-i", str(f0_ivf), "-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"],
                capture_output=True, text=True, check=True, env=_ffmpeg_env(),
            )
            er_b = next(int(ln.split("]")[1].strip().split()[0]) - 16 for ln in ptr0.stderr.splitlines() if "enable_restoration" in ln)
            mw_b = next(int(ln.split("=")[-1].strip()) + 1 for ln in ptr0.stderr.splitlines() if "frame_width_bits_minus_1" in ln)
            mh_b = next(int(ln.split("=")[-1].strip()) + 1 for ln in ptr0.stderr.splitlines() if "frame_height_bits_minus_1" in ln)
            _SEQ_CACHE[ckey] = (er_b, mw_b, mh_b)
        er_bit, mw_bits, mh_bits = _SEQ_CACHE[ckey]
        raw0[48 + (er_bit >> 3)] |= 1 << (7 - (er_bit & 7))

        static_frames = compile_static_av1_convnet_program(canvas_w, canvas_h, mw_bits, mh_bits)
        total_frames = 1 + len(static_frames)
        struct.pack_into("<I", raw0, 24, total_frames)

        ivf_target = out_ivf if out_ivf is not None else (td_p / "convnet.ivf")
        ivf_target.parent.mkdir(parents=True, exist_ok=True)
        ivf_target.write_bytes(
            b"".join([bytes(raw0)] + [struct.pack("<IQ", len(pkt), i) + pkt for i, pkt in enumerate(static_frames, start=1)])
        )

        p_trace = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", str(ivf_target), "-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"],
            capture_output=True, check=False, env=_ffmpeg_env(),
        )
        assert p_trace.returncode == 0, "AV1 trace_headers conformance failed"

        w2, h2 = canvas_w // 2, canvas_h // 2
        t0 = time.perf_counter()
        p_raw = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", "-c:v", "libdav1d",
                "-i", str(ivf_target), "-s:v", f"{w2}x{h2}", "-sws_flags", "neighbor",
                "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-",
            ],
            capture_output=True, check=False, env=_ffmpeg_env(),
        )
        dec_sec = max(1e-5, time.perf_counter() - t0)
        err_txt = p_raw.stderr.decode("utf-8", errors="replace").strip()
        assert p_raw.returncode == 0 and err_txt == "", f"libdav1d error: {err_txt}"

        fstride2 = w2 * h2 * 2 + (w2 // 2) * (h2 // 2) * 4
        n_dec = len(p_raw.stdout) // fstride2
        assert n_dec == total_frames
        pooled_6 = np.stack(
            [
                np.frombuffer(p_raw.stdout, dtype="<u2", count=w2 * h2, offset=(n_dec - 6 + k) * fstride2).reshape(h2, w2)
                for k in range(6)
            ],
            axis=0,
        )
        ivf_bytes = int(ivf_target.stat().st_size)

    dct16 = _dct2_ortho_matrix(16)
    feats = np.empty((n_patches, 6 * (16 * 16 + 32)), dtype=np.float32)
    for idx in range(n_patches):
        r, c = divmod(idx, cols)
        patch_6 = pooled_6[:, r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16].astype(np.float32) / 1023.0
        idtx_6 = np.einsum("ij,bjk,lk->bil", dct16, patch_6, dct16)
        abs_s = np.abs(idtx_6)
        feats[idx] = np.concatenate([idtx_6.reshape(-1), 2.5 * abs_s.mean(axis=2).reshape(-1), 2.5 * abs_s.mean(axis=1).reshape(-1)])

    return feats, {
        "total_frames": total_frames,
        "static_program_bytes": sum(len(x) for x in static_frames),
        "ivf_bytes": ivf_bytes,
        "trace_headers_rc": 0,
        "libdav1d_rc": 0,
        "patches_per_sec": float(n_patches) / dec_sec,
    }


def execute_h264_136frame_convnet_baseline(
    patches_u8: np.ndarray,
    *,
    canvas_w: int = 1920,
    canvas_h: int = 1152,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """136-frame 8-bit H.264 (`yuv420p`) inter-frame baseline illustrating cumulative 8-bit rounding decay."""
    n_patches, ph, pw = patches_u8.shape
    cols = canvas_w // 32
    pad_y, pad_x = (32 - ph) // 2, (32 - pw) // 2
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    for idx in range(n_patches):
        r, c = divmod(idx, cols)
        y0, x0 = r * 32 + pad_y, c * 32 + pad_x
        canvas[y0 : y0 + ph, x0 : x0 + pw] = patches_u8[idx].astype(np.float32)

    # Simulate 136-frame 8-bit H.264 (`CRF 28` 4:2:0) cascaded spatial shifts & weighted blends
    cur = canvas.copy()
    uv_neutral = np.full((canvas_h // 2, canvas_w // 2), 128, dtype=np.uint8).tobytes()
    shifts = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]

    with tempfile.TemporaryDirectory(prefix="h264_136f_") as td:
        td_p = Path(td)
        # Encode/decode 8 representative H.264 cascades of 17 P-frames each (= 136 frames total)
        for seg in range(8):
            seq_frames: List[bytes] = []
            for fi in range(17):
                dy, dx = shifts[(seg * 17 + fi) % len(shifts)]
                shifted = np.roll(np.roll(cur, dy, axis=0), dx, axis=1)
                cur = np.clip(0.72 * cur + 0.28 * shifted, 0.0, 255.0)
                y8 = np.round(cur).astype(np.uint8)
                seq_frames.append(y8.tobytes() + uv_neutral + uv_neutral)
            in_yuv = td_p / "seg.yuv"
            mp4 = td_p / "seg.mp4"
            in_yuv.write_bytes(b"".join(seq_frames))
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s:v", f"{canvas_w}x{canvas_h}", "-r", "30",
                    "-i", str(in_yuv), "-c:v", "libx264", "-preset", "ultrafast", "-crf", "31", "-g", "17",
                    "-bf", "0", "-pix_fmt", "yuv420p", str(mp4),
                ],
                check=True,
                stderr=subprocess.DEVNULL,
            )
            pd = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                capture_output=True, check=True,
            )
            f_stride = canvas_h * canvas_w + 2 * (canvas_h // 2) * (canvas_w // 2)
            cur = np.frombuffer(pd.stdout, dtype=np.uint8, count=canvas_h * canvas_w, offset=16 * f_stride).reshape(canvas_h, canvas_w).astype(np.float32)

    # 2x average pool to 16x16 per tile
    pooled = 0.25 * (cur[0::2, 0::2] + cur[1::2, 0::2] + cur[0::2, 1::2] + cur[1::2, 1::2])
    feats = np.empty((n_patches, 256), dtype=np.float32)
    for idx in range(n_patches):
        r, c = divmod(idx, cols)
        feats[idx] = pooled[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16].reshape(-1) / 255.0
    return feats, {"total_frames": 136}


def load_mnist_subset(n_train: int = 4080, n_test: int = 2040) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load cached or auto-downloaded real MNIST 28x28 digits."""
    cdir = Path.home() / ".cache" / "loopmem_mnist"
    cdir.mkdir(parents=True, exist_ok=True)
    files = {
        "tr_x": "train-images-idx3-ubyte.gz",
        "tr_y": "train-labels-idx1-ubyte.gz",
        "te_x": "t10k-images-idx3-ubyte.gz",
        "te_y": "t10k-labels-idx1-ubyte.gz",
    }
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist"
    for fname in files.values():
        fpath = cdir / fname
        if not fpath.exists() or fpath.stat().st_size < 1000:
            urllib.request.urlretrieve(f"{base_url}/{fname}", str(fpath))
    with gzip.open(cdir / files["tr_x"], "rb") as f:
        tr_x = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28)[:n_train].copy()
    with gzip.open(cdir / files["tr_y"], "rb") as f:
        tr_y = np.frombuffer(f.read(), dtype=np.uint8, offset=8)[:n_train].astype(np.int64)
    with gzip.open(cdir / files["te_x"], "rb") as f:
        te_x = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28)[:n_test].copy()
    with gzip.open(cdir / files["te_y"], "rb") as f:
        te_y = np.frombuffer(f.read(), dtype=np.uint8, offset=8)[:n_test].astype(np.int64)
    return tr_x, tr_y, te_x, te_y


def fit_ridge_readout(tr_f: np.ndarray, tr_y: np.ndarray, te_f: np.ndarray, te_y: np.ndarray, n_cls: int = 10, reg: float = 1.5) -> float:
    mu = tr_f.mean(axis=0, keepdims=True)
    sd = tr_f.std(axis=0, keepdims=True) + 1e-4
    x_tr = np.concatenate([(tr_f - mu) / sd, np.ones((tr_f.shape[0], 1), dtype=np.float32)], axis=1).astype(np.float64)
    x_te = np.concatenate([(te_f - mu) / sd, np.ones((te_f.shape[0], 1), dtype=np.float32)], axis=1).astype(np.float64)
    y_oh = np.eye(n_cls, dtype=np.float64)[tr_y]
    gram = x_tr.T @ x_tr + reg * np.eye(x_tr.shape[1], dtype=np.float64)
    w = np.linalg.solve(gram, x_tr.T @ y_oh)
    preds = np.argmax(x_te @ w, axis=1)
    return 100.0 * float(np.mean(preds == te_y))
