# nanogpt-video-codec

**Reference `nanoGPT` port for the paper:**
*"Your GPU's Unused Video Chip Works for Both Model Storage and Compute"* (Frederick von Rönge, December 2026)

Every modern consumer and datacenter GPU contains dedicated fixed-function media engines (`NVENC` / `NVDEC`, AMD `VCN`, Intel `Quick Sync`) with their own silicon area, local SRAM, and DMA paths. During standard LLM training and inference, CUDA Streaming Multiprocessors (SMs) and Tensor Cores sit near 100% load while the video chip sits at **0% utilization**.

This repository ports Andrej Karpathy's [`nanoGPT`](https://github.com/karpathy/nanoGPT) to turn that idle media block into a zero-SM-contention co-processor across two equal-weight pillars:

1. **Pillar 1 (Model Storage & Persistent `NVDEC` Streaming):** Compresses and streams `nanoGPT` transformer weights through hardware video codecs (`8-bit H.264` `.mp4`, `10-bit HEVC Main10 P010` `.mp4`, and `10-bit AV1 Main10 P010` `.ivf`) using **Zero-Runtime-Gather Gauge Canonicalization** (`0` runtime permutation FLOPs, `1.05e-5` max FP32 logit difference) and `10-bit` Raw-`Y` luma isolation (`U = V = 512`), plus `1`-Hop Star-GOP continual skill cartridges (`O(1)` 2-frame random-access seek) and a persistent pre-warmed `NVDEC` pipe.
2. **Pillar 2 (Video Decoder as Neural Compute Co-Processor):** Includes a pure-Python **conformant `10-bit AV1 Main Profile` `.ivf` OBU bitstream compiler** ([`av1_convnet.py`](av1_convnet.py)) that compiles a 6-branch, `38`-frame 2D ConvNet (`2,040` parallel `32x32` tiles per `1920x1152` frame) directly into standard AV1 decoder silicon blocks (`7x7 RESTORE_WIENER` convolutions, `RESTORE_SGRPROJ` lateral inhibition, `10-bit Clip1 [0..1023]` ReLU rectification, and AV1 Section 7.10.2.2 `2x` Inter-Frame Reference-Scaled Spatial Pooling), executable by unmodified `ffmpeg` / `libdav1d` with zero host pixel filtering.

---

## Head-to-Head Benchmark: Normal vs. `H.264` vs. `10-Bit HEVC` vs. `10-Bit AV1`

Reproduce both tables below on any machine (GPU with `NVENC`/`NVDEC` or pure CPU with `FFmpeg`) via:

```bash
pip install -r requirements.txt
python benchmark.py
```

### Pillar 1: `nanoGPT` Tiny-Shakespeare (`6` Layers, `2.71M` Params)

| Arm | Format | Gauge Aligned | Bits/Weight (`bpw`, lower is better) | Compression vs. FP16 (higher is better) | Weight SNR (`dB`, higher is better) | Val Perplexity (lower is better) | Val BPC (lower is better) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal `nanoGPT` (`FP16`)** | Raw | No | `16.00` | `1.00x` | `inf` | **`7.411`** | **`2.890`** |
| `H.264` Naive `4:2:0` Chroma Trap | `.mp4` (8b) | Yes | `3.27` | `4.90x` | `1.27` | `16.471` (+9.060) | `4.042` |
| `H.264` Unsorted Raw-`Y` (`QP 22`) | `.mp4` (8b) | No | `3.01` | `5.31x` | `14.65` | `7.493` (+0.082) | `2.906` |
| **`H.264` Gauge-Aligned Raw-`Y` (`QP 22`)** | `.mp4` (8b) | Yes | `3.06` | `5.23x` | `14.83` | **`7.436`** (+0.025) | **`2.895`** |
| `H.264` Gauge-Aligned Tight (`QP 30`) | `.mp4` (8b) | Yes | `1.58` | `10.10x` | `6.01` | `9.104` (+1.693) | `3.187` |
| `HEVC` `10-Bit` Gauge-Aligned (`QP 22`) | `.mp4` (10b) | Yes | `3.09` | `5.18x` | `13.58` | `7.677` (+0.266) | `2.941` |
| **`HEVC` `10-Bit` Lossless Raw-`Y`** | `.mp4` (10b) | Yes | `13.25` | `1.21x` | **`55.85`** | **`7.412`** (+0.001) | **`2.890`** |
| **`AV1` `10-Bit` Gauge-Aligned (`QP 26`)** | `.ivf` (10b) | Yes | **`3.92`** | **`4.08x`** | **`20.88`** | **`7.430`** (+0.019) | **`2.893`** |
| **`AV1` `10-Bit` Ultra-Low (`QP 38`)** | `.ivf` (10b) | Yes | **`2.75`** | **`5.82x`** | `13.91` | **`7.464`** (+0.052) | **`2.900`** |
| `NF4` (`group=64`) + `Zstd` Baseline | Binary (4b) | Yes | `4.09` | `3.92x` | `20.60` | `7.410` (-0.001) | `2.890` |

**Key takeaways on `nanoGPT`:**
- **Why naive `4:2:0` MP4 packing fails (`1.27 dB` SNR, `16.471` PPL):** Hardware codecs default to `4:2:0` chroma subsampling, discarding 75% of any weights placed into `U` and `V`. Isolating weights strictly in the full-resolution `Y` luma plane with neutral `U = V = 128` (`8-bit`) or `U = V = 512` (`10-bit`) adds `< 0.02%` chroma bitrate overhead while restoring full spatial precision.
- **Why `10-bit AV1` outperforms `8-bit H.264`:** Gauge-aligned `8-bit H.264` works surprisingly well at `3.06 bpw` (`7.436` vs. `7.411` normal PPL), and degrades at tighter bitrates (`9.104` PPL at `QP 30`) due to 8-bit (`[0..255]`) dynamic range limits. Moving to `10-bit AV1` (`[0..1023]`) reaches `20.88 dB` SNR at `3.92 bpw` (beating `NF4 + Zstd` in both bitrate and SNR) and holds `7.464` PPL down at `2.75 bpw` (`5.82x` compression). On multi-layer continual skill stacks and `360M` to `4B` backbones, inter-layer `P/B` prediction reaches up to `26.4x` to `32.5x` compression (`0.49` to `0.61 bpw`).

### Pillar 2: `2,040`-Tile `MNIST` 2D ConvNet (Normal vs. `136`-Frame `H.264` vs. `38`-Frame `10-Bit AV1`)

| Execution Path | Video Frames (lower is better) | Parallel Digits / Frame | Out-of-Sample Test Accuracy (higher is better) | Co-Resident GPU Tensor-Core Slowdown (lower is better) |
| :--- | :---: | :---: | :---: | :---: |
| **Normal PyTorch 2D Micro-ConvNet** | N/A (CUDA/CPU SMs) | Batch | **`95.83%`** | Steals active SMs (`119.5%` slowdown when interleaved) |
| **`8-Bit H.264` MP4 ConvNet** | `136` frames | `2,040` | `77.35%` (`72.70%` at 6k train) | **`0.0%`** (off-SM media path) |
| **`10-Bit AV1` `.ivf` OBU ConvNet** | **`38` frames (`3.58x` fewer)** | **`2,040`** | **`93.28%` (`93.38%` at 6k train)** | **`0.0%`** (`11,185` patches/s single-thread `libdav1d`) |

---

## Quickstart Commands

```bash
# 1. Run unit tests (Proposition-1 exact gauge invariance, H.264/AV1 storage, 38-frame AV1 OBU ConvNet)
pytest -q

# 2. Train nanoGPT on Tiny Shakespeare (~90s on CPU, ~10s on GPU)
python train.py --max-iters 600

# 3. Sample Shakespeare directly from Normal vs. H.264 (.mp4) vs. 10-bit AV1 (.ivf) nanoGPT
python sample.py --codec normal
python sample.py --codec h264 --qp 22
python sample.py --codec av1  --qp 26

# 4. Run the full Pillar-1 + Pillar-2 benchmark suite
python benchmark.py
```

## Repository Layout

- [`model.py`](model.py): Standard `nanoGPT` (`GPTConfig`, `GPT`) plus `apply_zero_gather_gauge()` (Proposition-1 Zero-Runtime-Gather Gauge Canonicalization: Fiedler spectral residual ordering, inter-layer MLP neuron assignment, head permutation, and continuous $O(d_h) \times O(d_h)$ Orthogonal Procrustes alignment).
- [`video_codec.py`](video_codec.py): `8-bit H.264`, `10-bit HEVC Main10 / RExt Lossless`, and `10-bit AV1 Main10` Raw-`Y` weight encoder/decoder with `NVENC`/`NVDEC` hardware detection, `4:2:0` trap ablation, `1`-Hop Star-GOP continual skill cartridges, and `PersistentNVDECStreamer`.
- [`av1_convnet.py`](av1_convnet.py): Pure-Python conformant `10-bit AV1 Main Profile` `.ivf` OBU bitstream compiler (`ExactBitAV1Encoder`, `compile_av1_10b_neural_frame`, `execute_av1_38frame_convnet`) plus the `136`-frame `8-bit H.264` MP4 ConvNet baseline.
- [`train.py`](train.py) & [`sample.py`](sample.py): Tiny-Shakespeare training and `.mp4` / `.ivf` video-backed text sampling.
- [`benchmark.py`](benchmark.py): End-to-end Pillar-1 & Pillar-2 benchmark script writing [`benchmarks/nanogpt_video_codec_benchmark.json`](benchmarks/nanogpt_video_codec_benchmark.json).
- [`tests/test_nanogpt_video_codec.py`](tests/test_nanogpt_video_codec.py): Automated `pytest` verification suite.

## Citation

```bibtex
@article{vonronge2026videocodec,
  title={Your {GPU}'s Unused Video Chip Works for Both Model Storage and Compute},
  author={von R{\"o}nge, Frederick},
  journal={Preprint},
  year={2026}
}
```

## License

MIT License. Baseline `GPT` implementation adapted from Andrej Karpathy's [`nanoGPT`](https://github.com/karpathy/nanoGPT) (MIT).
