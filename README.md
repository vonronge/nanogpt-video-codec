# nanogpt-video-codec

**Reference `nanoGPT` port for the paper:**
*"Your GPU's Unused Video Chip Works for Both Model Storage and Compute"* (Frederick von Rönge, December 2026)

Every modern consumer and datacenter GPU contains dedicated fixed-function media engines (`NVENC` / `NVDEC`, AMD `VCN`, Intel `Quick Sync`) with their own silicon area, local SRAM, and DMA paths. During standard LLM training and inference, CUDA Streaming Multiprocessors (SMs) and Tensor Cores sit near 100% load while the video chip sits at **0% utilization**.

This repository ports Andrej Karpathy's [`nanoGPT`](https://github.com/karpathy/nanoGPT) to turn that idle media block into a zero-SM-contention co-processor across two equal-weight pillars:

1. **Pillar 1 (Model Storage & Persistent `NVDEC` Streaming):** Compresses and streams `nanoGPT` transformer weights through hardware video codecs (`8-bit H.264` `.mp4`, `10-bit HEVC Main10 P010` `.mp4`, and `10-bit AV1 Main10 P010` `.ivf`) using **Zero-Runtime-Gather Gauge Canonicalization** (`0` runtime permutation FLOPs, `4.47e-6` max FP32 logit difference) and `10-bit` Raw-`Y` luma isolation (`U = V = 512`), plus `1`-Hop Star-GOP continual skill cartridges (`O(1)` 2-frame random-access seek) and a persistent pre-warmed `NVDEC` pipe.
2. **Pillar 2 (Video Decoder as Neural Compute Co-Processor):** Includes a pure-Python **conformant `10-bit AV1 Main Profile` `.ivf` OBU bitstream compiler** ([`av1_convnet.py`](av1_convnet.py)) that compiles a 6-branch, `38`-frame 2D ConvNet (`2,040` parallel `32x32` tiles per `1920x1152` frame) directly into standard AV1 decoder silicon blocks (`7x7 RESTORE_WIENER` convolutions, `RESTORE_SGRPROJ` lateral inhibition, `10-bit Clip1 [0..1023]` ReLU rectification, and AV1 Section 7.10.2.2 `2x` Inter-Frame Reference-Scaled Spatial Pooling), executable by unmodified `ffmpeg` / `libdav1d` / `av1_cuvid` with zero host pixel filtering.

## Head-to-Head Benchmark: Normal vs. `H.264` vs. `10-Bit HEVC` vs. `10-Bit AV1`

Reproduce all tables below on any machine (GPU with `NVENC`/`NVDEC` + `NVML` power telemetry, or pure CPU with `FFmpeg`) via:

```bash
pip install -r requirements.txt
python benchmark.py --measure-tps-energy
```

### Pillar 1: `nanoGPT` Tiny-Shakespeare (`6` Layers, `2.71M` Params)

| Arm | Format | Gauge Aligned | Bits/Weight (`bpw`, lower is better) | Compression vs. FP16 (higher is better) | Weight SNR (`dB`, higher is better) | Val Perplexity (lower is better) | Val BPC (lower is better) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal `nanoGPT` (`FP16`)** | Raw | No | `16.00` | `1.00x` | `inf` | **`7.411`** | **`2.890`** |
| `H.264` Naive `4:2:0` Chroma Trap | `.mp4` (8b) | Yes | `3.26` | `4.90x` | `1.19` | `15.705` (+8.293) | `3.973` |
| `H.264` Unsorted Raw-`Y` (`QP 22`) | `.mp4` (8b) | No | `3.02` | `5.30x` | `14.65` | `7.493` (+0.082) | `2.906` |
| **`H.264` Gauge-Aligned Raw-`Y` (`QP 22`)** | `.mp4` (8b) | Yes | `3.07` | `5.22x` | `14.83` | **`7.430`** (+0.019) | **`2.893`** |
| `H.264` Gauge-Aligned Tight (`QP 30`) | `.mp4` (8b) | Yes | `1.59` | `10.07x` | `6.01` | `9.100` (+1.689) | `3.186` |
| `HEVC` `10-Bit` Gauge-Aligned (`QP 22`) | `.mp4` (10b) | Yes | `3.09` | `5.17x` | `13.58` | `7.667` (+0.256) | `2.939` |
| **`HEVC` `10-Bit` Lossless Raw-`Y`** | `.mp4` (10b) | Yes | `13.26` | `1.21x` | **`55.84`** | **`7.412`** (+0.0003) | **`2.890`** |
| **`AV1` `10-Bit` Gauge-Aligned (`QP 26`)** | `.ivf` (10b) | Yes | **`3.91`** | **`4.09x`** | **`20.85`** | **`7.422`** (+0.010) | **`2.892`** |
| **`AV1` `10-Bit` Ultra-Low (`QP 38`)** | `.ivf` (10b) | Yes | **`2.74`** | **`5.84x`** | `13.86` | **`7.465`** (+0.054) | **`2.900`** |
| `NF4` (`group=64`) + `Zstd` Baseline | Binary (4b) | Yes | `4.07` | `3.93x` | `20.60` | `7.411` (-0.001) | `2.890` |

**Key takeaways on `nanoGPT` and `360M` to `4B` LLMs:**
- **Why naive `4:2:0` MP4 packing fails (`1.19 dB` SNR, `15.705` PPL):** Hardware codecs default to `4:2:0` chroma subsampling, discarding 75% of any weights placed into `U` and `V`. Isolating weights strictly in the full-resolution `Y` luma plane with neutral `U = V = 128` (`8-bit`) or `U = V = 512` (`10-bit`) adds `< 0.02%` chroma bitrate overhead while restoring full spatial precision.
- **Why `10-bit AV1` outperforms `8-bit H.264` and `NF4 + Zstd`:** Gauge-aligned `8-bit H.264` works well at `3.07 bpw` (`7.430` vs. `7.411` normal PPL) and degrades at tighter bitrates (`9.100` PPL at `QP 30`) due to 8-bit (`[0..255]`) dynamic range limits. Moving to `10-bit AV1` (`[0..1023]`) reaches `20.85 dB` SNR at `3.91 bpw` (beating `NF4 + Zstd` in both bitrate and SNR) and holds `7.465` PPL down at `2.74 bpw` (`5.84x` compression). On `SmolLM2-360M` (`2.83 bpw`, `66.7%` reasoning accuracy vs. `64.6%` for `4.04 bpw` `NF4 + Zstd`) and `Dory2.0-4B` (`3.87 bpw`, `16.32` PPL, `83.3%` reasoning accuracy vs. `81.2%` for `4.04 bpw` `NF4 + Zstd` and `35.4%` for iso-bitrate SVD), `10-bit AV1` is smaller while matching or exceeding baseline accuracy, and reaches `0.49 bpw` (`32.5x` compression) on continual Star-GOP skill vaults.

### Autoregressive Throughput (`TPS`) & Hardware Energy Efficiency (`NVIDIA L4`, `20 Hz` NVML)

Once `NVDEC` (`av1_cuvid` / `hevc_cuvid` / `h264_cuvid`) materializes a gauge-aligned `.ivf` or `.mp4` trunk into standard `FP16` weights on the GPU, Proposition 1 requires **`0` runtime gather FLOPs** and **`0` per-token SM dequantization instructions**. By contrast, weight-only `NF4` quantization dequantizes LUT blocks on CUDA SMs during every token step:

| Storage / Execution Arm (`nanoGPT` `2.71M` on `NVIDIA L4`) | `bpw` (lower is better) | Steady-State `TPS` (`tok/s`, higher is better) | `TPS` Retention vs. FP16 (higher is better) | Mean Active GPU Power (`W`, lower is better) | Total Board Energy (`mJ/tok`, lower is better) | One-Time Decode Load (`J`, lower is better) | Break-Even vs. On-SM `NF4` (lower is better) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal `FP16` Resident (`av1_cuvid` Ref)** | `16.00` | **`386.4`** (`371.7` bench) | **`100.0%`** | `34.59 W` | **`89.52 mJ/tok`** | `0.00 J` (`0 ms`) | `0` tokens |
| **`8-Bit H.264` (`QP 22`, Gauge -> `FP16`)** | `2.61` to `3.07` | **`392.1`** (`378.7` bench) | **`101.5%`** | `35.13 W` | **`89.58 mJ/tok`** | `1.01 J` (`26.9 ms` pipe) | **`13` to `165` tokens** |
| **`10-Bit HEVC` (`QP 22`, Gauge -> `FP16`)** | `2.68` to `3.09` | **`374.0`** (`378.0` bench) | **`96.8%`** | `35.91 W` | **`95.99 mJ/tok`** | `2.01 J` (`61.6 ms` pipe) | **`29` to `180` tokens** |
| **`10-Bit AV1` (`QP 26`, Gauge -> `av1_cuvid` `FP16`)** | **`3.91`** | **`386.2`** (`381.2` bench) | **`99.95%`** | `35.08 W` | **`90.83 mJ/tok`** | `2.41 J` (`75.2 ms` pipe) | **`35` to `169` tokens** |
| **`10-Bit AV1` (`QP 38`, Gauge -> `av1_cuvid` `FP16`)** | **`2.74`** | **`399.3`** (`380.1` bench) | **`103.3%`** | `36.26 W` | **`90.82 mJ/tok`** | `2.01 J` (`58.4 ms` pipe) | **`27` to `171` tokens** |
| **`10-Bit AV1` Persistent `av1_cuvid` Concurrent Swap** | **`3.91`** | **`392.3`** (`278.0` fps swap) | **`101.5%`** | `34.10 W` | **`86.91 mJ/tok`** | Live background stream | **`80` to `161` tokens** |
| **Per-Token On-SM `NF4` LUT Dequant (`group=64`)** | `4.08` | `220.7` (`219.3` bench) | `57.1%` (**`-42.9%`**) | `36.44 W` | `165.14 mJ/tok` (**`+84.5%`**) | `0.00 J` (per-token SM tax) | Baseline (`+74.3 mJ/tok` tax) |

- **Scaling to `SmolLM2-360M` on `NVIDIA L4` (`20 Hz` NVML):** `10-bit AV1` materialized via `av1_cuvid` retains **`97.2%` to `99.1%`** of uncompressed `FP16` throughput (`27.4` to `28.0` vs. `28.2 tok/s`; `1,447.4` to `1,487.6` vs. `1,417.9 mJ/tok`), whereas per-token On-SM `NF4` drops throughput to **`18.9 tok/s` (`67.0%` retention)** and inflates GPU energy to **`2,344.7 mJ/tok` (`+65.4%` more `mJ/tok`)**. The one-time `av1_cuvid` decode energy (`47.1` to `54.5 J` across `416` `1024x1024` frames) breaks even after just **`53` to `64` generated tokens**.

### Pillar 2: `2,040`-Tile 2D ConvNet Co-Processor (`Normal` vs. `136`-Frame `H.264` vs. `38`-Frame `10-Bit AV1`)

| Execution Path | Video Frames (lower is better) | Parallel Tiles / Frame | Out-of-Sample `MNIST` / `Unlimited-OCR` Acc (higher is better) | Co-Resident `SmolLM2-360M` `TPS` & `mJ/tok` Overhead (`NVIDIA L4`, lower overhead is better) |
| :--- | :---: | :---: | :---: | :---: |
| **Normal CUDA Micro-ConvNet (GPU SMs)** | N/A (CUDA SMs) | Batch | **`96.18%` / `99.80%`** | Spikes board power `41.2 W -> 59.0 W` (**`+47.9%` `mJ/tok` penalty**, `2,174.3 mJ/tok`; `119.5%` GEMM slowdown) |
| **`8-Bit H.264` MP4 ConvNet (`h264_cuvid`)** | `136` frames | `2,040` | `77.35%` / `83.24%` | `26.6 tok/s` (`94.9%` LLM `TPS` retained, **`+7.4%` `mJ/tok` overhead**, `1,579.1 mJ/tok`) |
| **`10-Bit AV1` `.ivf` OBU ConvNet (`av1_cuvid` / `libdav1d`)** | **`38` frames (`3.58x` fewer)** | **`2,040`** | **`93.28%` / `100.00%`** | **`27.0 tok/s` (`96.4%` LLM `TPS` retained, `-0.6%` `mJ/tok` change, `1,461.7 mJ/tok`)** |

## Quickstart Commands

```bash
# 1. Run unit tests (Proposition-1 exact gauge invariance, H.264/AV1 storage, 38-frame AV1 OBU ConvNet, TPS/energy fallback)
pytest -q

# 2. Train nanoGPT on Tiny Shakespeare (~90s on CPU, ~10s on GPU)
python train.py --max-iters 600

# 3. Sample Shakespeare directly from Normal vs. H.264 (.mp4) vs. 10-bit AV1 (.ivf) nanoGPT
python sample.py --codec normal
python sample.py --codec h264 --qp 22
python sample.py --codec av1  --qp 26

# 4. Run the full Pillar-1 + Pillar-2 benchmark suite with live TPS & NVML energy telemetry
python benchmark.py --measure-tps-energy
```

## Repository Layout

- [`model.py`](model.py): Standard `nanoGPT` (`GPTConfig`, `GPT`) plus `apply_zero_gather_gauge()` (Proposition-1 Zero-Runtime-Gather Gauge Canonicalization: Fiedler spectral residual ordering, inter-layer MLP neuron assignment, head permutation, and continuous $O(d_h) \times O(d_h)$ Orthogonal Procrustes alignment).
- [`video_codec.py`](video_codec.py): `8-bit H.264`, `10-bit HEVC Main10 / RExt Lossless`, and `10-bit AV1 Main10` Raw-`Y` weight encoder/decoder with `NVENC`/`NVDEC` hardware detection, `4:2:0` trap ablation, `1`-Hop Star-GOP continual skill cartridges, `PersistentNVDECStreamer`, `GPUPowerMeter` (`20 Hz` NVML), and `OnSMNF4Linear`.
- [`av1_convnet.py`](av1_convnet.py): Pure-Python conformant `10-bit AV1 Main Profile` `.ivf` OBU bitstream compiler (`ExactBitAV1Encoder`, `compile_av1_10b_neural_frame`, `execute_av1_38frame_convnet`) plus the `136`-frame `8-bit H.264` MP4 ConvNet baseline.
- [`train.py`](train.py) & [`sample.py`](sample.py): Tiny-Shakespeare training and `.mp4` / `.ivf` video-backed text sampling.
- [`benchmark.py`](benchmark.py): End-to-end Pillar-1, Pillar-2, and `--measure-tps-energy` benchmark script writing [`benchmarks/nanogpt_video_codec_benchmark.json`](benchmarks/nanogpt_video_codec_benchmark.json).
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
