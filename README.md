# V1k

A custom Rust + CUDA inference engine built specifically for NVIDIA Tesla V100 (`sm_70`) PCIe cards, from a single 16 GB card up to multi-GPU 3x 32 GB setups.

V1k is a single native Rust binary (`tokio` + `axum`) driving hand-tuned `sm_70` CUDA kernels directly from standard GGUF files. No Python, no `llama-server`, no disk packs. It gives you an OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`), a `/v1/messages` endpoint, native Rust tokenization, concurrent multi-agent slots, host-RAM KV streaming for 16 GB cards, and a live web Monitor page at `/` with GPU telemetry and a Conversation Cache view.

---

## Test Hardware

Every benchmark number in this repo was measured on my own box, with nothing hidden:

- **GPUs:** 3x NVIDIA Tesla V100-PCIE-32GB (`sm_70`, 96 GiB HBM2 total)
- **PCIe Config:** PCIe Gen3 **`x16 / x16 / x8`** (GPU 0 at x16, GPU 1 at x16, GPU 2 at x8, root-complex P2P, no NVLink)
- **V100 Overclocks & Power:** HBM2 memory unlocked via `v100-unlock` to **999 MHz on GPU 0** (+14%) and **1053 MHz on GPUs 1 & 2** (+20%, stock is 877 MHz). Power limit capped at **180 W per card** Max SM clock 1380 MHz.
- **CPU:** Intel Core i9-9820X (10 cores / 20 threads @ 3.30 GHz, AVX-512)
- **RAM:** 128 GB DDR4 (125 GiB usable)
- **Storage:** KIOXIA KXG60ZNV1T02 1 TB NVMe SSD (used for model loading and `O_DIRECT` n-gram streaming)
- **OS & CUDA:** Arch Linux (kernel `7.2.11-arch1-1`), CUDA 12.x
- **1x V100-16GB Testing:** Simulated honestly by locking a physical `16,384 MiB` `cudaMalloc` block on GPU 0 so the engine hits a real CUDA OOM if it ever tries to use past 16 GB.

---

## Model Support (Read This First)

- **Primary Supported Models:**
  - **Qwen3.8-Flash-Next** (`V1K_MODEL=fnx`, `UD-Q4_K_XL`, `IQ3_S`, etc.)
  - **Qwen4-35B-A3B** (`V1K_MODEL=35b`, `GSQ-RCO-IQ3_S`, `Q4_K`, `Q8_0`, etc., with native in-GGUF `blk.40` MTP drafting and Volta Tensor Core `IQ3_S`/`IQ2_XXS`/`IQ2_XS`/`IQ1_M` prefill)
- **Not Optimized / Not Officially Supported:** **Mistral 5 Nano** is not tuned or officially supported at this time. Theoretically, I would like to make this work on any MoE model in the sub ~200B parameter range.

---

## Real-World Benchmarks (64k & 128k Non-Repeating Codebase)

I tried to base benchmarks in reality, not high scores, with contexts frequently encountered with agentic use. Every number below uses real, non-repeating Rust/CUDA source files (`64k` baseline = ~62.7k tokens, `128k` headline = ~139.4k tokens) with realistic daily sampling (`temperature=0.6`, `top_p=0.95`, `presence_penalty=1.0`) on `Qwen3.8-Flash-Next UD-Q4_K_XL`. See [BENCHMARKS.md](BENCHMARKS.md) for the full breakdown and head-to-head comparisons.

| Hardware Tier | 64k Cold (TTFT / dec) | 64k Warm (TTFT / dec) | **64k C=4** (4 Concurrent) | 128k Cold (TTFT / dec) | **128k Warm** (TTFT / dec) | **128k C=2** (2 Concurrent) |
|---|---:|---:|---:|---:|---:|---:|
| **3x V100-32GB** (96 GiB) | **18.72s** / **145.5 tok/s** | **420 ms** / **143.7 tok/s** | **163.5 wall tok/s** (8.25s) | 44.44s / **136.2 tok/s** | **646 ms** / **157.4 tok/s** | **98.2 wall tok/s** (7.13s) |
| **2x V100-32GB** (64 GiB) | 26.77s / 99.4 tok/s | 504 ms / 122.4 tok/s | 132.7 wall tok/s (10.52s) | 58.83s / 89.0 tok/s | 836 ms / 116.0 tok/s | 87.0 wall tok/s (8.00s) |
| **1x V100-32GB** (NVMe) | 56.94s / 54.3 tok/s | 749 ms / 59.1 tok/s | 77.4 wall tok/s (18.09s) | 99.89s / 57.6 tok/s | 910 ms / 58.8 tok/s | 69.1 wall tok/s (10.13s) |
| **1x V100-16GB** (Hybrid AVX2 + NVMe) | **45.99s** / 27.6 tok/s | **939 ms** / 31.3 tok/s | **32.5 wall tok/s** (43.12s) | **106.02s** / 26.0 tok/s | **1,281 ms** / 28.8 tok/s | 26.2 wall tok/s (26.71s) |

### Qwen4-35B-A3B (`GSQ-RCO-IQ3_S`, Native Stock GGUF + `blk.40` MTP)

| Hardware Tier | 64k Cold (TTFT / dec) | 64k Warm (TTFT / dec) | **64k C=4** (4 Concurrent) | 128k Cold (TTFT / dec) | **128k Warm** (TTFT / dec) | **128k C=2** (2 Concurrent) |
|---|---:|---:|---:|---:|---:|---:|
| **3x V100-32GB** (12.2 GiB/card) | 11.53s / **197.7 tok/s** | **353 ms** / **186.7 tok/s** | **223.0 wall tok/s** (6.28s) | 26.62s / **166.4 tok/s** | **515 ms** / **203.7 tok/s** | **167.3 wall tok/s** (4.19s) |
| **2x V100-32GB** (15.4 GiB/card) | 12.62s / **173.0 tok/s** | **364 ms** / **204.4 tok/s** | **229.1 wall tok/s** (6.11s) | 29.39s / **167.6 tok/s** | **539 ms** / **164.2 tok/s** | **156.2 wall tok/s** (4.48s) |
| **1x V100-32GB** (27.1 GiB) | **18.91s** / **146.3 tok/s** | **389 ms** / **139.7 tok/s** | **185.3 wall tok/s** (7.56s) | **44.72s** / **128.5 tok/s** | **595 ms** / **139.2 tok/s** | **130.2 wall tok/s** (5.38s) |
| **1x V100-16GB** (`EXPERT_RAM=4G`) | **20.74s** / **126.3 tok/s** | **497 ms** / **123.5 tok/s** | **107.0 wall tok/s** (13.08s) | **49.79s** / **104.8 tok/s** | **821 ms** / **108.0 tok/s** | **77.3 wall tok/s** (9.05s) |

---

## What V1k Actually Does Under the Hood (allegedly)

- **Multi-GPU Volta PCIe Tricks:**
  - Split-tile 8-SM pipelined 3-card decode ring with coalesced `float2` MoE reduction, register-resident accumulation, and PTX `prefetch.global.L2` of `w_down` while PCIe waits.
  - Q8_32 PCIe prefill ring (`V1K_PF_RING_Q8=1`) that cuts TP prefill PCIe traffic by 1.88x (`4,352 B/row` vs `8,192 B/row` BF16) with zero extra VRAM.
  - 50% fewer `__dp4a` instructions in `Q4_K` MoE kernels, register-unpacked multi-token `Q5_1`/`Q8_0` decode, FP16 Tensor-Core router & QSA indexer GEMMs, and single-pass FP16 WMMA + 2-pass BF16 radix QSA selection.
- **Single-GPU (`1x V100-32GB` & `1x V100-16GB`) Support:**
  - Native `V1K_GPUS=1` build with zero PCIe ring overhead and pool-safe RAM expert spilling.
  - Hybrid CPU+GPU MoE decode (`cpu_moe.hpp` with pure 256-bit AVX2 multi-token `Q4_K`, 2-row fused `Q5_1`, 2-block unrolled `Q8_0`, Dekker lock-free spin dispatch, and `FNX_CPU_GPU_SPLIT=15` parallel PCIe UVA offloading) plus full VRAM INT8 KV cache (`331k` positions inside `16,384 MiB` via dynamic arena lending and idle-slot reclamation).
  - Double-buffered multi-chunk sub-batch VRAM staging (`V1K_PF_SUBBATCH=1`, `2048x8` chunks, coalesced contiguous DMA) so un-staged RAM experts don't thrash PCIe during prefill.
  - Optional host-RAM KV streaming (`V1K_KV_RAM=1`) via UVA-mapped pinned host memory for extreme context budgets.
  - Direct NVMe n-gram streaming (`V1K_NGRAM=disk`, `O_DIRECT`) so the 29.5 GB n-gram table doesn't eat your system RAM on single-card rigs.
- **Concurrent Multi-Slot Decoding (`BGEN`):**
  - Up to 4 simultaneous decoding slots on GPU with 3-turn boundary checkpointing and parked host-RAM conversation caching.
- **Monitor UI (`/`):**
  - Live per-GPU VRAM, clocks, temps, power, utilization, a **Conversation Cache** panel (live GPU prefix slots + parked RAM cache usage + recent cache events), and request history.

---

## Building From Source

### Why is `ggml` (from `llama.cpp`) needed?
V1k does **not** run `llama.cpp` or `llama-server` for inference, scheduling, or CUDA execution. The Rust host (`v1k`) handles the entire server, tokenization, chat templates, tool parsing, and multi-slot scheduling, and `v1k-cuda` runs our own Volta `sm_70` CUDA kernels. We only link two tiny shared libraries from `ggml` (`libggml-base.so` and `libggml-cpu.so`) for GGUF quant struct definitions and CPU dequant/SIMD helpers.

### Prerequisites
- Linux x86-64 with CUDA Toolkit 12.x (`nvcc` with `-arch=sm_70`) and `g++`
- Rust toolchain (`cargo` 1.78+)
- `ggml` (`libggml-base.so` and `libggml-cpu.so`) built in `third_party/llama.cpp`

### Build Commands
```bash
# 1. Build the Rust server & CLI
cargo build --release --bin v1k

# 2. Build the Volta (sm_70) CUDA engine for your model (`fnx` or `35b`) and card count (1, 2, 3, 4, 6, or 8)
make -C cuda -j$(nproc) V1K_MODEL=fnx V1K_GPUS=3 bin/v1k-cuda   # Flash-Next, 3x V100
make -C cuda -j$(nproc) V1K_MODEL=35b V1K_GPUS=3 bin/v1k-cuda   # Qwen4-35B-A3B, 3x V100
make -C cuda -j$(nproc) V1K_MODEL=35b V1K_GPUS=1 bin/v1k-cuda   # Qwen4-35B-A3B, 1x V100 (32GB or 16GB)
```

---

## Quickstart

1. Copy `v1k.example.toml` to `v1k.toml` and update the paths for your GGUF, tokenizer, and `v1k-cuda` binary.
2. Start the server:
   ```bash
   ./target/release/v1k serve --config ./v1k.toml
   ```
3. Open `http://<host>:8084/` for the V1k Monitor, and point your client at `http://<host>:8084/v1`.

### Main Environment Variables (`V1K_*`)
| Variable | Default | What it does |
|---|---|---|
| `V1K_MODEL` | `fnx` | Compile-time model target (`fnx` for Qwen3.8-Flash-Next, `35b` for Qwen4-35B-A3B) |
| `V1K_GPUS` | `3` | Compile-time GPU count (`1`, `2`, `3`, `4`, `6`, `8`) |
| `V1K_PF_ROWS` | `4096` | Prefill chunk size (multiple of 16, up to `8192`) |
| `V1K_PF_RING_Q8` | `1` | Q8_32 compressed PCIe prefill ring (1.88x less PCIe traffic) |
| `V1K_PF_SUBBATCH` | `1` | Double-buffered multi-chunk sub-batch VRAM staging on 1-GPU |
| `V1K_KV_RAM` | `0` | Put the paged KV cache in UVA-mapped pinned host RAM (set `1` for 1x16GB at 128k+) |
| `V1K_NGRAM` | `ram` | Set `disk` to stream the n-gram/PLE table from NVMe (`O_DIRECT`) instead of locking RAM |
| `V1K_EXPERT_RAM_GIB` | `3` | How many GiB of coldest routed experts to put in host RAM (`0` for all-VRAM on 3x32GB) |
| `V1K_ARENA_RESERVE_MIB` | `512` | Free VRAM headroom reserved per card (`384` works well on tuned 3x32GB) |
| `V1K_TREE` | `0` | Speculative tree verification (`0` for 512-expert MoE, `1` for dense models) |

See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for credits and [CHANGELOG.md](CHANGELOG.md) for the `v0.1.0` summary.
