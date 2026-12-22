# V1k Benchmarks

## Test Rig
- **GPUs:** 3x NVIDIA Tesla V100-PCIE-32GB (`sm_70`, 96 GiB HBM2 total)
- **PCIe Config:** PCIe Gen3 `x16 / x16 / x8` (GPU 0 @ x16, GPU 1 @ x16, GPU 2 @ x8, root-complex P2P, no NVLink)
- **Overclocks & Power:** HBM2 unlocked via `v100-unlock` to **999 MHz on GPU 0** (+14%) and **1053 MHz on GPUs 1 & 2** (+20%, stock 877 MHz); power limit **180 W per card** (stock 250 W); max SM clock 1380 MHz
- **CPU:** Intel Core i9-9820X (10C/20T @ 3.30 GHz, AVX-512)
- **RAM:** 128 GB DDR4 (125 GiB usable)
- **Storage:** KIOXIA KXG60ZNV1T02 1 TB NVMe SSD
- **OS & CUDA:** Arch Linux (`7.2.11-arch1-1`), CUDA 12.x

## Methodology
- **Corpus:** Real, non-repeating Rust & CUDA source files from this repo (`64k` baseline = `218,000` chars / ~62.7k tokens; `128k` headline = `436,000` chars / ~139.4k tokens).
- **Sampling:** Realistic daily settings: `temperature=0.6`, `top_p=0.95`, `presence_penalty=1.0` (`500` tok solo, `350` tok per concurrent agent).
- **Model:** `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL` 
- **1x V100-16GB Simulation:** Enforced with a physical `16,384 MiB` `cudaMalloc` VRAM lock on GPU 0 so the engine hits a real hardware OOM past 16 GB, paired with NVMe `O_DIRECT` n-gram streaming (`V1K_NGRAM=disk` / `--ple-io direct`).
- **Reproduce:** `python3 bench/realworld_bench.py --url http://127.0.0.1:8084/v1/chat/completions --model qfn-q4`

---

## Complete 4-Tier Real-World Matrix: V1k `v0.1.0` vs. Strata `0.1.84`

| Hardware Tier | Engine | 64k Cold (TTFT / dec) | 64k Warm (TTFT / dec) | **64k C=4** (Wall) | 128k Cold (TTFT / dec) | **128k Warm** (TTFT / dec) | **128k C=2** (Wall) |
|---|---|---:|---:|---:|---:|---:|---:|
| **3x V100-32GB** (96 GiB) | **V1k `v0.1.0`** (TP, Q8 Ring) | **18.72s** / **145.5 tok/s** | **420 ms** / **143.7 tok/s** | **163.5 tok/s** (8.25s) | 44.44s / **136.2 tok/s** | **646 ms** / **157.4 tok/s** | **98.2 tok/s** (7.13s) |
| **3x V100-32GB** (96 GiB) | Strata `0.1.84` (PP) | 19.95s / 70.1 tok/s | 623 ms / 82.1 tok/s | 99.1 tok/s (14.12s) | **39.41s** / 63.8 tok/s | 2,162 ms / 77.2 tok/s | 63.9 tok/s (10.95s) |
| **2x V100-32GB** (64 GiB) | **V1k `v0.1.0`** (TP, 24 GiB RAM) | 26.77s / **99.4 tok/s** | **504 ms** / **122.4 tok/s** | **132.7 tok/s** (10.52s) | 58.83s / **89.0 tok/s** | **836 ms** / **116.0 tok/s** | **87.0 tok/s** (8.00s) |
| **2x V100-32GB** (64 GiB) | Strata `0.1.84` (PP) | **25.87s** / 62.9 tok/s | 805 ms / 75.4 tok/s | 94.9 tok/s (14.76s) | **55.24s** / 58.8 tok/s | 2,111 ms / 70.7 tok/s | 58.1 tok/s (12.06s) |
| **1x V100-32GB** (32 GiB) | **V1k `v0.1.0`** (Sub-Batch, NVMe) | 56.94s / **54.3 tok/s** | **749 ms** / 59.1 tok/s | **77.4 tok/s** (18.09s) | 99.89s / **57.6 tok/s** | **910 ms** / 58.8 tok/s | **69.1 tok/s** (10.13s) |
| **1x V100-32GB** (32 GiB) | Strata `0.1.84` (Hybrid CPU+GPU) | **40.14s** / 52.2 tok/s | 876 ms / **60.9 tok/s** | 45.1 tok/s (31.07s) | **93.07s** / 49.2 tok/s | 2,375 ms / **59.3 tok/s** | 40.2 tok/s (17.43s) |
| **1x V100-16GB** (Hard Clamp) | **V1k `v0.1.0`** (Hybrid AVX2 + VRAM-KV) | **45.99s** / 27.6 tok/s | **939 ms** / 31.3 tok/s | **32.5 tok/s** (43.12s) | **106.02s** / 26.0 tok/s | **1,281 ms** / 28.8 tok/s | 26.2 tok/s (26.71s) |
| **1x V100-16GB** (Hard Clamp) | Strata `0.1.84` (Hybrid + Packed) | 49.62s / **33.3 tok/s** | 1,191 ms / **33.9 tok/s** | 30.5 tok/s (45.93s) | 107.05s / **30.2 tok/s** | 2,176 ms / **31.3 tok/s** | **29.7 tok/s** (23.55s) |

## Honest Takeaways
- **3x V100-32GB:** V1k wins on 64k cold prefill (`18.72s` vs `19.95s`), 128k warm decode (`157.4` vs `77.2 tok/s`, **2.04x**), 128k warm TTFT (`646` vs `2,162 ms`, **3.35x**), 64k C=4 (`163.5` vs `99.1`, **1.65x**), and 128k C=2 (`98.2` vs `63.9`, **1.54x**), directly from standard GGUF with no disk pack.
- **2x V100-32GB:** V1k leads by **1.64x** on 128k warm decode (`116.0` vs `70.7 tok/s`) and **1.40x-1.50x** on multi-agent concurrency.
- **1x V100-32GB:** V1k beats Strata by **1.72x** on both 64k C=4 (`77.4` vs `45.1`) and 128k C=2 (`69.1` vs `40.2`), **2.61x** on 128k warm TTFT (`910` vs `2,375 ms`), and wins cold decode (`57.6` vs `49.2 tok/s`).
- **1x V100-16GB:** Running directly from standard GGUF with zero disk packs, V1k's hybrid AVX2 multi-token CPU+GPU MoE engine (`cpu_moe.hpp` with 2-row fused `Q5_1`, 2-block unrolled `Q8_0`, multi-token `Q4_K`, and `15%` PCIe UVA miss splitting) + full VRAM INT8 KV cache + `2048x8` coalesced sub-batch staging beats Strata `0.1.84` on every TTFT tier (`64k Cold` `45.99s` vs `49.62s`, `64k Warm` `939` vs `1,191 ms`, `128k Cold` `106.02s` vs `107.05s`, `128k Warm` `1,281` vs `2,176 ms` / **1.70x faster**), wins `64k Cold` end-to-end wall time (`64.08s` vs `64.63s`), and beats Strata on `64k C=4` concurrency (`32.5` vs `30.5 wall tok/s`). Solo decode (`31.3` / `28.8 tok/s`, peaking at `33.0` / `31.7 tok/s` with `1024x16`) sits right alongside Strata's repacked experts while fitting 331k KV positions strictly inside `16,384 MiB` VRAM.
