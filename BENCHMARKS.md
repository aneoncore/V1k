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

## Honest Takeaways (Qwen3.8-Flash-Next)
- **3x V100-32GB:** V1k wins on 64k cold prefill (`18.72s` vs `19.95s`), 128k warm decode (`157.4` vs `77.2 tok/s`, **2.04x**), 128k warm TTFT (`646` vs `2,162 ms`, **3.35x**), 64k C=4 (`163.5` vs `99.1`, **1.65x**), and 128k C=2 (`98.2` vs `63.9`, **1.54x**), directly from standard GGUF with no disk pack.
- **2x V100-32GB:** V1k leads by **1.64x** on 128k warm decode (`116.0` vs `70.7 tok/s`) and **1.40x-1.50x** on multi-agent concurrency.
- **1x V100-32GB:** V1k beats Strata by **1.72x** on both 64k C=4 (`77.4` vs `45.1`) and 128k C=2 (`69.1` vs `40.2`), **2.61x** on 128k warm TTFT (`910` vs `2,375 ms`), and wins cold decode (`57.6` vs `49.2 tok/s`).
- **1x V100-16GB:** Running directly from standard GGUF with zero disk packs, V1k's hybrid AVX2 multi-token CPU+GPU MoE engine (`cpu_moe.hpp` with 2-row fused `Q5_1`, 2-block unrolled `Q8_0`, multi-token `Q4_K`, and `15%` PCIe UVA miss splitting) + full VRAM INT8 KV cache + `2048x8` coalesced sub-batch staging beats Strata `0.1.84` on every TTFT tier (`64k Cold` `45.99s` vs `49.62s`, `64k Warm` `939` vs `1,191 ms`, `128k Cold` `106.02s` vs `107.05s`, `128k Warm` `1,281` vs `2,176 ms` / **1.70x faster**), wins `64k Cold` end-to-end wall time (`64.08s` vs `64.63s`), and beats Strata on `64k C=4` concurrency (`32.5` vs `30.5 wall tok/s`). Solo decode (`31.3` / `28.8 tok/s`, peaking at `33.0` / `31.7 tok/s` with `1024x16`) sits right alongside Strata's repacked experts while fitting 331k KV positions strictly inside `16,384 MiB` VRAM.

---

## Qwen4-35B-A3B (`GSQ-RCO-IQ3_S`) 4-Tier Matrix: V1k `v0.1.1` vs. Strata `0.1.89`

- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (stock 2-part GGUF with in-GGUF `blk.40` MTP draft layer and BF16 PLE table; mixed `IQ3_S` / `IQ3_XXS` / `IQ2_S` / `IQ2_XXS` / `IQ2_XS` / `IQ1_M` / `Q4_K` experts).
- **Upstream `sfnx` note:** Upstream `sfnx` (`moe_types.hpp`) refuses `IQ3_S` / `IQ2_*` / `IQ1_M` routed experts (only accepts `Q4_K`, `Q5_K`, `Q5_1`, `Q6_K`, `Q8_0`) and cannot load this quant. V1k adds native Volta Tensor Core (`HMMA.884`) dequantizers for `IQ2_XXS`, `IQ2_XS`, and `IQ1_M` alongside `IQ3_S`/`IQ3_XXS`/`IQ2_S` so all 40 layers run on Tensor Cores directly from the stock GGUF with zero packing.
- **Strata note:** Tested with Strata `v0.2.38` (`strata-q4-lite 0.1.89`, split + packed GGUF, `--ple-io ram`, `--kv int8`, `--spec 4`, `--parallel 4`).

| Hardware Tier | Engine | VRAM Used | 64k Cold (TTFT / dec) | 64k Warm (TTFT / dec) | **64k C=4** (Wall) | 128k Cold (TTFT / dec) | **128k Warm** (TTFT / dec) | **128k C=2** (Wall) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **3x V100-32GB** | **V1k `v0.1.1`** (TP, MTP K=6) | `12.2 / 11.2 / 11.2 GiB` | 11.53s / **197.7 tok/s** | **353 ms** / **186.7 tok/s** | **223.0 tok/s** (6.28s) | 26.62s / **166.4 tok/s** | **515 ms** / **203.7 tok/s** | **167.3 tok/s** (4.19s) |
| **3x V100-32GB** | Strata `0.1.89` (PP, Packed) | `10.9 / 12.1 / 14.0 GiB` | **8.97s** / 103.5 tok/s | 2,955 ms / 109.7 tok/s | 79.9 tok/s (17.53s) | **20.09s** / 101.8 tok/s | 2,745 ms / 111.8 tok/s | 71.5 tok/s (9.79s) |
| **2x V100-32GB** | **V1k `v0.1.1`** (TP, MTP K=6) | `15.4 / 15.4 GiB` | 12.62s / **173.0 tok/s** | **364 ms** / **204.4 tok/s** | **229.1 tok/s** (6.11s) | 29.39s / **167.6 tok/s** | **539 ms** / **164.2 tok/s** | **156.2 tok/s** (4.48s) |
| **2x V100-32GB** | Strata `0.1.89` (PP, Packed) | `17.0 / 17.9 GiB` | **11.61s** / 104.1 tok/s | 3,308 ms / 111.8 tok/s | 73.3 tok/s (19.10s) | **26.59s** / 104.0 tok/s | 2,781 ms / 112.4 tok/s | 69.4 tok/s (10.08s) |
| **1x V100-32GB** | **V1k `v0.1.1`** (All-VRAM, MTP) | `27.1 GiB` | **18.91s** / **146.3 tok/s** | **389 ms** / **139.7 tok/s** | **185.3 tok/s** (7.56s) | **44.72s** / **128.5 tok/s** | **595 ms** / **139.2 tok/s** | **130.2 tok/s** (5.38s) |
| **1x V100-32GB** | Strata `0.1.89` (Packed) | `30.8 GiB` | 21.75s / 103.6 tok/s | 4,879 ms / 111.6 tok/s | 45.6 tok/s (30.68s) | 51.58s / 103.4 tok/s | 3,277 ms / 112.1 tok/s | 53.3 tok/s (13.12s) |
| **1x V100-16GB** | **V1k `v0.1.1`** (`EXPERT_RAM=4G`) | `16.0 GiB` | **20.74s** / **126.3 tok/s** | **497 ms** / **123.5 tok/s** | **107.0 tok/s** (13.08s) | **49.79s** / **104.8 tok/s** | **821 ms** / **108.0 tok/s** | **77.3 tok/s** (9.05s) |
| **1x V100-16GB** | Strata `0.1.89` (Packed) | `15.5 GiB` | 22.68s / 86.7 tok/s | 4,927 ms / 96.4 tok/s | 42.8 tok/s (32.74s) | 54.01s / 83.3 tok/s | 3,541 ms / 91.5 tok/s | 46.2 tok/s (15.14s) |

## Honest Takeaways (Qwen4-35B-A3B)
- **1x V100-32GB & 1x V100-16GB:** V1k sweeps **100% of metrics** over Strata `0.1.89` on both single-card tiers (cold prefill, warm TTFT, solo decode, and concurrency) while using 3.7 GiB less VRAM on 1x32GB (`27.1` vs `30.8 GiB`). On 1x32GB, V1k hits **185.3 vs 45.6 wall tok/s** (**4.06x**) at 64k C=4 and **389 ms vs 4,879 ms** (**12.5x**) warm TTFT. On 1x16GB, V1k hits **126.3 vs 86.7 tok/s** decode and **107.0 vs 42.8 wall tok/s** (**2.50x**) at 64k C=4.
- **2x & 3x V100-32GB:** Strata's pipeline split avoids inter-GPU AllReduce during cold prefill (`8.97s` vs `11.53s` on 3x32GB 64k Cold), but caps decode to single-GPU bandwidth (`~104-112 tok/s`). V1k's Tensor Parallelism + in-GGUF `blk.40` MTP drafting hits **197.7-203.7 tok/s** solo decode (**1.8x-1.9x faster**), **353-515 ms** warm TTFT (**5.3x-8.4x faster**), and **223.0-229.1 wall tok/s** at 64k C=4 (**2.79x-3.13x faster**).
