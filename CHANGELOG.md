# Changelog

## v0.1.1 (Planned)

- **Qwen 4 35B-A3B Inference:** Bring Qwen 4 35B-A3B to serviceable, verified inference on V100 hardware.
- **Benchmark Harness Overhaul & Re-run (`bench/realworld_bench.py`, `BENCHMARKS.md`):**
  - *[Critical]* Fix token-count fallback so throughput numbers cannot be skewed by missing usage fields.
  - *[Critical]* Measure actual prompt tokens to validate the 64k and 128k context tiers.
  - *[High]* Verify prefix cache hits explicitly so warm tests are proven warm.
  - *[High]* Clarify concurrent-prefix vs. cloned-agent testing so concurrency claims stay exact.
  - *[High]* Add repeated trials (multi-run stats) instead of single-shot runs.
  - *[Medium]* Separate reasoning TTFT (`<think>`) from visible-answer TTFT.
  - *[Medium]* Record corpus manifest and hash for full reproducibility.
  - *[Medium]* Capture GPU telemetry (clocks, power, temps, VRAM) alongside benchmark runs.
  - *[Medium]* Correct decode TPS calculation for consistent cross-engine comparison.

## v0.1.0 (Initial Public Release)

First public release of V1k, consolidating all internal Volta (`sm_70`) bring-up, Rust rewrite, multi-agent scheduling, and low-VRAM work into a clean `0.1.0` baseline:

- **Native Rust Server & CLI (`crates/`):** Replaced Python frontends with a single compiled Rust binary (`v1k-core`, `v1k-tokenizer`, `v1k-engine`, `v1k-server`, `v1k-cli`) supporting `/v1/chat/completions`, `/v1/models`, and `/v1/messages`, native BPE/Tekken tokenizers, `<think>` and `<tool_call>` parsing, hot profile switching, and GPU vision.
- **V1k Monitor UI (`/`):** Real-time GPU telemetry (VRAM, clocks, temps, power, utilization), live **Conversation Cache** visualization (GPU prefix slots, parked RAM usage bar, live prefix clones, recent cache events), and request history.
- **Concurrent Multi-Agent `BGEN` Scheduler:** Up to 4 simultaneous decoding slots on GPU with 3-turn boundary checkpointing and sub-second live prefix cloning.
- **Volta (`sm_70`) PCIe & Kernel Optimizations:**
  - Split-tile 8-SM pipelined 3-card decode ring with coalesced `float2` MoE reduction, register-resident accumulation, and PTX `prefetch.global.L2` of `w_down`.
  - Q8_32 PCIe prefill ring (`V1K_PF_RING_Q8=1`, 1.88x less PCIe traffic, zero extra VRAM).
  - 50% fewer `__dp4a` instructions in `Q4_K` MoE kernels, register-unpacked multi-token `Q5_1`/`Q8_0` decode, FP16 Tensor-Core router & QSA indexer GEMMs, and single-pass FP16 WMMA + 2-pass BF16 radix QSA selection.
  - Zero-VRAM 19-int `ctl` speculative tree verification (`V1K_TREE=1` opt-in).
- **Single-GPU (`1x V100-32GB` & `1x V100-16GB`) Support:**
  - Native `V1K_GPUS=1` build with zero PCIe ring overhead and pool-safe RAM expert spilling.
  - Double-buffered multi-chunk sub-batch VRAM staging (`V1K_PF_SUBBATCH=1`).
  - Host-RAM KV streaming (`V1K_KV_RAM=1`) via UVA-mapped pinned host memory for 128k+ context on 16 GB cards.
  - Direct NVMe n-gram streaming (`V1K_NGRAM=disk`, `O_DIRECT`) and AVX-512/AVX-2 CPU MoE pool (`src/cpu_moe.hpp`).
