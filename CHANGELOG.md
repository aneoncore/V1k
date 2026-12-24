# Changelog

## v0.1.3 (2026-12-23)

- **Long-Output Truncation & Context Margin Fixes (`v1k-server`, `v1k-engine`):**
  - Raised omitted `max_tokens` default in `chat_completions` from `4096` to `32768` (keeping `reasoning_effort`'s hint at `4096`) so agent compression summaries no longer truncate with `finish_reason="length"` and abort.
  - Reserved the C++ `+ 8` token context safety margin in both `/v1/chat/completions` and `/v1/messages`, returning HTTP `400 context_length_exceeded` when a prompt fills the window instead of forwarding an invalid `BGEN`/`BGENI` request.
  - Re-clamped `max_new` **after** vision `<|image_pad|>` token expansion in `v1k-engine::generate` so image-bearing prompts near `max_context` no longer trip `BGENI: prompt + max_new exceed the context`.
- **Vision GPU & Image Handling (`v1k-engine`, `v1k-tokenizer`):**
  - Passed `--gpu` to `v1k-vision` when `gpu = true` with automatic CPU fallback if GPU init fails.
  - Stripped ASCII whitespace when decoding `data:` URL base64, emitted `<|image_pad|>` placeholders only when an image source is extracted, added Messages API `url` image support, removed `Box::leak`, and documented `[profiles.*.vision]` in `v1k.example.toml`.
- **Server Hardening & Monitor UI (`v1k-server`, `v1k-engine`):**
  - Added graceful `SIGTERM`/`SIGINT` shutdown to cleanly drain and tear down the CUDA engine, and bumped the `QUIT` shutdown grace timeout from `5s` to `15s` for multi-GPU teardown.
  - Raised the Axum HTTP request body limit from `2 MiB` to `256 MiB` for long contexts and inline images.
  - Added always-visible live **Prefill Speed** and **Decode Speed** cards to the Monitor UI.

## v0.1.2 (Planned)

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

## v0.1.1 (2026-12-22)

- **Qwen4-35B-A3B Native Support (`V1K_MODEL=35b`):**
  - Added full `V1K_MODEL=35b` build target (`N=2048, NL=40, NEXP=256, TOPK=8, FF=512, NQH=16, NKVH=2, HD=256`) with uneven query-head sharding across 1/2/3/4/6/8 V100s, merged `Q8_0` HC down-inject, BF16 PLE projections & table dequantization, and native in-GGUF `blk.40` MTP drafting (`--mtp nextn`).
  - Added native Volta Tensor Core (`HMMA.884`) `MmTile` prefill dequantizers for `IQ2_XXS`, `IQ2_XS`, and `IQ1_M` in `moe_mma.cuh`/`moe_mma.cu` so mixed-quant `GSQ-RCO-IQ3_S` models run 100% of layers on Tensor Cores (2.55x faster cold prefill: `29.44s -> 11.53s` at 64k Cold).
  - Benchmarked across all 4 V100 tiers (`3x32GB`, `2x32GB`, `1x32GB`, `1x16GB`) vs. Strata `0.1.89`: sweeps 100% of metrics on 1x32GB and 1x16GB, and hits up to `204.4 tok/s` solo decode, `353 ms` warm TTFT, and `229.1 wall tok/s` at 64k C=4 on multi-GPU.
- **1x V100-16GB Qwen3.8-Flash-Next Optimization:**
  - Hybrid AVX2 multi-token CPU+GPU MoE decode (`cpu_moe.hpp`), full VRAM INT8 KV cache (`331k` positions inside `16,384 MiB`), and `2048x8` coalesced sub-batch staging; beats Strata `0.1.84` on all 4 TTFT tiers, `64k Cold` total wall time, and `64k C=4` concurrency.
- **Doc & Runtime Cleanup:**
  - Removed context-inheriting subagent behavior and references from docs; updated `README.md`, `BENCHMARKS.md`, and `v1k.example.toml` with full Qwen4-35B-A3B support and 4-tier benchmarks.

## v0.1.0 (Initial Public Release)

First public release of V1k, consolidating all internal Volta (`sm_70`) bring-up, Rust rewrite, multi-agent scheduling, and low-VRAM work into a clean `0.1.0` baseline:

- **Native Rust Server & CLI (`crates/`):** Replaced Python frontends with a single compiled Rust binary (`v1k-core`, `v1k-tokenizer`, `v1k-engine`, `v1k-server`, `v1k-cli`) supporting `/v1/chat/completions`, `/v1/models`, and `/v1/messages`, native BPE/Tekken tokenizers, `<think>` and `<tool_call>` parsing, hot profile switching, and GPU vision.
- **V1k Monitor UI (`/`):** Real-time GPU telemetry (VRAM, clocks, temps, power, utilization), live **Conversation Cache** visualization (GPU prefix slots, parked RAM usage bar, recent cache events), and request history.
- **Concurrent Multi-Slot `BGEN` Scheduler:** Up to 4 simultaneous decoding slots on GPU with 3-turn boundary checkpointing and parked host-RAM conversation caching.
- **Volta (`sm_70`) PCIe & Kernel Optimizations:**
  - Split-tile 8-SM pipelined 3-card decode ring with coalesced `float2` MoE reduction, register-resident accumulation, and PTX `prefetch.global.L2` of `w_down`.
  - Q8_32 PCIe prefill ring (`V1K_PF_RING_Q8=1`, 1.88x less PCIe traffic, zero extra VRAM).
  - 50% fewer `__dp4a` instructions in `Q4_K` MoE kernels, register-unpacked multi-token `Q5_1`/`Q8_0` decode, FP16 Tensor-Core router & QSA indexer GEMMs, and single-pass FP16 WMMA + 2-pass BF16 radix QSA selection.
  - Zero-VRAM 19-int `ctl` speculative tree verification (`V1K_TREE=1` opt-in).
- **Single-GPU (`1x V100-32GB` & `1x V100-16GB`) Support:**
  - Native `V1K_GPUS=1` build with zero PCIe ring overhead, pool-safe RAM expert spilling, and dynamic VRAM INT8 KV arena lending (`331k` positions inside `16,384 MiB` with automatic idle-slot reclamation).
  - Hybrid AVX2 multi-token CPU+GPU MoE decode (`src/cpu_moe.hpp`: multi-token `Q4_K`, 2-row fused `Q5_1`, 2-block unrolled `Q8_0`, Dekker `seq_cst` worker pool, and parallel PCIe UVA miss splitting).
  - Double-buffered `2048x8` coalesced sub-batch VRAM staging (`V1K_PF_SUBBATCH=1`) and single-pass 1-GPU checkpointing (`45.99s` 64k Cold, `106.02s` 128k Cold on 1x16GB).
  - Direct NVMe n-gram streaming (`V1K_NGRAM=disk`, `O_DIRECT`) and optional host-RAM KV streaming (`V1K_KV_RAM=1`).
