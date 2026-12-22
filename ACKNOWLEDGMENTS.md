# Acknowledgments

V1k is a standalone Rust inference host, tokenizer, API server, and NVIDIA Tesla V100 (`sm_70`) kernel optimization project.

Several architectural ideas and CUDA foundations came from open-source inference work, of which a huge portion of this project derives:

* **sfnx (`johnfink8/sfnx`)**: Volta (`sm_70`) Qwen3.8-Flash-Next CUDA engine foundation, paged int8 KV-cache arena, Hyper-Connections (`hc_read`) cooperative kernel, and engine stdio protocol.
* **ggml / llama.cpp (`ggml-org/llama.cpp`)**: GGUF format specification, quantization block layouts (`Q4_K`, `Q5_1`, `IQ3_S`, `Q8_0`), and the `libggml-base` / `libggml-cpu` helper libraries.
* **Strata (`Niko1221/Strata`)**: Ideas around long-context chunking, low-VRAM host-RAM KV streaming, and multi-GPU PCIe collective fusion.

All Rust crates in `crates/` (`v1k-core`, `v1k-tokenizer`, `v1k-engine`, `v1k-server`, `v1k-cli`), the Monitor UI and Conversation Cache view, the async `BGEN` multi-agent multiplexer, and the V1k Volta optimizations (split-tile 8-SM pipelined decode ring with PTX L2 prefetching, Q8_32 PCIe prefill ring, single-pass WMMA + 2-pass BF16 radix QSA select, FP16 Tensor-Core router/indexer GEMMs, native `V1K_GPUS=1` double-buffered sub-batch staging, and `V1K_KV_RAM=1` host-RAM KV streaming) were built specifically for V1k on Tesla V100 hardware.
