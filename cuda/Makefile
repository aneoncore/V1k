# V1k CUDA backend build (Volta V100, sm_70)
#   make              build bin/v1k-cuda and bin/v1k-vision (builds llama.cpp libs first if missing)
#   make V1K_GPUS=1   build for a specific GPU count: 1, 2, 3 (default), 4, 6, or 8
#   make V1K_MODEL=35b build for Qwen4-35B-A3B (default: fnx for Qwen3.8-Flash-Next)
#   make test-bin     build unit/probe test binaries
#   make trace        build CUPTI kernel tracer (tools/trace/libcupti_trace.so)
#   make clean        remove build/ and bin/
#   LLAMA=path        path to llama.cpp checkout (default: ../third_party/llama.cpp)
#   CUDA=path         CUDA toolkit path (default: /usr/local/cuda)
#   ARCH=70           CUDA compute capability (default: 70 for V100)
#   HOST_CXX=g++-14   host C++ compiler for nvcc and vision encoder

.DEFAULT_GOAL := build
.PHONY: build clean test-bin trace llama-check

MAKEFLAGS += --no-builtin-rules
.SUFFIXES:

CUDA     ?= /usr/local/cuda
NVCC     := $(CUDA)/bin/nvcc
HOST_CC  ?= gcc-14
HOST_CXX ?= g++-14

ARCH ?= 70
override ARCH := $(strip $(ARCH))
$(if $(word 2,$(ARCH)),$(error ARCH: expected a single value, got '$(ARCH)'))
$(if $(filter 75,$(ARCH)),$(error ARCH: 75 (Turing) only has 64 KB shared memory per block; V1k prefill requires ~73 KB))
$(if $(filter 70 80 86 89 90 100 120,$(ARCH)),,$(error ARCH: unsupported compute capability '$(ARCH)' (V1k targets 70 / Volta V100)))

V1K_GPUS ?= 3
override V1K_GPUS := $(strip $(V1K_GPUS))
$(if $(word 2,$(V1K_GPUS)),$(error V1K_GPUS: expected a single value, got '$(V1K_GPUS)'))
$(if $(filter 1 2 3 4 6 8,$(V1K_GPUS)),,$(error V1K_GPUS: must be 1, 2, 3, 4, 6, or 8; got '$(V1K_GPUS)'))

V1K_MODEL ?= fnx
override V1K_MODEL := $(strip $(V1K_MODEL))
$(if $(filter fnx 35b,$(V1K_MODEL)),,$(error V1K_MODEL: must be fnx or 35b; got '$(V1K_MODEL)'))
FNX_35B := $(if $(filter 35b,$(V1K_MODEL)),1,0)

LLAMA ?= $(abspath $(CURDIR)/../third_party/llama.cpp)
GG    := $(LLAMA)/ggml
LOCAL_LIB := $(abspath $(CURDIR)/../lib)

NVFLAGS := -DFNX_DIR='"$(abspath $(CURDIR)/..)"' \
           -DFNX_NCARD=$(V1K_GPUS) \
           -DFNX_ARCH=$(ARCH) \
           -DFNX_27B=0 \
           -DFNX_35B=$(FNX_35B) \
           -DFNX_Q4_35B=$(FNX_35B) \
           -O3 --use_fast_math -std=c++17 \
           -arch=sm_$(ARCH) -ccbin $(HOST_CXX) \
           -Xcompiler -march=native \
           -Wno-deprecated-gpu-targets \
           -I$(GG)/src/ggml-cuda -I$(GG)/src -I$(GG)/include \
           --expt-relaxed-constexpr

# Stamps force a clean rebuild whenever V1K_GPUS, V1K_MODEL, ARCH, or the nvcc toolchain changes.
stamp = $(if $(and $(findstring x$(2)x,x$(file <$(1))x),$(findstring x$(file <$(1))x,x$(2)x)),,$(file >$(1),$(2)))
$(shell mkdir -p build)
$(call stamp,build/gpus,$(V1K_GPUS))
$(call stamp,build/model,$(V1K_MODEL))
$(call stamp,build/arch,$(ARCH))

NVCC_VERSION := $(shell "$(NVCC)" --version 2>/dev/null | tail -1)
NVCC_ID := $(NVCC) $(or $(NVCC_VERSION),none)
$(if $(NVCC_VERSION),,$(if $(wildcard $(NVCC)),$(warning nvcc at $(NVCC) gave no version: CUDA builds will fail),\
    $(warning no nvcc at $(NVCC) (CUDA=$(CUDA)): only CPU tests can build)))
$(call stamp,build/cuda,$(NVCC_ID))

STAMPS := build/gpus build/model build/arch build/cuda

build: bin/v1k-cuda bin/v1k-vision

clean:
	rm -rf build bin

test-bin: bin/batch_test bin/cache_test bin/sample_test bin/gguf_test \
          bin/topk_test bin/sfnx_input_test bin/batch_plan_test \
          bin/stage_test bin/pf_ring_plan_test bin/rope_test \
          bin/card_check_test bin/ple_test

# ---- Parallel CUDA object build ----
KPARTS   := 0 1 2 3 4 5 6 7 8
KERN_OBJ := $(foreach p,$(KPARTS),build/kernels_p$(p).o)
ENG_OBJ  := build/gguf.o build/model.o build/ple_io.o build/store.o \
            $(KERN_OBJ) build/moe_mma.o build/loop_adapter.o \
            build/engine.o build/engine_common.o build/peer_probe.o \
            build/prefill.o build/session.o build/batch.o
PIC      := -Xcompiler -fPIC

build/kernels_p%.o: src/kernels.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -DFNX_KPART=$* -MD -MF build/kernels_p$*.d -c -o $@ $<

build/%.o: src/%.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/$*.d -c -o $@ $<

build/%.o: src/%.cpp $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/$*.d -c -o $@ $<

build/tool_%.o: tools/%.cpp $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/tool_$*.d -c -o $@ $<

build/tool_%.o: tools/%.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/tool_$*.d -c -o $@ $<

-include $(wildcard build/*.d)

# ---- Main V1k binaries ----
GGML_LINK := -L$(LLAMA)/build/bin -L$(LOCAL_LIB) \
             -Xlinker -rpath -Xlinker $(LLAMA)/build/bin \
             -Xlinker -rpath -Xlinker $(LOCAL_LIB) \
             -lggml-base -lggml-cpu

bin/v1k-cuda: build/tool_v1k_cuda.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ $(GGML_LINK) -lcublas -lcuda -lpthread

bin/v1k-vision: vision/v1k_vision.cpp vision/*.h $(LLAMA)/build/bin/libmtmd.so build/arch | llama-check
	@mkdir -p bin
	$(HOST_CXX) -O2 -std=c++17 -I$(LLAMA)/include -I$(GG)/include -I$(LLAMA)/tools/mtmd \
	    -o $@ vision/v1k_vision.cpp \
	    -L$(LLAMA)/build/bin -L$(LOCAL_LIB) \
	    -Wl,-rpath,$(LLAMA)/build/bin -Wl,-rpath,$(LOCAL_LIB) \
	    -lmtmd -lllama -lggml -lggml-base -lggml-cpu -lpthread

# ---- CUPTI kernel tracer ----
CUPTI := $(CUDA)/extras/CUPTI
trace: tools/trace/libcupti_trace.so
tools/trace/libcupti_trace.so: tools/trace/cupti_trace.cpp
	$(HOST_CXX) -O2 -std=c++17 -shared -fPIC -I$(CUPTI)/include -I$(CUDA)/include -o $@ $< \
	    -L$(CUPTI)/lib64 -Wl,-rpath,$(CUPTI)/lib64 -lcupti -lpthread

# ---- CPU & CUDA test binaries ----
bin/gguf_test: tools/gguf_test.cpp src/gguf.cpp src/gguf.hpp src/rope_gguf.hpp
	@mkdir -p bin && $(HOST_CXX) -O2 -std=c++17 -DFNX_27B=0 -o $@ tools/gguf_test.cpp src/gguf.cpp
bin/ple_test: tools/ple_test.cpp tools/ref_tokens.hpp src/ple_io.cpp src/ple_io.hpp src/env.hpp src/gguf.cpp src/gguf.hpp
	@mkdir -p bin && $(HOST_CXX) -O2 -std=c++17 -Wall -pthread -DFNX_27B=0 -o $@ tools/ple_test.cpp src/ple_io.cpp src/gguf.cpp
bin/stage_test: tools/stage_test.cpp src/gguf.cpp src/gguf.hpp
	@mkdir -p bin && $(HOST_CXX) -O2 -std=c++17 -DFNX_27B=0 -o $@ tools/stage_test.cpp src/gguf.cpp -lpthread
bin/sfnx_input_test: tools/sfnx_input_test.cpp tools/sfnx_input.hpp
	@mkdir -p bin && $(HOST_CXX) -O2 -std=c++17 -Wall -pthread -o $@ tools/sfnx_input_test.cpp
bin/batch_plan_test: tools/batch_plan_test.cpp src/batch_plan.hpp
	@mkdir -p bin && $(HOST_CXX) -O2 -std=c++17 -Wall -DFNX_27B=0 -o $@ tools/batch_plan_test.cpp
bin/pf_ring_plan_test: tools/pf_ring_plan_test.cpp src/pf_ring_plan.hpp src/card_split.hpp src/model.hpp src/gguf.hpp build/gpus
	@mkdir -p bin && $(HOST_CXX) -O2 -std=c++17 -Wall -DFNX_NCARD=$(V1K_GPUS) -DFNX_27B=0 -o $@ tools/pf_ring_plan_test.cpp
bin/rope_test: tools/rope_test.cpp src/rope.hpp
	@mkdir -p bin && $(HOST_CXX) -O2 -std=c++17 -Wall -o $@ tools/rope_test.cpp
bin/card_check_test: tools/card_check_test.cpp src/card_check.hpp src/peer_probe.hpp src/model.hpp src/card_split.hpp src/gguf.hpp build/gpus
	@mkdir -p bin && $(HOST_CXX) -O2 -std=c++17 -Wall -DFNX_NCARD=$(V1K_GPUS) -DFNX_27B=0 -o $@ tools/card_check_test.cpp

bin/load_probe: build/tool_load_probe.o build/gguf.o build/model.o build/ple_io.o build/store.o
	@mkdir -p bin && $(NVCC) $(NVFLAGS) -o $@ $^ -lcuda
bin/kbench bin/moe_mma_bench bin/topk_test: bin/%: build/tool_%.o $(KERN_OBJ) build/moe_mma.o
	@mkdir -p bin && $(NVCC) $(NVFLAGS) -o $@ $^
bin/sample_test bin/cache_test bin/lanes_test bin/batch_test: bin/%: build/tool_%.o $(ENG_OBJ)
	@mkdir -p bin && $(NVCC) $(NVFLAGS) -o $@ $^ $(GGML_LINK) -lcublas -lcuda -lpthread

# ---- llama.cpp (ggml + mtmd vision encoder) ----
llama-check: $(LLAMA)/build/bin/libmtmd.so
	@lib=$(LLAMA)/build/bin/libggml-cuda.so; dump=$(CUDA)/bin/cuobjdump; \
	[ -x "$$dump" ] || { echo "llama-check: no cuobjdump at $$dump (CUDA=$(CUDA))" >&2; exit 1; }; \
	[ -f "$$lib" ] || { echo "llama-check: no $$lib (llama.cpp built without -DGGML_CUDA=ON)" >&2; exit 1; }; \
	elf=$$("$$dump" --list-elf "$$lib") || { echo "llama-check: cuobjdump failed on $$lib" >&2; exit 1; }; \
	got=$$(printf '%s\n' "$$elf" | sed -n 's/.*\.\(sm_[0-9a-z]*\)\.cubin$$/\1/p' | sort -u | tr '\n' ' '); \
	[ "$$got" = "sm_$(ARCH) " ] || { echo "llama-check: $$lib has kernels for '$$got', expected sm_$(ARCH). Reconfigure llama.cpp with -DCMAKE_CUDA_ARCHITECTURES=$(ARCH)" >&2; exit 1; }

$(LLAMA)/build/bin/libmtmd.so:
	@test -d $(LLAMA)/.git || { echo "Clone llama.cpp into $(LLAMA) first (or pass LLAMA=/path/to/llama.cpp)" >&2; exit 1; }
	cmake -S $(LLAMA) -B $(LLAMA)/build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$(ARCH) -DCMAKE_BUILD_TYPE=Release \
	    -DCMAKE_C_COMPILER=$(HOST_CC) -DCMAKE_CXX_COMPILER=$(HOST_CXX) -DCMAKE_CUDA_HOST_COMPILER=$(HOST_CXX) \
	    -DCMAKE_CUDA_COMPILER=$(NVCC)
	cmake --build $(LLAMA)/build --target mtmd llama
