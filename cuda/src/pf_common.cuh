// What both models' prompt paths (prefill.cu, s27_prefill.cu) share: their error checks, the zeroed owned allocation
// every buffer comes from, the dequantizations and grid helper, and the copy-engine ring (pf_ring_plan.hpp's steps: a
// card's addend packed to fp16, added to what came in, the gathered sum read back), each setting the window's error
// bit 2 past fp16's range. The ring round itself is pf_ring_run, which both files' ring shapes run.
#pragma once

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "env.hpp"
#include "kernels.hpp"
#include "owned.hpp"
#include "pf_ring_plan.hpp"

namespace fnx {

inline void ckc(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prefill: ") + what + ": " + cudaGetErrorString(e));
}
inline void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("prefill: cublas ") + what + ": " + std::to_string((int) s));
}
inline void cud(CUresult e, const char* what) {
    if (e != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(e, &s);
        throw std::runtime_error(std::string("prefill: ") + what + ": " + (s ? s : "?"));
    }
}

// the prompt path's allocations on the card being set up: reset per card as it is built; Flash-Next's later stages
// save and restore it around their own, and the 27B allocates nothing after prefill_alloc
inline size_t pf_card_bytes = 0;
// a buffer of n T's, zeroed and owned. A failure names the card, what is free there and what the prompt path already
// holds: which of the two this allocation died between is the whole question when the pool is sized from free VRAM
template <typename T> T* palloc(size_t n) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, n * sizeof(T));
    if (e != cudaSuccess) {
        cudaGetLastError();
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        int dev = -1;
        cudaGetDevice(&dev);
        throw std::runtime_error("prefill: cudaMalloc of " + std::to_string(n * sizeof(T) >> 20) + " MiB on card " + std::to_string(dev) +
                                 ": " + cudaGetErrorString(e) + " (" + std::to_string(fr >> 20) + " MiB free; the prompt path holds " +
                                 std::to_string(pf_card_bytes >> 20) + " MiB there already)");
    }
    pf_card_bytes += n * sizeof(T);
    ckc(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
    own_dev(p);
    return (T*) p;
}

// a grid of at most 4096 blocks over n values, 256 threads each
inline unsigned grid_for(size_t n) { return (unsigned) std::min<size_t>(4096, (n + 255) / 256); }

// the split Q8_0 layout (int8 rows, f16 scale per 32) to f16, d * q as ggml's dequantization to f16 rounds it
static __global__ void k_q8s_f16(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, size_t n, __half* __restrict__ out) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        out[e] = __float2half(__half2float(__ushort_as_half(d[e / 32])) * (float) q[e]);
}
static __device__ __forceinline__ __half pf_f16_clamp(float x) { return __float2half(fminf(fmaxf(x, -65504.0f), 65504.0f)); }
static __global__ void k_f32_f16(const float* __restrict__ x, size_t n, __half* __restrict__ y) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) y[e] = pf_f16_clamp(x[e]);
}

constexpr int PF_RING_STEPS = pf_ring_steps(NCARD);   // flags a set holds

static __device__ __forceinline__ __half2 pfr_bf16_pack(float2 v) {
    unsigned ux = __float_as_uint(v.x), uy = __float_as_uint(v.y);
    ux += 0x7fffu + ((ux >> 16) & 1u);
    uy += 0x7fffu + ((uy >> 16) & 1u);
    const unsigned lo = (ux >> 16) | (uy & 0xffff0000u);
    return *reinterpret_cast<const __half2*>(&lo);
}
static __device__ __forceinline__ float2 pfr_bf16_unpack(__half2 h) {
    const unsigned w = *reinterpret_cast<const unsigned*>(&h);
    return make_float2(__uint_as_float((w & 0xffffu) << 16), __uint_as_float(w & 0xffff0000u));
}
// out = bf16(x) over n values (n even)
static __global__ void k_pfr_pack(const float2* __restrict__ x, int n2, __half2* __restrict__ out, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 v = x[e];
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) {
            if (!(isfinite(v.x) && isfinite(v.y))) atomicOr(err, 2u);
            else { atomicMax(err + 1, __float_as_uint(fmaxf(fabsf(v.x), fabsf(v.y)))); atomicOr(err, 128u); }
        }
        out[e] = pfr_bf16_pack(v);
    }
}
// out = bf16(in + x) over n values (n even)
static __global__ void k_pfr_add(const __half2* __restrict__ in, const float2* __restrict__ x, int n2, __half2* __restrict__ out,
                                 unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 a = pfr_bf16_unpack(in[e]), b = x[e];
        const float2 v = make_float2(a.x + b.x, a.y + b.y);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) {
            if (!(isfinite(v.x) && isfinite(v.y))) atomicOr(err, 2u);
            else { atomicMax(err + 1, __float_as_uint(fmaxf(fabsf(v.x), fabsf(v.y)))); atomicOr(err, 128u); }
        }
        out[e] = pfr_bf16_pack(v);
    }
}
static __global__ void k_pfr_out(const __half2* __restrict__ ag, float2* __restrict__ x, int n2) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) x[e] = pfr_bf16_unpack(ag[e]);
}

// ---- V1k Frontier 5: Q8_32 (1.0625 B/elem) PCIe Prefill Ring (1.88x less PCIe traffic!)
// SoA per row: N int8 quants (4096 B, 128B aligned) + (N/32) f16 scales (256 B) = 4352 B/row (vs 8192 B/row BF16)
constexpr size_t PFR_Q8_ROW_BYTES = (size_t) N + (size_t) (N / 32) * sizeof(__half);

static __device__ __forceinline__ float pfr_wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

static __global__ void k_pfr_q8_pack(const float* __restrict__ x, int nrows, char* __restrict__ out, unsigned* err) {
    const int nblk = nrows * (N / 32);
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    for (int b = warp_id; b < nblk; b += nwarps) {
        const int row = b / (N / 32), col_blk = b % (N / 32);
        const float v = x[(size_t) row * N + col_blk * 32 + lane];
        if (!isfinite(v)) atomicOr(err, 2u);
        const float amax = pfr_wmax(fabsf(v));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
        char* rptr = out + (size_t) row * PFR_Q8_ROW_BYTES;
        reinterpret_cast<int8_t*>(rptr)[col_blk * 32 + lane] = (int8_t) __float2int_rn(v * inv);
        if (lane == 0) reinterpret_cast<__half*>(rptr + N)[col_blk] = __float2half(fminf(d, 65504.0f));
    }
}

static __global__ void k_pfr_q8_add(const char* __restrict__ in, const float* __restrict__ x, int nrows, char* __restrict__ out, unsigned* err) {
    const int nblk = nrows * (N / 32);
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    for (int b = warp_id; b < nblk; b += nwarps) {
        const int row = b / (N / 32), col_blk = b % (N / 32);
        const char* iptr = in + (size_t) row * PFR_Q8_ROW_BYTES;
        const float di = __half2float(reinterpret_cast<const __half*>(iptr + N)[col_blk]);
        const float a = di * (float) reinterpret_cast<const int8_t*>(iptr)[col_blk * 32 + lane];
        const float v = a + x[(size_t) row * N + col_blk * 32 + lane];
        if (!isfinite(v)) atomicOr(err, 2u);
        const float amax = pfr_wmax(fabsf(v));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
        char* optr = out + (size_t) row * PFR_Q8_ROW_BYTES;
        reinterpret_cast<int8_t*>(optr)[col_blk * 32 + lane] = (int8_t) __float2int_rn(v * inv);
        if (lane == 0) reinterpret_cast<__half*>(optr + N)[col_blk] = __float2half(fminf(d, 65504.0f));
    }
}

static __global__ void k_pfr_q8_out(const char* __restrict__ ag, float* __restrict__ x, int nrows) {
    const int nblk = nrows * (N / 32);
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    for (int b = warp_id; b < nblk; b += nwarps) {
        const int row = b / (N / 32), col_blk = b % (N / 32);
        const char* aptr = ag + (size_t) row * PFR_Q8_ROW_BYTES;
        const float d = __half2float(reinterpret_cast<const __half*>(aptr + N)[col_blk]);
        x[(size_t) row * N + col_blk * 32 + lane] = d * (float) reinterpret_cast<const int8_t*>(aptr)[col_blk * 32 + lane];
    }
}

// one direction's sum of x (C rows of N) over the cards, on stream s; this card is at position g of the direction's
// ring (its next card: g + 1 there), by the steps of r.plan (pf_ring_plan.hpp, which describes the algorithm). Each
// copy into the next card is followed by a flag there; the step after waits on this card's flag (stream memory
// operations: no SM time, no host). Both files' ring shapes run it: Flash-Next's PfRing and the 27B's Pf, which holds
// the same buffers and takes its sequence number and copy-engine stream from itself rather than from the caller.
template <typename Ring>
inline void pf_ring_run(const Ring& r, int dev, int g, float* x, int C, unsigned seq, unsigned* err, cudaStream_t s) {
    if (r.plan.empty() || r.plan.front().part != g) throw std::runtime_error("prefill: the ring's plan is not card " + std::to_string(g) + "'s");
    static const bool use_q8 = env_int("FNX_PF_RING_Q8", 1) != 0;
    const int set = (int) (seq & 1u);
    auto r0 = [&](int k) { return k * C / NCARD; };
    auto rows = [&](int k) { return r0(k + 1) - r0(k); };
    CUstream cs = (CUstream) s;
    auto signal = [&](int step) {
        cud(cuStreamWriteValue32(cs, (CUdeviceptr) (r.nflags + set * PF_RING_STEPS + step), seq, 0), "ring flag");
    };
    auto wait = [&](int step) {
        cud(cuStreamWaitValue32(cs, (CUdeviceptr) (r.flags + set * PF_RING_STEPS + step), seq, CU_STREAM_WAIT_VALUE_GEQ), "ring wait");
    };
    if (use_q8) {
        auto q8_grid = [](int nr) { return (unsigned) std::min<size_t>(4096, ((size_t) nr * (N / 32) + 7) / 8); };
        auto copy_q8 = [&](char* dst, const char* src, int nrows) {
            if (nrows > 0) ckc(cudaMemcpyPeerAsync(dst, r.next_dev, src, dev, (size_t) nrows * PFR_Q8_ROW_BYTES, s), "ring copy q8");
        };
        for (const PfRingOp& o : r.plan) {
            switch (o.k) {
                case PfRingOp::PACK:
                    if (rows(o.part) > 0)
                        k_pfr_q8_pack<<<q8_grid(rows(o.part)), 256, 0, s>>>(x + (size_t) r0(o.part) * N, rows(o.part), (char*) r.send, err);
                    break;
                case PfRingOp::ADD:
                    if (rows(o.part) > 0)
                        k_pfr_q8_add<<<q8_grid(rows(o.part)), 256, 0, s>>>((const char*) r.in[o.hop][set], x + (size_t) r0(o.part) * N, rows(o.part),
                                                                           o.fin ? (char*) r.ag[set] + (size_t) r0(o.part) * PFR_Q8_ROW_BYTES : (char*) r.send, err);
                    break;
                case PfRingOp::SEND: copy_q8((char*) r.nin[o.hop][set], (const char*) r.send, rows(o.part)); break;
                case PfRingOp::PASS: copy_q8((char*) r.nag[set] + (size_t) r0(o.part) * PFR_Q8_ROW_BYTES, (const char*) r.ag[set] + (size_t) r0(o.part) * PFR_Q8_ROW_BYTES, rows(o.part)); break;
                case PfRingOp::SIGNAL: signal(o.step); break;
                case PfRingOp::WAIT: wait(o.step); break;
                case PfRingOp::OUT:
                    if (C > 0) k_pfr_q8_out<<<q8_grid(C), 256, 0, s>>>((const char*) r.ag[set], x, C);
                    break;
                default: throw std::runtime_error("prefill: a ring step of unknown kind " + std::to_string((int) o.k));
            }
        }
        return;
    }
    auto copy = [&](__half* dst, const __half* src, int nrows) {
        ckc(cudaMemcpyPeerAsync(dst, r.next_dev, src, dev, (size_t) nrows * N * sizeof(__half), s), "ring copy");
    };
    auto add = [&](const __half* in, int part, __half* out) {
        if (rows(part) == 0) return;
        k_pfr_add<<<grid_for((size_t) rows(part) * N / 2), 256, 0, s>>>((const __half2*) in, (const float2*) (x + (size_t) r0(part) * N),
                                                                       rows(part) * N / 2, (__half2*) out, err);
    };
    for (const PfRingOp& o : r.plan) {
        switch (o.k) {
            case PfRingOp::PACK:
                if (rows(o.part) > 0)
                    k_pfr_pack<<<grid_for((size_t) rows(o.part) * N / 2), 256, 0, s>>>((const float2*) (x + (size_t) r0(o.part) * N),
                                                                                       rows(o.part) * N / 2, (__half2*) r.send, err);
                break;
            case PfRingOp::ADD: add(r.in[o.hop][set], o.part, o.fin ? r.ag[set] + (size_t) r0(o.part) * N : r.send); break;
            case PfRingOp::SEND: copy(r.nin[o.hop][set], r.send, rows(o.part)); break;
            case PfRingOp::PASS: copy(r.nag[set] + (size_t) r0(o.part) * N, r.ag[set] + (size_t) r0(o.part) * N, rows(o.part)); break;
            case PfRingOp::SIGNAL: signal(o.step); break;
            case PfRingOp::WAIT: wait(o.step); break;
            case PfRingOp::OUT:
                k_pfr_out<<<grid_for((size_t) C * N / 2), 256, 0, s>>>((const __half2*) r.ag[set], (float2*) x, C * N / 2);
                break;
            default: throw std::runtime_error("prefill: a ring step of unknown kind " + std::to_string((int) o.k));
        }
    }
}

}  // namespace fnx
