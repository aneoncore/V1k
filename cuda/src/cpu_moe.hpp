// V1k Frontier 5: Hybrid AVX-512 / AVX-2 CPU+GPU MoE Expert Engine
// Runs RAM-resident experts directly from host DDR4 in parallel with GPU-resident experts,
// using weight-stationary L1-blocked SIMD dot products (via libggml-cpu type traits).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "env.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include "model.hpp"

namespace fnx {

class CpuMoePool {
public:
    CpuMoePool() {
        ggml_cpu_init();
        const int hw = std::max(1, (int) std::thread::hardware_concurrency());
        const int def_th = std::min(16, hw);
        n_threads_ = (int) std::max<long long>(1, std::min<long long>(64, env_int("FNX_CPU_THREADS", def_th)));
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    }

    ~CpuMoePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    int num_threads() const { return n_threads_; }

    // Execute all experts where is_gpu[e] == 0 for P = C * TOPK routed pairs.
    // Writes outputs into h_cpu_part[0..n_cpu-1][N] and original pair indices into h_cpu_idx[0..n_cpu-1].
    // Returns n_cpu.
    int run_layer(const float* h_mixed, const int* h_topi, const uint8_t* is_gpu,
                  const char* const* host_gu, const char* const* host_dn,
                  int gu_type, size_t gu_row_bytes, int dn_type, size_t dn_row_bytes,
                  int C, int ffs, float* h_cpu_part, int* h_cpu_idx) {
        const int P = C * TOPK;
        if (P <= 0) return 0;

        const ggml_type_traits_cpu* tc_gu = ggml_get_type_traits_cpu((ggml_type) gu_type);
        const ggml_type_traits_cpu* tc_dn = ggml_get_type_traits_cpu((ggml_type) dn_type);
        if (!tc_gu || !tc_gu->vec_dot || !tc_dn || !tc_dn->vec_dot)
            throw std::runtime_error("cpu_moe: unsupported ggml quant type");

        const ggml_type gu_in_type = tc_gu->vec_dot_type;
        const ggml_type dn_in_type = tc_dn->vec_dot_type;
        const ggml_type_traits_cpu* tc_gu_in = ggml_get_type_traits_cpu(gu_in_type);
        const ggml_type_traits_cpu* tc_dn_in = ggml_get_type_traits_cpu(dn_in_type);
        const size_t gu_in_rb = ggml_row_size(gu_in_type, N);
        const size_t dn_in_rb = ggml_row_size(dn_in_type, ffs);

        // 1. Group CPU pairs by expert
        tok_map_.assign((size_t) C, -1);
        unique_toks_.clear();
        exp_cnt_.assign(NEXP, 0);
        int n_cpu = 0;
        for (int p = 0; p < P; ++p) {
            const int e = h_topi[p];
            if (is_gpu[e]) continue;
            ++exp_cnt_[(size_t) e];
            const int t = p / TOPK;
            if (tok_map_[(size_t) t] < 0) {
                tok_map_[(size_t) t] = (int) unique_toks_.size();
                unique_toks_.push_back(t);
            }
            ++n_cpu;
        }
        if (n_cpu == 0) return 0;

        active_exps_.clear();
        exp_off_.assign(NEXP + 1, 0);
        int cur = 0;
        for (int e = 0; e < NEXP; ++e) {
            exp_off_[(size_t) e] = cur;
            if (exp_cnt_[(size_t) e] > 0) {
                active_exps_.push_back(e);
                cur += exp_cnt_[(size_t) e];
            }
        }
        exp_off_[NEXP] = cur;

        pair_tok_.resize((size_t) n_cpu);
        exp_pos_.assign(exp_off_.begin(), exp_off_.begin() + NEXP);
        for (int p = 0; p < P; ++p) {
            const int e = h_topi[p];
            if (is_gpu[e]) continue;
            const int slot = exp_pos_[(size_t) e]++;
            h_cpu_idx[slot] = p;
            pair_tok_[(size_t) slot] = tok_map_[(size_t) (p / TOPK)];
        }

        // 2. Quantize unique input tokens in parallel
        const int nu = (int) unique_toks_.size();
        if (q_in_.size() < (size_t) nu * gu_in_rb) q_in_.resize((size_t) nu * gu_in_rb);
        if (q_h_.size() < (size_t) n_cpu * dn_in_rb) q_h_.resize((size_t) n_cpu * dn_in_rb);

        run_parallel(nu, [&](int u) {
            const int t = unique_toks_[(size_t) u];
            const float* src = h_mixed + (size_t) t * N;
            uint8_t* dst = q_in_.data() + (size_t) u * gu_in_rb;
            if (gu_in_type == GGML_TYPE_F32) std::memcpy(dst, src, (size_t) N * sizeof(float));
            else tc_gu_in->from_float(src, dst, N);
        });

        // 3. Phase A: Gate + Up + SwiGLU + Quantize h (weight-stationary per expert)
        const int n_act = (int) active_exps_.size();
        run_parallel(n_act, [&](int ai) {
            const int e = active_exps_[(size_t) ai];
            const int s0 = exp_off_[(size_t) e];
            const int m = exp_cnt_[(size_t) e];
            const char* w_gu = host_gu[e];
            const char* w_up = w_gu + (size_t) ffs * gu_row_bytes;

            thread_local std::vector<float> gate_buf, up_buf, h_row;
            if ((int) gate_buf.size() < m * ffs) gate_buf.resize((size_t) m * ffs);
            if ((int) up_buf.size() < m * ffs) up_buf.resize((size_t) m * ffs);
            if ((int) h_row.size() < ffs) h_row.resize((size_t) ffs);

            // Weight-stationary gate: read each weight row once into L1, dot all m tokens
            for (int r = 0; r < ffs; ++r) {
                const char* wrow = w_gu + (size_t) r * gu_row_bytes;
                for (int k = 0; k < m; ++k) {
                    const uint8_t* xrow = q_in_.data() + (size_t) pair_tok_[(size_t) (s0 + k)] * gu_in_rb;
                    float v = 0.0f;
                    tc_gu->vec_dot(N, &v, 0, wrow, 0, xrow, 0, 1);
                    gate_buf[(size_t) k * ffs + r] = v;
                }
            }
            // Weight-stationary up
            for (int r = 0; r < ffs; ++r) {
                const char* wrow = w_up + (size_t) r * gu_row_bytes;
                for (int k = 0; k < m; ++k) {
                    const uint8_t* xrow = q_in_.data() + (size_t) pair_tok_[(size_t) (s0 + k)] * gu_in_rb;
                    float v = 0.0f;
                    tc_gu->vec_dot(N, &v, 0, wrow, 0, xrow, 0, 1);
                    up_buf[(size_t) k * ffs + r] = v;
                }
            }
            // SwiGLU + quantize for down projection
            for (int k = 0; k < m; ++k) {
                const float* g = gate_buf.data() + (size_t) k * ffs;
                const float* u = up_buf.data() + (size_t) k * ffs;
                for (int r = 0; r < ffs; ++r) {
                    const float gv = g[r];
                    h_row[(size_t) r] = (gv / (1.0f + std::exp(-gv))) * u[r];
                }
                uint8_t* hdst = q_h_.data() + (size_t) (s0 + k) * dn_in_rb;
                if (dn_in_type == GGML_TYPE_F32) std::memcpy(hdst, h_row.data(), (size_t) ffs * sizeof(float));
                else tc_dn_in->from_float(h_row.data(), hdst, ffs);
            }
        });

        // 4. Phase B: Down projection (slice N=4096 rows when few active experts so decode saturates all threads!)
        const int slices = (n_act < n_threads_) ? 4 : 1;
        const int rows_per_slice = (N + slices - 1) / slices;
        run_parallel(n_act * slices, [&](int task) {
            const int ai = task / slices;
            const int sl = task % slices;
            const int e = active_exps_[(size_t) ai];
            const int s0 = exp_off_[(size_t) e];
            const int m = exp_cnt_[(size_t) e];
            const int r0 = sl * rows_per_slice;
            const int r1 = std::min(N, r0 + rows_per_slice);
            const char* w_dn = host_dn[e];

            for (int r = r0; r < r1; ++r) {
                const char* wrow = w_dn + (size_t) r * dn_row_bytes;
                for (int k = 0; k < m; ++k) {
                    const uint8_t* hrow = q_h_.data() + (size_t) (s0 + k) * dn_in_rb;
                    float v = 0.0f;
                    tc_dn->vec_dot(ffs, &v, 0, wrow, 0, hrow, 0, 1);
                    h_cpu_part[(size_t) (s0 + k) * N + r] = v;
                }
            }
        });

        return n_cpu;
    }

private:
    void run_parallel(int n_items, const std::function<void(int)>& fn) {
        if (n_items <= 0) return;
        if (n_threads_ <= 1 || n_items == 1) {
            for (int i = 0; i < n_items; ++i) fn(i);
            return;
        }
        fn_ = &fn;
        n_items_ = n_items;
        next_item_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
        }
        cv_.notify_all();

        // Caller thread participates as worker 0
        for (;;) {
            const int idx = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_items) break;
            fn(idx);
        }
        // Wait for all worker threads to finish
        const int need = n_threads_ - 1;
        while (done_workers_.load(std::memory_order_acquire) < need) {
            std::this_thread::yield();
        }
    }

    void worker_loop(int /*tid*/) {
        uint64_t my_gen = 0;
        for (;;) {
            // Brief spin for sub-ms decode latency before sleeping on cv
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                for (int spin = 0; spin < 2000; ++spin) {
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen) break;
                    #if defined(__x86_64__)
                    __builtin_ia32_pause();
                    #endif
                }
            }
            if (g == my_gen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_.load(std::memory_order_relaxed) != my_gen; });
                g = gen_.load(std::memory_order_acquire);
            }
            my_gen = g;
            if (stop_) return;
            const auto& fn = *fn_;
            const int n = n_items_;
            for (;;) {
                const int idx = next_item_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                fn(idx);
            }
            done_workers_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    bool stop_ = false;
    const std::function<void(int)>* fn_ = nullptr;
    int n_items_ = 0;
    std::atomic<int> next_item_{0};
    std::atomic<int> done_workers_{0};

    // Reusable scratch buffers
    std::vector<int> tok_map_, unique_toks_, exp_cnt_, active_exps_, exp_off_, exp_pos_, pair_tok_;
    std::vector<uint8_t> q_in_, q_h_;
};

inline CpuMoePool& cpu_moe_pool() {
    static CpuMoePool pool;
    return pool;
}

}  // namespace fnx
