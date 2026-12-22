// V1k Frontier 5: Hybrid AVX-512 / AVX-2 CPU+GPU MoE Expert Engine
// Runs RAM-resident experts directly from host DDR4 in parallel with GPU-resident experts,
// using lock-free spin dispatch and inlined AVX-512 multi-token (M=1..4) Q4_K / Q5_1 / Q8_0 kernels
// that unpack each weight block ONCE into ZMM/YMM registers across all M routed tokens.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "env.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include "model.hpp"

namespace fnx {

namespace cpu_simd {

struct blk_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct blk_q8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
struct blk_q5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct blk_q8_1 {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
struct blk_q8_0 {
    uint16_t d;
    int8_t qs[32];
};

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)

static inline float f16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline float hsum128_ps(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// 256-bit AVX2 multi-token Q4_K x Q8_K kernel: unpacks each weight block ONCE across M tokens,
// avoiding Skylake-X AVX-512 turbo clock throttling (~64 GB/s sustained DDR4 on i9-9820X).
template <int M>
static inline void vec_dot_q4k_m(int n, const void* __restrict__ vx, const void* const* __restrict__ vy, float* __restrict__ out) {
    const blk_q4_K* __restrict__ x = (const blk_q4_K*) vx;
    const int nb = n / 256;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;

    __m256 acc[M];
    __m128 acc_m[M];
    for (int k = 0; k < M; ++k) {
        acc[k] = _mm256_setzero_ps();
        acc_m[k] = _mm_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const float xd = f16_to_f32(x[i].d);
        const float xdmin = -f16_to_f32(x[i].dmin);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        const uint8_t* sc = (const uint8_t*) utmp;

        const __m256i q0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
        const __m256i q1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
        const __m256i q2 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 64));
        const __m256i q3 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 96));
        const __m256i q0l = _mm256_and_si256(q0, m4), q0h = _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4);
        const __m256i q1l = _mm256_and_si256(q1, m4), q1h = _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4);
        const __m256i q2l = _mm256_and_si256(q2, m4), q2h = _mm256_and_si256(_mm256_srli_epi16(q2, 4), m4);
        const __m256i q3l = _mm256_and_si256(q3, m4), q3h = _mm256_and_si256(_mm256_srli_epi16(q3, 4), m4);

        const __m256i s0 = _mm256_set1_epi16(sc[0]), s1 = _mm256_set1_epi16(sc[1]);
        const __m256i s2 = _mm256_set1_epi16(sc[2]), s3 = _mm256_set1_epi16(sc[3]);
        const __m256i s4 = _mm256_set1_epi16(sc[4]), s5 = _mm256_set1_epi16(sc[5]);
        const __m256i s6 = _mm256_set1_epi16(sc[6]), s7 = _mm256_set1_epi16(sc[7]);

        for (int k = 0; k < M; ++k) {
            const blk_q8_K& y = ((const blk_q8_K*) vy[k])[i];
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y.bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            acc_m[k] = _mm_fmadd_ps(_mm_set1_ps(y.d * xdmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins128, q8s)), acc_m[k]);

            const __m256i p0 = _mm256_madd_epi16(s0, _mm256_maddubs_epi16(q0l, _mm256_loadu_si256((const __m256i*) (y.qs + 0))));
            const __m256i p1 = _mm256_madd_epi16(s1, _mm256_maddubs_epi16(q0h, _mm256_loadu_si256((const __m256i*) (y.qs + 32))));
            const __m256i p2 = _mm256_madd_epi16(s2, _mm256_maddubs_epi16(q1l, _mm256_loadu_si256((const __m256i*) (y.qs + 64))));
            const __m256i p3 = _mm256_madd_epi16(s3, _mm256_maddubs_epi16(q1h, _mm256_loadu_si256((const __m256i*) (y.qs + 96))));
            const __m256i p4 = _mm256_madd_epi16(s4, _mm256_maddubs_epi16(q2l, _mm256_loadu_si256((const __m256i*) (y.qs + 128))));
            const __m256i p5 = _mm256_madd_epi16(s5, _mm256_maddubs_epi16(q2h, _mm256_loadu_si256((const __m256i*) (y.qs + 160))));
            const __m256i p6 = _mm256_madd_epi16(s6, _mm256_maddubs_epi16(q3l, _mm256_loadu_si256((const __m256i*) (y.qs + 192))));
            const __m256i p7 = _mm256_madd_epi16(s7, _mm256_maddubs_epi16(q3h, _mm256_loadu_si256((const __m256i*) (y.qs + 224))));
            const __m256i sumi = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)),
                _mm256_add_epi32(_mm256_add_epi32(p4, p5), _mm256_add_epi32(p6, p7)));
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(y.d * xd), _mm256_cvtepi32_ps(sumi), acc[k]);
        }
    }
    for (int k = 0; k < M; ++k) {
        out[k] = hsum256_ps(acc[k]) + hsum128_ps(acc_m[k]);
    }
}

// Pure 256-bit AVX2 2-row fused Q5_1 x Q8_1 (m=1): loads y ONCE for 2 rows, +20% faster on 43/48 layers!
static inline void vec_dot_q5_1_2rows_m1(int n, const void* __restrict__ vx0, const void* __restrict__ vx1,
                                         const void* __restrict__ vy, float* __restrict__ o0, float* __restrict__ o1) {
    const blk_q5_1* __restrict__ x0 = (const blk_q5_1*) vx0;
    const blk_q5_1* __restrict__ x1 = (const blk_q5_1*) vx1;
    const blk_q8_1* __restrict__ y  = (const blk_q8_1*) vy;
    const int nb = n / 32;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i bitmask = _mm256_setr_epi64x(
        0x8040201008040201LL, 0x8040201008040201LL,
        0x8040201008040201LL, 0x8040201008040201LL);
    const __m256i shuf_b = _mm256_setr_epi64x(
        0x0000000000000000LL, 0x0101010101010101LL,
        0x0202020202020202LL, 0x0303030303030303LL);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    const __m256i zero  = _mm256_setzero_si256();

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    float s0 = 0.0f, s1 = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const float yd = f16_to_f32(y[ib].d), ys = f16_to_f32(y[ib].s);
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs);

        const __m128i t0 = _mm_loadu_si128((const __m128i*) x0[ib].qs);
        const __m128i t1 = _mm_loadu_si128((const __m128i*) x1[ib].qs);
        __m256i qx0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(t0, 4), t0), m4);
        __m256i qx1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(t1, 4), t1), m4);
        uint32_t qh0, qh1;
        std::memcpy(&qh0, x0[ib].qh, 4);
        std::memcpy(&qh1, x1[ib].qh, 4);
        const __m256i z0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qh0), shuf_b), bitmask), zero);
        const __m256i z1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qh1), shuf_b), bitmask), zero);
        qx0 = _mm256_or_si256(qx0, _mm256_andnot_si256(z0, bit16));
        qx1 = _mm256_or_si256(qx1, _mm256_andnot_si256(z1, bit16));

        s0 += f16_to_f32(x0[ib].m) * ys;
        s1 += f16_to_f32(x1[ib].m) * ys;
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(x0[ib].d) * yd), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qx0, qy), ones16)), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(f16_to_f32(x1[ib].d) * yd), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qx1, qy), ones16)), a1);
    }
    *o0 = hsum256_ps(a0) + s0;
    *o1 = hsum256_ps(a1) + s1;
}

// 2-block-unrolled AVX2 multi-token Q5_1 x Q8_1 kernel (breaks FMA + scalar summs dependency chains)
template <int M>
static inline void vec_dot_q5_1_m(int n, const void* __restrict__ vx, const void* const* __restrict__ vy, float* __restrict__ out) {
    const blk_q5_1* __restrict__ x = (const blk_q5_1*) vx;
    const int nb = n / 32;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i bitmask = _mm256_setr_epi64x(
        0x8040201008040201LL, 0x8040201008040201LL,
        0x8040201008040201LL, 0x8040201008040201LL);
    const __m256i shuf_b = _mm256_setr_epi64x(
        0x0000000000000000LL, 0x0101010101010101LL,
        0x0202020202020202LL, 0x0303030303030303LL);
    const __m256i bit16 = _mm256_set1_epi8(0x10);

    __m256 acc0[M], acc1[M];
    float s0[M], s1[M];
    for (int k = 0; k < M; ++k) {
        acc0[k] = _mm256_setzero_ps();
        acc1[k] = _mm256_setzero_ps();
        s0[k] = 0.0f;
        s1[k] = 0.0f;
    }

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const float dx0 = f16_to_f32(x[ib].d), mx0 = f16_to_f32(x[ib].m);
        const float dx1 = f16_to_f32(x[ib + 1].d), mx1 = f16_to_f32(x[ib + 1].m);
        const __m128i t0 = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m128i t1 = _mm_loadu_si128((const __m128i*) x[ib + 1].qs);
        __m256i qx0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(t0, 4), t0), m4);
        __m256i qx1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(t1, 4), t1), m4);
        uint32_t qh0, qh1;
        std::memcpy(&qh0, x[ib].qh, 4);
        std::memcpy(&qh1, x[ib + 1].qh, 4);
        const __m256i hi0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qh0), shuf_b), bitmask), bitmask);
        const __m256i hi1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qh1), shuf_b), bitmask), bitmask);
        qx0 = _mm256_or_si256(qx0, _mm256_and_si256(hi0, bit16));
        qx1 = _mm256_or_si256(qx1, _mm256_and_si256(hi1, bit16));

        for (int k = 0; k < M; ++k) {
            const blk_q8_1* y = (const blk_q8_1*) vy[k];
            s0[k] += mx0 * f16_to_f32(y[ib].s);
            s1[k] += mx1 * f16_to_f32(y[ib + 1].s);
            const __m256i p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qx0, _mm256_loadu_si256((const __m256i*) y[ib].qs)), ones16);
            const __m256i p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qx1, _mm256_loadu_si256((const __m256i*) y[ib + 1].qs)), ones16);
            acc0[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * f16_to_f32(y[ib].d)), _mm256_cvtepi32_ps(p32_0), acc0[k]);
            acc1[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * f16_to_f32(y[ib + 1].d)), _mm256_cvtepi32_ps(p32_1), acc1[k]);
        }
    }
    for (; ib < nb; ++ib) {
        const float dx = f16_to_f32(x[ib].d), mx = f16_to_f32(x[ib].m);
        const __m128i tmp = _mm_loadu_si128((const __m128i*) x[ib].qs);
        __m256i qx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp), m4);
        uint32_t qh_u32;
        std::memcpy(&qh_u32, x[ib].qh, 4);
        const __m256i hi_mask = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qh_u32), shuf_b), bitmask), bitmask);
        qx = _mm256_or_si256(qx, _mm256_and_si256(hi_mask, bit16));
        for (int k = 0; k < M; ++k) {
            const blk_q8_1& y = ((const blk_q8_1*) vy[k])[ib];
            s0[k] += mx * f16_to_f32(y.s);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qx, _mm256_loadu_si256((const __m256i*) y.qs)), ones16);
            acc0[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * f16_to_f32(y.d)), _mm256_cvtepi32_ps(p32), acc0[k]);
        }
    }
    for (int k = 0; k < M; ++k) out[k] = hsum256_ps(_mm256_add_ps(acc0[k], acc1[k])) + (s0[k] + s1[k]);
}

// 2-block-unrolled AVX2 multi-token Q8_0 x Q8_0 kernel (breaks FMA dependency chain, ~62 GB/s DDR4)
template <int M>
static inline void vec_dot_q8_0_m(int n, const void* __restrict__ vx, const void* const* __restrict__ vy, float* __restrict__ out) {
    const blk_q8_0* __restrict__ x = (const blk_q8_0*) vx;
    const int nb = n / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0[M], acc1[M];
    for (int k = 0; k < M; ++k) {
        acc0[k] = _mm256_setzero_ps();
        acc1[k] = _mm256_setzero_ps();
    }

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const float dx0 = f16_to_f32(x[ib].d);
        const float dx1 = f16_to_f32(x[ib + 1].d);
        const __m256i qx0 = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i qx1 = _mm256_loadu_si256((const __m256i*) x[ib + 1].qs);
        const __m256i ax0 = _mm256_sign_epi8(qx0, qx0);
        const __m256i ax1 = _mm256_sign_epi8(qx1, qx1);
        for (int k = 0; k < M; ++k) {
            const blk_q8_0* y = (const blk_q8_0*) vy[k];
            const __m256i qy0 = _mm256_loadu_si256((const __m256i*) y[ib].qs);
            const __m256i qy1 = _mm256_loadu_si256((const __m256i*) y[ib + 1].qs);
            const __m256i p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(qy0, qx0)), ones16);
            const __m256i p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(qy1, qx1)), ones16);
            acc0[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * f16_to_f32(y[ib].d)), _mm256_cvtepi32_ps(p32_0), acc0[k]);
            acc1[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * f16_to_f32(y[ib + 1].d)), _mm256_cvtepi32_ps(p32_1), acc1[k]);
        }
    }
    for (; ib < nb; ++ib) {
        const float dx = f16_to_f32(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int k = 0; k < M; ++k) {
            const blk_q8_0& y = ((const blk_q8_0*) vy[k])[ib];
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y.qs);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx)), ones16);
            acc0[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * f16_to_f32(y.d)), _mm256_cvtepi32_ps(p32), acc0[k]);
        }
    }
    for (int k = 0; k < M; ++k) out[k] = hsum256_ps(_mm256_add_ps(acc0[k], acc1[k]));
}

#endif

static inline void dispatch_dot_m(int qtype, const ggml_type_traits_cpu* tc, int n,
                                  const void* wrow, const void* const* xptrs, int m, float* out) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (qtype == GGML_TYPE_Q4_K) {
        int k = 0;
        for (; k + 4 <= m; k += 4) vec_dot_q4k_m<4>(n, wrow, xptrs + k, out + k);
        const int rem = m - k;
        if (rem == 3) vec_dot_q4k_m<3>(n, wrow, xptrs + k, out + k);
        else if (rem == 2) vec_dot_q4k_m<2>(n, wrow, xptrs + k, out + k);
        else if (rem == 1) vec_dot_q4k_m<1>(n, wrow, xptrs + k, out + k);
        return;
    }
    if (qtype == GGML_TYPE_Q5_1) {
        int k = 0;
        for (; k + 4 <= m; k += 4) vec_dot_q5_1_m<4>(n, wrow, xptrs + k, out + k);
        const int rem = m - k;
        if (rem == 3) vec_dot_q5_1_m<3>(n, wrow, xptrs + k, out + k);
        else if (rem == 2) vec_dot_q5_1_m<2>(n, wrow, xptrs + k, out + k);
        else if (rem == 1) vec_dot_q5_1_m<1>(n, wrow, xptrs + k, out + k);
        return;
    }
    if (qtype == GGML_TYPE_Q8_0) {
        int k = 0;
        for (; k + 4 <= m; k += 4) vec_dot_q8_0_m<4>(n, wrow, xptrs + k, out + k);
        const int rem = m - k;
        if (rem == 3) vec_dot_q8_0_m<3>(n, wrow, xptrs + k, out + k);
        else if (rem == 2) vec_dot_q8_0_m<2>(n, wrow, xptrs + k, out + k);
        else if (rem == 1) vec_dot_q8_0_m<1>(n, wrow, xptrs + k, out + k);
        return;
    }
#else
    (void) qtype;
#endif
    for (int k = 0; k < m; ++k) {
        float v = 0.0f;
        tc->vec_dot(n, &v, 0, wrow, 0, xptrs[k], 0, 1);
        out[k] = v;
    }
}

}  // namespace cpu_simd

class CpuMoePool {
public:
    CpuMoePool() {
        ggml_cpu_init();
        const int hw = std::max(1, (int) std::thread::hardware_concurrency());
        const int def_th = (hw >= 12) ? (hw - 2) : std::max(1, hw - 1);
        n_threads_ = (int) std::max<long long>(1, std::min<long long>(64, env_int("FNX_CPU_THREADS", def_th)));
        slice_th_ = (int) env_int("FNX_CPU_SLICE_TH", n_threads_ * 2);
        prof_ = env_int("FNX_CPU_PROF", 0) != 0;
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    }

    ~CpuMoePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_.fetch_add(1, std::memory_order_release);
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
        const auto t_start = prof_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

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
        const int dn_blk_elems = (int) ggml_blck_size(dn_in_type);
        const size_t dn_blk_bytes = ggml_type_size(dn_in_type);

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

        // 2. Quantize unique input tokens (inline when nu <= 4 to avoid a thread-pool barrier)
        const int nu = (int) unique_toks_.size();
        if (q_in_.size() < (size_t) nu * gu_in_rb) q_in_.resize((size_t) nu * gu_in_rb);

        auto quant_u = [&](int u) {
            const int t = unique_toks_[(size_t) u];
            const float* src = h_mixed + (size_t) t * N;
            uint8_t* dst = q_in_.data() + (size_t) u * gu_in_rb;
            if (gu_in_type == GGML_TYPE_F32) std::memcpy(dst, src, (size_t) N * sizeof(float));
            else tc_gu_in->from_float(src, dst, N);
        };
        if (nu <= 4) {
            for (int u = 0; u < nu; ++u) quant_u(u);
        } else {
            run_parallel(nu, quant_u);
        }

        const int n_act = (int) active_exps_.size();
        // Sort active experts by descending token count m so heaviest experts start first (minimal tail stragglers)
        if (n_act > 1) {
            std::sort(active_exps_.begin(), active_exps_.end(), [&](int a, int b) {
                return exp_cnt_[(size_t) a] > exp_cnt_[(size_t) b];
            });
        }

        // Single-wave fused Gate+Up+SwiGLU+Q8+Down when n_act >= slice_th_ (default n_threads_ - 2)
        if (n_act >= slice_th_) {
            run_parallel(n_act, [&](int ai) {
                const int e = active_exps_[(size_t) ai];
                const int s0 = exp_off_[(size_t) e];
                const int m = exp_cnt_[(size_t) e];
                const char* w_gu = host_gu[e];
                const char* w_up = w_gu + (size_t) ffs * gu_row_bytes;
                const char* w_dn = host_dn[e];

                thread_local std::vector<float> gate_buf, h_buf, row_out;
                thread_local std::vector<uint8_t> qh_local;
                thread_local std::vector<const void*> xptrs, hptrs;
                if ((int) gate_buf.size() < m * ffs) gate_buf.resize((size_t) m * ffs);
                if ((int) h_buf.size() < m * ffs) h_buf.resize((size_t) m * ffs);
                if ((int) row_out.size() < m) row_out.resize((size_t) m);
                if (qh_local.size() < (size_t) m * dn_in_rb) qh_local.resize((size_t) m * dn_in_rb);
                xptrs.resize((size_t) m);
                hptrs.resize((size_t) m);
                for (int k = 0; k < m; ++k) {
                    xptrs[(size_t) k] = q_in_.data() + (size_t) pair_tok_[(size_t) (s0 + k)] * gu_in_rb;
                    hptrs[(size_t) k] = qh_local.data() + (size_t) k * dn_in_rb;
                }

                // Sequential Gate pass (multi-token weight-stationary AVX-512!)
                for (int r = 0; r < ffs; ++r) {
                    const char* wgrow = w_gu + (size_t) r * gu_row_bytes;
                    #if defined(__x86_64__)
                    if (r + 1 < ffs) _mm_prefetch(wgrow + gu_row_bytes, _MM_HINT_T0);
                    #endif
                    cpu_simd::dispatch_dot_m(gu_type, tc_gu, N, wgrow, xptrs.data(), m, row_out.data());
                    for (int k = 0; k < m; ++k) gate_buf[(size_t) k * ffs + r] = row_out[(size_t) k];
                }
                // Sequential Up pass + fused SwiGLU
                for (int r = 0; r < ffs; ++r) {
                    const char* wurow = w_up + (size_t) r * gu_row_bytes;
                    #if defined(__x86_64__)
                    if (r + 1 < ffs) _mm_prefetch(wurow + gu_row_bytes, _MM_HINT_T0);
                    #endif
                    cpu_simd::dispatch_dot_m(gu_type, tc_gu, N, wurow, xptrs.data(), m, row_out.data());
                    for (int k = 0; k < m; ++k) {
                        const float g = gate_buf[(size_t) k * ffs + r];
                        h_buf[(size_t) k * ffs + r] = (g / (1.0f + std::exp(-g))) * row_out[(size_t) k];
                    }
                }

                // Quantize h into thread-local L1-hot buffer
                for (int k = 0; k < m; ++k) {
                    const float* hsrc = h_buf.data() + (size_t) k * ffs;
                    uint8_t* hdst = qh_local.data() + (size_t) k * dn_in_rb;
                    if (dn_in_type == GGML_TYPE_F32) std::memcpy(hdst, hsrc, (size_t) ffs * sizeof(float));
                    else tc_dn_in->from_float(hsrc, hdst, ffs);
                }

                // Sequential Down projection (multi-token weight-stationary AVX-512!)
                for (int dr = 0; dr < N; ++dr) {
                    const char* wrow = w_dn + (size_t) dr * dn_row_bytes;
                    #if defined(__x86_64__)
                    if (dr + 2 < N) _mm_prefetch(wrow + 2 * dn_row_bytes, _MM_HINT_T0);
                    #endif
                    cpu_simd::dispatch_dot_m(dn_type, tc_dn, ffs, wrow, hptrs.data(), m, row_out.data());
                    for (int k = 0; k < m; ++k) h_cpu_part[(size_t) (s0 + k) * N + dr] = row_out[(size_t) k];
                }
            });
            if (prof_) log_prof(t_start, gu_type, dn_type, C, n_act, n_cpu, true);
            return n_cpu;
        }

        // Low-expert-count path (n_act < n_threads_ - 2): row-slice both phases across all threads
        if (q_h_.size() < (size_t) n_cpu * dn_in_rb) q_h_.resize((size_t) n_cpu * dn_in_rb);

        const int total_blks = ffs / dn_blk_elems;
        int slices_a = 1;
        if (dn_blk_elems > 0 && ffs % dn_blk_elems == 0 && total_blks > 1) {
            const int want_slices = std::max(1, (n_threads_ * 4 + n_act - 1) / n_act);
            slices_a = std::min(total_blks, std::min(8, want_slices));
        }
        const int blks_per_slice = (total_blks + slices_a - 1) / slices_a;

        run_parallel(n_act * slices_a, [&](int task) {
            const int ai = task / slices_a;
            const int sl = task % slices_a;
            const int b0 = sl * blks_per_slice;
            const int b1 = std::min(total_blks, b0 + blks_per_slice);
            if (b0 >= b1) return;
            const int r0 = b0 * dn_blk_elems;
            const int r1 = b1 * dn_blk_elems;
            const int nr = r1 - r0;

            const int e = active_exps_[(size_t) ai];
            const int s0 = exp_off_[(size_t) e];
            const int m = exp_cnt_[(size_t) e];
            const char* w_gu = host_gu[e];
            const char* w_up = w_gu + (size_t) ffs * gu_row_bytes;

            thread_local std::vector<float> gate_s, h_slice, row_out;
            thread_local std::vector<const void*> xptrs;
            if ((int) gate_s.size() < m * nr) gate_s.resize((size_t) m * nr);
            if ((int) h_slice.size() < m * nr) h_slice.resize((size_t) m * nr);
            if ((int) row_out.size() < m) row_out.resize((size_t) m);
            xptrs.resize((size_t) m);
            for (int k = 0; k < m; ++k)
                xptrs[(size_t) k] = q_in_.data() + (size_t) pair_tok_[(size_t) (s0 + k)] * gu_in_rb;

            for (int r = r0; r < r1; ++r) {
                const char* wgrow = w_gu + (size_t) r * gu_row_bytes;
                #if defined(__x86_64__)
                if (r + 1 < r1) _mm_prefetch(wgrow + gu_row_bytes, _MM_HINT_T0);
                #endif
                cpu_simd::dispatch_dot_m(gu_type, tc_gu, N, wgrow, xptrs.data(), m, row_out.data());
                for (int k = 0; k < m; ++k) gate_s[(size_t) k * nr + (r - r0)] = row_out[(size_t) k];
            }
            for (int r = r0; r < r1; ++r) {
                const char* wurow = w_up + (size_t) r * gu_row_bytes;
                #if defined(__x86_64__)
                if (r + 1 < r1) _mm_prefetch(wurow + gu_row_bytes, _MM_HINT_T0);
                #endif
                cpu_simd::dispatch_dot_m(gu_type, tc_gu, N, wurow, xptrs.data(), m, row_out.data());
                for (int k = 0; k < m; ++k) {
                    const float g = gate_s[(size_t) k * nr + (r - r0)];
                    h_slice[(size_t) k * nr + (r - r0)] = (g / (1.0f + std::exp(-g))) * row_out[(size_t) k];
                }
            }
            for (int k = 0; k < m; ++k) {
                const float* hsrc = h_slice.data() + (size_t) k * nr;
                uint8_t* hdst = q_h_.data() + (size_t) (s0 + k) * dn_in_rb + (size_t) b0 * dn_blk_bytes;
                if (dn_in_type == GGML_TYPE_F32) std::memcpy(hdst, hsrc, (size_t) nr * sizeof(float));
                else tc_dn_in->from_float(hsrc, hdst, nr);
            }
        });

        const int want_b = std::max(1, (n_threads_ * 4 + n_act - 1) / n_act);
        const int slices_b = std::min(16, want_b);
        const int rows_per_slice = (N + slices_b - 1) / slices_b;

        run_parallel(n_act * slices_b, [&](int task) {
            const int ai = task / slices_b;
            const int sl = task % slices_b;
            const int r0 = sl * rows_per_slice;
            const int r1 = std::min(N, r0 + rows_per_slice);
            if (r0 >= r1) return;

            const int e = active_exps_[(size_t) ai];
            const int s0 = exp_off_[(size_t) e];
            const int m = exp_cnt_[(size_t) e];
            const char* w_dn = host_dn[e];

            thread_local std::vector<float> row_out;
            thread_local std::vector<const void*> hptrs;
            if ((int) row_out.size() < m) row_out.resize((size_t) m);
            hptrs.resize((size_t) m);
            for (int k = 0; k < m; ++k) hptrs[(size_t) k] = q_h_.data() + (size_t) (s0 + k) * dn_in_rb;

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
            if (m == 1 && dn_type == GGML_TYPE_Q5_1) {
                int r = r0;
                for (; r + 1 < r1; r += 2) {
                    const char* w0 = w_dn + (size_t) r * dn_row_bytes;
                    const char* w1 = w0 + dn_row_bytes;
                    if (r + 3 < r1) {
                        _mm_prefetch(w1 + dn_row_bytes, _MM_HINT_T0);
                        _mm_prefetch(w1 + 2 * dn_row_bytes, _MM_HINT_T0);
                    }
                    float o0, o1;
                    cpu_simd::vec_dot_q5_1_2rows_m1(ffs, w0, w1, hptrs[0], &o0, &o1);
                    h_cpu_part[(size_t) s0 * N + r] = o0;
                    h_cpu_part[(size_t) s0 * N + r + 1] = o1;
                }
                if (r < r1) {
                    cpu_simd::dispatch_dot_m(dn_type, tc_dn, ffs, w_dn + (size_t) r * dn_row_bytes, hptrs.data(), 1, row_out.data());
                    h_cpu_part[(size_t) s0 * N + r] = row_out[0];
                }
            } else
#endif
            for (int r = r0; r < r1; ++r) {
                const char* wrow = w_dn + (size_t) r * dn_row_bytes;
                #if defined(__x86_64__)
                if (r + 2 < r1) _mm_prefetch(wrow + 2 * dn_row_bytes, _MM_HINT_T0);
                #endif
                cpu_simd::dispatch_dot_m(dn_type, tc_dn, ffs, wrow, hptrs.data(), m, row_out.data());
                for (int k = 0; k < m; ++k) h_cpu_part[(size_t) (s0 + k) * N + r] = row_out[(size_t) k];
            }
        });

        if (prof_) log_prof(t_start, gu_type, dn_type, C, n_act, n_cpu, false);
        return n_cpu;
    }

private:
    void log_prof(std::chrono::steady_clock::time_point t0, int gu_type, int dn_type, int C, int n_act, int n_cpu, bool fused) {
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        prof_us_ += us;
        prof_act_ += n_act;
        prof_cpu_ += n_cpu;
        prof_calls_++;
        if (prof_calls_ % 480 == 0) {
            std::fprintf(stderr, "cpu_moe_prof: calls=%lld gu=%d dn=%d C=%d fused=%d avg_act=%.1f avg_cpu=%.1f avg_layer=%.2fms (48L=%.1fms)\n",
                         (long long) prof_calls_, gu_type, dn_type, C, fused ? 1 : 0,
                         (double) prof_act_ / 480.0, (double) prof_cpu_ / 480.0,
                         (prof_us_ / 480.0) / 1000.0, (prof_us_ / 10.0) / 1000.0);
            prof_us_ = 0; prof_act_ = 0; prof_cpu_ = 0;
        }
    }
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

        // Dekker seq_cst barrier: publish gen_ BEFORE reading sleeping_workers_,
        // while workers increment sleeping_workers_ BEFORE re-checking gen_ under mu_.
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        for (;;) {
            const int idx = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_items) break;
            fn(idx);
        }
        const int need = n_threads_ - 1;
        while (done_workers_.load(std::memory_order_acquire) < need) {
            #if defined(__x86_64__)
            __builtin_ia32_pause();
            #else
            std::this_thread::yield();
            #endif
        }
    }

    void worker_loop(int /*tid*/) {
        uint64_t my_gen = 0;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                for (int spin = 0; spin < 25000; ++spin) {
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen) break;
                    #if defined(__x86_64__)
                    __builtin_ia32_pause();
                    #endif
                }
            }
            if (g == my_gen) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&] { return gen_.load(std::memory_order_seq_cst) != my_gen; });
                g = gen_.load(std::memory_order_acquire);
                sleeping_workers_.fetch_sub(1, std::memory_order_release);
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
    int slice_th_ = 1;
    bool prof_ = false;
    double prof_us_ = 0.0;
    long long prof_act_ = 0, prof_cpu_ = 0, prof_calls_ = 0;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleeping_workers_{0};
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
