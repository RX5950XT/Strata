// src/q4lite/q4_moe_cpu_fast.cpp - see q4_moe_cpu_fast.hpp.  Every product and sum is an explicit fma / add in the order of cpu::dot_row (no contraction is needed or wanted).
#include "q4_moe_cpu_fast.hpp"

#include "q4_codec.hpp"
#include "q4_moe_cpu.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define Q4F_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define Q4F_TARGET
#else
#define Q4F_TARGET __attribute__((target("avx2,fma")))
#endif
#endif

namespace strata::q4lite::cpu {

namespace {

bool detect() {
    if (const char* e = std::getenv("STRATA_Q4_CPU_SIMD")) if (e[0] == '0') return false;   // the portable path (tests, comparisons)
#if defined(Q4F_X86)
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osx = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!(fma && osx && avx)) return false;
    if ((_xgetbv(0) & 6) != 6) return false;   // the OS saves the YMM registers
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#else
    return false;
#endif
}

#if defined(Q4F_X86)
// S1.5: trit k of byte b, minus 1 (the ternary weight), packed as 5 signed int8 bytes in the low 40 bits of a uint64_t
struct TritLut {
    uint64_t t[256];
    TritLut() {
        for (int b = 0; b < 256; ++b) {
            int v = b;
            uint64_t w = 0;
            for (int k = 0; k < 5; ++k) {
                const uint8_t tr = static_cast<uint8_t>(static_cast<int8_t>(v % 3 - 1));
                w |= static_cast<uint64_t>(tr) << (8 * k);
                v /= 3;
            }
            t[b] = w;
        }
    }
};

const TritLut& trit_lut() {
    static const TritLut l;
    return l;
}

Q4F_TARGET inline __m256i pack4_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    const __m128i lo = _mm_insert_epi64(_mm_cvtsi64_si128(static_cast<long long>(a)), static_cast<long long>(b), 1);
    const __m128i hi = _mm_insert_epi64(_mm_cvtsi64_si128(static_cast<long long>(c)), static_cast<long long>(d), 1);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// S1.5: expand 52 payload bytes into 8 aligned 32-byte vectors (256 signed int8 weights in natural order) without stack round-trips
Q4F_TARGET inline void expand_s15_vecs(const uint8_t* pl, __m256i v[8]) {
    const uint64_t* T = trit_lut().t;
    auto step = [&](int c, uint64_t& w0, uint64_t& w1, uint64_t& w2, uint64_t& w3, uint64_t& w4) {
        const uint64_t t0 = T[pl[8 * c + 0]], t1 = T[pl[8 * c + 1]], t2 = T[pl[8 * c + 2]], t3 = T[pl[8 * c + 3]];
        const uint64_t t4 = T[pl[8 * c + 4]], t5 = T[pl[8 * c + 5]], t6 = T[pl[8 * c + 6]], t7 = T[pl[8 * c + 7]];
        w0 = t0 | (t1 << 40);
        w1 = (t1 >> 24) | (t2 << 16) | (t3 << 56);
        w2 = (t3 >> 8) | (t4 << 32);
        w3 = (t4 >> 32) | (t5 << 8) | (t6 << 48);
        w4 = (t6 >> 16) | (t7 << 24);
    };
    uint64_t a0, a1, a2, a3, a4, b0, b1, b2, b3, b4;
    step(0, a0, a1, a2, a3, a4); v[0] = pack4_u64(a0, a1, a2, a3);
    step(1, b0, b1, b2, b3, b4); v[1] = pack4_u64(a4, b0, b1, b2);
    step(2, a0, a1, a2, a3, a4); v[2] = pack4_u64(b3, b4, a0, a1);
    step(3, b0, b1, b2, b3, b4); v[3] = pack4_u64(a2, a3, a4, b0); v[4] = pack4_u64(b1, b2, b3, b4);
    step(4, a0, a1, a2, a3, a4); v[5] = pack4_u64(a0, a1, a2, a3);
    step(5, b0, b1, b2, b3, b4); v[6] = pack4_u64(a4, b0, b1, b2);
    const uint64_t t0 = T[pl[48]], t1 = T[pl[49]], t2 = T[pl[50]], t3 = T[pl[51]];
    v[7] = pack4_u64(b3, b4, t0 | (t1 << 40), (t1 >> 24) | (t2 << 16) | (t3 << 56));
}

// E8P: decode 8 lanes of group g into (a, b) with XMM loads (no GPR round-trips)
Q4F_TARGET inline void decode_e8p_group(const uint8_t* pl, int g, const uint8_t* tab, __m256i& a, __m256i& b) {
    const uint8_t* pg = pl + 16 * g;
    const __m128i p16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pg));
    const __m256i p32 = _mm256_broadcastsi128_si256(p16);
    const __m256i bitsel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i shuf_a = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3,
                                            5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i shuf_b = _mm256_setr_epi8(9, 9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11,
                                            13, 13, 13, 13, 13, 13, 13, 13, 15, 15, 15, 15, 15, 15, 15, 15);
    const __m128i m01 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + 8 * pg[0])),
                                           _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + 8 * pg[2])));
    const __m128i m23 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + 8 * pg[4])),
                                           _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + 8 * pg[6])));
    const __m128i m45 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + 8 * pg[8])),
                                           _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + 8 * pg[10])));
    const __m128i m67 = _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + 8 * pg[12])),
                                           _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + 8 * pg[14])));
    const __m256i ma = _mm256_inserti128_si256(_mm256_castsi128_si256(m01), m23, 1);
    const __m256i mb = _mm256_inserti128_si256(_mm256_castsi128_si256(m45), m67, 1);
    const __m256i nega = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p32, shuf_a), bitsel), bitsel);
    const __m256i negb = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(p32, shuf_b), bitsel), bitsel);
    a = _mm256_sub_epi8(_mm256_xor_si256(ma, nega), nega);
    b = _mm256_sub_epi8(_mm256_xor_si256(mb, negb), negb);
}

// transpose 8 lanes x 8 signed int8 weights held in (a, b) into 8 float vectors q[0..7] (vshufps + vpermq + immediate shifts)
Q4F_TARGET inline void unpack_i8_group(__m256i a, __m256i b, __m256 (&q)[8]) {
    const __m256 af = _mm256_castsi256_ps(a), bf = _mm256_castsi256_ps(b);
    const __m256i lo = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(af, bf, 0x88)), 0xD8);
    const __m256i hi = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(af, bf, 0xDD)), 0xD8);
    q[0] = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(lo, 24), 24));
    q[1] = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(lo, 16), 24));
    q[2] = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(lo, 8), 24));
    q[3] = _mm256_cvtepi32_ps(_mm256_srai_epi32(lo, 24));
    q[4] = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(hi, 24), 24));
    q[5] = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(hi, 16), 24));
    q[6] = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(hi, 8), 24));
    q[7] = _mm256_cvtepi32_ps(_mm256_srai_epi32(hi, 24));
}

// the raw integers of the 8 weights j = 0..7 of lanes 8g .. 8g+7 (one register per j: element i = lane 8g + i), as float q (= raw - half for codes 2..6)
template <int C>
Q4F_TARGET inline void decode_group(const uint8_t* pl, int g, const uint8_t* e8p, const __m256i* s15v, __m256 (&q)[8]) {
    if constexpr (C == 1) {
        unpack_i8_group(s15v[2 * g], s15v[2 * g + 1], q);
        return;
    } else if constexpr (C == 7) {
        __m256i a, b;
        decode_e8p_group(pl, g, e8p, a, b);
        unpack_i8_group(a, b, q);
        return;
    } else if constexpr (C == 8) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 64 * g));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 64 * g + 32));
        unpack_i8_group(a, b, q);
        return;
    }
    const __m256 vhalf = _mm256_set1_ps(sk_half(C));
    __m256i raw[8];
    if constexpr (C == 2 || C == 3) {
        const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 16 * g)));
        const __m256i m3 = _mm256_set1_epi32(3);
        raw[0] = _mm256_and_si256(v, m3);
        raw[1] = _mm256_and_si256(_mm256_srli_epi32(v, 2), m3);
        raw[2] = _mm256_and_si256(_mm256_srli_epi32(v, 4), m3);
        raw[3] = _mm256_and_si256(_mm256_srli_epi32(v, 6), m3);
        raw[4] = _mm256_and_si256(_mm256_srli_epi32(v, 8), m3);
        raw[5] = _mm256_and_si256(_mm256_srli_epi32(v, 10), m3);
        raw[6] = _mm256_and_si256(_mm256_srli_epi32(v, 12), m3);
        raw[7] = _mm256_and_si256(_mm256_srli_epi32(v, 14), m3);
        if constexpr (C == 3) {
            const __m256i hb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 64 + 8 * g)));
            const __m256i b2 = _mm256_set1_epi32(4);
            raw[0] = _mm256_or_si256(raw[0], _mm256_and_si256(_mm256_slli_epi32(hb, 2), b2));
            raw[1] = _mm256_or_si256(raw[1], _mm256_and_si256(_mm256_slli_epi32(hb, 1), b2));
            raw[2] = _mm256_or_si256(raw[2], _mm256_and_si256(hb, b2));
            raw[3] = _mm256_or_si256(raw[3], _mm256_and_si256(_mm256_srli_epi32(hb, 1), b2));
            raw[4] = _mm256_or_si256(raw[4], _mm256_and_si256(_mm256_srli_epi32(hb, 2), b2));
            raw[5] = _mm256_or_si256(raw[5], _mm256_and_si256(_mm256_srli_epi32(hb, 3), b2));
            raw[6] = _mm256_or_si256(raw[6], _mm256_and_si256(_mm256_srli_epi32(hb, 4), b2));
            raw[7] = _mm256_or_si256(raw[7], _mm256_and_si256(_mm256_srli_epi32(hb, 5), b2));
        }
    } else if constexpr (C == 4 || C == 5 || C == 6) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 32 * g));
        const __m256i m15 = _mm256_set1_epi32(15);
        raw[0] = _mm256_and_si256(v, m15);
        raw[1] = _mm256_and_si256(_mm256_srli_epi32(v, 4), m15);
        raw[2] = _mm256_and_si256(_mm256_srli_epi32(v, 8), m15);
        raw[3] = _mm256_and_si256(_mm256_srli_epi32(v, 12), m15);
        raw[4] = _mm256_and_si256(_mm256_srli_epi32(v, 16), m15);
        raw[5] = _mm256_and_si256(_mm256_srli_epi32(v, 20), m15);
        raw[6] = _mm256_and_si256(_mm256_srli_epi32(v, 24), m15);
        raw[7] = _mm256_srli_epi32(v, 28);
        if constexpr (C == 5) {
            const __m256i hb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 128 + 8 * g)));
            const __m256i b4 = _mm256_set1_epi32(16);
            raw[0] = _mm256_or_si256(raw[0], _mm256_and_si256(_mm256_slli_epi32(hb, 4), b4));
            raw[1] = _mm256_or_si256(raw[1], _mm256_and_si256(_mm256_slli_epi32(hb, 3), b4));
            raw[2] = _mm256_or_si256(raw[2], _mm256_and_si256(_mm256_slli_epi32(hb, 2), b4));
            raw[3] = _mm256_or_si256(raw[3], _mm256_and_si256(_mm256_slli_epi32(hb, 1), b4));
            raw[4] = _mm256_or_si256(raw[4], _mm256_and_si256(hb, b4));
            raw[5] = _mm256_or_si256(raw[5], _mm256_and_si256(_mm256_srli_epi32(hb, 1), b4));
            raw[6] = _mm256_or_si256(raw[6], _mm256_and_si256(_mm256_srli_epi32(hb, 2), b4));
            raw[7] = _mm256_or_si256(raw[7], _mm256_and_si256(_mm256_srli_epi32(hb, 3), b4));
        } else if constexpr (C == 6) {
            const __m256i h2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 128 + 16 * g)));
            const __m256i b45 = _mm256_set1_epi32(48);
            raw[0] = _mm256_or_si256(raw[0], _mm256_and_si256(_mm256_slli_epi32(h2, 4), b45));
            raw[1] = _mm256_or_si256(raw[1], _mm256_and_si256(_mm256_slli_epi32(h2, 2), b45));
            raw[2] = _mm256_or_si256(raw[2], _mm256_and_si256(h2, b45));
            raw[3] = _mm256_or_si256(raw[3], _mm256_and_si256(_mm256_srli_epi32(h2, 2), b45));
            raw[4] = _mm256_or_si256(raw[4], _mm256_and_si256(_mm256_srli_epi32(h2, 4), b45));
            raw[5] = _mm256_or_si256(raw[5], _mm256_and_si256(_mm256_srli_epi32(h2, 6), b45));
            raw[6] = _mm256_or_si256(raw[6], _mm256_and_si256(_mm256_srli_epi32(h2, 8), b45));
            raw[7] = _mm256_or_si256(raw[7], _mm256_and_si256(_mm256_srli_epi32(h2, 10), b45));
        }
    }
    for (int j = 0; j < 8; ++j) q[j] = _mm256_sub_ps(_mm256_cvtepi32_ps(raw[j]), vhalf);
}

// dot_row's butterfly over the 32 lane sums held in four 8-wide vectors
Q4F_TARGET inline float butterfly_vecs(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    a0 = _mm256_add_ps(a0, a2);   // o = 16
    a1 = _mm256_add_ps(a1, a3);
    a0 = _mm256_add_ps(a0, a1);   // o = 8
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));   // o = 4
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));                                            // o = 2: v0 + v2, v1 + v3
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));                                        // o = 1
    return _mm_cvtss_f32(v);
}

Q4F_TARGET inline float butterfly(const float* acc) {
    return butterfly_vecs(_mm256_load_ps(acc), _mm256_load_ps(acc + 8), _mm256_load_ps(acc + 16), _mm256_load_ps(acc + 24));
}

template <int C>
Q4F_TARGET void rows_avx2(const uint8_t* W, int row0, int nrows, int K, const float* const* xt, int ntok, float* out, size_t os, const uint8_t* e8p) {
    constexpr int SB = sb_bytes(C);
    constexpr int kT = 16;
    const int nsb = K >> 8;
    __m256i s15v[8];
    if (ntok == 1) {   // decode hot path: keep the 4 lane-sum vectors in YMM registers across all superblocks
        const float* x0 = xt[0];
        for (int r = 0; r < nrows; ++r) {
            const uint8_t* row = W + static_cast<size_t>(row0 + r) * nsb * SB;
            __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = row + static_cast<size_t>(sb) * SB;
                const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
                const uint8_t* pl = blk + 6;
                if constexpr (C == 1) expand_s15_vecs(pl, s15v);
                for (int g = 0; g < 4; ++g) {
                    const __m256 veff = _mm256_set1_ps(D * (static_cast<float>(blk[2 + g]) / 255.0f));
                    __m256 q[8];
                    decode_group<C>(pl, g, e8p, s15v, q);
                    const float* xp = x0 + sb * 256 + 8 * g;
                    __m256 s = _mm256_setzero_ps();
                    for (int j = 0; j < 8; ++j) s = _mm256_fmadd_ps(q[j], _mm256_loadu_ps(xp + 32 * j), s);
                    a[g] = _mm256_fmadd_ps(veff, s, a[g]);
                }
            }
            out[r] = butterfly_vecs(a[0], a[1], a[2], a[3]);
        }
        return;
    }
    alignas(32) float acc[kT][32];
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = W + static_cast<size_t>(row0 + r) * nsb * SB;
        for (int t0 = 0; t0 < ntok; t0 += kT) {
            const int nt = std::min(kT, ntok - t0);
            for (int t = 0; t < nt; ++t) std::memset(acc[t], 0, sizeof acc[t]);
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = row + static_cast<size_t>(sb) * SB;
                const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
                const uint8_t* pl = blk + 6;
                if constexpr (C == 1) expand_s15_vecs(pl, s15v);
                for (int g = 0; g < 4; ++g) {
                    const __m256 veff = _mm256_set1_ps(D * (static_cast<float>(blk[2 + g]) / 255.0f));
                    __m256 q[8];
                    decode_group<C>(pl, g, e8p, s15v, q);
                    for (int t = 0; t < nt; ++t) {
                        const float* xp = xt[t0 + t] + sb * 256 + 8 * g;
                        __m256 s = _mm256_setzero_ps();   // fma(q0, x0, +0), not a plain product: the sign of a zero product stays as dot_row has it
                        for (int j = 0; j < 8; ++j) s = _mm256_fmadd_ps(q[j], _mm256_loadu_ps(xp + 32 * j), s);
                        _mm256_store_ps(acc[t] + 8 * g, _mm256_fmadd_ps(veff, s, _mm256_load_ps(acc[t] + 8 * g)));
                    }
                }
            }
            for (int t = 0; t < nt; ++t) out[static_cast<size_t>(t0 + t) * os + r] = butterfly(acc[t]);
        }
    }
}
#endif

}  // namespace

bool fast_available() {
    static const bool ok = detect();
    return ok;
}

void lane_order(const float* x, int K, float* xt) {
    for (int sb = 0; sb < K / 256; ++sb)
        for (int l = 0; l < 32; ++l)
            for (int j = 0; j < 8; ++j) xt[sb * 256 + j * 32 + l] = x[sb * 256 + 8 * l + j];
}

void dot_rows_fast(int code, const uint8_t* W, int row0, int nrows, int K, const float* const* x, const float* const* xt, int ntok, float* out, size_t out_stride, const uint8_t* e8p) {
    if (!e8p) e8p = e8p_table();
#if defined(Q4F_X86)
    if (fast_available() && xt) {
        switch (code) {
        case 1: rows_avx2<1>(W, row0, nrows, K, xt, ntok, out, out_stride, e8p); return;
        case 2: rows_avx2<2>(W, row0, nrows, K, xt, ntok, out, out_stride, e8p); return;
        case 3: rows_avx2<3>(W, row0, nrows, K, xt, ntok, out, out_stride, e8p); return;
        case 4: rows_avx2<4>(W, row0, nrows, K, xt, ntok, out, out_stride, e8p); return;
        case 5: rows_avx2<5>(W, row0, nrows, K, xt, ntok, out, out_stride, e8p); return;
        case 6: rows_avx2<6>(W, row0, nrows, K, xt, ntok, out, out_stride, e8p); return;
        case 7: rows_avx2<7>(W, row0, nrows, K, xt, ntok, out, out_stride, e8p); return;
        case 8: rows_avx2<8>(W, row0, nrows, K, xt, ntok, out, out_stride, e8p); return;
        default: break;
        }
    }
#endif
    const size_t rb = static_cast<size_t>(K / 256) * sb_bytes(code);
    for (int r = 0; r < nrows; ++r)
        for (int t = 0; t < ntok; ++t) out[static_cast<size_t>(t) * out_stride + r] = dot_row(code, W + static_cast<size_t>(row0 + r) * rb, K, x[t], e8p);
}

}  // namespace strata::q4lite::cpu
