// src/q4lite/q4_gemv.cu - GEMV over the packed S8_K matrices (Ling's repack_s8 layout: int8 codes [rows][K], fp32 group scales eff [rows][K / 64]) for 1..4 tokens.
//
// Ling's gemv_s8p1 gives one warp a whole row and unrolls the superblock loop by 2, so a 2 MB hyper-connection matrix (256 rows x 8192) runs as 64 blocks whose
// warps each walk 32 superblocks with two loads in flight: 12 us instead of the 3 us its bytes need.  Here WPR warps share a row (split along the superblocks,
// partial sums combined in a fixed order through shared memory) and the loop is unrolled far enough to keep all loads of a warp in flight; NT tokens share the weight
// reads (speculative verify windows).  The result differs from gemv_s8p1 only by the float summation order (rounding level, deterministic).
#include "q4_gemv.hpp"
#include "strata/core/q4_arch_switch.hpp"

#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>

namespace strata::q4lite::gpu {

namespace {

__device__ __forceinline__ int s8_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

// In-register 64-group Q8 + __dp4a row-blocked GEMV (RB = 4 rows/warp): quantizes x once in registers across 4 rows (no extra launch or workspace).
template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_s8_dp4a_rb4(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RB = 4, RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_blk = warp / WPR, part = warp % WPR;
    const int row0 = (blockIdx.x * RPB + row_in_blk) * RB;
    const int nsb = K >> 8;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    if (row0 < rows) {
#pragma unroll 2
        for (int sb = part; sb < nsb; sb += WPR) {
            uint2 w[RB];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                eff[r] = ep[static_cast<size_t>(rr) * (K >> 6) + sb * 4 + g];
                w[r] = *reinterpret_cast<const uint2*>(q + static_cast<size_t>(rr) * K + sb * 256 + idx0);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float am = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(xs[j]));
                // 8-lane sub-warp reduction over the 64-element group g = lane >> 3
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
                const float dx = am * (1.0f / 127.0f);
                const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
                uint32_t xq0 = 0u, xq1 = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xq0 |= (static_cast<uint32_t>(static_cast<int>(rintf(xs[j] * inv))) & 0xFFu) << (8 * j);
                    xq1 |= (static_cast<uint32_t>(static_cast<int>(rintf(xs[4 + j] * inv))) & 0xFFu) << (8 * j);
                }
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    int isum = s8_dp4a(static_cast<int>(w[r].x), static_cast<int>(xq0), 0);
                    isum = s8_dp4a(static_cast<int>(w[r].y), static_cast<int>(xq1), isum);
                    acc[r][t] = fmaf(eff[r] * dx, static_cast<float>(isum), acc[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    if (WPR == 1) {
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row0 + r] = acc[r][t];
    } else {
        __shared__ float ps[4][RB][NT];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (lane == 0) ps[warp][r][t] = acc[r][t];
        __syncthreads();
        if (lane == 0 && part == 0 && row0 < rows) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (NT > 4 && t >= nv) break;
                        float v = ps[warp][r][t];
#pragma unroll
                        for (int p = 1; p < WPR; ++p) v += ps[warp + p][r][t];
                        out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
                    }
        }
    }
}

template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8_split(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;                       // rows per block (4 warps per block)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q + static_cast<size_t>(row) * K;
        const float* er = ep + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float eff = er[sb * 4 + g];
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

// Wide windows (NT = 5..16 tokens, called with nv == NT): RB rows per warp share every activation load (one float4 pair per token and superblock for RB rows instead of one per row).  The arithmetic of each
// (row, token) is exactly that of k_s8_split: the same parity split of the superblocks over the WPR warps of a row, the same sequence per lane, the same butterfly and combine order.
template <int WPR, int NT, int RB, bool FILE>
__global__ void __launch_bounds__(128) k_s8_nt(const void* __restrict__ qv, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row0 = (blockIdx.x * RPB + row_in_block) * RB;
    const int nsb = K >> 8;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    if (row0 < rows) {
#pragma unroll 2
        for (int sb = part; sb < nsb; sb += WPR) {
            uint2 w[RB];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                if (FILE) {   // the file form: superblocks of 262 bytes, row = nsb of them
                    const uint8_t* sbp = static_cast<const uint8_t*>(qv) + (static_cast<size_t>(rr) * nsb + sb) * 262;
                    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
                    eff[r] = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
                    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
                    if (a & 2) {
                        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                        w[r].x = __funnelshift_r(w0, w1, 16);
                        w[r].y = __funnelshift_r(w1, w2, 16);
                    } else {
                        w[r].x = wp[0];
                        w[r].y = wp[1];
                    }
                } else {
                    eff[r] = ep[static_cast<size_t>(rr) * (K >> 6) + sb * 4 + g];
                    w[r] = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(qv) + static_cast<size_t>(rr) * K + sb * 256 + idx0);
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const uint32_t ww[2] = {w[r].x, w[r].y};
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                    acc[r][t] += eff[r] * s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    if (WPR == 1) {
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row0 + r] = acc[r][t];
    } else {
        __shared__ float part_sum[4][RB][NT];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (lane == 0) part_sum[warp][r][t] = acc[r][t];
        __syncthreads();
        if (lane == 0 && part == 0 && row0 < rows) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                                float v = part_sum[warp][r][t];
#pragma unroll
                        for (int p = 1; p < WPR; ++p) v += part_sum[warp + p][r][t];   // fixed order
                        out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
                    }
        }
    }
}

// The same GEMV straight over the FILE form of an S8_K matrix (262-byte superblocks: fp16 D, 4 group bytes u, 256 int8 codes; rows are nsb * 262 bytes, so a superblock starts 2 mod 4 bytes
// apart): the 8 codes of a lane are read as aligned 32-bit words (two words, or three and a funnel shift when the superblock phase is 2 mod 4: warp-uniform) and the group scale is
// computed with the expression of ling32's repack_s8 (Dh * (u / 255.0f)), so every result is bit-identical to k_s8_split over the packed copy.  No packed copy needed (cards that are short of VRAM).
template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8f_split(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const uint8_t* wr = W + static_cast<size_t>(row) * nsb * 262;
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint8_t* sbp = wr + static_cast<size_t>(sb) * 262;
            const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
            const float eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
            uint32_t ww[2];
            if (a & 2) {
                const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                ww[0] = __funnelshift_r(w0, w1, 16);
                ww[1] = __funnelshift_r(w1, w2, 16);
            } else {
                ww[0] = wp[0];
                ww[1] = wp[1];
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;   // window of nv < NT tokens (NT = 8, 12, 16 pad up)
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

template <int NT>
void launch_f(const uint8_t* W, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    const int nsb = K >> 8;
    constexpr int kRB = NT >= 9 ? 4 : 2;   // rows per warp of the wide-window kernel
    if constexpr (NT > 4) {   // wide windows over the file form: the same row-blocked kernel (the one-row kernels below are only instantiated for NT <= 4)
        if (nsb >= 16) k_s8_nt<4, NT, kRB, true><<<(rows + kRB - 1) / kRB, 128, 0, s>>>(W, nullptr, rows, K, x, out, out_stride, nv);
        else if (nsb >= 4) k_s8_nt<2, NT, kRB, true><<<(rows + 2 * kRB - 1) / (2 * kRB), 128, 0, s>>>(W, nullptr, rows, K, x, out, out_stride, nv);
        else k_s8_nt<1, NT, kRB, true><<<(rows + 4 * kRB - 1) / (4 * kRB), 128, 0, s>>>(W, nullptr, rows, K, x, out, out_stride, nv);
        return;
    }
    if constexpr (NT <= 4) {
    if (nsb >= 16) k_s8f_split<4, 8, NT><<<rows, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8f_split<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
    else k_s8f_split<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(W, rows, K, x, out, out_stride, nv);
    }
}

template <int NT>
void launch(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    // STRATA_Q4_D_DP4A: 0 = off (0.2.29 default / exact mode), 1 = lm_head (rows >= 32768; fast mode under STRATA_Q4_ARCH=1), 2 = all S8_K GEMVs with K >= 1024
    static const int dp4a_mode = strata::core::q4_arch_int("STRATA_Q4_D_DP4A", 0, 1, /*lossy=*/true);
    const int nsb = K >> 8;
    if ((dp4a_mode >= 2 && nsb >= 4) || (dp4a_mode == 1 && rows >= 32768 && nsb >= 4)) {
        if (nsb >= 16) k_s8_dp4a_rb4<4, NT><<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
        else k_s8_dp4a_rb4<2, NT><<<(rows + 7) / 8, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
        return;
    }
    constexpr int kRB = NT >= 9 ? 4 : 2;   // rows per warp of the wide-window kernel
    if constexpr (NT > 4) {   // wide windows: two rows per warp share the activation loads (k_s8_nt, same arithmetic per row and token)
        if (nsb >= 16) k_s8_nt<4, NT, kRB, false><<<(rows + kRB - 1) / kRB, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
        else if (nsb >= 4) k_s8_nt<2, NT, kRB, false><<<(rows + 2 * kRB - 1) / (2 * kRB), 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
        else k_s8_nt<1, NT, kRB, false><<<(rows + 4 * kRB - 1) / (4 * kRB), 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
        return;
    }
    if constexpr (NT <= 4) {
    if (nsb >= 16) k_s8_split<4, 8, NT><<<rows, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8_split<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    else k_s8_split<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    }
}

// Multi-token GEMV over file-form S6_K matrices (198-byte superblocks: fp16 D, 4 u8 scales, 128 B low nibbles, 64 B high 2-bit pairs).
// RB rows per warp share activation loads; weights are decoded to float once per superblock and reused across all NT tokens.
template <int NT, int RB>
__global__ void __launch_bounds__(128) k_s6_nt(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * RB;
    if (row0 >= rows) return;
    const int nsb = K >> 8;
    const int g = lane >> 3, idx0 = lane * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        float eff[RB];
        float qw[RB][8];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int rr = min(row0 + r, rows - 1);
            const uint8_t* sbp = W + (static_cast<size_t>(rr) * nsb + sb) * 198;
            const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
            eff[r] = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uint8_t* pl = sbp + 6;
            const uint16_t* lop = reinterpret_cast<const uint16_t*>(pl + lane * 4);
            const uint32_t u0 = lop[0], u1 = lop[1];
            const uint32_t b0 = u0 & 0xFFu, b1 = u0 >> 8, b2 = u1 & 0xFFu, b3 = u1 >> 8;
            const uint32_t hu = *reinterpret_cast<const uint16_t*>(pl + 128 + lane * 2);
            const uint32_t h0 = hu & 0xFFu, h1 = hu >> 8;
            const uint32_t q0 = (b0 & 0xFu) | ((h0 & 3u) << 4);
            const uint32_t q1 = (b0 >> 4) | (((h0 >> 2) & 3u) << 4);
            const uint32_t q2 = (b1 & 0xFu) | (((h0 >> 4) & 3u) << 4);
            const uint32_t q3 = (b1 >> 4) | (((h0 >> 6) & 3u) << 4);
            const uint32_t q4 = (b2 & 0xFu) | ((h1 & 3u) << 4);
            const uint32_t q5 = (b2 >> 4) | (((h1 >> 2) & 3u) << 4);
            const uint32_t q6 = (b3 & 0xFu) | (((h1 >> 4) & 3u) << 4);
            const uint32_t q7 = (b3 >> 4) | (((h1 >> 6) & 3u) << 4);
            qw[r][0] = (__uint_as_float(q0 | 0x4B000000u) - 8388608.0f) - 31.5f;
            qw[r][1] = (__uint_as_float(q1 | 0x4B000000u) - 8388608.0f) - 31.5f;
            qw[r][2] = (__uint_as_float(q2 | 0x4B000000u) - 8388608.0f) - 31.5f;
            qw[r][3] = (__uint_as_float(q3 | 0x4B000000u) - 8388608.0f) - 31.5f;
            qw[r][4] = (__uint_as_float(q4 | 0x4B000000u) - 8388608.0f) - 31.5f;
            qw[r][5] = (__uint_as_float(q5 | 0x4B000000u) - 8388608.0f) - 31.5f;
            qw[r][6] = (__uint_as_float(q6 | 0x4B000000u) - 8388608.0f) - 31.5f;
            qw[r][7] = (__uint_as_float(q7 | 0x4B000000u) - 8388608.0f) - 31.5f;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(qw[r][j], xs[j], s);
                acc[r][t] = fmaf(eff[r], s, acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RB; ++r)
            if (row0 + r < rows)
#pragma unroll
                for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row0 + r] = acc[r][t];
    }
}

template <int NT>
void launch_s6(const uint8_t* W, int rows, int K, const float* x, float* out, int out_stride, cudaStream_t s) {
    constexpr int kRB = 2;
    k_s6_nt<NT, kRB><<<(rows + 4 * kRB - 1) / (4 * kRB), 128, 0, s>>>(W, rows, K, x, out, out_stride);
}

__device__ __forceinline__ float s8_swiglu_val(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

template <int WPR, int UNR, int NT>
__global__ void __launch_bounds__(128) k_s8_swiglu2(const int8_t* __restrict__ qg, const float* __restrict__ epg, const int8_t* __restrict__ qu, const float* __restrict__ epu, int rows, int K,
                                                    const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) ag[t] = au[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qgr = qg + static_cast<size_t>(row) * K;
        const int8_t* qur = qu + static_cast<size_t>(row) * K;
        const float* egr = epg + static_cast<size_t>(row) * (K >> 6);
        const float* eur = epu + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float effg = egr[sb * 4 + g], effu = eur[sb * 4 + g];
            const uint2 wg = *reinterpret_cast<const uint2*>(qgr + sb * 256 + idx0);
            const uint2 wu = *reinterpret_cast<const uint2*>(qur + sb * 256 + idx0);
            const uint32_t wwg[2] = {wg.x, wg.y}, wwu[2] = {wu.x, wu.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float sg = 0.0f, su = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sg += static_cast<float>(static_cast<int8_t>((wwg[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                    su += static_cast<float>(static_cast<int8_t>((wwu[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                }
                ag[t] += effg * sg;
                au[t] += effu * su;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            ag[t] += __shfl_xor_sync(0xFFFFFFFFu, ag[t], off);
            au[t] += __shfl_xor_sync(0xFFFFFFFFu, au[t], off);
        }
    }
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = s8_swiglu_val(ag[t], au[t]);
    } else {
        __shared__ float pg[4][NT], pu[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) { pg[warp][t] = ag[t]; pu[warp][t] = au[t]; }
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                float rg = pg[warp][t], ru = pu[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) { rg += pg[warp + p][t]; ru += pu[warp + p][t]; }
                out[static_cast<size_t>(t) * out_stride + row] = s8_swiglu_val(rg, ru);
            }
        }
    }
}

template <int NT>
void launch_swiglu2(const int8_t* qg, const float* epg, const int8_t* qu, const float* epu, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s8_swiglu2<4, 4, NT><<<rows, 128, 0, s>>>(qg, epg, qu, epu, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8_swiglu2<2, 4, NT><<<(rows + 1) / 2, 128, 0, s>>>(qg, epg, qu, epu, rows, K, x, out, out_stride, nv);
    else k_s8_swiglu2<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(qg, epg, qu, epu, rows, K, x, out, out_stride, nv);
}

}  // namespace

void gemv_s6f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 2: launch_s6<2>(W, rows, K, x, out, out_stride, s); break;
        case 3: launch_s6<3>(W, rows, K, x, out, out_stride, s); break;
        case 4: launch_s6<4>(W, rows, K, x, out, out_stride, s); break;
        case 5: launch_s6<5>(W, rows, K, x, out, out_stride, s); break;
        case 6: launch_s6<6>(W, rows, K, x, out, out_stride, s); break;
        case 7: launch_s6<7>(W, rows, K, x, out, out_stride, s); break;
        case 8: launch_s6<8>(W, rows, K, x, out, out_stride, s); break;
        case 9: launch_s6<9>(W, rows, K, x, out, out_stride, s); break;
        case 10: launch_s6<10>(W, rows, K, x, out, out_stride, s); break;
        case 11: launch_s6<11>(W, rows, K, x, out, out_stride, s); break;
        case 12: launch_s6<12>(W, rows, K, x, out, out_stride, s); break;
        case 13: launch_s6<13>(W, rows, K, x, out, out_stride, s); break;
        case 14: launch_s6<14>(W, rows, K, x, out, out_stride, s); break;
        case 15: launch_s6<15>(W, rows, K, x, out, out_stride, s); break;
        case 16: launch_s6<16>(W, rows, K, x, out, out_stride, s); break;
        default: launch_s6<16>(W, rows, K, x, out, out_stride, s); break;
    }
}

namespace {
__device__ __forceinline__ int g_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

__global__ void __launch_bounds__(128) k_quant_s8_32(const float* __restrict__ x, int nblk, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk >= nblk) return;
    const float v = x[static_cast<size_t>(blk) * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    const float sc = am * (1.0f / 127.0f), inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    xq[static_cast<size_t>(blk) * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))));
    if (lane == 0) xd[blk] = sc;
}

template <int NT, int RB>
__global__ void __launch_bounds__(128) k_s8_dp4a(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K,
                                                 const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * RB;
    if (row0 >= rows) return;
    const int nb32 = K >> 5, nb64 = K >> 6;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        const int kb32 = k >> 5, kb64 = k >> 6;
        int2 xv[NT];
        float xs[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            xv[t] = *reinterpret_cast<const int2*>(xq + static_cast<size_t>(t) * K + k);
            xs[t] = xd[static_cast<size_t>(t) * nb32 + kb32];
        }
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int rr = min(row0 + r, rows - 1);
            const int2 w = *reinterpret_cast<const int2*>(q + static_cast<size_t>(rr) * K + k);
            const float ws = ep[static_cast<size_t>(rr) * nb64 + kb64];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int dp = g_dp4a(w.x, xv[t].x, 0);
                dp = g_dp4a(w.y, xv[t].y, dp);
                acc[r][t] = fmaf(ws * xs[t], static_cast<float>(dp), acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        if (row0 + r < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = acc[r][t];
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
                if (lane == 0) out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
            }
        }
    }
}
}  // namespace

void gemv_s8_dp4a(const int8_t* q, const float* ep, int rows, int K, const float* x, int8_t* xq, float* xd, int N, float* out, int out_stride, cudaStream_t s) {
    const int nblk = N * (K >> 5);
    k_quant_s8_32<<<(nblk + 3) / 4, 128, 0, s>>>(x, nblk, xq, xd);
    constexpr int kRB = 2;
    const int grid = (rows + 4 * kRB - 1) / (4 * kRB);
    switch (N) {
        case 1: k_s8_dp4a<1, kRB><<<grid, 128, 0, s>>>(q, ep, rows, K, xq, xd, out, out_stride); break;
        case 2: k_s8_dp4a<2, kRB><<<grid, 128, 0, s>>>(q, ep, rows, K, xq, xd, out, out_stride); break;
        case 3: k_s8_dp4a<3, kRB><<<grid, 128, 0, s>>>(q, ep, rows, K, xq, xd, out, out_stride); break;
        case 4: k_s8_dp4a<4, kRB><<<grid, 128, 0, s>>>(q, ep, rows, K, xq, xd, out, out_stride); break;
        case 5: k_s8_dp4a<5, kRB><<<grid, 128, 0, s>>>(q, ep, rows, K, xq, xd, out, out_stride); break;
        case 6: k_s8_dp4a<6, kRB><<<grid, 128, 0, s>>>(q, ep, rows, K, xq, xd, out, out_stride); break;
        case 7: k_s8_dp4a<7, kRB><<<grid, 128, 0, s>>>(q, ep, rows, K, xq, xd, out, out_stride); break;
        default: k_s8_dp4a<8, kRB><<<grid, 128, 0, s>>>(q, ep, rows, K, xq, xd, out, out_stride); break;
    }
}

namespace {
template <int NT, int RB>
__global__ void __launch_bounds__(128) k_s8f_dp4a(const uint8_t* __restrict__ W, int rows, int K,
                                                  const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * RB;
    if (row0 >= rows) return;
    const int nsb = K >> 8, nb32 = K >> 5;
    const int g = lane >> 3, idx0 = lane * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const int k = sb * 256 + idx0, kb32 = k >> 5;
        int2 xv[NT];
        float xs[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            xv[t] = *reinterpret_cast<const int2*>(xq + static_cast<size_t>(t) * K + k);
            xs[t] = xd[static_cast<size_t>(t) * nb32 + kb32];
        }
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int rr = min(row0 + r, rows - 1);
            const uint8_t* sbp = W + (static_cast<size_t>(rr) * nsb + sb) * 262;
            const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
            const float ws = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
            uint32_t w0, w1;
            if (a & 2) { w0 = __funnelshift_r(wp[0], wp[1], 16); w1 = __funnelshift_r(wp[1], wp[2], 16); }
            else { w0 = wp[0]; w1 = wp[1]; }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                int dp = g_dp4a(static_cast<int>(w0), xv[t].x, 0);
                dp = g_dp4a(static_cast<int>(w1), xv[t].y, dp);
                acc[r][t] = fmaf(ws * xs[t], static_cast<float>(dp), acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        if (row0 + r < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float v = acc[r][t];
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
                if (lane == 0) out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
            }
        }
    }
}
}  // namespace

void gemv_s8f_dp4a(const uint8_t* W, int rows, int K, const float* x, int8_t* xq, float* xd, int N, float* out, int out_stride, cudaStream_t s) {
    const int nblk = N * (K >> 5);
    k_quant_s8_32<<<(nblk + 3) / 4, 128, 0, s>>>(x, nblk, xq, xd);
    constexpr int kRB = 2;
    const int grid = (rows + 4 * kRB - 1) / (4 * kRB);
    switch (N) {
        case 1: k_s8f_dp4a<1, kRB><<<grid, 128, 0, s>>>(W, rows, K, xq, xd, out, out_stride); break;
        case 2: k_s8f_dp4a<2, kRB><<<grid, 128, 0, s>>>(W, rows, K, xq, xd, out, out_stride); break;
        case 3: k_s8f_dp4a<3, kRB><<<grid, 128, 0, s>>>(W, rows, K, xq, xd, out, out_stride); break;
        case 4: k_s8f_dp4a<4, kRB><<<grid, 128, 0, s>>>(W, rows, K, xq, xd, out, out_stride); break;
        case 5: k_s8f_dp4a<5, kRB><<<grid, 128, 0, s>>>(W, rows, K, xq, xd, out, out_stride); break;
        case 6: k_s8f_dp4a<6, kRB><<<grid, 128, 0, s>>>(W, rows, K, xq, xd, out, out_stride); break;
        case 7: k_s8f_dp4a<7, kRB><<<grid, 128, 0, s>>>(W, rows, K, xq, xd, out, out_stride); break;
        default: k_s8f_dp4a<8, kRB><<<grid, 128, 0, s>>>(W, rows, K, xq, xd, out, out_stride); break;
    }
}

void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch_f<1>(W, rows, K, x, out, out_stride, N, s); break;
        case 2: launch_f<2>(W, rows, K, x, out, out_stride, N, s); break;
        case 3: launch_f<3>(W, rows, K, x, out, out_stride, N, s); break;
        case 4: launch_f<4>(W, rows, K, x, out, out_stride, N, s); break;
        case 5: launch_f<5>(W, rows, K, x, out, out_stride, N, s); break;
        case 6: launch_f<6>(W, rows, K, x, out, out_stride, N, s); break;
        case 7: launch_f<7>(W, rows, K, x, out, out_stride, N, s); break;
        case 8: launch_f<8>(W, rows, K, x, out, out_stride, N, s); break;
        case 9: launch_f<9>(W, rows, K, x, out, out_stride, N, s); break;
        case 10: launch_f<10>(W, rows, K, x, out, out_stride, N, s); break;
        case 11: launch_f<11>(W, rows, K, x, out, out_stride, N, s); break;
        case 12: launch_f<12>(W, rows, K, x, out, out_stride, N, s); break;
        case 13: launch_f<13>(W, rows, K, x, out, out_stride, N, s); break;
        case 14: launch_f<14>(W, rows, K, x, out, out_stride, N, s); break;
        case 15: launch_f<15>(W, rows, K, x, out, out_stride, N, s); break;
        case 16: launch_f<16>(W, rows, K, x, out, out_stride, N, s); break;
        default: launch_f<16>(W, rows, K, x, out, out_stride, N, s); break;
    }
}

// Windows of 2..8 tokens: the row-blocked k_s8_nt (RB rows per warp share the activation loads; the arithmetic of every (row, token) is that of k_s8_split / k_s8f_split, so the
// results are bit-identical).  RB per N and form from a microbenchmark on an RTX 5060 Ti (packed: 2 at N = 2, 4 at 3-4 and 7-8, 8 at 5-6; file form: 2, except 1 for the 248K-row head
// at N <= 3); matrices of fewer than 64 rows keep one row per warp (a handful of blocks otherwise).  Head 8192 x 2048 packed at N = 4: 60.3 -> 30.2 us; file form 67.6 -> 41.8 us.
template <int NT, int RB, bool FILE>
void launch_nt(const void* W, const float* ep, int rows, int K, const float* x, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s8_nt<4, NT, RB, FILE><<<(rows + RB - 1) / RB, 128, 0, s>>>(W, ep, rows, K, x, out, out_stride, NT);
    else if (nsb >= 4) k_s8_nt<2, NT, RB, FILE><<<(rows + 2 * RB - 1) / (2 * RB), 128, 0, s>>>(W, ep, rows, K, x, out, out_stride, NT);
    else k_s8_nt<1, NT, RB, FILE><<<(rows + 4 * RB - 1) / (4 * RB), 128, 0, s>>>(W, ep, rows, K, x, out, out_stride, NT);
}
template <int NT, bool FILE>
void win_nt(const void* W, const float* ep, int rows, int K, const float* x, float* out, int out_stride, cudaStream_t s) {
    if (rows < 64 || (FILE && NT <= 3 && rows >= 65536)) { launch_nt<NT, 1, FILE>(W, ep, rows, K, x, out, out_stride, s); return; }
    constexpr int RB = FILE ? 2 : (NT == 2 ? 2 : (NT == 5 || NT == 6) ? 8 : 4);
    launch_nt<NT, RB, FILE>(W, ep, rows, K, x, out, out_stride, s);
}
template <bool FILE>
bool win_dispatch(const void* W, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 2: win_nt<2, FILE>(W, ep, rows, K, x, out, out_stride, s); return true;
        case 3: win_nt<3, FILE>(W, ep, rows, K, x, out, out_stride, s); return true;
        case 4: win_nt<4, FILE>(W, ep, rows, K, x, out, out_stride, s); return true;
        case 5: win_nt<5, FILE>(W, ep, rows, K, x, out, out_stride, s); return true;
        case 6: win_nt<6, FILE>(W, ep, rows, K, x, out, out_stride, s); return true;
        case 7: win_nt<7, FILE>(W, ep, rows, K, x, out, out_stride, s); return true;
        case 8: win_nt<8, FILE>(W, ep, rows, K, x, out, out_stride, s); return true;
        default: return false;
    }
}

bool gemv_s8_win(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return win_dispatch<false>(q, ep, rows, K, x, N, out, out_stride, s);
}
bool gemv_s8f_win(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return win_dispatch<true>(W, nullptr, rows, K, x, N, out, out_stride, s);
}

void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    for (int t0 = 0; t0 < N; t0 += 16) {
        const int nb = N - t0 < 16 ? N - t0 : 16;
        const float* xb = x + static_cast<size_t>(t0) * K;
        float* ob = out + static_cast<size_t>(t0) * out_stride;
        switch (nb) {
            case 1: launch<1>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 2: launch<2>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 3: launch<3>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 4: launch<4>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 5: launch<5>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 6: launch<6>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 7: launch<7>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 8: launch<8>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 9: launch<9>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 10: launch<10>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 11: launch<11>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 12: launch<12>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 13: launch<13>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 14: launch<14>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            case 15: launch<15>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
            default: launch<16>(q, ep, rows, K, xb, ob, out_stride, nb, s); break;
        }
    }
}

void gemv2_swiglu_s8_split(const int8_t* qg, const float* epg, const int8_t* qu, const float* epu, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    for (int t0 = 0; t0 < N; t0 += 16) {
        const int nb = N - t0 < 16 ? N - t0 : 16;
        const float* xb = x + static_cast<size_t>(t0) * K;
        float* ob = out + static_cast<size_t>(t0) * out_stride;
        if (nb == 1) launch_swiglu2<1>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s);
        else if (nb == 2) launch_swiglu2<2>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s);
        else if (nb == 3) launch_swiglu2<3>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s);
        else if (nb == 4) launch_swiglu2<4>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s);
        else if (nb <= 8) launch_swiglu2<8>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s);
        else if (nb <= 12) launch_swiglu2<12>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s);
        else launch_swiglu2<16>(qg, epg, qu, epu, rows, K, xb, ob, out_stride, nb, s);
    }
}

}  // namespace strata::q4lite::gpu
