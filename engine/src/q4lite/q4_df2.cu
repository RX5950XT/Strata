// src/q4lite/q4_df2.cu - see q4_df2.hpp.  Plain CUDA (no tensor cores): the drafter is ~270 M int8 weights and 8 rows, a few hundred microseconds a round.
#include "q4_df2.hpp"
#include "q4_engine.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>

namespace strata::q4lite {

namespace {

constexpr int kHD = 128;          // head dim (the kernels below are written for it)
constexpr int kCtxPiece = 256;    // context rows per pass
constexpr int kTopK = 16;
constexpr int kTopChunk = 4096;   // logits per block of the first top-k stage
constexpr int kAttnSplit = 16;    // split-K partitions for the KV-head-shared attention
constexpr int kAttnTile = 8;      // keys staged into shared memory per step

__device__ __forceinline__ int df2_dp4a(int a, int b, int c) {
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

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("df2: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// y[c][row] (stride ys) = sum_k W[row][k] x[c][k] for the NC columns c0 .. c0 + NC - 1 of x (n columns in all).  W: planar int8 [rows][K] with fp32 scales per 32.
// One warp per row, a lane reads 4 weights at k = 4 lane + 128 i.  K % 128 == 0.
template <int NC>
__global__ void __launch_bounds__(128) k_gemm_q8(const int8_t* __restrict__ q, const float* __restrict__ d, int rows, int K, const float* __restrict__ x, int n, float* __restrict__ y, int ys) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int c0 = blockIdx.y * NC, nc = min(NC, n - c0);
    const int8_t* qr = q + static_cast<size_t>(row) * K;
    const float* dr = d + static_cast<size_t>(row) * (K >> 5);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int k = lane * 4; k < K; k += 128) {
        const int w = *reinterpret_cast<const int*>(qr + k);
        const float s = dr[k >> 5];
        const float w0 = s * static_cast<float>(static_cast<signed char>(w & 0xFF)), w1 = s * static_cast<float>(static_cast<signed char>((w >> 8) & 0xFF));
        const float w2 = s * static_cast<float>(static_cast<signed char>((w >> 16) & 0xFF)), w3 = s * static_cast<float>(static_cast<signed char>((w >> 24) & 0xFF));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc) {
                const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(c0 + c) * K + k);
                acc[c] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[c]))));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_sum(acc[c]);
        if (lane == 0 && c < nc) y[static_cast<size_t>(c0 + c) * ys + row] = v;
    }
}

// Quantise n rows of K floats (K % 32 == 0) to Q8_0 (32-element blocks: int8 xq, fp32 xd).  One warp per 32-block.
__global__ void __launch_bounds__(128) k_quant_q8_32(const float* __restrict__ x, int nblk, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk >= nblk) return;
    const float v = x[static_cast<size_t>(blk) * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    const float sc = am * (1.0f / 127.0f);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    xq[static_cast<size_t>(blk) * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv))));
    if (lane == 0) xd[blk] = sc;
}

// Q8_0 x Q8_0 GEMM via dp4a: RB weight rows per warp share NC activation columns.  K % 256 == 0 uses int2 (8 weights / 2x dp4a per scale).
template <int RB, int NC>
__global__ void __launch_bounds__(128) k_gemm_q8_dp4a(const int8_t* __restrict__ q, const float* __restrict__ d, int rows, int K,
                                                      const int8_t* __restrict__ xq, const float* __restrict__ xd, int n, float* __restrict__ y, int ys) {
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RB;
    if (row0 >= rows) return;
    const int c0 = blockIdx.y * NC, nc = min(NC, n - c0);
    const int nb = K >> 5;
    float acc[RB][NC];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    if ((K & 255) == 0) {
        for (int k = lane * 8; k < K; k += 256) {
            const int kb = k >> 5;
            int2 xv[NC];
            float xs[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    xv[c] = *reinterpret_cast<const int2*>(xq + static_cast<size_t>(c0 + c) * K + k);
                    xs[c] = xd[static_cast<size_t>(c0 + c) * nb + kb];
                }
            }
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                const int2 w = *reinterpret_cast<const int2*>(q + static_cast<size_t>(rr) * K + k);
                const float ws = d[static_cast<size_t>(rr) * nb + kb];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < nc) {
                        int dp = df2_dp4a(w.x, xv[c].x, 0);
                        dp = df2_dp4a(w.y, xv[c].y, dp);
                        acc[r][c] = fmaf(ws * xs[c], static_cast<float>(dp), acc[r][c]);
                    }
                }
            }
        }
    } else {
        for (int k = lane * 4; k < K; k += 128) {
            const int kb = k >> 5;
            int xv[NC];
            float xs[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nc) {
                    xv[c] = *reinterpret_cast<const int*>(xq + static_cast<size_t>(c0 + c) * K + k);
                    xs[c] = xd[static_cast<size_t>(c0 + c) * nb + kb];
                }
            }
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                const int w = *reinterpret_cast<const int*>(q + static_cast<size_t>(rr) * K + k);
                const float ws = d[static_cast<size_t>(rr) * nb + kb];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < nc) {
                        const int dp = df2_dp4a(w, xv[c], 0);
                        acc[r][c] = fmaf(ws * xs[c], static_cast<float>(dp), acc[r][c]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        if (row0 + r < rows) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = warp_sum(acc[r][c]);
                if (lane == 0 && c < nc) y[static_cast<size_t>(c0 + c) * ys + row0 + r] = v;
            }
        }
    }
}

// out[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w   (one block per row)
__global__ void k_rms(const float* __restrict__ x, int H, const float* __restrict__ w, float eps, float* __restrict__ out) {
    __shared__ float red[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * H;
    float* o = out + static_cast<size_t>(blockIdx.x) * H;
    float s = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) s += xr[i] * xr[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / static_cast<float>(H) + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) o[i] = (xr[i] * inv) * w[i];
}

// the grouped dynamic 2-tap convolution over the block rows: out[i][h] = sum_o (base[o][h] + dyn[i][o * G + h / group]) * x[i - o][h]   (x[-1] = 0)
// dyn row stride ds (the kernel projection's [2][ks][G] row; the caller offsets to the prepare or finish half); res != null: out = res + conv
__global__ void k_conv(const float* __restrict__ x, const float* __restrict__ dyn, int ds, const float* __restrict__ base, int H, int group, int ks, int G,
                       const float* __restrict__ res, float* __restrict__ out) {
    const int i = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    float acc = 0.0f;
    for (int o = 0; o < ks; ++o) {
        if (i - o < 0) break;
        const float v = x[static_cast<size_t>(i - o) * H + h];
        acc += base[static_cast<size_t>(o) * H + h] * v;
        acc += dyn[static_cast<size_t>(i) * ds + o * G + h / group] * v;
    }
    out[static_cast<size_t>(i) * H + h] = res ? res[static_cast<size_t>(i) * H + h] + acc : acc;
}

// per (row, head) of 128: optional RMS norm with w, then neox rope at pos[row] (pos == null: no rope).  in [rows][nh][128] -> out (may alias)
__global__ void __launch_bounds__(128) k_norm_rope(const float* in, int nh, const float* __restrict__ w, float eps, const int* __restrict__ pos, const float* __restrict__ inv_freq, float* out) {
    __shared__ float xs[kHD];
    __shared__ float red[4];
    const int r = blockIdx.y, hh = blockIdx.x, d = threadIdx.x;
    const size_t base = (static_cast<size_t>(r) * nh + hh) * kHD;
    float v = in[base + d];
    if (w) {
        float s = warp_sum(v * v);
        if ((d & 31) == 0) red[d >> 5] = s;
        __syncthreads();
        const float tot = red[0] + red[1] + red[2] + red[3];
        v = (v * rsqrtf(tot / static_cast<float>(kHD) + eps)) * w[d];
    }
    if (pos) {
        xs[d] = v;
        __syncthreads();
        const float rot = d < kHD / 2 ? -xs[d + kHD / 2] : xs[d - kHD / 2];
        const float ang = static_cast<float>(pos[r]) * inv_freq[d & (kHD / 2 - 1)];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        v = v * cs + rot * sn;
    }
    out[base + d] = v;
}

// ring writes of n context rows: K/V [n][nkv][128] -> BF16 ring [nkv][kRing][128] at slot pos % kRing
__global__ void k_ring_write(const float* __restrict__ k, const float* __restrict__ v, const int* __restrict__ pos, int nkv, __nv_bfloat16* __restrict__ kr, __nv_bfloat16* __restrict__ vr) {
    const int r = blockIdx.y, hh = blockIdx.x, d = threadIdx.x;
    if (pos[r] < 0) return;   // a masked row of a chained round (rows >= keep)
    const int slot = pos[r] % Q4Df2::kRing;
    const size_t src = (static_cast<size_t>(r) * nkv + hh) * kHD + d, dst = (static_cast<size_t>(hh) * Q4Df2::kRing + slot) * kHD + d;
    kr[dst] = __float2bfloat16(k[src]);
    vr[dst] = __float2bfloat16(v[src]);
}
__global__ void k_ring_tags(const int* __restrict__ pos, int n, int* __restrict__ tag) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n && pos[r] >= 0) tag[pos[r] % Q4Df2::kRing] = pos[r];
}
// a chained round's parameters from the verify window on the device: meta = {anchor, pos, n (= keep), pos0}
__global__ void k_round_meta(const int* __restrict__ keep, const int* __restrict__ am, int p0, int rows, int* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    const int k = max(1, min(keep[0], rows));
    meta[0] = am[k - 1];
    meta[1] = p0 + k;
    meta[2] = k;
    meta[3] = p0;
}
// the context positions of a chained round: rows < meta[2] at meta[3] + i, the others masked (-1)
__global__ void k_ctx_pos(int* __restrict__ p, const int* __restrict__ meta, int rows) {
    const int i = threadIdx.x;
    if (i < rows) p[i] = i < meta[2] ? meta[3] + i : -1;
}
__global__ void k_iota(int* p, int v0, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v0 + i;
}
__global__ void k_iota_dev(int* p, const int* __restrict__ v0_dev, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v0_dev[0] + i;
}

// Fallback attention (general nh / nkv): one block of 256 threads per (h, i), reading BF16 ring.
__global__ void __launch_bounds__(256) k_attn(const float* __restrict__ q, const __nv_bfloat16* __restrict__ kr, const __nv_bfloat16* __restrict__ vr, const int* __restrict__ tag,
                                              const float* __restrict__ kb, const float* __restrict__ vb, int nh, int nkv, const int* __restrict__ s_dev, int win, int causal, float* __restrict__ out) {
    __shared__ float qs[kHD];
    __shared__ float sc[Q4Df2::kRing + Q4Df2::kRows];
    __shared__ float red[8];
    __shared__ float part[2][kHD];
    const int s = s_dev[0];
    const int h = blockIdx.x, i = blockIdx.y, tid = threadIdx.x;
    const int g = h / (nh / nkv);
    if (tid < kHD) qs[tid] = q[(static_cast<size_t>(i) * nh + h) * kHD + tid];
    __syncthreads();
    const int lo = max(0, s + i - win + 1);
    const int nctx = s - lo, nblk = causal ? i + 1 : Q4Df2::kRows, nk = nctx + nblk;
    const float scale = rsqrtf(static_cast<float>(kHD));
    float mx = -INFINITY;
    for (int t = tid; t < nk; t += blockDim.x) {
        float v = -INFINITY;
        if (t < nctx) {
            const int p = lo + t, slot = p % Q4Df2::kRing;
            if (tag[slot] == p) {
                const __nv_bfloat16* kp = kr + (static_cast<size_t>(g) * Q4Df2::kRing + slot) * kHD;
                float a = 0.0f;
#pragma unroll 8
                for (int dd = 0; dd < kHD; dd += 4) {
                    const __nv_bfloat162 k01 = *reinterpret_cast<const __nv_bfloat162*>(kp + dd);
                    const __nv_bfloat162 k23 = *reinterpret_cast<const __nv_bfloat162*>(kp + dd + 2);
                    const float2 f01 = __bfloat1622float2(k01), f23 = __bfloat1622float2(k23);
                    a = fmaf(qs[dd], f01.x, fmaf(qs[dd + 1], f01.y, fmaf(qs[dd + 2], f23.x, fmaf(qs[dd + 3], f23.y, a))));
                }
                v = a * scale;
            }
        } else {
            const float* kp = kb + (static_cast<size_t>(t - nctx) * nkv + g) * kHD;
            float a = 0.0f;
#pragma unroll 8
            for (int dd = 0; dd < kHD; dd += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(kp + dd);
                a = fmaf(qs[dd], kv.x, fmaf(qs[dd + 1], kv.y, fmaf(qs[dd + 2], kv.z, fmaf(qs[dd + 3], kv.w, a))));
            }
            v = a * scale;
        }
        sc[t] = v;
        mx = fmaxf(mx, v);
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int k = 1; k < 8; ++k) mx = fmaxf(mx, red[k]);
    __syncthreads();
    float sum = 0.0f;
    for (int t = tid; t < nk; t += blockDim.x) {
        const float e = sc[t] == -INFINITY ? 0.0f : __expf(sc[t] - mx);
        sc[t] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < 8; ++k) tot += red[k];
    const int d = tid & (kHD - 1), half = tid >> 7;
    float acc = 0.0f;
    for (int t = half; t < nk; t += 2) {
        const float pw = sc[t];
        if (pw == 0.0f) continue;
        const float vv = t < nctx ? __bfloat162float(vr[(static_cast<size_t>(g) * Q4Df2::kRing + (lo + t) % Q4Df2::kRing) * kHD + d])
                                  : vb[(static_cast<size_t>(t - nctx) * nkv + g) * kHD + d];
        acc = fmaf(pw, vv, acc);
    }
    part[half][d] = acc;
    __syncthreads();
    if (tid < kHD) out[(static_cast<size_t>(i) * nh + h) * kHD + tid] = (part[0][tid] + part[1][tid]) / tot;
}

// KV-head-shared Split-K FlashAttention (for GQA ratio nh / nkv == 8, kRows == 8):
// grid (kAttnSplit, nkv, 2), block 256 (8 warps = 8 query heads sharing one KV head g; z = 0..1 handles 4 block rows each -> 32 queries share every BF16 K/V load).
__global__ void __launch_bounds__(256) k_attn_split(const float* __restrict__ q, const __nv_bfloat16* __restrict__ kr, const __nv_bfloat16* __restrict__ vr, const int* __restrict__ tag,
                                                    const float* __restrict__ kb, const float* __restrict__ vb, int nh, int nkv, const int* __restrict__ s_dev, int win, int causal,
                                                    float* __restrict__ att_m, float* __restrict__ att_l, float* __restrict__ att_o) {
    __shared__ __align__(16) __nv_bfloat16 sk[kAttnTile][kHD];
    __shared__ __align__(16) __nv_bfloat16 sv[kAttnTile][kHD];
    __shared__ int s_kpos[kAttnTile];
    const int s = s_dev[0];
    const int sp = blockIdx.x, g = blockIdx.y, i0 = blockIdx.z * 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = g * 8 + warp, d0 = lane * 4;
    const float scale = rsqrtf(static_cast<float>(kHD));
    float qv[4][4], o[4][4], m[4], l[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 qf = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(i0 + r) * nh + h) * kHD + d0);
        qv[r][0] = qf.x * scale; qv[r][1] = qf.y * scale; qv[r][2] = qf.z * scale; qv[r][3] = qf.w * scale;
        o[r][0] = o[r][1] = o[r][2] = o[r][3] = 0.0f;
        m[r] = -INFINITY; l[r] = 0.0f;
    }
    const int lo_min = max(0, s + i0 - win + 1);
    const int nctx_all = max(0, s - lo_min);
    const int nk_all = nctx_all + Q4Df2::kRows;
    const int chunk = (nk_all + kAttnSplit - 1) / kAttnSplit;
    const int t_beg = sp * chunk, t_end = min(nk_all, t_beg + chunk);
    for (int tb = t_beg; tb < t_end; tb += kAttnTile) {
        const int nt = min(kAttnTile, t_end - tb);
        if (warp < nt) {
            const int t = tb + warp;
            if (t < nctx_all) {
                const int p = lo_min + t, slot = p % Q4Df2::kRing;
                if (lane == 0) s_kpos[warp] = (tag[slot] == p) ? p : -1;
                *reinterpret_cast<uint2*>(&sk[warp][d0]) = *reinterpret_cast<const uint2*>(kr + (static_cast<size_t>(g) * Q4Df2::kRing + slot) * kHD + d0);
                *reinterpret_cast<uint2*>(&sv[warp][d0]) = *reinterpret_cast<const uint2*>(vr + (static_cast<size_t>(g) * Q4Df2::kRing + slot) * kHD + d0);
            } else {
                const int j = t - nctx_all;
                if (lane == 0) s_kpos[warp] = s + j;
                const float4 kf = *reinterpret_cast<const float4*>(kb + (static_cast<size_t>(j) * nkv + g) * kHD + d0);
                const float4 vf = *reinterpret_cast<const float4*>(vb + (static_cast<size_t>(j) * nkv + g) * kHD + d0);
                *reinterpret_cast<__nv_bfloat162*>(&sk[warp][d0]) = __floats2bfloat162_rn(kf.x, kf.y);
                *reinterpret_cast<__nv_bfloat162*>(&sk[warp][d0 + 2]) = __floats2bfloat162_rn(kf.z, kf.w);
                *reinterpret_cast<__nv_bfloat162*>(&sv[warp][d0]) = __floats2bfloat162_rn(vf.x, vf.y);
                *reinterpret_cast<__nv_bfloat162*>(&sv[warp][d0 + 2]) = __floats2bfloat162_rn(vf.z, vf.w);
            }
        }
        __syncthreads();
        for (int tk = 0; tk < nt; ++tk) {
            const int kp = s_kpos[tk];
            if (kp < 0) continue;
            const float2 kf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sk[tk][d0]));
            const float2 kf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sk[tk][d0 + 2]));
            const float2 vf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv[tk][d0]));
            const float2 vf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv[tk][d0 + 2]));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = i0 + r;
                const bool ok = (kp < s) ? (kp >= s + row - win + 1) : (!causal || (kp - s) <= row);
                if (!ok) continue;
                float sc = fmaf(qv[r][0], kf01.x, fmaf(qv[r][1], kf01.y, fmaf(qv[r][2], kf23.x, qv[r][3] * kf23.y)));
                sc = warp_sum(sc);
                const float mn = fmaxf(m[r], sc);
                const float alpha = (m[r] == -INFINITY) ? 0.0f : __expf(m[r] - mn);
                const float beta = __expf(sc - mn);
                l[r] = fmaf(l[r], alpha, beta);
                m[r] = mn;
                o[r][0] = fmaf(o[r][0], alpha, beta * vf01.x);
                o[r][1] = fmaf(o[r][1], alpha, beta * vf01.y);
                o[r][2] = fmaf(o[r][2], alpha, beta * vf23.x);
                o[r][3] = fmaf(o[r][3], alpha, beta * vf23.y);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = (sp * Q4Df2::kRows + (i0 + r)) * nh + h;
        if (lane == 0) { att_m[idx] = m[r]; att_l[idx] = l[r]; }
        *reinterpret_cast<float4*>(att_o + static_cast<size_t>(idx) * kHD + d0) = make_float4(o[r][0], o[r][1], o[r][2], o[r][3]);
    }
}

__global__ void __launch_bounds__(128) k_attn_merge(const float* __restrict__ att_m, const float* __restrict__ att_l, const float* __restrict__ att_o, int nh, float* __restrict__ out) {
    const int h = blockIdx.x, i = blockIdx.y, d = threadIdx.x;
    float mx = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < kAttnSplit; ++sp) {
        const float m = att_m[(sp * Q4Df2::kRows + i) * nh + h];
        mx = fmaxf(mx, m);
    }
    float tot = 0.0f, acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kAttnSplit; ++sp) {
        const int idx = (sp * Q4Df2::kRows + i) * nh + h;
        const float m = att_m[idx];
        if (m == -INFINITY) continue;
        const float w = __expf(m - mx);
        tot = fmaf(w, att_l[idx], tot);
        acc = fmaf(w, att_o[static_cast<size_t>(idx) * kHD + d], acc);
    }
    out[(static_cast<size_t>(i) * nh + h) * kHD + d] = tot > 0.0f ? (acc / tot) : 0.0f;
}

__global__ void k_silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float x = g[i]; o[i] = (x / (1.0f + __expf(-x))) * u[i]; }
}
__global__ void k_bcast_rows(const float* __restrict__ src, int H, int rows, float* __restrict__ dst) {   // dst rows 0..rows-1 = src
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h < H) for (int r = 0; r < rows; ++r) dst[static_cast<size_t>(r) * H + h] = src[h];
}

// top-16 per row, stage 1: block (chunk, row) keeps the 16 largest of its kTopChunk logits (repeated argmax over shared memory)
__global__ void __launch_bounds__(256) k_topk_part(const float* __restrict__ lg, int V, int nchunk, float* __restrict__ cval, int* __restrict__ cidx) {
    __shared__ float v[kTopChunk];
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const int base = ch * kTopChunk;
    const float* row = lg + static_cast<size_t>(r) * V;
    for (int t = tid; t < kTopChunk; t += blockDim.x) v[t] = base + t < V ? row[base + t] : -INFINITY;
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        float best = -INFINITY;
        int bix = 0x7FFFFFFF;
        for (int t = tid; t < kTopChunk; t += blockDim.x)
            if (v[t] > best || (v[t] == best && t < bix)) { best = v[t]; bix = t; }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bix, o);
            if (ov > best || (ov == best && oi < bix)) { best = ov; bix = oi; }
        }
        if ((tid & 31) == 0) { bv[tid >> 5] = best; bi[tid >> 5] = bix; }
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < 8; ++w) if (bv[w] > bv[0] || (bv[w] == bv[0] && bi[w] < bi[0])) { bv[0] = bv[w]; bi[0] = bi[w]; }
            const size_t o = (static_cast<size_t>(r) * nchunk + ch) * kTopK + k;
            cval[o] = bv[0];
            cidx[o] = bi[0] < kTopChunk ? base + bi[0] : 0;
            if (bi[0] < kTopChunk) v[bi[0]] = -INFINITY;
        }
        __syncthreads();
    }
}
// stage 2: one block per row merges the nchunk * 16 candidates into the row's 16 (value, token)
__global__ void __launch_bounds__(256) k_topk_merge(const float* __restrict__ cval, const int* __restrict__ cidx, int nchunk, float* __restrict__ uval, int* __restrict__ utok) {
    extern __shared__ float sv[];
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int r = blockIdx.x, tid = threadIdx.x, n = nchunk * kTopK;
    for (int t = tid; t < n; t += blockDim.x) sv[t] = cval[static_cast<size_t>(r) * n + t];
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        float best = -INFINITY;
        int bix = 0x7FFFFFFF;
        for (int t = tid; t < n; t += blockDim.x)
            if (sv[t] > best || (sv[t] == best && t < bix)) { best = sv[t]; bix = t; }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bix, o);
            if (ov > best || (ov == best && oi < bix)) { best = ov; bix = oi; }
        }
        if ((tid & 31) == 0) { bv[tid >> 5] = best; bi[tid >> 5] = bix; }
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < 8; ++w) if (bv[w] > bv[0] || (bv[w] == bv[0] && bi[w] < bi[0])) { bv[0] = bv[w]; bi[0] = bi[w]; }
            const int j = bi[0] < n ? bi[0] : 0;
            uval[r * kTopK + k] = bv[0];
            utok[r * kTopK + k] = cidx[static_cast<size_t>(r) * n + j];
            sv[j] = -INFINITY;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

// the selector's walk: row i's candidate j scores unary[i][j] + B[cand] . (A[pred] * hp[i]); the pick is the first maximum, pred <- the pick.  One block, 16 warps (one per candidate).
__global__ void __launch_bounds__(512) k_select(const float* __restrict__ uval, const int* __restrict__ utok, const float* __restrict__ hp, int rank, const uint16_t* __restrict__ A,
                                                const uint16_t* __restrict__ B, const int* __restrict__ anchor_dev, int nrow, int* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ float sc[kTopK];
    __shared__ int s_pred;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) s_pred = anchor_dev[0];
    __syncthreads();
    for (int i = 0; i < nrow; ++i) {
        const int pred = s_pred;
        const int cand = utok[i * kTopK + w];
        const uint16_t* a = A + static_cast<size_t>(pred) * rank;
        const uint16_t* b = B + static_cast<size_t>(cand) * rank;
        const float* hpi = hp + static_cast<size_t>(i) * rank;
        float acc = 0.0f;
        for (int r = lane; r < rank; r += 32) acc = fmaf(bf16f(b[r]), bf16f(a[r]) * hpi[r], acc);
        acc = warp_sum(acc);
        if (lane == 0) sc[w] = uval[i * kTopK + w] + acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            int j = 0;
            for (int k = 1; k < kTopK; ++k) if (sc[k] > sc[j]) j = k;
            float z = 0.0f;
            for (int k = 0; k < kTopK; ++k) z += __expf(sc[k] - sc[j]);
            out_tok[i] = utok[i * kTopK + j];
            out_prob[i] = 1.0f / z;
            s_pred = out_tok[i];
        }
        __syncthreads();
    }
}

struct Q8M {
    int8_t* q = nullptr;
    float* d = nullptr;
    int rows = 0, cols = 0;
};

}  // namespace

struct Q4Df2::Impl {
    // config
    int H = 2048, L = 5, NH = 16, NKV = 2, HD = 128, I = 6144, win = 2048, group = 16, ks = 2, mask = 0, rank = 256, topk = 16, vocab = 0, G = 128;
    float theta = 1e7f, eps = 1e-6f;
    bool causal = true;   // the pack's config says is_causal; measured 2.95 vs 2.89 tokens a round over four prompts (Compact).  STRATA_DF2_CAUSAL=0: block-bidirectional
    std::vector<int> taps;
    // weights
    Q8M fc, hp;
    struct Layer { Q8M q, k, v, o, gate, up, down, akp, mkp; float *in_ln = nullptr, *post_ln = nullptr, *q_norm = nullptr, *k_norm = nullptr, *abase = nullptr, *mbase = nullptr; };
    std::vector<Layer> layers;
    float *hidden_norm = nullptr, *norm = nullptr, *inv_freq = nullptr;
    uint16_t *cbA = nullptr, *cbB = nullptr;
    std::vector<void*> owned;
    uint64_t bytes = 0;
    // target
    Q4Engine* eng = nullptr;
    cudaStream_t s = nullptr;
    // ring (BF16)
    std::vector<__nv_bfloat16*> kr, vr;
    int* tag = nullptr;
    int hi = 0;
    // scratch
    float *c_fc = nullptr, *c_h = nullptr, *c_k = nullptr, *c_v = nullptr;
    int* c_pos = nullptr;
    float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr, *qb = nullptr, *kb = nullptr, *vb = nullptr, *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *act = nullptr;
    float *mlp = nullptr, *fin = nullptr, *xr = nullptr, *lg = nullptr, *cval = nullptr, *uval = nullptr, *hpv = nullptr, *emb_mask = nullptr, *tmp = nullptr, *d_prob = nullptr;
    float *att_m = nullptr, *att_l = nullptr, *att_o = nullptr, *xd = nullptr;
    int8_t* xq = nullptr;
    int *b_pos = nullptr, *cidx = nullptr, *utok = nullptr, *d_tok = nullptr, *d_meta = nullptr;
    int *h_tok = nullptr, *h_meta = nullptr;
    float* h_prob = nullptr;
    int nchunk = 0;
    bool use_dp4a = true, use_head_dp4a = true, use_graph = true;
    cudaGraphExec_t draft_g = nullptr;
    int draft_g_nd = 0, draft_g_state = 0;   // 0: warmup, 1: capture, 2: launch
    cudaGraphExec_t chain_g = nullptr;       // chained rounds: context (kRows masked rows) + draft in one graph
    int chain_g_nd = 0, chain_g_state = 0;
    const float* chain_taps = nullptr;

    template <typename T>
    bool dalloc(T** p, size_t count, std::string& err) {
        const size_t b = count * sizeof(T);
        if (!ck(cudaMalloc(reinterpret_cast<void**>(p), b), "cudaMalloc", err)) return false;
        owned.push_back(*p);
        bytes += b;
        return true;
    }
    void quant_x(const float* x, int n, int K, cudaStream_t st) const {
        const int nblk = n * (K >> 5);
        k_quant_q8_32<<<(nblk + 3) / 4, 128, 0, st>>>(x, nblk, xq, xd);
    }
    void gemm_q(const Q8M& m, int n, float* y, cudaStream_t st) const {
        if (m.rows >= 1024) {
            const dim3 grid((m.rows + 15) / 16, (n + 7) / 8);
            k_gemm_q8_dp4a<4, 8><<<grid, 128, 0, st>>>(m.q, m.d, m.rows, m.cols, xq, xd, n, y, m.rows);
        } else {
            const dim3 grid((m.rows + 3) / 4, (n + 7) / 8);
            k_gemm_q8_dp4a<1, 8><<<grid, 128, 0, st>>>(m.q, m.d, m.rows, m.cols, xq, xd, n, y, m.rows);
        }
    }
    void gemm(const Q8M& m, const float* x, int n, float* y, cudaStream_t st) const {
        if (use_dp4a) {
            quant_x(x, n, m.cols, st);
            gemm_q(m, n, y, st);
        } else {
            const dim3 grid((m.rows + 3) / 4, (n + 7) / 8);
            k_gemm_q8<8><<<grid, 128, 0, st>>>(m.q, m.d, m.rows, m.cols, x, n, y, m.rows);
        }
    }
    // m rows of taps at the positions in c_pos (already set; a negative position is a masked row) -> the ring
    void ctx_body(const float* taps_dev, int m, cudaStream_t st) const {
        gemm(fc, taps_dev, m, c_fc, st);
        k_rms<<<m, 256, 0, st>>>(c_fc, H, hidden_norm, eps, c_h);
        if (use_dp4a) quant_x(c_h, m, H, st);
        for (int l = 0; l < L; ++l) {
            const Layer& y = layers[l];
            if (use_dp4a) {
                gemm_q(y.k, m, c_k, st);
                gemm_q(y.v, m, c_v, st);
            } else {
                gemm(y.k, c_h, m, c_k, st);
                gemm(y.v, c_h, m, c_v, st);
            }
            k_norm_rope<<<dim3(NKV, m), kHD, 0, st>>>(c_k, NKV, y.k_norm, eps, c_pos, inv_freq, c_k);
            k_ring_write<<<dim3(NKV, m), kHD, 0, st>>>(c_k, c_v, c_pos, NKV, kr[l], vr[l]);
        }
        k_ring_tags<<<(m + 127) / 128, 128, 0, st>>>(c_pos, m, tag);
    }
    void draft_body(cudaStream_t st, int ndraft, bool dev_embed);
    bool run_graph(cudaGraphExec_t& g, int& g_nd, int& g_state, int ndraft, const std::function<void(cudaStream_t)>& body, std::string& err);
    long* builds = nullptr;   // Q4Df2::graph_builds
    ~Impl() {
        if (chain_g) cudaGraphExecDestroy(chain_g);
        if (draft_g) cudaGraphExecDestroy(draft_g);
        for (void* p : owned) cudaFree(p);
        if (h_tok) cudaFreeHost(h_tok);
        if (h_prob) cudaFreeHost(h_prob);
        if (h_meta) cudaFreeHost(h_meta);
    }
};

Q4Df2::Q4Df2() : p_(new Impl) { p_->builds = &graph_builds; }
Q4Df2::~Q4Df2() = default;
const std::vector<int>& Q4Df2::target_layers() const { return p_->taps; }
int Q4Df2::ctx_hi() const { return p_->hi; }
uint64_t Q4Df2::bytes() const { return p_->bytes; }

bool Q4Df2::load(const std::string& path, std::string& err) {
    Impl& P = *p_;
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "df2: cannot open " + path; return false; }
    char magic[4];
    uint32_t ver = 0, ilen = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&ilen), 4);
    if (!f || std::memcmp(magic, "DF2P", 4) != 0 || ver != 1 || ilen > (64u << 20)) { err = "df2: " + path + " is not a DF2P v1 pack"; return false; }
    std::string index(ilen, '\0');
    f.read(&index[0], ilen);
    const uint64_t base = 12ull + ilen;
    struct T { std::string dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    std::map<std::string, T> ts;
    std::map<std::string, std::string> cfg;
    std::istringstream is(index);
    std::string line;
    while (std::getline(is, line)) {
        std::istringstream ls(line);
        std::string kind;
        ls >> kind;
        if (kind == "cfg") { std::string k, v; ls >> k >> v; cfg[k] = v; }
        else if (kind == "t") { std::string n; T t; ls >> n >> t.dtype >> t.rows >> t.cols >> t.off >> t.bytes; ts[n] = t; }
        else if (kind == "end") break;
    }
    auto ci = [&](const char* k, int def) { auto it = cfg.find(k); return it == cfg.end() ? def : std::atoi(it->second.c_str()); };
    P.H = ci("hidden", 0); P.L = ci("layers", 0); P.NH = ci("heads", 0); P.NKV = ci("kv_heads", 0); P.HD = ci("head_dim", 0); P.I = ci("inter", 0);
    P.win = ci("window", 2048); P.group = ci("conv_group", 16); P.ks = ci("conv_kernel", 2); P.mask = ci("mask_token", -1); P.rank = ci("rank", 256);
    P.topk = ci("top_k", 16); P.vocab = ci("vocab", 0);
    if (cfg.count("rope_theta")) P.theta = static_cast<float>(std::atof(cfg["rope_theta"].c_str()));
    if (cfg.count("eps")) P.eps = static_cast<float>(std::atof(cfg["eps"].c_str()));
    P.taps.clear();
    if (cfg.count("taps")) { std::istringstream tsr(cfg["taps"]); std::string x; while (std::getline(tsr, x, ',')) P.taps.push_back(std::atoi(x.c_str())); }
    if (P.HD != kHD || P.NH % P.NKV != 0 || P.H % 128 != 0 || P.I % 128 != 0 || P.H % P.group != 0 || P.topk != kTopK || P.rank % 32 != 0 || P.ks < 1 || P.ks > 4 ||
        P.win > kRing || P.taps.empty() || P.mask < 0 || P.vocab <= 0 || static_cast<int>(P.taps.size()) * P.H % 128 != 0) {
        err = "df2: the pack's geometry is not supported (head_dim 128, top_k 16, window <= 2048 needed)";
        return false;
    }
    P.G = P.H / P.group;
    if (const char* e = std::getenv("STRATA_DF2_CAUSAL")) P.causal = e[0] == '1';
    if (const char* e = std::getenv("STRATA_DF2_DP4A")) P.use_dp4a = e[0] != '0';
    if (const char* e = std::getenv("STRATA_DF2_HEAD_DP4A")) P.use_head_dp4a = e[0] != '0';
    if (const char* e = std::getenv("STRATA_DF2_GRAPH")) P.use_graph = e[0] != '0';
    std::vector<char> buf;
    auto read_raw = [&](const std::string& name, const char* dtype, int64_t rows, int64_t cols) -> const T* {
        auto it = ts.find(name);
        if (it == ts.end()) { err = "df2: the pack has no " + name; return nullptr; }
        const T& t = it->second;
        if (t.dtype != dtype || (rows >= 0 && t.rows != rows) || (cols >= 0 && t.cols != cols)) { err = "df2: " + name + " has an unexpected type or shape"; return nullptr; }
        buf.resize(t.bytes);
        f.seekg(static_cast<std::streamoff>(base + t.off));
        f.read(buf.data(), static_cast<std::streamsize>(t.bytes));
        if (!f) { err = "df2: " + path + " is shorter than its index (" + name + ")"; return nullptr; }
        return &t;
    };
    auto mat = [&](const std::string& name, int rows, int cols, Q8M& m) -> bool {
        const T* t = read_raw(name, "q8_0", rows, cols);
        if (!t) return false;
        if (cols % 128 != 0 || t->bytes != static_cast<uint64_t>(rows) * (cols / 32) * 34) { err = "df2: " + name + ": bad Q8_0 size"; return false; }
        std::vector<int8_t> q(static_cast<size_t>(rows) * cols);
        std::vector<float> d(static_cast<size_t>(rows) * (cols / 32));
        const uint8_t* src = reinterpret_cast<const uint8_t*>(buf.data());
        for (size_t b = 0; b < d.size(); ++b) {
            uint16_t hb;
            std::memcpy(&hb, src + b * 34, 2);
            d[b] = __half2float(__ushort_as_half(hb));
            std::memcpy(q.data() + b * 32, src + b * 34 + 2, 32);
        }
        m.rows = rows; m.cols = cols;
        return P.dalloc(&m.q, q.size(), err) && P.dalloc(&m.d, d.size(), err) &&
               ck(cudaMemcpy(m.q, q.data(), q.size(), cudaMemcpyHostToDevice), "weights H2D", err) &&
               ck(cudaMemcpy(m.d, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice), "scales H2D", err);
    };
    auto vec = [&](const std::string& name, int64_t count, float** out) -> bool {
        const T* t = read_raw(name, "f32", -1, -1);
        if (!t) return false;
        if (static_cast<int64_t>(t->bytes) != count * 4) { err = "df2: " + name + ": bad size"; return false; }
        return P.dalloc(out, static_cast<size_t>(count), err) && ck(cudaMemcpy(*out, buf.data(), t->bytes, cudaMemcpyHostToDevice), "vector H2D", err);
    };
    const int TH = static_cast<int>(P.taps.size()) * P.H, QO = P.NH * P.HD, KO = P.NKV * P.HD;
    if (!mat("fc.weight", P.H, TH, P.fc) || !vec("hidden_norm.weight", P.H, &P.hidden_norm) || !vec("norm.weight", P.H, &P.norm)) return false;
    P.layers.assign(P.L, {});
    for (int l = 0; l < P.L; ++l) {
        Impl::Layer& y = P.layers[l];
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!mat(p + "self_attn.q_proj.weight", QO, P.H, y.q) || !mat(p + "self_attn.k_proj.weight", KO, P.H, y.k) || !mat(p + "self_attn.v_proj.weight", KO, P.H, y.v) ||
            !mat(p + "self_attn.o_proj.weight", P.H, QO, y.o) || !mat(p + "mlp.gate_proj.weight", P.I, P.H, y.gate) || !mat(p + "mlp.up_proj.weight", P.I, P.H, y.up) ||
            !mat(p + "mlp.down_proj.weight", P.H, P.I, y.down) || !mat(p + "attention_conv.kernel_projection.weight", 2 * P.ks * P.G, P.H, y.akp) ||
            !mat(p + "mlp_conv.kernel_projection.weight", 2 * P.ks * P.G, P.H, y.mkp) || !vec(p + "input_layernorm.weight", P.H, &y.in_ln) ||
            !vec(p + "post_attention_layernorm.weight", P.H, &y.post_ln) || !vec(p + "self_attn.q_norm.weight", P.HD, &y.q_norm) ||
            !vec(p + "self_attn.k_norm.weight", P.HD, &y.k_norm) || !vec(p + "attention_conv.base_kernel", 2LL * P.ks * P.H, &y.abase) ||
            !vec(p + "mlp_conv.base_kernel", 2LL * P.ks * P.H, &y.mbase))
            return false;
    }
    if (!mat("candidate_selector.hidden_projection.weight", P.rank, P.H, P.hp)) return false;
    for (int which = 0; which < 2; ++which) {
        const std::string n = which == 0 ? "candidate_selector.predecessor_codebook" : "candidate_selector.successor_codebook";
        const T* t = read_raw(n, "bf16", P.vocab, P.rank);
        if (!t) return false;
        uint16_t** dst = which == 0 ? &P.cbA : &P.cbB;
        if (!P.dalloc(dst, static_cast<size_t>(t->bytes / 2), err) || !ck(cudaMemcpy(*dst, buf.data(), t->bytes, cudaMemcpyHostToDevice), "codebook H2D", err)) return false;
    }
    std::vector<float> inv(P.HD / 2);
    for (int i = 0; i < P.HD / 2; ++i) inv[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(P.theta), (2.0 * i) / P.HD));
    if (!P.dalloc(&P.inv_freq, inv.size(), err) || !ck(cudaMemcpy(P.inv_freq, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice), "rope H2D", err)) return false;
    // the ring
    P.kr.assign(P.L, nullptr);
    P.vr.assign(P.L, nullptr);
    for (int l = 0; l < P.L; ++l)
        if (!P.dalloc(&P.kr[l], static_cast<size_t>(P.NKV) * kRing * P.HD, err) || !P.dalloc(&P.vr[l], static_cast<size_t>(P.NKV) * kRing * P.HD, err)) return false;
    if (!P.dalloc(&P.tag, kRing, err)) return false;
    reset();
    return true;
}

bool Q4Df2::bind(Q4Engine& eng, std::string& err) {
    Impl& P = *p_;
    if (eng.vocab() != P.vocab) { err = "df2: the pack's vocabulary (" + std::to_string(P.vocab) + ") is not the model's (" + std::to_string(eng.vocab()) + ")"; return false; }
    P.eng = &eng;
    P.s = eng.stream();
    std::vector<int> layers;
    for (int t : P.taps) layers.push_back(t + 1);   // block input: the input of the layer after the target id
    const int cap = std::max(16, std::min(eng.opt.max_tokens, kRing));
    if (!eng.set_taps(layers, cap, err)) return false;
    const int H = P.H, R = kRows, TH = static_cast<int>(P.taps.size()) * H, QO = P.NH * P.HD, KO = P.NKV * P.HD;
    P.nchunk = (P.vocab + kTopChunk - 1) / kTopChunk;
    const size_t qmax = std::max(static_cast<size_t>(kCtxPiece) * TH, static_cast<size_t>(R) * std::max(P.I, P.H));
    const bool ok = P.dalloc(&P.c_fc, static_cast<size_t>(kCtxPiece) * H, err) && P.dalloc(&P.c_h, static_cast<size_t>(kCtxPiece) * H, err) &&
                    P.dalloc(&P.c_k, static_cast<size_t>(kCtxPiece) * KO, err) && P.dalloc(&P.c_v, static_cast<size_t>(kCtxPiece) * KO, err) && P.dalloc(&P.c_pos, kCtxPiece, err) &&
                    P.dalloc(&P.h, static_cast<size_t>(R) * H, err) && P.dalloc(&P.xn, static_cast<size_t>(R) * H, err) && P.dalloc(&P.xc, static_cast<size_t>(R) * H, err) &&
                    P.dalloc(&P.dyn, static_cast<size_t>(R) * 2 * P.ks * P.G, err) && P.dalloc(&P.qb, static_cast<size_t>(R) * QO, err) && P.dalloc(&P.kb, static_cast<size_t>(R) * KO, err) &&
                    P.dalloc(&P.vb, static_cast<size_t>(R) * KO, err) && P.dalloc(&P.ao, static_cast<size_t>(R) * QO, err) && P.dalloc(&P.o, static_cast<size_t>(R) * H, err) &&
                    P.dalloc(&P.gate, static_cast<size_t>(R) * P.I, err) && P.dalloc(&P.up, static_cast<size_t>(R) * P.I, err) && P.dalloc(&P.act, static_cast<size_t>(R) * P.I, err) &&
                    P.dalloc(&P.mlp, static_cast<size_t>(R) * H, err) && P.dalloc(&P.fin, static_cast<size_t>(R) * H, err) && P.dalloc(&P.xr, static_cast<size_t>(R) * H, err) &&
                    P.dalloc(&P.tmp, static_cast<size_t>(R) * H, err) && P.dalloc(&P.emb_mask, H, err) && P.dalloc(&P.lg, static_cast<size_t>(kDrafts) * P.vocab, err) &&
                    P.dalloc(&P.cval, static_cast<size_t>(kDrafts) * P.nchunk * kTopK, err) && P.dalloc(&P.cidx, static_cast<size_t>(kDrafts) * P.nchunk * kTopK, err) &&
                    P.dalloc(&P.uval, kDrafts * kTopK, err) && P.dalloc(&P.utok, kDrafts * kTopK, err) && P.dalloc(&P.hpv, static_cast<size_t>(kDrafts) * P.rank, err) &&
                    P.dalloc(&P.att_m, static_cast<size_t>(kAttnSplit) * R * P.NH, err) && P.dalloc(&P.att_l, static_cast<size_t>(kAttnSplit) * R * P.NH, err) &&
                    P.dalloc(&P.att_o, static_cast<size_t>(kAttnSplit) * R * P.NH * kHD, err) && P.dalloc(&P.xq, qmax, err) && P.dalloc(&P.xd, qmax >> 5, err) &&
                    P.dalloc(&P.b_pos, R, err) && P.dalloc(&P.d_tok, kDrafts, err) && P.dalloc(&P.d_prob, kDrafts, err) && P.dalloc(&P.d_meta, 4, err) &&
                    ck(cudaMallocHost(reinterpret_cast<void**>(&P.h_tok), kDrafts * sizeof(int)), "pinned", err) &&
                    ck(cudaMallocHost(reinterpret_cast<void**>(&P.h_prob), kDrafts * sizeof(float)), "pinned", err) &&
                    ck(cudaMallocHost(reinterpret_cast<void**>(&P.h_meta), 4 * sizeof(int)), "pinned", err);
    if (!ok) return false;
    (void)TH;
    // the mask token's embedding, once
    if (!eng.embed_rows(&P.mask, 1, P.tmp, P.emb_mask, P.s, err)) return false;
    return ck(cudaStreamSynchronize(P.s), "bind", err);
}

void Q4Df2::reset() {
    Impl& P = *p_;
    if (P.tag) cudaMemsetAsync(P.tag, 0xFF, kRing * sizeof(int), P.s);   // -1: no row
    P.hi = 0;
}

size_t Q4Df2::ring_bytes() const {
    const Impl& P = *p_;
    return sizeof(int) + kRing * sizeof(int) + static_cast<size_t>(P.L) * 2 * P.NKV * kRing * P.HD * sizeof(__nv_bfloat16);
}

bool Q4Df2::ring_copy(uint8_t* host, bool save, std::string& err) {
    Impl& P = *p_;
    if (save) std::memcpy(host, &P.hi, sizeof P.hi);
    else std::memcpy(&P.hi, host, sizeof P.hi);
    host += sizeof P.hi;
    const auto copy = [&](void* dev, size_t b) {
        const bool ok = ck(cudaMemcpyAsync(save ? static_cast<void*>(host) : dev, save ? dev : static_cast<void*>(host), b, save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, P.s), "ring copy", err);
        host += b;
        return ok;
    };
    if (!copy(P.tag, kRing * sizeof(int))) return false;
    const size_t b = static_cast<size_t>(P.NKV) * kRing * P.HD * sizeof(__nv_bfloat16);
    for (int l = 0; l < P.L; ++l)
        if (!copy(P.kr[l], b) || !copy(P.vr[l], b)) return false;
    return ck(cudaStreamSynchronize(P.s), "ring copy", err);
}

bool Q4Df2::context(const float* taps_dev, int n, int pos0, std::string& err) {
    Impl& P = *p_;
    if (n <= 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const int H = P.H, TH = static_cast<int>(P.taps.size()) * H, KO = P.NKV * P.HD;
    cudaStream_t s = P.s;
    for (int r0 = 0; r0 < n; r0 += kCtxPiece) {
        const int m = std::min(kCtxPiece, n - r0);
        k_iota<<<(m + 127) / 128, 128, 0, s>>>(P.c_pos, pos0 + r0, m);
        P.ctx_body(taps_dev + static_cast<size_t>(r0) * TH, m, s);
    }
    (void)KO;
    if (!ck(cudaGetLastError(), "context launch", err)) return false;
    P.hi = std::max(P.hi, pos0 + n);
    ctx_rows += n;
    ms_ctx += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Df2::draft(int anchor, int pos, int ndraft, int* drafts, float* probs, std::string& err) {
    Impl& P = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    ndraft = std::max(1, std::min(ndraft, kDrafts));
    cudaStream_t s = P.s;
    P.h_meta[0] = anchor;
    P.h_meta[1] = pos;
    if (!ck(cudaMemcpyAsync(P.d_meta, P.h_meta, 2 * sizeof(int), cudaMemcpyHostToDevice, s), "meta H2D", err)) return false;
    if (!P.eng->embed_one_stage(anchor, s, err)) return false;
    if (!P.run_graph(P.draft_g, P.draft_g_nd, P.draft_g_state, ndraft, [&](cudaStream_t st) { P.draft_body(st, ndraft, false); }, err)) return false;
    if (!ck(cudaGetLastError(), "draft launch", err)) return false;
    if (!ck(cudaMemcpyAsync(P.h_tok, P.d_tok, ndraft * sizeof(int), cudaMemcpyDeviceToHost, s), "drafts D2H", err) ||
        !ck(cudaMemcpyAsync(P.h_prob, P.d_prob, ndraft * sizeof(float), cudaMemcpyDeviceToHost, s), "probs D2H", err) || !ck(cudaStreamSynchronize(s), "draft", err))
        return false;
    for (int j = 0; j < ndraft; ++j) { drafts[j] = P.h_tok[j]; if (probs) probs[j] = P.h_prob[j]; }
    ++rounds;
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void Q4Df2::Impl::draft_body(cudaStream_t st, int ndraft, bool dev_embed) {
    const int R = kRows, QO = NH * HD, DS = 2 * ks * G;
    (void)QO;
    if (dev_embed) eng->embed_one_dev(d_meta, tmp, h, st);   // the anchor id is on the device (meta[0])
    else eng->embed_one_staged(tmp, h, st);
    k_bcast_rows<<<(H + 255) / 256, 256, 0, st>>>(emb_mask, H, R - 1, h + H);
    k_iota_dev<<<1, 32, 0, st>>>(b_pos, d_meta + 1, R);
    for (int l = 0; l < L; ++l) {
        const Impl::Layer& y = layers[l];
        // attention half
        k_rms<<<R, 256, 0, st>>>(h, H, y.in_ln, eps, xn);
        gemm(y.akp, xn, R, dyn, st);
        k_conv<<<dim3((H + 255) / 256, R), 256, 0, st>>>(xn, dyn, DS, y.abase, H, group, ks, G, nullptr, xc);
        if (use_dp4a) {
            quant_x(xc, R, H, st);
            gemm_q(y.q, R, qb, st);
            gemm_q(y.k, R, kb, st);
            gemm_q(y.v, R, vb, st);
        } else {
            gemm(y.q, xc, R, qb, st);
            gemm(y.k, xc, R, kb, st);
            gemm(y.v, xc, R, vb, st);
        }
        k_norm_rope<<<dim3(NH, R), kHD, 0, st>>>(qb, NH, y.q_norm, eps, b_pos, inv_freq, qb);
        k_norm_rope<<<dim3(NKV, R), kHD, 0, st>>>(kb, NKV, y.k_norm, eps, b_pos, inv_freq, kb);
        if (NH / NKV == 8 && R == 8) {
            k_attn_split<<<dim3(kAttnSplit, NKV, 2), 256, 0, st>>>(qb, kr[l], vr[l], tag, kb, vb, NH, NKV, d_meta + 1, win, causal ? 1 : 0, att_m, att_l, att_o);
            k_attn_merge<<<dim3(NH, R), kHD, 0, st>>>(att_m, att_l, att_o, NH, ao);
        } else {
            k_attn<<<dim3(NH, R), 256, 0, st>>>(qb, kr[l], vr[l], tag, kb, vb, NH, NKV, d_meta + 1, win, causal ? 1 : 0, ao);
        }
        gemm(y.o, ao, R, o, st);
        k_conv<<<dim3((H + 255) / 256, R), 256, 0, st>>>(o, dyn + ks * G, DS, y.abase + static_cast<size_t>(ks) * H, H, group, ks, G, h, h);
        // MLP half
        k_rms<<<R, 256, 0, st>>>(h, H, y.post_ln, eps, xn);
        gemm(y.mkp, xn, R, dyn, st);
        k_conv<<<dim3((H + 255) / 256, R), 256, 0, st>>>(xn, dyn, DS, y.mbase, H, group, ks, G, nullptr, xc);
        if (use_dp4a) {
            quant_x(xc, R, H, st);
            gemm_q(y.gate, R, gate, st);
            gemm_q(y.up, R, up, st);
        } else {
            gemm(y.gate, xc, R, gate, st);
            gemm(y.up, xc, R, up, st);
        }
        k_silu_mul<<<(R * I + 255) / 256, 256, 0, st>>>(gate, up, act, R * I);
        gemm(y.down, act, R, mlp, st);
        k_conv<<<dim3((H + 255) / 256, R), 256, 0, st>>>(mlp, dyn + ks * G, DS, y.mbase + static_cast<size_t>(ks) * H, H, group, ks, G, h, h);
    }
    // final norm of rows 1 .. ndraft, the target's head, top-16, the selector
    k_rms<<<ndraft, 256, 0, st>>>(h + H, H, norm, eps, fin);
    if (use_head_dp4a) eng->head_logits_dp4a(fin, ndraft, xr, xq, xd, lg, st);
    else eng->head_logits(fin, ndraft, xr, lg, st);
    k_topk_part<<<dim3(nchunk, ndraft), 256, 0, st>>>(lg, vocab, nchunk, cval, cidx);
    k_topk_merge<<<ndraft, 256, nchunk * kTopK * sizeof(float), st>>>(cval, cidx, nchunk, uval, utok);
    gemm(hp, fin, ndraft, hpv, st);
    k_select<<<1, 32 * kTopK, 0, st>>>(uval, utok, hpv, rank, cbA, cbB, d_meta, ndraft, d_tok, d_prob);
}

// the body once eagerly, captured the next time, then launched (one graph per ndraft); a failed capture falls back to eager launches for good
bool Q4Df2::Impl::run_graph(cudaGraphExec_t& g, int& g_nd, int& g_state, int ndraft, const std::function<void(cudaStream_t)>& body, std::string& err) {
    if (g && g_nd != ndraft) {
        cudaGraphExecDestroy(g);
        g = nullptr;
        g_state = 0;
    }
    if (use_graph && g_state == 2 && g) return ck(cudaGraphLaunch(g, s), "draft graph launch", err);
    if (use_graph) ++*builds;
    if (use_graph && g_state == 1) {
        if (!ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "draft graph begin", err)) return false;
        body(s);
        cudaGraph_t cg = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(s, &cg);
        if (ce != cudaSuccess) {
            if (cg) cudaGraphDestroy(cg);
            use_graph = false;
            body(s);
            return true;
        }
        const cudaError_t ie = cudaGraphInstantiate(&g, cg, 0);
        cudaGraphDestroy(cg);
        if (!ck(ie, "draft graph instantiate", err)) return false;
        g_nd = ndraft;
        g_state = 2;
        return ck(cudaGraphLaunch(g, s), "draft graph launch", err);
    }
    body(s);
    if (use_graph) {
        g_nd = ndraft;
        g_state = 1;
    }
    return true;
}

bool Q4Df2::chain_launch(const float* taps_dev, int ndraft, std::string& err) {
    Impl& P = *p_;
    if (P.chain_taps && P.chain_taps != taps_dev) { err = "df2: the taps moved"; return false; }
    P.chain_taps = taps_dev;
    auto body = [&](cudaStream_t st) {
        k_ctx_pos<<<1, 32, 0, st>>>(P.c_pos, P.d_meta, kRows);
        P.ctx_body(taps_dev, kRows, st);
        P.draft_body(st, ndraft, true);
    };
    if (!P.run_graph(P.chain_g, P.chain_g_nd, P.chain_g_state, ndraft, body, err)) return false;
    if (!ck(cudaGetLastError(), "chain launch", err)) return false;
    return ck(cudaMemcpyAsync(P.h_tok, P.d_tok, ndraft * sizeof(int), cudaMemcpyDeviceToHost, P.s), "drafts D2H", err) &&
           ck(cudaMemcpyAsync(P.h_prob, P.d_prob, ndraft * sizeof(float), cudaMemcpyDeviceToHost, P.s), "probs D2H", err);
}

bool Q4Df2::chain_dev(const float* taps_dev, const int* d_keep, const int* d_am, int pos0, int ndraft, std::string& err) {
    Impl& P = *p_;
    ndraft = std::max(1, std::min(ndraft, kDrafts));
    k_round_meta<<<1, 32, 0, P.s>>>(d_keep, d_am, pos0, kRows, P.d_meta);
    return chain_launch(taps_dev, ndraft, err);
}

bool Q4Df2::chain_host(const float* taps_dev, int keep, int anchor, int pos0, int ndraft, std::string& err) {
    Impl& P = *p_;
    if (keep < 1 || keep > kRows) { err = "df2: bad kept count"; return false; }
    ndraft = std::max(1, std::min(ndraft, kDrafts));
    P.h_meta[0] = anchor;
    P.h_meta[1] = pos0 + keep;
    P.h_meta[2] = keep;
    P.h_meta[3] = pos0;
    if (!ck(cudaMemcpyAsync(P.d_meta, P.h_meta, 4 * sizeof(int), cudaMemcpyHostToDevice, P.s), "meta H2D", err)) return false;
    return chain_launch(taps_dev, ndraft, err);
}

void Q4Df2::chain_take(int keep, int pos0, int ndraft, int* drafts, float* probs) {
    Impl& P = *p_;
    ndraft = std::max(1, std::min(ndraft, kDrafts));
    for (int j = 0; j < ndraft; ++j) { drafts[j] = P.h_tok[j]; if (probs) probs[j] = P.h_prob[j]; }
    P.hi = std::max(P.hi, pos0 + keep);
    ctx_rows += keep;
    ++rounds;
}

}  // namespace strata::q4lite
