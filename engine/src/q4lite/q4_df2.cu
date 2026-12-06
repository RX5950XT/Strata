// src/q4lite/q4_df2.cu - see q4_df2.hpp.  Plain CUDA (no tensor cores): the drafter is ~270 M int8 weights and 8 rows, a few hundred microseconds a round.
#include "q4_df2.hpp"
#include "q4_engine.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace strata::q4lite {

namespace {

constexpr int kHD = 128;          // head dim (the kernels below are written for it)
constexpr int kCtxPiece = 256;    // context rows per pass
constexpr int kTopK = 16;
constexpr int kTopChunk = 4096;   // logits per block of the first top-k stage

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

// ring writes of n context rows: K/V [n][nkv][128] -> ring [nkv][kRing][128] at slot pos % kRing
__global__ void k_ring_write(const float* __restrict__ k, const float* __restrict__ v, const int* __restrict__ pos, int nkv, float* __restrict__ kr, float* __restrict__ vr) {
    const int r = blockIdx.y, hh = blockIdx.x, d = threadIdx.x;
    const int slot = pos[r] % Q4Df2::kRing;
    const size_t src = (static_cast<size_t>(r) * nkv + hh) * kHD + d, dst = (static_cast<size_t>(hh) * Q4Df2::kRing + slot) * kHD + d;
    kr[dst] = k[src];
    vr[dst] = v[src];
}
__global__ void k_ring_tags(const int* __restrict__ pos, int n, int* __restrict__ tag) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n) tag[pos[r] % Q4Df2::kRing] = pos[r];
}
__global__ void k_iota(int* p, int v0, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v0 + i;
}

// attention of block row i (position s + i), query head h: keys = the ring's positions p in [max(0, s + i - win + 1), s - 1] whose tag is p, then the block's keys
// (all 8, or j <= i when causal).  q [8][nh][128], kb / vb [8][nkv][128], out [8][nh * 128].  One block of 256 threads per (h, i).
__global__ void __launch_bounds__(256) k_attn(const float* __restrict__ q, const float* __restrict__ kr, const float* __restrict__ vr, const int* __restrict__ tag,
                                              const float* __restrict__ kb, const float* __restrict__ vb, int nh, int nkv, int s, int win, int causal, float* __restrict__ out) {
    __shared__ float qs[kHD];
    __shared__ float sc[Q4Df2::kRing + Q4Df2::kRows];
    __shared__ float red[8];
    __shared__ float part[2][kHD];
    const int h = blockIdx.x, i = blockIdx.y, tid = threadIdx.x;
    const int g = h / (nh / nkv);
    if (tid < kHD) qs[tid] = q[(static_cast<size_t>(i) * nh + h) * kHD + tid];
    __syncthreads();
    const int lo = max(0, s + i - win + 1);
    const int nctx = s - lo, nblk = causal ? i + 1 : Q4Df2::kRows, nk = nctx + nblk;
    const float scale = rsqrtf(static_cast<float>(kHD));
    float mx = -INFINITY;
    for (int t = tid; t < nk; t += blockDim.x) {
        const float* kp;
        bool ok = true;
        if (t < nctx) {
            const int p = lo + t, slot = p % Q4Df2::kRing;
            ok = tag[slot] == p;
            kp = kr + (static_cast<size_t>(g) * Q4Df2::kRing + slot) * kHD;
        } else {
            kp = kb + (static_cast<size_t>(t - nctx) * nkv + g) * kHD;
        }
        float v = -INFINITY;
        if (ok) {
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
    // output: thread (half, d) sums half of the keys
    const int d = tid & (kHD - 1), half = tid >> 7;
    float acc = 0.0f;
    for (int t = half; t < nk; t += 2) {
        const float pw = sc[t];
        if (pw == 0.0f) continue;
        const float* vp = t < nctx ? vr + (static_cast<size_t>(g) * Q4Df2::kRing + (lo + t) % Q4Df2::kRing) * kHD : vb + (static_cast<size_t>(t - nctx) * nkv + g) * kHD;
        acc = fmaf(pw, vp[d], acc);
    }
    part[half][d] = acc;
    __syncthreads();
    if (tid < kHD) out[(static_cast<size_t>(i) * nh + h) * kHD + tid] = (part[0][tid] + part[1][tid]) / tot;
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
                                                const uint16_t* __restrict__ B, int anchor, int nrow, int* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ float sc[kTopK];
    __shared__ int s_pred;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) s_pred = anchor;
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
    bool causal = false;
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
    // ring
    std::vector<float*> kr, vr;
    int* tag = nullptr;
    int hi = 0;
    // scratch
    float *c_fc = nullptr, *c_h = nullptr, *c_k = nullptr, *c_v = nullptr;
    int* c_pos = nullptr;
    float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr, *qb = nullptr, *kb = nullptr, *vb = nullptr, *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *act = nullptr;
    float *mlp = nullptr, *fin = nullptr, *xr = nullptr, *lg = nullptr, *cval = nullptr, *uval = nullptr, *hpv = nullptr, *emb_mask = nullptr, *tmp = nullptr, *d_prob = nullptr;
    int *b_pos = nullptr, *cidx = nullptr, *utok = nullptr, *d_tok = nullptr;
    int *h_tok = nullptr;
    float* h_prob = nullptr;
    int nchunk = 0;

    template <typename T>
    bool dalloc(T** p, size_t count, std::string& err) {
        const size_t b = count * sizeof(T);
        if (!ck(cudaMalloc(reinterpret_cast<void**>(p), b), "cudaMalloc", err)) return false;
        owned.push_back(*p);
        bytes += b;
        return true;
    }
    void gemm(const Q8M& m, const float* x, int n, float* y, cudaStream_t st) const {
        const dim3 grid((m.rows + 3) / 4, (n + 7) / 8);
        k_gemm_q8<8><<<grid, 128, 0, st>>>(m.q, m.d, m.rows, m.cols, x, n, y, m.rows);
    }
    ~Impl() {
        for (void* p : owned) cudaFree(p);
        if (h_tok) cudaFreeHost(h_tok);
        if (h_prob) cudaFreeHost(h_prob);
    }
};

Q4Df2::Q4Df2() : p_(new Impl) {}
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
                    P.dalloc(&P.b_pos, R, err) && P.dalloc(&P.d_tok, kDrafts, err) && P.dalloc(&P.d_prob, kDrafts, err) &&
                    ck(cudaMallocHost(reinterpret_cast<void**>(&P.h_tok), kDrafts * sizeof(int)), "pinned", err) &&
                    ck(cudaMallocHost(reinterpret_cast<void**>(&P.h_prob), kDrafts * sizeof(float)), "pinned", err);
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

bool Q4Df2::context(const float* taps_dev, int n, int pos0, std::string& err) {
    Impl& P = *p_;
    if (n <= 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const int H = P.H, TH = static_cast<int>(P.taps.size()) * H, KO = P.NKV * P.HD;
    cudaStream_t s = P.s;
    for (int r0 = 0; r0 < n; r0 += kCtxPiece) {
        const int m = std::min(kCtxPiece, n - r0);
        k_iota<<<(m + 127) / 128, 128, 0, s>>>(P.c_pos, pos0 + r0, m);
        P.gemm(P.fc, taps_dev + static_cast<size_t>(r0) * TH, m, P.c_fc, s);
        k_rms<<<m, 256, 0, s>>>(P.c_fc, H, P.hidden_norm, P.eps, P.c_h);
        for (int l = 0; l < P.L; ++l) {
            const Impl::Layer& y = P.layers[l];
            P.gemm(y.k, P.c_h, m, P.c_k, s);
            P.gemm(y.v, P.c_h, m, P.c_v, s);
            k_norm_rope<<<dim3(P.NKV, m), kHD, 0, s>>>(P.c_k, P.NKV, y.k_norm, P.eps, P.c_pos, P.inv_freq, P.c_k);
            k_ring_write<<<dim3(P.NKV, m), kHD, 0, s>>>(P.c_k, P.c_v, P.c_pos, P.NKV, P.kr[l], P.vr[l]);
        }
        k_ring_tags<<<(m + 127) / 128, 128, 0, s>>>(P.c_pos, m, P.tag);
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
    const int H = P.H, R = kRows, QO = P.NH * P.HD, KO = P.NKV * P.HD, DS = 2 * P.ks * P.G;
    ndraft = std::max(1, std::min(ndraft, kDrafts));
    cudaStream_t s = P.s;
    // rows: embed(anchor), embed(mask) x 7
    if (!P.eng->embed_rows(&anchor, 1, P.tmp, P.h, s, err)) return false;
    k_bcast_rows<<<(H + 255) / 256, 256, 0, s>>>(P.emb_mask, H, R - 1, P.h + H);
    k_iota<<<1, 32, 0, s>>>(P.b_pos, pos, R);
    for (int l = 0; l < P.L; ++l) {
        const Impl::Layer& y = P.layers[l];
        // attention half
        k_rms<<<R, 256, 0, s>>>(P.h, H, y.in_ln, P.eps, P.xn);
        P.gemm(y.akp, P.xn, R, P.dyn, s);
        k_conv<<<dim3((H + 255) / 256, R), 256, 0, s>>>(P.xn, P.dyn, DS, y.abase, H, P.group, P.ks, P.G, nullptr, P.xc);   // prepare: dyn[:, 0], base[0]
        P.gemm(y.q, P.xc, R, P.qb, s);
        P.gemm(y.k, P.xc, R, P.kb, s);
        P.gemm(y.v, P.xc, R, P.vb, s);
        k_norm_rope<<<dim3(P.NH, R), kHD, 0, s>>>(P.qb, P.NH, y.q_norm, P.eps, P.b_pos, P.inv_freq, P.qb);
        k_norm_rope<<<dim3(P.NKV, R), kHD, 0, s>>>(P.kb, P.NKV, y.k_norm, P.eps, P.b_pos, P.inv_freq, P.kb);
        k_attn<<<dim3(P.NH, R), 256, 0, s>>>(P.qb, P.kr[l], P.vr[l], P.tag, P.kb, P.vb, P.NH, P.NKV, pos, P.win, P.causal ? 1 : 0, P.ao);
        P.gemm(y.o, P.ao, R, P.o, s);
        k_conv<<<dim3((H + 255) / 256, R), 256, 0, s>>>(P.o, P.dyn + P.ks * P.G, DS, y.abase + static_cast<size_t>(P.ks) * H, H, P.group, P.ks, P.G, P.h, P.h);   // finish + residual
        // MLP half
        k_rms<<<R, 256, 0, s>>>(P.h, H, y.post_ln, P.eps, P.xn);
        P.gemm(y.mkp, P.xn, R, P.dyn, s);
        k_conv<<<dim3((H + 255) / 256, R), 256, 0, s>>>(P.xn, P.dyn, DS, y.mbase, H, P.group, P.ks, P.G, nullptr, P.xc);
        P.gemm(y.gate, P.xc, R, P.gate, s);
        P.gemm(y.up, P.xc, R, P.up, s);
        k_silu_mul<<<(R * P.I + 255) / 256, 256, 0, s>>>(P.gate, P.up, P.act, R * P.I);
        P.gemm(y.down, P.act, R, P.mlp, s);
        k_conv<<<dim3((H + 255) / 256, R), 256, 0, s>>>(P.mlp, P.dyn + P.ks * P.G, DS, y.mbase + static_cast<size_t>(P.ks) * H, H, P.group, P.ks, P.G, P.h, P.h);
    }
    // final norm of rows 1 .. ndraft, the target's head, top-16, the selector
    k_rms<<<ndraft, 256, 0, s>>>(P.h + H, H, P.norm, P.eps, P.fin);
    P.eng->head_logits(P.fin, ndraft, P.xr, P.lg, s);
    k_topk_part<<<dim3(P.nchunk, ndraft), 256, 0, s>>>(P.lg, P.vocab, P.nchunk, P.cval, P.cidx);
    k_topk_merge<<<ndraft, 256, P.nchunk * kTopK * sizeof(float), s>>>(P.cval, P.cidx, P.nchunk, P.uval, P.utok);
    P.gemm(P.hp, P.fin, ndraft, P.hpv, s);
    k_select<<<1, 32 * kTopK, 0, s>>>(P.uval, P.utok, P.hpv, P.rank, P.cbA, P.cbB, anchor, ndraft, P.d_tok, P.d_prob);
    if (!ck(cudaGetLastError(), "draft launch", err)) return false;
    if (!ck(cudaMemcpyAsync(P.h_tok, P.d_tok, ndraft * sizeof(int), cudaMemcpyDeviceToHost, s), "drafts D2H", err) ||
        !ck(cudaMemcpyAsync(P.h_prob, P.d_prob, ndraft * sizeof(float), cudaMemcpyDeviceToHost, s), "probs D2H", err) || !ck(cudaStreamSynchronize(s), "draft", err))
        return false;
    for (int j = 0; j < ndraft; ++j) { drafts[j] = P.h_tok[j]; if (probs) probs[j] = P.h_prob[j]; }
    ++rounds;
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    (void)QO; (void)KO;
    return true;
}

}  // namespace strata::q4lite
