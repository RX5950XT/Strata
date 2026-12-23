// src/q4lite/q4_peer.cu - see q4_peer.hpp.
#include "q4_peer.hpp"
#include "q4_moe.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace strata::q4lite {

namespace {

constexpr int kDoorbellMaxN = 16;

std::string cu_err(cudaError_t e, const char* what) { return std::string("peer GPU: ") + what + ": " + cudaGetErrorString(e); }

#if defined(STRATA_USE_HIP)
// HIP: the same system-scope acquire / release on the mapped flags; an uncached (volatile) read of the mapped payload
__device__ __forceinline__ uint32_t ld_sys_u32(const uint32_t* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ __forceinline__ void st_sys_u32(uint32_t* p, uint32_t v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }
template <typename T>
__device__ __forceinline__ T ld_cv(const T* p) { return *reinterpret_cast<const volatile T*>(p); }
#else
__device__ __forceinline__ uint32_t ld_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
template <typename T>
__device__ __forceinline__ T ld_cv(const T* p) { return __ldcv(p); }
#endif

// dev0: copy (xr, ridx, rw) into per-layer mapped pinned slot and ring dev1's doorbell.  1 block of 256 threads.
__global__ void k_peer_send(const float* __restrict__ xr, const int* __restrict__ ridx, const float* __restrict__ rw,
                            float* __restrict__ h_xr, int* __restrict__ h_ridx, float* __restrict__ h_rw,
                            int n_x, int n_r, uint32_t* __restrict__ h_in_flag, const uint32_t* __restrict__ h_target) {
    for (int i = threadIdx.x; i < n_x; i += blockDim.x) h_xr[i] = xr[i];
    for (int i = threadIdx.x; i < n_r; i += blockDim.x) {
        h_ridx[i] = ridx[i];
        h_rw[i] = rw[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t tgt = ld_sys_u32(h_target);
        st_sys_u32(h_in_flag, tgt);
    }
}

// dev1: spin on per-layer doorbell, then copy (xr, ridx, rw) with L1/L2 bypass into dev1 scratch.  1 block of 256 threads.
__global__ void k_peer_wait_copy(const uint32_t* __restrict__ h_in_flag, const uint32_t* __restrict__ h_target,
                                 const float* __restrict__ h_xr, const int* __restrict__ h_ridx, const float* __restrict__ h_rw,
                                 float* __restrict__ d_xr, int* __restrict__ d_ridx, float* __restrict__ d_rw,
                                 int n_x, int n_r) {
    if (threadIdx.x == 0) {
        const uint32_t tgt = ld_sys_u32(h_target);
        const long long t0 = clock64();
        while (ld_sys_u32(h_in_flag) < tgt) {
            __nanosleep(64);
            if (clock64() - t0 > 3000000000LL) break;   // TDR safety guard (~1.5s)
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_x; i += blockDim.x) d_xr[i] = ld_cv(h_xr + i);
    for (int i = threadIdx.x; i < n_r; i += blockDim.x) {
        d_ridx[i] = ld_cv(h_ridx + i);
        d_rw[i] = ld_cv(h_rw + i);
    }
}

// dev1: combine peer-owned experts directly into mapped pinned h_y and signal dev0 once all blocks finish.
__global__ void k_peer_combine_signal(const float* __restrict__ ye, const float* __restrict__ w, const int* __restrict__ ridx,
                                      const uint8_t* const* __restrict__ slab_ptrs, int layer_base, int top_k, int D,
                                      float* __restrict__ h_y, int* __restrict__ d_done_ctr,
                                      uint32_t* __restrict__ h_out_flag, const uint32_t* __restrict__ h_target, int total_blocks) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int p = t * top_k + k;
            const int e = ridx[p];
            if (slab_ptrs[layer_base + e]) s += w[p] * ye[static_cast<size_t>(p) * D + d];
        }
        h_y[static_cast<size_t>(t) * D + d] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(d_done_ctr, 1) == total_blocks - 1) {
            *d_done_ctr = 0;
            const uint32_t tgt = ld_sys_u32(h_target);
            st_sys_u32(h_out_flag, tgt);
        }
    }
}

// dev0: spin on dev1's completion doorbell, then add mapped pinned h_y into d0_y.  1 block of 256 threads.
__global__ void k_peer_wait_add(float* __restrict__ d0_y, const float* __restrict__ h_y, int n_x,
                                const uint32_t* __restrict__ h_out_flag, const uint32_t* __restrict__ h_target) {
    if (threadIdx.x == 0) {
        const uint32_t tgt = ld_sys_u32(h_target);
        const long long t0 = clock64();
        while (ld_sys_u32(h_out_flag) < tgt) {
            __nanosleep(64);
            if (clock64() - t0 > 3000000000LL) break;   // TDR safety guard (~1.5s)
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_x; i += blockDim.x) d0_y[i] += ld_cv(h_y + i);
}

// Event-sync path (prefill N > 16): combine only peer-owned experts of rows t0.. straight into mapped pinned y [N, D].
__global__ void k_peer_combine(const float* __restrict__ ye, const float* __restrict__ w, const int* __restrict__ ridx,
                               const uint8_t* const* __restrict__ slab_ptrs, int layer_base, int top_k, int D, float* __restrict__ y, int t0) {
    const int t = t0 + blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int p = t * top_k + k;
        const int e = ridx[p];
        if (slab_ptrs[layer_base + e]) s += w[p] * ye[static_cast<size_t>(p) * D + d];
    }
    y[static_cast<size_t>(t) * D + d] = s;
}

__global__ void k_add_peer_y(float* __restrict__ y, const float* __restrict__ yp, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += yp[i];
}

bool peer_tc_codes_ok(const GpuModel& m, unsigned& mask) {
    mask = 0;
    for (int code = 0; code < 16; ++code) if (m.has_code[code]) mask |= 1u << code;
    return mask != 0 && (mask & ~((1u << 1) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8))) == 0;
}

}  // namespace

struct PeerExperts::Impl {
    int dev0 = 0, dev1 = -1;
    int n_layers = 0, D = 0, I_moe = 0, top_k = 0, n_exp = 0, max_tokens = 0;
    bool active = false, tc = false, doorbell = false, doorbell_allowed = true;
    unsigned tc_mask = 0;
    int tc_min_n = 64, tc_mode = 0;
    int count = 0;
    uint64_t pool_bytes = 0, total_vram = 0;
    uint32_t seq = 0;
    // dev1 allocations
    uint8_t* pool = nullptr;
    ExpertDesc* d_experts = nullptr;
    const uint8_t** d_slab_ptrs = nullptr;
    std::vector<const uint8_t*> slabs;               // host copy of the dev1 table: the dev1 pool entries, plus the RAM-tier experts set_host_table hands over
    std::vector<const uint8_t*> pool_slabs;          // the dev1 pool entries only
    int n_host = 0;                                  // RAM-tier experts in the table now
    float *d_xr = nullptr, *d_rw = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_ye = nullptr;
    int *d_ridx = nullptr, *d_ctr = nullptr, *d_done_ctr = nullptr;
    gpu::GroupWork gw;
    cudaStream_t s1 = nullptr;
    cudaEvent_t ev_in = nullptr;                     // on dev0 (prefill path)
    // The prefill path overlaps its transfers: xr goes out in kSend row slices on copy streams of its own while the router runs (send_input),
    // y comes back in kBack slices, each added by dev0 as soon as it is there.
    static constexpr int kSend = 4, kBack = 2;
    cudaStream_t s0c = nullptr, s1c = nullptr;       // xr: dev0 -> pinned, pinned -> dev1
    cudaEvent_t ev_xr = nullptr, ev_sent[kSend] = {}, ev_got = nullptr, ev_back[kBack] = {};
    int sent_layer = -1;
    cudaGraphExec_t g1[kDoorbellMaxN + 1] = {};      // cached 40-layer peer graphs on dev1 for N = 1..16
    // Event-sync staging (prefill N > 16)
    float *h_xr = nullptr, *h_rw = nullptr, *h_y = nullptr;
    int* h_ridx = nullptr;
    float *h_y_d0 = nullptr, *h_y_d1 = nullptr;
    // Zero-copy mapped doorbell staging (decode / verify N <= 16, per-layer slots)
    size_t db_xr_slot = 0, db_ri_slot = 0;
    float *h_db_xr = nullptr, *h_db_rw = nullptr, *h_db_y = nullptr;
    int* h_db_ridx = nullptr;
    uint32_t *h_in_flag = nullptr, *h_out_flag = nullptr, *h_target_seq = nullptr;
    // dev0 device pointers
    float *h_db_xr_d0 = nullptr, *h_db_rw_d0 = nullptr, *h_db_y_d0 = nullptr;
    int* h_db_ridx_d0 = nullptr;
    uint32_t *h_in_flag_d0 = nullptr, *h_out_flag_d0 = nullptr, *h_target_seq_d0 = nullptr;
    // dev1 device pointers
    float *h_db_xr_d1 = nullptr, *h_db_rw_d1 = nullptr, *h_db_y_d1 = nullptr;
    int* h_db_ridx_d1 = nullptr;
    uint32_t *h_in_flag_d1 = nullptr, *h_out_flag_d1 = nullptr, *h_target_seq_d1 = nullptr;
};

PeerExperts::PeerExperts() : p_(new Impl) {}
PeerExperts::~PeerExperts() { release(); delete p_; }

void PeerExperts::release() {
    if (!p_) return;
    Impl& P = *p_;
    if (P.dev1 >= 0) {
        cudaSetDevice(P.dev1);
        cudaDeviceSynchronize();
        for (int n = 0; n <= kDoorbellMaxN; ++n) {
            if (P.g1[n]) { cudaGraphExecDestroy(P.g1[n]); P.g1[n] = nullptr; }
        }
        if (P.ev_got) { cudaEventDestroy(P.ev_got); P.ev_got = nullptr; }
        for (cudaEvent_t& ev : P.ev_back) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
        if (P.s1c) { cudaStreamDestroy(P.s1c); P.s1c = nullptr; }
        if (P.s1) { cudaStreamDestroy(P.s1); P.s1 = nullptr; }
        gpu::grouped_free(P.gw);
        if (P.pool) { cudaFree(P.pool); P.pool = nullptr; }
        if (P.d_experts) { cudaFree(P.d_experts); P.d_experts = nullptr; }
        if (P.d_slab_ptrs) { cudaFree(P.d_slab_ptrs); P.d_slab_ptrs = nullptr; }
        if (P.d_xr) { cudaFree(P.d_xr); P.d_xr = nullptr; }
        if (P.d_rw) { cudaFree(P.d_rw); P.d_rw = nullptr; }
        if (P.d_ridx) { cudaFree(P.d_ridx); P.d_ridx = nullptr; }
        if (P.d_ctr) { cudaFree(P.d_ctr); P.d_ctr = nullptr; }
        if (P.d_done_ctr) { cudaFree(P.d_done_ctr); P.d_done_ctr = nullptr; }
        if (P.d_gu) { cudaFree(P.d_gu); P.d_gu = nullptr; }
        if (P.d_act) { cudaFree(P.d_act); P.d_act = nullptr; }
        if (P.d_ye) { cudaFree(P.d_ye); P.d_ye = nullptr; }
        cudaSetDevice(P.dev0);
    }
    if (P.ev_in) { cudaEventDestroy(P.ev_in); P.ev_in = nullptr; }
    if (P.ev_xr) { cudaEventDestroy(P.ev_xr); P.ev_xr = nullptr; }
    for (cudaEvent_t& ev : P.ev_sent) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
    if (P.s0c) { cudaStreamDestroy(P.s0c); P.s0c = nullptr; }
    P.sent_layer = -1;
    if (P.h_xr) { cudaFreeHost(P.h_xr); P.h_xr = nullptr; }
    if (P.h_rw) { cudaFreeHost(P.h_rw); P.h_rw = nullptr; }
    if (P.h_ridx) { cudaFreeHost(P.h_ridx); P.h_ridx = nullptr; }
    if (P.h_y) { cudaFreeHost(P.h_y); P.h_y = nullptr; P.h_y_d0 = nullptr; }
    if (P.h_db_xr) { cudaFreeHost(P.h_db_xr); P.h_db_xr = nullptr; }
    if (P.h_db_rw) { cudaFreeHost(P.h_db_rw); P.h_db_rw = nullptr; }
    if (P.h_db_ridx) { cudaFreeHost(P.h_db_ridx); P.h_db_ridx = nullptr; }
    if (P.h_db_y) { cudaFreeHost(P.h_db_y); P.h_db_y = nullptr; }
    if (P.h_in_flag) { cudaFreeHost(P.h_in_flag); P.h_in_flag = nullptr; }
    if (P.h_out_flag) { cudaFreeHost(P.h_out_flag); P.h_out_flag = nullptr; }
    if (P.h_target_seq) { cudaFreeHost(P.h_target_seq); P.h_target_seq = nullptr; }
    P.active = false;
    P.doorbell = false;
    P.count = 0;
    P.pool_bytes = 0;
    P.dev1 = -1;
}

bool PeerExperts::active() const { return p_ && p_->active; }
int PeerExperts::count() const { return p_ ? p_->count : 0; }
uint64_t PeerExperts::bytes() const { return p_ ? p_->pool_bytes : 0; }

bool PeerExperts::init(int dev0, int dev1, const GpuModel& model, const ElasticPeerView& view, int max_tokens, uint64_t reserve_bytes,
                       std::vector<uint8_t>& peer_mask_out, std::string& err) {
    release();
    Impl& P = *p_;
    const Q4Cfg& c = model.cfg;
    const size_t n = model.experts.size();
    peer_mask_out.assign(n, 0);
    if (dev1 < 0 || dev1 == dev0 || !view.arena || !view.off || !view.end) return true;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || dev1 >= ndev) {
        err = "peer GPU device " + std::to_string(dev1) + " not available (" + std::to_string(ndev) + " device(s) visible)";
        return false;
    }

    // Collect host-resident candidate experts ordered by pool offset (hottest first)
    std::vector<uint32_t> cand;
    cand.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        if ((*view.end)[k] <= view.prefix) continue;                        // already on dev0
        if (view.is_ssd && !view.is_ssd->empty() && (*view.is_ssd)[k]) continue;
        if ((*view.off)[k] < view.arena_lo || (*view.end)[k] > view.arena_hi) continue;
        cand.push_back(static_cast<uint32_t>(k));
    }
    if (cand.empty()) return true;   // all experts already fit on dev0
    std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) { return (*view.off)[a] < (*view.off)[b]; });

    P.dev0 = dev0;
    P.dev1 = dev1;
    P.n_layers = c.n_layers;
    P.D = c.D;
    P.I_moe = c.I_moe;
    P.top_k = c.top_k;
    P.n_exp = c.n_exp;
    P.max_tokens = std::max(max_tokens, kDoorbellMaxN);
    P.doorbell_allowed = !(std::getenv("STRATA_Q4_PEER_EVENT") && std::getenv("STRATA_Q4_PEER_EVENT")[0] == '1');
    const size_t M = static_cast<size_t>(P.max_tokens);
    const size_t MP = M * static_cast<size_t>(c.top_k);
    P.db_xr_slot = static_cast<size_t>(kDoorbellMaxN) * c.D;
    P.db_ri_slot = static_cast<size_t>(kDoorbellMaxN) * c.top_k;
    const unsigned hflags = cudaHostAllocPortable | cudaHostAllocMapped;

    // Event on dev0 + portable mapped staging buffers
    cudaError_t e = cudaSetDevice(dev0);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&P.ev_in, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&P.ev_xr, cudaEventDisableTiming);
    for (cudaEvent_t& ev : P.ev_sent) if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&P.s0c, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_xr), M * c.D * sizeof(float), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_ridx), MP * sizeof(int), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_rw), MP * sizeof(float), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_y), M * c.D * sizeof(float), hflags);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_y_d0), P.h_y, 0);
    // Doorbell per-layer mapped staging
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_db_xr), static_cast<size_t>(P.n_layers) * P.db_xr_slot * sizeof(float), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_db_ridx), static_cast<size_t>(P.n_layers) * P.db_ri_slot * sizeof(int), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_db_rw), static_cast<size_t>(P.n_layers) * P.db_ri_slot * sizeof(float), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_db_y), static_cast<size_t>(P.n_layers) * P.db_xr_slot * sizeof(float), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_in_flag), static_cast<size_t>(P.n_layers) * sizeof(uint32_t), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_out_flag), static_cast<size_t>(P.n_layers) * sizeof(uint32_t), hflags);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_target_seq), sizeof(uint32_t), hflags);
    if (e == cudaSuccess) {
        std::memset(P.h_in_flag, 0, static_cast<size_t>(P.n_layers) * sizeof(uint32_t));
        std::memset(P.h_out_flag, 0, static_cast<size_t>(P.n_layers) * sizeof(uint32_t));
        *P.h_target_seq = 0;
        e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_db_xr_d0), P.h_db_xr, 0);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_db_ridx_d0), P.h_db_ridx, 0);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_db_rw_d0), P.h_db_rw, 0);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_db_y_d0), P.h_db_y, 0);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_in_flag_d0), P.h_in_flag, 0);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_out_flag_d0), P.h_out_flag, 0);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_target_seq_d0), P.h_target_seq, 0);
    }
    if (e != cudaSuccess) { err = cu_err(e, "host staging"); release(); return false; }

    // Switch to dev1, allocate scratch first so cudaMemGetInfo reflects exact free space for experts
    e = cudaSetDevice(dev1);
    if (e != cudaSuccess) { err = cu_err(e, "cudaSetDevice(dev1)"); release(); return false; }
    if (!gpu::moe_init(dev1)) { err = "peer GPU: moe_init failed"; release(); return false; }
    e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_db_xr_d1), P.h_db_xr, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_db_ridx_d1), P.h_db_ridx, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_db_rw_d1), P.h_db_rw, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_db_y_d1), P.h_db_y, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_in_flag_d1), P.h_in_flag, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_out_flag_d1), P.h_out_flag, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_target_seq_d1), P.h_target_seq, 0);
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&P.s1, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&P.s1c, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&P.ev_got, cudaEventDisableTiming);
    for (cudaEvent_t& ev : P.ev_back) if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.h_y_d1), P.h_y, 0);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_experts), n * sizeof(ExpertDesc));
    if (e == cudaSuccess) e = cudaMemcpy(P.d_experts, model.experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_slab_ptrs), n * sizeof(void*));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_xr), M * c.D * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_ridx), MP * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_rw), MP * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_ctr), 32 * sizeof(int));
    if (e == cudaSuccess) e = cudaMemset(P.d_ctr, 0, 32 * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_done_ctr), sizeof(int));
    if (e == cudaSuccess) e = cudaMemset(P.d_done_ctr, 0, sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_gu), MP * 2 * c.I_moe * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_act), MP * c.I_moe * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_ye), MP * c.D * sizeof(float));
    if (e != cudaSuccess) { err = cu_err(e, "dev1 scratch"); release(); return false; }
    if (!gpu::grouped_alloc(P.gw, static_cast<int>(MP), c.n_exp)) { err = "peer GPU: grouped_alloc failed"; release(); return false; }

    P.tc = gpu::grouped_tc_available(dev1) && peer_tc_codes_ok(model, P.tc_mask);
    if (const char* mv = std::getenv("STRATA_Q4_MOE_TC_MIN_N")) P.tc_min_n = std::atoi(mv);
    if (const char* md = std::getenv("STRATA_Q4_MOE_TC_MODE")) P.tc_mode = std::atoi(md);

    size_t fr = 0, tot = 0;
    e = cudaMemGetInfo(&fr, &tot);
    if (e != cudaSuccess) { err = cu_err(e, "cudaMemGetInfo(dev1)"); release(); return false; }
    P.total_vram = tot;
    const uint64_t budget = fr > reserve_bytes ? fr - reserve_bytes : 0;

    // Pick hottest experts that fit on dev1
    std::vector<uint32_t> picked;
    std::vector<uint64_t> p_off(n, 0);
    uint64_t bytes = 0;
    for (uint32_t k : cand) {
        const uint64_t b = static_cast<uint64_t>(model.experts[k].body_bytes);
        if (bytes + b > budget) break;
        p_off[k] = bytes;
        bytes += b;
        picked.push_back(k);
        peer_mask_out[k] = 1;
    }
    if (picked.empty()) {
        cudaSetDevice(dev0);
        release();
        return true;
    }

    e = cudaMalloc(reinterpret_cast<void**>(&P.pool), static_cast<size_t>(bytes));
    if (e != cudaSuccess) { err = cu_err(e, "cudaMalloc(dev1 expert pool)"); release(); return false; }
    // Copy contiguous arena runs in large batches for fast startup
    size_t i = 0;
    while (i < picked.size()) {
        const uint32_t k0 = picked[i];
        const uint64_t a0 = (*view.off)[k0];
        uint64_t len = static_cast<uint64_t>(model.experts[k0].body_bytes);
        size_t j = i + 1;
        while (j < picked.size() && (*view.off)[picked[j]] == a0 + len && p_off[picked[j]] == p_off[k0] + len) {
            len += static_cast<uint64_t>(model.experts[picked[j]].body_bytes);
            ++j;
        }
        e = cudaMemcpy(P.pool + p_off[k0], view.arena + (a0 - view.arena_lo), static_cast<size_t>(len), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cu_err(e, "H2D expert slabs to dev1"); release(); return false; }
        i = j;
    }

    P.pool_slabs.assign(n, nullptr);
    for (uint32_t k : picked) P.pool_slabs[k] = P.pool + p_off[k];
    P.slabs = P.pool_slabs;
    e = cudaMemcpy(P.d_slab_ptrs, P.slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = cu_err(e, "dev1 slab table upload"); release(); return false; }
    cudaDeviceSynchronize();
    cudaSetDevice(dev0);

    P.count = static_cast<int>(picked.size());
    P.pool_bytes = bytes;
    P.active = true;
    return true;
}

bool PeerExperts::set_host_table(const std::vector<const uint8_t*>& host_ptrs, std::string& err) {
    Impl& P = *p_;
    if (!P.active || host_ptrs.size() != P.pool_slabs.size()) return true;
    std::vector<const uint8_t*> next = P.pool_slabs;
    int nh = 0;
    for (size_t k = 0; k < next.size(); ++k)
        if (host_ptrs[k] && !next[k]) { next[k] = host_ptrs[k]; ++nh; }
    if (next == P.slabs) return true;
    cudaSetDevice(P.dev1);
    cudaError_t e = cudaStreamSynchronize(P.s1);   // the previous peer pass has finished (the primary GPU rang every layer of it already)
    if (e == cudaSuccess) e = cudaMemcpy(P.d_slab_ptrs, next.data(), next.size() * sizeof(void*), cudaMemcpyHostToDevice);
    cudaSetDevice(P.dev0);
    if (e != cudaSuccess) { err = cu_err(e, "dev1 slab table update"); return false; }
    P.slabs.swap(next);
    P.n_host = nh;
    return true;
}

void PeerExperts::set_doorbell(bool on) {
    if (p_) p_->doorbell = on && p_->active && p_->doorbell_allowed;
}

void PeerExperts::launch_peer_step(int N) {
    Impl& P = *p_;
    if (!P.active || !P.doorbell || N < 1 || N > kDoorbellMaxN) return;
    *P.h_target_seq = ++P.seq;
    cudaSetDevice(P.dev1);
    if (!P.g1[N]) {
        const int blocks_x = (P.D + 255) / 256;
        const int total_blocks = N * blocks_x;
        const bool use_fused = (N == 1) && gpu::moe_experts_fused_ok(P.top_k, P.D, P.I_moe);
        cudaStreamBeginCapture(P.s1, cudaStreamCaptureModeThreadLocal);
        for (int il = 0; il < P.n_layers; ++il) {
            const int lb = il * P.n_exp;
            const size_t xoff = static_cast<size_t>(il) * P.db_xr_slot;
            const size_t roff = static_cast<size_t>(il) * P.db_ri_slot;
            k_peer_wait_copy<<<1, 256, 0, P.s1>>>(&P.h_in_flag_d1[il], P.h_target_seq_d1,
                                                   P.h_db_xr_d1 + xoff, P.h_db_ridx_d1 + roff, P.h_db_rw_d1 + roff,
                                                   P.d_xr, P.d_ridx, P.d_rw, N * P.D, N * P.top_k);
            if (use_fused) {
                gpu::moe_experts_fused(P.pool, P.d_experts, lb, P.d_ridx, P.top_k, P.D, P.I_moe, P.d_xr, 0.0f, false, P.d_gu, P.d_ye, P.d_ctr, P.d_slab_ptrs, P.s1);
            } else {
                gpu::moe_gu(P.pool, P.d_experts, lb, P.d_ridx, N, P.top_k, P.n_exp, P.D, P.I_moe, P.d_xr, false, P.d_gu, P.s1, P.d_slab_ptrs);
                gpu::moe_act(P.pool, P.d_experts, lb, P.d_ridx, P.d_gu, N, P.top_k, P.I_moe, 0.0f, false, P.d_act, false, P.s1, P.d_slab_ptrs);
                gpu::moe_dn(P.pool, P.d_experts, lb, P.d_ridx, N, P.top_k, P.n_exp, P.D, P.I_moe, P.d_act, false, P.d_ye, P.s1, P.d_slab_ptrs);
            }
            k_peer_combine_signal<<<dim3(blocks_x, N), 256, 0, P.s1>>>(P.d_ye, P.d_rw, P.d_ridx, P.d_slab_ptrs, lb, P.top_k, P.D,
                                                                        P.h_db_y_d1 + xoff, P.d_done_ctr, &P.h_out_flag_d1[il], P.h_target_seq_d1, total_blocks);
        }
        cudaGraph_t g = nullptr;
        if (cudaStreamEndCapture(P.s1, &g) == cudaSuccess && g) {
            cudaGraphInstantiate(&P.g1[N], g, 0);
            cudaGraphDestroy(g);
        }
    }
    if (P.g1[N]) {
        cudaGraphLaunch(P.g1[N], P.s1);
        (void)cudaStreamQuery(P.s1);   // flush WDDM command queue immediately
    }
    cudaSetDevice(P.dev0);
}

void PeerExperts::send_input(int il, int N, const float* d0_xr, cudaStream_t s0) {
    Impl& P = *p_;
    if (!P.active || (P.doorbell && N <= kDoorbellMaxN)) return;
    // h_xr / d_xr are free: s0 has waited for the previous layer's y, which the peer computed from them
    cudaEventRecord(P.ev_xr, s0);
    cudaStreamWaitEvent(P.s0c, P.ev_xr, 0);
    const auto row = [&](int i) { return static_cast<size_t>(N) * i / Impl::kSend * P.D; };
    for (int i = 0; i < Impl::kSend; ++i) {
        cudaMemcpyAsync(P.h_xr + row(i), d0_xr + row(i), (row(i + 1) - row(i)) * sizeof(float), cudaMemcpyDeviceToHost, P.s0c);
        cudaEventRecord(P.ev_sent[i], P.s0c);
    }
    (void)cudaStreamQuery(P.s0c);   // flush the WDDM command queue
    cudaSetDevice(P.dev1);
    for (int i = 0; i < Impl::kSend; ++i) {
        cudaStreamWaitEvent(P.s1c, P.ev_sent[i], 0);
        cudaMemcpyAsync(P.d_xr + row(i), P.h_xr + row(i), (row(i + 1) - row(i)) * sizeof(float), cudaMemcpyHostToDevice, P.s1c);
    }
    cudaEventRecord(P.ev_got, P.s1c);
    (void)cudaStreamQuery(P.s1c);
    cudaSetDevice(P.dev0);
    P.sent_layer = il;
}

void PeerExperts::launch(int il, int N, const float* d0_xr, const int* d0_ridx, const float* d0_rw, cudaStream_t s0) {
    Impl& P = *p_;
    if (!P.active) return;
    if (P.doorbell && N <= kDoorbellMaxN) {
        const size_t xoff = static_cast<size_t>(il) * P.db_xr_slot;
        const size_t roff = static_cast<size_t>(il) * P.db_ri_slot;
        k_peer_send<<<1, 256, 0, s0>>>(d0_xr, d0_ridx, d0_rw,
                                       P.h_db_xr_d0 + xoff, P.h_db_ridx_d0 + roff, P.h_db_rw_d0 + roff,
                                       N * P.D, N * P.top_k, &P.h_in_flag_d0[il], P.h_target_seq_d0);
        return;
    }
    if (P.sent_layer != il) send_input(il, N, d0_xr, s0);
    P.sent_layer = -1;
    const size_t rbytes = static_cast<size_t>(N) * P.top_k * sizeof(int);
    const size_t wbytes = static_cast<size_t>(N) * P.top_k * sizeof(float);
    cudaMemcpyAsync(P.h_ridx, d0_ridx, rbytes, cudaMemcpyDeviceToHost, s0);
    cudaMemcpyAsync(P.h_rw, d0_rw, wbytes, cudaMemcpyDeviceToHost, s0);
    cudaEventRecord(P.ev_in, s0);

    cudaSetDevice(P.dev1);
    cudaStreamWaitEvent(P.s1, P.ev_in, 0);
    cudaStreamWaitEvent(P.s1, P.ev_got, 0);
    cudaMemcpyAsync(P.d_ridx, P.h_ridx, rbytes, cudaMemcpyHostToDevice, P.s1);
    cudaMemcpyAsync(P.d_rw, P.h_rw, wbytes, cudaMemcpyHostToDevice, P.s1);

    const int lb = il * P.n_exp;
    const int pairs = N * P.top_k;
    if (P.tc && N >= P.tc_min_n && P.gw.perm) {
        gpu::grouped_tc_route(P.gw, P.d_ridx, pairs, P.s1);
        gpu::grouped_tc_gu(P.gw, P.pool, P.d_experts, lb, P.d_slab_ptrs, pairs, P.top_k, P.D, P.I_moe, P.d_xr, P.d_gu, P.tc_mode, P.tc_mask, P.s1);
        gpu::moe_act(P.pool, P.d_experts, lb, P.d_ridx, P.d_gu, N, P.top_k, P.I_moe, 0.0f, false, P.d_act, false, P.s1, P.d_slab_ptrs);
        gpu::grouped_tc_dn(P.gw, P.pool, P.d_experts, lb, P.d_slab_ptrs, pairs, P.top_k, P.D, P.I_moe, P.d_act, P.d_ye, P.tc_mode, P.tc_mask, P.s1);
    } else {
        gpu::moe_gu(P.pool, P.d_experts, lb, P.d_ridx, N, P.top_k, P.n_exp, P.D, P.I_moe, P.d_xr, false, P.d_gu, P.s1, P.d_slab_ptrs);
        gpu::moe_act(P.pool, P.d_experts, lb, P.d_ridx, P.d_gu, N, P.top_k, P.I_moe, 0.0f, false, P.d_act, false, P.s1, P.d_slab_ptrs);
        gpu::moe_dn(P.pool, P.d_experts, lb, P.d_ridx, N, P.top_k, P.n_exp, P.D, P.I_moe, P.d_act, false, P.d_ye, P.s1, P.d_slab_ptrs);
    }
    for (int i = 0; i < Impl::kBack; ++i) {
        const int t0 = N * i / Impl::kBack, t1 = N * (i + 1) / Impl::kBack;
        if (t1 > t0) k_peer_combine<<<dim3((P.D + 255) / 256, t1 - t0), 256, 0, P.s1>>>(P.d_ye, P.d_rw, P.d_ridx, P.d_slab_ptrs, lb, P.top_k, P.D, P.h_y_d1, t0);
        cudaEventRecord(P.ev_back[i], P.s1);
    }
    (void)cudaStreamQuery(P.s1);
    cudaSetDevice(P.dev0);
}

void PeerExperts::join_and_add(int il, int N, float* d0_y, cudaStream_t s0) {
    Impl& P = *p_;
    if (!P.active) return;
    if (P.doorbell && N <= kDoorbellMaxN) {
        const size_t xoff = static_cast<size_t>(il) * P.db_xr_slot;
        k_peer_wait_add<<<1, 256, 0, s0>>>(d0_y, P.h_db_y_d0 + xoff, N * P.D, &P.h_out_flag_d0[il], P.h_target_seq_d0);
        return;
    }
    for (int i = 0; i < Impl::kBack; ++i) {
        const int t0 = N * i / Impl::kBack, t1 = N * (i + 1) / Impl::kBack, total = (t1 - t0) * P.D;
        const size_t at = static_cast<size_t>(t0) * P.D;
        cudaStreamWaitEvent(s0, P.ev_back[i], 0);
        if (total > 0) k_add_peer_y<<<(total + 255) / 256, 256, 0, s0>>>(d0_y + at, P.h_y_d0 + at, total);
    }
}

void peer_db_send(const float* xr, const int* ridx, const float* rw, float* h_xr, int* h_ridx, float* h_rw, int n_x, int n_r, uint32_t* h_in_flag, const uint32_t* h_target,
                  cudaStream_t s) {
    k_peer_send<<<1, 256, 0, s>>>(xr, ridx, rw, h_xr, h_ridx, h_rw, n_x, n_r, h_in_flag, h_target);
}

void peer_db_wait_add(float* y, const float* h_y, int n_x, const uint32_t* h_out_flag, const uint32_t* h_target, cudaStream_t s) {
    k_peer_wait_add<<<1, 256, 0, s>>>(y, h_y, n_x, h_out_flag, h_target);
}

std::string PeerExperts::report() const {
    if (!p_ || !p_->active) return "peer GPU: inactive";
    char b[256];
    std::snprintf(b, sizeof b, "peer GPU %d: %d experts in VRAM (%.2f GiB / %.2f GiB card), %d RAM-tier experts read over its own link, tc=%d, doorbell=%d",
                  p_->dev1, p_->count, p_->pool_bytes / 1073741824.0, p_->total_vram / 1073741824.0, p_->n_host, p_->tc ? 1 : 0, p_->doorbell_allowed ? 1 : 0);
    return b;
}

}  // namespace strata::q4lite
