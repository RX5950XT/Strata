// engine/src/inkling2/cuda/ink_remote_moe.cuh - fork: experts that do not fit the main GPU live and run on a second GPU.
//
// Why: on two 15 GB Tesla T4s (Kaggle) SQ-15 / SQ-20 leave 339 / 1,123 experts outside the main card. In system RAM they
// are copied over PCIe for every verify step (~1.8 GB per step for SQ-20) or run on a 4-core CPU; the second card holds
// only the global-attention KV and has ~12 GB free. Here it keeps those experts and computes them itself, so only the
// activations (M x 9 KB) and the weighted sum (M x 9 KB) cross PCIe.
//
// How (per MoE visit, also inside the main GPU's CUDA graphs; same doorbell scheme as ink_remote_attn.cuh):
//   main GPU:  router -> k_rm_pack (x, top-8 ids and weights into mapped host memory) -> k_rm_ring -> its own experts
//              -> k_rm_wait_merge (spins on the ack; the sum of the remote slots goes into the first remote slot of each
//              token, the other remote slots become 0) -> the usual 8-slot reduction.
//   host thread (bound to the second GPU): copies the request up, runs the same MoE kernels over the experts it holds
//              (a table where they are tier 0 and all others tier 2), adds each token's remote slots in slot order,
//              copies the [M, 2304] sum down and acks.
// The two cards may differ (the MoE kernel choice is made per device).
#pragma once
#include "ink_moe_cuda.cuh"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace strata::ink {

static inline void rm_cpu_pause() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}

constexpr uint16_t kInkTierRemote = 3;   // InkExpertDev::tier on the main GPU: computed on the expert GPU

struct alignas(64) InkRmBell {
    volatile uint32_t ring;
    uint32_t pad0[15];
    volatile uint32_t ack;
    uint32_t pad1[15];
    volatile int32_t layer, M, exact, err;
};

// ---- main GPU side ----
// grid (M), block 256: one token's activations, top-8 ids and weights into the mapped request
__global__ void __launch_bounds__(256) k_rm_pack(float* __restrict__ rx, int32_t* __restrict__ ridx, float* __restrict__ rw,
                                                 const float* __restrict__ x, const int32_t* __restrict__ idx,
                                                 const float* __restrict__ w, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float4* s = reinterpret_cast<const float4*>(x + (size_t)m * kInkHidden);
    float4* d = reinterpret_cast<float4*>(rx + (size_t)m * kInkHidden);
    for (int i = threadIdx.x; i < kInkHidden / 4; i += 256) d[i] = s[i];
    if (threadIdx.x < kInkTopK) {
        ridx[m * kInkTopK + threadIdx.x] = idx[m * kInkTopK + threadIdx.x];
        rw[m * kInkTopK + threadIdx.x] = w[m * kInkTopK + threadIdx.x];
    }
    __threadfence_system();
}

__global__ void k_rm_ring(InkRmBell* bell, uint32_t* seq_dev, uint32_t* cur_seq, int layer, int M, int exact) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint32_t s = ++(*seq_dev);
    bell->layer = layer; bell->M = M; bell->exact = exact;
    __threadfence_system();
    *cur_seq = s;
    bell->ring = s;
    __threadfence_system();
}

// Single-thread wait avoids up to 2,048 CTAs hammering PCIe MRd queues during prefill/decode
__global__ void k_rm_wait(InkRmBell* bell, const uint32_t* cur_seq) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint32_t want = *cur_seq;
    const long long t0 = clock64();
    while ((int)(bell->ack - want) < 0) {
        if (clock64() - t0 > 60ll * 3000000000ll) { bell->err = 1; break; }
#if __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
    }
    __threadfence_system();
}

// grid (M), block 256: put each token's remote sum into its first remote slot of y_pair
__global__ void __launch_bounds__(256) k_rm_merge(const InkRmBell* bell,
                                                  const float* __restrict__ ans, const InkExpertDev* __restrict__ experts,
                                                  const int32_t* __restrict__ idx, float* __restrict__ y_pair, int M) {
    if (bell->err) return;
    __shared__ int first;
    __shared__ uint8_t remote[kInkTopK];
    const int m = blockIdx.x;
    if (m >= M) return;
    if (threadIdx.x == 0) {
        first = -1;
        for (int k = 0; k < kInkTopK; ++k) {
            remote[k] = experts[idx[m * kInkTopK + k]].tier == kInkTierRemote;
            if (remote[k] && first < 0) first = k;
        }
    }
    __syncthreads();
    if (first < 0) return;
    const float4* src = reinterpret_cast<const float4*>(ans + (size_t)m * kInkHidden);
    for (int k = first; k < kInkTopK; ++k) {
        if (!remote[k]) continue;
        float4* dst = reinterpret_cast<float4*>(y_pair + ((size_t)m * kInkTopK + k) * kInkHidden);
        for (int i = threadIdx.x; i < kInkHidden / 4; i += 256)
            dst[i] = (k == first) ? __ldcv(src + i) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

// ---- expert GPU side ----
// grid (ceil(2304/4/256), M): out[m] = sum of y_pair slots whose expert is held here (tier 0), in slot order
__global__ void __launch_bounds__(256) k_rm_sum_local(const float* __restrict__ y_pair, const int32_t* __restrict__ idx,
                                                      const InkExpertDev* __restrict__ experts, float* __restrict__ out, int M) {
    const int m = blockIdx.y;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || d4 >= kInkHidden / 4) return;
    float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < kInkTopK; ++k) {
        if (experts[idx[m * kInkTopK + k]].tier != 0) continue;
        const float4 v = reinterpret_cast<const float4*>(y_pair + ((size_t)m * kInkTopK + k) * kInkHidden)[d4];
        r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w;
    }
    reinterpret_cast<float4*>(out + (size_t)m * kInkHidden)[d4] = r;
}

__global__ void k_rm_ack(InkRmBell* bell, uint32_t* count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        bell->ack = ++(*count);
        __threadfence_system();
    }
}

__global__ void k_rm_keep_warm(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        __nanosleep(100000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
}

// The experts the main GPU could not hold, uploaded to the expert GPU at load (InkCudaModel owns this).
struct InkRemoteExperts {
    int gpu = -1;
    uint8_t* d_sec = nullptr;                 // on the expert GPU
    size_t bytes = 0;
    size_t count = 0;
    InkExpertDev* d_tab[kInkPhysLayers] = {}; // on the expert GPU: tier 0 = here, 2 = elsewhere
    InkLayerMoeInfo info[kInkPhysLayers]{};
    bool layer_has[kInkPhysLayers] = {};

    void free_all(int main_gpu) {
        if (gpu < 0) return;
        cudaSetDevice(gpu);
        for (auto& t : d_tab) if (t) { cudaFree(t); t = nullptr; }
        if (d_sec) { cudaFree(d_sec); d_sec = nullptr; }
        cudaSetDevice(main_gpu);
        gpu = -1;
    }
};

struct InkRemoteMoe {
    int gpu_main = 0, gpu_x = 1, max_batch = 0;
    const InkRemoteExperts* rx = nullptr;

    // shared host memory (mapped, portable)
    InkRmBell* h_bell = nullptr;
    InkRmBell* d_bell = nullptr;      // main GPU view
    InkRmBell* d1_bell = nullptr;     // expert GPU view
    float* h_x = nullptr;   int32_t* h_idx = nullptr;   float* h_w = nullptr;   float* h_ans = nullptr;
    float* d_x = nullptr;   int32_t* d_idx = nullptr;   float* d_w = nullptr;   float* d_ans = nullptr;   // main views
    uint32_t* d_seq = nullptr;        // main GPU: requests posted
    uint32_t* d_cur_seq = nullptr;    // main GPU: number of the last request

    // main GPU side-stream for overlapping prefill k_rm_pack + k_rm_ring with local MoE
    cudaStream_t post_st = nullptr;
    cudaEvent_t post_ev = nullptr;

    // expert GPU
    cudaStream_t st1 = nullptr, warm1 = nullptr;
    cudaEvent_t warm_done = nullptr;
    std::chrono::steady_clock::time_point last_warm_check{};
    InkMoeWorkspace ws1;
    float* d1_x = nullptr;
    float* d1_out = nullptr;
    uint32_t* d1_ack_count = nullptr;
    struct GraphKey { int layer, M, exact; };
    std::vector<std::pair<GraphKey, cudaGraphExec_t>> graphs;

    std::thread worker;
    std::atomic<bool> stop{false};

    void init(int gpu_main_, const InkRemoteExperts& experts, int mb) {
        gpu_main = gpu_main_; gpu_x = experts.gpu; rx = &experts; max_batch = mb;
        INK_CK(cudaSetDevice(gpu_main));
        INK_CK(cudaHostAlloc(&h_bell, sizeof(InkRmBell), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset((void*)h_bell, 0, sizeof(InkRmBell));
        INK_CK(cudaHostGetDevicePointer((void**)&d_bell, (void*)h_bell, 0));
        const size_t MB = (size_t)max_batch;
        INK_CK(cudaHostAlloc(&h_x, MB * kInkHidden * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        INK_CK(cudaHostAlloc(&h_idx, MB * kInkTopK * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        INK_CK(cudaHostAlloc(&h_w, MB * kInkTopK * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        INK_CK(cudaHostAlloc(&h_ans, MB * kInkHidden * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        INK_CK(cudaHostGetDevicePointer((void**)&d_x, h_x, 0));
        INK_CK(cudaHostGetDevicePointer((void**)&d_idx, h_idx, 0));
        INK_CK(cudaHostGetDevicePointer((void**)&d_w, h_w, 0));
        INK_CK(cudaHostGetDevicePointer((void**)&d_ans, h_ans, 0));
        INK_CK(cudaMalloc(&d_seq, 4)); INK_CK(cudaMemset(d_seq, 0, 4));
        INK_CK(cudaMalloc(&d_cur_seq, 4)); INK_CK(cudaMemset(d_cur_seq, 0, 4));
        INK_CK(cudaStreamCreateWithFlags(&post_st, cudaStreamNonBlocking));
        INK_CK(cudaEventCreateWithFlags(&post_ev, cudaEventDisableTiming));

        INK_CK(cudaSetDevice(gpu_x));
        INK_CK(cudaHostGetDevicePointer((void**)&d1_bell, (void*)h_bell, 0));
        int prio_lo = 0, prio_hi = 0;
        INK_CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
        INK_CK(cudaStreamCreateWithPriority(&st1, cudaStreamNonBlocking, prio_hi));
        INK_CK(cudaStreamCreateWithPriority(&warm1, cudaStreamNonBlocking, prio_lo));
        INK_CK(cudaEventCreateWithFlags(&warm_done, cudaEventDisableTiming));
        INK_CK(cudaEventRecord(warm_done, warm1));
        ws1.alloc(max_batch);
        INK_CK(cudaMalloc(&d1_x, MB * kInkHidden * 4));
        INK_CK(cudaMalloc(&d1_out, MB * kInkHidden * 4));
        INK_CK(cudaMalloc(&d1_ack_count, 4)); INK_CK(cudaMemset(d1_ack_count, 0, 4));
        INK_CK(cudaDeviceSynchronize());
        INK_CK(cudaSetDevice(gpu_main));
        stop.store(false);
        worker = std::thread([this]() { serve(); });
    }

    // Main GPU, after the router: send this visit's tokens to the expert GPU (graph-capturable for M <= 32;
    // for eager prefill M > 32, pack+ring runs on post_st in parallel with local MoE on st!).
    void post(cudaStream_t st, int layer, int M, const float* x, const int32_t* topk_idx, const float* topk_w, bool exact) {
        if (M > 32 && post_st) {
            cudaEventRecord(post_ev, st);
            cudaStreamWaitEvent(post_st, post_ev, 0);
            k_rm_pack<<<M, 256, 0, post_st>>>(d_x, d_idx, d_w, x, topk_idx, topk_w, M);
            k_rm_ring<<<1, 32, 0, post_st>>>(d_bell, d_seq, d_cur_seq, layer, M, exact ? 1 : 0);
            cudaStreamQuery(post_st);
            return;
        }
        k_rm_pack<<<M, 256, 0, st>>>(d_x, d_idx, d_w, x, topk_idx, topk_w, M);
        k_rm_ring<<<1, 32, 0, st>>>(d_bell, d_seq, d_cur_seq, layer, M, exact ? 1 : 0);
    }
    // Main GPU, after its own experts: merge the answer into y_pair (graph-capturable).
    void wait_merge(cudaStream_t st, int M, const InkExpertDev* experts_main, const int32_t* topk_idx, float* y_pair) {
        k_rm_wait<<<1, 1, 0, st>>>(d_bell, d_cur_seq);
        k_rm_merge<<<M, 256, 0, st>>>(d_bell, d_ans, experts_main, topk_idx, y_pair, M);
    }

    void enqueue(int layer, int M, bool exact) {
        cudaMemcpyAsync(d1_x, h_x, (size_t)M * kInkHidden * 4, cudaMemcpyHostToDevice, st1);
        cudaMemcpyAsync(ws1.topk_idx, h_idx, (size_t)M * kInkTopK * 4, cudaMemcpyHostToDevice, st1);
        cudaMemcpyAsync(ws1.topk_w, h_w, (size_t)M * kInkTopK * 4, cudaMemcpyHostToDevice, st1);
        launch_ink_moe_dispatch_only(st1, rx->d_sec, rx->d_tab[layer], rx->info[layer], d1_x, M, ws1, exact, false);
        k_rm_sum_local<<<dim3((kInkHidden / 4 + 255) / 256, M), 256, 0, st1>>>(ws1.y_pair, ws1.topk_idx, rx->d_tab[layer], d1_out, M);
        cudaMemcpyAsync(h_ans, d1_out, (size_t)M * kInkHidden * 4, cudaMemcpyDeviceToHost, st1);
        k_rm_ack<<<1, 32, 0, st1>>>(d1_bell, d1_ack_count);
    }

    bool launch(int layer, int M, bool exact) {
        if (layer < 0 || layer >= kInkPhysLayers || M <= 0 || M > max_batch || !rx->d_tab[layer]) return false;
        // Windows: always eager, no graph built on this card. With an RTX 5060 Ti + RTX 3060 Ti (2026-12-01), a
        // cudaGraphInstantiate here, made while the main card spins on a doorbell, did not return in 3 of 3 runs
        // (SQ-20, 200K context); eager ran 4 of 4. The remote-attention thread does the same (InkRemoteAttn::eager_only).
        // Linux keeps the graphs: no hang seen on Kaggle 2x T4, and the eager build decoded 10-17% slower there.
#ifdef _WIN32
        constexpr bool kEagerOnly = true;
#else
        constexpr bool kEagerOnly = false;
#endif
        if (M > 32 || kEagerOnly) { enqueue(layer, M, exact); return cudaGetLastError() == cudaSuccess; }   // prompt chunks: eager
        for (auto& g : graphs)
            if (g.first.layer == layer && g.first.M == M && g.first.exact == (int)exact) return cudaGraphLaunch(g.second, st1) == cudaSuccess;
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        if (cudaStreamBeginCapture(st1, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
        enqueue(layer, M, exact);
        if (cudaStreamEndCapture(st1, &gr) != cudaSuccess || cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) != cudaSuccess) return false;
        cudaGraphDestroy(gr);
        graphs.push_back({GraphKey{layer, M, (int)exact}, ex});
        return cudaGraphLaunch(ex, st1) == cudaSuccess;
    }

    void warm(std::chrono::steady_clock::time_point now) {   // throttled keep-warm (avoid hammering cudaEventQuery)
        if (std::chrono::duration_cast<std::chrono::microseconds>(now - last_warm_check).count() < 500) return;
        last_warm_check = now;
        const cudaError_t w = cudaEventQuery(warm_done);
        if (w == cudaSuccess) {
            k_rm_keep_warm<<<1, 1, 0, warm1>>>(1000000ull);
            cudaEventRecord(warm_done, warm1);
            cudaStreamQuery(warm1);
        } else if (w != cudaErrorNotReady) {
            cudaGetLastError();
        }
    }

    void serve() {
        cudaSetDevice(gpu_x);
        uint32_t seen = 0;
        auto last = std::chrono::steady_clock::now();
        uint32_t idle_spins = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            if (h_bell->ring == seen) {
                rm_cpu_pause();
                if ((++idle_spins & 255u) == 0) {
                    const auto now = std::chrono::steady_clock::now();
                    const auto idle = std::chrono::duration_cast<std::chrono::milliseconds>(now - last).count();
                    if (idle > 50) { std::this_thread::sleep_for(std::chrono::microseconds(50)); continue; }
                    warm(now);
                }
                continue;
            }
            idle_spins = 0;
            const uint32_t seq = ++seen;   // the main GPU waits for each answer before it posts the next request
            std::atomic_thread_fence(std::memory_order_acquire);
            const int layer = h_bell->layer, M = h_bell->M;
            const bool exact = h_bell->exact != 0;
            if (!launch(layer, M, exact)) {   // answer stays stale; ack so the main GPU never hangs
                h_bell->err = 1;
                std::fprintf(stderr, "strata-inkling: expert GPU request failed (layer %d, %d tokens): %s\n", layer, M,
                             cudaGetErrorString(cudaGetLastError()));
                cudaStreamSynchronize(st1);
                cudaMemcpy(d1_ack_count, &seq, 4, cudaMemcpyHostToDevice);
                std::atomic_thread_fence(std::memory_order_release);
                h_bell->ack = seq;
            }
            cudaStreamQuery(st1);   // WDDM batches submissions: push this request to the GPU now
            last = std::chrono::steady_clock::now();
        }
    }

    void shutdown() {
        if (worker.joinable()) { stop.store(true); worker.join(); }
        if (!h_bell) return;
        cudaSetDevice(gpu_x);
        cudaStreamSynchronize(st1);
        for (auto& g : graphs) cudaGraphExecDestroy(g.second);
        graphs.clear();
        ws1.free_all();
        cudaFree(d1_x); cudaFree(d1_out); cudaFree(d1_ack_count);
        if (st1) cudaStreamDestroy(st1);
        if (warm1) { cudaStreamSynchronize(warm1); cudaStreamDestroy(warm1); }
        if (warm_done) cudaEventDestroy(warm_done);
        cudaSetDevice(gpu_main);
        if (post_st) { cudaStreamSynchronize(post_st); cudaStreamDestroy(post_st); post_st = nullptr; }
        if (post_ev) { cudaEventDestroy(post_ev); post_ev = nullptr; }
        cudaFree(d_seq); cudaFree(d_cur_seq);
        cudaFreeHost((void*)h_bell);
        cudaFreeHost(h_x); cudaFreeHost(h_idx); cudaFreeHost(h_w); cudaFreeHost(h_ans);
        h_bell = nullptr;
    }
    ~InkRemoteMoe() { shutdown(); }
};

}  // namespace strata::ink
