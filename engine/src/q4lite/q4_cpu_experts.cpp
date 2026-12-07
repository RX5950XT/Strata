// src/q4lite/q4_cpu_experts.cpp - see q4_cpu_experts.hpp.
#include "q4_cpu_experts.hpp"

#include "q4_moe_cpu.hpp"
#include "q4_moe_cpu_fast.hpp"
#include "q4_peer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define Q4C_PAUSE() _mm_pause()
#else
#define Q4C_PAUSE() std::this_thread::yield()
#endif

namespace strata::q4lite {

namespace {

constexpr int kMaxN = 16;                 // the doorbell path's tokens per call (as q4_peer.cu)
constexpr int kRowsGu = 64, kRowsDn = 128, kCombine = 256;
constexpr double kGiveUpSeconds = 2.0;    // a step whose next layer does not ring for this long is abandoned (the GPU's own guard is ~1.5 s)
constexpr double kSpinSeconds = 0.02;     // a helper spins this long for the next layer job before it sleeps (between steps the gap is ~1 ms)

uint32_t ld_acq(const uint32_t* p) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}
void st_rel(uint32_t* p, uint32_t v) {
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint32_t*>(p) = v;
}

struct SpinBarrier {
    std::atomic<int> count{0}, gen{0};
    int n = 1;
    void wait() {
        const int g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) Q4C_PAUSE();
        }
    }
};

std::string cu_err(cudaError_t e, const char* what) { return std::string("CPU experts: ") + what + ": " + cudaGetErrorString(e); }

// Calibrate the RAM-tier split from a sub-millisecond timing probe of the dominant RAM-tier codes on one thread vs an ~11 GB/s PCIe link.
double calibrate_share(const GpuModel& model, int threads) {
    const Q4Cfg& c = model.cfg;
    const size_t n = model.experts.size();
    long gu_cnt[16] = {}, dn_cnt[16] = {};
    uint64_t bytes = 0;
    size_t ram_n = 0;
    for (size_t k = 0; k < n; ++k) {
        if (!model.expert_in_vram.empty() && model.expert_in_vram[k]) continue;
        const ExpertDesc& d = model.experts[k];
        ++gu_cnt[d.gu_code & 15];
        ++dn_cnt[d.dn_code & 15];
        bytes += static_cast<uint64_t>(d.body_bytes);
        ++ram_n;
    }
    if (ram_n == 0) return 0.5;
    int gu_c = 4, dn_c = 4;
    long gu_best = -1, dn_best = -1;
    for (int i = 1; i <= 8; ++i) {
        if (gu_cnt[i] > gu_best) { gu_best = gu_cnt[i]; gu_c = i; }
        if (dn_cnt[i] > dn_best) { dn_best = dn_cnt[i]; dn_c = i; }
    }
    constexpr int kProbeRows = 128;
    auto mk = [&](int code, int K) {
        const int sbb = sb_bytes(code);
        std::vector<uint8_t> w(static_cast<size_t>(kProbeRows) * (K / 256) * sbb, 0x2A);
        for (size_t o = 0; o < w.size(); o += sbb) { w[o] = 0x00; w[o + 1] = 0x3C; }
        return w;
    };
    const auto wg = mk(gu_c, c.D), wd = mk(dn_c, c.I_moe);
    std::vector<float> x(c.D, 0.25f), xt(c.D), a(c.I_moe, 0.25f), at(c.I_moe), out(kProbeRows);
    cpu::lane_order(x.data(), c.D, xt.data());
    cpu::lane_order(a.data(), c.I_moe, at.data());
    const float *xp = x.data(), *xtp = xt.data(), *ap = a.data(), *atp = at.data();
    using clk = std::chrono::steady_clock;
    double best_g = 1e9, best_d = 1e9;
    for (int it = 0; it < 3; ++it) {
        auto t0 = clk::now();
        cpu::dot_rows_fast(gu_c, wg.data(), 0, kProbeRows, c.D, &xp, &xtp, 1, out.data(), kProbeRows);
        best_g = std::min(best_g, std::chrono::duration<double>(clk::now() - t0).count());
        t0 = clk::now();
        cpu::dot_rows_fast(dn_c, wd.data(), 0, kProbeRows, c.I_moe, &ap, &atp, 1, out.data(), kProbeRows);
        best_d = std::min(best_d, std::chrono::duration<double>(clk::now() - t0).count());
    }
    const double t_1t = best_g * (static_cast<double>(2 * c.I_moe) / kProbeRows) + best_d * (static_cast<double>(c.D) / kProbeRows);
    const double scale = std::min(6.0, 1.0 + 0.78 * std::max(0, threads - 1));
    const double t_cpu = t_1t / scale;
    const double t_pcie = (static_cast<double>(bytes) / static_cast<double>(ram_n)) / 11.0e9;
    return std::clamp(t_pcie / std::max(1e-9, t_pcie + t_cpu), 0.15, 0.65);
}

}  // namespace

struct CpuExperts::Impl {
    int n_layers = 0, n_exp = 0, D = 0, I = 0, top_k = 0, threads = 1;
    double share = 0.0;
    bool share_auto = false;
    uint32_t share_cut = 0;                   // owns(k): hash(k) < share_cut
    bool active = false, doorbell = false;
    const std::vector<ExpertDesc>* experts = nullptr;
    const uint8_t** d_tab = nullptr;          // the primary GPU's slab table (the elastic tier's)
    const uint8_t** d_full = nullptr;         // that table with the CPU's experts put back (the prompt path)
    const uint8_t** d_masked = nullptr;       // the table as published (the CPU's experts null)
    std::vector<const uint8_t*> cpu_tab;      // [key]: host address of a CPU-owned RAM-tier slab
    int owned = 0;
    uint64_t owned_bytes = 0;
    std::vector<char> db_layer;               // per layer: did launch() take the doorbell path (join_and_add must match)
    // mapped pinned doorbell slots, per layer: xr [kMaxN * D], ridx / rw [kMaxN * top_k], y [kMaxN * D]; flags; the step's target
    float *h_xr = nullptr, *h_rw = nullptr, *h_y = nullptr;
    int* h_ridx = nullptr;
    uint32_t *h_in = nullptr, *h_out = nullptr, *h_target = nullptr;
    float *g_xr = nullptr, *g_rw = nullptr, *g_y = nullptr;   // the GPU's views
    int* g_ridx = nullptr;
    uint32_t *g_in = nullptr, *g_out = nullptr, *g_target = nullptr;
    // the workers
    std::vector<std::thread> pool;
    std::mutex mu, tab_mu;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    uint32_t step_seq = 0;                    // under mu
    std::atomic<uint32_t> live_seq{0};        // the newest step (read by the spinning workers)
    std::atomic<int> job_gen{0};
    SpinBarrier bar;
    // the layer job (written by the leader before job_gen moves)
    struct Job {
        int il = 0, N = 0, n_slots = 0, n_u = 0;
        const uint8_t* slab[kMaxN * 8];
        int gu_code[kMaxN * 8], dn_code[kMaxN * 8], slot0[kMaxN * 8], cnt[kMaxN * 8];
        uint32_t dn_off[kMaxN * 8];
        int slot_of_pair[kMaxN * 8];
        const float* sx[kMaxN * 8];           // per slot: its token's activation (natural order, lane order)
        const float* sxt[kMaxN * 8];
        const float* sa[kMaxN * 8];
        const float* sat[kMaxN * 8];
        const float* w = nullptr;
        float* y = nullptr;
        std::atomic<int> u1{0}, u2{0}, u3{0}, u4{0};
    } job;
    std::vector<float> xt, gu, act, act_t, ye;   // [kMaxN][D], [slots][2I], [slots][I] x2, [slots][D]
    // statistics
    std::atomic<uint64_t> st_layers{0}, st_pairs{0}, st_steps{0}, st_gave_up{0};
    std::atomic<uint64_t> st_busy_ns{0};

    void run_phases() {
        Job& J = job;
        const int ngu = (2 * I) / kRowsGu, ndn = D / kRowsDn;
        const int n1 = J.n_u * ngu, n3 = J.n_u * ndn, n4 = D / kCombine;
        for (int u; (u = J.u1.fetch_add(1)) < n1;) {   // gate/up rows of every CPU expert, for all its tokens at once
            const int e = u / ngu, r0 = (u % ngu) * kRowsGu, s0 = J.slot0[e];
            cpu::dot_rows_fast(J.gu_code[e], J.slab[e] + 2 * I, r0, kRowsGu, D, &J.sx[s0], &J.sxt[s0], J.cnt[e], gu.data() + static_cast<size_t>(s0) * 2 * I + r0, 2 * I);
        }
        bar.wait();
        for (int s; (s = J.u2.fetch_add(1)) < J.n_slots;) {   // SwiGLU / S_xd / FWHT-128 (the GPU's k_act), then the lane order for the down rows
            int e = 0;
            while (e + 1 < J.n_u && J.slot0[e + 1] <= s) ++e;
            cpu::ExpertSlab es;
            es.body = J.slab[e];
            es.gu_code = J.gu_code[e];
            es.dn_code = J.dn_code[e];
            es.dn_off = J.dn_off[e];
            cpu::expert_act(es, I, gu.data() + static_cast<size_t>(s) * 2 * I, 0.0f, false, act.data() + static_cast<size_t>(s) * I);
            cpu::lane_order(act.data() + static_cast<size_t>(s) * I, I, act_t.data() + static_cast<size_t>(s) * I);
        }
        bar.wait();
        for (int u; (u = J.u3.fetch_add(1)) < n3;) {
            const int e = u / ndn, r0 = (u % ndn) * kRowsDn, s0 = J.slot0[e];
            cpu::dot_rows_fast(J.dn_code[e], J.slab[e] + J.dn_off[e], r0, kRowsDn, I, &J.sa[s0], &J.sat[s0], J.cnt[e], ye.data() + static_cast<size_t>(s0) * D + r0, D);
        }
        bar.wait();
        for (int u; (u = J.u4.fetch_add(1)) < n4;) {   // y[t] = sum over the token's CPU pairs, in pick order (as k_peer_combine_signal)
            const int d0 = u * kCombine;
            for (int t = 0; t < J.N; ++t)
                for (int d = d0; d < d0 + kCombine; ++d) {
                    float s = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        const int sl = J.slot_of_pair[t * top_k + k];
                        if (sl >= 0) s = std::fmaf(J.w[t * top_k + k], ye[static_cast<size_t>(sl) * D + d], s);
                    }
                    J.y[static_cast<size_t>(t) * D + d] = s;
                }
        }
        bar.wait();
    }

    // the leader's preparation of layer il: the CPU pairs grouped by expert; false when the layer has none (y is zeroed)
    bool prepare(int il, int N) {
        Job& J = job;
        J.il = il;
        J.N = N;
        const size_t xo = static_cast<size_t>(il) * kMaxN * D, ro = static_cast<size_t>(il) * kMaxN * top_k;
        const int* ridx = h_ridx + ro;
        J.w = h_rw + ro;
        J.y = h_y + xo;
        const int P = N * top_k;
        int ukey[kMaxN * 8], n_u = 0;
        int pair_u[kMaxN * 8];
        {
            std::lock_guard<std::mutex> lk(tab_mu);
            for (int p = 0; p < P; ++p) {
                pair_u[p] = -1;
                const int e = ridx[p];
                if (e < 0 || e >= n_exp) continue;
                const int key = il * n_exp + e;
                const uint8_t* sl = cpu_tab[static_cast<size_t>(key)];
                if (!sl) continue;
                int u = 0;
                while (u < n_u && ukey[u] != key) ++u;
                if (u == n_u) {
                    ukey[n_u] = key;
                    const ExpertDesc& d = (*experts)[static_cast<size_t>(key)];
                    J.slab[n_u] = sl;
                    J.gu_code[n_u] = d.gu_code;
                    J.dn_code[n_u] = d.dn_code;
                    J.dn_off[n_u] = static_cast<uint32_t>(d.dn_off);
                    J.cnt[n_u] = 0;
                    ++n_u;
                }
                pair_u[p] = u;
                ++J.cnt[u];
            }
        }
        if (n_u == 0) {
            std::memset(J.y, 0, static_cast<size_t>(N) * D * sizeof(float));
            return false;
        }
        int s = 0;
        for (int u = 0; u < n_u; ++u) { J.slot0[u] = s; s += J.cnt[u]; J.cnt[u] = 0; }
        bool tok_used[kMaxN] = {};
        for (int p = 0; p < P; ++p) {
            const int u = pair_u[p];
            if (u < 0) { J.slot_of_pair[p] = -1; continue; }
            const int sl = J.slot0[u] + J.cnt[u]++;
            const int t = p / top_k;
            J.slot_of_pair[p] = sl;
            J.sx[sl] = h_xr + xo + static_cast<size_t>(t) * D;
            J.sxt[sl] = xt.data() + static_cast<size_t>(t) * D;
            J.sa[sl] = act.data() + static_cast<size_t>(sl) * I;
            J.sat[sl] = act_t.data() + static_cast<size_t>(sl) * I;
            tok_used[t] = true;
        }
        for (int t = 0; t < N; ++t)
            if (tok_used[t]) cpu::lane_order(h_xr + xo + static_cast<size_t>(t) * D, D, xt.data() + static_cast<size_t>(t) * D);
        J.n_u = n_u;
        J.n_slots = s;
        J.u1.store(0);
        J.u2.store(0);
        J.u3.store(0);
        J.u4.store(0);
        return true;
    }

    // the leader (thread 0) runs a step: waits for each layer's ring, prepares the layer, runs it with the helpers, rings back
    void lead(uint32_t seq, int N) {
        using clk = std::chrono::steady_clock;
        for (int il = 0; il < n_layers; ++il) {
            const auto t0 = clk::now();
            int spins = 0;
            bool go = true;
            while (go && ld_acq(h_in + il) != seq) {
                if (live_seq.load(std::memory_order_acquire) != seq || stop) go = false;   // a newer step began: this one is over
                Q4C_PAUSE();
                if (++spins == 4096) {
                    spins = 0;
                    if (std::chrono::duration<double>(clk::now() - t0).count() > kGiveUpSeconds) { st_gave_up.fetch_add(1); go = false; }
                }
            }
            if (!go) break;
            const auto b0 = clk::now();
            if (prepare(il, N)) {
                st_pairs.fetch_add(static_cast<uint64_t>(job.n_slots));
                publish_job();
                run_phases();
            }
            st_layers.fetch_add(1);
            st_busy_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - b0).count()));
            st_rel(h_out + il, seq);
        }
        st_steps.fetch_add(1);
    }

    // a layer job for the helpers: they take every job in order (the leader cannot publish the next one before all of them passed this one's last barrier)
    void publish_job() {
        job_gen.fetch_add(1, std::memory_order_release);
        if (sleepers.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv_job.notify_all();
        }
    }

    void help() {
        using clk = std::chrono::steady_clock;
        int my_gen = 0;
        for (;;) {
            const int want = my_gen + 1;
            auto t0 = clk::now();
            int spins = 0;
            while (job_gen.load(std::memory_order_acquire) < want) {
                if (stop) return;
                Q4C_PAUSE();
                if (++spins == 4096) {
                    spins = 0;
                    if (std::chrono::duration<double>(clk::now() - t0).count() > kSpinSeconds) {   // idle (between requests): sleep until the next job
                        std::unique_lock<std::mutex> lk(mu);
                        sleepers.fetch_add(1);
                        cv_job.wait(lk, [&] { return stop || job_gen.load(std::memory_order_acquire) >= want; });
                        sleepers.fetch_sub(1);
                        if (stop) return;
                        t0 = clk::now();
                    }
                }
            }
            my_gen = want;
            run_phases();
        }
    }

    void worker(int id) {
        if (id != 0) { help(); return; }
        using clk = std::chrono::steady_clock;
        uint32_t seen = 0;
        for (;;) {
            int N = 1;
            auto t0 = clk::now();
            int spins = 0;
            while (live_seq.load(std::memory_order_acquire) == seen) {
                if (stop) return;
                Q4C_PAUSE();
                if (++spins == 4096) {
                    spins = 0;
                    if (std::chrono::duration<double>(clk::now() - t0).count() > kSpinSeconds) {   // idle between requests: sleep until the next step
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop || step_seq != seen; });
                        if (stop) return;
                        break;
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop) return;
                if (step_seq == seen) continue;
                seen = step_seq;
                N = step_n;
            }
            lead(seen, N);
        }
    }
    int step_n = 1;   // under mu
    std::condition_variable cv_job;
    std::atomic<int> sleepers{0};
};

CpuExperts::CpuExperts() : p_(new Impl) {}
CpuExperts::~CpuExperts() {
    release();
    delete p_;
}

bool CpuExperts::active() const { return p_ && p_->active; }
double CpuExperts::share() const { return p_ ? p_->share : 0.0; }

bool CpuExperts::owns(uint32_t key) const {
    if (!p_ || !p_->active) return false;
    uint32_t h = key * 2654435761u;   // Knuth's multiplicative hash: neighbouring keys spread over the range
    h ^= h >> 15;
    return h < p_->share_cut;
}

void CpuExperts::release() {
    if (!p_) return;
    Impl& P = *p_;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        P.stop = true;
    }
    P.cv.notify_all();
    P.cv_job.notify_all();
    P.live_seq.fetch_add(1);
    for (auto& t : P.pool)
        if (t.joinable()) t.join();
    P.pool.clear();
    if (P.d_full) { cudaFree(P.d_full); P.d_full = nullptr; }
    if (P.d_masked) { cudaFree(P.d_masked); P.d_masked = nullptr; }
    for (void* h : {static_cast<void*>(P.h_xr), static_cast<void*>(P.h_rw), static_cast<void*>(P.h_y), static_cast<void*>(P.h_ridx), static_cast<void*>(P.h_in),
                    static_cast<void*>(P.h_out), static_cast<void*>(P.h_target)})
        if (h) cudaFreeHost(h);
    P.h_xr = P.h_rw = P.h_y = nullptr;
    P.h_ridx = nullptr;
    P.h_in = P.h_out = P.h_target = nullptr;
    P.active = false;
    P.stop = false;
}

bool CpuExperts::init(const GpuModel& model, int threads, double share, std::string& err) {
    release();
    Impl& P = *p_;
    const Q4Cfg& c = model.cfg;
    if (!model.d_slab_ptrs || model.experts.empty()) { err = "CPU experts: the model has no expert table"; return false; }
    if (c.top_k > 8 || (2 * c.I_moe) % kRowsGu || c.D % kRowsDn || c.D % kCombine || c.D % 256 || c.I_moe % 256) { err = "CPU experts: unsupported expert shape"; return false; }
    P.n_layers = c.n_layers;
    P.n_exp = c.n_exp;
    P.D = c.D;
    P.I = c.I_moe;
    P.top_k = c.top_k;
    P.threads = std::max(1, threads);
    P.share_auto = share <= 0.0;
    P.share = P.share_auto ? calibrate_share(model, P.threads) : std::clamp(share, 0.0, 1.0);
    P.share_cut = static_cast<uint32_t>(std::min(4294967295.0, P.share * 4294967296.0));
    P.experts = &model.experts;
    P.d_tab = const_cast<const uint8_t**>(model.d_slab_ptrs);
    const size_t n = model.experts.size();
    P.cpu_tab.assign(n, nullptr);
    P.db_layer.assign(static_cast<size_t>(c.n_layers), 0);
    const size_t L = static_cast<size_t>(c.n_layers), xs = L * kMaxN * c.D, rs = L * kMaxN * c.top_k;
    const unsigned fl = cudaHostAllocPortable | cudaHostAllocMapped;
    cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_xr), xs * sizeof(float), fl);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_y), xs * sizeof(float), fl);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_rw), rs * sizeof(float), fl);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_ridx), rs * sizeof(int), fl);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_in), L * sizeof(uint32_t), fl);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_out), L * sizeof(uint32_t), fl);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void**>(&P.h_target), sizeof(uint32_t), fl);
    if (e != cudaSuccess) { err = cu_err(e, "pinned doorbell slots"); release(); return false; }
    std::memset(P.h_in, 0, L * sizeof(uint32_t));
    std::memset(P.h_out, 0, L * sizeof(uint32_t));
    *P.h_target = 0;
    e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.g_xr), P.h_xr, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.g_y), P.h_y, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.g_rw), P.h_rw, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.g_ridx), P.h_ridx, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.g_in), P.h_in, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.g_out), P.h_out, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&P.g_target), P.h_target, 0);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_full), n * sizeof(void*));
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&P.d_masked), n * sizeof(void*));
    if (e == cudaSuccess) e = cudaMemcpy(P.d_full, P.d_tab, n * sizeof(void*), cudaMemcpyDeviceToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(P.d_masked, P.d_tab, n * sizeof(void*), cudaMemcpyDeviceToDevice);
    if (e != cudaSuccess) { err = cu_err(e, "tables"); release(); return false; }
    const size_t slots = static_cast<size_t>(kMaxN) * c.top_k;
    P.xt.assign(static_cast<size_t>(kMaxN) * c.D, 0.0f);
    P.gu.assign(slots * 2 * c.I_moe, 0.0f);
    P.act.assign(slots * c.I_moe, 0.0f);
    P.act_t.assign(slots * c.I_moe, 0.0f);
    P.ye.assign(slots * c.D, 0.0f);
    P.bar.n = P.threads;
    P.step_seq = 0;
    P.live_seq.store(0, std::memory_order_relaxed);
    P.job_gen.store(0, std::memory_order_relaxed);
    P.sleepers.store(0, std::memory_order_relaxed);
    P.st_layers = 0; P.st_pairs = 0; P.st_steps = 0; P.st_gave_up = 0; P.st_busy_ns = 0;
    P.stop = false;
    P.active = true;
    for (int i = 0; i < P.threads; ++i) P.pool.emplace_back([this, i] { p_->worker(i); });
    return true;
}

bool CpuExperts::set_tables(const std::vector<const uint8_t*>& gpu_tab, const std::vector<const uint8_t*>& cpu_tab, std::string& err) {
    Impl& P = *p_;
    if (!P.active || gpu_tab.size() != P.cpu_tab.size() || cpu_tab.size() != P.cpu_tab.size()) return true;
    std::vector<const uint8_t*> full = gpu_tab;
    int owned = 0;
    uint64_t bytes = 0;
    for (size_t k = 0; k < full.size(); ++k)
        if (cpu_tab[k]) {
            full[k] = cpu_tab[k];   // pinned host memory: the same address on the GPU (unified addressing), so the prompt path reads it in place as before
            ++owned;
            bytes += static_cast<uint64_t>((*P.experts)[k].body_bytes);
        }
    cudaError_t e = cudaMemcpy(P.d_full, full.data(), full.size() * sizeof(void*), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(P.d_masked, gpu_tab.data(), gpu_tab.size() * sizeof(void*), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = cu_err(e, "table upload"); return false; }
    {
        std::lock_guard<std::mutex> lk(P.tab_mu);
        P.cpu_tab = cpu_tab;
    }
    P.owned = owned;
    P.owned_bytes = bytes;
    return true;
}

void CpuExperts::set_doorbell(bool on) {
    if (p_) p_->doorbell = on && p_->active;
}

void CpuExperts::launch_peer_step(int N) {
    Impl& P = *p_;
    if (!P.active || !P.doorbell || N < 1 || N > kMaxN) return;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        ++P.step_seq;
        if (P.step_seq == 0) ++P.step_seq;   // 0 is the flags' initial value
        *P.h_target = P.step_seq;
        P.step_n = N;
        P.live_seq.store(P.step_seq, std::memory_order_release);
    }
    P.cv.notify_all();
}

void CpuExperts::launch(int il, int N, const float* d0_xr, const int* d0_ridx, const float* d0_rw, cudaStream_t s0) {
    Impl& P = *p_;
    if (!P.active) return;
    const size_t lb = static_cast<size_t>(il) * P.n_exp;
    const bool db = P.doorbell && N <= kMaxN;
    P.db_layer[static_cast<size_t>(il)] = db ? 1 : 0;
    if (db) {
        const size_t xo = static_cast<size_t>(il) * kMaxN * P.D, ro = static_cast<size_t>(il) * kMaxN * P.top_k;
        peer_db_send(d0_xr, d0_ridx, d0_rw, P.g_xr + xo, P.g_ridx + ro, P.g_rw + ro, N * P.D, N * P.top_k, P.g_in + il, P.g_target, s0);
    } else {   // the GPU computes the layer's CPU experts too, in place over PCIe as without the helper
        cudaMemcpyAsync(P.d_tab + lb, P.d_full + lb, static_cast<size_t>(P.n_exp) * sizeof(void*), cudaMemcpyDeviceToDevice, s0);
    }
}

void CpuExperts::join_and_add(int il, int N, float* d0_y, cudaStream_t s0) {
    Impl& P = *p_;
    if (!P.active) return;
    const size_t lb = static_cast<size_t>(il) * P.n_exp;
    if (P.db_layer[static_cast<size_t>(il)]) {
        const size_t xo = static_cast<size_t>(il) * kMaxN * P.D;
        peer_db_wait_add(d0_y, P.g_y + xo, N * P.D, P.g_out + il, P.g_target, s0);
    } else {
        cudaMemcpyAsync(P.d_tab + lb, P.d_masked + lb, static_cast<size_t>(P.n_exp) * sizeof(void*), cudaMemcpyDeviceToDevice, s0);
    }
}

std::string CpuExperts::report() const {
    if (!p_ || !p_->active) return "CPU experts: off";
    const Impl& P = *p_;
    char b[400];
    const uint64_t L = P.st_layers.load();
    std::snprintf(b, sizeof b, "CPU experts: %d threads (%s), share %.2f%s: %d RAM-tier experts (%.2f GiB); %llu steps, %llu layers, %llu (token, expert) pairs, %.1f us per layer busy%s",
                  P.threads, cpu::fast_available() ? "AVX2" : "portable", P.share, P.share_auto ? " (auto)" : "", P.owned, P.owned_bytes / 1073741824.0, static_cast<unsigned long long>(P.st_steps.load()),
                  static_cast<unsigned long long>(L), static_cast<unsigned long long>(P.st_pairs.load()), L ? P.st_busy_ns.load() / 1e3 / static_cast<double>(L) : 0.0,
                  P.st_gave_up.load() ? " (some steps were abandoned: a layer did not ring)" : "");
    return b;
}

}  // namespace strata::q4lite
