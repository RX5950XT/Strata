// src/q4lite/q4_peer.hpp - dual-GPU routed-expert tier for strata-q4-lite (--expert-gpu DEV).
//
// Holds the hottest host-spilled expert slabs on a second CUDA GPU (e.g. RTX 3060 Ti 8 GB beside an RTX 5060 Ti 16 GB)
// and computes them in parallel with the primary GPU's MoE pass.  Only the per-token rotated hidden state xr [N, D],
// router indices/weights [N, top_k] and the peer's combined output y_peer [N, D] cross PCIe via pinned mapped host buffers
// (~16 KiB per layer at N = 1, ~128 KiB at N = 8).  Null slab entries on each GPU skip the other GPU's experts cleanly.
#pragma once

#include "q4_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

struct ElasticPeerView {
    const uint8_t* arena = nullptr;
    uint64_t arena_lo = 0, arena_hi = 0, prefix = 0;
    const std::vector<uint64_t>* off = nullptr;
    const std::vector<uint64_t>* end = nullptr;
    const std::vector<uint8_t>* is_ssd = nullptr;
};

class PeerExperts final : public ExpertPeer {
public:
    PeerExperts();
    ~PeerExperts() override;
    PeerExperts(const PeerExperts&) = delete;
    PeerExperts& operator=(const PeerExperts&) = delete;

    // Copies the hottest slabs in [prefix, arena_hi) onto dev1 up to its free VRAM minus reserve_bytes.
    // Sets peer_mask_out[k] = 1 for every expert placed on dev1.  Leaves current device on dev0.
    bool init(int dev0, int dev1, const GpuModel& model, const ElasticPeerView& view, int max_tokens, uint64_t reserve_bytes,
              std::vector<uint8_t>& peer_mask_out, std::string& err);
    void release();
    bool active() const;
    int count() const;
    uint64_t bytes() const;

    void set_doorbell(bool on) override;
    void launch_peer_step(int N) override;
    void send_input(int il, int N, const float* d0_xr, cudaStream_t s0) override;
    void launch(int il, int N, const float* d0_xr, const int* d0_ridx, const float* d0_rw, cudaStream_t s0) override;
    void join_and_add(int il, int N, float* d0_y, cudaStream_t s0) override;
    std::string report() const override;

    // RAM-tier experts this GPU computes too (STRATA_Q4_PEER_HOST): host_ptrs[k] is the pinned host address of expert k when
    // this GPU reads it over its own PCIe link (the primary GPU's table holds nullptr for it), else nullptr.  Called from the
    // elastic tier's publish(), between two forward() calls.
    bool set_host_table(const std::vector<const uint8_t*>& host_ptrs, std::string& err);

private:
    struct Impl;
    Impl* p_ = nullptr;
};

// The doorbell kernels of the peer path, for a helper beside the primary GPU (q4_cpu_experts.hpp): copy (xr, ridx, rw) into a mapped pinned slot and ring the
// helper (in_flag = *target); wait until the helper rings back (out_flag >= *target) and add its y.  Pointers are the primary GPU's views of mapped pinned memory.
void peer_db_send(const float* xr, const int* ridx, const float* rw, float* h_xr, int* h_ridx, float* h_rw, int n_x, int n_r, uint32_t* h_in_flag, const uint32_t* h_target,
                  cudaStream_t s);
void peer_db_wait_add(float* y, const float* h_y, int n_x, const uint32_t* h_out_flag, const uint32_t* h_target, cudaStream_t s);

}  // namespace strata::q4lite
