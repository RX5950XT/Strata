// src/q4lite/q4_cpu_experts.hpp - the CPU computes part of the RAM-tier routed experts (--cpu-experts), in parallel with the GPU.
//
// Without it every routed expert that is not on the card is read by the GPU kernels in place over PCIe.  With it a share of those experts (chosen by a
// hash of the (layer, expert) key, so the split follows the tier as the usage swaps move experts) is computed by CPU worker threads from the same pinned
// copy, while the GPU computes its own experts and reads the rest over the link: the two paths add up (Infernix's split of the misses between the CPU
// team and the link, docs/maintainer/qwen3_5-122b-offload-design.md section 11.4 there).
//
// It is the dual-GPU helper's protocol (q4_peer.hpp, ExpertPeer) with the CPU in place of the second GPU:
//   decode and verify (N <= 16, doorbell on): per MoE layer the GPU copies (xr, ridx, rw) into a mapped pinned slot and rings; the workers compute the
//   CPU-owned (token, expert) pairs bit for bit as the GPU kernels would (q4_moe_cpu_fast.hpp), combine them in a mapped y slot and ring back; the GPU skips
//   those experts (null slab entries) and adds the CPU's y after its own merge.
//   prompts (N > 16, or the doorbell off): the GPU computes everything, as without the helper: the layer's slab entries of the CPU experts are put back for
//   the layer and taken out again after it (two 2 KiB device copies), so the prompt path is the plain one.
// Only with the elastic tier, without a second GPU and without the SSD tier.
#pragma once

#include "q4_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

class CpuExperts final : public ExpertPeer {
public:
    CpuExperts();
    ~CpuExperts() override;
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    // threads >= 1 workers; share in (0, 1] is the fraction of RAM-tier experts the CPU owns, or <= 0 to calibrate from the host's speed on the model's codes
    bool init(const GpuModel& model, int threads, double share, std::string& err);
    void release();
    bool active() const;
    double share() const;
    // does the CPU own expert key k (when it is in the RAM tier)?  A fixed hash of k, so the choice is the same at every publish
    bool owns(uint32_t key) const;
    // from the elastic tier's publish(), between forward() calls: gpu_tab = the primary GPU's slab table as uploaded (nullptr for the CPU's experts),
    // cpu_tab[k] = the host address of the slab of a CPU expert, else nullptr
    bool set_tables(const std::vector<const uint8_t*>& gpu_tab, const std::vector<const uint8_t*>& cpu_tab, std::string& err);

    void set_doorbell(bool on) override;
    void launch_peer_step(int N) override;
    void launch(int il, int N, const float* d0_xr, const int* d0_ridx, const float* d0_rw, cudaStream_t s0) override;
    void join_and_add(int il, int N, float* d0_y, cudaStream_t s0) override;
    std::string report() const override;

private:
    struct Impl;
    Impl* p_ = nullptr;
};

}  // namespace strata::q4lite
