// src/q4lite/q4_df2.hpp - the DFlash2 block drafter of Qwen4-35B-A3B on strata-q4-lite (RadixArk/Qwen4-35B-A3B-Dflash2, packed by terminal/tools/dflash2_pack.py).
//
// The model (terminal/tools/dflash2/dflash2_ref.py is the reference this follows step for step): 5 GQA layers of hidden 2048 (16 query heads, 2 K/V heads of 128,
// ff 6144) that read the target's hidden states as context and, from the last committed token (the anchor) plus 7 mask tokens, propose 7 tokens in one pass.
//
//   context  taps (5 x 2048 per committed row: the BLOCK INPUT of target layers 20, 24, 28, 32, 36 = the mixed input of their attention, Q4Engine::set_taps)
//            -> fc (10240 -> 2048) -> hidden_norm -> per layer K (k_norm + rope) and V -> ring slot pos % 2048
//   block    8 rows: embed(anchor), embed(mask) x 7 (the target's embedding); per layer
//              rms -> dynamic 2-tap conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the ring (sliding window 2048) + the block's own 8 keys
//              -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up -> silu * up -> down -> conv (finish) + residual
//   select   final norm -> the target's lm_head (rows 1..7) -> top-16 -> a rank-256 bilinear score between the previous pick and each candidate, walked left to right
//
// The ring holds only COMMITTED rows, the block's keys stay outside it, so a rejected draft leaves nothing to roll back.  Weights are the pack's Q8_0 matrices
// (planar int8 + fp32 scales on the card), float activations; the selector's two codebooks stay bf16 (only gathered rows are read).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::q4lite {

class Q4Engine;

class Q4Df2 {
public:
    static constexpr int kRows = 8;           // block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing = 2048;        // ring slots per layer (the sliding window)

    Q4Df2();
    ~Q4Df2();
    Q4Df2(const Q4Df2&) = delete;
    Q4Df2& operator=(const Q4Df2&) = delete;

    // reads the pack onto the current device
    bool load(const std::string& pack_path, std::string& err);
    // the target's embedding and head, its stream; allocates the scratch and arms the engine's taps (block input of each pack target layer + 1)
    bool bind(Q4Engine& eng, std::string& err);
    const std::vector<int>& target_layers() const;   // the pack's target ids (19, 23, ...)

    void reset();                                     // an empty ring: the next draft starts cold
    // n committed rows of taps (device [n][taps * 2048]) at positions pos0 .. pos0 + n - 1 (any n: done in pieces)
    bool context(const float* taps_dev, int n, int pos0, std::string& err);
    // the block for `anchor` at position `pos` (all positions < pos committed): ndraft <= 7 drafts (and the selector's probability of each)
    bool draft(int anchor, int pos, int ndraft, int* drafts, float* probs, std::string& err);
    int ctx_hi() const;                               // one past the highest committed position fed (0 after reset)
    size_t ring_bytes() const;                        // prompt checkpoints (q4_prompt_cache.hpp): the ring and its positions, to a host block (save) or back from it
    bool ring_copy(uint8_t* host, bool save, std::string& err);
    // one round of drafter work after a verify window, as one graph: the kept rows of the window's taps (rows 0 .. keep - 1, positions pos0 ...) into
    // the context, then the block for the next token at pos0 + keep.  chain_dev: keep and that token come from the device (the window's keep and argmax
    // rows: greedy, no host sync between the verify and the draft); chain_host: from the host (sampling).  Both only enqueue, with the copy of the drafts
    // to the host; chain_take reads them after the stream has synchronized.  The plain context() / draft() calls stay for the other paths.
    bool chain_dev(const float* taps_dev, const int* d_keep, const int* d_am, int pos0, int ndraft, std::string& err);
    bool chain_host(const float* taps_dev, int keep, int anchor, int pos0, int ndraft, std::string& err);
    void chain_take(int keep, int pos0, int ndraft, int* drafts, float* probs);

    uint64_t bytes() const;                           // device bytes held
    double ms_ctx = 0, ms_draft = 0;
    long rounds = 0, ctx_rows = 0;
    long graph_builds = 0;                            // eager warm-ups and captures of the drafter's graphs so far (a round with one is not a fair time sample)

private:
    bool chain_launch(const float* taps_dev, int ndraft, std::string& err);
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::q4lite
