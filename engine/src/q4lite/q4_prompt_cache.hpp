// src/q4lite/q4_prompt_cache.hpp - what --serve keeps of the prompts it has read, so that a prompt which leaves the resident tokens before their end is not read again from its start: the answer is
// asked for again, an earlier message is edited, the client leaves the thinking out of the next prompt, or another chat comes in between.
//
// The recurrent (GDN) state cannot be rewound, so checkpoints of it are taken while a prompt is read (Q4Engine::ckpt_save, with the DFlash2 ring).  The KV rows are addressed by position: while a chat is
// resident a checkpoint needs none of them.  A chat that has to make room is parked: its KV rows go to host RAM too.  Both copies are exact, so the state is the one that was there.
#pragma once

#include "q4_df2.hpp"
#include "q4_engine.hpp"

#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <list>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace strata::q4lite {

constexpr int kCkptMinPos = 256;   // a checkpoint below this position is not worth its RAM: so few tokens are read again at once

template <class Mm>   // Mm: the pictures a state was built with (q4_serve.hpp ResidentMm)
class PromptCache {
public:
    using Fits = std::function<bool(const Mm&, int cells)>;   // do the first `cells` positions of the new prompt hold the same pictures

    // budget: host RAM for the parked chats and all checkpoints; 0 = off
    PromptCache(Q4Engine& e, Q4Df2* d, uint64_t budget) : e_(e), d_(d), budget_(budget), state_b_(e.ckpt_bytes()) {
        if (state_b_ && d_) ring_b_ = d_->ring_bytes();
    }
    bool on() const { return budget_ > 0 && state_b_ > 0; }
    size_t ckpt_bytes() const { return state_b_ + ring_b_; }

    // checkpoint of the live state, which stands at `pos`.  A failure only costs the checkpoint.
    void mark(int pos) {
        if (!on() || pos < kCkptMinPos || (!live_.empty() && live_.back().pos >= pos)) return;
        Block b = pinned_block();
        std::string err;
        if (!b) return;
        if (!e_.ckpt_save(b.get(), err) || (d_ && !d_->ring_copy(b.get() + state_b_, true, err))) {
            std::fprintf(stderr, "q4-lite: prompt cache: checkpoint at %d: %s\n", pos, err.c_str());
            return;
        }
        live_.push_back({pos, std::move(b)});
        thin(live_);
    }
    // the live state goes on from `pos`: the KV rows above it are overwritten
    void keep_to(int pos) {
        while (!live_.empty() && live_.back().pos > pos) live_.pop_back();
    }

    // `ids` does not continue the live state (tok[0 .. fed), pictures mm).  Puts back the longest kept state that is a prefix of ids and returns its position; 0: there is none (the caller resets).
    int seek(const std::vector<int>& tok, int fed, const Mm& mm, const std::vector<int>& ids, const Fits& fits) {
        if (!on()) return 0;
        int best = find(tok, fed, mm, live_, ids, fits);
        int at = best >= 0 ? live_[best].pos : 0;
        auto from = parked_.end();
        for (auto it = parked_.begin(); it != parked_.end(); ++it) {
            const int i = find(it->tok, static_cast<int>(it->tok.size()), it->mm, it->ck, ids, fits);
            if (i >= 0 && it->ck[i].pos > at) { best = i; at = it->ck[i].pos; from = it; }
        }
        std::list<Chat> src;   // out of the list while the live chat is parked: it must not be evicted for it
        if (from != parked_.end()) src.splice(src.begin(), parked_, from);
        if (worth(fed, src.empty() ? at : 0)) park(tok, fed, mm);
        std::string err;
        bool ok = at > 0;
        if (ok && !src.empty()) {
            const Chat& c = src.front();
            e_.reset();
            ok = e_.kv_copy(c.kv.get(), c.cells, at, false, err);
            live_.assign(c.ck.begin(), c.ck.begin() + best + 1);
        }
        if (ok) {
            keep_to(at);
            const uint8_t* b = live_.back().state.get();
            ok = e_.ckpt_restore(b, at, err) && (!d_ || d_->ring_copy(const_cast<uint8_t*>(b) + state_b_, false, err));
        }
        const bool was_parked = !src.empty();
        if (was_parked && (!ok || worth(src.front().cells, at))) parked_.splice(parked_.end(), src);
        if (!ok) {
            live_.clear();
            if (at > 0) std::fprintf(stderr, "q4-lite: prompt cache: going back to %d: %s\n", at, err.c_str());
            return 0;
        }
        std::fprintf(stderr, "q4-lite: prompt cache: back to token %d of %d (%s); %d parked, %.2f GiB\n", at, static_cast<int>(ids.size()), was_parked ? "a parked chat" : "this chat",
                     static_cast<int>(parked_.size()), used() / 1073741824.0);
        return at;
    }

private:
    using Block = std::shared_ptr<uint8_t>;
    struct Ckpt { int pos; Block state; };
    struct Chat { std::vector<int> tok; Mm mm; std::vector<Ckpt> ck; Block kv; int cells; };

    static constexpr size_t kMost = 8;                 // checkpoints per chat
    static constexpr uint64_t kRamFree = 6ull << 30;   // RAM left to everything else

    // is it worth RAM to park a chat of `total` tokens of which `kept` stay on the card
    static bool worth(int total, int kept) { return total - kept > std::max(2048, kept); }

    static int find(const std::vector<int>& tok, int fed, const Mm& mm, const std::vector<Ckpt>& ck, const std::vector<int>& ids, const Fits& fits) {
        const int m = std::min({fed, static_cast<int>(tok.size()), static_cast<int>(ids.size()) - 1});   // at least one token is read: its logits give the next one
        const int common = static_cast<int>(std::mismatch(tok.begin(), tok.begin() + std::max(0, m), ids.begin()).first - tok.begin());
        for (int i = static_cast<int>(ck.size()) - 1; i >= 0; --i)
            if (ck[i].pos <= common && fits(mm, ck[i].pos)) return i;
        return -1;
    }

    // over kMost checkpoints: the one whose neighbours are closest together goes; the first (the system prompt) and the last two stay
    static void thin(std::vector<Ckpt>& ck) {
        while (ck.size() > kMost) {
            size_t k = 1;
            for (size_t i = 2; i + 2 < ck.size(); ++i)
                if (ck[i + 1].pos - ck[i - 1].pos < ck[k + 1].pos - ck[k - 1].pos) k = i;
            ck.erase(ck.begin() + static_cast<std::ptrdiff_t>(k));
        }
    }

    void park(const std::vector<int>& tok, int fed, const Mm& mm) {
        if (e_.pos() == fed) mark(fed);   // its end too: the chat goes on from there
        if (live_.empty()) return;
        const int cells = live_.back().pos;
        const size_t kvb = e_.kv_bytes(cells);
        while (!parked_.empty() && (used() + kvb > budget_ || !ram_for(kvb))) parked_.pop_front();
        if (used() + kvb > budget_ || !ram_for(kvb)) return;
        Block kv(new (std::nothrow) uint8_t[kvb], std::default_delete<uint8_t[]>());
        std::string err;
        if (!kv || !e_.kv_copy(kv.get(), cells, cells, true, err)) {
            std::fprintf(stderr, "q4-lite: prompt cache: parking %d tokens: %s\n", cells, kv ? err.c_str() : "out of memory");
            return;
        }
        parked_.push_back({std::vector<int>(tok.begin(), tok.begin() + cells), mm, live_, std::move(kv), cells});
    }

    uint64_t used() const {
        uint64_t n = live_.size() * ckpt_bytes();
        for (const Chat& c : parked_) n += c.ck.size() * ckpt_bytes() + e_.kv_bytes(c.cells);
        return n;
    }
    static bool ram_for(uint64_t bytes) {
        const uint64_t a = platform::available_physical_memory();
        return a == 0 || a > bytes + kRamFree;
    }

    // page-locked (the copy runs at the full speed of the link); a few freed blocks are kept, because locking a new one takes longer than filling it
    Block pinned_block() {
        void* p = nullptr;
        if (!free_->empty()) { p = free_->back(); free_->pop_back(); }
        else if (!ram_for(ckpt_bytes()) || cudaMallocHost(&p, ckpt_bytes()) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
        return Block(static_cast<uint8_t*>(p), [pool = free_](uint8_t* q) { if (pool->size() < 4) pool->push_back(q); else cudaFreeHost(q); });
    }

    Q4Engine& e_;
    Q4Df2* d_;
    uint64_t budget_;
    size_t state_b_ = 0, ring_b_ = 0;
    std::shared_ptr<std::vector<void*>> free_ = std::make_shared<std::vector<void*>>();
    std::vector<Ckpt> live_;     // of the resident chat, by position
    std::list<Chat> parked_;     // the least recently used first
};

// where the read of ids[start ..) stops for a checkpoint: the end of the first message (the system prompt: other chats begin with it) and the start of the last one (the header of the answer: the
// same question asked again, and a client that leaves the thinking out, go back to there)
inline std::vector<int> prompt_stops(const std::vector<int>& ids, int start, int im_start) {
    std::vector<int> at;
    int seen = 0, last = 0;
    start = std::max(start, kCkptMinPos - 1);
    for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
        if (ids[i] != im_start) continue;
        if (++seen == 2 && i > start) at.push_back(i);
        last = i;
    }
    if (last > start && (at.empty() || last > at.back())) at.push_back(last);
    return at;
}

}  // namespace strata::q4lite
