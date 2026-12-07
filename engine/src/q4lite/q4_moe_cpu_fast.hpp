// src/q4lite/q4_moe_cpu_fast.hpp - the routed-expert row dots of q4_moe_cpu.hpp, fast (AVX2 + FMA on x86-64), for the CPU expert helper (q4_cpu_experts.hpp).
//
// BIT-IDENTICAL to cpu::dot_row (and so to the GPU kernels' float-activation path): lane l of 32 owns the weights 8l .. 8l+7 of every 256-weight superblock,
//     s = 0; for j in 0..7: s = fma(q_j, x_j, s);   acc_l = fma(eff[l / 8], s, acc_l)
// and the 32 lane sums are added by the butterfly of dot_row.  The AVX2 code keeps 8 lanes in one register, so it needs the activation in "lane order":
//     xt[sb * 256 + j * 32 + l] = x[sb * 256 + 8 * l + j]          (lane_order below; once per activation row, reused by every weight row)
// Without AVX2 (other CPUs, other architectures) the same calls run cpu::dot_row.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::q4lite::cpu {

bool fast_available();                                   // AVX2 + FMA usable on this CPU (and compiled in)
void lane_order(const float* x, int K, float* xt);       // K % 256 == 0

// out[t * out_stride + r] = dot(W row (row0 + r), x_t) for r < nrows, t < ntok.  W [rows, K] of `code` (rows of K / 256 superblocks); x[t] the activation rows (natural
// order, for the portable path), xt[t] the same rows in lane order.  e8p: the 256 x 8 E8P table (null: the built-in one).
void dot_rows_fast(int code, const uint8_t* W, int row0, int nrows, int K, const float* const* x, const float* const* xt, int ntok, float* out, size_t out_stride,
                   const uint8_t* e8p = nullptr);

}  // namespace strata::q4lite::cpu
