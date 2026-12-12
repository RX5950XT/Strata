// src/q4lite/q4_gemv.hpp - see q4_gemv.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// out[t * out_stride + r] = sum_k W[r][k] * x[t * K + k] for a packed S8_K matrix (q int8 [rows][K], ep fp32 [rows][K / 64]); N >= 1 tokens (chunked by 16 above 16), K % 256 == 0.
void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// windows of 2..8 tokens (returns false for other N): the row-blocked kernel, bit-identical to gemv_s8_split / gemv_s8f, faster (STRATA_Q4_WIN_NT=0 off)
bool gemv_s8_win(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
bool gemv_s8f_win(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// out[t * out_stride + r] = silu(Wg[r] . x[t]) * (Wu[r] . x[t]) over two packed S8_K matrices (shared-expert gate + up), N >= 1 tokens, K % 256 == 0.
void gemv2_swiglu_s8_split(const int8_t* qg, const float* epg, const int8_t* qu, const float* epu, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// the same over the file form of an S8_K matrix (262-byte superblocks), bit-identical to gemv_s8_split of the packed copy; N = 1..16, K % 256 == 0
void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// multi-token GEMV over the file form of an S6_K matrix (198-byte superblocks, e.g. GDN qkv/z in verify windows); N = 2..16, K % 256 == 0
void gemv_s6f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

// fast Q8_0 dp4a GEMM over a packed or file-form S8_K matrix (e.g. DFlash2 drafter lm_head); N = 1..8, K % 256 == 0; xq [N*K], xd [N*(K/32)] scratch
void gemv_s8_dp4a(const int8_t* q, const float* ep, int rows, int K, const float* x, int8_t* xq, float* xd, int N, float* out, int out_stride, cudaStream_t s);
void gemv_s8f_dp4a(const uint8_t* W, int rows, int K, const float* x, int8_t* xq, float* xd, int N, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
