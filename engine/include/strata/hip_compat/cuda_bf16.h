#pragma once
// HIP: CUDA's bfloat16 names on ROCm's hip_bf16.h (same conversion functions: __float2bfloat16, __bfloat162float, __bfloat1622float2).
// hip_bf16.h defines its own __shfl_*_sync overloads, so the shim's macros of those names (intrinsics.hpp) are set aside while it is read.
#pragma push_macro("__shfl_xor_sync")
#pragma push_macro("__shfl_down_sync")
#pragma push_macro("__shfl_up_sync")
#pragma push_macro("__shfl_sync")
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#include <hip/hip_bf16.h>
#pragma pop_macro("__shfl_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_xor_sync")
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;
// not in ROCm's header: two floats, each rounded to nearest even
__host__ __device__ inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b)); }
