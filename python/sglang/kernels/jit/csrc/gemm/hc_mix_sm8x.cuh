// SPDX-License-Identifier: Apache-2.0
// SM8x deterministic gated hyper-connection mix with optional fused grouped
// Gemma RMSNorm for M = 1..16 rows (4 streams x 2048 hidden, rank 256).
// Adapted from hc_mix_sm120.cuh for SM8x (no PDL, 16-byte vector accesses).
//
// Computes:
//   normed = bf16(x * rsqrt(mean_g(x^2) + eps) * (1 + w))   [when fused]
//   t      = bf16(silu((normed @ down^T) / 4))
//   gate   = sigmoid(t @ up^T)
//   mixed  = bf16(sum_g(gate_g * normed_g) / 4)
//
// Three kernels cover the full small-batch envelope for M = 1..16:
//   shared norm kernel + tiled down kernel + up_mix kernel (3 launches;
//   weights are streamed once across the entire 4-row tile).
//
// Both projections accumulate in FP32 on m16n8k16 tensor cores and every
// cross-warp reduction uses one fixed tree order, so repeated launches agree
// bit for bit and each row is independent of other rows in its batch. The
// fused normalization is deterministic and agrees with grouped_gemma_rmsnorm
// within BF16 rounding.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::hc_mix_sm8x {

namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams = 4;
constexpr int kHidden = 2048;
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = 256;
constexpr int kMaxRows = 16;
// A lane loads 16 BF16 values (32 bytes) at a time; four lanes span 64.
constexpr int kVector = 16;
constexpr int kSpan = 4 * kVector;
constexpr float kInvStreams = 1.0f / static_cast<float>(kStreams);
constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
constexpr uint32_t kFull = 0xffffffffu;

// Down projection: 16 warps, each projecting 512 input columns.
constexpr int kSlices = 16;
constexpr int kDownThreads = kSlices * 32;
constexpr int kDownChunks = kWidth / kSlices / kSpan;
// Tiled down CTA owns 4 rank rows.
constexpr int kTileRankRows = 4;

// Tiled normalization: one CTA per (row, stream), 128 threads x 16 values = 2048.
constexpr int kNormThreads = kHidden / kVector;
constexpr int kPrefetchStep = 256;
constexpr int kWeightBytes = kRank * kWidth * static_cast<int>(sizeof(bf16));

// Up projection: 4 warps, each producing 2 output columns.
constexpr int kUpWarps = 4;
constexpr int kUpChunks = kRank / kSpan;

struct alignas(32) u32x8 {
  uint32_t v[8];
};

// SM8x has 16-byte global accesses; a lane's 32-byte value is two of them.
#define HC_MIX_SM8X_LOAD(QUAL, r, ptr)                                                                                 \
  asm volatile(                                                                                                        \
      "ld.global" QUAL ".v4.b32 {%0, %1, %2, %3}, [%8];\n\t"                                                           \
      "ld.global" QUAL ".v4.b32 {%4, %5, %6, %7}, [%8+16];"                                                            \
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]), "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7]) \
      : "l"(ptr)                                                                                                       \
      : "memory")
#define HC_MIX_SM8X_STORE(r, ptr)                    \
  asm volatile(                                      \
      "st.global.v4.b32 [%0], {%1, %2, %3, %4};\n\t" \
      "st.global.v4.b32 [%0+16], {%5, %6, %7, %8};"  \
      :                                              \
      : "l"(ptr),                                    \
        "r"(r.v[0]),                                 \
        "r"(r.v[1]),                                 \
        "r"(r.v[2]),                                 \
        "r"(r.v[3]),                                 \
        "r"(r.v[4]),                                 \
        "r"(r.v[5]),                                 \
        "r"(r.v[6]),                                 \
        "r"(r.v[7])                                  \
      : "memory")

__device__ __forceinline__ u32x8 load_weight(void const* ptr) {
  u32x8 r;
  HC_MIX_SM8X_LOAD(".nc.L1::no_allocate.L2::256B", r, ptr);
  return r;
}

__device__ __forceinline__ u32x8 load_value(void const* ptr) {
  u32x8 r;
  HC_MIX_SM8X_LOAD("", r, ptr);
  return r;
}

__device__ __forceinline__ void prefetch_l2(void const* ptr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr) : "memory");
}

__device__ __forceinline__ void store_value(void* ptr, u32x8 const& r) {
  HC_MIX_SM8X_STORE(r, ptr);
}

__device__ __forceinline__ float low_value(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float high_value(uint32_t pair) {
  return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ float sigmoid(float value) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-value)));
}

// Tiled m16n8k16 step (A rows 0..7 in low, A rows 8..15 in high).
__device__ __forceinline__ void mma16_tile(float (&acc)[4], u32x8 const& low, u32x8 const& high, u32x8 const& b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(low.v[2 * i]),
          "r"(high.v[2 * i]),
          "r"(low.v[2 * i + 1]),
          "r"(high.v[2 * i + 1]),
          "r"(b.v[2 * i]),
          "r"(b.v[2 * i + 1]));
  }
}

}  // namespace

// --- Kernels ---

template <bool PREFETCH>
__global__ void __launch_bounds__(kNormThreads) norm_tile_kernel(
    bf16 const* __restrict__ x,
    bf16 const* __restrict__ norm_w,
    bf16 const* __restrict__ down,
    bf16 const* __restrict__ up,
  bf16* __restrict__ normed,
  float eps) {
  __shared__ float s_square[kNormThreads / 32];

  int const tid = threadIdx.x;
  int64_t const offset = static_cast<int64_t>(blockIdx.x) * kHidden + tid * kVector;
  u32x8 const scale = load_weight(norm_w + (blockIdx.x % kStreams) * kHidden + tid * kVector);
  u32x8 value = load_value(x + offset);
  if constexpr (PREFETCH) {
    int const threads = gridDim.x * kNormThreads;
    int const begin = (blockIdx.x * kNormThreads + tid) * kPrefetchStep;
    char const* bytes = reinterpret_cast<char const*>(down);
    for (int at = begin; at < kWeightBytes; at += threads * kPrefetchStep) {
      prefetch_l2(bytes + at);
    }
    bytes = reinterpret_cast<char const*>(up);
    for (int at = begin; at < kWeightBytes; at += threads * kPrefetchStep) {
      prefetch_l2(bytes + at);
    }
  }

  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const a = low_value(value.v[i]);
    float const b = high_value(value.v[i]);
    sum = __fadd_rn(sum, __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
  }
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, distance));
  }
  if ((tid & 31) == 0) s_square[tid >> 5] = sum;
  __syncthreads();

  float const total = __fadd_rn(__fadd_rn(s_square[0], s_square[2]), __fadd_rn(s_square[1], s_square[3]));
  float const factor = rsqrtf(__fadd_rn(__fmul_rn(total, kInvHidden), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t const pair = value.v[i];
    __nv_bfloat162 const rounded = __floats2bfloat162_rn(
        __fmul_rn(__fmul_rn(low_value(pair), factor), __fadd_rn(1.0f, low_value(scale.v[i]))),
        __fmul_rn(__fmul_rn(high_value(pair), factor), __fadd_rn(1.0f, high_value(scale.v[i]))));
    __nv_bfloat162_raw const raw = rounded;
    value.v[i] = (uint32_t{raw.y} << 16) | raw.x;
  }
  store_value(normed + offset, value);
}

template <bool FULL_LOW, bool HIGH>
__global__ void __launch_bounds__(kDownThreads)
    down_tile_kernel(bf16 const* __restrict__ normed, bf16 const* __restrict__ down, bf16* __restrict__ t, int rows) {
  constexpr int R = kTileRankRows;
  __shared__ float2 s_part[kSlices][HIGH ? kMaxRows : 8][R / 2];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const first = blockIdx.x * R;
  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;

  u32x8 w[kDownChunks];
  int const column = warp * (kDownChunks * kSpan) + quarter * kVector;
  bf16 const* w_ptr = down + static_cast<int64_t>(first + group) * kWidth + column;
#pragma unroll
  for (int c = 0; c < kDownChunks; ++c) {
    w[c] = group < R ? load_weight(w_ptr + c * kSpan) : u32x8{};
  }

  bf16 const* low_ptr = normed + static_cast<int64_t>(has_low ? group : 0) * kWidth + column;
  bf16 const* high_ptr = normed + static_cast<int64_t>(has_high ? (group + 8) : 0) * kWidth + column;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    u32x8 low[kDownChunks / 2];
    u32x8 high[kDownChunks / 2];
#pragma unroll
    for (int c = 0; c < kDownChunks / 2; ++c) {
      int const chunk = half * (kDownChunks / 2) + c;
      low[c] = has_low ? load_value(low_ptr + chunk * kSpan) : u32x8{};
      if constexpr (HIGH) {
        high[c] = has_high ? load_value(high_ptr + chunk * kSpan) : u32x8{};
      } else {
        high[c] = u32x8{};
      }
    }
#pragma unroll
    for (int c = 0; c < kDownChunks / 2; ++c) {
      mma16_tile(acc, low[c], high[c], w[half * (kDownChunks / 2) + c]);
    }
  }
  if (2 * quarter < R) {
    if (has_low) s_part[warp][group][quarter] = make_float2(acc[0], acc[1]);
    if constexpr (HIGH) {
      if (has_high) s_part[warp][group + 8][quarter] = make_float2(acc[2], acc[3]);
    }
  }
  __syncthreads();

  if (tid < rows * (R / 2)) {
    int const row = tid / (R / 2);
    int const pair = tid % (R / 2);
    float2 sum[kSlices];
#pragma unroll
    for (int s = 0; s < kSlices; ++s) {
      sum[s] = s_part[s][row][pair];
    }
#pragma unroll
    for (int width = kSlices; width > 1; width >>= 1) {
#pragma unroll
      for (int s = 0; s < width / 2; ++s) {
        sum[s] = make_float2(__fadd_rn(sum[2 * s].x, sum[2 * s + 1].x), __fadd_rn(sum[2 * s].y, sum[2 * s + 1].y));
      }
    }
    float const a = __fmul_rn(sum[0].x, kInvStreams);
    float const b = __fmul_rn(sum[0].y, kInvStreams);
    __nv_bfloat162 const rounded = __floats2bfloat162_rn(__fmul_rn(a, sigmoid(a)), __fmul_rn(b, sigmoid(b)));
    *reinterpret_cast<__nv_bfloat162*>(t + row * kRank + first + 2 * pair) = rounded;
  }
}

template <bool FULL_LOW, bool HIGH>
__global__ void __launch_bounds__(kUpWarps * 32) up_mix_tile_kernel(
    bf16 const* __restrict__ t,
    bf16 const* __restrict__ up,
    bf16 const* __restrict__ normed,
    bf16* __restrict__ out,
    int rows) {
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const group = lane >> 2;
  int const quarter = lane & 3;
  int const base = (blockIdx.x * kUpWarps + (tid >> 5)) * 2;
  int const source = (group & 3) * kHidden + base + (group >> 2);

  u32x8 w[kUpChunks];
  bf16 const* w_ptr = up + static_cast<int64_t>(source) * kRank + quarter * kVector;
#pragma unroll
  for (int c = 0; c < kUpChunks; ++c) {
    w[c] = load_weight(w_ptr + c * kSpan);
  }

  bool const has_low = FULL_LOW ? true : (group < rows);
  bool const has_high = HIGH ? (group + 8 < rows) : false;
  int const column = base + (quarter >> 1);
  int const stream = (quarter & 1) * 2;
  bf16 const* t_low = t + static_cast<int64_t>(has_low ? group : 0) * kRank + quarter * kVector;
  bf16 const* t_high = t + static_cast<int64_t>(has_high ? (group + 8) : 0) * kRank + quarter * kVector;
  u32x8 low[kUpChunks];
  u32x8 high[kUpChunks];
#pragma unroll
  for (int c = 0; c < kUpChunks; ++c) {
    low[c] = has_low ? load_value(t_low + c * kSpan) : u32x8{};
    if constexpr (HIGH) {
      high[c] = has_high ? load_value(t_high + c * kSpan) : u32x8{};
    } else {
      high[c] = u32x8{};
    }
  }
  float value[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  if (has_low) {
    bf16 const* row = normed + static_cast<int64_t>(group) * kWidth + column;
    value[0][0] = __bfloat162float(row[stream * kHidden]);
    value[0][1] = __bfloat162float(row[(stream + 1) * kHidden]);
  }
  if constexpr (HIGH) {
    if (has_high) {
      bf16 const* row = normed + static_cast<int64_t>(group + 8) * kWidth + column;
      value[1][0] = __bfloat162float(row[stream * kHidden]);
      value[1][1] = __bfloat162float(row[(stream + 1) * kHidden]);
    }
  }
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int c = 0; c < kUpChunks; ++c) {
    mma16_tile(acc, low[c], high[c], w[c]);
  }
  float mixed = __fadd_rn(__fmul_rn(sigmoid(acc[0]), value[0][0]), __fmul_rn(sigmoid(acc[1]), value[0][1]));
  mixed = __fadd_rn(mixed, __shfl_xor_sync(kFull, mixed, 1));
  bool const writer = (quarter & 1) == 0;
  if (has_low && writer) {
    out[group * kHidden + column] = __float2bfloat16_rn(__fmul_rn(mixed, kInvStreams));
  }
  if constexpr (HIGH) {
    float upper = __fadd_rn(__fmul_rn(sigmoid(acc[2]), value[1][0]), __fmul_rn(sigmoid(acc[3]), value[1][1]));
    upper = __fadd_rn(upper, __shfl_xor_sync(kFull, upper, 1));
    if (has_high && writer) {
      out[(group + 8) * kHidden + column] = __float2bfloat16_rn(__fmul_rn(upper, kInvStreams));
    }
  }
}

namespace {

struct Operands {
  bf16 const* x;
  bf16 const* norm_w;
  bf16 const* down;
  bf16 const* up;
  bf16* normed;
  bf16* t;
  bf16* out;
  float eps;
  int rows;
  DLDevice device;
};

template <bool NORM, bool FULL_LOW, bool HIGH>
inline void launch_tile(Operands const& o, bool prefetch) {
  bf16 const* normed = o.normed;
  bf16 const* t = o.t;
  if constexpr (NORM) {
    if (prefetch) {
      host::LaunchKernel(o.rows * kStreams, kNormThreads, o.device)(
          norm_tile_kernel<true>, o.x, o.norm_w, o.down, o.up, o.normed, o.eps);
    } else {
      host::LaunchKernel(o.rows * kStreams, kNormThreads, o.device)(
          norm_tile_kernel<false>, o.x, o.norm_w, o.down, o.up, o.normed, o.eps);
    }
    host::LaunchKernel(kRank / kTileRankRows, kDownThreads, o.device)(
        down_tile_kernel<FULL_LOW, HIGH>, normed, o.down, o.t, o.rows);
  } else {
    host::LaunchKernel(kRank / kTileRankRows, kDownThreads, o.device)(
        down_tile_kernel<FULL_LOW, HIGH>, normed, o.down, o.t, o.rows);
  }
  host::LaunchKernel(kHidden / (2 * kUpWarps), kUpWarps * 32, o.device)(
      up_mix_tile_kernel<FULL_LOW, HIGH>, t, o.up, normed, o.out, o.rows);
}

template <bool NORM>
inline void dispatch(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView const* norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView out,
    double eps,
    int64_t prefetch) {
  using host::TensorMatcher;
  host::SymbolicSize rows{"rows"};
  host::SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(x).verify(normed);
  CHECK_HOST(rows.unwrap() >= 1 && rows.unwrap() <= kMaxRows) << "hc_mix_sm8x: unsupported row count";
  if constexpr (NORM) {
    TensorMatcher({kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(*norm_w);
  }
  TensorMatcher({kRank, kWidth}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(down);
  TensorMatcher({kWidth, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(up);
  TensorMatcher({rows, kRank}).with_dtype<bf16>().with_device(device).ensure_alignment(16).verify(t);
  TensorMatcher({rows, kHidden}).with_dtype<bf16>().with_device(device).verify(out);

  int const m = static_cast<int>(rows.unwrap());
  bool const use_prefetch = prefetch != 0;
  Operands const o{
      static_cast<bf16 const*>(x.data_ptr()),
      NORM ? static_cast<bf16 const*>(norm_w->data_ptr()) : nullptr,
      static_cast<bf16 const*>(down.data_ptr()),
      static_cast<bf16 const*>(up.data_ptr()),
      static_cast<bf16*>(normed.data_ptr()),
      static_cast<bf16*>(t.data_ptr()),
      static_cast<bf16*>(out.data_ptr()),
      static_cast<float>(eps),
      m,
      x.device(),
  };

  if (m < 8) {
    launch_tile<NORM, false, false>(o, use_prefetch);
  } else if (m == 8) {
    launch_tile<NORM, true, false>(o, use_prefetch);
  } else {
    launch_tile<NORM, true, true>(o, use_prefetch);
  }
}

}  // namespace

inline void hc_norm_mix(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView out,
    double eps,
    int64_t prefetch) {
  dispatch<true>(x, &norm_w, down, up, normed, t, out, eps, prefetch);
}

inline void hc_mix(
    tvm::ffi::TensorView normed,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView up,
    tvm::ffi::TensorView t,
    tvm::ffi::TensorView out) {
  dispatch<false>(normed, nullptr, down, up, normed, t, out, 0.0, 0);
}

}  // namespace sglang::hc_mix_sm8x
