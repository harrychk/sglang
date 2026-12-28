// Small-batch block-FP8 MoE GEMV for Qwen4 on pre-SM89 CUDA GPUs.
//
// The checkpoint stores the routed experts as E4M3 bytes with [128, 128]
// block scales.  On SM86 there is no E4M3 tensor-core MMA, so the existing
// Triton path decodes every weight tile to BF16 and runs generic GEMM tiles.
// This kernel instead uses one warp per output element: each lane consumes
// 4-byte weight chunks, decodes E4M3 with the exact E4M3/BF16 bit relation
// (value * 2^-120, folded into the block scale), and reduces across the
// warp.  Gate/up and SwiGLU are fused in the first kernel, down projection
// and top-k accumulation in the second.  Both kernels only read weights for
// the routed experts, avoiding the aligned-token scratch and generic GEMM
// M-tile padding of the Triton path.

#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {
namespace {

constexpr int kQwen4Hidden = 2048;
constexpr int kQwen4Inter = 256;
constexpr int kQwen4Block = 128;
constexpr int kQwen4TopK = 8;
constexpr int kQwen4Threads = 256;
constexpr int kQwen4Warps = kQwen4Threads / 32;
constexpr uint32_t kQwen4FullMask = 0xffffffffu;
// E4M3FN's exponent bias differs from BF16's by 120.  Decoding a byte by
// placing its 7 exponent/mantissa bits into a BF16 scalar is therefore exact
// up to a 2^-120 factor; multiplying the block scale by 2^120 keeps the
// accumulator in the normal FP32 range.
constexpr float kQwen4Fp8Magic = 0x1.0p120f;

__device__ __forceinline__ float qwen4_decode_e4m3_shifted(uint32_t byte) {
  const uint16_t bits =
      static_cast<uint16_t>(((byte & 0x80u) << 8) | ((byte & 0x7fu) << 4));
  return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ float qwen4_dot4_bf16_fp8(
    const __nv_bfloat16* __restrict__ a,
    int offset,
    uint32_t packed,
    float scale) {
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t byte = (packed >> (8 * j)) & 0xffu;
    sum = fmaf(
        __bfloat162float(a[offset + j]),
        qwen4_decode_e4m3_shifted(byte),
        sum);
  }
  return sum * scale;
}

__device__ __forceinline__ float qwen4_warp_reduce(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(kQwen4FullMask, value, offset);
  }
  return value;
}

// One warp computes one intermediate output p for one (token, top-k slot).
// The CTA has 8 warps, so it computes p..p+7 for that route.
__global__ __launch_bounds__(kQwen4Threads) void qwen4_fp8_gate_up_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ act) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int p = blockIdx.x * kQwen4Warps + warp;
  if (p >= kQwen4Inter) {
    return;
  }

  const int task = blockIdx.y;
  const int token = task / kQwen4TopK;
  const int expert = topk_ids[task];
  if (expert < 0) {
    return;
  }

  const __nv_bfloat16* token_a = hidden + static_cast<size_t>(token) * kQwen4Hidden;
  const uint8_t* expert_w =
      w13 + static_cast<size_t>(expert) * (2 * kQwen4Inter * kQwen4Hidden);
  const float* expert_s =
      w13_scale +
      static_cast<size_t>(expert) *
          ((2 * kQwen4Inter / kQwen4Block) * (kQwen4Hidden / kQwen4Block));
  const uint8_t* gate_w = expert_w + static_cast<size_t>(p) * kQwen4Hidden;
  const uint8_t* up_w =
      expert_w + static_cast<size_t>(p + kQwen4Inter) * kQwen4Hidden;
  const float* gate_s =
      expert_s + static_cast<size_t>(p / kQwen4Block) * (kQwen4Hidden / kQwen4Block);
  const float* up_s =
      expert_s +
      static_cast<size_t>((p + kQwen4Inter) / kQwen4Block) *
          (kQwen4Hidden / kQwen4Block);

  float gate = 0.0f;
  float up = 0.0f;
#pragma unroll
  for (int part = 0; part < kQwen4Hidden / (64 * 4); ++part) {
    const int off0 = lane * 4 + part * 256;
    const int off1 = (lane + 32) * 4 + part * 256;
    const int s0 = part * 2;
    const int s1 = s0 + 1;

    gate += qwen4_dot4_bf16_fp8(
        token_a,
        off0,
        *reinterpret_cast<const uint32_t*>(gate_w + off0),
        gate_s[s0] * kQwen4Fp8Magic);
    gate += qwen4_dot4_bf16_fp8(
        token_a,
        off1,
        *reinterpret_cast<const uint32_t*>(gate_w + off1),
        gate_s[s1] * kQwen4Fp8Magic);
    up += qwen4_dot4_bf16_fp8(
        token_a,
        off0,
        *reinterpret_cast<const uint32_t*>(up_w + off0),
        up_s[s0] * kQwen4Fp8Magic);
    up += qwen4_dot4_bf16_fp8(
        token_a,
        off1,
        *reinterpret_cast<const uint32_t*>(up_w + off1),
        up_s[s1] * kQwen4Fp8Magic);
  }

  gate = qwen4_warp_reduce(gate);
  up = qwen4_warp_reduce(up);
  if (lane == 0) {
    // Match the Triton path's BF16 GEMM1 output / BF16 SwiGLU output
    // boundaries.  E4M3 weights are rounded to BF16 before the dot in both
    // implementations.
    const float g = __bfloat162float(__float2bfloat16_rn(gate));
    const float u = __bfloat162float(__float2bfloat16_rn(up));
    const float silu = g / (1.0f + expf(-g));
    act[static_cast<size_t>(task) * kQwen4Inter + p] =
        __float2bfloat16_rn(silu * u);
  }
}

// One warp computes one hidden output element for one token, summing the
// top-k routed experts in the same order as the reference down-GEMM followed
// by the BF16 combine.
__global__ __launch_bounds__(kQwen4Threads) void qwen4_fp8_down_kernel(
    const __nv_bfloat16* __restrict__ act,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    float routed_scale) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int st = blockIdx.x * kQwen4Warps + warp;
  if (st >= kQwen4Hidden) {
    return;
  }

  const int token = blockIdx.y;
  const int32_t* ids = topk_ids + static_cast<size_t>(token) * kQwen4TopK;
  const float* weights =
      topk_weights + static_cast<size_t>(token) * kQwen4TopK;
  const int off0 = lane * 4;
  const int off1 = (lane + 32) * 4;
  float out_value = 0.0f;

#pragma unroll
  for (int slot = 0; slot < kQwen4TopK; ++slot) {
    const int expert = ids[slot];
    if (expert < 0) {
      continue;
    }

    const uint8_t* expert_w =
        w2 + static_cast<size_t>(expert) * (kQwen4Hidden * kQwen4Inter);
    const float* expert_s =
        w2_scale +
        static_cast<size_t>(expert) *
            ((kQwen4Hidden / kQwen4Block) * (kQwen4Inter / kQwen4Block));
    const uint8_t* row_w = expert_w + static_cast<size_t>(st) * kQwen4Inter;
    const float* row_s =
        expert_s +
        static_cast<size_t>(st / kQwen4Block) * (kQwen4Inter / kQwen4Block);
    const __nv_bfloat16* token_act =
        act + (static_cast<size_t>(token) * kQwen4TopK + slot) * kQwen4Inter;

    float sum = qwen4_dot4_bf16_fp8(
        token_act,
        off0,
        *reinterpret_cast<const uint32_t*>(row_w + off0),
        row_s[0] * kQwen4Fp8Magic);
    sum += qwen4_dot4_bf16_fp8(
        token_act,
        off1,
        *reinterpret_cast<const uint32_t*>(row_w + off1),
        row_s[1] * kQwen4Fp8Magic);
    sum = qwen4_warp_reduce(sum);
    if (lane == 0) {
      // The reference GEMM2 epilogue multiplies the FP32 accumulator by the
      // routing weight before converting the per-slot result to BF16, and
      // the following combine sums those BF16 values in FP32.
      out_value +=
          __bfloat162float(__float2bfloat16_rn(sum * weights[slot]));
    }
  }

  if (lane == 0) {
    out[static_cast<size_t>(token) * kQwen4Hidden + st] =
        __float2bfloat16_rn(out_value * routed_scale);
  }
}

}  // namespace

void qwen4_fp8_moe(
    tvm::ffi::TensorView hidden,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w13_scale,
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView out,
    double routed_scale) {
  using namespace host;

  CHECK_HOST(hidden.ndim() == 2) << "qwen4_fp8_moe: hidden must be 2D";
  CHECK_HOST(hidden.size(1) == kQwen4Hidden) << "qwen4_fp8_moe: hidden K must be 2048";
  CHECK_HOST(is_type<bf16_t>(hidden.dtype())) << "qwen4_fp8_moe: hidden must be bf16";
  CHECK_HOST(hidden.is_contiguous()) << "qwen4_fp8_moe: hidden must be contiguous";

  CHECK_HOST(w13.ndim() == 3 && w2.ndim() == 3)
      << "qwen4_fp8_moe: expert weights must be 3D";
  CHECK_HOST(is_type<fp8_e4m3_t>(w13.dtype()) && is_type<fp8_e4m3_t>(w2.dtype()))
      << "qwen4_fp8_moe: expert weights must be E4M3";
  CHECK_HOST(w13.is_contiguous() && w2.is_contiguous())
      << "qwen4_fp8_moe: expert weights must be contiguous";
  CHECK_HOST(w13.size(0) == w2.size(0)) << "qwen4_fp8_moe: expert count mismatch";
  CHECK_HOST(
      w13.size(1) == 2 * kQwen4Inter && w13.size(2) == kQwen4Hidden)
      << "qwen4_fp8_moe: w13 shape must be [E, 512, 2048]";
  CHECK_HOST(w2.size(1) == kQwen4Hidden && w2.size(2) == kQwen4Inter)
      << "qwen4_fp8_moe: w2 shape must be [E, 2048, 256]";

  CHECK_HOST(w13_scale.ndim() == 3 && w2_scale.ndim() == 3)
      << "qwen4_fp8_moe: scales must be 3D";
  CHECK_HOST(
      is_type<float>(w13_scale.dtype()) && is_type<float>(w2_scale.dtype()))
      << "qwen4_fp8_moe: scales must be float32";
  CHECK_HOST(w13_scale.is_contiguous() && w2_scale.is_contiguous())
      << "qwen4_fp8_moe: scales must be contiguous";
  CHECK_HOST(
      w13_scale.size(0) == w13.size(0) && w13_scale.size(1) == 4 &&
      w13_scale.size(2) == 16)
      << "qwen4_fp8_moe: w13 scale shape must be [E, 4, 16]";
  CHECK_HOST(
      w2_scale.size(0) == w2.size(0) && w2_scale.size(1) == 16 &&
      w2_scale.size(2) == 2)
      << "qwen4_fp8_moe: w2 scale shape must be [E, 16, 2]";

  CHECK_HOST(topk_ids.ndim() == 2 && topk_weights.ndim() == 2)
      << "qwen4_fp8_moe: topk tensors must be 2D";
  CHECK_HOST(
      is_type<int32_t>(topk_ids.dtype()) &&
      is_type<float>(topk_weights.dtype()))
      << "qwen4_fp8_moe: topk ids must be int32 and weights float32";
  CHECK_HOST(topk_ids.is_contiguous() && topk_weights.is_contiguous())
      << "qwen4_fp8_moe: topk tensors must be contiguous";
  CHECK_HOST(
      topk_ids.size(0) == hidden.size(0) &&
      topk_ids.size(1) == kQwen4TopK &&
      topk_weights.size(0) == hidden.size(0) &&
      topk_weights.size(1) == kQwen4TopK)
      << "qwen4_fp8_moe: topk shape must be [tokens, 8]";

  CHECK_HOST(act.ndim() == 2 && out.ndim() == 2)
      << "qwen4_fp8_moe: act/out must be 2D";
  CHECK_HOST(
      is_type<bf16_t>(act.dtype()) && is_type<bf16_t>(out.dtype()))
      << "qwen4_fp8_moe: act/out must be bf16";
  CHECK_HOST(act.is_contiguous() && out.is_contiguous())
      << "qwen4_fp8_moe: act/out must be contiguous";
  CHECK_HOST(
      act.size(0) == hidden.size(0) * kQwen4TopK &&
      act.size(1) == kQwen4Inter)
      << "qwen4_fp8_moe: act shape must be [tokens * 8, 256]";
  CHECK_HOST(
      out.size(0) == hidden.size(0) && out.size(1) == kQwen4Hidden)
      << "qwen4_fp8_moe: out shape must be [tokens, 2048]";

  const DLDevice device = hidden.device();
  CHECK_HOST(device.device_type == kDLCUDA)
      << "qwen4_fp8_moe: tensors must be on CUDA";
  const auto same_device = [&](tvm::ffi::TensorView t) {
    CHECK_HOST(
        t.device().device_type == device.device_type &&
        t.device().device_id == device.device_id)
        << "qwen4_fp8_moe: all tensors must be on the same CUDA device";
  };
  same_device(w13);
  same_device(w2);
  same_device(w13_scale);
  same_device(w2_scale);
  same_device(topk_ids);
  same_device(topk_weights);
  same_device(act);
  same_device(out);

  const int64_t num_tokens = hidden.size(0);
  if (num_tokens == 0) {
    return;
  }

  const dim3 gate_grid(
      kQwen4Inter / kQwen4Warps,
      static_cast<unsigned>(num_tokens * kQwen4TopK));
  LaunchKernel(gate_grid, dim3(kQwen4Threads), device)(
      qwen4_fp8_gate_up_kernel,
      static_cast<const __nv_bfloat16*>(hidden.data_ptr()),
      static_cast<const uint8_t*>(w13.data_ptr()),
      static_cast<const float*>(w13_scale.data_ptr()),
      static_cast<const int32_t*>(topk_ids.data_ptr()),
      static_cast<__nv_bfloat16*>(act.data_ptr()));

  const dim3 down_grid(
      kQwen4Hidden / kQwen4Warps,
      static_cast<unsigned>(num_tokens));
  LaunchKernel(down_grid, dim3(kQwen4Threads), device)(
      qwen4_fp8_down_kernel,
      static_cast<const __nv_bfloat16*>(act.data_ptr()),
      static_cast<const uint8_t*>(w2.data_ptr()),
      static_cast<const float*>(w2_scale.data_ptr()),
      static_cast<const int32_t*>(topk_ids.data_ptr()),
      static_cast<const float*>(topk_weights.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<float>(routed_scale));
}

}  // namespace sglang
