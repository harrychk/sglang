// Fused Qwen4 QSA compressed-KV fake quantization for pre-SM89 CUDA GPUs.
//
// Qwen4 applies a fake FP4 round-trip to the projected K/V rows of every QSA
// layer.  The SM89+ path uses the fused Triton kernel
// `rope_tail_fake_quant_fp4`, but its `float8e4nv` cast is unavailable on
// SM86.  There the model falls back to `fake_quant_compressed_kv`, whose
// PyTorch decomposition launches ~24 tiny kernels per tensor (~48 per QSA
// layer, ~0.73 ms/step in the target-only A6000 profile).  This kernel
// performs the same per-16 E4M3 scale + E2M1 round-trip for K and V in one
// launch.
//
// One CTA handles one (token, KV head) row of 256 elements.  Each thread owns
// two adjacent elements; eight threads form one 16-element block.  The block
// maximum is reduced with warp shuffles, the scale is rounded through CUDA's
// FP8 conversion (software fallback on SM86), and the E2M1 grid uses the same
// ties-to-even arithmetic as the PyTorch fallback.

#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace {

constexpr int kQwen4KvHeadDim = 256;
constexpr int kQwen4KvBlockSize = 16;
constexpr int kQwen4KvThreads = kQwen4KvHeadDim / 2;
constexpr float kQwen4KvFp4Max = 6.0f;
constexpr float kQwen4KvFp8Max = 448.0f;
constexpr float kQwen4KvScaleMin = 0x1p-9f;

__device__ __forceinline__ float qwen4_kv_scale_from_amax(float amax) {
  const float raw =
      fminf(fmaxf(amax * (1.0f / kQwen4KvFp4Max), kQwen4KvScaleMin), kQwen4KvFp8Max);
  return static_cast<float>(__nv_fp8_e4m3(raw));
}

__device__ __forceinline__ float qwen4_kv_round_fp4(float x) {
  const float magnitude = fabsf(x);
  const float step =
      magnitude < 2.0f ? 0.5f : (magnitude < 4.0f ? 1.0f : 2.0f);
  const float rounded = rintf(magnitude / step) * step;
  const float sign = x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
  return rounded * sign;
}

__device__ __forceinline__ float qwen4_kv_round_trip(float value, float scale) {
  const float scaled =
      fminf(fmaxf(__fdiv_rn(value, scale), -kQwen4KvFp4Max), kQwen4KvFp4Max);
  return qwen4_kv_round_fp4(scaled) * scale;
}

__global__ void __launch_bounds__(kQwen4KvThreads) qwen4_kv_fake_quant_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    int64_t heads,
    int64_t k_row_stride,
    int64_t v_row_stride) {
  const int64_t row = blockIdx.x;
  const int64_t token = row / heads;
  const int64_t head = row - token * heads;
  const int64_t head_offset = head * kQwen4KvHeadDim;
  const __nv_bfloat16* k_row = k + token * k_row_stride + head_offset;
  const __nv_bfloat16* v_row = v + token * v_row_stride + head_offset;
  __nv_bfloat16* out_k_row = out_k + row * kQwen4KvHeadDim;
  __nv_bfloat16* out_v_row = out_v + row * kQwen4KvHeadDim;

  const int block = threadIdx.x >> 3;
  const int lane = threadIdx.x & 7;
  const int offset = block * kQwen4KvBlockSize + lane * 2;

  const float k0 = __bfloat162float(k_row[offset]);
  const float k1 = __bfloat162float(k_row[offset + 1]);
  const float v0 = __bfloat162float(v_row[offset]);
  const float v1 = __bfloat162float(v_row[offset + 1]);

  float k_amax = fmaxf(fabsf(k0), fabsf(k1));
  float v_amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
  for (int mask = 1; mask < 8; mask <<= 1) {
    k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, mask));
    v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, mask));
  }

  const float k_scale = qwen4_kv_scale_from_amax(k_amax);
  const float v_scale = qwen4_kv_scale_from_amax(v_amax);
  out_k_row[offset] = __float2bfloat16_rn(qwen4_kv_round_trip(k0, k_scale));
  out_k_row[offset + 1] =
      __float2bfloat16_rn(qwen4_kv_round_trip(k1, k_scale));
  out_v_row[offset] = __float2bfloat16_rn(qwen4_kv_round_trip(v0, v_scale));
  out_v_row[offset + 1] =
      __float2bfloat16_rn(qwen4_kv_round_trip(v1, v_scale));
}

}  // namespace

void qwen4_kv_fake_quant(
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView out_k,
    tvm::ffi::TensorView out_v) {
  using namespace host;

  CHECK_HOST(k.ndim() == 2 && v.ndim() == 2)
      << "qwen4_kv_fake_quant: k/v must be 2D";
  CHECK_HOST(k.size(0) == v.size(0) && k.size(1) == v.size(1))
      << "qwen4_kv_fake_quant: k and v shapes must match";
  CHECK_HOST(k.size(1) % kQwen4KvHeadDim == 0)
      << "qwen4_kv_fake_quant: k/v width must be a multiple of 256";
  CHECK_HOST(is_type<bf16_t>(k.dtype()) && is_type<bf16_t>(v.dtype()))
      << "qwen4_kv_fake_quant: k/v must be bf16";
  CHECK_HOST(k.stride(1) == 1 && v.stride(1) == 1)
      << "qwen4_kv_fake_quant: k/v must be contiguous in the last dim";
  CHECK_HOST(k.stride(0) >= k.size(1) && v.stride(0) >= v.size(1))
      << "qwen4_kv_fake_quant: k/v row strides must not overlap";
  CHECK_HOST(out_k.ndim() == 2 && out_v.ndim() == 2)
      << "qwen4_kv_fake_quant: outputs must be 2D";
  CHECK_HOST(
      out_k.size(0) == k.size(0) && out_k.size(1) == k.size(1) &&
      out_v.size(0) == v.size(0) && out_v.size(1) == v.size(1))
      << "qwen4_kv_fake_quant: output shapes must match inputs";
  CHECK_HOST(
      is_type<bf16_t>(out_k.dtype()) && is_type<bf16_t>(out_v.dtype()))
      << "qwen4_kv_fake_quant: outputs must be bf16";
  CHECK_HOST(out_k.is_contiguous() && out_v.is_contiguous())
      << "qwen4_kv_fake_quant: outputs must be contiguous";

  const DLDevice device = k.device();
  CHECK_HOST(device.device_type == kDLCUDA)
      << "qwen4_kv_fake_quant: tensors must be on CUDA";
  const auto same_device = [&](tvm::ffi::TensorView t) {
    CHECK_HOST(
        t.device().device_type == device.device_type &&
        t.device().device_id == device.device_id)
        << "qwen4_kv_fake_quant: all tensors must share one CUDA device";
  };
  same_device(v);
  same_device(out_k);
  same_device(out_v);

  const int64_t tokens = k.size(0);
  const int64_t heads = k.size(1) / kQwen4KvHeadDim;
  if (tokens == 0 || heads == 0) {
    return;
  }
  const int64_t rows = tokens * heads;
  CHECK_HOST(rows <= static_cast<int64_t>(0x7fffffff))
      << "qwen4_kv_fake_quant: too many row programs";
  LaunchKernel(dim3(static_cast<unsigned>(rows)), dim3(kQwen4KvThreads), device)(
      qwen4_kv_fake_quant_kernel,
      static_cast<const __nv_bfloat16*>(k.data_ptr()),
      static_cast<const __nv_bfloat16*>(v.data_ptr()),
      static_cast<__nv_bfloat16*>(out_k.data_ptr()),
      static_cast<__nv_bfloat16*>(out_v.data_ptr()),
      heads,
      k.stride(0),
      v.stride(0));
}

}  // namespace sglang
