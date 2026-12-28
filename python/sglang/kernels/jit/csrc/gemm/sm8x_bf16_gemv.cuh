#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

using namespace device;

// Small-batch BF16 GEMV for SM8x decode: y[M, N] = x[M, K] @ W[N, K]^T.
// M is a compile-time batch of 1..8 so every weight load is shared by all
// tokens in the batch. The activation rows are staged once in shared memory,
// one warp computes kRows consecutive output rows, and a warp-wide reduction
// avoids a separate split-K fixup kernel. Weights are streamed with
// evict-first loads because every decode step re-reads them once.

constexpr int kGemvVec = 8;  // bf16 values in a 16-byte load

__device__ __forceinline__ void gemv_unpack_bf16x8(
    const float4 v, float2 (&dst)[4]) {
  const bf16x2_t* src = reinterpret_cast<const bf16x2_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[i] = cast<fp32x2_t>(src[i]);
  }
}

template <int kM, int kK, int kRows, int kUnroll, int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    sm8x_bf16_gemv_kernel(
        bf16_t* __restrict__ out,
        const bf16_t* __restrict__ x,
        const bf16_t* __restrict__ w,
        const uint32_t n) {
  static_assert(kM >= 1 && kM <= 8, "unsupported M");
  static_assert(kK % (32 * kGemvVec * kUnroll) == 0, "bad K");
  static_assert(kM * kK * static_cast<int>(sizeof(bf16_t)) <= 48 * 1024,
                "activation rows must fit static shared memory");
  constexpr int kThreads = kWarps * 32;
  constexpr int kStep = 32 * kGemvVec * kUnroll;
  __shared__ bf16_t sx[kM * kK];

  const int tid = threadIdx.x;
  for (int i = tid * kGemvVec; i < kM * kK; i += kThreads * kGemvVec) {
    *reinterpret_cast<float4*>(sx + i) =
        *reinterpret_cast<const float4*>(x + i);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = (blockIdx.x * kWarps + warp) * kRows;
  if (r0 >= static_cast<int>(n)) {
    return;
  }

  float acc[kRows][kM];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      acc[r][m] = 0.0f;
    }
  }

  if (r0 + kRows <= static_cast<int>(n)) {
    for (int k = lane * kGemvVec * kUnroll; k < kK; k += kStep) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const bf16_t* wr = w + static_cast<size_t>(r0 + r) * kK + k;
        float4 wv[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          wv[u] = __ldcs(reinterpret_cast<const float4*>(wr + u * kGemvVec));
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          float2 wf[4];
          gemv_unpack_bf16x8(wv[u], wf);
#pragma unroll
          for (int m = 0; m < kM; ++m) {
            const float4 xv = *reinterpret_cast<const float4*>(
                sx + m * kK + k + u * kGemvVec);
            float2 xf[4];
            gemv_unpack_bf16x8(xv, xf);
            float a = acc[r][m];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              a = fmaf(wf[i].x, xf[i].x, a);
              a = fmaf(wf[i].y, xf[i].y, a);
            }
            acc[r][m] = a;
          }
        }
      }
    }
  } else {
    // N is not a multiple of kRows * kWarps for this call.
    for (int k = lane * kGemvVec * kUnroll; k < kK; k += kStep) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (r0 + r >= static_cast<int>(n)) {
          continue;
        }
        const bf16_t* wr = w + static_cast<size_t>(r0 + r) * kK + k;
        float4 wv[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          wv[u] = __ldcs(reinterpret_cast<const float4*>(wr + u * kGemvVec));
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          float2 wf[4];
          gemv_unpack_bf16x8(wv[u], wf);
#pragma unroll
          for (int m = 0; m < kM; ++m) {
            const float4 xv = *reinterpret_cast<const float4*>(
                sx + m * kK + k + u * kGemvVec);
            float2 xf[4];
            gemv_unpack_bf16x8(xv, xf);
            float a = acc[r][m];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              a = fmaf(wf[i].x, xf[i].x, a);
              a = fmaf(wf[i].y, xf[i].y, a);
            }
            acc[r][m] = a;
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[r][m] += __shfl_down_sync(0xffffffff, acc[r][m], off);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (r0 + r >= static_cast<int>(n)) {
        continue;
      }
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        out[static_cast<size_t>(m) * n + r0 + r] = cast<bf16_t>(acc[r][m]);
      }
    }
  }
}

template <int kM, int kK, int kRows, int kUnroll, int kWarps>
struct Sm8xBf16GemvKernel {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out) {
    using namespace host;

    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto N = SymbolicSize{"N"};
    TensorMatcher({kM, kK})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({N, kK})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w);
    TensorMatcher({kM, N})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(out);

    const auto n = static_cast<uint32_t>(N.unwrap());
    constexpr uint32_t kRowsPerBlock = kRows * kWarps;
    const uint32_t num_blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
    LaunchKernel(num_blocks, kWarps * 32, device.unwrap())(
        sm8x_bf16_gemv_kernel<kM, kK, kRows, kUnroll, kWarps>,
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(w.data_ptr()),
        n);
  }
};

}  // namespace sglang
