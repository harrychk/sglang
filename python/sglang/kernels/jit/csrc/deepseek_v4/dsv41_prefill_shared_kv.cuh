#pragma once

// SM86 sparse-MLA prefill: port of fastllm's
// ``V41SparseAttentionPrefillSharedKVKernel``
// (fastllm/src/devices/cuda/models/deepseekv41-prefill-shared-kv.cuh) to the
// SGLang DSV4 paged KV pool.
//
// What is ported verbatim from fastllm (structure and arithmetic):
//  * 512 threads / CTA, 32 heads per CTA, one token per CTA;
//  * a 64-slot shared KV tile ``V41PrefillSharedKV`` (kv[64][520],
//    stage.q[32][264] | stage.scores[32][64], p[32][72], maximum/sum/alpha[32],
//    valid[64]) -- 88,704 B of dynamic shared memory, one CTA per SM;
//  * the QK^T path: 16 warps in 2 groups of 8; each warp computes a 16x8 score
//    tile from the shared KV tile with ldmatrix + ``mma.sync.m16n8k16`` BF16
//    (fp32 accumulate); two k-half stages of 256 channels each;
//  * the online softmax: one row per head per 16-thread group, 64 slots per
//    tile, attention sink folded in at the end;
//  * the PV path: ``V41MmaBf16`` with the K tile transposed (ldmatrix.x2.trans)
//    and the same output mapping (lane owns heads r, r+8 and two dims each).
//
// Two arithmetic variants are compiled (template ``kFaithful``):
//  * ``kFaithful = true``  -- fastllm's arithmetic exactly: two QK accumulators
//    (even/odd 16-channel blocks) added at the end, natural-exp softmax over the
//    full 64-slot tile, BF16 probabilities, per-tile ``alpha`` rescale, and the
//    final ``1/(sum + exp(sink - max))`` normalization (``expf``).
//  * ``kFaithful = false`` -- bit-exact reproduction of the Triton reference
//    kernel (``sm86/sparse_mla_fp4.py::_decode_sparse_attention_fp4_kernel``),
//    which is what FP4 prefill runs on today.  It is the same 64-slot shared-KV
//    kernel, but the arithmetic mirrors Triton exactly:
//      - one QK accumulator over channels 0..511 in ascending 16-blocks,
//      - ``qk = dot * (scale * log2(e))`` in fp32, then max over each 16-slot
//        block combined with the running max that starts at ``sink*log2(e)``,
//      - ``p = exp2(qk - max)`` (``ex2.approx.ftz.f32``), BF16 only for display,
//      - ``acc = acc*re_scale + dot(p_f32, k_f32)`` with the reference's TF32
//        mma (``mma.sync.m16n8k16.tf32`` -> 2x ``m16n8k8``), i.e. the reference
//        does **not** use BF16 probabilities for PV,
//      - ``sum = sum*re_scale + reduce16(p)`` with the reference's reduction
//        tree, and the final ``acc / max(sum, 1e-20)`` in ``div.full.f32``.
//    This mode is bit-identical to the Triton prefill (validated offline with
//    ``.cache/fp4_prefill_fastllm/validate_shared_kv.py``), so it cannot move
//    the DSpark accept metric.
//
// KV layouts read here (identical to the Triton kernels):
//  * SWA cache: V4 584 B row = 448 B E4M3 NoPE + 128 B BF16 RoPE, page scale
//    block of ``page_size * 8`` bytes (one ue8m0 scale per 64 NoPE channels);
//  * extra cache: official V41_FP4 288 B row = 256 B packed E2M1 (even channel
//    in the low nibble) + 32 B E4M3 scales (one per 16 channels), block-split
//    page: ``page_size * 256`` data bytes then ``page_size * 32`` scale bytes.
//    The 288 B row has no RoPE: all 512 channels are FP4.
//
// Candidate order: extra (compressed) indices first, then the SWA window in the
// order the backend stores it -- exactly what ``sparse_mla_fp4`` consumes.  The
// fastllm kernel enumerates its ring before the compressed rows; with the 64-slot
// tile both orders are the same math, and the Triton order is the one that keeps
// the bit-exact mode aligned with the reference.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cfloat>
#include <cstdint>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sglang {
namespace dsv41_skv {

constexpr int kHeadsPerCta = 32;
constexpr int kWarps = 16;
constexpr int kThreads = kWarps * 32;
constexpr int kSlots = 64;      // candidate slots per shared KV tile
constexpr int kDim = 512;
constexpr int kQHalf = 256;     // Q/K channels staged per pass
constexpr int kQStride = 264;   // 256 + 8 (fastllm's stage.q row stride)
constexpr int kKvStride = 520;  // 512 + 8 (fastllm's kv tile row stride)
constexpr int kPStride = 72;    // 64 + 8 (fastllm's BF16 p tile row stride)
constexpr int kP32Stride = 20;  // 16 + 4 (fp32 p tile, one 16-slot block)
constexpr float kLog2e = 1.4426950408889634f;

constexpr int kSwaTokenBytes = 576;
constexpr int kSwaRowBytes = 584;
constexpr int kSwaScaleBytes = 8;
constexpr int kFp4DataBytes = 256;
constexpr int kFp4ScaleBytes = 32;
constexpr int kFp4RowBytes = 288;

// ---------------------------------------------------------------------------
// Shared memory: fastllm's V41PrefillSharedKV, byte for byte.
//   kv       64 * 520 * 2 = 66,560
//   stage    32 * 264 * 2 = 16,896  (q half | scores)
//   p        32 * 72  * 2 =  4,608  (BF16 p | fp32 p for the Triton mode)
//   state    3 * 32 * 4   =    384
//   valid    64 * 4       =    256
//                   total = 88,704 B (one CTA per SM on SM86)
// ---------------------------------------------------------------------------
struct alignas(16) Shared {
  __nv_bfloat16 kv[kSlots][kKvStride];
  union alignas(16) {
    __nv_bfloat16 q[kHeadsPerCta][kQStride];
    float scores[kHeadsPerCta][kSlots];
  } stage;
  union alignas(16) {
    __nv_bfloat16 p16[kHeadsPerCta][kPStride];
    float p32[kHeadsPerCta][kP32Stride];
  } p;
  float maximum[kHeadsPerCta];
  float sum[kHeadsPerCta];
  float alpha[kHeadsPerCta];
  int valid[kSlots];
};
constexpr int kSharedBytes = sizeof(Shared);

// ---------------------------------------------------------------------------
// PTX helpers (same instructions as fastllm / Triton)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_addr(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], const void *addr) {
  const uint32_t s = smem_addr(addr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

__device__ __forceinline__ void ldm_x2(uint32_t (&r)[2], const void *addr) {
  const uint32_t s = smem_addr(addr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(s));
}

__device__ __forceinline__ void ldm_x2t(uint32_t (&r)[2], const void *addr) {
  const uint32_t s = smem_addr(addr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(s));
}

// fastllm's V41MmaBf16.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4],
                                         const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// m16n8k8 TF32 mma: the shape Triton's `tl.dot(p_f32, k_f32)` lowers to.
__device__ __forceinline__ void mma_tf32(float (&d)[4], float a0, float a1,
                                         float a2, float a3, float b0,
                                         float b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(__float_as_uint(a0)), "r"(__float_as_uint(a1)),
        "r"(__float_as_uint(a2)), "r"(__float_as_uint(a3)),
        "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
}

// ``ex2.approx.ftz.f32``: the exact instruction Triton's tl.exp2 emits.
__device__ __forceinline__ float ex2_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

// ``div.full.f32``: the exact division Triton's `a / b` emits.
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// ---------------------------------------------------------------------------
// E4M3 / E2M1 decode (identical values to the Triton dequant)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fp8_to_float(uint32_t u) {
  const uint32_t sign = (u & 0x80u) << 24;
  const uint32_t exp = (u >> 3) & 0xFu;
  const uint32_t mant = u & 0x7u;
  if (exp == 0) {
    const float v = static_cast<float>(mant) * 0.001953125f;  // 2^-9
    return sign ? -v : v;
  }
  return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

// E2M1 (fp4) code -> the BF16 bit pattern of its exact value.  Codes 0..7 are
// the magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}; bit 3 is the sign.
__device__ __forceinline__ uint32_t e2m1_bf16(uint32_t code) {
  constexpr uint64_t kLo = 0x3FC03F803F000000ull;  // magnitudes 0..3
  constexpr uint64_t kHi = 0x40C0408040404000ull;  // magnitudes 4..7
  const uint32_t m = code & 0x7u;
  const uint64_t t = (m & 4u) ? kHi : kLo;
  return static_cast<uint32_t>((t >> ((m & 3u) * 16)) & 0xFFFFu) |
         ((code & 8u) << 12);
}

// Decode 16 consecutive V41_FP4 channels (one E4M3 scale covers exactly these
// 16) into two 16 B chunks.  Every E2M1 magnitude and every E4M3 scale is exact
// in BF16 and their product needs <= 6 significand bits, so the BF16 multiply
// is exact: the staged value equals the fp32-multiply-then-one-BF16-round
// value the Triton kernel feeds its dot with.
__device__ __forceinline__ void decode_fp4_16(uint2 payload, uint32_t sb,
                                              __nv_bfloat16 *d0,
                                              __nv_bfloat16 *d1) {
  const uint32_t ws[2] = {payload.x, payload.y};
  const __nv_bfloat162 scale = __float2bfloat162_rn(fp8_to_float(sb));
  uint32_t o[8];
#pragma unroll
  for (int w = 0; w < 2; ++w) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t byte = (ws[w] >> (8 * b)) & 0xFFu;
      const __nv_bfloat162 pair = __halves2bfloat162(
          __ushort_as_bfloat16(static_cast<unsigned short>(e2m1_bf16(byte & 0xFu))),
          __ushort_as_bfloat16(static_cast<unsigned short>(e2m1_bf16(byte >> 4))));
      const __nv_bfloat162 scaled = __hmul2(pair, scale);
      o[w * 4 + b] = static_cast<uint32_t>(__bfloat16_as_ushort(scaled.x)) |
                     (static_cast<uint32_t>(__bfloat16_as_ushort(scaled.y)) << 16);
    }
  }
  *reinterpret_cast<float4 *>(d0) = make_float4(
      __uint_as_float(o[0]), __uint_as_float(o[1]), __uint_as_float(o[2]),
      __uint_as_float(o[3]));
  *reinterpret_cast<float4 *>(d1) = make_float4(
      __uint_as_float(o[4]), __uint_as_float(o[5]), __uint_as_float(o[6]),
      __uint_as_float(o[7]));
}

// Branchless E4M3 -> BF16 with a ue8m0 scale folded into the exponent.
__device__ __forceinline__ uint32_t fp8_pair_bf16(uint32_t b0, uint32_t b1,
                                                  uint32_t dexp) {
  constexpr uint32_t kPNibbles = 0x3210EC80u;
  const uint32_t d7 = dexp << 7;
  auto one = [&](uint32_t u) -> uint32_t {
    const uint32_t sign = (u & 0x80u) << 8;
    const uint32_t m = u & 7u;
    const uint32_t p = static_cast<uint32_t>(
        static_cast<int>(kPNibbles >> (m * 4) & 0xFu) << 28 >> 28);
    const uint32_t q = (u & 0x78u) ? ((u & 0x7Fu) << 4) : (p << 5);
    const uint32_t bits = sign | ((d7 + q) & 0xFFFFu);
    return (u & 0x7Fu) ? bits : sign;
  };
  return one(b0) | (one(b1) << 16);
}

// Decode 16 consecutive E4M3 channels into two 16 B BF16 chunks.
__device__ __forceinline__ void decode_fp8_16(uint4 v, uint32_t sb,
                                              __nv_bfloat16 *d0,
                                              __nv_bfloat16 *d1) {
  const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
  uint32_t o[8];
  if (sb >= 16 && sb <= 240) {
    const uint32_t dexp = sb - 7;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      o[g * 2] = fp8_pair_bf16(ws[g] & 0xFFu, (ws[g] >> 8) & 0xFFu, dexp);
      o[g * 2 + 1] = fp8_pair_bf16((ws[g] >> 16) & 0xFFu, ws[g] >> 24, dexp);
    }
  } else {
    const float scale = ldexpf(1.0f, static_cast<int>(sb) - 127);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const __nv_bfloat162 a = __floats2bfloat162_rn(
          fp8_to_float(ws[g] & 0xFFu) * scale,
          fp8_to_float((ws[g] >> 8) & 0xFFu) * scale);
      const __nv_bfloat162 b = __floats2bfloat162_rn(
          fp8_to_float((ws[g] >> 16) & 0xFFu) * scale,
          fp8_to_float(ws[g] >> 24) * scale);
      o[g * 2] = *reinterpret_cast<const uint32_t *>(&a);
      o[g * 2 + 1] = *reinterpret_cast<const uint32_t *>(&b);
    }
  }
  *reinterpret_cast<float4 *>(d0) = make_float4(
      __uint_as_float(o[0]), __uint_as_float(o[1]), __uint_as_float(o[2]),
      __uint_as_float(o[3]));
  *reinterpret_cast<float4 *>(d1) = make_float4(
      __uint_as_float(o[4]), __uint_as_float(o[5]), __uint_as_float(o[6]),
      __uint_as_float(o[7]));
}

// ---------------------------------------------------------------------------
// Paged row addressing (same as the Triton kernels)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void row_ptr_swa(const uint8_t *cache, int idx,
                                            int page_size, int64_t page_stride,
                                            const uint8_t **row,
                                            const uint8_t **scales) {
  const int page = idx / page_size;
  const int pos = idx - page * page_size;
  *row = cache + static_cast<int64_t>(page) * page_stride +
         static_cast<int64_t>(pos) * kSwaTokenBytes;
  *scales = cache + static_cast<int64_t>(page) * page_stride +
            static_cast<int64_t>(page_size) * kSwaTokenBytes +
            static_cast<int64_t>(pos) * kSwaScaleBytes;
}

__device__ __forceinline__ void row_ptr_fp4(const uint8_t *cache, int idx,
                                            int page_size, int64_t page_stride,
                                            const uint8_t **row,
                                            const uint8_t **scales) {
  const int page = idx / page_size;
  const int pos = idx - page * page_size;
  *row = cache + static_cast<int64_t>(page) * page_stride +
         static_cast<int64_t>(pos) * kFp4DataBytes;
  *scales = cache + static_cast<int64_t>(page) * page_stride +
            static_cast<int64_t>(page_size) * kFp4DataBytes +
            static_cast<int64_t>(pos) * kFp4ScaleBytes;
}

// Stage one 584 B V4 SWA row into a 512-channel BF16 slot: lanes 0..27 decode
// 16 E4M3 NoPE channels each (scale `lane>>2`), lanes 28..31 copy the 4 x 16 B
// BF16 RoPE tail.  Same values as the Triton dequant.
__device__ __forceinline__ void stage_swa_row(const uint8_t *row,
                                              const uint8_t *scales, int lane,
                                              __nv_bfloat16 *dst) {
  if (lane < 28) {
    const uint2 lo = *reinterpret_cast<const uint2 *>(row + lane * 16);
    const uint2 hi = *reinterpret_cast<const uint2 *>(row + lane * 16 + 8);
    decode_fp8_16(make_uint4(lo.x, lo.y, hi.x, hi.y),
                  static_cast<uint32_t>(scales[lane >> 2]), &dst[lane * 16],
                  &dst[lane * 16 + 8]);
  } else {
    const uint2 *src =
        reinterpret_cast<const uint2 *>(row + 448 + (lane - 28) * 32);
    uint2 *o0 = reinterpret_cast<uint2 *>(&dst[lane * 16]);
    uint2 *o1 = reinterpret_cast<uint2 *>(&dst[lane * 16 + 8]);
    o0[0] = src[0];
    o0[1] = src[1];
    o1[0] = src[2];
    o1[1] = src[3];
  }
}

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

template <bool kFaithful, bool kExtraFp4>
__global__ void __launch_bounds__(kThreads)
prefill_shared_kv_kernel(const __nv_bfloat16 *__restrict__ q,
                         const uint8_t *__restrict__ swa_cache,
                         const int32_t *__restrict__ swa_idx,
                         const int32_t *__restrict__ swa_lens,
                         const uint8_t *__restrict__ extra_cache,
                         const int32_t *__restrict__ extra_idx,
                         const int32_t *__restrict__ extra_lens,
                         const float *__restrict__ sink, int seqlen, int heads,
                         int swa_topk, int extra_topk, int swa_page_size,
                         int64_t swa_page_stride, int extra_page_size,
                         int64_t extra_page_stride, int64_t swa_idx_stride,
                         int64_t extra_idx_stride, int64_t q_stride_t,
                         int64_t q_stride_h, float scale, float scale_log2,
                         __nv_bfloat16 *__restrict__ out) {
  extern __shared__ char raw[];
  auto &sh = *reinterpret_cast<Shared *>(raw);
  const int t = blockIdx.x;                 // query token
  const int h0 = blockIdx.y * kHeadsPerCta;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hg = warp >> 3;                 // head group: 0 -> h0+0..15, 1 -> +16
  const int nw = warp & 7;                  // candidate block of 8
  const int qg = lane >> 2;                 // mma row group (0..7)
  const int qt = lane & 3;                  // mma thread-in-group (0..3)

  int n_extra = extra_lens[t];
  n_extra = n_extra < 0 ? 0 : (n_extra > extra_topk ? extra_topk : n_extra);
  int n_swa = swa_lens[t];
  n_swa = n_swa < 0 ? 0 : (n_swa > swa_topk ? swa_topk : n_swa);
  const int total = n_extra + n_swa;

  // fastllm's memset path for a token with no visible candidate.
  if (total == 0) {
    for (int v = tid; v < (heads - h0 < kHeadsPerCta ? heads - h0 : kHeadsPerCta) *
                             (kDim / 8);
         v += kThreads) {
      const int hh = v / (kDim / 8), dv = v % (kDim / 8);
      *reinterpret_cast<float4 *>(out + (static_cast<int64_t>(t) * heads + h0 + hh) *
                                            kDim + dv * 8) =
          make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }

  // ---- Q in registers (fastllm: float4 query[2][QueryItems]) --------------
  float4 query[2][2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int v = tid + j * kThreads, h = v / 32, d = (v % 32) * 8;
      query[half][j] = h0 + h < heads
                           ? *reinterpret_cast<const float4 *>(
                                 q + static_cast<int64_t>(t) * q_stride_t +
                                 static_cast<int64_t>(h0 + h) * q_stride_h +
                                 half * kQHalf + d)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }

  // Softmax state.  fastllm: maximum = -1e30, sum = 0.  Triton: maximum is the
  // sink logit and sum starts at 1 (the sink is a virtual candidate).
  if (tid < kHeadsPerCta) {
    const bool ok = h0 + tid < heads;
    if constexpr (kFaithful) {
      sh.maximum[tid] = -1e30f;
      sh.sum[tid] = 0.f;
    } else {
      sh.maximum[tid] = ok ? sink[h0 + tid] * kLog2e : -1e30f;
      sh.sum[tid] = ok ? 1.f : 0.f;
    }
  }

  const int ar = hg * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
  const int ac = (lane >> 4) * 8;
  const int qkBRow = nw * 8 + (lane & 7);
  const int qkBCol = ((lane >> 3) & 1) * 8;

  float acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
  }

  const int tiles = (total + kSlots - 1) / kSlots;
  const int32_t *extra_row = extra_idx + static_cast<int64_t>(t) * extra_idx_stride;
  const int32_t *swa_row = swa_idx + static_cast<int64_t>(t) * swa_idx_stride;

  for (int tile = 0; tile < tiles; ++tile) {
    const int tile_start = tile * kSlots;
    __syncthreads();

    // ---- stage the 64-slot KV tile (fastllm: 4 rows per warp) -------------
    for (int slot = warp; slot < kSlots; slot += kWarps) {
      const int c = tile_start + slot;
      const uint8_t *row = nullptr;
      const uint8_t *scales = nullptr;
      bool ok = c < total;
      bool fp4 = false;
      if (ok) {
        int idx;
        // Triton/reference order: compressed (extra) slots first, then the SWA
        // window exactly as the backend stores it (newest position first).
        // fastllm's own enumeration is the window in ascending position order
        // followed by the compressed rows; `kFaithful` reproduces that order
        // (the backend's window list is newest-first, so it is reversed).
        int swa_c = c - n_extra;
        const bool is_extra = kFaithful ? (c >= n_swa) : (c < n_extra);
        if (is_extra) {
          idx = kFaithful ? extra_row[c - n_swa] : extra_row[c];
          if (idx >= 0) {
            if constexpr (kExtraFp4) {
              row_ptr_fp4(extra_cache, idx, extra_page_size,
                          extra_page_stride, &row, &scales);
              fp4 = true;
            } else {
              // The V4 584 B compressed row: same layout as the SWA cache.
              row_ptr_swa(extra_cache, idx, extra_page_size, extra_page_stride,
                          &row, &scales);
            }
          }
        } else {
          idx = swa_row[kFaithful ? (n_swa - 1 - c) : swa_c];
        }
        if (idx >= 0 && !(fp4 && kExtraFp4)) {
          if constexpr (!kExtraFp4) {
            // SWA row and 584 B extra row share the layout; the pointer is
            // already set for the extra case.
            if (!is_extra) {
              row_ptr_swa(swa_cache, idx, swa_page_size, swa_page_stride, &row,
                          &scales);
            }
          } else {
            row_ptr_swa(swa_cache, idx, swa_page_size, swa_page_stride, &row,
                        &scales);
          }
        }
        ok = idx >= 0;
      }
      __nv_bfloat16 *dst = &sh.kv[slot][0];
      if (!ok) {
#pragma unroll
        for (int v = lane; v < 64; v += 32)
          *reinterpret_cast<float4 *>(&dst[v * 8]) = make_float4(0.f, 0.f, 0.f, 0.f);
      } else if (fp4) {
        // 32 lanes x 16 channels; scale `lane` covers channels lane*16..+15.
        decode_fp4_16(*reinterpret_cast<const uint2 *>(row + lane * 8),
                      static_cast<uint32_t>(scales[lane]), &dst[lane * 16],
                      &dst[lane * 16 + 8]);
      } else {
        stage_swa_row(row, scales, lane, dst);
      }
      if (lane == 0) sh.valid[slot] = ok ? 1 : 0;
    }

    // ---- QK^T (fastllm: two 256-channel halves, 16x8 per warp) -----------
    float dot0[4] = {0.f, 0.f, 0.f, 0.f};
    float dot1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int v = tid + j * kThreads;
        *reinterpret_cast<float4 *>(&sh.stage.q[v / 32][(v % 32) * 8]) =
            query[half][j];
      }
      __syncthreads();
#pragma unroll 2
      for (int k = 0; k < kQHalf; k += 32) {
        uint32_t a[4], b[2];
        ldm_x4(a, &sh.stage.q[ar][k + ac]);
        ldm_x2(b, &sh.kv[qkBRow][half * kQHalf + k + qkBCol]);
        mma_bf16(dot0, a, b);
        ldm_x4(a, &sh.stage.q[ar][k + 16 + ac]);
        ldm_x2(b, &sh.kv[qkBRow][half * kQHalf + k + 16 + qkBCol]);
        if constexpr (kFaithful) {
          mma_bf16(dot1, a, b);
        } else {
          mma_bf16(dot0, a, b);
        }
      }
      __syncthreads();
    }

    // ---- scores ----------------------------------------------------------
    {
      const int r = hg * 16 + qg, c = nw * 8 + qt * 2;
      if constexpr (kFaithful) {
        sh.stage.scores[r][c] = dot0[0] + dot1[0];
        sh.stage.scores[r][c + 1] = dot0[1] + dot1[1];
        sh.stage.scores[r + 8][c] = dot0[2] + dot1[2];
        sh.stage.scores[r + 8][c + 1] = dot0[3] + dot1[3];
      } else {
        sh.stage.scores[r][c] = dot0[0];
        sh.stage.scores[r][c + 1] = dot0[1];
        sh.stage.scores[r + 8][c] = dot0[2];
        sh.stage.scores[r + 8][c + 1] = dot0[3];
      }
    }
    __syncthreads();

    if constexpr (kFaithful) {
      // ---- fastllm softmax: one row per head, 16 threads x 4 slots --------
      {
        const int r = tid / 16, sub = tid % 16;
        float values[4], maximum = -FLT_MAX;
        bool valid[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = sub * 4 + j;
          valid[j] = sh.valid[c] != 0;
          values[j] = valid[j] ? sh.stage.scores[r][c] * scale : -FLT_MAX;
          maximum = fmaxf(maximum, values[j]);
        }
#pragma unroll
        for (int offset = 1; offset < 16; offset *= 2)
          maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        const float old = sh.maximum[r], next = fmaxf(old, maximum);
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float p = valid[j] ? __expf(values[j] - next) : 0.f;
          sum += p;
          sh.p.p16[r][sub * 4 + j] = __float2bfloat16_rn(p);
        }
#pragma unroll
        for (int offset = 1; offset < 16; offset *= 2)
          sum += __shfl_xor_sync(0xffffffff, sum, offset);
        // All lanes must finish reading the previous shared maximum before its
        // owner overwrites it (fastllm's syncwarp comment).
        __syncwarp();
        if (sub == 0) {
          const float alpha = __expf(old - next);
          sh.alpha[r] = alpha;
          sh.maximum[r] = next;
          sh.sum[r] = sh.sum[r] * alpha + sum;
        }
      }
      __syncthreads();
      const float a0 = sh.alpha[hg * 16 + qg], a1 = sh.alpha[hg * 16 + qg + 8];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        acc[n][0] *= a0;
        acc[n][1] *= a0;
        acc[n][2] *= a1;
        acc[n][3] *= a1;
      }
#pragma unroll
      for (int ks = 0; ks < kSlots; ks += 16) {
        uint32_t a[4];
        ldm_x4(a, &sh.p.p16[ar][ks + ac]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          uint32_t bb[2];
          ldm_x2t(bb, &sh.kv[ks + (lane & 15)][nw * 64 + n * 8]);
          mma_bf16(acc[n], a, bb);
        }
      }
    } else {
      // ---- Triton-exact arithmetic: 16-slot blocks ------------------------
      // Each row of 16 slots is handled by its 16-thread half-warp, one slot
      // per lane, so the reduce tree below is a shuffle tree over lanes.
      const int r = tid / 16, sub = tid % 16;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int c = b * 16 + sub;
        const bool ok = sh.valid[c] != 0;
        const float v = ok ? sh.stage.scores[r][c] * scale_log2 : -FLT_MAX;
        float m = v;
#pragma unroll
        for (int offset = 1; offset < 16; offset *= 2)
          m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset));
        const float old = sh.maximum[r];
        const float next = fmaxf(old, m);
        const float re_scale = ex2_ftz(old - next);
        const float p = ok ? ex2_ftz(v - next) : 0.f;
        sh.p.p32[r][sub] = p;
        // Triton's reduce tree over the 16 slots of the block:
        //   a = (p0+p1, p2+p3, p4+p5, p6+p7)                     (xor 1)
        //   A = ((p0+p1)+(p4+p5)) + ((p2+p3)+(p6+p7))            (xor 4, xor 2)
        //   sum = A + B for slots 8..15                          (xor 8)
        // This is the tree `tl.sum(p, 1)` lowers to for the reference's
        // [8, 16] mma tile (2-column intra-lane add, bfly 2, bfly 1, then the
        // cross-n-tile add); it is what makes e_sum bit-identical there.
        float t = p + __shfl_xor_sync(0xffffffff, p, 1);
        t = t + __shfl_xor_sync(0xffffffff, t, 4);
        t = t + __shfl_xor_sync(0xffffffff, t, 2);
        const float sum16 = t + __shfl_xor_sync(0xffffffff, t, 8);
        __syncwarp();
        if (sub == 0) {
          sh.alpha[r] = re_scale;
          sh.maximum[r] = next;
          sh.sum[r] = fmaf(sh.sum[r], re_scale, sum16);
        }
        __syncthreads();
        // Rescale the accumulator for this block.  Unlike the fastllm PV split
        // (where a warp owns heads hg*16..), the Triton PV mapping spreads all
        // 32 heads of the CTA over the 16 warps by output dim, so the rescale
        // factor follows the *head group of the accumulator* (`g`), not `hg`.
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          const float a0 = sh.alpha[g * 16 + qg];
          const float a1 = sh.alpha[g * 16 + qg + 8];
          acc[0 * 2 + g][0] *= a0;
          acc[0 * 2 + g][1] *= a0;
          acc[0 * 2 + g][2] *= a1;
          acc[0 * 2 + g][3] *= a1;
          acc[1 * 2 + g][0] *= a0;
          acc[1 * 2 + g][1] *= a0;
          acc[1 * 2 + g][2] *= a1;
          acc[1 * 2 + g][3] *= a1;
          acc[2 * 2 + g][0] *= a0;
          acc[2 * 2 + g][1] *= a0;
          acc[2 * 2 + g][2] *= a1;
          acc[2 * 2 + g][3] *= a1;
          acc[3 * 2 + g][0] *= a0;
          acc[3 * 2 + g][1] *= a0;
          acc[3 * 2 + g][2] *= a1;
          acc[3 * 2 + g][3] *= a1;
        }
        // PV: `mma.sync.m16n8k8.tf32` with A = p (fp32) and B = k (fp32).
        // Warp w covers dims [w*32, w*32+32) as 4 n-tiles of 8; each lane
        // owns heads {g*16+qg, g*16+qg+8} and dims {2*qt, 2*qt+1} per tile.
#pragma unroll
        for (int k8 = 0; k8 < 2; ++k8) {
          float A[2][4];
#pragma unroll
          for (int g = 0; g < 2; ++g) {
            const int hb = g * 16 + qg;
            A[g][0] = sh.p.p32[hb][k8 * 8 + qt];
            A[g][1] = sh.p.p32[hb + 8][k8 * 8 + qt];
            A[g][2] = sh.p.p32[hb][k8 * 8 + qt + 4];
            A[g][3] = sh.p.p32[hb + 8][k8 * 8 + qt + 4];
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int dim = warp * 32 + nt * 8 + qg;
            const float b0 = __bfloat162float(sh.kv[b * 16 + k8 * 8 + qt][dim]);
            const float b1 = __bfloat162float(sh.kv[b * 16 + k8 * 8 + qt + 4][dim]);
#pragma unroll
            for (int g = 0; g < 2; ++g)
              mma_tf32(acc[nt * 2 + g], A[g][0], A[g][1], A[g][2], A[g][3], b0,
                       b1);
          }
        }
        // Protect p32 from the next block's writes while the PV above reads it
        // (the tile loop's leading __syncthreads() covers the last block).
        __syncthreads();
      }
    }
    // (the next tile's leading __syncthreads() protects sh.kv/sh.p)
  }

  if constexpr (kFaithful) {
    const int r = hg * 16 + qg;
    const float inv0 = h0 + r < heads
                           ? 1.f / (sh.sum[r] + expf(sink[h0 + r] - sh.maximum[r]))
                           : 0.f;
    const float inv1 =
        h0 + r + 8 < heads
            ? 1.f / (sh.sum[r + 8] + expf(sink[h0 + r + 8] - sh.maximum[r + 8]))
            : 0.f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int col = nw * 64 + qt * 2 + n * 8;
      if (h0 + r < heads) {
        __nv_bfloat16 *o0 = out + (static_cast<int64_t>(t) * heads + h0 + r) * kDim + col;
        o0[0] = __float2bfloat16_rn(acc[n][0] * inv0);
        o0[1] = __float2bfloat16_rn(acc[n][1] * inv0);
      }
      if (h0 + r + 8 < heads) {
        __nv_bfloat16 *o1 =
            out + (static_cast<int64_t>(t) * heads + h0 + r + 8) * kDim + col;
        o1[0] = __float2bfloat16_rn(acc[n][2] * inv1);
        o1[1] = __float2bfloat16_rn(acc[n][3] * inv1);
      }
    }
  } else {
    // Triton: out = acc / max(sum, 1e-20) in div.full.f32, then BF16.
    const int r0 = qg, r1 = qg + 8;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const float den0 = fmaxf(sh.sum[g * 16 + r0], 1.0e-20f);
      const float den1 = fmaxf(sh.sum[g * 16 + r1], 1.0e-20f);
      const int h0i = h0 + g * 16 + r0;
      const int h1i = h0 + g * 16 + r1;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int dim = warp * 32 + nt * 8 + qt * 2;
        if (h0i < heads) {
          __nv_bfloat16 *o = out + (static_cast<int64_t>(t) * heads + h0i) * kDim + dim;
          o[0] = __float2bfloat16_rn(div_full(acc[nt * 2 + g][0], den0));
          o[1] = __float2bfloat16_rn(div_full(acc[nt * 2 + g][1], den0));
        }
        if (h1i < heads) {
          __nv_bfloat16 *o = out + (static_cast<int64_t>(t) * heads + h1i) * kDim + dim;
          o[0] = __float2bfloat16_rn(div_full(acc[nt * 2 + g][2], den1));
          o[1] = __float2bfloat16_rn(div_full(acc[nt * 2 + g][3], den1));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------

struct PrefillSharedKvKernel {
  template <bool kFaithful, bool kExtraFp4>
  static void launch(const tvm::ffi::TensorView q,
                     const tvm::ffi::TensorView swa_cache,
                     const tvm::ffi::TensorView swa_indices,
                     const tvm::ffi::TensorView swa_lens,
                     const tvm::ffi::TensorView extra_cache,
                     const tvm::ffi::TensorView extra_indices,
                     const tvm::ffi::TensorView extra_lens,
                     const tvm::ffi::TensorView sink,
                     const double scale,
                     const tvm::ffi::TensorView out) {
    using namespace host;
    const int seqlen = static_cast<int>(q.size(0));
    const int heads = static_cast<int>(q.size(1));
    CHECK_HOST(q.size(2) == kDim) << "q head dim must be 512";
    CHECK_HOST(swa_cache.size(swa_cache.ndim() - 1) == kSwaRowBytes)
        << "SWA cache rows must be the 584 B V4 layout";
    CHECK_HOST(extra_cache.size(extra_cache.ndim() - 1) ==
               (kExtraFp4 ? kFp4RowBytes : kSwaRowBytes))
        << (kExtraFp4 ? "extra cache rows must be the 288 B V41_FP4 layout"
                      : "extra cache rows must be the 584 B V4 layout");
    CHECK_HOST(swa_indices.size(0) == seqlen && extra_indices.size(0) == seqlen)
        << "index rows must match the query token count";
    CHECK_HOST(out.size(0) == seqlen && out.size(1) == heads)
        << "output shape must match q";
    const int blocks = (heads + kHeadsPerCta - 1) / kHeadsPerCta;
    const dim3 grid(seqlen, blocks);
    const float fscale = static_cast<float>(scale);
    const float fscale_log2 = static_cast<float>(scale * 1.4426950408889634);
    auto launch = [&](auto *kernel) {
      runtime::set_max_dynamic_smem(kernel, kSharedBytes);
      LaunchKernel(grid, dim3(kThreads), q.device(), kSharedBytes)(
          kernel,
          reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr()),
          reinterpret_cast<const uint8_t *>(swa_cache.data_ptr()),
          static_cast<const int32_t *>(swa_indices.data_ptr()),
          static_cast<const int32_t *>(swa_lens.data_ptr()),
          reinterpret_cast<const uint8_t *>(extra_cache.data_ptr()),
          static_cast<const int32_t *>(extra_indices.data_ptr()),
          static_cast<const int32_t *>(extra_lens.data_ptr()),
          static_cast<const float *>(sink.data_ptr()), seqlen, heads,
          static_cast<int>(swa_indices.size(1)),
          static_cast<int>(extra_indices.size(1)),
          static_cast<int>(swa_cache.size(1)),
          static_cast<int64_t>(swa_cache.stride(0)),
          static_cast<int>(extra_cache.size(1)),
          static_cast<int64_t>(extra_cache.stride(0)),
          static_cast<int64_t>(swa_indices.stride(0)),
          static_cast<int64_t>(extra_indices.stride(0)),
          static_cast<int64_t>(q.stride(0)), static_cast<int64_t>(q.stride(1)),
          fscale, fscale_log2,
          reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()));
    };
    launch(prefill_shared_kv_kernel<kFaithful, kExtraFp4>);
  }

  template <bool kFaithful>
  static void dispatch(const tvm::ffi::TensorView q,
                       const tvm::ffi::TensorView swa_cache,
                       const tvm::ffi::TensorView swa_indices,
                       const tvm::ffi::TensorView swa_lens,
                       const tvm::ffi::TensorView extra_cache,
                       const tvm::ffi::TensorView extra_indices,
                       const tvm::ffi::TensorView extra_lens,
                       const tvm::ffi::TensorView sink, const double scale,
                       const tvm::ffi::TensorView out) {
    const bool fp4 =
        static_cast<int>(extra_cache.size(extra_cache.ndim() - 1)) == kFp4RowBytes;
    if (fp4) {
      launch<kFaithful, true>(q, swa_cache, swa_indices, swa_lens, extra_cache,
                              extra_indices, extra_lens, sink, scale, out);
    } else {
      launch<kFaithful, false>(q, swa_cache, swa_indices, swa_lens, extra_cache,
                               extra_indices, extra_lens, sink, scale, out);
    }
  }

  // Triton-bit-exact arithmetic (required for DSpark accept parity).
  static void run(const tvm::ffi::TensorView q,
                  const tvm::ffi::TensorView swa_cache,
                  const tvm::ffi::TensorView swa_indices,
                  const tvm::ffi::TensorView swa_lens,
                  const tvm::ffi::TensorView extra_cache,
                  const tvm::ffi::TensorView extra_indices,
                  const tvm::ffi::TensorView extra_lens,
                  const tvm::ffi::TensorView sink, const double scale,
                  const tvm::ffi::TensorView out) {
    dispatch<false>(q, swa_cache, swa_indices, swa_lens, extra_cache,
                    extra_indices, extra_lens, sink, scale, out);
  }

  // fastllm's arithmetic exactly (64-slot natural-exp softmax, BF16 p, BF16 PV).
  static void run_fastllm(const tvm::ffi::TensorView q,
                          const tvm::ffi::TensorView swa_cache,
                          const tvm::ffi::TensorView swa_indices,
                          const tvm::ffi::TensorView swa_lens,
                          const tvm::ffi::TensorView extra_cache,
                          const tvm::ffi::TensorView extra_indices,
                          const tvm::ffi::TensorView extra_lens,
                          const tvm::ffi::TensorView sink, const double scale,
                          const tvm::ffi::TensorView out) {
    dispatch<true>(q, swa_cache, swa_indices, swa_lens, extra_cache,
                   extra_indices, extra_lens, sink, scale, out);
  }
};

}  // namespace dsv41_skv
}  // namespace sglang
