#pragma once

// SM86 sparse-MLA prefill for the DeepSeek-V4/V4.1 584-byte paged KV layout.
//
// 2-CTA/SM prototype: 16 heads per CTA, 32-candidate shared-memory tiles,
// 8 warps, <= 50,176 B dynamic smem so two CTAs fit on one SM (A6000: 100 KB
// per SM minus the 1 KB/CTA driver reserve -> 50,176 B is the true limit).
//
// Differences vs the 1-CTA production kernel:
//  * shared memory is swizzled (16 B-chunk XOR by row) instead of padded;
//  * Q is 16x512 BF16 (16,384 B), K is 32x512 BF16 (32,768 B), and the tile
//    buffer is exactly the 50,176 B budget;
//  * one 1,024 B region holds, in time order: cross-warp softmax partials,
//    per-head alpha, candidate-valid bytes, then the P tile for PV;
//  * per-head online-softmax state (mx, lsum) lives in registers (every lane
//    keeps the two heads it owns in the PV output mapping);
//  * QK uses warps 0..3 (8 candidates each, full m16n8k16 n=8) and PV uses
//    all 8 warps (64 dims each, as production);
//  * the online softmax now advances in 32-candidate steps instead of 64, so
//    results are close to but not bit-identical with the production kernel
//    (same math, different rescale/summation grouping).  Measured max_abs is
//    reported by the A/B harness.
//
// Row layout (KVLayout::V4): [448 B FP8-E4M3 NoPE][128 B BF16 RoPE] data rows
// followed by the page's [page_size * 8 B ue8m0 scales] block at page_size*576.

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
#include <cuda_runtime.h>

namespace sglang {
namespace dsv41_mla {

constexpr int kHeads = 16;
constexpr int kNC = 32;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kDim = 512;
constexpr int kQKWarps = 4;                       // QK: 4 warps x 8 candidates
constexpr int kRowsPerWarp = kNC / kQKWarps;      // 8
constexpr int kPF = 4;
constexpr int kGroups = kRowsPerWarp / kPF;       // 2
constexpr int kPVTiles = kDim / (kWarps * 8);     // 8

__device__ __forceinline__ uint32_t smem_addr(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], const void *addr) {
  uint32_t s = smem_addr(addr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
__device__ __forceinline__ void ldm_x2(uint32_t (&r)[2], const void *addr) {
  uint32_t s = smem_addr(addr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(s));
}
__device__ __forceinline__ void ldm_x2t(uint32_t (&r)[2], const void *addr) {
  uint32_t s = smem_addr(addr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(s));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4],
                                         const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float fp8_to_float(uint32_t u) {
  const uint32_t sign = (u & 0x80u) << 24;
  const uint32_t exp = (u >> 3) & 0xFu;
  const uint32_t mant = u & 0x7u;
  if (exp == 0) {
    float v = static_cast<float>(mant) * 0.001953125f;  // 2^-9
    return sign ? -v : v;
  }
  if (exp == 15 && mant == 7) return __int_as_float(0x7fc00000);
  return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ float ue8m0_scale(uint32_t b) {
  return ldexpf(1.0f, static_cast<int>(b) - 127);
}

// Branchless E4M3 -> BF16 with the ue8m0 scale folded into the exponent.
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

// Decode 16 consecutive E4M3 bytes into two 16 B smem chunks.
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
    const float scale = ue8m0_scale(sb);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const __nv_bfloat162 a = __floats2bfloat162_rn(
          fp8_to_float(ws[g] & 0xFFu) * scale, fp8_to_float((ws[g] >> 8) & 0xFFu) * scale);
      const __nv_bfloat162 b = __floats2bfloat162_rn(
          fp8_to_float((ws[g] >> 16) & 0xFFu) * scale, fp8_to_float(ws[g] >> 24) * scale);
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

__device__ __forceinline__ void load_row16_fp8(const uint8_t *row, uint32_t sb,
                                               int d0, __nv_bfloat16 *p0,
                                               __nv_bfloat16 *p1) {
  const uint2 lo = *reinterpret_cast<const uint2 *>(row + d0);
  const uint2 hi = *reinterpret_cast<const uint2 *>(row + d0 + 8);
  decode_fp8_16(make_uint4(lo.x, lo.y, hi.x, hi.y), sb, p0, p1);
}

// A 512-BF16 row is stored in 64 16 B chunks; chunk c of row r lives at
// c ^ (r & 7).  Eight consecutive rows then cover all 32 banks.
__device__ __forceinline__ int swz(int r, int c) {
  return (r << 9) + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7));
}

struct alignas(16) Shared {
  __nv_bfloat16 q[kHeads * kDim];   // 16,384 B
  __nv_bfloat16 kv[kNC * kDim];     // 32,768 B
  union alignas(16) {
    __nv_bfloat16 p[kHeads][kNC];   // 1,024 B (64 B per head row)
    struct {
      float red[kQKWarps][kHeads];   // 256 B cross-warp partial max
      float ssum[kQKWarps][kHeads];  // 256 B cross-warp partial sum
      unsigned char valid[kNC];      // 32 B
    } tmp;
  } u;
};
constexpr int kSharedBytes = sizeof(Shared);
static_assert(kSharedBytes <= 50176, "must fit two CTAs per SM");

__device__ __forceinline__ void row_ptr(const uint8_t *cache, int idx, int page_size,
                                        int64_t page_stride, const uint8_t **row,
                                        const uint8_t **scales) {
  const int page = idx / page_size;
  const int pos = idx - page * page_size;
  *row = cache + static_cast<int64_t>(page) * page_stride + static_cast<int64_t>(pos) * 576;
  *scales = cache + static_cast<int64_t>(page) * page_stride + static_cast<int64_t>(page_size) * 576 +
            static_cast<int64_t>(pos) * 8;
}

template <bool kVec16>
__global__ void __launch_bounds__(kThreads)
sparse_mla_prefill_2cta_kernel(const __nv_bfloat16 *__restrict__ q,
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
                               int64_t q_stride_h, float scale,
                               __nv_bfloat16 *__restrict__ out) {
  extern __shared__ char raw[];
  auto &sh = *reinterpret_cast<Shared *>(raw);
  const int t = blockIdx.x;
  const int h0 = blockIdx.y * kHeads;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = lane >> 2;       // first head of this lane
  const int r1 = r0 + 8;          // second head

  int n_extra = extra_lens[t];
  n_extra = n_extra < 0 ? 0 : (n_extra > extra_topk ? extra_topk : n_extra);
  int n_swa = swa_lens[t];
  n_swa = n_swa < 0 ? 0 : (n_swa > swa_topk ? swa_topk : n_swa);
  const int total = n_extra + n_swa;

  if (total == 0) {
    for (int v = threadIdx.x; v < (heads - h0 < kHeads ? heads - h0 : kHeads) * (kDim / 8);
         v += kThreads) {
      const int hh = v / (kDim / 8), dv = v % (kDim / 8);
      *reinterpret_cast<float4 *>(out + (static_cast<int64_t>(t) * heads + h0 + hh) * kDim + dv * 8) =
          make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }

  // Q tile (swizzled 16 B chunks).
  for (int v = threadIdx.x; v < kHeads * (kDim / 8); v += kThreads) {
    const int hh = v / (kDim / 8), dv = v % (kDim / 8);
    if (h0 + hh < heads) {
      *reinterpret_cast<float4 *>(&sh.q[swz(hh, dv * 8)]) =
          *reinterpret_cast<const float4 *>(q + static_cast<int64_t>(t) * q_stride_t +
                                            static_cast<int64_t>(h0 + hh) * q_stride_h + dv * 8);
    } else {
      *reinterpret_cast<float4 *>(&sh.q[swz(hh, dv * 8)]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }

  const int qkARow = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int qkAColBlk = (lane >> 4) * 8;
  const int qkBRow = warp * 8 + (lane & 7);        // warps 0..3 only
  const int qkBColBlk = ((lane >> 3) & 1) * 8;
  const int pvARow = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int pvAColBlk = (lane >> 4) * 8;
  const int pvBRow = lane & 15;

  float acc[kPVTiles][4];
#pragma unroll
  for (int n = 0; n < kPVTiles; ++n) {
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
  }
  // Per-head online-softmax state in registers (the two heads this lane owns).
  float mx0 = -1e30f, mx1 = -1e30f, ls0 = 0.f, ls1 = 0.f;

  const int tiles_total = (total + kNC - 1) / kNC;
  const int32_t *extra_row = extra_idx + static_cast<int64_t>(t) * extra_idx_stride;
  const int32_t *swa_row = swa_idx + static_cast<int64_t>(t) * swa_idx_stride;

  for (int tile = 0; tile < tiles_total; ++tile) {
    const int tile_start = tile * kNC;
    __syncthreads();
    // ---- row staging: 4 rows per warp, PF=4 prefetch groups -------------
    if constexpr (kVec16) {
      const int lane_off = (lane < 28) ? lane * 16 : 448 + (lane - 28) * 32;
      const int dcol0 = lane * 16, dcol1 = lane * 16 + 8;
      for (int g = 0; g < kNC / (kWarps * kPF); ++g) {  // one group of 4 rows
        const uint8_t *rp[kPF];
        uint32_t sbs[kPF];
        int slots[kPF];
        bool oks[kPF];
#pragma unroll
        for (int i = 0; i < kPF; ++i) {
          slots[i] = warp + (g * kPF + i) * kWarps;
          const int c = tile_start + slots[i];
          const uint8_t *row = nullptr;
          const uint8_t *scales = nullptr;
          bool ok = c < total;
          if (ok) {
            if (c < n_extra) {
              const int idx = extra_row[c];
              ok = idx >= 0;
              if (ok) row_ptr(extra_cache, idx, extra_page_size, extra_page_stride, &row, &scales);
            } else {
              const int idx = swa_row[c - n_extra];
              ok = idx >= 0;
              if (ok) row_ptr(swa_cache, idx, swa_page_size, swa_page_stride, &row, &scales);
            }
          }
          rp[i] = row;
          oks[i] = ok;
          sbs[i] = ok ? static_cast<uint32_t>(scales[lane >> 2]) : 0u;
          if (lane == 0) sh.u.tmp.valid[slots[i]] = ok ? 1 : 0;
        }
        uint4 v0[kPF], v1[kPF];
#pragma unroll
        for (int i = 0; i < kPF; ++i) {
          v0[i] = oks[i] ? *reinterpret_cast<const uint4 *>(rp[i] + lane_off)
                         : make_uint4(0u, 0u, 0u, 0u);
          v1[i] = (lane >= 28 && oks[i])
                      ? *reinterpret_cast<const uint4 *>(rp[i] + lane_off + 16)
                      : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < kPF; ++i) {
          __nv_bfloat16 *dst0 = &sh.kv[swz(slots[i], dcol0)];
          __nv_bfloat16 *dst1 = &sh.kv[swz(slots[i], dcol1)];
          if (!oks[i]) {
            *reinterpret_cast<float4 *>(dst0) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4 *>(dst1) = make_float4(0.f, 0.f, 0.f, 0.f);
          } else if (lane < 28) {
            decode_fp8_16(v0[i], sbs[i], dst0, dst1);
          } else {
            *reinterpret_cast<uint4 *>(dst0) = v0[i];
            *reinterpret_cast<uint4 *>(dst1) = v1[i];
          }
        }
      }
    } else {
      const int lane_off = (lane < 28) ? lane * 16 : 448 + (lane - 28) * 32;
      const int dcol0 = lane * 16, dcol1 = lane * 16 + 8;
      for (int slot = warp; slot < kNC; slot += kWarps) {
        const int c = tile_start + slot;
        const uint8_t *row = nullptr;
        const uint8_t *scales = nullptr;
        bool ok = c < total;
        if (ok) {
          if (c < n_extra) {
            const int idx = extra_row[c];
            ok = idx >= 0;
            if (ok) row_ptr(extra_cache, idx, extra_page_size, extra_page_stride, &row, &scales);
          } else {
            const int idx = swa_row[c - n_extra];
            ok = idx >= 0;
            if (ok) row_ptr(swa_cache, idx, swa_page_size, swa_page_stride, &row, &scales);
          }
        }
        __nv_bfloat16 *dst0 = &sh.kv[swz(slot, dcol0)];
        __nv_bfloat16 *dst1 = &sh.kv[swz(slot, dcol1)];
        if (!ok) {
          *reinterpret_cast<float4 *>(dst0) = make_float4(0.f, 0.f, 0.f, 0.f);
          *reinterpret_cast<float4 *>(dst1) = make_float4(0.f, 0.f, 0.f, 0.f);
        } else if (lane < 28) {
          load_row16_fp8(row, static_cast<uint32_t>(scales[lane >> 2]), lane_off, dst0, dst1);
        } else {  // RoPE: four 8 B copies, same values as the uint4 path
          const uint2 *src = reinterpret_cast<const uint2 *>(row + lane_off);
          uint2 *o0 = reinterpret_cast<uint2 *>(dst0);
          uint2 *o1 = reinterpret_cast<uint2 *>(dst1);
          o0[0] = src[0];
          o0[1] = src[1];
          o1[0] = src[2];
          o1[1] = src[3];
        }
        if (lane == 0) sh.u.tmp.valid[slot] = ok ? 1 : 0;
      }
    }
    __syncthreads();

    // ---- QK^T: warps 0..3, 8 candidates each, 16 heads ------------------
    float sv[4] = {0.f, 0.f, 0.f, 0.f};
    if (warp < kQKWarps) {
      float d0[4] = {0.f, 0.f, 0.f, 0.f};
      float d1[4] = {0.f, 0.f, 0.f, 0.f};
      uint32_t a[4], bb[2];
#pragma unroll 2
      for (int k = 0; k < kDim; k += 32) {
        ldm_x4(a, &sh.q[swz(qkARow, k + qkAColBlk)]);
        ldm_x2(bb, &sh.kv[swz(qkBRow, k + qkBColBlk)]);
        mma_bf16(d0, a, bb);
        ldm_x4(a, &sh.q[swz(qkARow, k + 16 + qkAColBlk)]);
        ldm_x2(bb, &sh.kv[swz(qkBRow, k + 16 + qkBColBlk)]);
        mma_bf16(d1, a, bb);
      }
      const int c = warp * 8 + (lane & 3) * 2;
      const bool ok0 = sh.u.tmp.valid[c] != 0;
      const bool ok1 = sh.u.tmp.valid[c + 1] != 0;
      sv[0] = ok0 ? (d0[0] + d1[0]) * scale : -FLT_MAX;
      sv[1] = ok1 ? (d0[1] + d1[1]) * scale : -FLT_MAX;
      sv[2] = ok0 ? (d0[2] + d1[2]) * scale : -FLT_MAX;
      sv[3] = ok1 ? (d0[3] + d1[3]) * scale : -FLT_MAX;
      // per-warp per-head partial max over this warp's 8 candidates
      float m0 = fmaxf(sv[0], sv[1]);
      float m1 = fmaxf(sv[2], sv[3]);
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
      if ((lane & 3) == 0) {
        sh.u.tmp.red[warp][r0] = m0;
        sh.u.tmp.red[warp][r1] = m1;
      }
    }
    __syncthreads();

    // ---- online softmax over the 32-candidate tile ----------------------
    float m = fmaxf(sh.u.tmp.red[0][r0], sh.u.tmp.red[1][r0]);
    m = fmaxf(m, fmaxf(sh.u.tmp.red[2][r0], sh.u.tmp.red[3][r0]));
    float m1 = fmaxf(sh.u.tmp.red[0][r1], sh.u.tmp.red[1][r1]);
    m1 = fmaxf(m1, fmaxf(sh.u.tmp.red[2][r1], sh.u.tmp.red[3][r1]));
    const float nmx0 = fmaxf(mx0, m), nmx1 = fmaxf(mx1, m1);
    const float al0 = __expf(mx0 - nmx0), al1 = __expf(mx1 - nmx1);
    mx0 = nmx0;
    mx1 = nmx1;
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f, s0 = 0.f, s1 = 0.f;
    if (warp < kQKWarps) {
      p0 = (sv[0] > -FLT_MAX) ? __expf(sv[0] - nmx0) : 0.f;
      p1 = (sv[1] > -FLT_MAX) ? __expf(sv[1] - nmx0) : 0.f;
      p2 = (sv[2] > -FLT_MAX) ? __expf(sv[2] - nmx1) : 0.f;
      p3 = (sv[3] > -FLT_MAX) ? __expf(sv[3] - nmx1) : 0.f;
      s0 = p0 + p1;
      s1 = p2 + p3;
      s0 += __shfl_xor_sync(0xffffffff, s0, 1);
      s0 += __shfl_xor_sync(0xffffffff, s0, 2);
      s1 += __shfl_xor_sync(0xffffffff, s1, 1);
      s1 += __shfl_xor_sync(0xffffffff, s1, 2);
      if ((lane & 3) == 0) {
        sh.u.tmp.ssum[warp][r0] = s0;
        sh.u.tmp.ssum[warp][r1] = s1;
      }
    }
    __syncthreads();

    float s0t = sh.u.tmp.ssum[0][r0] + sh.u.tmp.ssum[1][r0];
    s0t += sh.u.tmp.ssum[2][r0] + sh.u.tmp.ssum[3][r0];
    float s1t = sh.u.tmp.ssum[0][r1] + sh.u.tmp.ssum[1][r1];
    s1t += sh.u.tmp.ssum[2][r1] + sh.u.tmp.ssum[3][r1];
    ls0 = ls0 * al0 + s0t;
    ls1 = ls1 * al1 + s1t;
    __syncthreads();  // all ssum reads done before P overwrites the scratch

    // ---- P tile (bf16) for PV ------------------------------------------
    if (warp < kQKWarps) {
      const int c = warp * 8 + (lane & 3) * 2;
      *reinterpret_cast<__nv_bfloat162 *>(&sh.u.p[r0][c]) =
          __floats2bfloat162_rn(p0, p1);
      *reinterpret_cast<__nv_bfloat162 *>(&sh.u.p[r1][c]) =
          __floats2bfloat162_rn(p2, p3);
    }
    __syncthreads();

    // ---- PV -------------------------------------------------------------
    const int arow = pvARow;
#pragma unroll
    for (int n = 0; n < kPVTiles; ++n) {
      acc[n][0] *= al0;
      acc[n][1] *= al0;
      acc[n][2] *= al1;
      acc[n][3] *= al1;
    }
#pragma unroll
    for (int ks = 0; ks < kNC; ks += 16) {
      uint32_t a[4];
      ldm_x4(a, &sh.u.p[arow][ks + pvAColBlk]);
#pragma unroll
      for (int n = 0; n < kPVTiles; ++n) {
        uint32_t bb[2];
        ldm_x2t(bb, &sh.kv[swz(ks + pvBRow, warp * 64 + n * 8)]);
        mma_bf16(acc[n], a, bb);
      }
    }
  }

  const bool valid0 = h0 + r0 < heads;
  const bool valid1 = h0 + r1 < heads;
  const float inv0 = valid0 ? 1.f / (ls0 + __expf(sink[h0 + r0] - mx0)) : 0.f;
  const float inv1 = valid1 ? 1.f / (ls1 + __expf(sink[h0 + r1] - mx1)) : 0.f;
  __nv_bfloat16 *o0 = out + (static_cast<int64_t>(t) * heads + h0 + r0) * kDim;
  __nv_bfloat16 *o1 = out + (static_cast<int64_t>(t) * heads + h0 + r1) * kDim;
  const int col = warp * 64 + (lane & 3) * 2;
#pragma unroll
  for (int n = 0; n < kPVTiles; ++n) {
    const int d = col + n * 8;
    if (valid0) {
      o0[d] = __float2bfloat16_rn(acc[n][0] * inv0);
      o0[d + 1] = __float2bfloat16_rn(acc[n][1] * inv0);
    }
    if (valid1) {
      o1[d] = __float2bfloat16_rn(acc[n][2] * inv1);
      o1[d + 1] = __float2bfloat16_rn(acc[n][3] * inv1);
    }
  }
}

struct SparseMlaPrefillKernel {
  static void run(const tvm::ffi::TensorView q,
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
    CHECK_HOST(swa_cache.size(swa_cache.ndim() - 1) == 584)
        << "SWA cache rows must be the 584 B V4 layout";
    CHECK_HOST(extra_cache.size(extra_cache.ndim() - 1) == 584)
        << "extra cache rows must be the 584 B V4 layout";
    CHECK_HOST(swa_indices.size(0) == seqlen && extra_indices.size(0) == seqlen)
        << "index rows must match the query token count";
    const int blocks = (heads + kHeads - 1) / kHeads;
    const dim3 grid(seqlen, blocks);
    const auto rows16 = [](const tvm::ffi::TensorView &cache) {
      return cache.stride(0) % 16 == 0 &&
             reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0;
    };
    const bool vec16 = rows16(swa_cache) && rows16(extra_cache);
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
          static_cast<int>(swa_indices.size(1)), static_cast<int>(extra_indices.size(1)),
          static_cast<int>(swa_cache.size(1)), static_cast<int64_t>(swa_cache.stride(0)),
          static_cast<int>(extra_cache.size(1)), static_cast<int64_t>(extra_cache.stride(0)),
          static_cast<int64_t>(swa_indices.stride(0)),
          static_cast<int64_t>(extra_indices.stride(0)),
          static_cast<int64_t>(q.stride(0)), static_cast<int64_t>(q.stride(1)),
          static_cast<float>(scale),
          reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()));
    };
    if (vec16) {
      launch(sparse_mla_prefill_2cta_kernel<true>);
    } else {
      launch(sparse_mla_prefill_2cta_kernel<false>);
    }
  }
};

}  // namespace dsv41_mla
}  // namespace sglang
