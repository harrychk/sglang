"""SM86 sparse-MLA decode with an official FP4 (V41_FP4) compressed cache.

Phase-B read path: the SWA cache keeps the V4 584 B row (448 e4m3 NoPE + 64
bf16 RoPE + 7+1 ue8m0 scales), while the compressed (extra) cache is the
official 288 B row -- 512 E2M1 codes packed two per byte (even channel in the
low nibble) plus 32 E4M3 scales, one per 16 channels, in the page's scale block
at ``page_size * 256``. That is ``KVLayout.V41_FP4``.

Everything else (online softmax with the attention sink, BLOCK_N tiling over
``extra_len + swa_len`` slots, one CTA per (token, 8-head block)) follows
``sparse_mla._decode_sparse_attention_fp8_kernel`` so the two paths stay
comparable. Kept in a separate module so the default fp8 path is untouched;
``dispatch.flash_mla_with_kvcache_triton`` selects it only when the extra cache
is 288 B rows next to a 584 B SWA cache.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .sparse_mla import (
    DEEPSEEK_V4_MLA_HEAD_DIM,
    FP8_DS_MLA_FP8_DIM,
    FP8_DS_MLA_ROPE_DIM,
    FP8_DS_MLA_SCALE_BYTES,
    FP8_DS_MLA_SCALE_GROUP,
    FP8_DS_MLA_TOKEN_BYTES,
    LOG2E,
    _get_fp8_e4m3_lut,
)

__all__ = ["decode_sparse_attention_fp4_extra"]

# Official V41_FP4 compressed row: 256 B packed e2m1 + 32 B e4m3 scales per 16.
FP4_DATA_BYTES = 256
FP4_SCALE_BYTES = 32
FP4_TILE = 16
FP4_ROW_BYTES = FP4_DATA_BYTES + FP4_SCALE_BYTES  # 288


@triton.jit
def _e2m1_code_to_fp32(code):
    """4-bit e2m1 code -> fp32: bit 3 is the sign, bits 0-2 index
    [0, 0.5, 1, 1.5, 2, 3, 4, 6]. A negative zero keeps its sign bit."""
    m = code & 7
    e = m >> 1
    f = (m & 1).to(tl.float32)
    mag = tl.where(e == 0, 0.5 * f, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * f))
    sign = (code & 8).to(tl.int32) << 28
    return (mag.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _decode_sparse_attention_fp4_kernel(
    q_ptr,
    swa_cache_fp8_ptr,
    swa_cache_bf16_ptr,
    swa_cache_u8_ptr,
    swa_indices_ptr,
    swa_lens_ptr,
    extra_payload_u8_ptr,
    extra_scale_u8_ptr,
    extra_indices_ptr,
    extra_lens_ptr,
    lut_ptr,
    sink_ptr,
    out_ptr,
    num_tokens: tl.constexpr,
    num_heads: tl.constexpr,
    swa_index_topk: tl.constexpr,
    extra_index_topk: tl.constexpr,
    swa_num_blocks: tl.constexpr,
    extra_num_blocks: tl.constexpr,
    swa_block_size: tl.constexpr,
    extra_block_size: tl.constexpr,
    swa_stride_block_bytes: tl.constexpr,
    extra_stride_block_bytes: tl.constexpr,
    sm_scale_log2: tl.constexpr,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_swa_indices_t: tl.constexpr,
    stride_swa_indices_k: tl.constexpr,
    stride_extra_indices_t: tl.constexpr,
    stride_extra_indices_k: tl.constexpr,
    stride_out_t: tl.constexpr,
    stride_out_h: tl.constexpr,
    stride_out_d: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP8_DIM: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TOKEN_BYTES: tl.constexpr,
    EXTRA_DATA_BYTES: tl.constexpr,
    EXTRA_SCALE_BYTES: tl.constexpr,
    EXTRA_TILE: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    LOG2E_CONST: tl.constexpr,
):
    token_id = tl.program_id(0)
    head_block = tl.program_id(1)
    heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = heads < num_heads

    q = tl.load(
        q_ptr
        + token_id * stride_qt
        + heads[:, None] * stride_qh
        + offs_d[None, :] * stride_qd,
        mask=mask_h[:, None],
        other=0.0,
    )

    if HAS_SINK:
        sink = tl.load(sink_ptr + heads, mask=mask_h, other=-float("inf"))
        e_max = sink * LOG2E_CONST
        e_sum = tl.where(mask_h, 1.0, 0.0)
    else:
        e_max = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    swa_len = tl.load(swa_lens_ptr + token_id)
    extra_len = tl.load(extra_lens_ptr + token_id) if HAS_EXTRA else 0
    total_len = extra_len + swa_len
    loop_end = tl.cdiv(total_len, BLOCK_N) * BLOCK_N

    is_fp8 = offs_d < FP8_DIM
    # V41_FP4: channel d lives in byte d // 2, even channel in the low nibble.
    extra_byte_off = offs_d // 2
    extra_nibble_shift = (offs_d & 1) * 4
    extra_scale_off = offs_d // EXTRA_TILE

    for start in range(0, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        use_extra = HAS_EXTRA & (offs_n < extra_len)
        use_swa = (offs_n >= extra_len) & (offs_n < total_len)

        extra_cols = offs_n
        swa_cols = offs_n - extra_len
        extra_idx = tl.load(
            extra_indices_ptr
            + token_id * stride_extra_indices_t
            + extra_cols * stride_extra_indices_k,
            mask=HAS_EXTRA & (extra_cols < extra_index_topk),
            other=-1,
        )
        swa_idx = tl.load(
            swa_indices_ptr
            + token_id * stride_swa_indices_t
            + swa_cols * stride_swa_indices_k,
            mask=(swa_cols >= 0) & (swa_cols < swa_index_topk),
            other=-1,
        )

        extra_block = extra_idx // extra_block_size
        extra_pos = extra_idx - extra_block * extra_block_size
        swa_block = swa_idx // swa_block_size
        swa_pos = swa_idx - swa_block * swa_block_size
        valid_extra = use_extra & (extra_idx >= 0) & (extra_block < extra_num_blocks)
        valid_swa = use_swa & (swa_idx >= 0) & (swa_block < swa_num_blocks)
        valid = valid_extra | valid_swa

        # Extra cache: V41_FP4 block-split page, [page_size * 256 data]
        # [page_size * 32 scales] at the page base.
        extra_data_base = (
            extra_block * extra_stride_block_bytes + extra_pos * EXTRA_DATA_BYTES
        )
        extra_scale_base = (
            extra_block * extra_stride_block_bytes
            + extra_block_size * EXTRA_DATA_BYTES
            + extra_pos * EXTRA_SCALE_BYTES
        )
        packed = tl.load(
            extra_payload_u8_ptr + extra_data_base[:, None] + extra_byte_off[None, :],
            mask=valid_extra[:, None],
            other=0,
        )
        code = (packed >> extra_nibble_shift[None, :]) & 0xF
        extra_scale = tl.load(
            lut_ptr
            + tl.load(
                extra_scale_u8_ptr
                + extra_scale_base[:, None]
                + extra_scale_off[None, :],
                mask=valid_extra[:, None],
                other=0,
            ).to(tl.int32)
        )
        extra_k = _e2m1_code_to_fp32(code) * extra_scale

        # SWA cache: V4 584 B row, 448 e4m3 NoPE (per-64 ue8m0) + 64 bf16 RoPE.
        swa_token_base = (
            swa_block * swa_stride_block_bytes + swa_pos * TOKEN_BYTES
        )
        scale_offsets = (
            swa_block[:, None] * swa_stride_block_bytes
            + swa_block_size * TOKEN_BYTES
            + swa_pos[:, None] * SCALE_BYTES
            + (offs_d[None, :] // SCALE_GROUP)
        )
        encoded_scale = tl.load(
            swa_cache_u8_ptr + scale_offsets,
            mask=valid_swa[:, None] & is_fp8[None, :],
            other=127,
        ).to(tl.float32)
        swa_scale = tl.exp2(encoded_scale - 127.0)
        swa_offsets = swa_token_base[:, None] + offs_d[None, :]
        raw = tl.load(
            swa_cache_fp8_ptr + swa_offsets,
            mask=valid_swa[:, None] & is_fp8[None, :],
            other=0,
        )
        fp8_val = tl.load(lut_ptr + raw.to(tl.uint32).to(tl.int32))
        swa_fp8 = fp8_val * swa_scale
        bf16_offsets = (swa_token_base[:, None] + FP8_DIM) // 2
        bf16_offsets += offs_d[None, :] - FP8_DIM
        swa_rope = tl.load(
            swa_cache_bf16_ptr + bf16_offsets,
            mask=valid_swa[:, None] & (~is_fp8[None, :]),
            other=0.0,
        ).to(tl.float32)
        swa_k = tl.where(is_fp8[None, :], swa_fp8, swa_rope)

        k = tl.where(use_extra[:, None], extra_k, swa_k)

        qk = tl.dot(q, tl.trans(k.to(q.dtype))) * sm_scale_log2
        qk = tl.where(
            mask_h[:, None] & valid[None, :],
            qk,
            -3.4028234663852886e38,
        )

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        p = tl.where(mask_h[:, None] & valid[None, :], p, 0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(k.dtype), k)
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    acc = acc / tl.maximum(e_sum, 1.0e-20)[:, None]
    tl.store(
        out_ptr
        + token_id * stride_out_t
        + heads[:, None] * stride_out_h
        + offs_d[None, :] * stride_out_d,
        acc.to(tl.bfloat16),
        mask=mask_h[:, None],
    )


def decode_sparse_attention_fp4_extra(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    out: torch.Tensor,
    extra_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lens: torch.Tensor | None = None,
) -> None:
    """Decode with a 584 B V4 SWA cache and a 288 B V41_FP4 compressed cache.

    ``extra_cache`` is ``(num_pages, page_size // ratio, 288)`` uint8; the page
    stride ``extra_cache.stride(0)`` may be padded to the 256 B page alignment.
    """
    if swa_indices.ndim == 3:
        swa_indices = swa_indices.squeeze(1)
    if extra_indices is not None and extra_indices.ndim == 3:
        extra_indices = extra_indices.squeeze(1)

    num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0:
        return
    if head_dim != DEEPSEEK_V4_MLA_HEAD_DIM:
        raise ValueError(
            f"expects D={DEEPSEEK_V4_MLA_HEAD_DIM}, got {head_dim}"
        )
    has_extra = (
        extra_cache is not None
        and extra_indices is not None
        and extra_lens is not None
    )
    if not has_extra:
        # No compressed rows for this layer: point the extra args at the SWA
        # cache and ask for zero columns (HAS_EXTRA=0 skips every extra load).
        extra_payload = swa_cache
        extra_scale = swa_cache
        extra_indices = swa_indices[:, :0]
        extra_lens = swa_lens
    else:
        extra_payload = extra_cache
        extra_scale = extra_cache
    assert extra_indices is not None and extra_lens is not None

    BLOCK_H = 8
    grid = (num_tokens, triton.cdiv(num_heads, BLOCK_H))
    lut = _get_fp8_e4m3_lut(q.device)
    _decode_sparse_attention_fp4_kernel[grid](
        q,
        swa_cache,
        swa_cache.view(torch.bfloat16),
        swa_cache,
        swa_indices,
        swa_lens,
        extra_payload,
        extra_scale,
        extra_indices,
        extra_lens,
        lut,
        attn_sink if attn_sink is not None else q,
        out,
        num_tokens,
        num_heads,
        swa_indices.shape[-1],
        extra_indices.shape[-1] if has_extra else 0,
        swa_cache.shape[0],
        extra_payload.shape[0] if has_extra else 0,
        swa_cache.shape[1],
        extra_payload.shape[1] if has_extra else 1,
        swa_cache.stride(0),
        extra_payload.stride(0) if has_extra else 0,
        scale * LOG2E,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        swa_indices.stride(0),
        swa_indices.stride(1),
        extra_indices.stride(0),
        extra_indices.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_H=BLOCK_H,
        BLOCK_N=16,
        BLOCK_D=DEEPSEEK_V4_MLA_HEAD_DIM,
        FP8_DIM=FP8_DS_MLA_FP8_DIM,
        SCALE_GROUP=FP8_DS_MLA_SCALE_GROUP,
        SCALE_BYTES=FP8_DS_MLA_SCALE_BYTES,
        TOKEN_BYTES=FP8_DS_MLA_TOKEN_BYTES,
        EXTRA_DATA_BYTES=FP4_DATA_BYTES,
        EXTRA_SCALE_BYTES=FP4_SCALE_BYTES,
        EXTRA_TILE=FP4_TILE,
        HAS_EXTRA=has_extra,
        HAS_SINK=attn_sink is not None,
        LOG2E_CONST=LOG2E,
        num_stages=1,
        num_warps=8,
    )
