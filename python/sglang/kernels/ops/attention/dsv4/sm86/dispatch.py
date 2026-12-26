"""Capability dispatch and ABI translation for the SM_86 sparse-MLA kernels.

The new-tree backend builds the same ``input_dict`` for
``flash_mla.flash_mla_with_kvcache`` (Hopper), FlashInfer (SM_120) and this
portable Triton path, so everything architecture-specific lives here:

* :func:`select_sparse_mla_backend` / :func:`should_use_triton_fallback`
  reproduce the fork's ``_FLASHMLA_CUDA_CAPS`` table: the upstream
  ``flash_mla`` wheel ships only ``sm_90a``, SM_120 uses FlashInfer, and every
  other capability must use Triton.
* :func:`is_sm86_decode_fast_path` / :func:`select_decode_kernel` pick one of
  the three ported kernels from the capability and the cache's packed row
  width.
* :func:`flash_mla_with_kvcache_triton` accepts the new backend's call
  signature (q ``[B, 1, H, 512]``, ``k_cache [pages, page_size, 1, bytes]``,
  ``indices``, ``topk_length``, ``attn_sink`` and the optional extra cache)
  and returns ``(out, None)`` with ``out`` shaped ``[B, 1, H, 512]``, i.e. the
  tuple contract the backend consumes as ``entrypoint(...)[0].squeeze(1)``.

Nothing in this module imports ``flash_mla`` or any CUDA extension, so it also
imports (and the Triton path runs) on CPU under ``TRITON_INTERPRET=1``.

Cache layout notes for the later backend wiring (M4b):

* the row width ``k_cache.shape[-1]`` is the format tag: 584 B = V4 FP8 NoPE +
  BF16 RoPE + ue8m0 scales (kernels here), 1024 B = the all-BF16 SM86 pool.
  V4.1's 528 B / 512 B / 288 B rows are *not* handled by these kernels.
* a page is ``[page_size * 576 data][page_size * 8 scales]`` and the page
  stride is ``k_cache.stride(0)`` -- the new pool pads the page to a multiple
  of 576 B, and the kernel takes the stride from the tensor, so the padding is
  transparent. Only the in-page scale base (``page_size * 576``) matters.
* the extra cache (compress ratio 1/2/4/128) is the same 584 B layout with
  ``page_size // compress_ratio`` rows per page; the kernel reads that row
  count from ``extra_k_cache.shape[1]``, so no ratio-specific code is needed.
  A 288 B ``extra_k_cache`` is the official V41_FP4 row: decode reads it with
  ``sparse_mla_fp4`` and, when ``SGLANG_DSV41_SM86_FASTLLM_MLA_FP4=1``,
  prefill uses ``cuda_mla_shared_kv`` (fastllm's 64-slot shared-KV kernel),
  which decodes the E2M1 codes and per-16 E4M3 scales on load.
* ``block_table``, ``cache_seqlens`` and ``tile_scheduler_metadata`` are always
  ``None`` on the new backend's radix path (the page table is replaced by
  ``indices``) and are ignored here.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Tuple

import torch

from sglang.srt.environ import envs

from . import cuda_mla, cuda_mla_shared_kv, sparse_mla

logger = logging.getLogger(__name__)

# Capabilities for which the upstream flash_mla wheel ships a CUDA binary.
# Verified by `strings cuda*.so | grep '\.target'` on the installed package:
# only `sm_90a` is present. Any other capability must take the Triton path.
_FLASHMLA_CUDA_CAPS = frozenset({(9, 0)})

SM86_CAPABILITY = (8, 6)
SM120_CAPABILITY = (12, 0)

# V4 head dim, checked by every ported kernel.
HEAD_DIM_V = 512

# The two-stage SM86 BF16 path only pays off for one decode token with a wide
# selection: its FP32 QK workspace scales with num_tokens and must not be
# allocated by prefill/extend calls, and the extra launch is slower for
# SWA-only and short C128 selections.
SM86_TWO_STAGE_MIN_TOPK = 512

FP8_ROW_BYTES = sparse_mla.FP8_DS_MLA_ROW_BYTES  # 584
BF16_ROW_BYTES = sparse_mla.BF16_DS_MLA_ROW_BYTES  # 1024
# Official compressed KV row: 256 B packed E2M1 + 32 B E4M3 scales (V41_FP4).
FP4_ROW_BYTES = 288

__all__ = [
    "FP8_ROW_BYTES",
    "BF16_ROW_BYTES",
    "device_capability",
    "flash_mla_with_kvcache_triton",
    "is_sm86_decode_fast_path",
    "select_decode_kernel",
    "select_sparse_mla_backend",
    "should_use_triton_fallback",
]


@functools.lru_cache(maxsize=1)
def device_capability() -> Tuple[int, int]:
    """``(major, minor)`` of the current device; ``(0, 0)`` on a CPU-only host."""
    if not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability()


def should_use_triton_fallback(capability: Tuple[int, int] | None = None) -> bool:
    """True when no native sparse-MLA binary exists for *capability*.

    ``capability`` is explicit so metadata factories (and CPU tests) can ask
    about a target arch without a device; ``None`` means the current device.
    """
    cap = device_capability() if capability is None else tuple(capability)
    return cap not in _FLASHMLA_CUDA_CAPS


def select_sparse_mla_backend(
    capability: Tuple[int, int], backend: str = "kernel"
) -> str:
    """Which sparse-MLA implementation a ``SGLANG_FLASHMLA_BACKEND`` value picks.

    Returns one of ``"flash_mla"``, ``"flashinfer_sm120"`` or ``"triton"``.
    Names only: this module never imports any of them.
    """
    cap = tuple(capability)
    if backend == "triton":
        return "triton"
    if backend != "kernel":
        raise ValueError(
            f"unsupported backend {backend!r}; expected 'kernel' or 'triton'"
        )
    if cap == SM120_CAPABILITY:
        return "flashinfer_sm120"
    if cap in _FLASHMLA_CUDA_CAPS:
        return "flash_mla"
    return "triton"


def is_sm86_decode_fast_path(
    capability: Tuple[int, int], num_tokens: int, topk: int
) -> bool:
    """Whether the two-stage SM86 BF16 decode kernel should be used.

    ``topk`` is the total number of selected slots (SWA + extra), i.e. the
    width of the QK workspace the two-stage path allocates.
    """
    return (
        tuple(capability) == SM86_CAPABILITY
        and num_tokens == 1
        and topk >= SM86_TWO_STAGE_MIN_TOPK
    )


def select_decode_kernel(
    capability: Tuple[int, int],
    cache_row_bytes: int,
    num_tokens: int,
    selected_topk: int,
) -> str:
    """Name of the ported kernel serving this cache format and shape.

    ``"fp8_lut"`` (584 B rows, the only FP8 path), ``"bf16_two_stage"`` or
    ``"bf16_legacy"`` (1024 B rows). Raises for V4.1's 528/512/288 B layouts.
    """
    if cache_row_bytes == FP8_ROW_BYTES:
        return "fp8_lut"
    if cache_row_bytes == BF16_ROW_BYTES:
        return (
            "bf16_two_stage"
            if is_sm86_decode_fast_path(capability, num_tokens, selected_topk)
            else "bf16_legacy"
        )
    raise ValueError(
        "the SM86 sparse-MLA kernels only read the V4 584 B FP8 layout or the "
        f"all-BF16 1024 B layout, got {cache_row_bytes} B rows "
        "(V4.1 528/512/288 B caches need FlashMLA or the tilelang kernels)"
    )


_CUDA_PREFILL_CHECKS = 0
_CUDA_PREFILL_CHECK_LIMIT = 4


def _maybe_check_cuda_prefill(
    q, k_cache, indices, swa_lens, extra_cache, extra_indices, extra_lens,
    sink, scale, out, extra_is_fp4: bool = False
) -> None:
    """Debug switch: compare the native prefill kernel with the Triton fallback
    on the live backend tensors (real weights, cache rows and masks)."""
    global _CUDA_PREFILL_CHECKS
    if not envs.SGLANG_DSV41_SM86_MLA_CHECK.get():
        return
    if _CUDA_PREFILL_CHECKS >= _CUDA_PREFILL_CHECK_LIMIT:
        return
    _CUDA_PREFILL_CHECKS += 1
    ref = torch.empty_like(out)
    if extra_is_fp4:
        # The 288 B V41_FP4 compressed layout's reference is the Triton fp4
        # kernel (sparse_mla_fp4), not the 584 B fp8 decode below.
        from . import sparse_mla_fp4

        sparse_mla_fp4.decode_sparse_attention_fp4_extra(
            q=q, swa_cache=k_cache, swa_indices=indices, swa_lens=swa_lens,
            scale=scale, attn_sink=sink, out=ref,
            extra_cache=extra_cache, extra_indices=extra_indices,
            extra_lens=extra_lens,
        )
    elif extra_indices.shape[1] == 0:
        dec = sparse_mla.decode_sparse_attention_triton
        dec(
            q=q, swa_cache=k_cache, swa_indices=indices, swa_lens=swa_lens,
            scale=scale, attn_sink=sink, out=ref,
        )
    else:
        dec = sparse_mla.decode_sparse_attention_triton
        dec(
            q=q, swa_cache=k_cache, swa_indices=indices, swa_lens=swa_lens,
            scale=scale, attn_sink=sink, out=ref,
            extra_cache=extra_cache, extra_indices=extra_indices,
            extra_lens=extra_lens,
        )
    # Chunked statistics: a full-precision copy of a 4K x 64 x 512 output is
    # several GB, which the near-full 4K pool cannot spare.
    max_abs = sum_abs = dot = sq_out = sq_ref = 0.0
    mismatch = 0
    rows = out.shape[0]
    for start in range(0, rows, 64):
        a = out[start : start + 64].float()
        b = ref[start : start + 64].float()
        diff = (a - b).abs()
        max_abs = max(max_abs, diff.max().item())
        sum_abs += diff.sum().item()
        dot += (a * b).sum().item()
        sq_out += (a * a).sum().item()
        sq_ref += (b * b).sum().item()
        mismatch += (
            out[start : start + 64].view(torch.int16)
            != ref[start : start + 64].view(torch.int16)
        ).sum().item()
    cos = dot / max((sq_out * sq_ref) ** 0.5, 1e-30)
    logger.warning(
        "SGLANG_DSV41_SM86_MLA_CHECK #%d tokens=%d heads=%d: max_abs=%.6f "
        "mean_abs=%.6f cos=%.8f bit_mismatch=%d/%d",
        _CUDA_PREFILL_CHECKS,
        rows,
        out.shape[1],
        max_abs,
        sum_abs / out.numel(),
        cos,
        mismatch,
        out.numel(),
    )


def _paged_cache_view(cache: torch.Tensor, what: str) -> torch.Tensor:
    """``[pages, page_size, 1, bytes]`` -> ``[pages, page_size, bytes]`` uint8."""
    if cache.ndim == 4:
        if cache.shape[2] != 1:
            raise ValueError(f"{what} page axis must be 1, got {tuple(cache.shape)}")
        cache = cache.squeeze(2)
    if cache.ndim != 3:
        raise ValueError(
            f"{what} must be [pages, page_size, bytes], got {tuple(cache.shape)}"
        )
    if cache.dtype != torch.uint8:
        # The V4 pool stores its pages as uint8; any other dtype must at least
        # be byte-addressable for the .view() reinterprets in the kernels.
        if cache.element_size() != 1:
            raise TypeError(f"{what} must be byte-addressable, got {cache.dtype}")
        cache = cache.view(torch.uint8)
    return cache


def _squeeze_topk(t: torch.Tensor, what: str) -> torch.Tensor:
    if t.ndim == 3:
        if t.shape[1] != 1:
            raise ValueError(f"{what} head axis must be 1, got {tuple(t.shape)}")
        t = t.squeeze(1)
    if t.ndim != 2:
        raise ValueError(f"{what} must be [tokens, topk], got {tuple(t.shape)}")
    return t


def _match_sink_heads(attn_sink: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Trim/pad the sink to the query's head count (padding = -inf logit)."""
    if attn_sink.numel() == num_heads:
        return attn_sink.reshape(-1)
    if attn_sink.numel() > num_heads:
        return attn_sink.reshape(-1)[:num_heads]
    padded = attn_sink.new_full((num_heads,), float("-inf"))
    padded[: attn_sink.numel()] = attn_sink.reshape(-1)
    return padded


def flash_mla_with_kvcache_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    block_table: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    tile_scheduler_metadata: Any,
    softmax_scale: float,
    is_fp8_kvcache: bool,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    attn_sink: torch.Tensor,
    extra_k_cache: torch.Tensor | None = None,
    extra_indices_in_kvcache: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    **_unused: Any,
) -> Tuple[torch.Tensor, None]:
    """Sparse MLA decode through the portable Triton kernels.

    Argument names and shapes match the new backend's ``input_dict`` (and the
    SM_120 FlashInfer entrypoint). ``block_table``/``cache_seqlens``/
    ``tile_scheduler_metadata`` are ignored: the new backend passes ``None``
    for all three because ``indices`` already is the page table.

    Returns ``(out, None)`` with ``out`` ``[B, 1, H, head_dim_v]`` BF16, the
    layout ``DeepseekV4AttnBackend`` consumes as ``o[0].squeeze(1)``.
    """
    if head_dim_v != HEAD_DIM_V:
        raise ValueError(f"V4 head_dim_v must be {HEAD_DIM_V}, got {head_dim_v}")
    if q.dtype != torch.bfloat16:
        raise TypeError(f"the SM86 sparse-MLA kernels require BF16 q, got {q.dtype}")

    # q: the backend passes [tokens, 1, heads, 512] (query.unsqueeze(1)).
    if q.ndim == 4:
        if q.shape[1] != 1:
            raise ValueError(f"q seq axis must be 1, got {tuple(q.shape)}")
        q_2d = q.squeeze(1)
    elif q.ndim == 3:
        q_2d = q
    else:
        raise ValueError(
            "q must be [tokens, 1, heads, D] or [tokens, heads, D], got "
            f"{tuple(q.shape)}"
        )

    num_tokens, num_heads, head_dim = q_2d.shape
    # k_cache: the backend passes a [pages, page_size, 1, bytes] view of the
    # uint8 page buffer; the row width is the cache-format tag.
    k_cache = _paged_cache_view(k_cache, "k_cache")
    row_bytes = k_cache.shape[-1]

    if is_fp8_kvcache and row_bytes != FP8_ROW_BYTES:
        # A 1024 B all-BF16 cache is legitimately non-FP8; anything else with
        # is_fp8_kvcache=True (e.g. V4.1's 528 B) is a layout mismatch.
        if row_bytes != BF16_ROW_BYTES:
            raise ValueError(
                f"is_fp8_kvcache=True but the cache has {row_bytes} B rows"
            )

    indices = _squeeze_topk(indices, "indices")
    if indices.dtype != torch.int32:
        raise TypeError(f"indices must be int32, got {indices.dtype}")
    # The kernel expects a 1-D [num_tokens] length tensor.
    swa_lens = topk_length.reshape(-1)[:num_tokens].contiguous()
    if swa_lens.dtype != torch.int32:
        raise TypeError(f"topk_length must be int32, got {swa_lens.dtype}")
    if attn_sink is None:
        raise ValueError("V4 sparse MLA decode requires attn_sink")
    if attn_sink.dtype != torch.float32:
        raise TypeError(f"attn_sink must be float32, got {attn_sink.dtype}")
    sink = _match_sink_heads(attn_sink, num_heads).contiguous()

    extra_cache = (
        _paged_cache_view(extra_k_cache, "extra_k_cache")
        if extra_k_cache is not None
        else None
    )
    extra_indices = (
        _squeeze_topk(extra_indices_in_kvcache, "extra_indices_in_kvcache")
        if extra_indices_in_kvcache is not None
        else None
    )
    extra_lens = (
        extra_topk_length.reshape(-1)[:num_tokens].contiguous()
        if extra_topk_length is not None
        else None
    )
    extra_fp4 = False
    if extra_cache is not None:
        extra_row_bytes = extra_cache.shape[-1]
        if extra_row_bytes != row_bytes:
            if row_bytes == FP8_ROW_BYTES and extra_row_bytes == FP4_ROW_BYTES:
                # SM86: the official 288 B compressed rows next to the V4 584 B
                # SWA cache; sparse_mla_fp4 decodes the extra cache from its own
                # row width (E2M1 codes + one E4M3 scale per 16 channels).
                extra_fp4 = True
            else:
                raise ValueError(
                    "the extra cache must use the same packed row layout as the "
                    f"SWA cache (got {extra_row_bytes} vs {row_bytes} B)"
                )
        if extra_indices is None or extra_lens is None:
            raise ValueError(
                "extra_k_cache requires extra_indices_in_kvcache and extra_topk_length"
            )
        if extra_lens.dtype != torch.int32:
            raise TypeError(f"extra_topk_length must be int32, got {extra_lens.dtype}")
        # Rows per page differ per compress ratio (page_size // ratio); the
        # kernel reads them from shape[1] and the in-page scale base follows.
        selected_topk = indices.shape[-1] + extra_indices.shape[-1]
    else:
        selected_topk = indices.shape[-1]

    out = torch.empty(
        (num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=q_2d.device
    )
    if num_tokens == 0:
        return (out.unsqueeze(1), None)

    # SM86 native prefill for the compressed-KV layouts: fastllm's shared-KV
    # kernel (32 heads / CTA, one 64-slot shared KV tile, Triton-bit-exact
    # arithmetic) reads the 584 B V4 SWA rows and decodes either the 288 B
    # V41_FP4 compressed rows or the V4 584 B compressed rows of the ratio-4/128
    # layers.  Both are needed for a bit-exact prefill of a `fp4` model.  Opt-in
    # until accept parity is demonstrated; otherwise these calls keep Triton.
    shared_kv_extra_bytes = (
        extra_cache.shape[-1] if extra_cache is not None else row_bytes
    )
    if (
        envs.SGLANG_DSV41_SM86_FASTLLM_MLA_FP4.get()
        and cuda_mla_shared_kv.cuda_shared_kv_supported(
            device_capability(), row_bytes, shared_kv_extra_bytes, num_tokens,
            num_heads,
        )
    ):
        if extra_cache is None:
            extra_cache = k_cache
            extra_indices = indices[:, :0]
            extra_lens = swa_lens
        cuda_mla_shared_kv.sparse_mla_prefill_shared_kv(
            q_2d,
            k_cache,
            indices,
            swa_lens,
            extra_cache,
            extra_indices,
            extra_lens,
            sink,
            float(softmax_scale),
            out,
            faithful=envs.SGLANG_DSV41_SM86_FASTLLM_MLA_FP4_FAITHFUL.get(),
        )
        _maybe_check_cuda_prefill(
            q_2d,
            k_cache,
            indices,
            swa_lens,
            extra_cache,
            extra_indices,
            extra_lens,
            sink,
            float(softmax_scale),
            out,
            extra_is_fp4=extra_fp4,
        )
        return (out.unsqueeze(1), None)

    # The native fastllm prefill kernel reads 584 B V4 rows for both caches;
    # a V41_FP4 extra cache keeps the (correct) Triton path for prefill too.
    if (
        not extra_fp4
        and envs.SGLANG_DSV41_SM86_FASTLLM_MLA.get()
        and cuda_mla.cuda_sparse_mla_supported(
            device_capability(), row_bytes, num_tokens, num_heads,
            allow_decode=envs.SGLANG_DSV41_SM86_FASTLLM_MLA_DECODE.get(),
        )
    ):
        # SM86 native prefill: the fastllm BF16-mma kernel reads the same paged
        # V4 584 B rows and page-slot indices as the Triton path below. Decode
        # and non-SM86 calls keep their existing kernels.
        if extra_cache is None:
            extra_cache = k_cache
            extra_indices = indices[:, :0]
            extra_lens = swa_lens
        cuda_mla.sparse_mla_prefill(
            q_2d,
            k_cache,
            indices,
            swa_lens,
            extra_cache,
            extra_indices,
            extra_lens,
            sink,
            float(softmax_scale),
            out,
        )
        _maybe_check_cuda_prefill(
            q_2d,
            k_cache,
            indices,
            swa_lens,
            extra_cache,
            extra_indices,
            extra_lens,
            sink,
            float(softmax_scale),
            out,
        )
        return (out.unsqueeze(1), None)

    if extra_fp4:
        from . import sparse_mla_fp4

        sparse_mla_fp4.decode_sparse_attention_fp4_extra(
            q=q_2d,
            swa_cache=k_cache,
            swa_indices=indices,
            swa_lens=swa_lens,
            scale=float(softmax_scale),
            attn_sink=sink,
            out=out,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_lens=extra_lens,
        )
        return (out.unsqueeze(1), None)

    kernel = select_decode_kernel(
        device_capability(), row_bytes, num_tokens, selected_topk
    )
    if kernel == "fp8_lut":
        sparse_mla.decode_sparse_attention_triton(
            q=q_2d,
            swa_cache=k_cache,
            swa_indices=indices,
            swa_lens=swa_lens,
            scale=float(softmax_scale),
            attn_sink=sink,
            out=out,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_lens=extra_lens,
        )
    elif kernel == "bf16_two_stage" and num_heads == 64:
        sparse_mla.decode_sparse_attention_bf16(
            q=q_2d,
            swa_cache=k_cache,
            swa_indices=indices,
            swa_lens=swa_lens,
            scale=float(softmax_scale),
            attn_sink=sink,
            out=out,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_lens=extra_lens,
        )
    else:
        # The two-stage kernel hardcodes H=64; every other BF16 shape (and all
        # non-SM86 capabilities) takes the generic single-stage kernel.
        sparse_mla.decode_sparse_attention_bf16_legacy(
            q=q_2d,
            swa_cache=k_cache,
            swa_indices=indices,
            swa_lens=swa_lens,
            scale=float(softmax_scale),
            attn_sink=sink,
            out=out,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_lens=extra_lens,
        )
    return (out.unsqueeze(1), None)
