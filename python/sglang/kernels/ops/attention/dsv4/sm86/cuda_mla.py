"""SM_86 native sparse-MLA prefill: the fastllm BF16-mma kernel port.

The portable Triton fallback (``sparse_mla.py``) runs the indexed paged kernel
for prefill too, one CTA per (token, 8-head block), and pays an E4M3 LUT decode
for every selected KV element. This module exposes ``dsv41_sparse_mla.cuh``:
fastllm's ``V41SparseAttentionMmaKernel`` structure -- 16 heads per CTA,
64-candidate shared-memory tiles, BF16 ``mma.sync.m16n8k16`` QK and PV with
FP32 accumulation, per-head online softmax plus attention sink -- adapted to
the tree's paged V4 584-byte row layout and per-token page-slot indices.

It is selected automatically on SM86 for prefill-sized calls (>=32 tokens);
no environment flag is needed. Decode keeps the tuned Triton kernels unless
``SGLANG_DSV41_SM86_FASTLLM_MLA_DECODE=1`` opts in (native decode is correct
but 1-3% slower because decode is CPU-MoE bound).
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

# One CTA covers 16 heads; the mma path needs SM80+.
HEAD_BLOCK = 16
# Below this many query tokens the launch overhead outweighs the kernel's win
# over the Triton path (which is tuned for single-token decode).
MIN_PREFILL_TOKENS = 32


@cache_once
def _jit_sparse_mla_v4_module():
    return load_jit(
        "dsv41_sparse_mla_v4",
        cuda_files=["deepseek_v4/dsv41_sparse_mla.cuh"],
        cuda_wrappers=[("sparse_mla_prefill", "dsv41_mla::SparseMlaPrefillKernel::run")],
    )


def cuda_sparse_mla_supported(
    capability: tuple[int, int],
    cache_row_bytes: int,
    num_tokens: int,
    num_heads: int,
    allow_decode: bool = False,
) -> bool:
    """Whether the ported kernel serves this call; otherwise keep Triton.

    The native kernel is a prefill kernel. It also *runs* correctly at
    ``num_tokens == 1`` (validated against Triton), but decode is CPU-MoE
    bound and the tuned Triton decode kernel is 1-3% faster, so decode stays
    on Triton unless ``allow_decode`` explicitly opts in.
    """
    return (
        tuple(capability) == (8, 6)
        and cache_row_bytes == 584
        and num_heads > 0
        and (
            num_tokens >= MIN_PREFILL_TOKENS
            or (allow_decode and num_tokens > 0)
        )
    )


def sparse_mla_prefill(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    extra_cache: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_lens: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    out: torch.Tensor,
) -> None:
    """One sparse-MLA prefill call over ``q`` ``[tokens, heads, 512]`` BF16.

    ``swa_cache``/``extra_cache`` are the backend's ``[pages, page_size, 1, 584]``
    uint8 views of the V4 pool; ``swa_indices``/``extra_indices`` are flat pool
    slots (``-1`` padded) with ``swa_lens``/``extra_lens`` valid counts.
    """
    assert q.dtype == torch.bfloat16 and q.shape[-1] == 512
    assert swa_cache.shape[-1] == 584 and extra_cache.shape[-1] == 584
    if extra_indices.shape[1] == 0:
        # Ratio-0 layers have no compressed selection; the kernel clamps the
        # extra count to the (empty) width, so any valid row pointer works.
        extra_cache = swa_cache
        extra_lens = swa_lens
    _jit_sparse_mla_v4_module().sparse_mla_prefill(
        q,
        swa_cache,
        swa_indices,
        swa_lens,
        extra_cache,
        extra_indices,
        extra_lens,
        sink,
        float(scale),
        out,
    )


__all__ = ["HEAD_BLOCK", "MIN_PREFILL_TOKENS", "cuda_sparse_mla_supported", "sparse_mla_prefill"]
