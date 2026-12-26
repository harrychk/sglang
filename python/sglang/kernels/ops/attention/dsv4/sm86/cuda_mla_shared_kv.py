"""SM86 native prefill for the V41_FP4 compressed KV layout.

Wraps ``kernels/jit/csrc/deepseek_v4/dsv41_prefill_shared_kv.cuh``: a port of
fastllm's ``V41SparseAttentionPrefillSharedKVKernel`` (512 threads, 32 heads per
CTA, one 64-slot shared KV tile per CTA, BF16 ``mma.sync.m16n8k16`` QK/PV,
per-head online softmax with the attention sink) to the SGLang DSV4 paged pool:

* SWA cache rows are the V4 584 B layout (448 B E4M3 NoPE + 128 B BF16 RoPE);
* the compressed (extra) cache rows are the official 288 B V41_FP4 layout
  (256 B packed E2M1 + 32 B E4M3 scales, one per 16 channels).

Two arithmetic variants are compiled; both read the same bytes:

* ``faithful=False`` (default) reproduces the Triton reference prefill kernel
  (``sparse_mla_fp4.decode_sparse_attention_fp4_extra``) bit for bit, so it
  cannot move the DSpark accept metric.  Triton's PV dot is a **TF32** mma over
  fp32 probabilities (``input_precision=tf32``), not the BF16 p fastllm uses,
  so this mode keeps BF16-decoded K but fp32 probabilities and the reference's
  16-slot online-softmax order/exp2/div.full arithmetic.
* ``faithful=True`` is fastllm's own arithmetic: two QK accumulators, natural
  ``exp`` over 64-slot tiles, BF16 probabilities, BF16 PV, and
  ``1/(sum + exp(sink - max))``.

``SGLANG_DSV41_SM86_FASTLLM_MLA_FP4`` enables the native path (default off
until accept parity is demonstrated); ``..._FAITHFUL=1`` selects the fastllm
arithmetic variant for A/B measurements.  Anything else falls back to the
existing Triton FP4 kernel.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

# One CTA covers 32 heads (two 16-head mma groups sharing the KV tile).
HEADS_PER_CTA = 32
# Prefill only, like the 584 B native kernel.
MIN_PREFILL_TOKENS = 32
SWA_ROW_BYTES = 584
FP4_EXTRA_ROW_BYTES = 288
# The ratio-4/128 layers of the same model keep the V4 584 B compressed row.
V4_EXTRA_ROW_BYTES = 584


@cache_once
def _jit_shared_kv_module():
    return load_jit(
        "dsv41_prefill_shared_kv",
        cuda_files=["deepseek_v4/dsv41_prefill_shared_kv.cuh"],
        cuda_wrappers=[
            ("prefill_shared_kv", "dsv41_skv::PrefillSharedKvKernel::run"),
            (
                "prefill_shared_kv_fastllm",
                "dsv41_skv::PrefillSharedKvKernel::run_fastllm",
            ),
        ],
    )


def cuda_shared_kv_supported(
    capability: tuple[int, int],
    swa_row_bytes: int,
    extra_row_bytes: int,
    num_tokens: int,
    num_heads: int,
) -> bool:
    """Whether the shared-KV prefill kernel serves this call.

    A 584 B V4 SWA cache next to either the 288 B V41_FP4 compressed row or the
    V4 584 B compressed row (the ratio-4/128 layers of the same model), on SM86,
    with prefill-sized token counts and at least one head.
    """
    return (
        tuple(capability) == (8, 6)
        and swa_row_bytes == SWA_ROW_BYTES
        and extra_row_bytes in (FP4_EXTRA_ROW_BYTES, V4_EXTRA_ROW_BYTES)
        and num_heads > 0
        and num_tokens >= MIN_PREFILL_TOKENS
    )


def sparse_mla_prefill_shared_kv(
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
    faithful: bool = False,
) -> None:
    """One sparse-MLA prefill call over ``q`` ``[tokens, heads, 512]`` BF16.

    ``swa_cache``/``extra_cache`` are the backend's paged uint8 views
    (``[pages, page_size, 1, 584]`` and ``[pages, page_size // ratio, 1, 288]``
    for the FP4 layers, ``[..., 1, 584]`` for the fp8 layers); the kernel picks
    the compressed-row decode from the extra cache's row width.
    ``swa_indices``/``extra_indices`` are flat pool slots (``-1`` padded) with
    ``swa_lens``/``extra_lens`` valid counts.
    """
    assert q.dtype == torch.bfloat16 and q.shape[-1] == 512
    assert swa_cache.shape[-1] == SWA_ROW_BYTES
    assert extra_cache.shape[-1] in (FP4_EXTRA_ROW_BYTES, V4_EXTRA_ROW_BYTES)
    assert swa_indices.dtype == torch.int32 and extra_indices.dtype == torch.int32
    assert swa_lens.dtype == torch.int32 and extra_lens.dtype == torch.int32
    assert sink.dtype == torch.float32
    module = _jit_shared_kv_module()
    fn = module.prefill_shared_kv_fastllm if faithful else module.prefill_shared_kv
    fn(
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


__all__ = [
    "HEADS_PER_CTA",
    "MIN_PREFILL_TOKENS",
    "SWA_ROW_BYTES",
    "FP4_EXTRA_ROW_BYTES",
    "V4_EXTRA_ROW_BYTES",
    "cuda_shared_kv_supported",
    "sparse_mla_prefill_shared_kv",
]
