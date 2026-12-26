"""CPU-interpreter tests for the SM86 sparse-MLA Triton kernels.

The kernels only run without a GPU when Triton executes them in interpreter
mode, so this module is skipped unless ``TRITON_INTERPRET=1`` is exported::

    TRITON_INTERPRET=1 PYTEST_ADDOPTS="" python -m pytest \
        sglang-0.5.23/python/sglang/test/kt/test_sm86_sparse_mla_interpret.py -q

Shapes are tiny (2 tokens, 2 pages x 8 slots, H=64, D=512) so the interpreter
finishes in a couple of seconds.

Interpreter limitation worked around here (Triton 3.8): it stores ``bfloat16``
tensors as raw ``uint16`` and ``InterpreterBuilder.create_dot`` does not
convert them, so a BF16 ``tl.dot`` multiplies the *bit patterns*. Smallest
failing case::

    a = torch.ones(2, 512, dtype=torch.bfloat16)
    b = torch.ones(4, 512, dtype=torch.bfloat16)
    tl.dot(a, tl.trans(b))  ->  1.3530e+11   # expected 512.0
    # uint16 bits of 1.0 (0x3F80 == 16256) squared and summed: 16256**2 * 512.

Both SM86 kernels need BF16 QK dots (q is BF16 by contract), so the
module-scoped ``_interpreter_dot_shim`` fixture upcasts BF16 dot operands to
FP32 through the interpreter's own (correct) ``create_fp_to_fp`` before
delegating. That is exactly the FP32 accumulate the real SM86 bf16 MMA path
performs, so the numeric comparison below still exercises every other part of
the kernel: page/slot addressing, the FP8 LUT dequant, ue8m0 scales, BF16 RoPE,
top-k masking, the online softmax and the sink.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.sm86 import dispatch, sparse_mla

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.interpret,
    pytest.mark.skipif(
        os.environ.get("TRITON_INTERPRET") != "1",
        reason="Triton kernels need TRITON_INTERPRET=1 for a CPU-only run",
    ),
]

LOG2E = sparse_mla.LOG2E
PAGE_SIZE = 8
NUM_PAGES = 2
NUM_SLOTS = PAGE_SIZE * NUM_PAGES
HEADS = 64
HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
SCALE_BYTES = 8
# V4 layout: page = [page_size * 576 data bytes][page_size * 8 scale bytes],
# padded to a multiple of 576 (kv_layout.KVLayout.V4.page_align).
DATA_BYTES = PAGE_SIZE * sparse_mla.FP8_DS_MLA_TOKEN_BYTES
PAGE_BYTES = -(-PAGE_SIZE * sparse_mla.FP8_DS_MLA_ROW_BYTES // 576) * 576
COMPAT_RTOL = 2e-2
COMPAT_ATOL = 2e-2


def _make_bf16_aware_dot(original):
    """Interpreter-only shim: see the module docstring."""

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        # triton.language is imported lazily so collection still works when the
        # module-level import of the kernels is the only Triton import.
        import triton.language as tl

        if a.dtype.scalar == tl.bfloat16:
            a = self.create_fp_to_fp(a, tl.float32, None)
        if b.dtype.scalar == tl.bfloat16:
            b = self.create_fp_to_fp(b, tl.float32, None)
        return original(self, a, b, d, input_precision, max_num_imprecise_acc)

    return create_dot


@pytest.fixture(scope="module", autouse=True)
def _interpreter_dot_shim():
    from triton.runtime.interpreter import InterpreterBuilder

    original = InterpreterBuilder.create_dot
    InterpreterBuilder.create_dot = _make_bf16_aware_dot(original)
    try:
        yield
    finally:
        InterpreterBuilder.create_dot = original


def _build_fp8_cache(page_size: int, num_pages: int, generator: torch.Generator):
    """A paged V4 FP8 cache plus its dequantized rows, per ``kv_layout.py``."""
    num_slots = page_size * num_pages
    # E4M3 NoPE (448 bytes), BF16 RoPE (64 * 2 bytes), ue8m0 scales.
    nope = torch.randn(num_slots, NOPE_DIM, generator=generator).to(
        torch.float8_e4m3fn
    )
    rope = torch.randn(num_slots, ROPE_DIM, generator=generator).to(torch.bfloat16)
    scales = torch.randint(
        124, 131, (num_slots, SCALE_BYTES), generator=generator, dtype=torch.int32
    )
    scales[:, SCALE_BYTES - 1] = 0  # 7 used + 1 pad byte

    page_bytes = -(-page_size * sparse_mla.FP8_DS_MLA_ROW_BYTES // 576) * 576
    data_bytes = page_size * sparse_mla.FP8_DS_MLA_TOKEN_BYTES
    buffer = torch.zeros(num_pages, page_bytes, dtype=torch.uint8)
    rows = buffer[:, :data_bytes].view(num_pages, page_size, 576)
    rows[..., :NOPE_DIM] = nope.view(torch.uint8).view(num_pages, page_size, NOPE_DIM)
    rows[..., NOPE_DIM:] = rope.view(torch.uint8).view(num_pages, page_size, 128)
    scale_region = buffer[
        :, data_bytes : data_bytes + page_size * SCALE_BYTES
    ].view(num_pages, page_size, SCALE_BYTES)
    scale_region[:] = scales.view(num_pages, page_size, SCALE_BYTES)

    dequant = torch.cat(
        [
            nope.float()
            * torch.exp2(scales[:, :7].float() - 127.0).repeat_interleave(64, dim=1),
            rope.float(),
        ],
        dim=1,
    )
    # The kernel detects the format from the row width; the slice keeps the
    # padded page stride, exactly like the backend's view of the pool.
    cache = buffer[:, : page_size * sparse_mla.FP8_DS_MLA_ROW_BYTES].view(
        num_pages, page_size, 1, sparse_mla.FP8_DS_MLA_ROW_BYTES
    )
    assert cache.stride(0) == page_bytes
    return cache, dequant


def _build_bf16_cache(page_size: int, num_pages: int, generator: torch.Generator):
    """An all-BF16 1024 B-row cache (SM86 pool) plus its rows."""
    num_slots = page_size * num_pages
    rows = torch.randn(num_slots, HEAD_DIM, generator=generator).to(torch.bfloat16)
    buffer = torch.zeros(num_pages, page_size * HEAD_DIM * 2, dtype=torch.uint8)
    buffer.view(num_pages, page_size, HEAD_DIM * 2)[:] = rows.view(torch.uint8).view(
        num_pages, page_size, HEAD_DIM * 2
    )
    cache = buffer.view(num_pages, page_size, 1, HEAD_DIM * 2)
    return cache, rows


def _reference_attention(q2d, selected_kv, scale, sink):
    """FP32 reference of the kernel's log2-domain softmax with an attention sink.

    ``selected_kv`` is [slots, 512] FP32 dequantized KV; the QK dot uses it
    rounded to BF16 (the kernel casts ``k`` to ``q.dtype``), the V dot uses the
    FP32 values (the kernel's ``tl.dot(p.to(k.dtype), k)`` runs in FP32).
    """
    logits = (q2d.float() @ selected_kv.to(torch.bfloat16).float().T) * (scale * LOG2E)
    sink_logit = sink.float() * LOG2E
    row_max = torch.maximum(logits.max(dim=-1).values, sink_logit)
    probs = torch.exp2(logits - row_max[:, None])
    denom = torch.exp2(sink_logit - row_max) + probs.sum(dim=-1)
    return ((probs @ selected_kv) / denom[:, None]).to(torch.bfloat16)


def _tokens_reference(q2d, indices, lens, swa_kv, scale, sink, extra=None):
    extra_indices, extra_lens, extra_kv = (
        extra if extra is not None else (None, None, None)
    )
    outs = []
    for token in range(q2d.shape[0]):
        parts = []
        if extra_kv is not None:
            n_extra = int(extra_lens[token])
            if n_extra:
                parts.append(extra_kv[extra_indices[token, :n_extra].long()])
        n_swa = int(lens[token])
        parts.append(swa_kv[indices[token, :n_swa].long()])
        outs.append(_reference_attention(q2d[token], torch.cat(parts, 0), scale, sink))
    return torch.stack(outs)


def _fixed_inputs(generator: torch.Generator):
    q = torch.randn(2, 1, HEADS, HEAD_DIM, generator=generator).to(torch.bfloat16)
    # Two tokens with different lengths, slots mixed across both pages; the
    # unused lanes stay -1 and must be masked out.
    indices = torch.tensor(
        [[7, 0, 15, 3, 10, 12, -1, -1], [1, 2, 4, 5, 6, 8, 9, 11]],
        dtype=torch.int32,
    )
    topk_length = torch.tensor([6, 8], dtype=torch.int32)
    attn_sink = torch.randn(HEADS, generator=generator)
    return q, indices, topk_length, attn_sink


def test_ue8m0_lut_matches_torch_e4m3():
    # The LUT is the SM86 substitute for fp8 mma; check every finite byte.
    lut = sparse_mla._make_fp8_e4m3_lut()
    raw = torch.arange(256, dtype=torch.uint8)
    expected = raw.view(torch.float8_e4m3fn).float()
    finite = ~torch.isnan(expected)  # 0x7F / 0xFF are NaN in e4m3fn
    torch.testing.assert_close(lut[finite], expected[finite], rtol=0.0, atol=0.0)


def test_sm86_fp8_entry_point_and_dispatch_choose_triton():
    # No native flash_mla binary for SM86: both the fp8 entry point and the
    # capability dispatch must land on the Triton kernels, without importing
    # the Hopper-only package.
    assert dispatch.should_use_triton_fallback((8, 6)) is True
    assert dispatch.select_sparse_mla_backend((8, 6)) == "triton"
    assert dispatch.select_sparse_mla_backend((8, 6), backend="triton") == "triton"
    assert dispatch.select_sparse_mla_backend((9, 0)) == "flash_mla"
    assert dispatch.select_sparse_mla_backend((12, 0)) == "flashinfer_sm120"
    assert dispatch.should_use_triton_fallback((9, 0)) is False

    assert dispatch.select_decode_kernel((8, 6), 584, 2, 8) == "fp8_lut"
    assert dispatch.select_decode_kernel((8, 0), 584, 2, 8) == "fp8_lut"
    assert dispatch.select_decode_kernel((8, 6), 1024, 2, 8) == "bf16_legacy"
    assert dispatch.select_decode_kernel((8, 6), 1024, 1, 512) == "bf16_two_stage"
    assert dispatch.is_sm86_decode_fast_path((8, 6), 1, 512) is True
    assert dispatch.is_sm86_decode_fast_path((8, 6), 2, 512) is False
    assert dispatch.is_sm86_decode_fast_path((8, 6), 1, 511) is False
    assert dispatch.is_sm86_decode_fast_path((9, 0), 1, 512) is False
    with pytest.raises(ValueError):
        dispatch.select_decode_kernel((8, 6), 528, 1, 512)  # V4.1 fp8 layout

    assert "flash_mla" not in sys.modules


def test_fp8_decode_matches_reference():
    generator = torch.Generator().manual_seed(0)
    cache, dequant = _build_fp8_cache(PAGE_SIZE, NUM_PAGES, generator)
    q, indices, topk_length, attn_sink = _fixed_inputs(generator)
    scale = 1.0 / (HEAD_DIM**0.5)
    expected = _tokens_reference(
        q.squeeze(1), indices, topk_length, dequant, scale, attn_sink
    )

    # Direct kernel entry point, pre-allocated output (the fork's ABI).
    out = torch.empty(2, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    sparse_mla.decode_sparse_attention_triton(
        q.squeeze(1),
        cache.squeeze(2),
        indices,
        topk_length,
        scale,
        attn_sink,
        out,
    )
    torch.testing.assert_close(
        out.float(), expected.float(), rtol=COMPAT_RTOL, atol=COMPAT_ATOL
    )

    # Backend ABI: 4-D q / cache, 3-D indices, returns [B, 1, H, head_dim_v].
    packed, _ = dispatch.flash_mla_with_kvcache_triton(
        q=q,
        k_cache=cache,
        head_dim_v=HEAD_DIM,
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=None,
        softmax_scale=scale,
        is_fp8_kvcache=True,
        indices=indices.unsqueeze(1),
        topk_length=topk_length,
        attn_sink=attn_sink,
    )
    assert packed.shape == (2, 1, HEADS, HEAD_DIM)
    torch.testing.assert_close(
        packed.squeeze(1).float(), expected.float(), rtol=COMPAT_RTOL, atol=COMPAT_ATOL
    )


def test_fp8_decode_with_extra_cache_compress_ratio_4():
    generator = torch.Generator().manual_seed(1)
    cache, dequant = _build_fp8_cache(PAGE_SIZE, NUM_PAGES, generator)
    # compress_ratio=4 -> page_size // 4 = 2 rows per compress page, same 584 B
    # rows; the kernel derives the in-page scale base from shape[1].
    extra_page_size = PAGE_SIZE // 4
    extra_cache, extra_dequant = _build_fp8_cache(extra_page_size, 2, generator)
    assert extra_cache.shape[1] == extra_page_size

    q, indices, topk_length, attn_sink = _fixed_inputs(generator)
    extra_indices = torch.tensor(
        [[3, 1, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32
    )
    extra_lengths = torch.tensor([2, 0], dtype=torch.int32)
    scale = 1.0 / (HEAD_DIM**0.5)
    expected = _tokens_reference(
        q.squeeze(1),
        indices,
        topk_length,
        dequant,
        scale,
        attn_sink,
        extra=(extra_indices, extra_lengths, extra_dequant),
    )

    packed, _ = dispatch.flash_mla_with_kvcache_triton(
        q=q,
        k_cache=cache,
        head_dim_v=HEAD_DIM,
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=None,
        softmax_scale=scale,
        is_fp8_kvcache=True,
        indices=indices.unsqueeze(1),
        topk_length=topk_length,
        attn_sink=attn_sink,
        extra_k_cache=extra_cache,
        extra_indices_in_kvcache=extra_indices.unsqueeze(1),
        extra_topk_length=extra_lengths,
    )
    torch.testing.assert_close(
        packed.squeeze(1).float(), expected.float(), rtol=COMPAT_RTOL, atol=COMPAT_ATOL
    )


def test_bf16_cache_legacy_and_two_stage():
    generator = torch.Generator().manual_seed(2)
    cache, dequant = _build_bf16_cache(PAGE_SIZE, NUM_PAGES, generator)
    q, indices, topk_length, attn_sink = _fixed_inputs(generator)
    scale = 1.0 / (HEAD_DIM**0.5)
    expected = _tokens_reference(
        q.squeeze(1), indices, topk_length, dequant.float(), scale, attn_sink
    )

    out_legacy = torch.empty(2, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    sparse_mla.decode_sparse_attention_bf16_legacy(
        q.squeeze(1), cache.squeeze(2), indices, topk_length, scale, attn_sink,
        out_legacy,
    )
    torch.testing.assert_close(
        out_legacy.float(), expected.float(), rtol=COMPAT_RTOL, atol=COMPAT_ATOL
    )

    # The two-stage kernel is dispatch's H=64 / one-token fast path, but the
    # launcher itself is shape agnostic; run it on the same 2 tokens.
    out_two_stage = torch.empty(2, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    sparse_mla.decode_sparse_attention_bf16(
        q.squeeze(1), cache.squeeze(2), indices, topk_length, scale, attn_sink,
        out_two_stage,
    )
    torch.testing.assert_close(
        out_two_stage.float(), expected.float(), rtol=COMPAT_RTOL, atol=COMPAT_ATOL
    )

    packed, _ = dispatch.flash_mla_with_kvcache_triton(
        q=q,
        k_cache=cache,
        head_dim_v=HEAD_DIM,
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=None,
        softmax_scale=scale,
        is_fp8_kvcache=False,
        indices=indices.unsqueeze(1),
        topk_length=topk_length,
        attn_sink=attn_sink,
    )
    assert packed.shape == (2, 1, HEADS, HEAD_DIM)
    torch.testing.assert_close(
        packed.squeeze(1).float(), expected.float(), rtol=COMPAT_RTOL, atol=COMPAT_ATOL
    )
