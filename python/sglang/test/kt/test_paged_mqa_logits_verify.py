"""Torch paged MQA logits: the speculative-verify (``next_n > 1``) row layout.

The DSV4 indexer's DeepGEMM fallback (``SGLANG_FP8_PAGED_MQA_LOGITS_TORCH``)
scores one query row per request on decode. Speculative verify scores
``next_n`` draft tokens per request, and while the indexer hands it per-row
tensors already, a DeepGEMM-native caller passes ``context_lens`` ``[reqs,
next_n]`` with per-request weights/page table. ``flatten_paged_mqa_logits_rows``
normalizes both to one row per query token; these tests pin that against a
per-row dense reference built from the same fp8 cache::

    score[r, j] = sum_h relu(kv[j] . q[r, h]) * w[r, h] * scale[j]
    score[r, j] = 0 for j >= seq_len[r]      # padded to max_seq_len

The cache layout is the indexer's fused one: ``[pages, 64, 1, 128 + 4]`` uint8,
128 fp8-E4M3 values then one fp32 scale per token.

Run the CPU part with the suite default, the chunking test with::

    PYTEST_ADDOPTS="" python -m pytest \
        sglang-0.5.23/python/sglang/test/kt/test_paged_mqa_logits_verify.py -q -m gpu
"""

from __future__ import annotations

import pytest
import torch

from sglang.srt.layers.attention.dsa import utils as dsa_utils
from sglang.srt.layers.attention.dsa.utils import _fp8_paged_mqa_logits_torch
from sglang.srt.layers.attention.dsv4.indexer import (
    FP8_DTYPE,
    flatten_paged_mqa_logits_rows,
    fp8_paged_mqa_logits_torch,
)

BLOCK_SIZE = 64
HEAD_DIM = 128
HEADS = 4
# The kernel reduces in bf16, the reference in fp32: ~0.3% of the score scale.
RTOL = 1e-2
ATOL = 1e-1


def _paged_cache(num_pages: int, seed: int) -> torch.Tensor:
    """[pages, 64, 1, 132] uint8, the indexer pool's page layout.

    The store kernel (``fused_store_indexer_cache``) writes each page as all
    64x128 fp8 values first, then the 64 fp32 scales, i.e. the page is 8448
    bytes but the 132-byte token rows are *not* interleaved. The 4-D view is
    only the shape convention the logits functions take.
    """
    gen = torch.Generator().manual_seed(seed)
    values = (torch.randn(num_pages, BLOCK_SIZE, HEAD_DIM, generator=gen) * 1.5).to(
        FP8_DTYPE
    )
    scales = torch.rand(num_pages, BLOCK_SIZE, generator=gen) + 0.25
    packed = torch.zeros(
        num_pages, BLOCK_SIZE * (HEAD_DIM + 4), dtype=torch.uint8
    )
    packed[:, : BLOCK_SIZE * HEAD_DIM] = values.view(torch.uint8).reshape(
        num_pages, BLOCK_SIZE * HEAD_DIM
    )
    packed[:, BLOCK_SIZE * HEAD_DIM :] = scales.contiguous().view(torch.uint8).reshape(
        num_pages, BLOCK_SIZE * 4
    )
    return packed.view(num_pages, BLOCK_SIZE, 1, HEAD_DIM + 4)


def _queries(num_rows: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(num_rows, 1, HEADS, HEAD_DIM, generator=gen) * 0.5).to(
        FP8_DTYPE
    )


def _weights(num_rows: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(num_rows, HEADS, generator=gen) * 0.5).to(torch.bfloat16)


def _dense_reference(
    q_fp8: torch.Tensor,
    cache: torch.Tensor,
    weight: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    max_seq_len: int,
) -> torch.Tensor:
    """Per-row dense formula, one row at a time, in float32."""
    num_rows = seq_lens.shape[0]
    num_pages = page_table.shape[1]
    width = num_pages * BLOCK_SIZE
    positions = torch.arange(width)
    flat = cache.view(-1, BLOCK_SIZE * (HEAD_DIM + 4))
    out = torch.zeros(num_rows, max_seq_len, dtype=torch.float32)
    for row in range(num_rows):
        pages = page_table[row].clamp(min=0).to(torch.int64)
        gathered = flat[pages]  # [pages, 8448]: values block then scale block
        values = (
            gathered[:, : BLOCK_SIZE * HEAD_DIM]
            .contiguous()
            .view(FP8_DTYPE)
            .to(torch.bfloat16)
            .float()
            .reshape(width, HEAD_DIM)
        )
        scales = (
            gathered[:, BLOCK_SIZE * HEAD_DIM :]
            .contiguous()
            .view(torch.float32)
            .reshape(width)
        )
        q = q_fp8[row, 0].to(torch.bfloat16).float()  # [heads, dim]
        scores = torch.relu(values @ q.t())  # [width, heads]
        dense = (scores * weight[row].float().unsqueeze(0)).sum(-1) * scales
        dense = dense.masked_fill(positions >= seq_lens[row], 0.0)
        kept = min(width, max_seq_len)
        out[row, :kept] = dense[:kept]
    return out


@pytest.fixture()
def verify_layout():
    """reqs=2, next_n=3: grouped lengths, per-request weights and page table."""
    reqs, next_n, num_pages = 2, 3, 4
    seq_lens = torch.tensor([[5, 70, 200], [1, 64, 256]], dtype=torch.int32)
    page_table = torch.tensor([[0, 1, 2, 3], [3, 1, 0, 2]], dtype=torch.int32)
    cache = _paged_cache(num_pages + 4, seed=7)  # +4 unused pages, ids < n
    q_fp8 = _queries(reqs * next_n, seed=11)
    weight = _weights(reqs, seed=13)
    max_seq_len = num_pages * BLOCK_SIZE + 37  # forces the zero pad
    return {
        "reqs": reqs,
        "next_n": next_n,
        "seq_lens": seq_lens,
        "page_table": page_table,
        "cache": cache,
        "q_fp8": q_fp8,
        "weight": weight,
        "max_seq_len": max_seq_len,
    }


def _rows(layout) -> tuple:
    next_n = layout["next_n"]
    return (
        layout["q_fp8"],
        layout["weight"].repeat_interleave(next_n, dim=0),
        layout["seq_lens"].reshape(-1),
        layout["page_table"].repeat_interleave(next_n, dim=0),
    )


def _assert_same(got: torch.Tensor, want: torch.Tensor) -> None:
    """Bitwise equality; fp8 has no ``equal`` on CPU, compare its bytes."""
    if got.dtype == FP8_DTYPE:
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    else:
        assert torch.equal(got, want)


@pytest.mark.cpu
def test_flatten_grouped_verify_layout(verify_layout):
    q_fp8, weight, seq_lens, page_table = flatten_paged_mqa_logits_rows(
        verify_layout["q_fp8"],
        verify_layout["weight"],
        verify_layout["seq_lens"],
        verify_layout["page_table"],
    )
    want_q, want_w, want_lens, want_table = _rows(verify_layout)
    _assert_same(q_fp8, want_q)
    _assert_same(weight, want_w)
    _assert_same(seq_lens, want_lens)
    _assert_same(page_table, want_table)


@pytest.mark.cpu
def test_flatten_is_idempotent(verify_layout):
    rows = _rows(verify_layout)
    again = flatten_paged_mqa_logits_rows(*rows)
    for got, want in zip(again, rows):
        _assert_same(got, want)


@pytest.mark.cpu
def test_flatten_rejects_mismatched_rows(verify_layout):
    q_fp8, weight, seq_lens, page_table = _rows(verify_layout)
    with pytest.raises(AssertionError):
        flatten_paged_mqa_logits_rows(q_fp8[:-1], weight, seq_lens, page_table)
    with pytest.raises(AssertionError):
        # 4 weight rows do not tile the 6 query rows (2 would: the grouped form).
        flatten_paged_mqa_logits_rows(q_fp8, weight[:4], seq_lens, page_table)


@pytest.mark.cpu
def test_verify_grouped_matches_dense(verify_layout):
    """next_n>1 with [reqs, next_n] lengths / per-request weights+table."""
    q_fp8, weight, seq_lens, page_table = _rows(verify_layout)
    want = _dense_reference(
        q_fp8,
        verify_layout["cache"],
        weight,
        seq_lens,
        page_table,
        verify_layout["max_seq_len"],
    )
    got = fp8_paged_mqa_logits_torch(
        verify_layout["q_fp8"],
        verify_layout["cache"],
        verify_layout["weight"],
        verify_layout["seq_lens"],
        verify_layout["page_table"],
        None,  # no DeepGEMM schedule: the torch indexer takes none
        verify_layout["max_seq_len"],
        clean_logits=False,
    )
    assert got.shape == want.shape
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, want, rtol=RTOL, atol=ATOL)
    # Masked columns are exactly zero, not merely close.
    positions = torch.arange(got.shape[1])
    invalid = positions.unsqueeze(0) >= seq_lens.unsqueeze(1)
    assert torch.count_nonzero(got[invalid]) == 0
    # The pad past the page-table rectangle is zero too.
    rectangle = verify_layout["page_table"].shape[1] * BLOCK_SIZE
    assert torch.count_nonzero(got[:, rectangle:]) == 0


@pytest.mark.cpu
def test_verify_grouped_equals_per_row(verify_layout):
    """Grouped inputs produce exactly the pre-flattened per-row result."""
    q_fp8, weight, seq_lens, page_table = _rows(verify_layout)
    grouped = fp8_paged_mqa_logits_torch(
        verify_layout["q_fp8"],
        verify_layout["cache"],
        verify_layout["weight"],
        verify_layout["seq_lens"],
        verify_layout["page_table"],
        None,
        verify_layout["max_seq_len"],
        clean_logits=False,
    )
    per_row = fp8_paged_mqa_logits_torch(
        q_fp8,
        verify_layout["cache"],
        weight,
        seq_lens,
        page_table,
        None,
        verify_layout["max_seq_len"],
        clean_logits=False,
    )
    assert torch.equal(grouped, per_row)


@pytest.mark.cpu
def test_decode_layout_unchanged(verify_layout):
    """One row per request, 1-D lengths and per-row table (the decode path)."""
    q_fp8, weight, seq_lens, page_table = _rows(verify_layout)
    want = _dense_reference(
        q_fp8,
        verify_layout["cache"],
        weight,
        seq_lens,
        page_table,
        verify_layout["max_seq_len"],
    )
    got = fp8_paged_mqa_logits_torch(
        q_fp8,
        verify_layout["cache"],
        weight,
        seq_lens.unsqueeze(-1),  # the [rows, 1] decode form
        page_table,
        None,
        verify_layout["max_seq_len"],
        clean_logits=False,
    )
    torch.testing.assert_close(got, want, rtol=RTOL, atol=ATOL)


@pytest.mark.cpu
def test_truncates_to_max_seq_len(verify_layout):
    q_fp8, weight, seq_lens, page_table = _rows(verify_layout)
    max_seq_len = 100  # shorter than the 4-page rectangle (256)
    got = fp8_paged_mqa_logits_torch(
        verify_layout["q_fp8"],
        verify_layout["cache"],
        verify_layout["weight"],
        verify_layout["seq_lens"],
        verify_layout["page_table"],
        None,
        max_seq_len,
        clean_logits=False,
    )
    want = _dense_reference(
        q_fp8, verify_layout["cache"], weight, seq_lens, page_table, max_seq_len
    )
    assert got.shape == (q_fp8.shape[0], max_seq_len)
    torch.testing.assert_close(got, want, rtol=RTOL, atol=ATOL)


@pytest.mark.cpu
def test_dsa_utils_wrapper_accepts_next_n(verify_layout):
    """The DSA entry point no longer rejects a 2-D context_lens."""
    q_fp8, weight, seq_lens, page_table = _rows(verify_layout)
    want = fp8_paged_mqa_logits_torch(
        q_fp8,
        verify_layout["cache"],
        weight,
        seq_lens,
        page_table,
        None,
        verify_layout["max_seq_len"],
        clean_logits=False,
    )
    got = _fp8_paged_mqa_logits_torch(
        verify_layout["q_fp8"],
        verify_layout["cache"],
        verify_layout["weight"],
        verify_layout["seq_lens"],
        verify_layout["page_table"],
        None,
        verify_layout["max_seq_len"],
        clean_logits=False,
    )
    assert torch.equal(got, want)


@pytest.mark.cpu
def test_deep_gemm_metadata_none_is_accepted(verify_layout):
    """None schedule (torch indexer) is ignored, never dereferenced."""
    got = fp8_paged_mqa_logits_torch(
        verify_layout["q_fp8"],
        verify_layout["cache"],
        verify_layout["weight"],
        verify_layout["seq_lens"],
        verify_layout["page_table"],
        None,
        verify_layout["max_seq_len"],
        clean_logits=False,
    )
    assert got.shape[0] == verify_layout["reqs"] * verify_layout["next_n"]


@pytest.mark.gpu
def test_wrapper_chunks_grouped_verify_rows(verify_layout, monkeypatch):
    """Row chunking slices the flattened rows, so reqs/next_n stay aligned."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    device = torch.device("cuda")
    moved = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in verify_layout.items()
    }
    # Force the per-row-budget chunking branch on a tiny batch.
    monkeypatch.setattr(dsa_utils, "mqa_logits_needs_budget_check", lambda **_: True)
    monkeypatch.setattr(
        dsa_utils, "mqa_logits_static_budget_bytes", lambda **_: 200_000
    )
    want = fp8_paged_mqa_logits_torch(
        moved["q_fp8"],
        moved["cache"],
        moved["weight"],
        moved["seq_lens"].reshape(-1),
        moved["page_table"].repeat_interleave(moved["next_n"], dim=0),
        None,
        moved["max_seq_len"],
        clean_logits=False,
    )
    got = _fp8_paged_mqa_logits_torch(
        moved["q_fp8"],
        moved["cache"],
        moved["weight"],
        moved["seq_lens"],
        moved["page_table"],
        None,
        moved["max_seq_len"],
        clean_logits=False,
    )
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)


def _metadata(**overrides):
    from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata

    kwargs = dict(
        page_size=256,
        compressed_page_size=64,
        page_table=torch.zeros(6, 8, dtype=torch.int32),
        compressed_seq_lens=torch.tensor([5, 70, 200, 1, 64, 256], dtype=torch.int32),
        use_topk_v2=False,
    )
    kwargs.update(overrides)
    return PagedIndexerMetadata(**kwargs)


@pytest.mark.cpu
def test_metadata_torch_indexer_has_no_schedule():
    """The torch indexer's metadata carries no DeepGEMM schedule, and its
    row-chunk plan / copy_ must accept that instead of asserting."""
    from sglang.srt.environ import envs

    with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
        metadata = _metadata()
    assert metadata.deep_gemm_metadata is None
    assert metadata.rows_per_chunk is None
    assert metadata.row_chunks() == [(slice(0, 6), None)]
    assert metadata.max_compressed_seq_len == 8 * 64

    # copy_ (the verify graph's replay path) must rebind a missing schedule,
    # not call copy_ on None. Both objects are built under the torch indexer:
    # without it this CPU test would reach for a DeepGEMM schedule (SM8x has
    # no such kernel, so the process would take an illegal memory access).
    with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
        dst = _metadata()
        src = _metadata()
    src.deep_gemm_metadata = torch.arange(3, dtype=torch.int32)
    src.page_table.fill_(3)
    dst.copy_(src)
    assert dst.deep_gemm_metadata is src.deep_gemm_metadata
    assert torch.equal(dst.page_table, src.page_table)


@pytest.mark.cpu
def test_pre_hopper_gate():
    """The SM8x capability gate leaves Hopper+ (SM90/SM100/SM120) alone."""
    from sglang.srt.arg_groups.model_hook import _is_pre_hopper_cuda
    from sglang.srt.runtime_context import override_platform

    with override_platform(is_cuda=True, is_hip=False, device_capability=(8, 6)):
        assert _is_pre_hopper_cuda() is True
    with override_platform(is_cuda=True, is_hip=False, device_capability=(9, 0)):
        assert _is_pre_hopper_cuda() is False
    with override_platform(is_cuda=True, is_hip=False, device_capability=(10, 0)):
        assert _is_pre_hopper_cuda() is False
    with override_platform(is_cuda=True, is_hip=False, device_capability=(12, 0)):
        assert _is_pre_hopper_cuda() is False
    with override_platform(is_cuda=True, is_hip=True, device_capability=(9, 4)):
        assert _is_pre_hopper_cuda() is False
    with override_platform(is_cuda=False, is_hip=False, device_capability=(None, None)):
        assert _is_pre_hopper_cuda() is False
