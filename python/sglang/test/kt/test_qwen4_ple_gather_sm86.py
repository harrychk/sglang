"""Qwen4 PLE/engram gather from an FP8 host table on pre-SM89 GPUs.

The table stays host-resident; the gather kernel decodes E4M3 bytes to BF16
instead of loading through Triton's SM89-only ``fp8e4nv`` dtype.
"""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.interpret,
    pytest.mark.skipif(
        os.environ.get("TRITON_INTERPRET") != "1",
        reason="Triton kernels need TRITON_INTERPRET=1 for a CPU-only run",
    ),
]


def _gather(table: torch.Tensor, ids: torch.Tensor, *, is_fp8: bool, fp8_bytes: bool):
    from sglang.srt.models.qwen4_exp import _gather_ple_embedding_from_pinned_kernel

    out = torch.empty(ids.numel(), table.shape[1], dtype=torch.bfloat16)
    _gather_ple_embedding_from_pinned_kernel[(ids.numel(),)](
        table.data_ptr(),
        ids,
        out,
        embedding_dim=table.shape[1],
        tp_vocab_start=0,
        tp_vocab_end=table.shape[0],
        is_fp8=is_fp8,
        FP8_BYTES=fp8_bytes,
        BLOCK_D=table.shape[1],
    )
    return out


@pytest.mark.parametrize("fp8_bytes", [True, False], ids=["bytes", "fp8e4nv"])
def test_fp8_ple_gather_matches_dequant(fp8_bytes: bool) -> None:
    torch.manual_seed(0)
    rows, dim = 8, 64
    table = (torch.randn(rows, dim) * 0.5).to(torch.float8_e4m3fn)
    ids = torch.tensor([0, 3, 7, 100, 2], dtype=torch.int64)
    out = _gather(table, ids, is_fp8=True, fp8_bytes=fp8_bytes)

    ref = table.float().to(torch.bfloat16)
    assert torch.equal(out[:3], ref[[0, 3, 7]])
    assert torch.equal(out[4], ref[2])
    # An id outside this TP shard must produce a zero row.
    assert torch.count_nonzero(out[3]) == 0


def test_bf16_ple_gather_is_unchanged() -> None:
    torch.manual_seed(1)
    rows, dim = 8, 64
    table = torch.randn(rows, dim, dtype=torch.bfloat16)
    ids = torch.tensor([0, 3, 7, 100, 2], dtype=torch.int64)
    out = _gather(table, ids, is_fp8=False, fp8_bytes=False)

    assert torch.equal(out[:3], table[[0, 3, 7]])
    assert torch.equal(out[4], table[2])
    assert torch.count_nonzero(out[3]) == 0
