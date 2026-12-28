"""Small-batch BF16 GEMV for SM8x decode (M = 1..8).

The Qwen4 dense projections are already packed where their inputs agree
(GDN qkvz+ba, QSA qkv, shared-expert gate_up).  What remains is a large
number of memory-bound single-row/small-row GEMMs.  cuBLAS leaves bandwidth
on the table for these decode shapes, so this path streams each weight once
per call and reuses it for all M rows.  Only measured Qwen4 TP2 dense widths
and DFLASH draft widths are enabled; routing/indexer linears keep cuBLAS.
Each shape is capped at the largest M measured to win, so block8 falls back
where the smaller widths regress.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_ALIGNMENT = 16
# (N, K) pairs for the Qwen4 target and its 5-layer DFLASH draft, both TP2.
# Target: shared gate_up / draft conv projections (512,2048), GDN out / QSA
# o_proj / PLE value / shared down (2048), QSA QKV (4608,2048), GDN in_proj
# (6176,2048), PLE key (8192,2048) and the LM head (124160,2048).
# Draft: QKV (1280,2048), gate_up (6144,2048), o_proj (2048,1024) and down
# (2048,3072).  Target router (256,2048), QSA indexer (640,2048), draft
# candidate projection (256,2048) and draft fc (2048,10240) stay on cuBLAS.
#
# Each value is the (min, max) M range that beat cuBLAS in the A6000 sweep.
# The narrow target shapes (shared expert K=256/gate_up, draft QKV/o_proj)
# regress above M=5, so block8 keeps them on cuBLAS; the remaining shapes
# win through M=8 (LM head / candidate rows through M=7).  The draft down
# projection (K=3072) is only used from M=5 upward.
_M_RANGE_BY_NK = {
    (512, 2048): (1, 5),
    (2048, 2048): (1, 8),
    (2048, 256): (1, 5),
    (4608, 2048): (1, 8),
    (6176, 2048): (1, 8),
    (8192, 2048): (1, 8),
    (124160, 2048): (1, 8),
    (1280, 2048): (1, 5),
    (6144, 2048): (1, 8),
    (2048, 1024): (1, 5),
    (2048, 3072): (5, 8),
}
_LOGGED_ONCE = False


def _config(m: int, k: int, n: int) -> tuple[int, int, int]:
    # A6000 measurements: warps=4 is best for the M=4/5 large-N projections;
    # M>=6 needs two rows per warp with warps=8 to amortize the shared-memory
    # activation reads, and K=3072 is fastest with that same configuration.
    # K=256 only covers one warp step with unroll=1.
    if k == 256:
        return (1, 1, 8)
    if k == 3072 or m >= 6:
        return (2, 2, 8)
    if m >= 4 and n >= 4096:
        return (1, 2, 4)
    return (1, 2, 8)


@cache_once
def _jit_module(m: int, k: int, rows: int, unroll: int, warps: int) -> Module:
    args = make_cpp_args(m, k, rows, unroll, warps)
    return load_jit(
        "sm8x_bf16_gemv",
        *args,
        cuda_files=["gemm/sm8x_bf16_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::Sm8xBf16GemvKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _aligned_bf16(tensor: torch.Tensor) -> bool:
    return (
        tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and tensor.data_ptr() % _ALIGNMENT == 0
    )


def sm8x_bf16_gemv_applies(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> bool:
    """Whether the SM8x small-M GEMV covers these operands."""
    if bias is not None:
        return False
    if not envs.SGLANG_SM8X_BF16_GEMV.get():
        return False
    if torch.compiler.is_compiling() or is_batch_invariant_mode_enabled():
        return False
    if not current_arch().is_sm(8):
        return False
    if x.ndim != 2 or weight.ndim != 2:
        return False
    m, k = x.shape
    n, wk = weight.shape
    m_range = _M_RANGE_BY_NK.get((n, k))
    if not (
        k == wk
        and m_range is not None
        and m_range[0] <= m <= m_range[1]
        and x.device == weight.device
    ):
        return False
    if not (_aligned_bf16(x) and _aligned_bf16(weight)):
        return False
    if out is not None:
        return (
            out.is_cuda
            and out.device == x.device
            and out.dtype == torch.bfloat16
            and out.shape == (m, n)
            and out.is_contiguous()
            and out.data_ptr() % _ALIGNMENT == 0
        )
    return True


def sm8x_bf16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``x @ weight.T`` for eligible small-M SM8x operands."""
    global _LOGGED_ONCE
    m, k = x.shape
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rows, unroll, warps = _config(m, k, n)
    _jit_module(m, k, rows, unroll, warps).run(x, weight, out)
    if not _LOGGED_ONCE:
        logger.info(
            "Using SM8x small-M BF16 GEMV path (M=%d, K=%d, N=%d)",
            m,
            k,
            n,
        )
        _LOGGED_ONCE = True
    return out
