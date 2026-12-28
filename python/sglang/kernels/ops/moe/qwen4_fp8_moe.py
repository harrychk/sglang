"""Small-batch Qwen4 block-FP8 MoE GEMV for pre-SM89 CUDA GPUs.

Qwen4's routed experts are stored as E4M3 bytes with [128, 128] block scales.
On SM86 the Triton fused-MoE kernel has to decode the weights to BF16 and use
generic GEMM tiles, which is a poor fit for the single/few-token DFLASH
decode and verify batches.  The CUDA kernel below keeps the same checkpoint
layout, uses one warp per output element, and fuses gate/up + SwiGLU and
down + top-k reduction.  Shapes are intentionally narrow: callers must only
use it for the Qwen4 TP2 [E, 512, 2048] / [E, 2048, 256] expert layout with
block size 128 and top-k 8.  All other shapes keep the existing Triton path.
"""

from __future__ import annotations

import logging

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)

_LOGGED_ONCE = False


@cache_once
def _module():
    return load_jit(
        "qwen4_fp8_moe",
        cuda_files=["moe/qwen4_fp8_moe.cuh"],
        cuda_wrappers=[("run", "qwen4_fp8_moe")],
    )


def run_qwen4_fp8_moe(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    act: torch.Tensor,
    out: torch.Tensor,
    routed_scale: float,
) -> None:
    """Launch the SM8x Qwen4 FP8 MoE fast path on the current CUDA stream."""
    global _LOGGED_ONCE
    if not _LOGGED_ONCE:
        logger.info(
            "Using SM8x FP8 MoE CUDA GEMV path (tokens=%d, experts=%d, topk=%d)",
            hidden.shape[0],
            w13.shape[0],
            topk_ids.shape[1],
        )
        _LOGGED_ONCE = True
    _module().run(
        hidden,
        w13,
        w2,
        w13_scale,
        w2_scale,
        topk_ids,
        topk_weights,
        act,
        out,
        float(routed_scale),
    )
