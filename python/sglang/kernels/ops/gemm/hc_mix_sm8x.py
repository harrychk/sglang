# SPDX-License-Identifier: Apache-2.0
"""Deterministic SM8x gated hyper-connection mix (M = 1..16)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_STREAMS = 4
_HIDDEN = 2048
_WIDTH = _STREAMS * _HIDDEN
_RANK = 256
_MAX_ROWS = 16
_ALIGNMENT = 16
_LOGGED_ONCE = False


@cache_once
def _jit_hc_mix_sm8x_module() -> Module:
    return load_jit(
        "hc_mix_sm8x",
        cuda_files=["gemm/hc_mix_sm8x.cuh"],
        cuda_wrappers=[
            ("hc_norm_mix", "sglang::hc_mix_sm8x::hc_norm_mix"),
            ("hc_mix", "sglang::hc_mix_sm8x::hc_mix"),
        ],
    )


def _aligned_bf16(tensor: torch.Tensor, shape: tuple[int, ...]) -> bool:
    return (
        tensor.shape == shape
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and not tensor.is_neg()
        and tensor.data_ptr() % _ALIGNMENT == 0
    )


def can_use_hc_mix_sm8x(
    hyper_input: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    norm_weight: Optional[torch.Tensor] = None,
) -> bool:
    """Return whether the SM8x HC mix kernels support these operands."""
    if not (
        hyper_input.is_cuda
        and current_arch().is_sm(8)
        and not torch.compiler.is_compiling()
        and hc_count == _STREAMS
        and hidden_size == _HIDDEN
        and hyper_input.ndim == 2
        and 1 <= hyper_input.shape[0] <= _MAX_ROWS
    ):
        return False
    rows = hyper_input.shape[0]
    if not (
        hyper_input.device == down.device == up.device
        and _aligned_bf16(hyper_input, (rows, _WIDTH))
        and _aligned_bf16(down, (_RANK, _WIDTH))
        and _aligned_bf16(up, (_WIDTH, _RANK))
    ):
        return False
    if norm_weight is not None and not (
        norm_weight.device == hyper_input.device
        and _aligned_bf16(norm_weight, (_WIDTH,))
    ):
        return False
    return True


def hc_norm_mix_sm8x(
    hyper_input: torch.Tensor,
    norm_weight: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float,
    *,
    prefetch: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mixed [rows, 2048], normed [rows, 8192]) as BF16 tensors."""
    global _LOGGED_ONCE
    rows = hyper_input.shape[0]
    if not _LOGGED_ONCE:
        logger.info("Using SM8x HC CUDA norm+mix path (rows=%d)", rows)
        _LOGGED_ONCE = True
    normed = torch.empty_like(hyper_input)
    mixed = torch.empty(
        (rows, _HIDDEN), dtype=hyper_input.dtype, device=hyper_input.device
    )
    hidden = hyper_input.new_empty((rows, _RANK))
    _jit_hc_mix_sm8x_module().hc_norm_mix(
        hyper_input,
        norm_weight,
        down,
        up,
        normed,
        hidden,
        mixed,
        float(eps),
        int(prefetch),
    )
    return mixed, normed


def hc_mix_sm8x(
    hyper_input_normed: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    """Mix an already normalized [rows, 8192] BF16 HC stream into [rows, 2048]."""
    global _LOGGED_ONCE
    rows = hyper_input_normed.shape[0]
    if not _LOGGED_ONCE:
        logger.info("Using SM8x HC CUDA mix path (rows=%d)", rows)
        _LOGGED_ONCE = True
    mixed = torch.empty(
        (rows, _HIDDEN),
        dtype=hyper_input_normed.dtype,
        device=hyper_input_normed.device,
    )
    hidden = hyper_input_normed.new_empty((rows, _RANK))
    _jit_hc_mix_sm8x_module().hc_mix(
        hyper_input_normed, down, up, hidden, mixed
    )
    return mixed
