"""Fused SM8x Qwen4 QSA compressed-KV fake quantization."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)

_HEAD_DIM = 256
_LOGGED_ONCE = False


@cache_once
def _module():
    return load_jit(
        "qwen4_kv_fake_quant",
        cuda_files=["quantization/qwen4_kv_fake_quant.cuh"],
        cuda_wrappers=[("run", "qwen4_kv_fake_quant")],
    )


def try_run_qwen4_kv_fake_quant_sm8x(
    k: torch.Tensor,
    v: torch.Tensor,
    head_dim: int,
):
    """Return fused fake-quantized K/V on pre-SM89 CUDA, else ``None``.

    The caller keeps the original PyTorch/Triton path when this returns
    ``None``.  ``v`` may be a column view into the QKV projection output, so
    each input's token stride is read by the kernel rather than requiring
    contiguous inputs.
    """
    global _LOGGED_ONCE
    if not (
        k.is_cuda
        and v.is_cuda
        and k.device == v.device
        and head_dim == _HEAD_DIM
        and k.dim() == 2
        and v.dim() == 2
        and k.shape == v.shape
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and k.shape[1] % _HEAD_DIM == 0
        and k.stride(1) == 1
        and v.stride(1) == 1
        and k.stride(0) >= k.shape[1]
        and v.stride(0) >= v.shape[1]
        and not torch.compiler.is_compiling()
    ):
        return None

    arch = current_arch()
    if not (arch.is_sm(8) and not arch.is_sm_at_least(8, 9)):
        return None

    out_k = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    out_v = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if not _LOGGED_ONCE:
        logger.info(
            "Using SM8x fused QSA K/V fake-quant CUDA path "
            "(tokens=%d, width=%d, head_dim=%d)",
            k.shape[0],
            k.shape[1],
            head_dim,
        )
        _LOGGED_ONCE = True
    _module().run(k, v, out_k, out_v)
    return out_k, out_v
