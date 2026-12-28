"""SM86 block-FP8 byte decoding for Qwen4 MoE experts.

SM86 has no FP8 tensor-core MMA and Triton cannot lower ``fp8e4nv`` there, so
the Qwen4 MoE path keeps the checkpoint's E4M3 weights in memory, decodes them
to BF16 per K tile, and runs BF16 tensor-core GEMMs with BF16 activations.
These tests pin the byte decoder and the two GEMM/scale variants on the Triton
interpreter (no GPU required).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

import sglang.kernels.ops.moe.fused_moe_triton_kernels as moe_kernels
from sglang.kernels.ops.quantization.fp8_bytes import e4m3_bytes_to_bf16

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.interpret,
    pytest.mark.skipif(
        os.environ.get("TRITON_INTERPRET") != "1",
        reason="Triton kernels need TRITON_INTERPRET=1 for a CPU-only run",
    ),
]

BLOCK = 128
ATOL = RTOL = 2e-2


@pytest.fixture(scope="module", autouse=True)
def _interpreter_bf16_dot():
    """Teach Triton's interpreter to do a real BF16 ``tl.dot``.

    The interpreter keeps BF16 as raw uint16 and hands it to ``np.matmul``.
    Widen both operands through the interpreter's fp32 converter first so the
    BF16-upcast MoE kernel can be checked numerically on CPU.
    """
    if os.environ.get("TRITON_INTERPRET") != "1":
        yield
        return

    from triton.runtime import interpreter as ti

    original_create_dot = ti.InterpreterBuilder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        if a.dtype == tl.bfloat16 and b.dtype == tl.bfloat16:
            lhs = ti._convert_float(a.data, a.dtype, tl.float32, None).view(np.float32)
            rhs = ti._convert_float(b.data, b.dtype, tl.float32, None).view(np.float32)
            acc = np.matmul(lhs, rhs, dtype=np.float32) + d.data
            return ti.TensorHandle(acc, d.dtype.scalar)
        return original_create_dot(
            self, a, b, d, input_precision, max_num_imprecise_acc
        )

    ti.InterpreterBuilder.create_dot = create_dot
    try:
        yield
    finally:
        ti.InterpreterBuilder.create_dot = original_create_dot


@triton.jit
def _decode_probe(src, dst, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(dst + offs, e4m3_bytes_to_bf16(tl.load(src + offs)))


def _quantize_block_fp8_f32(
    weight: torch.Tensor, block: int = BLOCK
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blockwise E4M3 quantization with the checkpoint's FP32 block scales."""
    n, k = weight.shape
    assert n % block == 0 and k % block == 0
    blocks = weight.float().reshape(n // block, block, k // block, block)
    scale = (blocks.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    q = (
        (blocks / scale[:, None, :, None])
        .clamp(-448.0, 448.0)
        .reshape(n, k)
        .to(torch.float8_e4m3fn)
    )
    return q, scale.to(torch.float32)


def _dequantize_block_fp8_f32(
    weight: torch.Tensor, scale: torch.Tensor, block: int = BLOCK
) -> torch.Tensor:
    n, k = weight.shape
    blocks = weight.float().reshape(n // block, block, k // block, block)
    return (blocks * scale[:, None, :, None]).reshape(n, k)


def _routing(top_k: int, num_tokens: int, num_experts: int):
    """Route every token to every expert (top_k == num_experts)."""
    assert top_k == num_experts
    topk_ids = torch.arange(top_k, dtype=torch.int32).repeat(num_tokens, 1)
    topk_weights = torch.ones(num_tokens, top_k, dtype=torch.float32)
    block_m = 16
    routes_per_expert = num_tokens * top_k // num_experts
    assert routes_per_expert % block_m == 0
    num_blocks = num_experts * (routes_per_expert // block_m)
    sentinel = num_tokens * top_k
    sorted_ids = torch.full((num_blocks * block_m,), sentinel, dtype=torch.int32)
    expert_ids = torch.empty((num_blocks,), dtype=torch.int32)
    for e in range(num_experts):
        routes = torch.nonzero(topk_ids.reshape(-1) == e, as_tuple=False).flatten()
        start = e * (routes_per_expert // block_m) * block_m
        sorted_ids[start : start + routes.numel()] = routes.to(torch.int32)
        expert_ids[e * (routes_per_expert // block_m)] = e
    num_tokens_post_padded = torch.tensor([num_blocks * block_m], dtype=torch.int32)
    return topk_ids, topk_weights, sorted_ids, expert_ids, num_tokens_post_padded


def _invoke(
    hidden_states: torch.Tensor,
    weights: torch.Tensor,
    scales: torch.Tensor,
    output: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    top_k: int,
    block_size_n: int,
) -> None:
    config = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": block_size_n,
        "BLOCK_SIZE_K": BLOCK,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 2,
    }
    moe_kernels.invoke_fused_moe_kernel(
        hidden_states,
        weights,
        None,
        output,
        None,
        scales,
        None,
        topk_weights,
        topk_ids,
        sorted_ids,
        expert_ids,
        num_tokens_post_padded,
        False,
        top_k,
        config,
        tl.bfloat16,
        use_fp8_w8a8=True,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        block_shape=[BLOCK, BLOCK],
        a_use_tma=False,
        b_use_tma=False,
        filter_expert=True,
    )


def test_e4m3_bytes_to_bf16_matches_torch() -> None:
    src = torch.arange(256, dtype=torch.uint8)
    dst = torch.empty(256, dtype=torch.bfloat16)
    _decode_probe[(1,)](src, dst, N=256)

    ref = src.view(torch.float8_e4m3fn).float()
    finite = torch.isfinite(ref)
    got = dst.float()
    assert torch.equal(got[finite], ref[finite])
    # The long-standing dense decoder maps the two NaN encodings to +-480.
    assert got[0x7F].item() == 480.0
    assert got[0xFF].item() == -480.0


@pytest.mark.parametrize("block_size_n", [BLOCK, 2 * BLOCK])
def test_moe_block_fp8_bytes_matches_dequant_reference(
    block_size_n: int, monkeypatch
) -> None:
    """Both GEMMs stay in BF16 and never quantize the activation to FP8."""
    monkeypatch.setattr(moe_kernels, "fp8_loads_from_bytes", lambda: True)

    def _unexpected_activation_quant(*args, **kwargs):
        raise AssertionError("pre-SM89 block-FP8 MoE must keep BF16 activations")

    monkeypatch.setattr(
        moe_kernels, "sglang_per_token_group_quant_fp8", _unexpected_activation_quant
    )
    monkeypatch.setattr(
        moe_kernels, "per_token_group_quant_fp8", _unexpected_activation_quant
    )

    torch.manual_seed(0)
    num_tokens, hidden, intermediate, num_experts, top_k = 16, 256, 128, 2, 2
    hidden_states = torch.randn(num_tokens, hidden, dtype=torch.bfloat16) * 0.5
    w1 = torch.randn(
        num_experts, 2 * intermediate, hidden, dtype=torch.bfloat16
    ) * 0.05
    w2 = torch.randn(
        num_experts, hidden, intermediate, dtype=torch.bfloat16
    ) * 0.05

    q1, s1 = zip(*(_quantize_block_fp8_f32(w1[e]) for e in range(num_experts)))
    q2, s2 = zip(*(_quantize_block_fp8_f32(w2[e]) for e in range(num_experts)))
    q1, s1 = torch.stack(q1), torch.stack(s1)
    q2, s2 = torch.stack(q2), torch.stack(s2)

    topk_ids, topk_weights, sorted_ids, expert_ids, num_post = _routing(
        top_k, num_tokens, num_experts
    )
    assert sorted_ids.shape[0] == num_tokens * top_k

    gate_up = torch.empty(
        num_tokens * top_k, 2 * intermediate, dtype=torch.bfloat16
    )
    _invoke(
        hidden_states,
        q1,
        s1,
        gate_up,
        topk_ids,
        topk_weights,
        sorted_ids,
        expert_ids,
        num_post,
        top_k=top_k,
        block_size_n=block_size_n,
    )

    w1_deq = torch.stack(
        [
            _dequantize_block_fp8_f32(q1[e], s1[e])
            for e in range(num_experts)
        ]
    )
    ref_gate_up = torch.empty(
        num_tokens * top_k, 2 * intermediate, dtype=torch.float32
    )
    for token in range(num_tokens):
        for slot in range(top_k):
            route = token * top_k + slot
            expert = int(topk_ids[token, slot])
            ref_gate_up[route] = hidden_states[token].float() @ w1_deq[expert].T
    torch.testing.assert_close(
        gate_up.float(), ref_gate_up, atol=ATOL, rtol=RTOL
    )

    # The production path activates in BF16 and feeds that to the down GEMM.
    activated = (
        torch.nn.functional.silu(gate_up.float()[:, :intermediate])
        * gate_up.float()[:, intermediate:]
    ).to(torch.bfloat16)
    down = torch.empty(num_tokens * top_k, hidden, dtype=torch.bfloat16)
    _invoke(
        activated,
        q2,
        s2,
        down,
        topk_ids,
        topk_weights,
        sorted_ids,
        expert_ids,
        num_post,
        top_k=1,
        block_size_n=block_size_n,
    )

    w2_deq = torch.stack(
        [
            _dequantize_block_fp8_f32(q2[e], s2[e])
            for e in range(num_experts)
        ]
    )
    ref_down = torch.empty(num_tokens * top_k, hidden, dtype=torch.float32)
    for token in range(num_tokens):
        for slot in range(top_k):
            route = token * top_k + slot
            expert = int(topk_ids[token, slot])
            ref_down[route] = activated[route].float() @ w2_deq[expert].T
    torch.testing.assert_close(down.float(), ref_down, atol=ATOL, rtol=RTOL)


def test_moe_bytes_path_rejects_fp8_activation(monkeypatch) -> None:
    """Pre-quantized activations cannot run on the BF16 W8A16 kernel."""
    monkeypatch.setattr(moe_kernels, "fp8_loads_from_bytes", lambda: True)
    q1 = torch.zeros(1, BLOCK, BLOCK, dtype=torch.float8_e4m3fn)
    s1 = torch.ones(1, 1, 1, dtype=torch.float32)
    topk_ids = torch.zeros(16, 1, dtype=torch.int32)
    topk_weights = torch.ones(16, 1, dtype=torch.float32)
    sorted_ids, expert_ids, num_post = _routing(1, 16, 1)[2:]
    with pytest.raises(AssertionError, match="BF16 activations"):
        _invoke(
            q1.view(-1, BLOCK).to(torch.float8_e4m3fn),
            q1,
            s1,
            torch.empty(16, BLOCK, dtype=torch.bfloat16),
            topk_ids,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_post,
            top_k=1,
            block_size_n=BLOCK,
        )
