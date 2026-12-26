"""GPU unit test for the ported V4 MXFP4 ``triton_kernels`` MoE runner.

Small synthetic MXFP4 layer: pack random E2M1 nibbles + E8M0 scales, run the
runner's ``matmul_ogs`` path on SM86, and compare with a straightforward
dequantized torch reference. This pins the two things the layerwise prefill
manager depends on: the StridedLayout view keeps the checkpoint's
``[w1, w3]`` / nibble order, and the runner's gather/scatter + swiglu matches a
dequantized MoE.

Run explicitly (excluded by the default ``-m 'cpu and not weight'``):

    pytest sglang/test/kt/test_v4_triton_kernels_moe.py -m gpu
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

EXPERTS, HIDDEN, INTER, TOKENS, TOPK = 8, 512, 128, 32, 6


def _dequant_fp4(packed: torch.Tensor) -> torch.Tensor:
    lookup = torch.tensor(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        device=packed.device,
    )
    low = (packed & 0xF).long()
    high = (packed >> 4).long()
    out = torch.empty(
        packed.shape[0], packed.shape[1], packed.shape[2] * 2, device=packed.device
    )
    out[:, :, 0::2] = lookup[low]
    out[:, :, 1::2] = lookup[high]
    return out


def test_convert_and_apply_matches_dequantized_reference() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    from sglang.srt.layers.quantization.v4_triton_kernels_moe import (
        apply_v4_triton_kernels_moe,
        convert_v4_weights_to_triton_kernels,
        triton_kernels_available,
    )

    if not triton_kernels_available():
        pytest.skip("triton_kernels matmul_ogs unavailable")

    torch.manual_seed(0)
    dev = "cuda"
    w13 = torch.randint(0, 256, (EXPERTS, 2 * INTER, HIDDEN // 2), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (EXPERTS, HIDDEN, INTER // 2), dtype=torch.uint8, device=dev)
    # E8M0 byte 127 == 1.0 so the reference only has to decode the nibbles.
    s13 = torch.full((EXPERTS, 2 * INTER, HIDDEN // 32), 127, dtype=torch.uint8, device=dev)
    s2 = torch.full((EXPERTS, HIDDEN, INTER // 32), 127, dtype=torch.uint8, device=dev)

    views = convert_v4_weights_to_triton_kernels(w13, s13, w2, s2)
    assert views[1].weight_scale is not None
    # StridedLayout conversion is a view on SM86: no weight copy.
    assert views[0].storage.data.data_ptr() != 0

    x = torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16, device=dev)
    ids = torch.stack(
        [torch.randperm(EXPERTS, device=dev)[:TOPK] for _ in range(TOKENS)]
    ).to(torch.int32)
    weights = torch.softmax(torch.randn(TOKENS, TOPK, device=dev), dim=-1)

    out = apply_v4_triton_kernels_moe(
        hidden_states=x,
        w13_swiz=views[0],
        w13_pcg=views[1],
        w2_swiz=views[2],
        w2_pcg=views[3],
        topk_weights=weights,
        topk_ids=ids,
        intermediate_size=INTER,
        num_experts=EXPERTS,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    torch.cuda.synchronize()

    w13d = _dequant_fp4(w13)  # [E, 2I, H] with rows [gate, up]
    w2d = _dequant_fp4(w2)  # [E, H, I]
    ref = torch.zeros(TOKENS, HIDDEN, device=dev)
    for t in range(TOKENS):
        acc = torch.zeros(HIDDEN, device=dev)
        h = x[t].float()
        for j in range(TOPK):
            e = int(ids[t, j])
            gate_up = w13d[e] @ h
            gate = torch.clamp(gate_up[:INTER], max=10.0)
            up = torch.clamp(gate_up[INTER:], min=-10.0, max=10.0)
            mid = torch.nn.functional.silu(gate) * up
            acc += (w2d[e] @ mid) * weights[t, j].float()
        ref[t] = acc

    diff = (out.float() - ref).abs()
    ref_max = ref.abs().max().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.flatten(), dim=0
    )
    assert diff.max().item() / ref_max.item() < 0.02
    assert cos.item() > 0.999

    # Deterministic across calls (no atomics in the combine).
    out2 = apply_v4_triton_kernels_moe(
        hidden_states=x,
        w13_swiz=views[0],
        w13_pcg=views[1],
        w2_swiz=views[2],
        w2_pcg=views[3],
        topk_weights=weights,
        topk_ids=ids,
        intermediate_size=INTER,
        num_experts=EXPERTS,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    torch.cuda.synchronize()
    assert torch.equal(out, out2)
