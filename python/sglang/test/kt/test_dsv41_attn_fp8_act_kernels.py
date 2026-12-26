"""DSV4.1 non-expert FP8 native target path (SM86) -- native kernel tests.

GPU cases: the activation quantizer stays bit-exact on the fastllm/official
E4M3 block-32 recipe, the fused FP8-weight x BF16-activation GEMM matches the
dequant-then-BF16-GEMM reference for the prefill (M>8) and verify (2..8) modes,
the per-M mode selector is exercised at the boundaries, no BF16 weight copy is
allocated, CUDA-graph capture/replay works, and the real checkpoint's layer-0
attention and shared-expert weights are checked against the fastllm dump /
contract.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from sglang.srt.layers.quantization import dsv41_attn_fp8_act as fp8_native

pytestmark = pytest.mark.gpu


def _torch_act_reference(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """TileKernels/fastllm recipe in PyTorch (reference for the Triton kernel)."""
    xf = x.float()
    m, k = xf.shape
    xb = xf.view(m, k // block, block)
    amax = xb.abs().amax(dim=2, keepdim=True).clamp_min(1e-4)
    ds = amax * (1.0 / 448.0)
    scale = ((ds.view(torch.int32) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    q = torch.clamp(xb * (1.0 / scale), -448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).view(m, k).to(torch.bfloat16)


def _fake_fp8_layer(n, k, seed=0, scale_exp=(124, 131)):
    from sglang.srt.layers.quantization.fp8 import dequant_block_fp8_ue8m0

    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=gen) * 8).to(
        torch.float8_e4m3fn
    )
    lo, hi = scale_exp
    e = torch.randint(lo, hi, (n // 32, k // 32), device="cuda", generator=gen, dtype=torch.uint8)
    scale = (e.to(torch.int32) << 23).view(torch.float32)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
    assert fp8_native.prepare_layer(layer)
    return layer, dequant_block_fp8_ue8m0(w, scale, block=32)


def _policy(**kwargs):
    base = dict(
        groups=frozenset({"mlp"}),
        layers=None,
        act_mode="fastllm",
        kernel="fused",
    )
    base.update(kwargs)
    return fp8_native.Fp8NativePolicy(**base)


@pytest.mark.parametrize("m,k", [(1, 5120), (3, 5120), (76, 5120), (256, 1280), (17, 8192)])
def test_act_quant_kernel_matches_reference(m, k):
    torch.manual_seed(1234)
    x = (torch.randn(m, k, device="cuda") * 2.5).to(torch.bfloat16)
    x[0, :64] = torch.tensor(
        [0.0, 1e-8, 2.0**-9, 1.5 * 2.0**-9, 2.0**-6, 448.0, 447.9] * 9 + [0.0],
        device="cuda",
        dtype=torch.bfloat16,
    )
    out = fp8_native._quantize_activation(x)
    assert torch.equal(out, _torch_act_reference(x))


def test_act_quant_kernel_3d_and_noncontiguous():
    torch.manual_seed(7)
    x = torch.randn(5, 7, 1280, device="cuda", dtype=torch.bfloat16)
    out = fp8_native._quantize_activation(x)
    assert torch.equal(out, _torch_act_reference(x.reshape(-1, 1280)).view_as(x))
    xt = x.transpose(0, 1)
    out = fp8_native._quantize_activation(xt)
    assert torch.equal(out, _torch_act_reference(xt.reshape(-1, 1280)).view_as(xt))


def test_fused_kernel_matches_dequant_then_gemm():
    """FP8 weight x quantized activation == dequant(weight) x quant(act), fp32 acc."""
    for m in (1, 4, 5, 9, 17, 76):
        layer, wb = _fake_fp8_layer(320, 640, seed=m)
        x = torch.randn(m, 640, device="cuda", dtype=torch.bfloat16)
        policy = _policy(act_mode="quantize")
        out = fp8_native.apply_linear(layer, x, None, policy)
        ref = torch.matmul(
            fp8_native._quantize_activation(x).float(), wb.float().T
        )
        rel = (out.float() - ref).norm() / ref.norm()
        # The fused kernel folds each UE8M0 block scale into the FP8->BF16
        # weight tile before an FP32-accumulating bf16 tensor-core dot; the
        # reference is an exact fp32 GEMM of the dequantized operands, so the
        # only difference is FP32 accumulation order (no extra bf16 rounding).
        assert rel < 5e-3, (m, rel)


def test_fastllm_per_m_mode_boundaries():
    """2..8 rows: raw BF16 W8A16; 1 and >8 rows: E4M3 activation grid."""
    torch.manual_seed(3)
    layer, wb = _fake_fp8_layer(320, 640, seed=5)
    policy = _policy(act_mode="fastllm")
    assert fp8_native._should_quantize_activation(policy, 1) is True
    assert fp8_native._should_quantize_activation(policy, 2) is False
    assert fp8_native._should_quantize_activation(policy, 5) is False
    assert fp8_native._should_quantize_activation(policy, 8) is False
    assert fp8_native._should_quantize_activation(policy, 9) is True

    x = torch.randn(5, 640, device="cuda", dtype=torch.bfloat16)
    raw = torch.nn.functional.linear(x, wb)
    out = fp8_native.apply_linear(layer, x, None, policy)
    rel_raw = (out.float() - raw.float()).norm() / raw.float().norm()
    assert rel_raw < 1e-3, rel_raw
    # An 8-row batch is still W8A16 ...
    x8 = torch.randn(8, 640, device="cuda", dtype=torch.bfloat16)
    out8 = fp8_native.apply_linear(layer, x8, None, policy)
    raw8 = torch.nn.functional.linear(x8, wb)
    assert (out8.float() - raw8.float()).norm() / raw8.float().norm() < 1e-3
    # ... a 9-row batch is back on the quantized grid.
    x9 = torch.randn(9, 640, device="cuda", dtype=torch.bfloat16)
    out9 = fp8_native.apply_linear(layer, x9, None, policy)
    q9 = torch.nn.functional.linear(fp8_native._quantize_activation(x9), wb)
    assert (out9.float() - q9.float()).norm() / q9.float().norm() < 1e-3
    # 1-row decode keeps the E4M3 grid in fastllm mode.
    x1 = torch.randn(1, 640, device="cuda", dtype=torch.bfloat16)
    out1 = fp8_native.apply_linear(layer, x1, None, policy)
    q1 = torch.nn.functional.linear(fp8_native._quantize_activation(x1), wb)
    assert (out1.float() - q1.float()).norm() / q1.float().norm() < 1e-3
    # The mode switch is visible: raw and quantized activations differ.
    q4 = torch.nn.functional.linear(fp8_native._quantize_activation(x), wb)
    assert (q4.float() - raw.float()).norm() / raw.float().norm() > 5e-3


def test_no_bf16_weight_cache_allocated():
    """The fused path keeps the FP8 weight and allocates no BF16 copy."""
    n, k = 4096, 4096
    layer, _ = _fake_fp8_layer(n, k, seed=11)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer._dsv41_attn_fp8_act_weight_bf16 is None
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    policy = _policy(act_mode="quantize")
    for m in (1, 4, 76):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        out = fp8_native.apply_linear(layer, x, None, policy)
        del out, x
    torch.cuda.synchronize()
    growth = torch.cuda.memory_allocated() - before
    # A BF16 copy of this weight would be 32 MiB; the scale view is <= 0.5 MiB.
    assert growth < 2 * 2**20, growth
    assert layer._dsv41_attn_fp8_act_weight_bf16 is None
    assert layer.weight.dtype == torch.float8_e4m3fn


def test_fused_kernel_cuda_graph_capture():
    """Pre-warmed fused kernel and quantizer are capturable and replay exactly."""
    torch.manual_seed(5)
    layer, wb = _fake_fp8_layer(512, 5120, seed=13)
    policy = _policy(act_mode="fastllm")
    x1 = torch.randn(1, 5120, device="cuda", dtype=torch.bfloat16)
    x4 = torch.randn(4, 5120, device="cuda", dtype=torch.bfloat16)
    # Warm outside capture (what prepare_model_weights does before capture).
    for x in (x1, x4):
        fp8_native.apply_linear(layer, x, None, policy)
    eager1 = fp8_native.apply_linear(layer, x1, None, policy)
    eager4 = fp8_native.apply_linear(layer, x4, None, policy)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap1 = fp8_native.apply_linear(layer, x1, None, policy)
        cap4 = fp8_native.apply_linear(layer, x4, None, policy)
    graph.replay()
    assert torch.equal(eager1, cap1)
    assert torch.equal(eager4, cap4)
    x4_raw = torch.matmul(x4.float(), wb.float().T)
    assert (cap4.float() - x4_raw).norm() / x4_raw.norm() < 5e-3


def test_prepare_model_weights_warms_and_reports():
    layer, _ = _fake_fp8_layer(320, 640, seed=17)
    model = torch.nn.Module()
    model.add_module("lin", layer)

    # resolve_policy() is process-cached; emulate the env gate by overriding it.
    old = fp8_native._POLICY
    fp8_native._POLICY = _policy(act_mode="fastllm")
    fp8_native._POLICY_RESOLVED = True
    try:
        built = fp8_native.prepare_model_weights(model)
        assert built == 1
        assert layer._dsv41_fp8_native_warmed is True
        assert layer._dsv41_fp8_native_scale_f32 is not None
        assert fp8_native.prepare_model_weights(model) == 0
    finally:
        fp8_native._POLICY = old
        fp8_native._POLICY_RESOLVED = True


def _load_ckpt(root):
    from safetensors import safe_open

    sf = os.path.join(root, ".cache/real_v41_full")
    idx = json.load(open(os.path.join(sf, "model.safetensors.index.json")))["weight_map"]

    def load(name):
        with safe_open(os.path.join(sf, idx[name]), framework="pt") as f:
            return f.get_tensor(name).cuda()

    return load


def test_real_layer0_attention_dump_rel_l2():
    """Real layer-0 wq_a/wkv vs the fastllm prefill dump through the fused kernel."""
    root = os.environ.get("KT_PORT_ROOT", "/home/jhyt/Documents/sglang-kt-dev")
    dump = os.path.join(root, ".cache/moe_routing_audit/ft_prefill_gsm8k_2")
    if not os.path.isfile(os.path.join(dump, "fl_layer0_qr.bin")):
        pytest.skip("fastllm layer-0 dump not available")
    load = _load_ckpt(root)

    def fl(name, shape):
        a = np.fromfile(os.path.join(dump, name + ".bin"), dtype=np.float32)
        return torch.from_numpy(a).reshape(*shape).cuda()

    x = fl("fl_layer0_attn_in", (76, 5120)).to(torch.bfloat16)
    results = {}
    for mod, out_name, shape in (
        ("wq_a", "fl_layer0_qr", (76, 1280)),
        ("wkv", "fl_layer0_kv_proj", (76, 512)),
    ):
        w = load(f"layers.0.attn.{mod}.weight")
        s = load(f"layers.0.attn.{mod}.scale")
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)
        assert fp8_native.prepare_layer(layer)
        ft_out = fl(out_name, shape)
        out = fp8_native._fused_linear(
            layer, fp8_native._quantize_activation(x), None
        )
        rel = ((out.float() - ft_out.float()).norm() / ft_out.float().norm()).item() * 100.0
        results[mod] = rel
        assert rel < 0.25, (mod, rel)
    print("layer0 attention fused-kernel rel-L2 vs fastllm:", results)


def test_real_layer0_shared_expert_contract():
    """Real layer-0 shared expert through the fused kernel vs the FP8 contract."""
    root = os.environ.get("KT_PORT_ROOT", "/home/jhyt/Documents/sglang-kt-dev")
    sf = os.path.join(root, ".cache/real_v41_full")
    if not os.path.isfile(os.path.join(sf, "model.safetensors.index.json")):
        pytest.skip("real checkpoint not available")
    load = _load_ckpt(root)
    dump = os.path.join(root, ".cache/moe_routing_audit/ft_prefill_gsm8k_2")
    if os.path.isfile(os.path.join(dump, "fl_layer0_ffn_in.bin")):
        x = (
            np.fromfile(os.path.join(dump, "fl_layer0_ffn_in.bin"), dtype=np.float32)
            .reshape(76, 5120)
            .copy()
        )
        x = torch.from_numpy(x).cuda().to(torch.bfloat16)
    else:
        x = torch.randn(76, 5120, device="cuda", dtype=torch.bfloat16)

    from sglang.srt.layers.quantization.fp8 import dequant_block_fp8_ue8m0

    w1 = load("layers.0.ffn.shared_experts.w1.weight")
    s1 = load("layers.0.ffn.shared_experts.w1.scale")
    w3 = load("layers.0.ffn.shared_experts.w3.weight")
    s3 = load("layers.0.ffn.shared_experts.w3.scale")
    w2 = load("layers.0.ffn.shared_experts.w2.weight")
    s2 = load("layers.0.ffn.shared_experts.w2.scale")
    gate_up_w = torch.cat([w1, w3], dim=0)
    gate_up_s = torch.cat([s1, s3], dim=0)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(gate_up_w, requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(gate_up_s, requires_grad=False)
    assert fp8_native.prepare_layer(layer)
    xq = fp8_native._quantize_activation(x)
    got = fp8_native._fused_linear(layer, xq, None)
    ref_gu = torch.matmul(
        xq.float(), dequant_block_fp8_ue8m0(gate_up_w, gate_up_s, block=32).float().T
    )
    rel_gu = (got.float() - ref_gu).norm() / ref_gu.norm()
    assert rel_gu < 5e-3, rel_gu

    down = layer.__class__()
    down.weight = torch.nn.Parameter(w2, requires_grad=False)
    down.weight_scale_inv = torch.nn.Parameter(s2, requires_grad=False)
    assert fp8_native.prepare_layer(down)
    gate, up = got.chunk(2, dim=-1)
    act = torch.nn.functional.silu(gate) * up
    actq = fp8_native._quantize_activation(act)
    out = fp8_native._fused_linear(down, actq, None)
    ref = torch.matmul(
        actq.float(), dequant_block_fp8_ue8m0(w2, s2, block=32).float().T
    )
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 5e-3, rel
    assert not torch.isnan(out).any()
    print(f"layer0 shared expert fused-kernel contract: gate_up={rel_gu:.5f} down={rel:.5f}")


def test_fp8_method_keeps_fp8_and_uses_fused_kernel(monkeypatch):
    """End-to-end through Fp8LinearMethod: FP8 kept, no BF16 copy, fused output."""
    from types import SimpleNamespace

    from sglang.srt.layers.quantization.fp8 import (
        Fp8LinearMethod,
        dequant_block_fp8_ue8m0,
    )

    torch.manual_seed(21)
    n, k = 512, 5120
    w = (torch.randn(n, k, device="cuda") * 6).to(torch.float8_e4m3fn)
    e = torch.randint(124, 129, (n // 32, k // 32), device="cuda", dtype=torch.uint8)
    scale = (e.to(torch.int32) << 23).view(torch.float32)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
    layer.input_scale = None
    layer.orig_dtype = torch.bfloat16

    cfg = SimpleNamespace(
        weight_block_size=[32, 32],
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        use_mxfp8=False,
        convert_mxfp8_to_block_fp8=None,
        scale_fmt="ue8m0",
    )
    method = Fp8LinearMethod(cfg)
    method.dsv41_attn_fp8_act = _policy(act_mode="quantize")
    method.process_weights_after_loading(layer)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer._dsv41_attn_fp8_act_weight_bf16 is None

    x = torch.randn(76, k, device="cuda", dtype=torch.bfloat16)
    out = method.apply(layer, x)
    wb = dequant_block_fp8_ue8m0(w, scale, block=32)
    ref = torch.matmul(fp8_native._quantize_activation(x).float(), wb.float().T)
    assert (out.float() - ref).norm() / ref.norm() < 5e-3
    assert layer._dsv41_attn_fp8_act_weight_bf16 is None
    assert layer.weight.dtype == torch.float8_e4m3fn
