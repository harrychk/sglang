"""DSV4.1 non-expert FP8 native target path (SM86) -- env policy tests.

CPU-only: both gates are off by default, the new gate claims all non-expert
block-FP8 linear groups, the layer selector is honoured, the per-M activation
mode and kernel selectors are parsed/validated, and the legacy attention gate
keeps mapping onto the same policy object.
"""

from __future__ import annotations

import pytest
import torch

from sglang.srt.layers.quantization import dsv41_attn_fp8_act as fp8_native

pytestmark = pytest.mark.cpu


def _reset_envs(
    monkeypatch,
    gate=False,
    layers="all",
    modules="all",
    act_mode="bf16",
    kernel="fused",
    legacy_gate=False,
):
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE", "1" if gate else "0")
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_LAYERS", layers)
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_MODULES", modules)
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_ACT_MODE", act_mode)
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_KERNEL", kernel)
    monkeypatch.setenv("SGLANG_DSV41_ATTN_FP8_ACT", "1" if legacy_gate else "0")
    monkeypatch.setenv("SGLANG_DSV41_ATTN_FP8_ACT_LAYERS", "all")
    monkeypatch.setenv("SGLANG_DSV41_ATTN_FP8_ACT_MODULES", "q_a,wkv,wqkv_a")
    monkeypatch.setenv("SGLANG_DSV41_ATTN_FP8_ACT_WIDE", "0")
    monkeypatch.setenv("SGLANG_DSV41_ATTN_FP8_ACT_SMALL_M", "quantize")
    fp8_native.reset_policy_cache()


def test_policy_off_by_default(monkeypatch):
    _reset_envs(monkeypatch)
    for prefix in (
        "model.layers.0.self_attn.wqkv_a",
        "model.layers.0.self_attn.wq_b",
        "model.layers.0.mlp.shared_experts.gate_up_proj",
        "model.layers.1.engram.wkv",
        "model.layers.2.self_attn.indexer.wq_b",
    ):
        assert fp8_native.policy_for_prefix(prefix) is None, prefix


def test_policy_default_claims_all_non_expert_groups(monkeypatch):
    _reset_envs(monkeypatch, gate=True)
    policy = fp8_native.resolve_policy()
    assert policy is not None
    assert policy.kernel == "fused"
    assert policy.act_mode == "bf16"
    assert policy.groups == frozenset({"attn", "attn_wide", "mlp", "engram", "indexer"})
    for prefix in (
        "model.layers.0.self_attn.wqkv_a",
        "model.layers.0.self_attn.wq_a",
        "model.layers.0.self_attn.wkv",
        "model.layers.0.self_attn.wq_b",
        "model.layers.0.self_attn.wo_b",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.0.mlp.shared_experts.gate_up_proj",
        "model.layers.0.mlp.shared_experts.down_proj",
        "model.layers.1.engram.wkv",
        "model.layers.2.self_attn.indexer.wq_b",
        "model.stages.0.self_attn.wq_a",  # draft stage: LAYERS=all
    ):
        assert fp8_native.policy_for_prefix(prefix) is not None, prefix
    # Expert storage / routers / wo_a / non-linear modules are never claimed.
    for prefix in (
        "model.layers.0.mlp.experts.0.w1",
        "model.layers.0.mlp.gate",
        "model.layers.0.self_attn.wo_a",
        "model.layers.0.self_attn.wq_b.weight",  # suffix is wq_b
        "model.layers.0.mlp.shared_experts.w1",
    ):
        assert fp8_native.policy_for_prefix(prefix) is None, prefix


def test_policy_module_groups(monkeypatch):
    _reset_envs(monkeypatch, gate=True, modules="mlp,engram")
    assert fp8_native.policy_for_prefix("model.layers.3.mlp.gate_up_proj") is not None
    assert (
        fp8_native.policy_for_prefix("model.layers.3.mlp.shared_experts.down_proj")
        is not None
    )
    assert fp8_native.policy_for_prefix("model.layers.3.engram.wkv") is not None
    assert fp8_native.policy_for_prefix("model.layers.3.self_attn.wq_b") is None
    assert fp8_native.policy_for_prefix("model.layers.3.self_attn.wqkv_a") is None


def test_policy_layer_selector(monkeypatch):
    _reset_envs(monkeypatch, gate=True, layers="0,2-3")
    assert fp8_native.policy_for_prefix("model.layers.0.mlp.gate_up_proj") is not None
    assert fp8_native.policy_for_prefix("model.layers.3.engram.wkv") is not None
    assert fp8_native.policy_for_prefix("model.layers.1.engram.wkv") is None
    # Numeric selectors apply to target layers only, not draft stages.
    assert fp8_native.policy_for_prefix("model.stages.0.self_attn.wq_a") is None


def test_policy_act_modes(monkeypatch):
    _reset_envs(monkeypatch, gate=True)
    assert fp8_native.resolve_policy().small_m_bf16 is True
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_ACT_MODE", "fastllm")
    fp8_native.reset_policy_cache()
    assert fp8_native.resolve_policy().act_mode == "fastllm"
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_ACT_MODE", "quantize")
    fp8_native.reset_policy_cache()
    assert fp8_native.resolve_policy().small_m_bf16 is False
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_ACT_MODE", "bf16")
    fp8_native.reset_policy_cache()
    assert fp8_native.resolve_policy().small_m_bf16 is True
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_ACT_MODE", "bogus")
    fp8_native.reset_policy_cache()
    with pytest.raises(ValueError):
        fp8_native.resolve_policy()


def test_policy_default_act_mode(monkeypatch):
    _reset_envs(monkeypatch, gate=True)
    monkeypatch.delenv("SGLANG_DSV41_FP8_NATIVE_ACT_MODE", raising=False)
    fp8_native.reset_policy_cache()
    assert fp8_native.resolve_policy().act_mode == "bf16"


def test_policy_kernel_and_unknown_group(monkeypatch):
    _reset_envs(monkeypatch, gate=True, kernel="cache")
    assert fp8_native.resolve_policy().kernel == "cache"
    monkeypatch.setenv("SGLANG_DSV41_FP8_NATIVE_KERNEL", "bogus")
    fp8_native.reset_policy_cache()
    with pytest.raises(ValueError):
        fp8_native.resolve_policy()
    _reset_envs(monkeypatch, gate=True, modules="attn,bogus")
    with pytest.raises(ValueError):
        fp8_native.resolve_policy()


def test_legacy_attention_gate_maps_onto_policy(monkeypatch):
    _reset_envs(monkeypatch, legacy_gate=True)
    policy = fp8_native.resolve_policy()
    assert policy is not None
    assert policy.groups == frozenset({"attn"})
    # Legacy keeps the first-use cache kernel and the legacy all-M mode.
    assert policy.kernel == "cache"
    assert policy.small_m_bf16 is False
    monkeypatch.setenv("SGLANG_DSV41_ATTN_FP8_ACT_MODULES", "q_a,wkv,wqkv_a")
    monkeypatch.setenv("SGLANG_DSV41_ATTN_FP8_ACT_WIDE", "1")
    fp8_native.reset_policy_cache()
    assert fp8_native.resolve_policy().groups == frozenset({"attn", "attn_wide"})
    monkeypatch.setenv("SGLANG_DSV41_ATTN_FP8_ACT_SMALL_M", "bf16")
    fp8_native.reset_policy_cache()
    assert fp8_native.resolve_policy().small_m_bf16 is True


@pytest.mark.parametrize(
    "prefix, claimed",
    [
        ("model.layers.0.self_attn.wqkv_a", True),
        ("model.layers.0.mlp.shared_experts.gate_up_proj", True),
        ("model.layers.1.engram.wkv", True),
        ("model.layers.2.self_attn.indexer.wq_b", True),
        ("model.layers.0.mlp.experts.0.w1", False),
        ("model.layers.0.mlp.gate", False),
    ],
)
def test_get_quant_method_installs_policy(monkeypatch, prefix, claimed):
    _reset_envs(monkeypatch, gate=True)

    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.quantization.fp8 import Fp8Config

    cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[32, 32],
        scale_fmt="ue8m0",
    )
    with torch.device("meta"):
        linear = ReplicatedLinear(64, 64, bias=False, quant_config=cfg, prefix=prefix)
    if claimed:
        assert linear.quant_method.dsv41_attn_fp8_act is not None
    else:
        assert linear.quant_method.dsv41_attn_fp8_act is None


def test_other_block_sizes_stay_on_stock_path(monkeypatch):
    _reset_envs(monkeypatch, gate=True)

    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.quantization.fp8 import Fp8Config

    cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
        scale_fmt="ue8m0",
    )
    with torch.device("meta"):
        linear = ReplicatedLinear(
            64,
            64,
            bias=False,
            quant_config=cfg,
            prefix="model.layers.0.mlp.gate_up_proj",
        )
    assert linear.quant_method.dsv41_attn_fp8_act is None
