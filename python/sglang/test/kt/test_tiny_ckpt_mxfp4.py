"""M0: the tiny V4.1 checkpoint and the MXFP4/block-fp8 reference math.

These tests never load a real model. They pin the on-disk conventions the rest
of the port relies on:

* E2M1 nibble packing + ue8m0 group-32 scales (routed experts),
* 32x32 block E4M3 + ue8m0 scales (non-expert linears, engram rows),
* the V4.1 MoE arithmetic (top-k, renormalize, routed scaling, swiglu clamp),
* the native checkpoint key names, including ``mtp.{stage}.*`` for DSpark.
"""

from __future__ import annotations

import json

import pytest
import torch

from tests_tools.tiny_model import (
    E2M1_VALUES,
    dequant_block_fp8,
    dequant_mxfp4,
    e8m0_to_float,
    load_expert,
    pack_mxfp4,
    quantize_block_fp8,
    ref_moe,
    ref_swiglu_clamp,
    unpack_e2m1,
    write_tiny_checkpoint,
)

pytestmark = pytest.mark.cpu


def test_e2m1_codebook_and_roundtrip() -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 256) * 0.2
    packed, scale = pack_mxfp4(w)
    assert packed.dtype == torch.uint8
    assert packed.shape == (8, 128)
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (8, 8)

    back = dequant_mxfp4(packed, scale)
    assert back.shape == w.shape
    # Every element is within one E2M1 magnitude step of its group scale.
    group_scale = e8m0_to_float(scale).repeat_interleave(32, dim=-1)
    assert (back - w).abs().max() <= group_scale.max() * 1.01

    # The code book itself round-trips exactly.
    codes = torch.arange(16, dtype=torch.uint8).reshape(1, 16)
    packed_codes = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    assert torch.equal(unpack_e2m1(packed_codes), codes)
    lut = E2M1_VALUES
    vals = torch.where(
        (codes & 0x08).bool(), -lut[(codes & 0x07).long()], lut[(codes & 0x07).long()]
    )
    assert torch.allclose(vals[0, :8], torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]))
    assert torch.allclose(vals[0, 8:], -torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]))


def test_e8m0_scale_values() -> None:
    raw = torch.tensor([0, 127, 128], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    vals = e8m0_to_float(raw)
    assert torch.allclose(vals, torch.tensor([2.0**-127, 1.0, 2.0]))


def test_block_fp8_roundtrip() -> None:
    torch.manual_seed(1)
    w = torch.randn(64, 256) * 0.3
    q, scale = quantize_block_fp8(w)
    assert q.dtype == torch.float8_e4m3fn
    assert q.shape == w.shape
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (2, 8)
    back = dequant_block_fp8(q, scale)
    rel = (back - w).abs().max() / w.abs().max()
    assert rel < 0.05, f"block fp8 roundtrip rel error {rel:.3f}"


def test_ref_moe_matches_manual() -> None:
    torch.manual_seed(2)
    hidden, inter, experts = 16, 8, 4
    x = torch.randn(3, hidden)
    w1 = torch.randn(experts, inter, hidden) * 0.1
    w3 = torch.randn(experts, inter, hidden) * 0.1
    w2 = torch.randn(experts, hidden, inter) * 0.1
    ids = torch.tensor([[0, 2], [1, 3], [0, 1]])
    weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]])

    got = ref_moe(x, w1, w3, w2, ids, weights, swiglu_limit=10.0, routed_scaling_factor=1.5)

    manual = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for slot in range(2):
            e = int(ids[t, slot])
            h = ref_swiglu_clamp(w1[e] @ x[t], w3[e] @ x[t], 10.0)
            manual[t] += weights[t, slot] * (w2[e] @ h)
    manual *= 1.5
    assert torch.allclose(got, manual, atol=1e-5)


def test_swiglu_clamp_is_applied() -> None:
    gate = torch.tensor([-100.0, 0.0, 100.0])
    up = torch.tensor([-100.0, 0.0, 100.0])
    out = ref_swiglu_clamp(gate, up, 10.0)
    # gate is clamped at +10 only; up is clamped to [-10, 10].
    assert torch.isfinite(out).all()
    assert out[0].item() == pytest.approx(torch.nn.functional.silu(torch.tensor(-100.0)) * -10.0)
    assert out[2].item() == pytest.approx(torch.nn.functional.silu(torch.tensor(10.0)) * 10.0)


def test_write_tiny_checkpoint_layout(tiny_ckpt) -> None:
    from safetensors import safe_open

    root, cfg = tiny_ckpt
    assert (root / "config.json").is_file()
    assert (root / "model.safetensors.index.json").is_file()

    raw = json.loads((root / "config.json").read_text())
    assert raw["model_type"] == "deepseek_v41"
    assert raw["quantization_config"]["weight_block_size"] == [32, 32]
    text = raw["text_config"]
    assert text["n_routed_experts"] == cfg.experts
    assert text["engram_num_embeddings"] == [cfg.engram_rows]
    assert text["num_nextn_predict_layers"] == cfg.dspark_stages

    index = json.loads((root / "model.safetensors.index.json").read_text())
    keys = set(index["weight_map"])
    assert f"layers.0.ffn.experts.0.w1.weight" in keys
    assert f"layers.0.ffn.experts.0.w1.scale" in keys
    assert f"layers.{cfg.engram_layer}.engram.embed.weight" in keys
    assert "mtp.0.ffn.experts.0.w2.weight" in keys

    shard = next(root.glob("*.safetensors"))
    with safe_open(shard, framework="pt") as f:
        dtypes = {k: f.get_slice(k).get_dtype() for k in (
            "layers.0.ffn.experts.0.w1.weight",
            "layers.0.ffn.experts.0.w1.scale",
            "layers.0.attn.wq_a.weight",
            "layers.0.attn.wq_a.scale",
            "layers.1.engram.embed.weight",
        )}
    assert dtypes["layers.0.ffn.experts.0.w1.weight"] == "U8"
    assert dtypes["layers.0.ffn.experts.0.w1.scale"] == "F8_E8M0"
    assert dtypes["layers.0.attn.wq_a.weight"] == "F8_E4M3"
    assert dtypes["layers.0.attn.wq_a.scale"] == "F8_E8M0"


def test_load_expert_dequant_shapes(tiny_ckpt) -> None:
    root, cfg = tiny_ckpt
    w1, w3, w2 = load_expert(root, "layers.0.ffn.experts", 0)
    assert w1.shape == (cfg.inter, cfg.hidden)
    assert w3.shape == (cfg.inter, cfg.hidden)
    assert w2.shape == (cfg.hidden, cfg.inter)
    for w in (w1, w3, w2):
        assert torch.isfinite(w).all()


def test_dspark_expert_namespace(tiny_ckpt) -> None:
    root, cfg = tiny_ckpt
    w1, w3, w2 = load_expert(root, "mtp.0.ffn.experts", 0)
    assert w1.shape == (cfg.inter, cfg.hidden)
    assert w2.shape == (cfg.hidden, cfg.inter)


def test_v41_config_parses_from_tiny_json(tiny_ckpt) -> None:
    root, _ = tiny_ckpt
    raw = json.loads((root / "config.json").read_text())
    from sglang.srt.configs.deepseek_v41 import DeepseekV41Config

    cfg = DeepseekV41Config(**raw["text_config"])
    assert cfg.model_type == "deepseek_v41"
    assert cfg.hidden_size == 256
    assert cfg.engram_layer_ids == [1]
