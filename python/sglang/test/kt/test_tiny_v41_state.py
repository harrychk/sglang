"""CPU checks for the tiny DeepSeek-V4.1 checkpoint (M7a).

The real checkpoint is 510 GB, so the end-to-end kt/SM86 test needs a
synthetic model that still follows the native V4.1 on-disk conventions.  These
tests pin three things without running a GPU kernel:

* the generator's key/shape/dtype inventory is exactly what it advertises;
* ``DeepseekV41Config`` parses the generated ``config.json`` and every
  non-default field the model reads is present;
* the *real* ``DeepseekV4ForCausalLM`` builds on the ``meta`` device with that
  config, and its parameter inventory reverse-maps onto every non-expert
  checkpoint key (so the real loader cannot silently miss weights).  The
  known extras (routed experts owned by kt-kernel, the DSpark ``mtp.*`` stage
  which the target loader skips, and the vision-only ``gate.bias_vl``) are
  listed explicitly.

No GPU is required: the meta model is built on ``meta`` tensors.  Without CUDA
we publish a CPU device context and stub the rotary module (only its parameters
would matter, and it has none).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from tests_tools import gen_tiny_v41_state as gen

pytestmark = pytest.mark.cpu

SHARD = "model-00001-of-00001.safetensors"


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("tiny_v41")
    tokenizer_dir = gen.DEFAULT_TOKENIZER_DIR
    gen.write_checkpoint(
        root,
        tokenizer_dir=tokenizer_dir if tokenizer_dir.is_dir() else None,
        verbose=False,
    )
    return root


def _shard_inventory(root: Path) -> dict:
    with safe_open(root / SHARD, framework="pt") as f:
        return {k: (tuple(t.shape), t.dtype) for k, t in ((k, f.get_tensor(k)) for k in f.keys())}


def _shard_total_size(root: Path) -> int:
    with safe_open(root / SHARD, framework="pt") as f:
        return sum(f.get_tensor(k).numel() * f.get_tensor(k).element_size() for k in f.keys())


def _expert_logical_shape(suffix: str, d: dict) -> tuple[int, int]:
    return {
        "w1": (d["inter"], d["hidden"]),
        "w3": (d["inter"], d["hidden"]),
        "w2": (d["hidden"], d["inter"]),
    }[suffix]


def _require_real_tokenizer() -> None:
    tokenizer_json = gen.DEFAULT_TOKENIZER_DIR / "tokenizer.json"
    if not tokenizer_json.is_file():
        pytest.skip(
            f"missing real tokenizer at {tokenizer_json}; "
            "set KT_V41_MODEL_DIR to a model directory"
        )


# --------------------------------------------------------------------------- #
# Checkpoint layout
# --------------------------------------------------------------------------- #
def test_generator_writes_expected_inventory(tiny_dir: Path) -> None:
    expected = gen.expected_inventory()
    actual = _shard_inventory(tiny_dir)
    assert actual == expected, (
        f"missing={sorted(set(expected) - set(actual))} "
        f"extra={sorted(set(actual) - set(expected))} "
        f"changed={sorted(k for k in set(actual) & set(expected) if actual[k] != expected[k])}"
    )
    # The target-model keys are 64; the rest are kt-owned experts / DSpark.
    assert len(actual) == 222

    index = json.loads((tiny_dir / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(actual)
    assert set(index["weight_map"].values()) == {SHARD}
    assert index["metadata"]["total_size"] == _shard_total_size(tiny_dir)
    assert len(list(tiny_dir.glob("*.safetensors"))) == 1


def test_config_parses_with_minimum_viable_values(tiny_dir: Path) -> None:
    from sglang.srt.configs.deepseek_v41 import DeepseekV41Config

    cfg = DeepseekV41Config.from_pretrained(tiny_dir)
    # Geometry from the task.
    assert cfg.hidden_size == 256
    assert cfg.num_hidden_layers == 2
    assert cfg.moe_intermediate_size == 128
    assert cfg.num_attention_heads == 2 and cfg.head_dim == 512
    assert cfg.q_lora_rank == 64 and cfg.o_lora_rank == 64
    assert cfg.n_routed_experts == 8 and cfg.num_experts_per_tok == 2
    assert cfg.n_shared_experts == 1
    assert cfg.index_n_heads == 2 and cfg.index_head_dim == 128
    assert cfg.vocab_size == 128

    # Dense attention only: no compressor / indexer / candidate paths exist.
    assert cfg.compress_ratios == [0, 0]
    assert cfg.kv_source_layer_ids == []
    assert cfg.index_source_layer_ids == []
    assert cfg.candidate_source_layer_id == -1
    assert cfg.candidate_topk_blocks == 0 and cfg.candidate_block_size == 0

    # Engram on layer 1.  The table size must equal the sum of 8 consecutive
    # primes above engram_vocab_size - 1 (EngramLayout.column_bounds); 1012 is
    # the reachable size closest to the requested 1024.
    assert cfg.engram_layer_ids == [1]
    assert cfg.engram_num_embeddings == [1012]
    assert cfg.engram_n_heads == 8 and cfg.engram_head_dim == 256
    assert cfg.engram_max_ngram_size == 2
    assert cfg.engram_vocab_size == 104
    assert cfg.engram_compressed_vocab_size == 99092

    # One DSpark stage, 4 experts top-2.
    assert cfg.num_nextn_predict_layers == 1
    assert cfg.dspark_n_routed_experts == 4
    assert cfg.dspark_num_experts_per_tok == 2

    # Fields the real config.json leaves to DeepseekV3Config defaults that the
    # tiny model reads directly; all are explicit here.
    assert cfg.hc_mult == 4
    assert cfg.hc_sinkhorn_iters == 20
    assert cfg.hc_eps == pytest.approx(1e-6)
    assert cfg.first_k_dense_replace == 0
    assert cfg.moe_layer_freq == 1
    assert cfg.n_group == 8 and cfg.topk_group == 8

    assert cfg.quantization_config == {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }


def test_model_config_autodetects_fp4_experts(tiny_dir: Path) -> None:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs

    mc = ModelConfig.from_server_args(
        ServerArgs(
            model_path=str(tiny_dir),
            tokenizer_path=str(tiny_dir),
            device="cpu",
            enable_decoder_swa_bounded_replay=False,
        )
    )
    # try_detect_fp4_experts() reads the first routed-expert weight from the
    # shard; U8 nibbles are the real checkpoint's MXFP4 layout.
    assert mc.is_fp4_experts is True
    assert mc.vocab_size == 128


def test_tokenizer_files_are_usable(tiny_dir: Path) -> None:
    _require_real_tokenizer()
    tokenizer_json = tiny_dir / "tokenizer.json"
    tokenizer_config = tiny_dir / "tokenizer_config.json"
    assert tokenizer_json.is_file() and tokenizer_json.stat().st_size > 0
    assert tokenizer_config.is_file()
    cfg = json.loads(tokenizer_config.read_text())
    assert cfg["tokenizer_class"] == "PreTrainedTokenizerFast"
    src = gen.DEFAULT_TOKENIZER_DIR / "tokenizer.json"
    if src.is_file():
        assert tokenizer_json.read_bytes() == src.read_bytes()


# --------------------------------------------------------------------------- #
# Quantized tensors
# --------------------------------------------------------------------------- #
def test_experts_decode_to_logical_shapes(tiny_dir: Path) -> None:
    from tests_tools.tiny_model import dequant_mxfp4

    d = gen.dims()
    expected = gen.build_tensors()
    checked = 0
    with safe_open(tiny_dir / SHARD, framework="pt") as f:
        for layer in range(d["layers"]):
            for e in range(d["experts"]):
                for suffix in ("w1", "w3", "w2"):
                    base = f"layers.{layer}.ffn.experts.{e}.{suffix}"
                    packed = f.get_tensor(base + ".weight")
                    scale = f.get_tensor(base + ".scale")
                    assert packed.dtype == torch.uint8
                    assert scale.dtype == torch.float8_e8m0fnu
                    logical = _expert_logical_shape(suffix, d)
                    assert tuple(packed.shape) == (logical[0], logical[1] // 2)
                    assert tuple(scale.shape) == (logical[0], logical[1] // 32)
                    w = dequant_mxfp4(packed, scale)
                    assert tuple(w.shape) == logical
                    assert torch.isfinite(w).all()
                    ref = dequant_mxfp4(
                        expected[base + ".weight"], expected[base + ".scale"]
                    )
                    torch.testing.assert_close(w, ref, rtol=0, atol=1e-6)
                    checked += 1
    assert checked == d["layers"] * d["experts"] * 3


def test_engram_table_uses_row_wise_scales(tiny_dir: Path) -> None:
    d = gen.dims()
    with safe_open(tiny_dir / SHARD, framework="pt") as f:
        w = f.get_tensor(f"layers.{d['engram_layer']}.engram.embed.weight")
        s = f.get_tensor(f"layers.{d['engram_layer']}.engram.embed.scale")
    assert w.dtype == torch.float8_e4m3fn
    assert s.dtype == torch.float8_e8m0fnu
    assert tuple(w.shape) == (d["engram_rows"], d["engram_head_dim"])
    # One ue8m0 scale per 32-value row group (per row, not a 32x32 block grid).
    assert tuple(s.shape) == (d["engram_rows"], d["engram_head_dim"] // 32)
    from tests_tools.tiny_model import e8m0_to_float

    ref = gen._quantize_engram_rows(
        gen._rand(
            f"layers.{d['engram_layer']}.engram.embed.weight",
            (d["engram_rows"], d["engram_head_dim"]),
            0,
            0.05,
        )
    )
    torch.testing.assert_close(w, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(
        e8m0_to_float(s), e8m0_to_float(ref[1]), rtol=0, atol=0
    )


# --------------------------------------------------------------------------- #
# Real model inventory (meta device)
# --------------------------------------------------------------------------- #
def _map_model_param(name: str, shape: tuple[int, ...], d: dict) -> dict | str:
    """Model parameter -> {native checkpoint key: shape}, or a skip label.

    The native checkpoint is unfused: ``wq_a`` + ``wkv`` are fused into
    ``wqkv_a``; shared ``w1`` + ``w3`` are fused into ``gate_up_proj``; block
    FP8 scales are ``.scale`` on disk and ``.weight_scale_inv`` in memory;
    ``wo_a`` is FP8 on disk and stream-dequantized to BF16 on SM86.
    """
    if name == "lm_head.weight":
        return {"head.weight": shape}
    if name == "model.embed_tokens.weight":
        return {"embed.weight": shape}
    if name == "model.norm.weight":
        return {"norm.weight": shape}
    if name.startswith("model.engram_hasher."):  # buffers only, defensive
        return "engram-hasher"
    if not name.startswith("model.layers."):
        raise AssertionError(f"unmapped top-level parameter {name}")

    parts = name.split(".")
    layer, rest = int(parts[2]), ".".join(parts[3:])
    p = f"layers.{layer}"
    if rest.startswith("mlp.experts."):
        # The kt path with --kt-num-gpu-experts=0 allocates no routed-expert
        # parameter at all; the checkpoint stores them for kt-kernel.
        return "routed-experts-kt-owned"
    if rest.endswith(("attn_mqa.k_scale", "attn_mqa.v_scale")):
        # Runtime fp8-KV scalars, skipped by load_weights' unloaded check.
        return "kv-scale-runtime"

    ql = d["q_lora"]
    inter = d["inter"]
    if rest == "self_attn.wqkv_a.weight":
        return {
            f"{p}.attn.wq_a.weight": (ql, *shape[1:]),
            f"{p}.attn.wkv.weight": (shape[0] - ql, *shape[1:]),
        }
    if rest == "self_attn.wqkv_a.weight_scale_inv":
        q = ql // 32
        return {
            f"{p}.attn.wq_a.scale": (q, *shape[1:]),
            f"{p}.attn.wkv.scale": (shape[0] - q, *shape[1:]),
        }
    if rest == "mlp.shared_experts.gate_up_proj.weight":
        return {
            f"{p}.ffn.shared_experts.w1.weight": (inter, *shape[1:]),
            f"{p}.ffn.shared_experts.w3.weight": (shape[0] - inter, *shape[1:]),
        }
    if rest == "mlp.shared_experts.gate_up_proj.weight_scale_inv":
        h = inter // 32
        return {
            f"{p}.ffn.shared_experts.w1.scale": (h, *shape[1:]),
            f"{p}.ffn.shared_experts.w3.scale": (shape[0] - h, *shape[1:]),
        }
    if rest == "self_attn.wo_a.weight":
        # wo_a_fp8 is off on SM86; the loader dequantizes the fp8 checkpoint
        # tensor, so only the weight survives as a parameter.
        return {
            f"{p}.attn.wo_a.weight": shape,
            f"{p}.attn.wo_a.scale": (shape[0] // 32, shape[1] // 32),
        }
    if rest == "self_attn.wo_a.weight_scale_inv":
        return {f"{p}.attn.wo_a.scale": shape}

    native = rest
    native = native.replace("input_layernorm.", "attn_norm.")
    native = native.replace("post_attention_layernorm.", "ffn_norm.")
    native = native.replace("self_attn.", "attn.")
    native = native.replace("mlp.gate.e_score_correction_bias", "ffn.gate.bias")
    native = native.replace("mlp.gate.", "ffn.gate.")
    native = native.replace("mlp.shared_experts.down_proj", "ffn.shared_experts.w2")
    if native.endswith("weight_scale_inv"):
        native = native[: -len("weight_scale_inv")] + "scale"
    return {f"{p}.{native}": shape}


@pytest.fixture(scope="session")
def meta_native_inventory(tiny_dir: Path) -> dict:
    """Build the real model on ``meta`` and return its native-key inventory."""
    from types import SimpleNamespace

    _require_real_tokenizer()

    from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.runtime_context import get_parallel, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish

    torch_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    cuda = torch.cuda.is_available()
    try:
        cfg = DeepseekV41Config.from_pretrained(tiny_dir)
        # The loader normally stamps these from ModelConfig.is_fp4_experts.
        qc = Fp8Config.from_config(cfg.quantization_config)
        qc.is_fp4_experts = True
        qc.is_dsv4_fp4_experts = True
        server_args = ServerArgs(
            model_path=str(tiny_dir),
            tokenizer_path=str(tiny_dir),
            device="cuda" if cuda else "cpu",
            enable_decoder_swa_bounded_replay=False,
        )
        reset_context()
        publish(server_args, role="test")
        parallel = get_parallel()
        group = SimpleNamespace(
            rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True
        )
        parallel.override_permanently(
            pp_group=group,
            moe_ep_group=group,
            moe_tp_group=group,
            attn_cp_group=group,
            shared_experts_tp_group=group,
            dcp_group=group,
            moe_dp_group=group,
            world_group=group,
        )

        import sglang.srt.models.deepseek_v4 as dv4

        if not cuda:
            # Dense (compress_ratio=0) layers have no rope_scaling on the CPU
            # rope path; the rotary module contributes no parameters.
            dv4.get_rope_wrapper = lambda **kwargs: torch.nn.Identity()
        with torch.device("meta"):
            model = dv4.DeepseekV4ForCausalLM(cfg, quant_config=qc)

        d = gen.dims()
        mapped: dict[str, tuple] = {}
        skipped: dict[str, str] = {}
        for name, param in model.named_parameters():
            res = _map_model_param(name, tuple(param.shape), d)
            if isinstance(res, str):
                skipped[name] = res
            else:
                for key, native_shape in res.items():
                    assert key not in mapped, f"duplicate native key {key}"
                    mapped[key] = native_shape
        assert len(skipped) == 12, skipped
        assert sum(v == "kv-scale-runtime" for v in skipped.values()) == 4
        assert sum(v == "routed-experts-kt-owned" for v in skipped.values()) == 8
        return mapped
    finally:
        reset_context()
        torch.set_default_dtype(torch_dtype)


def test_meta_model_inventory_matches_checkpoint(
    tiny_dir: Path, meta_native_inventory: dict
) -> None:
    actual = _shard_inventory(tiny_dir)
    actual_shapes = {k: v[0] for k, v in actual.items()}
    mapped = meta_native_inventory

    # 1. Every non-expert/non-DSpark checkpoint key is a real model parameter.
    missing = set(actual) - set(mapped)
    expected_extra = {
        k
        for k in gen.expected_inventory()
        # kt-kernel owns the routed experts (0 GPU experts); the target model
        # allocates nothing for them.
        if ".ffn.experts." in k
        # DSpark draft stage: load_weights() drops every ``mtp.*`` key.
        or k.startswith("mtp.")
        # Vision-only router bias; is_dvs41 + vision_n_layers == 0 skips it.
        or k.endswith(".ffn.gate.bias_vl")
    }
    assert missing == expected_extra, (
        f"unexpected checkpoint-only keys={sorted(missing - expected_extra)} "
        f"expected-only keys={sorted(expected_extra - missing)}"
    )
    assert len(expected_extra) == 155

    # 2. Every model parameter has a checkpoint tensor of the same shape.
    extra = set(mapped) - set(actual)
    assert extra == set(), f"model params without checkpoint tensors: {sorted(extra)}"
    mismatched = {
        k: (mapped[k], actual_shapes[k])
        for k in set(mapped) & set(actual_shapes)
        if tuple(mapped[k]) != tuple(actual_shapes[k])
    }
    assert mismatched == {}
    assert len(mapped) == 67
    assert set(actual) == set(mapped) | expected_extra
