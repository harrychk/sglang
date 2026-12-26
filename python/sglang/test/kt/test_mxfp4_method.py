"""M1b: ``DeepSeekMxfp4MoEMethod`` -- weight layout, dispatch and kt no-op path.

The method replaces ``Fp8MoEMethod`` for DeepSeek-V4.1 MXFP4 routed experts when
the ktransformers CPU-expert offload owns the MoE layers. Everything pinned here
runs on CPU with no checkpoint and no GPU:

* the packed E2M1 nibble tensors (int8 halves, one E8M0-staged FP32 scale per
  32 values) and their loader attributes;
* ``num_experts=0`` -- the all-CPU kt run -- allocates nothing and is a no-op
  for both ``process_weights_after_loading`` and ``apply``;
* the capability dispatch: SM86 + GPU experts raises the fork's missing-runner
  error, SM100 picks TRT-LLM, SM89/SM120 pick Marlin and the
  ``SGLANG_V4_USE_TRITON_KERNELS`` override wins over both;
* the selection predicate behind ``Fp8Config.get_quant_method``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.quantization import mxfp4_deepseek
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.mxfp4_deepseek import (
    MARLIN,
    TRITON_KERNELS,
    TRTLLM,
    DeepSeekMxfp4MoEMethod,
    maybe_wrap_deepseek_mxfp4,
    select_mxfp4_backend,
    should_own_dsv41_fp4_experts,
)

pytestmark = pytest.mark.cpu

HIDDEN = 5120
INTERMEDIATE = 1152  # TP8 width of the 9216-wide V4.1 expert
PREFIX = "model.layers.6.mlp.experts"


class FakeFusedMoE(torch.nn.Module):
    """The FusedMoE attributes the quant method reads (no real MoE is built)."""

    def __init__(self, num_experts: int = 0):
        super().__init__()
        self.num_experts = num_experts
        self.num_local_experts = num_experts
        self.hidden_size = HIDDEN
        self.intermediate_size_per_partition = INTERMEDIATE
        self.moe_tp_size = 8
        self.top_k = 8
        self.layer_id = 6


def _create(layer: FakeFusedMoE, num_experts: int, weight_loader=None):
    method = DeepSeekMxfp4MoEMethod(fp8_method=None, prefix=PREFIX)
    method.create_weights(
        layer,
        num_experts=num_experts,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTERMEDIATE,
        params_dtype=torch.bfloat16,
        weight_loader=weight_loader,
    )
    return method


# ---------------------------------------------------------------------------
# create_weights
# ---------------------------------------------------------------------------


def test_create_weights_packed_nibbles_and_scales() -> None:
    layer = FakeFusedMoE(num_experts=4)
    loader = lambda *args, **kwargs: None  # noqa: E731
    _create(layer, num_experts=4, weight_loader=loader)

    assert isinstance(layer.w13_weight, torch.nn.Parameter)
    assert layer.w13_weight.requires_grad is False
    assert layer.w13_weight.dtype == torch.int8
    assert tuple(layer.w13_weight.shape) == (4, 2 * INTERMEDIATE, HIDDEN // 2)

    assert layer.w2_weight.dtype == torch.int8
    assert tuple(layer.w2_weight.shape) == (4, HIDDEN, INTERMEDIATE // 2)

    # One scale per 32 FP4 values, staged as FP32 for the post-load narrowing.
    assert layer.w13_weight_scale_inv.dtype == torch.float32
    assert tuple(layer.w13_weight_scale_inv.shape) == (
        4,
        2 * INTERMEDIATE,
        HIDDEN // 32,
    )
    assert tuple(layer.w2_weight_scale_inv.shape) == (4, HIDDEN, INTERMEDIATE // 32)
    assert layer.w13_weight_scale_inv.format_ue8m0 is False
    assert layer.w2_weight_scale_inv.format_ue8m0 is False

    # The FP4 weight loader is attached to the packed weights, and the scales
    # are declared as block scales so the loader takes the scale path.
    assert layer.w13_weight.weight_loader is loader
    assert layer.w2_weight.weight_loader is loader
    assert layer.w13_weight_scale_inv.quant_method == "block"
    assert layer.w2_weight_scale_inv.quant_method == "block"
    assert layer.w13_weight_scale_inv.weight_loader is loader

    assert layer._dsv4_mxfp4_num_gpu_experts == 4
    assert getattr(layer, "_dsv4_mxfp4_no_gpu_experts", False) is False


def test_create_weights_zero_experts_allocates_nothing() -> None:
    layer = FakeFusedMoE(num_experts=0)
    _create(layer, num_experts=0)

    # No degenerate [0, ...] parameter: every loader would index it by expert id.
    assert dict(layer.named_parameters()) == {}
    assert dict(layer.named_buffers()) == {}
    for name in (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
    ):
        assert not hasattr(layer, name), name
    assert layer._dsv4_mxfp4_no_gpu_experts is True
    assert layer._dsv4_mxfp4_num_gpu_experts == 0


def test_create_weights_rejects_unaligned_sizes() -> None:
    layer = FakeFusedMoE()
    method = DeepSeekMxfp4MoEMethod(fp8_method=None, prefix=PREFIX)
    with pytest.raises(ValueError, match="divisible by 32"):
        method.create_weights(
            layer,
            num_experts=2,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE + 8,
            params_dtype=torch.bfloat16,
        )


def test_create_weights_rejects_unresolved_expert_count() -> None:
    """The kt wrapper must resolve --kt-num-gpu-experts before building."""
    layer = FakeFusedMoE()
    method = DeepSeekMxfp4MoEMethod(fp8_method=None, prefix=PREFIX)
    with pytest.raises(ValueError, match="kt-num-gpu-experts"):
        method.create_weights(
            layer,
            num_experts=None,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
        )


# ---------------------------------------------------------------------------
# process_weights_after_loading
# ---------------------------------------------------------------------------


def test_process_weights_noop_with_zero_gpu_experts_on_sm86(monkeypatch) -> None:
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))
    layer = FakeFusedMoE(num_experts=0)
    method = _create(layer, num_experts=0)
    method.num_gpu_experts = 0

    # Must not raise, must not touch a kernel or allocate a parameter.
    method.process_weights_after_loading(layer)

    assert layer._dsv4_mxfp4_backend == "cpu_only"
    assert dict(layer.named_parameters()) == {}


def test_process_weights_gpu_experts_on_sm86_uses_triton(monkeypatch) -> None:
    """Static hybrid: SM86 + N>0 must prepare the portable triton runner.

    This used to raise (N>0 had no SM86 kernel unless the layerwise prefill
    threshold was set); ``--kt-num-gpu-experts N`` is now an equivalent opt-in.
    """
    monkeypatch.delenv("SGLANG_V4_USE_TRITON_KERNELS", raising=False)
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))
    monkeypatch.setattr(mxfp4_deepseek, "_kt_gpu_prefill_threshold", lambda: 0)
    monkeypatch.setattr(mxfp4_deepseek, "_triton_kernels_available", lambda: True)
    prepared = {}
    monkeypatch.setattr(
        mxfp4_deepseek.DeepSeekMxfp4MoEMethod,
        "_prepare_triton_kernels_weights",
        lambda self, layer: prepared.setdefault("layer", layer),
    )
    layer = FakeFusedMoE(num_experts=4)
    method = _create(layer, num_experts=4)
    method.num_gpu_experts = 4

    method.process_weights_after_loading(layer)

    assert prepared.get("layer") is layer
    assert method._backend == TRITON_KERNELS
    assert layer._dsv4_mxfp4_backend == TRITON_KERNELS


def test_process_weights_triton_kernels_forced_uses_inline_path(monkeypatch) -> None:
    """SGLANG_V4_USE_TRITON_KERNELS=1 selects the ported inline runner."""
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (10, 0))
    monkeypatch.setenv("SGLANG_V4_USE_TRITON_KERNELS", "1")
    monkeypatch.setattr(
        mxfp4_deepseek.DeepSeekMxfp4MoEMethod,
        "_prepare_triton_kernels_weights",
        lambda self, layer: setattr(self, "_tk_prepared", True),
    )
    layer = FakeFusedMoE(num_experts=4)
    method = _create(layer, num_experts=4)
    method.num_gpu_experts = 4

    method.process_weights_after_loading(layer)

    assert getattr(method, "_tk_prepared", False) is True
    assert method._backend == TRITON_KERNELS
    assert method._delegate is None


def test_process_weights_sm86_threshold_selects_triton_kernels(monkeypatch) -> None:
    monkeypatch.delenv("SGLANG_V4_USE_TRITON_KERNELS", raising=False)
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))
    monkeypatch.setattr(mxfp4_deepseek, "_kt_gpu_prefill_threshold", lambda: 1024)
    monkeypatch.setattr(
        mxfp4_deepseek.DeepSeekMxfp4MoEMethod,
        "_prepare_triton_kernels_weights",
        lambda self, layer: setattr(self, "_tk_prepared", True),
    )
    layer = FakeFusedMoE(num_experts=4)
    method = _create(layer, num_experts=4)
    method.num_gpu_experts = 4

    method.process_weights_after_loading(layer)

    assert getattr(method, "_tk_prepared", False) is True
    assert layer._dsv4_mxfp4_backend == TRITON_KERNELS


def test_process_weights_raises_for_sm89_marlin(monkeypatch) -> None:
    """SM89 is in the fork's Marlin table but 0.5.23's Marlin wants SM90/SM120."""
    monkeypatch.delenv("SGLANG_V4_USE_TRITON_KERNELS", raising=False)
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 9))
    layer = FakeFusedMoE(num_experts=4)
    method = _create(layer, num_experts=4)
    method.num_gpu_experts = 4

    with pytest.raises(NotImplementedError, match="v4_marlin_moe"):
        method.process_weights_after_loading(layer)


# ---------------------------------------------------------------------------
# runner contract (what FusedMoE reads off the quant method)
# ---------------------------------------------------------------------------


def test_create_moe_runner_with_zero_experts_is_inert(monkeypatch) -> None:
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig

    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))
    layer = FakeFusedMoE(num_experts=0)
    method = _create(layer, num_experts=0)

    # The kt wrapper overrides num_local_experts with its GPU-expert count.
    method.create_moe_runner(layer, MoeRunnerConfig(num_local_experts=0))

    assert method.runner is None
    assert method.get_moe_runner_backend(layer) is None
    assert method.get_moe_routing_method_type(layer, None) is None
    assert method._local_gpu_experts(layer) == 0


def test_local_gpu_experts_prefers_the_kt_override() -> None:
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig

    layer = FakeFusedMoE(num_experts=256)
    method = DeepSeekMxfp4MoEMethod(fp8_method=None, prefix=PREFIX)
    assert method._local_gpu_experts(layer) == 256  # unwrapped: the whole layer

    method.moe_runner_config = MoeRunnerConfig(num_local_experts=8)
    assert method._local_gpu_experts(layer) == 8

    method.num_gpu_experts = 0  # KTEPWrapperMethod stamps the real count
    assert method._local_gpu_experts(layer) == 0


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------


def test_apply_with_zero_gpu_experts_returns_zeros(monkeypatch) -> None:
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))

    def _no_kernel(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("no GPU kernel may be built for a 0-expert layer")

    monkeypatch.setattr(
        DeepSeekMxfp4MoEMethod, "_build_delegate", staticmethod(_no_kernel)
    )

    layer = FakeFusedMoE(num_experts=0)
    method = _create(layer, num_experts=0)
    method.num_gpu_experts = 0

    hidden_states = torch.randn(3, HIDDEN, dtype=torch.bfloat16)
    dispatch_output = SimpleNamespace(
        hidden_states=hidden_states,
        topk_output=SimpleNamespace(topk_ids=None, topk_weights=None),
    )
    combined = method.apply(layer, dispatch_output)

    assert combined.hidden_states.shape == hidden_states.shape
    assert combined.hidden_states.dtype == hidden_states.dtype
    assert combined.hidden_states.device == hidden_states.device
    assert torch.count_nonzero(combined.hidden_states) == 0


# ---------------------------------------------------------------------------
# capability dispatch (the GPU paths cannot run here, their selection can)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "capability, expected",
    [
        ((10, 0), TRTLLM),
        ((12, 0), MARLIN),
        ((8, 9), MARLIN),
        ((8, 6), TRITON_KERNELS),
        ((9, 0), TRITON_KERNELS),
        (None, TRITON_KERNELS),
    ],
)
def test_select_backend_follows_fork_capability_tables(
    capability, expected, monkeypatch
) -> None:
    monkeypatch.delenv("SGLANG_V4_USE_TRITON_KERNELS", raising=False)
    # SM86's triton_kernels path is the kt layerwise GPU prefill opt-in.
    assert select_mxfp4_backend(capability, threshold=1024) == expected


def test_select_backend_sm86_threshold_gate(monkeypatch) -> None:
    """SM86 is CPU-only unless the kt GPU-prefill threshold opts in."""
    from sglang.srt.layers.quantization.mxfp4_deepseek import CPU_ONLY

    monkeypatch.delenv("SGLANG_V4_USE_TRITON_KERNELS", raising=False)
    assert select_mxfp4_backend((8, 6), threshold=0) == CPU_ONLY
    assert select_mxfp4_backend((8, 6), threshold=1024) == TRITON_KERNELS
    # Other capabilities are unaffected by the threshold.
    assert select_mxfp4_backend((8, 9), threshold=0) == MARLIN
    assert select_mxfp4_backend((9, 0), threshold=0) == TRITON_KERNELS


def test_sm86_zero_experts_threshold_marks_prefill_capable(monkeypatch) -> None:
    monkeypatch.delenv("SGLANG_V4_USE_TRITON_KERNELS", raising=False)
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))
    monkeypatch.setattr(mxfp4_deepseek, "_kt_gpu_prefill_threshold", lambda: 1024)
    monkeypatch.setattr(mxfp4_deepseek, "_triton_kernels_available", lambda: True)

    layer = FakeFusedMoE(num_experts=0)
    _create(layer, num_experts=0)
    assert layer._dsv4_mxfp4_prefill_capable is True
    assert layer._dsv4_mxfp4_prefill_backend == TRITON_KERNELS

    # Threshold 0 keeps the all-CPU behaviour: no marker at all.
    monkeypatch.setattr(mxfp4_deepseek, "_kt_gpu_prefill_threshold", lambda: 0)
    layer2 = FakeFusedMoE(num_experts=0)
    _create(layer2, num_experts=0)
    assert not hasattr(layer2, "_dsv4_mxfp4_prefill_capable")


def test_select_backend_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_V4_USE_TRITON_KERNELS", "1")
    assert select_mxfp4_backend((10, 0)) == TRITON_KERNELS
    monkeypatch.setenv("SGLANG_V4_USE_TRITON_KERNELS", "0")
    assert select_mxfp4_backend((8, 6)) == TRTLLM


# ---------------------------------------------------------------------------
# selection hook
# ---------------------------------------------------------------------------


def _fp4_config() -> Fp8Config:
    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    config.is_fp4_experts = True
    return config


def _v41_hf_config():
    return SimpleNamespace(
        model_type="deepseek_v41",
        quantization_config={"quant_method": "fp8", "expert_dtype": "fp4"},
    )


def test_selection_takes_the_layer_for_dsv41_fp4_under_kt(monkeypatch) -> None:
    monkeypatch.setattr(mxfp4_deepseek, "_hf_config", _v41_hf_config)
    monkeypatch.setattr(mxfp4_deepseek, "_kt_offload_state", lambda: (True, True))
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))

    config = _fp4_config()
    assert should_own_dsv41_fp4_experts(config, PREFIX) is True

    method = maybe_wrap_deepseek_mxfp4(Fp8MoEMethod(config), config, PREFIX)
    assert isinstance(method, DeepSeekMxfp4MoEMethod)
    assert method.prefix == PREFIX
    assert method.fuse_routed_scaling_factor_in_topk is True


def test_selection_returns_none_for_other_models_and_non_kt(monkeypatch) -> None:
    config = _fp4_config()

    # A different model keeps the existing backend.
    monkeypatch.setattr(
        mxfp4_deepseek,
        "_hf_config",
        lambda: SimpleNamespace(model_type="deepseek_v3"),
    )
    monkeypatch.setattr(mxfp4_deepseek, "_kt_offload_state", lambda: (True, True))
    assert maybe_wrap_deepseek_mxfp4(Fp8MoEMethod(config), config, PREFIX) is None

    # A V4.1 checkpoint whose routed experts are not FP4 keeps it too.
    monkeypatch.setattr(
        mxfp4_deepseek,
        "_hf_config",
        lambda: SimpleNamespace(
            model_type="deepseek_v41",
            quantization_config={"quant_method": "fp8"},
        ),
    )
    fp8_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    fp8_config.is_fp4_experts = False
    assert (
        maybe_wrap_deepseek_mxfp4(Fp8MoEMethod(fp8_config), fp8_config, PREFIX) is None
    )

    # Without the kt CPU-expert offload the tree's own DSV4 backend stays.
    monkeypatch.setattr(mxfp4_deepseek, "_hf_config", _v41_hf_config)
    monkeypatch.setattr(mxfp4_deepseek, "_kt_offload_state", lambda: (False, False))
    assert maybe_wrap_deepseek_mxfp4(Fp8MoEMethod(config), config, PREFIX) is None


def test_selection_accepts_the_hf_fp4_marker_alone(monkeypatch) -> None:
    """``quantization_config.expert_dtype == "fp4"`` is enough on its own."""
    monkeypatch.setattr(mxfp4_deepseek, "_hf_config", _v41_hf_config)
    monkeypatch.setattr(mxfp4_deepseek, "_kt_offload_state", lambda: (True, True))
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))

    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    assert config.is_fp4_experts is False  # only the HF config says fp4
    assert should_own_dsv41_fp4_experts(config, PREFIX) is True


def test_selection_keeps_tree_backend_for_gpu_experts_on_h200(monkeypatch) -> None:
    """SM90/SM100 + resident GPU experts: 0.5.23's own method must stay."""
    monkeypatch.setattr(mxfp4_deepseek, "_hf_config", _v41_hf_config)
    monkeypatch.setattr(mxfp4_deepseek, "_kt_offload_state", lambda: (True, False))
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (9, 0))
    monkeypatch.setattr(mxfp4_deepseek, "_tree_runs_fp4_experts", lambda cap: True)

    config = _fp4_config()
    assert should_own_dsv41_fp4_experts(config, PREFIX) is False


def test_fp8_get_quant_method_returns_the_new_method(monkeypatch) -> None:
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

    monkeypatch.setattr(mxfp4_deepseek, "_hf_config", _v41_hf_config)
    monkeypatch.setattr(mxfp4_deepseek, "_kt_offload_state", lambda: (True, True))
    monkeypatch.setattr(mxfp4_deepseek, "_device_capability", lambda: (8, 6))

    config = _fp4_config()
    # isinstance(layer, FusedMoE) is all get_quant_method needs from the layer;
    # skip the (heavy, GPU-only) FusedMoE constructor.
    stub_cls = type("StubFusedMoE", (FusedMoE,), {"__init__": lambda self: None})
    layer = stub_cls()
    assert isinstance(layer, FusedMoE)

    method = config.get_quant_method(layer, PREFIX)
    assert isinstance(method, DeepSeekMxfp4MoEMethod)
    assert method._fp8.is_fp4_expert is True
