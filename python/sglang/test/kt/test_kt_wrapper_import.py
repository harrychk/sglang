"""M2a: the full port of ``kt_ep_wrapper`` imports with every feature intact.

These tests run on CPU and pin the two things a mechanical port must not break:

* the module still imports (without CUDA, kt-kernel GPU paths, or the fork-only
  ``kt_dsv4`` / ``v4_marlin_moe`` / ``deepseek_v4_debug_utils`` modules), and
  still exposes the public entry points the rest of the tree imports;
* the feature families that make this a *full* port are physically present in
  the file (string markers), so a future "make it import" edit cannot silently
  delete LoRA/SFT, MXFP4 layerwise prefill, GLM-5-Next transport, the shared
  full context, or the GPU-expert mask generator.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import sglang.srt.layers.moe.kt_ep_wrapper as kt_ep_wrapper

pytestmark = pytest.mark.cpu

PUBLIC_NAMES = (
    "KTEPWrapperMethod",
    "KTConfig",
    "create_kt_config_from_server_args",
    "_register_kt_ep_wrapper",
)

FEATURE_MARKERS = (
    "KTExpertLoraWeights",  # LoRA / SFT CPU-expert adapters
    "_Mxfp4LayerwisePrefillManager",  # MXFP4 layerwise prefill scheduler
    "_Glm5NextFp8",  # GLM-5-Next block-FP8 transport (any of its classes)
    "SharedFullContext",  # shared full-GPU layer context / SHM staging
    "generate_gpu_experts_masks",  # kt-kernel GPU expert placement
)


def test_module_imports_and_exposes_public_api() -> None:
    for name in PUBLIC_NAMES:
        assert hasattr(kt_ep_wrapper, name), f"missing public name {name}"


def test_full_port_feature_markers_are_present() -> None:
    source = Path(kt_ep_wrapper.__file__).read_text(encoding="utf-8")
    missing = [marker for marker in FEATURE_MARKERS if marker not in source]
    assert not missing, f"feature code was dropped from the port: {missing}"


def test_feature_markers_have_matching_runtime_objects() -> None:
    # The string search above is the contract; these two also have stable
    # module-level names worth checking directly.
    assert hasattr(kt_ep_wrapper, "KTExpertLoraWeights")
    assert hasattr(kt_ep_wrapper, "SharedFullContext")
    assert hasattr(kt_ep_wrapper, "_Mxfp4LayerwisePrefillManager")
    assert any(
        name.startswith("_Glm5NextFp8") for name in dir(kt_ep_wrapper)
    ), "no GLM-5-Next FP8 transport class is exposed"


def test_create_kt_config_returns_none_without_weight_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A minimal runtime stand-in: the function must short-circuit on
    # exec.moe.kt_weight_path before touching model/schedule namespaces.
    monkeypatch.setattr(
        kt_ep_wrapper,
        "get_exec",
        lambda: SimpleNamespace(moe=SimpleNamespace(kt_weight_path=None)),
    )
    assert (
        kt_ep_wrapper.create_kt_config_from_server_args(None, layer_idx=0) is None
    )


def test_create_kt_config_reads_runtime_namespaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pin the API adaptation: every kt_* value comes from exec.moe, the staging
    # cap from schedule, and the model geometry from model_config_of(server_args)
    # -- never from server_args.<kt_*> attributes.
    hf_config = SimpleNamespace(
        num_hidden_layers=4,
        n_routed_experts=8,
        first_k_dense_replace=0,
        moe_layer_freq=1,
    )
    moe = SimpleNamespace(
        kt_weight_path="/tmp/fake-kt-weights",
        kt_method="AMXINT4",
        kt_cpuinfer=4,
        kt_threadpool_count=2,
        kt_num_gpu_experts=2,
        kt_max_deferred_experts_per_token=None,
        kt_numa_nodes=None,
        kt_gpu_experts_ratio=None,
        kt_gpu_prefill_token_threshold=0,
        kt_enable_dynamic_expert_update=False,
        kt_expert_placement_strategy="uniform",
        init_expert_location="trivial",
        kt_expert_lora_path=None,
    )
    monkeypatch.setattr(
        kt_ep_wrapper, "get_exec", lambda: SimpleNamespace(moe=moe)
    )
    monkeypatch.setattr(
        kt_ep_wrapper, "get_parallel", lambda: SimpleNamespace(tp_rank=0)
    )
    monkeypatch.setattr(
        kt_ep_wrapper,
        "get_schedule",
        lambda: SimpleNamespace(chunked_prefill_size=4096),
    )
    monkeypatch.setattr(
        kt_ep_wrapper,
        "model_config_of",
        lambda server_args: SimpleNamespace(hf_config=hf_config),
    )
    monkeypatch.setattr(kt_ep_wrapper, "_KT_GPU_EXPERTS_MASKS", None)

    config = kt_ep_wrapper.create_kt_config_from_server_args(object(), layer_idx=2)

    assert config is not None
    assert config.layer_idx == 2
    assert config.weight_path == "/tmp/fake-kt-weights"
    assert config.chunked_prefill_size == 4096
    assert config.method == "AMXINT4"
    assert config.num_layers == 4
    assert tuple(config.gpu_experts_mask.shape) == (8,)
    assert int(config.gpu_experts_mask.sum()) == 2


def test_registration_is_idempotent() -> None:
    # Import time already registered ("kt_ep", priority 20); a second call must
    # not add a duplicate registry entry.
    from sglang.srt.layers.moe import quant_method_registry as registry

    before = [
        entry for entry in registry._QUANT_WRAPPERS if entry[1] == "kt_ep"
    ]
    kt_ep_wrapper._register_kt_ep_wrapper()
    after = [
        entry for entry in registry._QUANT_WRAPPERS if entry[1] == "kt_ep"
    ]
    assert len(before) == 1
    assert len(after) == 1
    assert before[0][0] == 20
    assert before[0][2] is kt_ep_wrapper._kt_ep_predicate
    assert before[0][3] is kt_ep_wrapper._kt_ep_factory


def test_layer_device_falls_back_when_no_gpu_expert_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-CPU layers have no GPU-expert parameter (0-expert create_weights).

    `create_weights` used to call `next(layer.parameters())` unconditionally,
    which raises StopIteration for the SM86 all-CPU layout. The helper must
    fall back to the platform device.
    """
    monkeypatch.setattr(
        kt_ep_wrapper,
        "get_platform",
        lambda: SimpleNamespace(is_cuda=False, is_hip=False),
    )
    empty = torch.nn.Module()
    assert kt_ep_wrapper._kt_layer_device(empty) == torch.device("cpu")

    monkeypatch.setattr(
        kt_ep_wrapper,
        "get_platform",
        lambda: SimpleNamespace(is_cuda=True, is_hip=False),
    )
    assert kt_ep_wrapper._kt_layer_device(empty) == torch.device("cuda")

    with_param = torch.nn.Module()
    with_param.register_parameter("p", torch.nn.Parameter(torch.zeros(1)))
    assert kt_ep_wrapper._kt_layer_device(with_param) == torch.device("cpu")
