"""M1c: the kt-kernel knobs exist in the new ``exec.moe`` argument namespace.

The port keeps every knob the kt-sglang fork exposed (placement strategy, NUMA
pinning, layerwise prefill threshold, dynamic expert update, expert LoRA), so a
recipe written for the fork keeps parsing here. These tests pin names, defaults
and declaration order; they do not build a server.
"""

from __future__ import annotations

import msgspec
import pytest

from sglang.srt.arg_groups.field_order import POSITIONAL_FIELD_ORDER
from sglang.srt.arg_groups.fields.exec_ import ExecMoe
from sglang.srt.environ import envs

pytestmark = pytest.mark.cpu

KT_FIELDS = [
    "kt_weight_path",
    "kt_method",
    "kt_cpuinfer",
    "kt_threadpool_count",
    "kt_num_gpu_experts",
    "kt_max_deferred_experts_per_token",
    "kt_numa_nodes",
    "kt_gpu_experts_ratio",
    "kt_gpu_prefill_token_threshold",
    "record_kt_gpu_expert_distribution",
    "kt_cpu_expert_tp",
    "kt_enable_dynamic_expert_update",
    "kt_expert_placement_strategy",
    "kt_lora_path",
    "kt_expert_lora_path",
]

KT_ENVS = [
    "SGLANG_KT_GLM5_NEXT_FP8_TRANSPORT",
    "SGLANG_KT_HYBRID_TIMING",
    "SGLANG_KT_HYBRID_TIMING_DEEP",
    "SGLANG_KT_HYBRID_NO_CPU_STREAM",
    "SGLANG_KT_BYPASS_GPU_MOE",
    "SGLANG_KT_EXPERT_LORA_DEBUG",
    "SGLANG_V4_USE_TRITON_KERNELS",
]


def test_kt_fields_are_declared() -> None:
    declared = {f.name for f in msgspec.structs.fields(ExecMoe)}
    missing = [name for name in KT_FIELDS if name not in declared]
    assert not missing, f"missing kt fields in exec.moe: {missing}"


def test_kt_defaults_match_fork_semantics() -> None:
    fields = {f.name: f for f in msgspec.structs.fields(ExecMoe)}

    def default(name):
        f = fields[name]
        if f.default is not msgspec.NODEFAULT:
            return f.default
        return f.default_factory()

    assert default("kt_method") == "AMXINT4"
    assert default("kt_threadpool_count") == 2
    assert default("kt_expert_placement_strategy") == "uniform"
    assert default("kt_cpu_expert_tp") == "rank0"
    assert default("kt_enable_dynamic_expert_update") is False
    assert default("record_kt_gpu_expert_distribution") is False
    assert default("kt_numa_nodes") is None
    assert default("kt_expert_lora_path") is None


def test_kt_fields_keep_declaration_order() -> None:
    order = list(POSITIONAL_FIELD_ORDER)
    positions = [order.index(name) for name in KT_FIELDS]
    assert positions == sorted(positions), "kt fields are out of declaration order"


def test_kt_envs_are_registered() -> None:
    for name in KT_ENVS:
        assert hasattr(envs, name), f"{name} is not registered in sglang.srt.environ"
    assert isinstance(envs.SGLANG_KT_GLM5_NEXT_FP8_TRANSPORT.get(), str)
    assert isinstance(envs.SGLANG_KT_BYPASS_GPU_MOE.get(), bool)
