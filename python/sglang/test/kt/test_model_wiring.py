"""M3b: DSV4 model-side wiring for the kt CPU-expert path.

The model owns three seams the kt kernel cannot reach:

* importing the DSV4 model registers the kt wrapper (priority 20) exactly once;
* the routed scaling factor is applied by the model when the kt kernel leaves
  it out, and never a second time on the normal (kernel-scaled) path;
* ``--kt-weight-path`` forces shared-expert fusion off through the declarative
  arg-override pipeline.

CPU only: no CUDA, no kt-kernel run, no checkpoint.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any, List

import pytest
import torch

from sglang.srt.layers.moe import quant_method_registry as registry

pytestmark = pytest.mark.cpu

KT_EP_PRIORITY = 20


def _kt_ep_entries() -> List[Any]:
    return [entry for entry in registry._QUANT_WRAPPERS if entry[1] == "kt_ep"]


def _fake_method(wrapper_id: str | None = None) -> SimpleNamespace:
    method = SimpleNamespace()
    if wrapper_id is not None:
        method._quant_wrapper_id = wrapper_id
    return method


# ---------------------------------------------------------------------------
# 1. Registration side effect
# ---------------------------------------------------------------------------


def test_importing_dsv4_registers_kt_ep_once() -> None:
    importlib.import_module("sglang.srt.models.deepseek_v4")

    entries = _kt_ep_entries()
    assert len(entries) == 1, f"expected exactly one kt_ep wrapper, got {entries}"
    priority, wrapper_id, predicate, factory = entries[0]
    assert wrapper_id == "kt_ep"
    assert priority == KT_EP_PRIORITY
    assert callable(predicate) and callable(factory)


def test_importing_wrapper_twice_does_not_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sglang.srt.layers.moe.kt_ep_wrapper as wrapper

    importlib.import_module("sglang.srt.models.deepseek_v4")
    importlib.import_module("sglang.srt.layers.moe.kt_ep_wrapper")
    assert len(_kt_ep_entries()) == 1

    # A module reload re-runs the import-time registration, as does a plugin
    # importing the module again from a second path: both must be no-ops.
    monkeypatch.setattr(wrapper, "_KT_EP_REGISTERED", False)
    wrapper._register_kt_ep_wrapper()
    assert len(_kt_ep_entries()) == 1


def test_side_effect_import_failure_keeps_model_importable(caplog) -> None:
    import sglang.srt.models.deepseek_v4 as dsv4

    with caplog.at_level("WARNING", logger="sglang.srt.models.deepseek_v4"):
        dsv4._try_side_effect("sglang.srt.layers.moe.__kt_missing_plugin__")
    assert "side-effect import failed" in caplog.text
    assert len(_kt_ep_entries()) == 1


# ---------------------------------------------------------------------------
# 2. Routed scaling factor ownership
# ---------------------------------------------------------------------------


def test_post_moe_scale_only_when_kt_wrapper_owns_it() -> None:
    from sglang.srt.models.deepseek_v2 import post_moe_routed_scale_factor

    kt = _fake_method("kt_ep")
    plain = _fake_method()

    assert post_moe_routed_scale_factor(kt, False, 2.5) == 2.5
    # Normal (non-kt) path: the kernel already applied the factor.
    assert post_moe_routed_scale_factor(plain, False, 2.5) == 1.0
    # The wrapped MXFP4 method opts Top-K into the scaling and the wrapper
    # delegates that opt-in: applying it again would square the factor.
    assert post_moe_routed_scale_factor(kt, True, 2.5) == 1.0


def test_post_moe_scale_is_applied_exactly_once() -> None:
    from sglang.srt.models.deepseek_v2 import apply_post_moe_routed_scale

    kt = _fake_method("kt_ep")
    plain = _fake_method()
    routed = torch.tensor([1.0, 2.0])

    kt_out = apply_post_moe_routed_scale(routed.clone(), kt, False, 2.5)
    assert torch.equal(kt_out, torch.tensor([2.5, 5.0])), (
        "the kt kernel returns the un-scaled routed sum, so the model must "
        "apply the factor exactly once"
    )

    # Not fused and not kt: the model must not touch the output.
    assert torch.equal(
        apply_post_moe_routed_scale(routed.clone(), plain, False, 2.5), routed
    )
    # kt + Top-K fusion: the factor is already in the routing weights.
    assert torch.equal(
        apply_post_moe_routed_scale(routed.clone(), kt, True, 2.5), routed
    )


# ---------------------------------------------------------------------------
# 3. Shared-expert fusion opt-out (declarative arg override)
# ---------------------------------------------------------------------------


def _dsv4_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["DeepseekV4ForCausalLM"],
        model_type="deepseek_v41",
        quantization_config=None,
        n_shared_experts=1,
    )


def _server_args(**kwargs: Any):
    from sglang.srt.server_args import ServerArgs

    return ServerArgs(
        model_path="dummy", device="cpu", moe_runner_backend="triton", **kwargs
    )


def test_kt_weight_path_forces_shared_experts_fusion_off() -> None:
    from sglang.srt.arg_groups.model_overrides.deepseek_v4 import (
        _deepseek_v4_overrides,
    )
    from sglang.srt.arg_groups.overrides import validate_declarations

    args = _server_args(kt_weight_path="/tmp/kt-weights")
    overrides = _deepseek_v4_overrides(args, _dsv4_hf_config())

    assert overrides["disable_shared_experts_fusion"] is True
    # The decision must be a resolvable declaration, not a record mutation.
    validate_declarations(args, [("test_kt", dict(overrides))])
    assert args.disable_shared_experts_fusion is False


def test_no_kt_weight_path_keeps_shared_experts_fusion_default() -> None:
    from sglang.srt.arg_groups.model_overrides.deepseek_v4 import (
        _deepseek_v4_overrides,
    )

    overrides = _deepseek_v4_overrides(_server_args(), _dsv4_hf_config())
    assert "disable_shared_experts_fusion" not in overrides


def test_explicit_disable_stays_untouched() -> None:
    from sglang.srt.arg_groups.model_overrides.deepseek_v4 import (
        _deepseek_v4_overrides,
    )

    args = _server_args(
        kt_weight_path="/tmp/kt-weights", disable_shared_experts_fusion=True
    )
    assert "disable_shared_experts_fusion" not in _deepseek_v4_overrides(
        args, _dsv4_hf_config()
    )


def test_force_helper_is_pure() -> None:
    from sglang.srt.arg_groups.model_overrides.deepseek_v4 import (
        kt_disables_shared_experts_fusion,
    )

    assert kt_disables_shared_experts_fusion("/tmp/kt-weights", False) is True
    assert kt_disables_shared_experts_fusion("/tmp/kt-weights", True) is False
    assert kt_disables_shared_experts_fusion(None, False) is False


def test_tilelang_mhc_pre_gate_for_v41_flash() -> None:
    """V4.1-Flash (hidden 5120 x hc_mult 4 = 20480) is not a split-K size."""
    from types import SimpleNamespace

    from sglang.srt.arg_groups.model_hook import _tilelang_mhc_pre_supported

    assert not _tilelang_mhc_pre_supported(
        SimpleNamespace(hidden_size=5120, hc_mult=4)
    )
    assert _tilelang_mhc_pre_supported(
        SimpleNamespace(hidden_size=4096, hc_mult=4)
    )
    assert _tilelang_mhc_pre_supported(
        SimpleNamespace(hidden_size=7168, hc_mult=4)
    )
    # Unwrap VL configs and default hc_mult when the field is absent.
    assert _tilelang_mhc_pre_supported(
        SimpleNamespace(text_config=SimpleNamespace(hidden_size=4096))
    )


def test_dsv41_fused_kernel_gate_for_sm86() -> None:
    """The fused DSV4.1 kernels use fp8e4nv, unsupported on SM86."""
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _fused_dsv41_capable

    assert not _fused_dsv41_capable((8, 6))
    assert not _fused_dsv41_capable((8, 0))
    assert _fused_dsv41_capable((8, 9))
    assert _fused_dsv41_capable((9, 0))
    assert _fused_dsv41_capable((10, 0))
    assert _fused_dsv41_capable(None, gfx950=True)
