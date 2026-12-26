"""M1a: the MoE quant-method wrapper registry.

The registry is the plugin slot ``FusedMoE.__init__`` uses to chain-wrap the
base GPU quant method (e.g. ``KTEPWrapperMethod`` around an MXFP4 method). These
tests pin its contract with fake methods and sentinel objects, so no CUDA
device, real ``FusedMoE`` layer, or checkpoint is needed.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional

import pytest

from sglang.srt.layers.moe import quant_method_registry as registry

pytestmark = pytest.mark.cpu


class _BaseMethod:
    """Stand-in for a FusedMoEMethodBase instance."""


class _Wrapper:
    """Minimal wrapper that records what it wrapped and the context it got."""

    def __init__(self, gpu_method: Any, ctx: Any) -> None:
        self.gpu_method = gpu_method
        self.ctx = ctx


@pytest.fixture()
def fresh_registry(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    """Run one test against an empty registry, restoring the real one afterwards."""
    entries: List[Any] = []
    monkeypatch.setattr(registry, "_QUANT_WRAPPERS", entries)
    return entries


def _constant_predicate(
    ctx: Optional[Any], seen: Optional[List[Any]] = None
) -> Callable[[Any, Any], Optional[Any]]:
    def predicate(layer: Any, server_args: Any) -> Optional[Any]:
        if seen is not None:
            seen.append((layer, server_args))
        return ctx

    return predicate


def _recording_factory(seen: List[Any]) -> Callable[[Any, Any, Any], _Wrapper]:
    def factory(layer: Any, gpu_method: Any, ctx: Any) -> _Wrapper:
        seen.append((layer, gpu_method, ctx))
        return _Wrapper(gpu_method, ctx)

    return factory


def test_priority_order_lower_priority_wraps_first(fresh_registry: List[Any]) -> None:
    base = _BaseMethod()
    ctx = object()
    wrapped: List[Any] = []
    # Register out of order: sorting by priority must still wrap 10 first, 20 second.
    registry.register_moe_quant_wrapper(
        "w20", _constant_predicate(ctx), _recording_factory(wrapped), priority=20
    )
    registry.register_moe_quant_wrapper(
        "w10", _constant_predicate(ctx), _recording_factory(wrapped), priority=10
    )

    method = registry.maybe_wrap_moe_quant_method(object(), base, object())

    # Final shape is W20(W10(base)).
    assert isinstance(method, _Wrapper)
    assert registry.is_wrapped_method(method, "w20")
    inner = method.gpu_method
    assert isinstance(inner, _Wrapper)
    assert registry.is_wrapped_method(inner, "w10")
    assert inner.gpu_method is base
    # The priority-10 factory ran first, on the base method.
    assert [call[1] for call in wrapped] == [base, inner]


def test_registration_is_idempotent_by_wrapper_id(fresh_registry: List[Any]) -> None:
    calls: List[Any] = []
    registry.register_moe_quant_wrapper(
        "dup", _constant_predicate(object()), _recording_factory(calls), priority=10
    )
    registry.register_moe_quant_wrapper(
        "dup", _constant_predicate(object()), _recording_factory(calls), priority=20
    )

    assert len(fresh_registry) == 1
    assert fresh_registry[0][0] == 10

    base = _BaseMethod()
    method = registry.maybe_wrap_moe_quant_method(object(), base, object())
    assert isinstance(method, _Wrapper)
    assert len(calls) == 1
    assert calls[0][1] is base


def test_is_wrapped_method() -> None:
    method = _BaseMethod()
    assert not registry.is_wrapped_method(method, "w10")
    setattr(method, "_quant_wrapper_id", "w10")
    assert registry.is_wrapped_method(method, "w10")
    assert not registry.is_wrapped_method(method, "w20")
    assert not registry.is_wrapped_method(object(), "w10")


def test_none_predicate_leaves_method_unchanged(fresh_registry: List[Any]) -> None:
    base = _BaseMethod()
    factory_calls: List[Any] = []
    registry.register_moe_quant_wrapper(
        "skip", _constant_predicate(None), _recording_factory(factory_calls)
    )

    method = registry.maybe_wrap_moe_quant_method(object(), base, object())

    assert method is base
    assert factory_calls == []


def test_factory_receives_ctx_object(fresh_registry: List[Any]) -> None:
    base = _BaseMethod()
    ctx = object()
    layer = object()
    server_args = object()
    predicate_calls: List[Any] = []
    factory_calls: List[Any] = []
    registry.register_moe_quant_wrapper(
        "ctx",
        _constant_predicate(ctx, predicate_calls),
        _recording_factory(factory_calls),
    )

    method = registry.maybe_wrap_moe_quant_method(layer, base, server_args)

    assert predicate_calls == [(layer, server_args)]
    assert len(factory_calls) == 1
    factory_layer, factory_gpu_method, factory_ctx = factory_calls[0]
    assert factory_layer is layer
    assert factory_gpu_method is base
    assert factory_ctx is ctx
    assert isinstance(method, _Wrapper)
    assert method.gpu_method is base
    assert method.ctx is ctx


def test_no_registered_wrapper_returns_same_object(
    fresh_registry: List[Any],
) -> None:
    base = _BaseMethod()

    method = registry.maybe_wrap_moe_quant_method(object(), base, object())

    assert method is base


def test_kt_ep_wrapper_registers_at_import() -> None:
    import importlib

    kt_ep_wrapper = importlib.import_module("sglang.srt.layers.moe.kt_ep_wrapper")
    # Importing again must not duplicate the entry (module cache + idempotent registry).
    importlib.import_module("sglang.srt.layers.moe.kt_ep_wrapper")

    entries = [entry for entry in registry._QUANT_WRAPPERS if entry[1] == "kt_ep"]
    assert len(entries) == 1
    priority, wrapper_id, predicate, factory = entries[0]
    assert priority == 20
    assert wrapper_id == "kt_ep"
    assert predicate is kt_ep_wrapper._kt_ep_predicate
    assert factory is kt_ep_wrapper._kt_ep_factory
    assert kt_ep_wrapper.KTEPWrapperMethod.__name__ == "KTEPWrapperMethod"
