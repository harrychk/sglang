# SPDX-License-Identifier: Apache-2.0
"""Registry for MoE quantization-method wrappers.

``FusedMoE.__init__`` first selects a base GPU quant method (an explicit
``quant_method`` argument, the quantization config's method, or
``UnquantizedFusedMoEMethod``) and then hands it to
:func:`maybe_wrap_moe_quant_method`. That call is the plugin slot: model- or
backend-specific wrappers attach themselves at import time with
:func:`register_moe_quant_wrapper`, so ``fused_moe_triton/layer.py`` never has
to import a specific wrapper (e.g. ``KTEPWrapperMethod`` for the ktransformers
CPU/GPU expert split).

Wrappers are sorted by ``priority`` on every call, and a *lower* priority wraps
first, i.e. it becomes the innermost wrapper. The KT wrapper registers as
``kt_ep`` at priority 20, so it wraps whatever base method the layer selected.
The DSV4 MXFP4 method is *not* a registry wrapper: ``Fp8Config.get_quant_method``
selects ``DeepSeekMxfp4MoEMethod`` directly and tags it with
``_quant_wrapper_id = "mxfp4_deepseek"``; it therefore reaches FusedMoE as the
base method and the final chain is
``KTEPWrapperMethod(DeepSeekMxfp4MoEMethod(base))``. Sorting instead of
appending keeps the chain independent of the plugin import order. Registration
is idempotent per ``wrapper_id``: importing a plugin module more than once (or
re-running a defensive registration) leaves a single entry.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

# (layer, server_args) -> ctx; a None ctx means "skip this wrapper".
MoeQuantWrapperPredicate = Callable[[Any, "ServerArgs"], Optional[Any]]
# (layer, gpu_method, ctx) -> wrapped quant_method.
MoeQuantWrapperFactory = Callable[
    [Any, "FusedMoEMethodBase", Any], "FusedMoEMethodBase"
]

# Each entry is (priority, wrapper_id, predicate, factory). Lower priority runs
# first, so it wraps the innermost method. Iteration is sorted on every
# `maybe_wrap_moe_quant_method` call so that registration (import) order cannot
# silently change the wrap order.
_QUANT_WRAPPERS: List[
    Tuple[int, str, MoeQuantWrapperPredicate, MoeQuantWrapperFactory]
] = []


def register_moe_quant_wrapper(
    wrapper_id: str,
    predicate: MoeQuantWrapperPredicate,
    factory: MoeQuantWrapperFactory,
    priority: int = 100,
) -> None:
    """Register a wrapper for the base GPU MoE quant method.

    Args:
        wrapper_id: Stable id used by :func:`is_wrapped_method` for
            isinstance-style checks without importing the wrapper class.
        predicate: ``(layer, server_args) -> Optional[ctx]``. Return ``None`` to
            skip this wrapper, otherwise return an opaque context object that is
            passed to ``factory``.
        factory: ``(layer, gpu_method, ctx) -> wrapped quant_method``.
        priority: Lower numbers wrap first, i.e. innermost. The KT wrapper uses
            priority 20 so it wraps the selected base method (the DSV4 MXFP4
            method is selected directly by ``Fp8Config``, not registered).

    Registering the same ``wrapper_id`` twice is a no-op, so plugins can call
    this defensively at import time.
    """
    for _, existing_id, _, _ in _QUANT_WRAPPERS:
        if existing_id == wrapper_id:
            logger.debug(
                "MoE quant wrapper %r is already registered; ignoring duplicate.",
                wrapper_id,
            )
            return
    _QUANT_WRAPPERS.append((priority, wrapper_id, predicate, factory))


def maybe_wrap_moe_quant_method(
    layer: Any, gpu_method: "FusedMoEMethodBase", server_args: "ServerArgs"
) -> "FusedMoEMethodBase":
    """Chain-wrap ``gpu_method`` with every registered wrapper that matches.

    Predicates run in priority order (lower first), so the first match becomes
    the innermost wrapper. With no matching wrapper, ``gpu_method`` itself is
    returned (identity, not a copy). For DSV4 with KT the base method is
    ``DeepSeekMxfp4MoEMethod`` (selected directly by ``Fp8Config``) and the
    ``kt_ep`` wrapper registered at priority 20 wraps it, yielding
    ``KTEPWrapperMethod(DeepSeekMxfp4MoEMethod(base))``.
    """
    method = gpu_method
    for _priority, wrapper_id, predicate, factory in sorted(_QUANT_WRAPPERS):
        ctx = predicate(layer, server_args)
        if ctx is None:
            continue
        method = factory(layer, method, ctx)
        if getattr(method, "_quant_wrapper_id", None) is None:
            method._quant_wrapper_id = wrapper_id
    return method


def is_wrapped_method(method: Any, wrapper_id: str) -> bool:
    """isinstance replacement that does not require importing the wrapper class."""
    return getattr(method, "_quant_wrapper_id", None) == wrapper_id
