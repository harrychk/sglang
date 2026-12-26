# SPDX-License-Identifier: Apache-2.0
"""V4-Flash MXFP4 GPU MoE via OpenAI's ``triton_kernels`` package.

Port of the kt-sglang fork's runner
(``ktransformers-origin/third_party/sglang/python/sglang/srt/layers/
quantization/v4_triton_kernels_moe.py``) onto SGLang 0.5.23.

Default GPU MoE path for V4-Flash on every capability outside the FlashInfer
TRT-LLM binary whitelist (``_TRTLLM_FP4_CAPS``, currently ``{(10, 0)}``).
On 0.5.23 it is selected for SM86 (A6000) **only** for the kt static hybrid
split (``--kt-num-gpu-experts N > 0``), the kt layerwise GPU prefill path
(``--kt-gpu-prefill-token-threshold > 0``) or when
``SGLANG_V4_USE_TRITON_KERNELS=1`` is set; see
:mod:`sglang.srt.layers.quantization.mxfp4_deepseek`. The runner takes the
expert count from the layer, so a hybrid layer runs exactly its ``N`` GPU
experts with kt-remapped top-k ids (``-1`` for CPU experts).

How it runs MXFP4 without FP4 hardware
--------------------------------------
SM86 (Ampere) has no FP4 tensor cores. The OAI ``triton_kernels``
``matmul_ogs`` (gather-or-scatter grouped GEMM) is asked for the *simulated
MXFP* non-persistent path:

* the packed FP4 nibbles + one E8M0 scale per 32 values are read by a Triton
  kernel that decodes E2M1 in registers and multiplies in bf16 (FP32
  accumulate);
* ``StridedLayout`` (no Hopper TMA / Blackwell cluster swizzle) keeps the
  checkpoint's natural row-major weight layout, so the swizzle is a free
  view (``convert_layout`` is a no-op on already-strided storage);
* ``target_info.has_native_mxfp`` is forced False and ``is_persistent`` False
  (see :func:`_patch_strided_mxfp`) so ``matmul_ogs`` picks the portable
  simulated-MXFP kernel that Ampere can execute.

The package layout is identical to the checkpoint: ``w13`` packed
``[E, 2I, H/2]`` with scales ``[E, 2I, H/32]``, ``w2`` packed
``[E, H, I/2]`` with scales ``[E, H, I/32]``; the rows of ``w13`` are
``[w1, w3] = [gate, up]`` (no ``reorder_w1w3_to_w3w1``).

Dependency note
---------------
SGLang 0.5.23's venv ships a *newer* ``triton_kernels`` that no longer has
``matmul_ogs``/``routing`` (it only exposes dense ``matmul``). The fork was
validated against the older Triton-repo ``triton_kernels``. That pure-Python
package (Triton JIT only, no compiled extensions) is vendored under
``_triton_kernels_legacy/`` and put on ``sys.path`` only when the installed
package is missing ``matmul_ogs`` (see :func:`_ensure_triton_kernels`).

Origin: sglang 本身 (kt-sglang fork), vendored dependency from
https://github.com/triton-lang/triton (python/triton_kernels).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Legacy ``triton_kernels`` (matmul_ogs) resolution
# -----------------------------------------------------------------------------

_LEGACY_TRITON_KERNELS_DIR = (
    Path(__file__).resolve().parent / "_triton_kernels_legacy"
)


def _ensure_triton_kernels() -> None:
    """Make ``triton_kernels.matmul_ogs`` importable.

    The venv's newer ``triton_kernels`` dropped ``matmul_ogs``. When that
    module is missing, drop any partially-imported ``triton_kernels`` modules
    and prepend the vendored legacy package. Idempotent and cheap after the
    first call.
    """
    try:
        import triton_kernels.matmul_ogs  # noqa: F401

        return
    except ImportError:
        pass
    for module_name in list(sys.modules):
        if module_name == "triton_kernels" or module_name.startswith(
            "triton_kernels."
        ):
            del sys.modules[module_name]
    legacy = str(_LEGACY_TRITON_KERNELS_DIR)
    if legacy not in sys.path:
        sys.path.insert(0, legacy)
    import triton_kernels.matmul_ogs  # noqa: F401


def triton_kernels_available() -> bool:
    """True when the MXFP4 ``matmul_ogs`` runner can be imported."""
    try:
        _ensure_triton_kernels()
        from triton_kernels.matmul_ogs import (  # noqa: F401
            FlexCtx,
            PrecisionConfig,
            matmul_ogs,
        )

        return True
    except Exception:
        return False


def use_v4_triton_kernels() -> bool:
    """Force-override gate for the V4 triton_kernels path.

    Default behavior (env unset): the dispatcher in
    ``mxfp4_deepseek.select_mxfp4_backend`` chooses this path for the
    capabilities it serves (SM100 debug override, and SM86 when the kt GPU
    prefill threshold is set).

    SGLANG_V4_USE_TRITON_KERNELS=1: force this path even on whitelisted
    capabilities (numerical comparison / debugging).

    SGLANG_V4_USE_TRITON_KERNELS=0: force the TRT-LLM path even off-whitelist
    (will fail loud with "Unsupported architecture" — kept as a diagnostic
    exit).

    Origin: sglang 本身."""
    return os.environ.get("SGLANG_V4_USE_TRITON_KERNELS") == "1"


def force_disable_v4_triton_kernels() -> bool:
    """True when ``SGLANG_V4_USE_TRITON_KERNELS=0`` forces the TRT-LLM path.

    Origin: sglang 本身."""
    return os.environ.get("SGLANG_V4_USE_TRITON_KERNELS") == "0"


# -----------------------------------------------------------------------------
# Bitmatrix construction (port of vLLM gpt_oss_triton_kernels_moe.pack_bitmatrix)
# -----------------------------------------------------------------------------


@triton.jit
def _pack_bitmatrix_v4(
    bitmatrix_ptr,      # uint32 [n_rows, bm_cols]
    topk_ids_ptr,       # int16 [n_rows, n_expts_act]
    n_rows,
    bm_cols: tl.constexpr,
    n_expts_act,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # 32 (bits per uint32)
):
    """For each token row, set the bits of expert ids selected in topk_ids.

    bitmatrix[r, e // 32] |= (1 << (e % 32)) for each e in topk_ids[r, :].
    Uses tl.atomic_or to handle multiple bits in the same uint32 word.
    """
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    row_mask = rows < n_rows

    # Iterate through topk slots (small, <= 16 typically)
    for k in range(n_expts_act):
        ids = tl.load(
            topk_ids_ptr + rows * n_expts_act + k,
            mask=row_mask,
            other=-1,
        ).to(tl.int32)
        valid = (ids >= 0) & row_mask
        col = ids // BLOCK_SIZE_K
        bit = ids - col * BLOCK_SIZE_K  # ids % 32
        ptrs = bitmatrix_ptr + rows * bm_cols + col
        tl.atomic_or(ptrs, (1 << bit).to(tl.uint32), mask=valid)


def _make_routing_data_v4(
    topk_ids: torch.Tensor,    # [M, n_topk] int (any int dtype)
    topk_weights: torch.Tensor,  # [M, n_topk] float
    num_local_experts: int,
):
    """Convert sglang's standard (topk_ids, topk_weights) to triton_kernels'
    (RoutingData, GatherIndx, ScatterIndx) via the bitmatrix path.

    Mirrors vLLM ``make_routing_data`` (gpt_oss_triton_kernels_moe.py).

    Note: triton_kernels' internal routing kernel
    (routing_details/_routing_compute._routing_compute_indx) does
    ``tl.arange(0, N_EXPTS_ACT * BLOCK_M)`` which requires the product to be
    a power of 2; equivalently ``n_topk`` must itself be a power of 2.
    V4-Flash uses top-6, which is not — so we pad to the next power of 2 by
    appending invalid (-1) slots, which the kernel masks out via the
    ``expt_indx == -1`` check (also matches matmul_ogs's gammas == -1
    convention).
    """
    _ensure_triton_kernels()
    from triton_kernels.routing import routing_from_bitmatrix
    from triton_kernels.tensor import Bitmatrix

    topk_ids_i16 = topk_ids.to(torch.int16).contiguous()
    topk_weights_bf = topk_weights.to(torch.bfloat16).contiguous()

    n_rows, n_topk_raw = topk_ids_i16.shape

    # Pad n_topk to next power of 2 (V4: 6 -> 8) for triton_kernels routing.
    n_topk = 1
    while n_topk < n_topk_raw:
        n_topk *= 2
    if n_topk != n_topk_raw:
        pad_len = n_topk - n_topk_raw
        pad_ids = torch.full(
            (n_rows, pad_len), -1, dtype=torch.int16, device=topk_ids_i16.device
        )
        pad_w = torch.full(
            (n_rows, pad_len), -1.0,
            dtype=torch.bfloat16, device=topk_ids_i16.device,
        )
        topk_ids_i16 = torch.cat([topk_ids_i16, pad_ids], dim=1).contiguous()
        topk_weights_bf = torch.cat([topk_weights_bf, pad_w], dim=1).contiguous()

    BLOCK_SIZE_M = 512
    BLOCK_SIZE_K = 32

    bm_cols = triton.cdiv(num_local_experts, BLOCK_SIZE_K)
    bitmatrix_data = torch.zeros(
        (n_rows, bm_cols),
        dtype=torch.uint32,
        device=topk_ids_i16.device,
    )

    grid = (triton.cdiv(n_rows, BLOCK_SIZE_M),)
    _pack_bitmatrix_v4[grid](
        bitmatrix_data,
        topk_ids_i16,
        n_rows,
        bm_cols,
        n_topk,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
    )

    bitmatrix = Bitmatrix(
        bitmatrix_data,
        shape=[n_rows, bm_cols * 32],
        shape_max=[n_rows, None],
        scratchpad=None,
    )

    # matmul_ogs convention: invalid topk weights are -1.0 (not 0).
    # Use masked_fill (Python-scalar) instead of torch.where(...,
    # torch.tensor(-1.0, ...), ...) so this is CUDA-graph-capture safe
    # (no H2D copy during capture).
    topk_weights_bf = topk_weights_bf.masked_fill(topk_ids_i16 == -1, -1.0)

    return routing_from_bitmatrix(
        bitmatrix, topk_weights_bf, topk_ids_i16, num_local_experts, n_topk
    )


# -----------------------------------------------------------------------------
# Weight conversion: raw V4 MXFP4 -> triton_kernels-format
# -----------------------------------------------------------------------------


# Capabilities for which flashinfer's `trtllm_fp4_block_scale_routed_moe`
# ships a working binary. Verified on flashinfer 0.6.9: only sm100f.
# Outside this set, we use the StridedLayout + simulated-MXFP non-persistent
# matmul_ogs path here. Keep this in sync with the same constant in
# `mxfp4_deepseek.py`.
_TRTLLM_FP4_CAPS = {(10, 0)}


def _use_strided_layout() -> bool:
    """True when matmul_ogs must use StridedLayout + simulated MXFP rather
    than the upstream Hopper-TMA / Blackwell-DC swizzle. Origin: sglang 本身.
    """
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() not in _TRTLLM_FP4_CAPS


def _triton_older_than(version: str) -> bool:
    from packaging.version import Version

    return Version(triton.__version__.split("+")[0]) < Version(version)


def _patch_strided_mxfp():
    """Strided-layout enablement for triton_kernels MXFP4 path. Patches (1)
    and (2) below; (3) is an SM_90-only correctness workaround (see inline):

    (1) ``target_info.has_native_mxfp()`` must return False on non-trtllm-
        whitelist capabilities so matmul_ogs takes the simulated MXFP non-
        persistent code path instead of the native (TMA + cluster shared
        mem + tile::gather4) path that needs Hopper / DC-Blackwell features
        consumer / Ada / Ampere don't have.

    (2) opt_flags must force ``is_persistent=False``. The auto-selection in
        make_opt_flags chooses persistent for larger M (= prefill batches),
        which then collides with simulated-MXFP and raises 'Must use non-
        persistent kernel for simulated MXFP' at runtime.

    (3) SM_90 + Triton < 3.8: when the heuristic picks block_m >= 128
        (it then also picks num_warps=8), num_stages >= 3 makes this
        simulated-MXFP matmul_ogs kernel return wrong, run-to-run
        nondeterministic results. num_stages <= 2 is bit-exact vs block_m=64
        and Triton 3.8.0 is fixed, so cap the stages only for that case.

    Origin: sglang 本身 (triton_kernels package's Blackwell layout assumes
    SM_100 features; everything outside the trtllm whitelist falls in a
    similar gap)."""
    if not _use_strided_layout():
        return
    _ensure_triton_kernels()
    import triton_kernels.target_info as target_info
    if not getattr(target_info, "_v4_strided_patched", False):
        original = target_info.has_native_mxfp
        def has_native_mxfp_strided():
            if _use_strided_layout():
                return False
            return original()
        target_info.has_native_mxfp = has_native_mxfp_strided
        target_info._v4_strided_patched = True
    # opt_flags imports has_native_mxfp into its namespace at import time;
    # refresh the binding there too. Also force is_persistent=False so the
    # auto-selector in make_opt_flags can't pick the native path.
    #
    # Source-level patch make_default_opt_flags_nvidia: replace the bare
    # ``assert num_stages >= 1`` with ``num_stages = max(num_stages, 1)``. The
    # assertion fires for capabilities outside the tested matrix. The
    # update_opt_flags_constraints API does NOT override num_stages before
    # the heuristic's local computation, so a constraint-only fix would be
    # honored too late.
    try:
        import triton_kernels.matmul_ogs_details.opt_flags as _of
        if hasattr(_of, "has_native_mxfp"):
            _of.has_native_mxfp = target_info.has_native_mxfp
        _of.update_opt_flags_constraints({"is_persistent": False})

        if (
            hasattr(_of, "make_default_opt_flags_nvidia")
            and not getattr(_of, "_v4_assert_patched", False)
        ):
            import inspect as _inspect
            import textwrap as _textwrap

            _src = _textwrap.dedent(
                _inspect.getsource(_of.make_default_opt_flags_nvidia)
            )
            _patched_src = _src.replace(
                "assert num_stages >= 1",
                "num_stages = max(num_stages, 1)  # v4-flash patch",
            )
            if _patched_src != _src:
                # rename to avoid recursive shadow when exec'd
                _patched_src = _patched_src.replace(
                    "def make_default_opt_flags_nvidia",
                    "def _v4_make_default_opt_flags_nvidia",
                    1,
                )
                exec(_patched_src, _of.__dict__)
                _of.make_default_opt_flags_nvidia = (
                    _of._v4_make_default_opt_flags_nvidia
                )
                _of._v4_assert_patched = True

        if (
            torch.cuda.get_device_capability() == (9, 0)
            and _triton_older_than("3.8.0")
            and not getattr(_of, "_v4_sm90_stage_cap", False)
        ):
            _inner = _of.make_default_opt_flags_nvidia

            def _sm90_stage_capped(*args, **kwargs):
                flags = _inner(*args, **kwargs)
                if flags.block_m >= 128 and flags.num_stages > 2:
                    flags = dataclasses.replace(flags, num_stages=2)
                return flags

            _of.make_default_opt_flags_nvidia = _sm90_stage_capped
            _of._v4_sm90_stage_cap = True
    except Exception:
        pass


def _swizzle_mxfp4_strided(quant_tensor: torch.Tensor, scale: torch.Tensor):
    """Wrap raw MXFP4 weight + ue8m0 scale into triton_kernels Tensor objects
    using StridedLayout (no swizzle), suitable for the simulated-MXFP non-
    persistent path on capabilities outside the trtllm whitelist.

    Matches the API contract of ``mxfp4._swizzle_mxfp4``:
    returns (Tensor[FP4], InFlexData(), Tensor[ue8m0])."""
    _ensure_triton_kernels()
    from triton_kernels.numerics import InFlexData
    from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
    from triton_kernels.tensor_details.layout import StridedLayout

    quant_tensor = quant_tensor.transpose(-2, -1)
    scale = scale.transpose(-2, -1)
    quant_tensor = convert_layout(
        wrap_torch_tensor(quant_tensor, dtype=FP4), StridedLayout
    )
    scale = convert_layout(wrap_torch_tensor(scale), StridedLayout)
    return quant_tensor, InFlexData(), scale


def _swizzle_mxfp4_native(quant_tensor: torch.Tensor, scale: torch.Tensor, num_warps: int):
    """Upstream (Hopper/Blackwell) MXFP4 weight swizzle for ``matmul_ogs``.

    Port of the vendored 0.5.23 ``mxfp4._swizzle_mxfp4`` helper, which the
    target tree removed when its MXFP4 methods stopped using
    ``triton_kernels``. Only the SM100 diagnostic force-override
    (``SGLANG_V4_USE_TRITON_KERNELS=1``) reaches this path; SM86 and every
    other non-whitelisted capability use the StridedLayout wrapper above.

    The two ``triton_kernels`` generations used here differ: the newer
    installed package returns ready-made layout objects and exposes
    ``matmul_details.opt_flags``; the legacy vendored package returns
    ``(layout_cls, kwargs)`` and exposes ``matmul_ogs_details.opt_flags``.
    Object layouts accept no kwargs while class layouts take the returned dict,
    so both are handled with the same call below.
    """
    _ensure_triton_kernels()
    try:
        import triton_kernels.matmul_details.opt_flags as opt_flags
    except ImportError:
        import triton_kernels.matmul_ogs_details.opt_flags as opt_flags
    from triton_kernels.numerics import InFlexData
    from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
    from triton_kernels.tensor_details import layout

    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        if capability >= (10, 0):
            opt_flags.update_opt_flags_constraints(
                {
                    "is_persistent": True,
                    "epilogue_subtile": 1,
                }
            )
        elif capability >= (9, 0):
            opt_flags.update_opt_flags_constraints({"split_k": 1})
            # triton_kernels' HOPPER_SCALE branch loads the w scales unmasked
            # over cdiv(k_size, 128) tiles; pad the E8M0 scales (127 == 1.0)
            # when the last tile would read past the checkpoint's scale row.
            k_size = quant_tensor.shape[-1] * 2  # packed e2m1: 2 values per byte
            want = (k_size + 127) // 128 * 4  # round_up(k_size, 128) // 32
            if scale.shape[-1] < want:
                scale = torch.nn.functional.pad(
                    scale, (0, want - scale.shape[-1]), value=127
                )
        else:
            # No scale layout carries the warp count below Hopper, and the
            # tile formula gives the batch-1 decode tile a single warp.
            opt_flags.update_opt_flags_constraints({"num_warps": num_warps})

    value_layout, value_opts = _split_layout_kwargs(
        layout.make_default_matmul_mxfp4_w_layout(mx_axis=-2)
    )
    scale_layout, scale_opts = _split_layout_kwargs(
        layout.make_default_matmul_mxfp4_w_scale_layout(
            mx_axis=-2, num_warps=num_warps
        )
    )
    # Transpose the tensor so that the quantization axis is on dim1.
    quant_tensor = quant_tensor.transpose(-2, -1)
    scale = scale.transpose(-2, -1)
    quant_tensor = convert_layout(
        wrap_torch_tensor(quant_tensor, dtype=FP4), value_layout, **value_opts
    )
    scale = convert_layout(wrap_torch_tensor(scale), scale_layout, **scale_opts)
    return quant_tensor, InFlexData(), scale


def _split_layout_kwargs(layout_spec):
    """Normalise a triton_kernels layout factory result to ``(layout, kwargs)``."""
    if isinstance(layout_spec, tuple):
        layout_cls, kwargs = layout_spec
        return layout_cls, dict(kwargs)
    return layout_spec, {}


def convert_v4_weights_to_triton_kernels(
    w13: torch.Tensor,        # [E, 2*N_int, K//2] int8 packed FP4
    w13_scale: torch.Tensor,  # [E, 2*N_int, K//group] float8_e8m0fnu (or uint8)
    w2: torch.Tensor,         # [E, K, N_int//2] int8 packed FP4
    w2_scale: torch.Tensor,   # [E, K, N_int//group] float8_e8m0fnu
    *,
    num_warps: int = 4,
) -> Tuple:
    """Wrap raw V4 MXFP4 weights in ``triton_kernels`` layout.

    On every capability outside the TRT-LLM FP4 whitelist this is a free
    view: ``StridedLayout`` keeps the checkpoint layout, so
    ``convert_layout`` does not copy and the returned tensors alias the
    caller's storage. That is what the kt layerwise prefill manager relies
    on: it re-fills the raw slot in place and only refreshes the E8M0 scales.

    Returns:
        (w13_swiz, w13_pcg, w2_swiz, w2_pcg)
        where w13/w2 are ``triton_kernels.Tensor`` (FP4 layout) and
        pcg are ``triton_kernels.matmul_ogs.PrecisionConfig``.
    """
    _ensure_triton_kernels()
    from triton_kernels.matmul_ogs import FlexCtx, PrecisionConfig

    _patch_strided_mxfp()

    # Wrap raw scale as float8_e8m0fnu if it came in as uint8/float32.
    if w13_scale.dtype != torch.float8_e8m0fnu:
        if w13_scale.dtype == torch.uint8:
            w13_scale = w13_scale.view(torch.float8_e8m0fnu)
        elif w13_scale.dtype == torch.float32:
            w13_scale = w13_scale.to(torch.float8_e8m0fnu)
    if w2_scale.dtype != torch.float8_e8m0fnu:
        if w2_scale.dtype == torch.uint8:
            w2_scale = w2_scale.view(torch.float8_e8m0fnu)
        elif w2_scale.dtype == torch.float32:
            w2_scale = w2_scale.to(torch.float8_e8m0fnu)

    # The packed FP4 weight is stored as int8 in safetensors; the matmul_ogs
    # kernel asserts the underlying torch dtype is uint8 (or fp8). View
    # without copy.
    if w13.dtype != torch.uint8:
        w13 = w13.view(torch.uint8)
    if w2.dtype != torch.uint8:
        w2 = w2.view(torch.uint8)

    if _use_strided_layout():
        # Non-trtllm-whitelist capability: bypass Blackwell DC swizzle (which
        # needs Hopper TMA / cluster shared mem) and use StridedLayout +
        # simulated MXFP non-persistent kernel.
        w13_swiz, w13_flex, w13_scale_swiz = _swizzle_mxfp4_strided(w13, w13_scale)
        w2_swiz, w2_flex, w2_scale_swiz = _swizzle_mxfp4_strided(w2, w2_scale)
    else:
        # SM_100 (cap=(10,0)): use the upstream swizzle. Reached only via the
        # SGLANG_V4_USE_TRITON_KERNELS=1 force-override; the default dispatch
        # routes this capability to the trtllm path. The helper used to live in
        # sglang.srt.layers.quantization.mxfp4, which the target tree removed;
        # keep the minimal port local to this runner.
        w13_swiz, w13_flex, w13_scale_swiz = _swizzle_mxfp4_native(
            w13, w13_scale, num_warps
        )
        w2_swiz, w2_flex, w2_scale_swiz = _swizzle_mxfp4_native(
            w2, w2_scale, num_warps
        )

    w13_pcg = PrecisionConfig(
        weight_scale=w13_scale_swiz,
        flex_ctx=FlexCtx(rhs_data=w13_flex),
    )
    w2_pcg = PrecisionConfig(
        weight_scale=w2_scale_swiz,
        flex_ctx=FlexCtx(rhs_data=w2_flex),
    )

    return w13_swiz, w13_pcg, w2_swiz, w2_pcg


# -----------------------------------------------------------------------------
# Apply: V4-Flash MoE forward via matmul_ogs
# -----------------------------------------------------------------------------


def apply_v4_triton_kernels_moe(
    *,
    hidden_states: torch.Tensor,    # [M, K] bf16
    w13_swiz,                        # triton_kernels.Tensor (FP4) [E, 2*N, K]
    w13_pcg,                         # PrecisionConfig
    w2_swiz,                         # triton_kernels.Tensor (FP4) [E, N, K]
    w2_pcg,                          # PrecisionConfig
    topk_weights: torch.Tensor,     # [M, n_topk] bf16/float
    topk_ids: torch.Tensor,         # [M, n_topk] int
    intermediate_size: int,         # per-partition N
    num_experts: int,
    routed_scaling_factor: float = 1.0,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    """Run V4 sparse MoE through ``triton_kernels.matmul_ogs``.

    Deterministic across runs (no atomic-add reduction order issues) and
    byte-level reproducible under same input.

    Activation: silu_and_mul (V4 default), applied between the two GEMMs.

    ``swiglu_limit`` (DSV4 2604B): if not None, applies the same gate/up
    asymmetric clamp the trtllm path's ``gemm1_clamp_limit`` and the
    deep_gemm path's ``_apply_swiglu_limit`` use, on the gemm1 output before
    silu_and_mul:
        gate = clamp(gate, max=limit)            # one-sided
        up   = clamp(up, min=-limit, max=limit)  # symmetric

    Origin: sglang 本身 (matches ``moe_runner/deep_gemm.py:_apply_swiglu_limit``).
    """
    _ensure_triton_kernels()
    from triton_kernels.matmul_ogs import matmul_ogs
    from sgl_kernel import silu_and_mul

    # Refresh strided-layout patch (cheap idempotent guard) in case apply
    # runs in a process where target_info was re-imported.
    _patch_strided_mxfp()

    M, K = hidden_states.shape
    N = intermediate_size

    # Build routing data from sglang topk -> triton_kernels (RoutingData,
    # GatherIndx, ScatterIndx). Note: this rebuilds per-call. Cheap
    # (O(M * n_topk)) compared to the gemms themselves.
    routing_data, gather_indx, scatter_indx = _make_routing_data_v4(
        topk_ids, topk_weights, num_experts
    )

    # gemm1: hidden_states (M, K) @ w13 -> (M*topk, 2*N) bf16
    intermediate1 = matmul_ogs(
        hidden_states,
        w13_swiz,
        None,  # bias
        routing_data,
        gather_indx=gather_indx,
        precision_config=w13_pcg,
    )
    # intermediate1 shape: [M*topk, 2*N]; layout = [gate, up] along last dim.
    # We skipped reorder_w1w3_to_w3w1 for this path so the natural [w1, w3]
    # = [gate, up] order from the checkpoint is preserved.
    if swiglu_limit is not None:
        # 2604B asymmetric SwiGLU clamp. View slices and clamp_ in place to
        # avoid chunk+cat copy; safe because intermediate1 is a fresh
        # matmul_ogs output, not a cached buffer.
        N_int = intermediate1.shape[-1] // 2
        intermediate1[..., :N_int].clamp_(max=swiglu_limit)
        intermediate1[..., N_int:].clamp_(min=-swiglu_limit, max=swiglu_limit)
    M_topk = intermediate1.shape[0]
    intermediate2 = torch.empty(
        (M_topk, N), device=hidden_states.device, dtype=hidden_states.dtype
    )
    silu_and_mul(intermediate1.view(-1, 2 * N), intermediate2)

    # gemm2: (M*topk, N) @ w2 -> (M, K), with gammas=topk_weights for combine
    output = matmul_ogs(
        intermediate2,
        w2_swiz,
        None,
        routing_data,
        scatter_indx=scatter_indx,
        precision_config=w2_pcg,
        gammas=routing_data.gate_scal,
    )

    # routed_scaling_factor is NOT applied here; the caller
    # (mxfp4_deepseek.apply / the kt wrapper's model-side post scale) handles
    # it to stay consistent with the trtllm path.

    return output
