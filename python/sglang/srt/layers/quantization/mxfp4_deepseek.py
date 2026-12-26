"""DeepSeek-V4.1 MXFP4 routed experts for mixed CPU/GPU expert placement.

Port of the kt-sglang fork's ``mxfp4_deepseek.py`` onto the 0.5.23
quantization / MoE APIs.  The fork owned the whole MXFP4 expert pipeline in one
method (weight layout plus every GPU kernel).  0.5.23 already ships the GPU
kernels as separate methods, so this module owns the *weight layout* and the
capability dispatch, and borrows the kernels from the backend that the
capability selects:

* SM100 (B200)  -> ``Mxfp4FlashinferTrtllmMoEMethod`` (FlashInfer TRT-LLM FP4)
* SM89 / SM120  -> ``Mxfp4MarlinMoEMethod`` (in-tree MXFP4 Marlin)
* anything else -> the fork's ``triton_kernels`` / ``matmul_ogs`` fallback,
  which has no 0.5.23 counterpart yet (port plan M3), so it raises

The one case that must never reach a kernel is the ktransformers CPU-expert
offload with ``--kt-num-gpu-experts=0``: every routed expert lives in kt-kernel
on the host, so this method only has to be *inert* -- ``create_weights``
allocates nothing, ``process_weights_after_loading`` returns without touching
the device and ``apply`` yields zeros for the kt wrapper to add the CPU result
to.  That is what makes the SM86 (A6000) target work: the same method is a
no-op there instead of trying to run NVFP4/MXFP4 kernels an Ampere part cannot
execute.

Selection lives in :func:`maybe_wrap_deepseek_mxfp4`, called lazily from
``Fp8Config.get_quant_method`` so ``fp8.py`` never imports this module at
import time (no circular import, no CUDA-only imports on CPU hosts).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import torch
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput

logger = logging.getLogger(__name__)

# MXFP4 (OCP) block size: one E8M0 scale per 32 packed FP4 values.
_FP4_BLOCK_K = 32

# Capabilities for which FlashInfer ships a working TRT-LLM FP4 MoE binary.
# flashinfer 0.6.9 only includes sm100f; keep in sync with the fork.
_TRTLLM_FP4_CAPS = {(10, 0)}
# Capabilities the fork drives through MXFP4 Marlin.
_MARLIN_MXFP4_CAPS = {(8, 9), (12, 0)}
# Capabilities on which 0.5.23 already runs DeepSeek-V4 FP4 experts with its own
# FlashInfer backend (CUTLASS on SM90/SM120, TRT-LLM on SM100).
_TREE_FLASHINFER_MXFP4_CAPS = {(9, 0), (10, 0), (12, 0)}

# Backend identifiers returned by :func:`select_mxfp4_backend`.
TRTLLM = "trtllm"
MARLIN = "marlin"
TRITON_KERNELS = "triton_kernels"
# SM86 with no GPU experts and no kt GPU-prefill threshold: keep the fork's
# all-CPU behaviour (the method stays inert). Either `--kt-num-gpu-experts N > 0`
# (static hybrid split) or `--kt-gpu-prefill-token-threshold > 0` (layerwise
# full-GPU prefill) opts into the portable triton_kernels runner.
CPU_ONLY = "cpu_only"

_selection_logged = False
_noop_logged: set = set()


# ---------------------------------------------------------------------------
# Environment probes (module functions so tests can monkeypatch them)
# ---------------------------------------------------------------------------


def _device_capability() -> Optional[Tuple[int, int]]:
    """(major, minor) of the current CUDA device, or ``None`` without a GPU."""
    if not torch.cuda.is_available():
        return None
    from sglang.srt.utils import get_device_capability

    major, minor = get_device_capability()
    if major is None or minor is None:
        return None
    return (int(major), int(minor))


def _hf_config():
    """The checkpoint's HF config, or ``None`` when none is published yet."""
    try:
        from sglang.srt.runtime_context import process_model_config

        return process_model_config().hf_config
    except Exception:
        return None


def _kt_offload_state() -> Tuple[bool, bool]:
    """``(kt CPU-expert offload configured, every expert stays on the CPU)``."""
    try:
        from sglang.srt.runtime_context import get_exec

        moe = get_exec().moe
        active = moe.kt_weight_path is not None
        zero_gpu_experts = int(moe.kt_num_gpu_experts or 0) == 0 and not int(
            moe.kt_gpu_experts_ratio or 0
        )
        return active, zero_gpu_experts
    except Exception:
        return False, False


def _quantization_config_dict(hf_config) -> dict:
    quant = getattr(hf_config, "quantization_config", None) if hf_config else None
    return quant if isinstance(quant, dict) else {}


def _checkpoint_experts_are_fp4(quant_config) -> bool:
    """Whether the *routed experts* are MXFP4 in this checkpoint."""
    if quant_config is not None and getattr(quant_config, "is_fp4_experts", False):
        return True
    quant = _quantization_config_dict(_hf_config())
    # ``expert_dtype`` is the fork's marker, ``routed_experts_quant_method`` the
    # one ModelConfig.is_fp4_experts derives from; accept either.
    expert_dtype = str(quant.get("expert_dtype") or "").lower()
    routed_method = str(quant.get("routed_experts_quant_method") or "").lower()
    return expert_dtype in ("fp4", "mxfp4") or routed_method == "mxfp4"


def _tree_runs_fp4_experts(capability: Optional[Tuple[int, int]]) -> bool:
    """Whether 0.5.23's own DeepSeek-V4 FP4 backend serves this capability."""
    try:
        from sglang.srt.layers.moe.utils import get_moe_runner_backend

        backend = get_moe_runner_backend()
    except Exception:
        return False
    if backend.is_flashinfer_mxfp4():
        return capability in _TREE_FLASHINFER_MXFP4_CAPS
    return backend.is_marlin() or backend.is_humming()


def _is_deepseek_v41(quant_config) -> bool:
    hf_config = _hf_config()
    if hf_config is None:
        # No config published (unit tests / very early init): fall back to the
        # flag the model loader stamps on the quant config for DSV4 ckpts.
        return bool(getattr(quant_config, "is_dsv4_fp4_experts", False))
    return getattr(hf_config, "model_type", None) == "deepseek_v41"


# ---------------------------------------------------------------------------
# Capability dispatch
# ---------------------------------------------------------------------------


def _triton_kernels_env() -> str:
    """``""`` (auto), ``"1"`` (force) or ``"0"`` (never) -- fork's env override."""
    return str(envs.SGLANG_V4_USE_TRITON_KERNELS.get() or "").strip().lower()


def _kt_gpu_prefill_threshold() -> int:
    """``--kt-gpu-prefill-token-threshold`` for this run (0 = never layerwise).

    Read lazily from the runtime context so unit tests (no context) and
    non-kt runs see 0 without importing anything heavy.
    """
    try:
        from sglang.srt.runtime_context import get_exec

        return int(get_exec().moe.kt_gpu_prefill_token_threshold or 0)
    except Exception:
        return 0


def _triton_kernels_available() -> bool:
    """Whether the ported MXFP4 ``matmul_ogs`` runner can be imported."""
    try:
        from sglang.srt.layers.quantization.v4_triton_kernels_moe import (
            triton_kernels_available,
        )

        return bool(triton_kernels_available())
    except Exception:
        return False


def select_mxfp4_backend(
    capability: Optional[Tuple[int, int]],
    threshold: Optional[int] = None,
    num_gpu_experts: int = 0,
) -> str:
    """Pick the GPU backend for MXFP4 routed experts (fork dispatch, ported).

    Default: SM89/SM120 -> Marlin, SM100 -> TRT-LLM, everything else -> the
    portable ``triton_kernels`` fallback.  ``SGLANG_V4_USE_TRITON_KERNELS``
    overrides it: ``"1"`` forces ``triton_kernels``, ``"0"`` forces TRT-LLM
    (used as a diagnostic exit so the underlying error stays visible).

    SM86 (the A6000 target) has no MXFP4 GPU kernel at all, so it is the one
    capability whose selection depends on an explicit opt-in:

    * ``--kt-gpu-prefill-token-threshold > 0`` -- the ported
      ``triton_kernels`` layerwise prefill runner;
    * ``--kt-num-gpu-experts N > 0`` -- the static hybrid split (N experts
      permanently resident on the GPU, the rest in kt-kernel on the CPU).

    With neither, the run keeps the fork's all-CPU behaviour (``CPU_ONLY``), so
    decode is never moved onto an unsupported kernel by accident.
    """
    if threshold is None:
        threshold = _kt_gpu_prefill_threshold()
    mode = _triton_kernels_env()
    if mode == "1":
        return TRITON_KERNELS
    force_trtllm = mode == "0"
    if not force_trtllm and capability in _MARLIN_MXFP4_CAPS:
        return MARLIN
    if capability in _TRTLLM_FP4_CAPS or force_trtllm:
        return TRTLLM
    if capability == (8, 6) and not force_trtllm:
        hybrid = int(num_gpu_experts or 0) > 0
        return TRITON_KERNELS if (threshold > 0 or hybrid) else CPU_ONLY
    return TRITON_KERNELS


def _format_capability(capability: Optional[Tuple[int, int]]) -> str:
    if capability is None:
        return "no CUDA device"
    return f"SM{capability[0]}{capability[1]}"


def _missing_triton_kernels_error(
    capability: Optional[Tuple[int, int]], num_gpu_experts: int
) -> NotImplementedError:
    return NotImplementedError(
        f"DeepSeek-V4 MXFP4 routed experts: {num_gpu_experts} GPU-resident "
        f"expert(s) on {_format_capability(capability)} need the portable "
        "triton_kernels (matmul_ogs) MoE runner. SM86 has no MXFP4 GPU kernel "
        "of its own; enable the ported runner with --kt-num-gpu-experts N > 0 "
        "(static hybrid split), --kt-gpu-prefill-token-threshold > 0 (layerwise "
        "prefill) or SGLANG_V4_USE_TRITON_KERNELS=1. Without any, run with "
        "--kt-num-gpu-experts=0 to keep every expert in kt-kernel on the CPU."
    )


def _missing_marlin_error(
    capability: Optional[Tuple[int, int]], num_gpu_experts: int
) -> NotImplementedError:
    return NotImplementedError(
        f"DeepSeek-V4 MXFP4 routed experts: {num_gpu_experts} GPU-resident "
        f"expert(s) on {_format_capability(capability)} need the fork's "
        "v4_marlin_moe runner (prepare_v4_mxfp4_marlin / apply_v4_marlin_moe). "
        "0.5.23's Mxfp4MarlinMoEMethod only supports SM90/SM120, and that "
        "runner is not ported yet (port plan M3). Run with "
        "--kt-num-gpu-experts=0 to keep every expert in kt-kernel on the CPU."
    )


# ---------------------------------------------------------------------------
# Selection hook
# ---------------------------------------------------------------------------


def should_own_dsv41_fp4_experts(quant_config, prefix: str = "") -> bool:
    """Whether this process should route the layer to ``DeepSeekMxfp4MoEMethod``.

    Exact condition:

    * the checkpoint's routed experts are MXFP4 (``Fp8Config.is_fp4_experts``,
      or the HF ``quantization_config`` marks ``expert_dtype``/``
      routed_experts_quant_method`` as fp4/mxfp4), **and**
    * ``hf_config.model_type == "deepseek_v41"``, **and**
    * the kt CPU-expert offload is configured (``--kt-weight-path``), **and**
    * either every expert stays on the CPU (``--kt-num-gpu-experts`` 0/unset
      without ``--kt-gpu-experts-ratio``), or 0.5.23 has no own DeepSeek-V4 FP4
      backend for this capability (so leaving the layer to the tree would mean
      running FP4 experts with no kernel).

    Non-kt runs and the H200/SM90 + B200/SM100 GPU-expert runs keep whatever
    ``Fp8Config.get_quant_method`` returned before this hook existed.
    """
    if not _checkpoint_experts_are_fp4(quant_config):
        return False
    # The kt CPU-expert offload is the only consumer of this method; check it
    # before touching the (memoized but still heavier) model config.
    kt_active, kt_zero_gpu_experts = _kt_offload_state()
    if not kt_active:
        return False
    if not _is_deepseek_v41(quant_config):
        return False
    if kt_zero_gpu_experts:
        return True
    return not _tree_runs_fp4_experts(_device_capability())


def maybe_wrap_deepseek_mxfp4(fp8_method, quant_config, prefix: str):
    """Return a :class:`DeepSeekMxfp4MoEMethod` when the kt path owns the layer.

    ``None`` means "keep the method the caller already built".
    """
    global _selection_logged
    if not should_own_dsv41_fp4_experts(quant_config, prefix):
        return None
    if not _selection_logged:
        _selection_logged = True
        capability = _device_capability()
        _, kt_zero_gpu_experts = _kt_offload_state()
        # The real backend is resolved per layer from that layer's GPU-expert
        # count; this diagnostic uses 1 as "some experts" so SM86 reports the
        # triton_kernels runner for a hybrid run instead of cpu_only.
        log_info_on_rank0(
            logger,
            "DeepSeek-V4.1 MXFP4 routed experts: kt CPU-expert offload owns the "
            f"MoE layers (capability={_format_capability(capability)}, "
            f"gpu_experts={'0' if kt_zero_gpu_experts else '>0'}, "
            f"backend={select_mxfp4_backend(capability, num_gpu_experts=0 if kt_zero_gpu_experts else 1)}).",
        )
    return DeepSeekMxfp4MoEMethod(fp8_method, prefix=prefix)


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------


class DeepSeekMxfp4MoEMethod:
    """MXFP4 routed experts for DeepSeek-V4.1 (packed E2M1 nibbles).

    Weight layout (identical to the fork and to the in-tree MXFP4 methods):
    ``w13_weight`` int8 ``[E, 2I, H/2]``, ``w13_weight_scale_inv`` (E8M0
    stored, FP32 staged) ``[E, 2I, H/32]``, ``w2_weight`` int8
    ``[E, H, I/2]``, ``w2_weight_scale_inv`` ``[E, H, I/32]``.

    ``num_gpu_experts`` is mutable on purpose: ``KTEPWrapperMethod`` stamps the
    number of experts it keeps on the GPU onto the wrapped method, and
    ``create_weights`` is then called with that count (0 for an all-CPU run).
    """

    # Tag read by ``quant_method_registry.is_wrapped_method``. This method is
    # selected directly by ``Fp8Config.get_quant_method`` and reaches FusedMoE
    # as the base gpu_method (it is deliberately not registered as a registry
    # wrapper, which would double-wrap it); KT then wraps it at priority 20.
    _quant_wrapper_id = "mxfp4_deepseek"
    # The backends this method defers to fold the routed scaling factor into the
    # Top-K weights; match them so the Top-K output is scaled exactly once.
    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, fp8_method, prefix: str = ""):
        self._fp8 = fp8_method
        self.prefix = prefix
        # -1: unwrapped (use the layer's local expert count). 0: all experts on
        # the CPU (kt wrapper with --kt-num-gpu-experts=0).
        self.num_gpu_experts = -1
        self.moe_runner_config: Optional[MoeRunnerConfig] = None
        self._delegate = None
        self._backend: Optional[str] = None

    # -- weights ---------------------------------------------------------

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        if num_experts is None:
            # KTEPWrapperMethod passes its resolved GPU-expert count; None means
            # --kt-num-gpu-experts / --kt-gpu-experts-ratio were never resolved.
            raise ValueError(
                "DeepSeek-V4 MXFP4 experts need the GPU-resident expert count; "
                "resolve --kt-num-gpu-experts (or --kt-gpu-experts-ratio) before "
                "building the MoE layer."
            )
        num_experts = int(num_experts)
        layer._dsv4_mxfp4_num_gpu_experts = num_experts
        layer._dsv4_mxfp4_backend = None
        # The kt layerwise GPU prefill manager owns the full-expert image on a
        # separate shadow layer; on an all-CPU layout (num_experts == 0) the
        # runtime layer has no w13/w2 attributes for the wrapper's
        # `_full_gpu_fallback_supported` probe to find. Stamp the resolved
        # backend capability so kt_ep_wrapper can enable the manager (SM86 +
        # triton_kernels) without inventing zero-length parameters.
        capability = _device_capability()
        threshold = _kt_gpu_prefill_threshold()
        prefill_backend = select_mxfp4_backend(capability, threshold)
        if (
            num_experts == 0
            and threshold > 0
            and prefill_backend == TRITON_KERNELS
            and _triton_kernels_available()
        ):
            layer._dsv4_mxfp4_prefill_backend = TRITON_KERNELS
            layer._dsv4_mxfp4_prefill_capable = True
        if num_experts == 0:
            # kt all-CPU run: no GPU-resident expert exists, so allocate no
            # expert tensor at all. A zero-length [0, ...] parameter would be
            # indexed by expert id by every loader and break on the first
            # checkpoint tensor; an absent parameter leaves the kt wrapper's
            # CPU weight path as the only writer.
            layer._dsv4_mxfp4_no_gpu_experts = True
            if not _noop_logged:
                _noop_logged.add("<all>")
                log_info_on_rank0(
                    logger,
                    "DeepSeek-V4.1 MXFP4 routed experts: all routed-expert "
                    f"layers use 0 GPU experts (first: {self.prefix or '<layer>'}); "
                    "kt-kernel keeps every expert on the CPU, no GPU weights are "
                    "allocated. Per-layer messages suppressed.",
                )
            return

        if hidden_size % 2 or intermediate_size_per_partition % 2:
            raise ValueError(
                "DeepSeek-V4 MXFP4 experts need even hidden/intermediate sizes "
                f"(got hidden={hidden_size}, "
                f"intermediate={intermediate_size_per_partition})."
            )
        if (
            hidden_size % _FP4_BLOCK_K
            or intermediate_size_per_partition % _FP4_BLOCK_K
        ):
            raise ValueError(
                "DeepSeek-V4 MXFP4 experts need hidden and intermediate sizes "
                f"divisible by {_FP4_BLOCK_K} (one E8M0 scale per block); got "
                f"hidden={hidden_size}, "
                f"intermediate={intermediate_size_per_partition}."
            )

        w13_weight = Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // 2,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        w2_weight = Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // 2,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # Scales are staged as FP32 and narrowed to E8M0 by the backend that
        # prepares the weights after loading (fork behaviour).
        w13_weight_scale = Parameter(
            torch.ones(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // _FP4_BLOCK_K,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        w2_weight_scale = Parameter(
            torch.ones(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // _FP4_BLOCK_K,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        w13_weight_scale.format_ue8m0 = False
        w2_weight_scale.format_ue8m0 = False
        scale_attrs = dict(extra_weight_attrs)
        scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.BLOCK.value
        layer.register_parameter("w13_weight_scale_inv", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, scale_attrs)
        layer.register_parameter("w2_weight_scale_inv", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, scale_attrs)

    # -- runner ----------------------------------------------------------

    def create_moe_runner(self, layer: Module, moe_runner_config: MoeRunnerConfig):
        self.moe_runner_config = moe_runner_config
        # The backends below launch their kernels directly (like the in-tree
        # MXFP4 methods), so there is no MoeRunner of our own -- but FusedMoE
        # still reads `.runner` off the quant method.
        self.runner = None
        self._delegate = None
        self._backend = None
        if self._local_gpu_experts(layer) <= 0 or self._gpu_moe_bypassed():
            return
        capability = _device_capability()
        backend = select_mxfp4_backend(
            capability, num_gpu_experts=self._local_gpu_experts(layer)
        )
        self._backend = backend
        layer._dsv4_mxfp4_backend = backend
        if backend == TRITON_KERNELS:
            # The ported matmul_ogs runner reads its weights off the layer
            # (`_v4_tk_*`), like the fork's single-method implementation, so
            # there is no delegate to build. `process_weights_after_loading`
            # runs the conversion.
            return
        try:
            self._delegate = self._build_delegate(layer, self._backend, capability)
        except NotImplementedError as exc:
            # Report the missing runner from process_weights_after_loading, so a
            # CPU-only layer (0 GPU experts) never trips over it.
            logger.warning("DeepSeek-V4 MXFP4 backend unavailable: %s", exc)

    def get_moe_runner_backend(self, layer):
        if self._delegate is not None:
            return self._delegate.get_moe_runner_backend(layer)
        return None

    def get_moe_routing_method_type(self, layer: Module, requested_method):
        if self._delegate is not None:
            return self._delegate.get_moe_routing_method_type(layer, requested_method)
        return requested_method

    # -- post-load -------------------------------------------------------

    def process_weights_after_loading(self, layer: Module) -> None:
        num_gpu_experts = self._local_gpu_experts(layer)
        if num_gpu_experts <= 0 or not hasattr(layer, "w13_weight"):
            # kt all-CPU (or GPU MoE explicitly bypassed): nothing to prepare and
            # nothing to run on the device. This must be safe on every
            # capability, including SM86 where no MXFP4 expert kernel exists.
            layer._dsv4_mxfp4_backend = "cpu_only"
            if not _noop_logged:
                _noop_logged.add("<all>")
                log_info_on_rank0(
                    logger,
                    "DeepSeek-V4.1 MXFP4 routed experts: no GPU experts to "
                    f"prepare on any layer (first: {self.prefix or '<layer>'}, "
                    f"{_format_capability(_device_capability())}); skipping the "
                    "GPU weight preparation. Per-layer messages suppressed.",
                )
            return

        capability = _device_capability()
        backend = select_mxfp4_backend(
            capability, num_gpu_experts=self._local_gpu_experts(layer)
        )
        self._backend = backend
        layer._dsv4_mxfp4_backend = backend
        if backend == TRITON_KERNELS:
            # SM86 layerwise prefill / SGLANG_V4_USE_TRITON_KERNELS=1: the
            # portable matmul_ogs runner lives on the layer (`_v4_tk_*`), no
            # delegate object. Raw flat weights are kept when the kt GPU
            # prefill threshold is set, because the layerwise manager fills
            # them on its shadow gpu_layer.
            self._prepare_triton_kernels_weights(layer)
            return
        if backend == CPU_ONLY:
            raise _missing_triton_kernels_error(capability, num_gpu_experts)
        self._delegate = self._build_delegate(layer, backend, capability)
        self._delegate.process_weights_after_loading(layer)

    # -- inference -------------------------------------------------------

    def apply(self, layer: Module, dispatch_output: DispatchOutput) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        if self._local_gpu_experts(layer) <= 0 or self._gpu_moe_bypassed():
            # No local GPU expert: the kt wrapper adds the kt-kernel CPU result
            # to this zero tensor. Touch no routing/kernel state here -- the
            # masked Top-K ids of a 0-GPU-expert layer are all -1.
            return StandardCombineInput(
                hidden_states=torch.zeros_like(dispatch_output.hidden_states)
            )

        if getattr(layer, "_v4_tk_path", False):
            # Fork's V4 triton_kernels path. The kt layerwise prefill manager
            # binds a slot's prepared `_v4_tk_*` tensors on its shadow gpu_layer
            # and calls back into this method, so the weights must come from
            # the layer attributes, not from `self._delegate`.
            return self._apply_triton_kernels(layer, dispatch_output)

        if self._delegate is None:
            capability = _device_capability()
            self._backend = select_mxfp4_backend(
                capability,
                num_gpu_experts=self._local_gpu_experts(layer),
            )
            self._delegate = self._build_delegate(layer, self._backend, capability)
            if self._delegate is None:
                raise RuntimeError(
                    "DeepSeek-V4 MXFP4 triton_kernels backend selected but the "
                    "layer has no prepared `_v4_tk_path` weights"
                )
        return self._delegate.apply(layer, dispatch_output)

    # -- triton_kernels (portable MXFP4 GPU MoE) -------------------------

    def _prepare_triton_kernels_weights(self, layer: Module) -> None:
        """Convert raw MXFP4 weights into the matmul_ogs layout on ``layer``.

        Port of the fork's ``process_weights_after_loading`` triton_kernels
        branch. On SM86 the swizzle is a free view (see
        ``v4_triton_kernels_moe.convert_v4_weights_to_triton_kernels``), so the
        only real work is narrowing the FP32-staged scales to E8M0.
        """
        from sglang.srt.layers.quantization.v4_triton_kernels_moe import (
            convert_v4_weights_to_triton_kernels,
        )

        if not _triton_kernels_available():
            raise NotImplementedError(
                "DeepSeek-V4 MXFP4 triton_kernels runner is unavailable: the "
                "matmul_ogs dependency could not be imported (see "
                "sglang/srt/layers/quantization/_triton_kernels_legacy)."
            )

        w13_raw = layer.w13_weight.data
        w2_raw = layer.w2_weight.data
        w13_scale_raw = layer.w13_weight_scale_inv.data
        w2_scale_raw = layer.w2_weight_scale_inv.data

        if w13_scale_raw.dtype == torch.float32:
            w13_scale_raw = w13_scale_raw.to(torch.float8_e8m0fnu)
            w2_scale_raw = w2_scale_raw.to(torch.float8_e8m0fnu)

        hidden_size = w13_raw.shape[2] * 2
        intermediate_size = w2_raw.shape[2] * 2
        log_info_on_rank0(
            logger,
            "[v4-triton-kernels] Preparing V4 MXFP4 weights for matmul_ogs "
            f"(layer: {self.prefix or '<layer>'}, hidden_size={hidden_size}, "
            f"intermediate_size={intermediate_size}, "
            f"experts={w13_raw.shape[0]})...",
        )
        w13_swiz, w13_pcg, w2_swiz, w2_pcg = convert_v4_weights_to_triton_kernels(
            w13_raw, w13_scale_raw, w2_raw, w2_scale_raw
        )

        # The kt layerwise prefill manager needs the raw flat attributes to
        # fill its shadow gpu_layer slot, so keep them when the threshold is
        # set (fork parity).
        if _kt_gpu_prefill_threshold() <= 0:
            del layer.w13_weight
            del layer.w2_weight
            del layer.w13_weight_scale_inv
            del layer.w2_weight_scale_inv

        layer._v4_tk_w13 = w13_swiz
        layer._v4_tk_w13_pcg = w13_pcg
        layer._v4_tk_w2 = w2_swiz
        layer._v4_tk_w2_pcg = w2_pcg
        layer._v4_tk_intermediate_size = intermediate_size
        layer._v4_tk_num_experts = w13_raw.shape[0]
        layer._v4_tk_path = True

    def _apply_triton_kernels(self, layer: Module, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker
        from sglang.srt.layers.quantization.v4_triton_kernels_moe import (
            apply_v4_triton_kernels_moe,
        )

        topk_output = dispatch_output.topk_output
        if TopKOutputChecker.format_is_standard(
            topk_output
        ) or TopKOutputChecker.format_is_hash(topk_output):
            topk_ids = topk_output.topk_ids
            topk_weights = topk_output.topk_weights
        else:
            raise NotImplementedError(
                "triton_kernels V4 path: unsupported topk format "
                f"{topk_output.format}"
            )

        # Single-GPU/TP1: the layerwise manager's shadow layer already holds
        # every global expert, so topk ids are used as-is. Keep the fork's
        # local-expert offset for a partitioned layout.
        local_expert_offset = int(getattr(layer, "moe_ep_rank", 0) or 0) * int(
            getattr(layer, "num_local_experts", 0) or 0
        )
        if local_expert_offset:
            topk_ids = torch.where(
                topk_ids >= 0, topk_ids + local_expert_offset, topk_ids
            )

        output = apply_v4_triton_kernels_moe(
            hidden_states=dispatch_output.hidden_states,
            w13_swiz=layer._v4_tk_w13,
            w13_pcg=layer._v4_tk_w13_pcg,
            w2_swiz=layer._v4_tk_w2,
            w2_pcg=layer._v4_tk_w2_pcg,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            intermediate_size=layer._v4_tk_intermediate_size,
            num_experts=layer._v4_tk_num_experts,
            routed_scaling_factor=1.0,
            swiglu_limit=getattr(self.moe_runner_config, "swiglu_limit", None),
        )
        # routed_scaling_factor is applied once by the model
        # (`post_moe_routed_scale_factor` for the kt wrapper), like the CPU
        # kernel; never multiply here.
        return StandardCombineInput(hidden_states=output)

    # -- helpers ---------------------------------------------------------

    def _local_gpu_experts(self, layer: Module) -> int:
        """GPU-resident expert count for this layer (0 for an all-CPU run)."""
        if self.num_gpu_experts is not None and int(self.num_gpu_experts) >= 0:
            return int(self.num_gpu_experts)
        if self.moe_runner_config is not None:
            num_local = getattr(self.moe_runner_config, "num_local_experts", None)
            if num_local is not None:
                return int(num_local)
        return int(getattr(layer, "num_local_experts", 0) or 0)

    @staticmethod
    def _gpu_moe_bypassed() -> bool:
        return bool(envs.SGLANG_KT_BYPASS_GPU_MOE.get())

    def _build_delegate(
        self, layer: Module, backend: str, capability: Optional[Tuple[int, int]]
    ):
        """Instantiate and set up the GPU backend that will run the experts."""
        num_gpu_experts = self._local_gpu_experts(layer)
        if backend == TRITON_KERNELS:
            # Handled inline on the layer (`_v4_tk_*`), no delegate object.
            return None
        if backend == CPU_ONLY:
            raise _missing_triton_kernels_error(capability, num_gpu_experts)
        if backend == MARLIN and capability != (12, 0):
            # 0.5.23's Mxfp4MarlinMoEMethod guards on SM90/SM120; the fork's
            # SM89 Marlin MoE lives in v4_marlin_moe.py (not ported yet).
            raise _missing_marlin_error(capability, num_gpu_experts)

        if backend == TRTLLM:
            from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
                Mxfp4FlashinferTrtllmMoEMethod,
            )

            delegate = Mxfp4FlashinferTrtllmMoEMethod(self._fp8, prefix=self.prefix)
        else:
            from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
                Mxfp4MarlinMoEMethod,
            )

            delegate = Mxfp4MarlinMoEMethod(self._fp8, prefix=self.prefix)
        delegate.create_moe_runner(layer, self.moe_runner_config)
        return delegate
