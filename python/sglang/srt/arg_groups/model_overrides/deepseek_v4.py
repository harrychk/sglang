"""Config-time override declarations for deepseek_v4."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    model_config_of,
    register_dspark_dp_a2a_backends,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_flashinfer_available

logger = logging.getLogger(__name__)

register_dspark_dp_a2a_backends(
    "DeepseekV4ForCausalLM", ("none", "megamoe", "mori", "deepep")
)

# The compressed-KV pool's page; its C128 sub-pool hardcodes 256-token pages.
DSV4_PAGE_SIZE = 256
# Used when --swa-full-tokens-ratio is at its default and cap mode is unusable.
DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO = 0.1


def kt_disables_shared_experts_fusion(
    kt_weight_path: Any,
    disable_shared_experts_fusion: bool,
) -> bool:
    """Whether kt CPU-expert offload still needs shared-expert fusion disabled.

    The kt wrapper splits every expert between the GPU and the CPU expert
    kernel; a fused shared expert is appended to the routed weight tensor and
    would be offloaded with it, so the fork forces
    ``--disable-shared-experts-fusion`` when ``--kt-weight-path`` is set. An
    already-set flag (the user's explicit choice) is left untouched.
    """
    return kt_weight_path is not None and not disable_shared_experts_fusion


def resolve_legacy_engram_env(server_args: Any) -> None:
    """Forward the pre---engram-config DeepSeek-V4.1 Engram env switches.

    Main replaced ``SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE``,
    ``SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT`` and
    ``SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS`` with ``--engram-config`` and rejects
    the old names at startup. The fork's launch commands still set them, so
    translate them into the new config; ``--engram-config`` wins when both are
    given. Must run before ``apply_deepseek_v4_defaults`` resolves the config.
    """
    cfg = resolving_view(server_args)
    if model_config_of(server_args).hf_config.model_type != "deepseek_v41":
        return
    host_table = envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.get()
    peer_shards = envs.SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS.get()
    layout = envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.get()
    if cfg.engram_config is not None:
        if host_table or peer_shards:
            logger.warning(
                "Ignoring the legacy Engram env switches: --engram-config is set "
                "and takes precedence."
            )
        return
    if peer_shards and cfg.tp_size > 1 and get_platform().is_cuda:
        if host_table:
            logger.warning(
                "SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS takes precedence over "
                "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE."
            )
        config = {"lookup": "peer_read"}
    elif host_table:
        if layout == "shared":
            config = {"placement": "cpu", "replication": "per_node"}
        elif layout == "per_rank":
            config = {"placement": "cpu", "replication": "none"}
        else:
            raise ValueError(
                "Invalid SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT="
                f"{layout!r}; expected 'shared' or 'per_rank'."
            )
    else:
        return
    logger.warning(
        "The legacy DeepSeek-V4.1 Engram env switches are deprecated; using "
        "--engram-config=%r. Set that flag directly instead.",
        config,
    )
    declare_resolution(server_args, "resolve_legacy_engram_env", engram_config=config)


@_register_for("DeepseekV4ForCausalLM")
def _deepseek_v4_overrides(server_args: Any, hf_config: Any) -> dict:
    """Attention, page and MoE defaults; the rest lives in deepseek_v4_hook."""
    cfg = resolving_view(server_args)

    model_arch = hf_config.architectures[0]
    overrides: Dict[str, Any] = {"attention_backend": "dsv4"}

    # MXFP8 serves this checkpoint's 32-wide ue8m0 blocks on SM100/SM103;
    # explicit backend choices, including Triton, take precedence.
    quant = getattr(hf_config, "quantization_config", None) or {}
    if (
        getattr(hf_config, "model_type", None) == "deepseek_v41"
        and cfg.device == "cuda"
        and not get_platform().is_hip
        and get_platform().is_sm100
        and cfg.fp8_gemm_runner_backend == "auto"
        and quant.get("quant_method") == "fp8"
        and quant.get("weight_block_size") == [32, 32]
        and quant.get("scale_fmt") == "ue8m0"
        and is_flashinfer_available()
    ):
        overrides["fp8_gemm_runner_backend"] = "flashinfer_cutedsl"
        logger.info("Use flashinfer_cutedsl for DeepSeek-V4.1 MXFP8 dense GEMMs.")

    # Left unset, the pool configurator sizes the SWA pool from the request cap.
    if (
        cfg.swa_full_tokens_ratio is None
        and getattr(hf_config, "model_type", None) != "deepseek_v41"
    ):
        overrides["swa_full_tokens_ratio"] = DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO
        logger.info(
            f"Setting swa_full_tokens_ratio to "
            f"{DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO} for {model_arch}."
        )

    page_size = DSV4_PAGE_SIZE
    if cfg.device == "npu":
        # NPU keeps the device-aware "dsv4" backend (the registry routes it to
        # the Ascend V4 subclass); only the pool geometry / dtype differ.
        # set_default_server_args() pins all three backends to "ascend" for
        # generic NPU models; override that here so V4 stays consistently on
        # dsv4.
        page_size = 128
        overrides["prefill_attention_backend"] = "dsv4"
        overrides["decode_attention_backend"] = "dsv4"
    overrides["page_size"] = page_size
    logger.info(
        f"Use dsv4 attention backend for {model_arch}, setting page_size to {page_size}."
    )

    if cfg.moe_runner_backend == "auto":
        model_config = model_config_of(server_args)
        # nvidia/DeepSeek-V4-Pro-NVFP4 uses the routed TRT-LLM runner.
        if model_config.nvfp4_moe_meta is not None:
            overrides["moe_runner_backend"] = "flashinfer_trtllm_routed"
            logger.info(
                "Use flashinfer_trtllm_routed as MoE runner backend for "
                f"{model_arch} hybrid FP8+NVFP4 checkpoint."
            )
        elif (
            cfg.device == "cuda"
            and not get_platform().is_hip
            and cfg.moe_a2a_backend == "none"
            and not envs.SGLANG_DSV4_FP4_DEQUANT.get()
            and model_config.is_fp4_experts
            and (
                get_platform().is_sm90
                or get_platform().is_sm100
                or get_platform().is_sm120
            )
        ):
            overrides["moe_runner_backend"] = "flashinfer_mxfp4"
            logger.info(f"Use flashinfer_mxfp4 as MoE runner backend for {model_arch}.")

    # Fork parity (server_args.py): kt CPU-expert offload keeps the routed
    # experts out of the GPU MoE kernel, so a fused shared expert must not be
    # appended to that routed tensor; one-time log at resolution.
    if kt_disables_shared_experts_fusion(
        cfg.kt_weight_path, cfg.disable_shared_experts_fusion
    ):
        overrides["disable_shared_experts_fusion"] = True
        logger.warning(
            "KTransformers EP is enabled. --disable-shared-experts-fusion is "
            "automatically set for %s so shared experts stay on their own path.",
            model_arch,
        )
    return overrides
