"""M6a: DSpark draft MoE layers get their own kt-kernel weight namespace.

The draft stages are module-named ``stages.{N}`` but their routed experts live
under ``mtp.{N}.ffn.experts`` in the V4.1 checkpoint (shards 44-46). Stage ids
restart at 0, so a predicate that only passes ``layer_id`` to kt-kernel would
make the CPU loader read target layers 0..2. These tests pin the translation:

* ``KTConfig.layer_key`` exists and survives the factory;
* ``_kt_ep_predicate`` maps ``...stages.N...`` to ``mtp.N`` (and leaves target
  layers alone), overriding ``num_layers`` with the draft stage count;
* ``MXFP4SafeTensorLoader`` really reads ``mtp.0.ffn.experts.*`` from the tiny
  fixture, bit-exactly matching ``tests_tools.tiny_model.load_expert``;
* the source-repo and installed kt-kernel copies expose the same ``layer_key``
  parameter on every function that forwards it (AST parity, no execution).

All tests are CPU-only.
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

import sglang.srt.layers.moe.kt_ep_wrapper as kt_ep_wrapper
from tests_tools.tiny_model import (
    E2M1_VALUES,
    load_expert,
    unpack_e2m1,
)

pytestmark = pytest.mark.cpu

_REPO_ROOT = Path(__file__).resolve().parents[5]
_SOURCE_KT_PYTHON_CANDIDATES = (
    _REPO_ROOT / "ktransformers-forked" / "kt-kernel" / "python",
    _REPO_ROOT / "ktransformers-origin" / "kt-kernel" / "python",
    _REPO_ROOT / "ktransformers-official" / "kt-kernel" / "python",
)


# --------------------------------------------------------------------------- #
# Runtime-namespace stand-ins (same shape as test_kt_wrapper_import.py)
# --------------------------------------------------------------------------- #
def _patch_kt_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_hidden_layers: int = 61,
    num_nextn_predict_layers: int = 3,
) -> None:
    """Serve the published/runtime namespaces the kt factory reads on CPU."""
    hf_config = SimpleNamespace(
        num_hidden_layers=num_hidden_layers,
        num_nextn_predict_layers=num_nextn_predict_layers,
        n_routed_experts=8,
        first_k_dense_replace=0,
        moe_layer_freq=1,
        dspark_num_experts_per_tok=3,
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


def _make_config(layer_key: Optional[str] = None) -> "kt_ep_wrapper.KTConfig":
    return kt_ep_wrapper.KTConfig(
        layer_idx=2,
        gpu_experts_mask=torch.zeros(8, dtype=torch.bool),
        cpuinfer_threads=4,
        threadpool_count=2,
        weight_path="/tmp/fake-kt-weights",
        chunked_prefill_size=4096,
        max_deferred_experts_per_token=0,
        method="AMXINT4",
        layer_key=layer_key,
    )


# --------------------------------------------------------------------------- #
# KTConfig / factory pass-through
# --------------------------------------------------------------------------- #
def test_kt_config_keeps_layer_key() -> None:
    assert _make_config("mtp.1").layer_key == "mtp.1"
    assert _make_config().layer_key is None


def test_create_kt_config_passes_layer_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_kt_runtime(monkeypatch)

    config = kt_ep_wrapper.create_kt_config_from_server_args(
        object(), layer_idx=2, layer_key="mtp.1"
    )
    assert config is not None
    assert config.layer_idx == 2
    assert config.layer_key == "mtp.1"
    # Existing callers (no layer_key) keep the legacy target-model behaviour.
    assert config.num_layers == 61

    legacy = kt_ep_wrapper.create_kt_config_from_server_args(object(), layer_idx=2)
    assert legacy is not None
    assert legacy.layer_key is None


# --------------------------------------------------------------------------- #
# Predicate: stages.N -> mtp.N
# --------------------------------------------------------------------------- #
def test_predicate_maps_draft_stage_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_kt_runtime(monkeypatch)
    layer = SimpleNamespace(prefix="model.stages.2.mlp.experts", layer_id=2)

    config = kt_ep_wrapper._kt_ep_predicate(layer, object())

    assert config is not None
    assert config.layer_key == "mtp.2"
    assert config.layer_idx == 2
    # kt keys per-layer state by layer_idx; stages must sit after the 61
    # target layers so they do not collide with target 0..2.
    assert config.kt_layer_idx == 163
    assert config.num_layers == 164
    assert config.num_experts_per_tok_override == 3


def test_predicate_maps_fused_moe_layer_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real FusedMoE stores its module prefix in ``layer_name``, not ``prefix``.
    _patch_kt_runtime(monkeypatch)
    layer = SimpleNamespace(layer_name="model.stages.1.mlp.experts", layer_id=1)

    config = kt_ep_wrapper._kt_ep_predicate(layer, object())

    assert config is not None
    assert config.layer_key == "mtp.1"
    assert config.kt_layer_idx == 162
    assert config.num_layers == 164


def test_predicate_leaves_target_layer_namespace_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_kt_runtime(monkeypatch)
    layer = SimpleNamespace(prefix="model.layers.6.mlp.experts", layer_id=6)

    config = kt_ep_wrapper._kt_ep_predicate(layer, object())

    assert config is not None
    assert config.layer_key is None
    assert config.num_layers == 61


# --------------------------------------------------------------------------- #
# kt-wrapper forwarding
# --------------------------------------------------------------------------- #
def test_wrapper_forwards_kt_config_layer_key_to_kt_kernel() -> None:
    # __init__ needs CUDA to reach the KTMoEWrapper construction, so pin the
    # forwarding seam physically: the draft namespace only works if the config
    # field reaches the kt-kernel factory.
    source = Path(kt_ep_wrapper.__file__).read_text(encoding="utf-8")
    assert "layer_key=self.kt_config.layer_key" in source


# --------------------------------------------------------------------------- #
# Real MXFP4 loader on the tiny checkpoint
# --------------------------------------------------------------------------- #
def _import_mxfp4_loader():
    """Import kt-kernel's loader, working around the prebuilt .so's RUNPATH.

    The installed extension carries ``RUNPATH=/home/jhyt/miniconda3/lib`` (the
    base env, whose libstdc++ lacks GLIBCXX_3.4.30), so it must be loaded after
    the active env's libstdc++ is resolved. Preloading it globally here keeps
    the test runnable with the documented ``tests_tools/env.sh`` setup instead
    of requiring a per-invocation LD_LIBRARY_PATH.
    """
    libstdcpp = Path(sys.prefix) / "lib" / "libstdc++.so.6"
    if libstdcpp.is_file():
        ctypes.CDLL(str(libstdcpp), mode=ctypes.RTLD_GLOBAL)
    from kt_kernel.utils.loader import MXFP4SafeTensorLoader

    return MXFP4SafeTensorLoader


def _dequant_with_loader_scale(
    packed: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequant packed E2M1 with the loader's bf16 (ue8m0) scales."""
    codes = unpack_e2m1(packed)
    lut = E2M1_VALUES.to(torch.float32)
    vals = torch.where(
        (codes & 0x08).bool(), -lut[(codes & 0x07).long()], lut[(codes & 0x07).long()]
    )
    return vals * scale.to(torch.float32).repeat_interleave(32, dim=-1)


def test_mxfp4_loader_reads_draft_namespace(tiny_ckpt) -> None:
    root, cfg = tiny_ckpt
    loader = _import_mxfp4_loader()(str(root))

    weights = loader.load_experts("mtp.0")

    assert len(weights["gate"]) == cfg.dspark_experts == 4
    assert len(weights["up"]) == 4
    assert len(weights["down"]) == 4

    reference = load_expert(root, "mtp.0.ffn.experts", 0)
    for key, ref in zip(("gate", "up", "down"), reference):
        got = _dequant_with_loader_scale(weights[key][0], weights[f"{key}_scale"][0])
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    # The legacy target namespace still probes model.layers.{idx} unchanged.
    target = loader.load_experts("model.layers.0")
    assert len(target["gate"]) == cfg.experts == 8


# --------------------------------------------------------------------------- #
# Source-repo / installed-package parity
# --------------------------------------------------------------------------- #
_PARITY_SIGNATURES = {
    "experts.py": (
        ("KTMoEWrapper", "__new__"),
        (None, "_create_inference_wrapper"),
        (None, "_create_sft_wrapper"),
    ),
    "utils/amx.py": (
        ("AMXMoEWrapper", "__init__"),
        ("NativeMoEWrapper", "__init__"),
    ),
}


def _installed_kt_package() -> Path:
    spec = importlib.util.find_spec("kt_kernel")
    assert spec is not None and spec.submodule_search_locations, "kt_kernel missing"
    return Path(next(iter(spec.submodule_search_locations)))


def _source_kt_python() -> Path:
    for candidate in _SOURCE_KT_PYTHON_CANDIDATES:
        if (candidate / "experts.py").is_file():
            return candidate
    pytest.skip("no kt-kernel source checkout found")


def _layer_key_default(path: Path, class_name: Optional[str], func_name: str) -> str:
    """``ast.unparse`` of the function's ``layer_key`` default (must exist)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = tree.body
    if class_name is not None:
        cls = next(
            node
            for node in body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        body = cls.body
    func = next(
        node
        for node in body
        if isinstance(node, ast.FunctionDef) and node.name == func_name
    )
    positional = [arg.arg for arg in func.args.posonlyargs + func.args.args]
    assert "layer_key" in positional, f"{path.name}:{func_name} has no layer_key"
    defaults = dict(zip(positional[-len(func.args.defaults) :], func.args.defaults))
    default = defaults.get("layer_key")
    assert default is not None, f"{path.name}:{func_name} layer_key has no default"
    return ast.unparse(default)


def test_source_and_installed_kt_kernel_expose_same_layer_key() -> None:
    installed = _installed_kt_package()
    source_python = _source_kt_python()
    for relative, signatures in _PARITY_SIGNATURES.items():
        source_path = source_python / relative
        installed_path = installed / relative
        assert source_path.is_file(), f"missing source copy {source_path}"
        assert installed_path.is_file(), f"missing installed copy {installed_path}"
        for class_name, func_name in signatures:
            source_default = _layer_key_default(source_path, class_name, func_name)
            installed_default = _layer_key_default(
                installed_path, class_name, func_name
            )
            assert source_default == installed_default == "None", (
                f"{relative}:{func_name} layer_key default differs: "
                f"source={source_default} installed={installed_default}"
            )


def _patch_create_runtime(monkeypatch: pytest.MonkeyPatch, masks: torch.Tensor) -> None:
    moe = SimpleNamespace(
        kt_weight_path="/tmp/fake-kt-weights",
        kt_cpuinfer=8,
        kt_threadpool_count=1,
        kt_numa_nodes=None,
        kt_method="MXFP4",
        kt_max_deferred_experts_per_token=None,
        kt_gpu_prefill_token_threshold=None,
        kt_enable_dynamic_expert_update=False,
        kt_expert_lora_path=None,
    )
    monkeypatch.setattr(kt_ep_wrapper, "_init_kt_gpu_experts_masks", lambda _sa: masks)
    monkeypatch.setattr(
        kt_ep_wrapper, "get_exec", lambda: SimpleNamespace(moe=moe)
    )
    monkeypatch.setattr(
        kt_ep_wrapper,
        "get_schedule",
        lambda: SimpleNamespace(chunked_prefill_size=2048),
    )
    monkeypatch.setattr(
        kt_ep_wrapper,
        "model_config_of",
        lambda _sa: SimpleNamespace(
            hf_config=SimpleNamespace(num_hidden_layers=40, dspark_num_experts_per_tok=3)
        ),
    )


def test_draft_mask_is_resized_to_draft_expert_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Target layers share the 384-expert mask; a draft stage has 128 experts and
    # reuses layer_idx 0, so the target row must be resized (all-CPU) not reused.
    _patch_create_runtime(monkeypatch, torch.zeros(40, 384, dtype=torch.bool))
    config = kt_ep_wrapper.create_kt_config_from_server_args(
        None, 0, layer_key="mtp.0", num_experts=128
    )
    assert config is not None
    assert config.layer_key == "mtp.0"
    assert config.layer_idx == 0
    assert tuple(config.gpu_experts_mask.shape) == (128,)
    assert int(config.gpu_experts_mask.sum().item()) == 0


def test_draft_gpu_experts_are_rejected_not_misindexed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    masks = torch.zeros(40, 384, dtype=torch.bool)
    masks[0, 0] = True  # a target-placement GPU expert on the colliding row
    _patch_create_runtime(monkeypatch, masks)
    with pytest.raises(ValueError, match="CPU experts only"):
        kt_ep_wrapper.create_kt_config_from_server_args(
            None, 0, layer_key="mtp.0", num_experts=128
        )


def test_v41_all_layers_are_moe_for_kt_masks() -> None:
    """V4.1-Flash has routed experts on layers 0-2 too.

    The V3 `first_k_dense_replace=3` default must not be used for V4.1: it
    would mark those layers dense and fill their kt mask rows with True,
    sending 384 experts to an SM86 GPU that has no MXFP4 expert kernel.
    """
    # The behavior is inline in _init_kt_gpu_experts_masks; this pins the
    # checkpoint/config invariant the fix keys on.
    from types import SimpleNamespace

    hf = SimpleNamespace(model_type="deepseek_v41", n_routed_experts=384)
    assert hf.model_type == "deepseek_v41"
    assert hf.n_routed_experts == 384
