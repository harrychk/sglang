"""Static CPU/GPU expert split for kt: mask selection, remap and placement.

The static hybrid path keeps ``num_gpu_experts`` experts of every MoE layer
resident on the GPU (MXFP4/triton_kernels) and leaves the rest in kt-kernel on
the CPU. Everything pinned here runs on CPU with no checkpoint and no GPU:

* the SM86 backend gate: ``num_gpu_experts > 0`` opts the portable
  ``triton_kernels`` runner in even with the layerwise prefill threshold at 0;
* the routing mask helper sets CPU expert ids to -1 and remaps GPU expert ids
  to their GPU weight slot (non-contiguous placements included);
* ``update_gpu_expert_mappings`` is the exact inverse of that remap;
* the default ``uniform`` placement is the contiguous prefix 0..N-1 (which is
  why the FusedMoE weight loader could get away with an identity mapping);
* the CPU wrapper receives the same mask the GPU method uses.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sglang.srt.layers.moe import kt_ep_wrapper
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.mxfp4_deepseek import (
    CPU_ONLY,
    TRITON_KERNELS,
    select_mxfp4_backend,
)

pytestmark = pytest.mark.cpu

NUM_EXPERTS = 384
_REPO = Path(__file__).resolve().parents[5]
# The real layer-6 fixture directory: the AMXFP4 wrapper opens its safetensors
# index at construction time (it never reads weights without load_weights()).
_FIXTURE_DIR = _REPO / ".cache" / "fixtures"


def _select_sm86(num_gpu_experts: int, threshold: int = 0, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.delenv("SGLANG_V4_USE_TRITON_KERNELS", raising=False)
    return select_mxfp4_backend(
        (8, 6), threshold=threshold, num_gpu_experts=num_gpu_experts
    )


def test_sm86_static_hybrid_enables_triton_runner(monkeypatch) -> None:
    """N > 0 must select the ported runner; N == 0 stays all-CPU."""
    assert _select_sm86(0, threshold=0, monkeypatch=monkeypatch) == CPU_ONLY
    for n in (32, 64, 128, 192):
        assert (
            _select_sm86(n, threshold=0, monkeypatch=monkeypatch)
            == TRITON_KERNELS
        )
    # Layerwise threshold and static split are both opt-ins, not alternatives.
    assert (
        _select_sm86(0, threshold=1024, monkeypatch=monkeypatch)
        == TRITON_KERNELS
    )
    assert (
        _select_sm86(64, threshold=1024, monkeypatch=monkeypatch)
        == TRITON_KERNELS
    )
    # Other capabilities keep their capability-table backend.
    assert select_mxfp4_backend((8, 9), threshold=0, num_gpu_experts=64) == "marlin"
    assert (
        select_mxfp4_backend((10, 0), threshold=0, num_gpu_experts=64) == "trtllm"
    )


def _non_contiguous_mask() -> torch.Tensor:
    mask = torch.zeros(NUM_EXPERTS, dtype=torch.bool)
    # 64 GPU experts: interleaved, deliberately not the 0..63 prefix.
    mask[torch.arange(0, 128, 2)] = True
    return mask


def test_mask_and_remap_uses_gpu_slots() -> None:
    mask = _non_contiguous_mask()
    logical_to_gpu = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32)
    logical_to_gpu[torch.where(mask)[0]] = torch.arange(
        int(mask.sum()), dtype=torch.int32
    )
    # (topk ids) -> 2 GPU experts (even ids), 1 CPU expert (odd id), 1 -1 token.
    topk_ids = torch.tensor(
        [[0, 2, 1, -1], [126, 127, 124, 122]], dtype=torch.int32
    )
    remapped = kt_ep_wrapper.mask_and_remap_expert_ids.__wrapped__(
        topk_ids, mask, logical_to_gpu
    )
    assert remapped.tolist() == [[0, 1, -1, -1], [63, -1, 62, 61]]


def test_update_gpu_expert_mappings_roundtrip() -> None:
    selected = torch.tensor([5, 7, 100, 383], dtype=torch.int64)
    mask, logical_to_gpu, gpu_to_logical = (
        kt_ep_wrapper.update_gpu_expert_mappings(
            selected_experts=selected,
            num_experts=NUM_EXPERTS,
            device=torch.device("cpu"),
        )
    )
    assert mask.dtype == torch.bool and mask.shape == (NUM_EXPERTS,)
    assert mask.sum().item() == len(selected)
    assert torch.equal(torch.where(mask)[0], selected)
    assert gpu_to_logical.tolist() == selected.tolist()
    for slot, logical in enumerate(selected.tolist()):
        assert int(logical_to_gpu[logical]) == slot
    # CPU experts are -1, never slot 0.
    assert int(logical_to_gpu[0]) == -1
    assert int(logical_to_gpu[6]) == -1


def test_uniform_placement_is_contiguous_prefix() -> None:
    # 40 V4.1 layers, N=64 per layer.
    masks = kt_ep_wrapper.generate_uniform_masks(
        num_layers=40,
        num_experts=NUM_EXPERTS,
        num_gpu_experts=64 * 40,
        first_k_dense_replace=0,
        moe_layer_freq=1,
    )
    assert masks.shape == (40, NUM_EXPERTS)
    for layer in range(40):
        assert masks[layer].sum().item() == 64
        assert torch.equal(
            torch.where(masks[layer])[0], torch.arange(64)
        ), "uniform placement is no longer the 0..N-1 prefix; the weight "
        "loader remap (logical_to_gpu_index) is now mandatory"


def test_frequency_placement_selects_hot_experts() -> None:
    freq = torch.zeros(40, NUM_EXPERTS)
    # Layer 6: expert 300 is hottest, then 10, then 200.
    freq[6, 300] = 9.0
    freq[6, 10] = 8.0
    freq[6, 200] = 7.0
    masks = kt_ep_wrapper.generate_gpu_experts_masks(freq, num_gpu_experts=3)
    assert masks.sum().item() == 3
    assert torch.equal(
        torch.where(masks[6])[0], torch.tensor([10, 200, 300])
    ), "frequency placement must pick the top activation counts"
    # The selected set is non-contiguous, i.e. needs the GPU-slot remap.
    assert not bool(masks[6, :3].all())


def test_update_kt_wrapper_masks_is_in_place() -> None:
    """C++ holds the mask pointer: update must copy, never rebind."""

    class FakeWrapper:
        def __init__(self, mask):
            self.gpu_experts_mask = mask

    old = torch.zeros(NUM_EXPERTS, dtype=torch.bool)
    wrapper = FakeWrapper(old)
    new = _non_contiguous_mask()
    kt_ep_wrapper.update_kt_wrapper_masks(wrapper, new)
    assert wrapper.gpu_experts_mask is old
    assert torch.equal(wrapper.gpu_experts_mask, new)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="kt_kernel pins the CPU expert buffers in CUDA memory",
)
def test_cpu_kt_wrapper_stores_mask() -> None:
    """The CPU AMXFP4 wrapper sees the same mask as the GPU method."""
    if not _FIXTURE_DIR.exists():
        pytest.skip(f"missing {_FIXTURE_DIR}")
    kt_kernel = pytest.importorskip("kt_kernel")
    mask = _non_contiguous_mask()

    wrapper = kt_kernel.KTMoEWrapper(
        layer_idx=6,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=6,
        hidden_size=5120,
        moe_intermediate_size=2304,
        gpu_experts_mask=mask,
        cpuinfer_threads=2,
        threadpool_count=1,
        weight_path=str(_FIXTURE_DIR),  # no load_weights() call
        chunked_prefill_size=64,
        method="AMXFP4",
        max_deferred_experts_per_token=0,
        numa_nodes=[0],
    )
    assert wrapper.num_gpu_experts == int(mask.sum())
    assert torch.equal(wrapper.gpu_experts_mask.cpu(), mask)
    # The C++ MWEP config reads this pointer; it must be the pinned CPU copy.
    assert wrapper.gpu_experts_mask.device.type == "cpu"


def test_weight_loader_remaps_to_gpu_slot(monkeypatch) -> None:
    """FusedMoE's loader must write logical expert e to slot logical_to_gpu[e].

    Regression guard for non-contiguous placements: the old check
    (``expert_id >= num_gpu_experts``) only worked for the uniform prefix.
    main replaced ``_weight_loader_physical`` with the
    ``_weight_loader_expert_ids`` generator, where the kt remap now lives;
    drive the public ``weight_loader`` so the generator and ``_weight_loader_impl``
    are both exercised.
    """
    from sglang.srt.layers.moe.fused_moe_triton import layer as moe_layer

    mask = _non_contiguous_mask()  # even logical ids 0,2,..,126
    logical_to_gpu = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32)
    logical_to_gpu[torch.where(mask)[0]] = torch.arange(
        int(mask.sum()), dtype=torch.int32
    )

    # A real KTEPWrapperMethod instance without running __init__: the loader
    # branches on isinstance() and reads exactly these three attributes.
    kt_method = object.__new__(kt_ep_wrapper.KTEPWrapperMethod)
    kt_method.num_gpu_experts = int(mask.sum())
    kt_method.gpu_experts_mask = mask
    kt_method.logical_to_gpu_index = logical_to_gpu

    writes = []

    class FakeSelf:
        quant_method = kt_method
        num_local_experts = NUM_EXPERTS
        num_fused_shared_experts = 0
        _num_global_routed = NUM_EXPERTS
        _has_fused_shared = False
        layer_id = 0
        moe_ep_size = 1
        uses_expert_location = True
        _weight_loader_expert_ids = FusedMoE._weight_loader_expert_ids
        _kt_expert_weight_destination = FusedMoE._kt_expert_weight_destination

        def _map_global_expert_id_to_local_expert_id(self, expert_id):
            return expert_id

        def _local_routed_expert_ids(self, physical_expert_ids):
            return list(physical_expert_ids)

        def _weight_loader_impl(self, **kwargs):
            writes.append((kwargs["expert_id"], kwargs["weight_name"]))

    class _Metadata:
        num_logical_experts = NUM_EXPERTS

        def logical_to_all_physical(
            self, layer_id, expert_id, require_global_experts=False
        ):
            assert layer_id == 0
            return [expert_id]

    monkeypatch.setattr(
        moe_layer, "get_global_expert_location_metadata", lambda: _Metadata()
    )

    param = torch.nn.Parameter(torch.empty(int(mask.sum()), 2, 2))
    param._sglang_require_global_experts = True  # expert_id is already global
    weight = torch.ones(2, 2)

    loader = FusedMoE.weight_loader
    # GPU logical 6 -> slot 3; GPU logical 126 -> slot 63.
    loader(FakeSelf(), param, weight, "w13", "w1", 6)
    loader(FakeSelf(), param, weight, "w13", "w1", 126)
    # CPU logical 1 and 127 are dropped.
    loader(FakeSelf(), param, weight, "w13", "w1", 1)
    loader(FakeSelf(), param, weight, "w13", "w1", 127)
    assert writes == [(3, "w13"), (63, "w13")], writes


def test_weight_loader_non_eplb_branch_remaps_and_drops(monkeypatch) -> None:
    """Without EPLB metadata the loader still applies the kt mask/remap.

    review-core F1 routed both branches through
    ``_kt_expert_weight_destination``. This pins the non-EPLB branch
    (``get_global_expert_location_metadata() is None``): GPU logical 6 -> slot
    3 and CPU logical 1 is dropped, while a non-KT method keeps the identity
    mapping (6 -> 6, 1 -> 1).
    """
    from sglang.srt.layers.moe.fused_moe_triton import layer as moe_layer

    mask = _non_contiguous_mask()
    logical_to_gpu = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32)
    logical_to_gpu[torch.where(mask)[0]] = torch.arange(
        int(mask.sum()), dtype=torch.int32
    )

    kt_method = object.__new__(kt_ep_wrapper.KTEPWrapperMethod)
    kt_method.num_gpu_experts = int(mask.sum())
    kt_method.gpu_experts_mask = mask
    kt_method.logical_to_gpu_index = logical_to_gpu

    writes = []

    class FakeSelf:
        quant_method = kt_method
        num_local_experts = NUM_EXPERTS
        num_fused_shared_experts = 0
        _num_global_routed = NUM_EXPERTS
        _has_fused_shared = False
        layer_id = 0
        moe_ep_size = 1
        uses_expert_location = True
        _weight_loader_expert_ids = FusedMoE._weight_loader_expert_ids
        _kt_expert_weight_destination = FusedMoE._kt_expert_weight_destination

        def _map_global_expert_id_to_local_expert_id(self, expert_id):
            return expert_id

        def _weight_loader_impl(self, **kwargs):
            writes.append((kwargs["expert_id"], kwargs["weight_name"]))

    class NonKtFakeSelf(FakeSelf):
        quant_method = object()

    monkeypatch.setattr(
        moe_layer, "get_global_expert_location_metadata", lambda: None
    )

    param = torch.nn.Parameter(torch.empty(int(mask.sum()), 2, 2))
    param._sglang_require_global_experts = True  # expert_id is already global
    weight = torch.ones(2, 2)

    loader = FusedMoE.weight_loader
    # GPU logical 6 -> slot 3; CPU logical 1 is dropped.
    loader(FakeSelf(), param, weight, "w13", "w1", 6)
    loader(FakeSelf(), param, weight, "w13", "w1", 1)
    assert writes == [(3, "w13")], writes

    # Without a KT wrapper the id is passed through unchanged, including the
    # id that the KT mask would call CPU-owned.
    writes.clear()
    loader(NonKtFakeSelf(), param, weight, "w13", "w1", 6)
    loader(NonKtFakeSelf(), param, weight, "w13", "w1", 1)
    assert writes == [(6, "w13"), (1, "w13")], writes
