"""M1c: real-shard layout and quantization sanity for *layer 6* only.

The full DSV4.1-Flash checkpoint is ~510 GB, so these tests read the tiny
fixture produced by ``tests_tools/extract_real_layer.py``
(``.cache/fixtures/layer6.safetensors``, ~28 MiB) instead.  They pin:

* the exact shapes/dtypes of layer 6 expert 0, ``attn.wq_a``, the router gate
  and ``attn.attn_sink`` (so a future checkpoint change fails loudly);
* MXFP4 dequantization of expert 0 (finite, scale bytes not all equal, hashes);
* 32x32 block-fp8 dequantization of ``attn.wq_a`` (finite, within FP8 range);
* a *nibble-order probe*: both plausible E2M1 packings are computed and differ;
  an 8x8 slice of each is saved under ``.cache/fixtures/`` for a later
  kt-kernel comparison.  Neither order is claimed to be correct here.

The shard itself is opened at most once per session (session-scoped fixture) and
only the selected keys are fetched -- it is never fully loaded.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pytest
import torch

from tests_tools.extract_real_layer import (
    DEFAULT_FIXTURE,
    DEFAULT_MODEL_DIR,
    LAYER6_KEYS,
    SHARD_NAME,
)
from tests_tools.tiny_model import (
    E2M1_VALUES,
    FP8_MAX,
    dequant_block_fp8,
    dequant_mxfp4,
    e8m0_to_float,
)

pytestmark = [pytest.mark.weight, pytest.mark.cpu]

SHARD = DEFAULT_MODEL_DIR / SHARD_NAME
FIXTURE = DEFAULT_FIXTURE
PROBE_DIR = FIXTURE.parent

EXPERT = "layers.6.ffn.experts.0"
W1_KEY = f"{EXPERT}.w1.weight"

#: Exact on-disk layout of the fixture, verified against the real shard.
EXPECTED_FIXTURE: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    f"{EXPERT}.w1.weight": ((2304, 2560), torch.int8),
    f"{EXPERT}.w1.scale": ((2304, 160), torch.float8_e8m0fnu),
    f"{EXPERT}.w3.weight": ((2304, 2560), torch.int8),
    f"{EXPERT}.w3.scale": ((2304, 160), torch.float8_e8m0fnu),
    f"{EXPERT}.w2.weight": ((5120, 1152), torch.int8),
    f"{EXPERT}.w2.scale": ((5120, 72), torch.float8_e8m0fnu),
    "layers.6.attn.wq_a.weight": ((1280, 5120), torch.float8_e4m3fn),
    "layers.6.attn.wq_a.scale": ((40, 160), torch.float8_e8m0fnu),
    "layers.6.ffn.gate.weight": ((384, 5120), torch.bfloat16),
    "layers.6.ffn.gate.bias": ((384,), torch.float32),
    "layers.6.attn.attn_sink": ((64,), torch.float32),
}

#: sha256 over the packed expert bytes.  A changed checkpoint (or a changed
#: extract) must fail this loudly rather than silently moving the kernels.
PACKED_SHA256 = {
    "w1": "bcb3d30148ca12228ccdebfb1212ceeccd0f4a0ada52c4401ff66bfac95b555e",
    "w3": "7775c09a26d68962ceb18510490e3c0221a036f4616d8152082d0b6271755725",
    "w2": "e1dc6743a3ed0d0c4c414ed4bddfda5d1c47e27b81d4ded817f6a240872996f7",
}

#: Layout of the other layer-6 attention/router tensors, checked from the
#: shard header only (``get_slice``, no tensor data) because the fixture does
#: not carry them.
EXPECTED_SHARD_SLICES: dict[str, tuple[tuple[int, ...], str]] = {
    "layers.6.attn.wq_b.weight": ((32768, 1280), "F8_E4M3"),
    "layers.6.attn.wq_b.scale": ((1024, 40), "F8_E8M0"),
    "layers.6.attn.wkv.weight": ((512, 5120), "F8_E4M3"),
    "layers.6.attn.wkv.scale": ((16, 160), "F8_E8M0"),
    "layers.6.attn.wo_a.weight": ((8192, 4096), "F8_E4M3"),
    "layers.6.attn.wo_a.scale": ((256, 128), "F8_E8M0"),
    "layers.6.attn.wo_b.weight": ((5120, 8192), "F8_E4M3"),
    "layers.6.attn.wo_b.scale": ((160, 256), "F8_E8M0"),
    "layers.6.ffn.gate.bias_vl": ((384,), "F32"),
}


@dataclass(frozen=True)
class Layer6:
    """Fixture tensors plus header-only metadata read once from the shard."""

    tensors: dict[str, torch.Tensor]
    shard_slices: dict[str, tuple[tuple[int, ...], str]]
    fixture_is_current: bool


@pytest.fixture(scope="session")
def layer6() -> Layer6:
    """Load the fixture and verify it was cut from the shard, once per session."""
    if not FIXTURE.is_file():
        pytest.skip(
            f"missing fixture {FIXTURE}; run `python tests_tools/extract_real_layer.py`"
        )
    if not SHARD.is_file():
        pytest.skip(f"missing checkpoint shard {SHARD}")

    from safetensors import safe_open

    with safe_open(str(FIXTURE), framework="pt") as f:
        tensors = {key: f.get_tensor(key) for key in EXPECTED_FIXTURE}

    # The only shard read in the session, and only for provenance + key headers.
    with safe_open(str(SHARD), framework="pt") as f:
        shard_w1 = f.get_tensor(W1_KEY)
        shard_slices = {
            key: (tuple(f.get_slice(key).get_shape()), f.get_slice(key).get_dtype())
            for key in EXPECTED_SHARD_SLICES
        }
    current = torch.equal(tensors[W1_KEY], shard_w1)
    return Layer6(tensors=tensors, shard_slices=shard_slices, fixture_is_current=current)


def _sha256(tensor: torch.Tensor) -> str:
    raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def test_fixture_layout_matches_checkpoint(layer6: Layer6) -> None:
    """Exact shapes/dtypes from the fixture; also prove the fixture is current."""
    assert layer6.fixture_is_current, (
        f"fixture {FIXTURE} does not match {SHARD}; "
        "regenerate with `python tests_tools/extract_real_layer.py --force`"
    )
    tensors = layer6.tensors
    assert set(tensors) == set(EXPECTED_FIXTURE) == set(LAYER6_KEYS)

    for key, (shape, dtype) in EXPECTED_FIXTURE.items():
        assert tuple(tensors[key].shape) == shape, key
        assert tensors[key].dtype == dtype, key

    # Every quantized pair must fit the grid the kernels assume.
    for key, (shape, dtype) in EXPECTED_FIXTURE.items():
        if not key.endswith(".weight") or dtype not in (
            torch.int8,
            torch.float8_e4m3fn,
        ):
            continue
        scale = tensors[key.replace(".weight", ".scale")]
        n, k = shape
        block = 32
        if dtype == torch.int8:  # MXFP4: two codes per byte, groups run along K.
            assert tuple(scale.shape) == (n, k // (block // 2)), key
        else:
            assert tuple(scale.shape) == (n // block, k // block), key

    gate_shape, gate_dtype = EXPECTED_FIXTURE["layers.6.ffn.gate.weight"]
    assert gate_dtype == torch.bfloat16
    assert tensors["layers.6.ffn.gate.bias"].shape == (gate_shape[0],)


def test_shard_attention_and_router_layout(layer6: Layer6) -> None:
    """The rest of layer 6 follows the same 32x32 block-fp8 / bf16 conventions."""
    for key, expected in EXPECTED_SHARD_SLICES.items():
        assert key in layer6.shard_slices, f"missing {key} in shard"
        assert layer6.shard_slices[key] == expected, key

    # wq_a is the only attention projection extracted into the fixture.
    assert layer6.tensors["layers.6.attn.wq_a.weight"].shape == (1280, 5120)
    assert layer6.tensors["layers.6.attn.wq_a.scale"].shape == (40, 160)


def test_expert0_mxfp4_dequant(layer6: Layer6) -> None:
    """Expert 0 dequantizes cleanly; ue8m0 scales are varied and sensible."""
    tensors = layer6.tensors
    for suffix in ("w1", "w3", "w2"):
        packed = tensors[f"{EXPERT}.{suffix}.weight"]
        scale = tensors[f"{EXPERT}.{suffix}.scale"]

        raw = scale.view(torch.uint8)
        assert raw.unique().numel() > 1, f"{suffix}: all ue8m0 scale bytes equal"
        assert 1 <= int(raw.min()) and int(raw.max()) <= 254, f"{suffix}: ue8m0 byte range"

        scale_f = e8m0_to_float(scale)
        assert torch.isfinite(scale_f).all() and (scale_f > 0).all()
        assert 2.0**-20 <= float(scale_f.min()), suffix
        assert float(scale_f.max()) <= 2.0**20, suffix

        w = dequant_mxfp4(packed, scale)
        n, k = packed.shape
        assert w.shape == (n, k * 2), suffix
        assert w.dtype == torch.float32
        assert torch.isfinite(w).all(), f"{suffix}: non-finite dequant value"
        # E2M1 magnitudes are <= 6, so each value is bounded by its group scale.
        assert float(w.abs().max()) <= 6.0 * float(scale_f.max()) * (1 + 1e-6), suffix
        assert int((w != 0).sum()) > 0, suffix

        assert _sha256(packed) == PACKED_SHA256[suffix], (
            f"{suffix}: packed expert bytes changed; checkpoint or fixture is not the "
            "one the kernels were written against"
        )


def test_wq_a_block_fp8_dequant(layer6: Layer6) -> None:
    """32x32 block-fp8 dequant stays finite and within the per-block FP8 range."""
    q = layer6.tensors["layers.6.attn.wq_a.weight"]
    scale = layer6.tensors["layers.6.attn.wq_a.scale"]

    assert q.dtype == torch.float8_e4m3fn
    assert scale.view(torch.uint8).unique().numel() > 1

    q_f = q.to(torch.float32)
    assert not torch.isnan(q_f).any()
    assert float(q_f.abs().max()) <= FP8_MAX

    scale_f = e8m0_to_float(scale)
    assert torch.isfinite(scale_f).all() and (scale_f > 0).all()
    assert 2.0**-20 <= float(scale_f.min()), "block scale underflowed"
    assert float(scale_f.max()) <= 2.0**20, "block scale exploded"

    w = dequant_block_fp8(q, scale)
    assert w.shape == q.shape == (1280, 5120)
    assert torch.isfinite(w).all()
    # The E4M3 code is <= 448 and each 32x32 block has its own power-of-two scale.
    assert float(w.abs().max()) <= FP8_MAX * float(scale_f.max())

    n, k = q.shape
    blocks = w.reshape(n // 32, 32, k // 32, 32)
    per_block_absmax = blocks.abs().amax(dim=(1, 3))
    bound = FP8_MAX * scale_f
    assert bool((per_block_absmax <= bound + 1e-6).all())


def _dequant_mxfp4_high_nibble_even(
    packed: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Same math as ``dequant_mxfp4`` but the *high* nibble is the even element."""
    raw = packed.view(torch.uint8)
    codes = torch.empty(*raw.shape[:-1], raw.shape[-1] * 2, dtype=torch.uint8)
    codes[..., 0::2] = (raw >> 4) & 0x0F
    codes[..., 1::2] = raw & 0x0F
    lut = E2M1_VALUES.to(torch.float32)
    values = torch.where(
        (codes & 0x08).bool(), -lut[(codes & 0x07).long()], lut[(codes & 0x07).long()]
    )
    group_scale = e8m0_to_float(scale).repeat_interleave(32, dim=-1)
    return values * group_scale


def _probe_payload(
    layout: str,
    packed: torch.Tensor,
    scale: torch.Tensor,
    dequant: torch.Tensor,
) -> dict:
    return {
        "schema": "kt-layer6-nibble-probe-v1",
        "source": W1_KEY,
        "row_slice": [0, 8],
        "col_slice": [0, 8],
        "layout": layout,
        "validated": False,
        "note": (
            "Both nibble orders are kept; neither is claimed correct until it is "
            "compared against the kt-kernel E2M1 decoder."
        ),
        "packed": packed.view(torch.uint8).clone(),
        "scale_u8": scale.view(torch.uint8).clone(),
        "scale_float": e8m0_to_float(scale).to(torch.float32),
        "dequant": dequant,
        "packed_sha256_full": PACKED_SHA256["w1"],
    }


def test_nibble_order_probe(layer6: Layer6) -> None:
    """Both nibble orders yield different values; save 8x8 slices for kt-kernel."""
    packed = layer6.tensors[W1_KEY][:8, :16]  # one full 32-wide MXFP4 group
    scale = layer6.tensors[f"{EXPERT}.w1.scale"][:8, :1]
    assert packed.shape == (8, 16) and scale.shape == (8, 1)

    low_even = dequant_mxfp4(packed, scale)[:, :8]
    high_even = _dequant_mxfp4_high_nibble_even(packed, scale)[:, :8]
    assert low_even.shape == high_even.shape == (8, 8)

    differing = int((low_even != high_even).sum())
    assert differing > 0, "probe cannot distinguish the two nibble orders"
    assert differing > low_even.numel() // 2, (
        f"only {differing}/64 values differ between nibble orders"
    )

    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    for filename, layout, dequant in (
        ("layer6_w1_nibble_low_even.pt", "low_nibble_even", low_even),
        ("layer6_w1_nibble_high_even.pt", "high_nibble_even", high_even),
    ):
        path = PROBE_DIR / filename
        torch.save(_probe_payload(layout, packed, scale, dequant), path)
        saved = torch.load(path, weights_only=True)
        assert torch.equal(saved["dequant"], dequant), path
        assert torch.equal(saved["packed"], packed.view(torch.uint8)), path

    print(
        f"nibble probe: {differing}/64 entries differ, "
        f"max|low-high|={float((low_even - high_even).abs().max()):.6g}"
    )
