"""M5: the DeepSeek-V4.1 engram gather on SM86 (pre-Ada, no ``fp8e4nv``).

The engram table is E4M3 with ue8m0 block scales, and the gather kernel loads
it through raw host/device pointers. On SM86 Triton cannot lower the
``fp8e4nv`` load (ptxas: "type fp8e4nv not supported"), so the gather has two
kernels with identical arguments: on SM89+ the load is the hardware fp8 load,
on SM86 the pointer is ``uint8`` and
``sglang.kernels.ops.quantization.fp8_bytes.e4m3_from_byte`` rebuilds each fp32
value from the byte. Everything after the load (e8m0 ``2**(e-127)`` scale,
single bf16 rounding) is shared through ``_dequant_rows``, so the two paths
cannot drift. The peer gather in
``sglang.kernels.ops.communication.engram_gather_peer`` shares that decode and
uses the same gate.

These tests only run without a GPU when Triton executes in interpreter mode::

    TRITON_INTERPRET=1 python -m pytest \
        python/sglang/test/kt/test_engram_gather_sm86.py -q

Shapes are tiny (a 64x256 table, block 32) so the interpreter finishes in a
few seconds. The interpreter loads raw pointers straight from the CPU tensor's
address, which is why ``data_ptr()`` works here exactly as it does on device.

The fp8-typed branch also runs under the interpreter (it decodes E4M3 in
Python), so the "both branches agree" test pins the shared arithmetic. Its
E4M3 emulation maps the two NaN bytes to +-480 instead of NaN, so that test
uses finite quantization output only; the NaN encodings are checked against
``torch.float8_e4m3fn`` by the decoder test instead.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

import sglang.kernels.ops.communication.engram_gather_peer as peer
import sglang.kernels.ops.quantization.fp8_bytes as fp8_bytes_mod
from sglang.kernels.ops.embeddings import engram_gather as eg
from sglang.kernels.ops.quantization.fp8_bytes import e4m3_from_byte

from tests_tools.tiny_model import dequant_block_fp8, quantize_block_fp8

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.interpret,
    pytest.mark.skipif(
        os.environ.get("TRITON_INTERPRET") != "1",
        reason="Triton kernels need TRITON_INTERPRET=1 for a CPU-only run",
    ),
]

ROWS, DIM, BLOCK = 64, 256, 32
SCALE_COLS = DIM // BLOCK
SHARD = 32
# Random bf16 weights in this range quantize to normal E4M3 blocks ~2**-9, so
# every dequantized value is exactly representable in bf16 (the scale is a
# power of two and E4M3 has 4 significant bits).
WEIGHT_SCALE = 0.5


@pytest.fixture(autouse=True)
def _clear_kernel_selection_caches():
    """The byte-vs-fp8 choice is cached; keep mocked capabilities honest."""

    def clear() -> None:
        fp8_bytes_mod.fp8_loads_from_bytes.cache_clear()
        eg._gather_kernel.cache_clear()
        peer._peer_kernel.cache_clear()

    clear()
    yield
    clear()


def _select_capability(monkeypatch, capability) -> None:
    """Make the gate see a CUDA device of ``capability`` without touching a GPU."""

    class _Cuda:
        def is_sm_at_least(self, major: int, minor: int = 0) -> bool:
            return capability >= (major, minor)

    monkeypatch.setattr(
        fp8_bytes_mod, "current_arch", lambda: SimpleNamespace(cuda=_Cuda())
    )
    fp8_bytes_mod.fp8_loads_from_bytes.cache_clear()
    eg._gather_kernel.cache_clear()
    peer._peer_kernel.cache_clear()


@triton.jit
def _decode_probe_kernel(bytes_ptr, out_ptr, N: tl.constexpr):
    """Run the production E4M3 byte decoder over ``N`` bytes into fp32."""
    offs = tl.arange(0, N)
    raw = tl.load(bytes_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8)) + offs)
    tl.store(
        out_ptr.to(tl.int64).to(tl.pointer_type(tl.float32)) + offs,
        e4m3_from_byte(raw),
    )


def _make_table(seed: int = 0):
    """A [ROWS, DIM] E4M3 table, its per-row ue8m0 bytes, and the fp32 rows.

    ``quantize_block_fp8(block=32)`` emits one scale per 32x32 block
    ([ROWS // 32, DIM // 32] bytes); the engram kernel reads one scale byte per
    32-element group *of each row* ([ROWS, DIM // 32]), so the block scales are
    tiled back over their rows. Both layouts dequantize identically.
    """
    generator = torch.Generator().manual_seed(seed)
    weights = torch.randn(ROWS, DIM, generator=generator).to(torch.bfloat16)
    weights = weights * WEIGHT_SCALE
    payload, block_scale = quantize_block_fp8(weights, block=BLOCK)
    scales = (
        block_scale.view(torch.uint8).repeat_interleave(BLOCK, dim=0).contiguous()
    )
    assert scales.shape == (ROWS, SCALE_COLS), scales.shape
    return payload, scales, dequant_block_fp8(payload, block_scale, block=BLOCK)


def _launch_gather(
    payload: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    *,
    dst: torch.Tensor | None = None,
    row_lo: int = 0,
    row_hi: int = ROWS,
    use_byte_kernel: bool = True,
) -> None:
    """Launch the gather kernel directly (the launcher asserts ``ids.is_cuda``)."""
    n = ids.numel()
    rows = 1
    kernel = (
        eg._engram_gather_bytes_kernel if use_byte_kernel else eg._engram_gather_kernel
    )
    kernel[(triton.cdiv(n, rows),)](
        payload.data_ptr(),
        scales.data_ptr(),
        ids,
        ids if dst is None else dst,
        out,
        row_lo,
        row_hi,
        n,
        DIM=DIM,
        BLK=BLOCK,
        ROWS=rows,
        E8M0_ZERO=eg._E8M0_ZERO,
        HAS_DST=dst is not None,
        MXFP4=False,
    )


def _empty(rows: int) -> torch.Tensor:
    return torch.zeros(rows, DIM, dtype=torch.bfloat16)


def test_e4m3_decode_matches_torch_for_non_nan_bytes_and_nan_encodings():
    """Finite/zero E4M3 bytes are bit-exact; 0x7F/0xFF decode to NaN.

    main's shared ``fp8_bytes.e4m3_from_byte`` returns canonical NaN through
    ``float("nan")`` for both NaN encodings, while ``torch.float8_e4m3fn``
    keeps the sign bit (0x7FF00000/0xFFF00000). Upstream's own decoder test
    (``test/registered/kernels/ops/quantization/test_fp8_bytes_decode.py::
    TestE4m3FromByte::test_every_byte``) makes the same split: bit-exact for
    non-NaN bytes, NaN-ness only for the two NaN encodings. That is main's
    accepted equivalent of the old helper's payload-preserving semantics, so
    this test does not pin the NaN payload.
    """
    source = torch.arange(256, dtype=torch.uint8)
    decoded = torch.zeros(256, dtype=torch.float32)
    _decode_probe_kernel[(1,)](source.data_ptr(), decoded.data_ptr(), N=256)

    reference = torch.frombuffer(bytearray(range(256)), dtype=torch.float8_e4m3fn)
    reference = reference.float()
    nan = torch.isnan(reference)
    assert torch.isnan(decoded[nan]).all()
    # Bits on the other 254 bytes, so that -0.0 (0x80) is checked too.
    assert torch.equal(
        decoded.view(torch.int32)[~nan], reference.view(torch.int32)[~nan]
    )
    assert decoded.view(torch.int32)[0x80] == -2147483648  # -0.0
    assert decoded[0x7E].item() == 448.0 and decoded[0xFE].item() == -448.0
    assert torch.isnan(decoded[[0x7F, 0xFF]]).all()


def test_byte_gather_matches_torch_reference():
    """The SM86 byte path equals ``dequant_block_fp8(...)[ids]``, zeros included."""
    payload, scales, reference = _make_table(seed=0)
    ids = torch.tensor([0, 1, 17, 31, 63, 64, -1, 1000], dtype=torch.int64)
    out = _empty(ids.numel())
    _launch_gather(payload, scales, ids, out)

    owned = (ids >= 0) & (ids < ROWS)
    expected = _empty(ids.numel())
    expected[owned] = reference[ids[owned]].to(torch.bfloat16)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    # ... and the test is not vacuous: owned rows carry the nonzero lookup.
    assert out[owned].abs().sum().item() > 0
    assert not out[~owned].any()


def test_byte_gather_reads_only_owned_rows():
    """row_lo/row_hi address a shard's local rows; other ids come out zero."""
    payload, scales, reference = _make_table(seed=1)
    # The shard table pointer starts at global row SHARD, as in engram.py.
    shard_payload, shard_scales = payload[SHARD:], scales[SHARD:]
    ids = torch.tensor([31, 32, 40, 63, 64, 0], dtype=torch.int64)
    out = _empty(ids.numel())
    _launch_gather(
        shard_payload,
        shard_scales,
        ids,
        out,
        row_lo=SHARD,
        row_hi=ROWS,
    )

    owned = (ids >= SHARD) & (ids < ROWS)
    expected = _empty(ids.numel())
    expected[owned] = reference[ids[owned]].to(torch.bfloat16)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert out[owned].abs().sum().item() > 0
    assert not out[~owned].any()


def test_byte_gather_has_dst_restores_the_sort_order():
    """HAS_DST writes each address-ordered read back to its original row."""
    payload, scales, reference = _make_table(seed=2)
    ids = torch.tensor([63, 3, 40, 0, 9, 22], dtype=torch.int64)
    sorted_ids, dst = torch.sort(ids)
    out = _empty(ids.numel())
    _launch_gather(payload, scales, sorted_ids, out, dst=dst)

    expected = _empty(ids.numel())
    expected[dst] = reference[sorted_ids].to(torch.bfloat16)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    # Without dst the reads would land in address (sorted) order instead.
    sorted_out = _empty(ids.numel())
    _launch_gather(payload, scales, sorted_ids, sorted_out)
    assert torch.equal(
        sorted_out.view(torch.int16),
        reference[sorted_ids].to(torch.bfloat16).view(torch.int16),
    )
    assert not torch.equal(
        out.view(torch.int16), sorted_out.view(torch.int16)
    )


def test_fp8_and_byte_branches_agree():
    """The byte/native kernel split changes the load only, not the arithmetic.

    Under the interpreter the fp8 branch emulates the E4M3 conversion in
    Python; on device it is the hardware convert. Finite E4M3 bytes (the
    quantizer emits nothing else) must give identical bf16 rows.
    """
    payload, scales, reference = _make_table(seed=3)
    ids = torch.arange(ROWS, dtype=torch.int64)
    byte_out, fp8_out = _empty(ROWS), _empty(ROWS)
    _launch_gather(payload, scales, ids, byte_out, use_byte_kernel=True)
    _launch_gather(payload, scales, ids, fp8_out, use_byte_kernel=False)
    assert torch.equal(byte_out.view(torch.int16), fp8_out.view(torch.int16))
    assert torch.equal(
        byte_out.view(torch.int16), reference.to(torch.bfloat16).view(torch.int16)
    )


def test_peer_gather_byte_path():
    """The peer kernel (shard bases, owner search) decodes bytes the same way."""
    payload, scales, reference = _make_table(seed=4)
    payloads = [payload[:SHARD], payload[SHARD:]]
    scale_shards = [scales[:SHARD], scales[SHARD:]]
    starts = torch.tensor([0, SHARD], dtype=torch.int64)
    # Bases are pre-biased by the shard's first global row (engram.py's layout).
    w_bias = torch.tensor(
        [
            part.data_ptr() - start * DIM
            for part, start in zip(payloads, starts.tolist())
        ],
        dtype=torch.int64,
    )
    s_bias = torch.tensor(
        [
            part.data_ptr() - start * SCALE_COLS
            for part, start in zip(scale_shards, starts.tolist())
        ],
        dtype=torch.int64,
    )
    rows = 8
    ids = torch.tensor([[0, 5, 31, 32, 63], [63, 40, 17, 32, 0]], dtype=torch.int64)
    out = torch.zeros(2, ids.shape[1], DIM, dtype=torch.bfloat16)
    peer._engram_gather_peer_bytes_kernel[(2, triton.cdiv(ids.shape[1], rows))](
        ids,
        ids.stride(0),
        out,
        w_bias,
        s_bias,
        starts,
        ids.shape[1],
        DIM=DIM,
        BLK=BLOCK,
        ROWS=rows,
        LOG2_WORLD=1,
        E8M0_ZERO=eg._E8M0_ZERO,
        MXFP4=False,
        num_warps=4,
    )
    expected = reference[ids].to(torch.bfloat16)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_dispatch_gate_by_capability(monkeypatch):
    """Pre-SM89 CUDA GPUs need the byte decode; SM89+ keeps the fp8 load."""
    for capability, want in (
        ((7, 5), True),
        ((8, 0), True),
        ((8, 6), True),
        ((8, 9), False),
        ((9, 0), False),
        ((10, 0), False),
    ):
        _select_capability(monkeypatch, capability)
        assert fp8_bytes_mod.fp8_loads_from_bytes() is want
        assert eg._gather_kernel() is (
            eg._engram_gather_bytes_kernel if want else eg._engram_gather_kernel
        )
        assert peer._peer_kernel() is (
            peer._engram_gather_peer_bytes_kernel
            if want
            else peer._engram_gather_peer_kernel
        )

    # No CUDA device: current_arch().cuda is None and the native path is kept.
    monkeypatch.setattr(
        fp8_bytes_mod, "current_arch", lambda: SimpleNamespace(cuda=None)
    )
    fp8_bytes_mod.fp8_loads_from_bytes.cache_clear()
    eg._gather_kernel.cache_clear()
    peer._peer_kernel.cache_clear()
    assert fp8_bytes_mod.fp8_loads_from_bytes() is False
    assert eg._gather_kernel() is eg._engram_gather_kernel
    assert peer._peer_kernel() is peer._engram_gather_peer_kernel


def test_peer_launcher_passes_the_gate_to_the_kernel(monkeypatch):
    """SM86 selects the byte kernel and the peer launcher actually calls it."""
    captured = {}

    class _Recorder:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                captured.update(kwargs)
                captured["grid"] = grid

            return launch

    _select_capability(monkeypatch, (8, 6))
    monkeypatch.setattr(peer, "_engram_gather_peer_bytes_kernel", _Recorder())
    ids = torch.zeros(1, 1, dtype=torch.int64)
    starts = torch.zeros(1, dtype=torch.int64)
    bias = torch.zeros(1, dtype=torch.int64)
    peer.engram_gather_peer(
        ids,
        torch.zeros(1, 1, DIM, dtype=torch.bfloat16),
        bias,
        bias,
        starts,
        DIM,
        BLOCK,
    )
    assert captured["grid"] == (1, 1)
    assert captured["MXFP4"] is False
