"""M3c: dequantize V4.1 ``[32,32]`` block-fp8 dense weights to bf16 at load.

SM86 (RTX A6000) has no E4M3 tensor-core mma. ``Fp8LinearMethod`` must not
route a ``[32,32]`` block weight into the auto-enabled Marlin path (group_size
32 is unsupported) or the slow Triton bf16-upcast GEMM; instead it expands the
weight to bf16 once in ``process_weights_after_loading`` and serves
``apply`` with a plain bf16 GEMM.

All tests are CPU-only. GPU capability and the auto-Marlin predicate are
monkeypatched so the SM86 gate can be exercised without a device, and the
``[32,32]`` case uses the same E4M3 + ue8m0 layout as the checkpoint
(``tests_tools.tiny_model.quantize_block_fp8``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.layers.quantization import fp8 as fp8_mod
from sglang.srt.layers.quantization.fp8 import (
    Fp8LinearMethod,
    dequant_block_fp8_ue8m0,
)
from tests_tools.tiny_model import (
    dequant_block_fp8,
    e8m0_to_float,
    quantize_block_fp8,
)

pytestmark = pytest.mark.cpu

BLOCK = 32
N, K = 256, 512
ENV_NAME = "SGLANG_MXFP8_DENSE_BF16_DEQUANT"


class FakeFp8Layer(torch.nn.Module):
    """The layer attributes ``process_weights_after_loading`` / ``apply`` use."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
        self.weight_scale_inv.format_ue8m0 = True
        self.input_scale = None
        self.logical_widths = [N]
        self.output_size_per_partition = N
        self.input_size_per_partition = K
        self.orig_dtype = torch.bfloat16
        self.weight_block_size = [BLOCK, BLOCK]
        self.prefix = "test.dense"


def _config(block_size=(BLOCK, BLOCK)):
    """Minimal ``Fp8Config`` stand-in for the V4.1 dense checkpoint format.

    ``convert_mxfp8_to_block_fp8`` / ``scale_fmt`` are read by
    ``Fp8LinearMethod.__init__``; the values mirror a native fp8 checkpoint.
    """
    return SimpleNamespace(
        weight_block_size=list(block_size),
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        use_mxfp8=False,
        convert_mxfp8_to_block_fp8=None,
        scale_fmt="ue8m0",
    )


def _make_case(seed: int = 0, scale_form: str = "e8m0"):
    """Random bf16 -> V4.1 block-fp8 -> (fp8 weight, scale, fp32 reference)."""
    torch.manual_seed(seed)
    reference_bf16 = torch.randn(N, K, dtype=torch.bfloat16) * 0.5
    qweight, scale_e8m0 = quantize_block_fp8(reference_bf16, block=BLOCK)
    reference = dequant_block_fp8(qweight, scale_e8m0, block=BLOCK)
    if scale_form == "e8m0":
        scale = scale_e8m0
    elif scale_form == "fp32":
        # What the loader leaves in the fp32 weight_scale_inv parameter.
        scale = e8m0_to_float(scale_e8m0)
    elif scale_form == "uint8":
        scale = scale_e8m0.view(torch.uint8)
    else:  # pragma: no cover - test bug
        raise ValueError(scale_form)
    return qweight, scale.contiguous(), reference


def _method(monkeypatch, capability, mode="auto"):
    monkeypatch.setattr(fp8_mod, "_is_cuda", True)
    monkeypatch.setattr(fp8_mod, "get_device_capability", lambda: capability)
    # SM80-SM89 auto-enables Marlin today; make it explicit so the test fails
    # if the dequant gate ever stops overriding it.
    monkeypatch.setattr(fp8_mod, "can_auto_enable_marlin_fp8", lambda: True)
    if mode is None:
        monkeypatch.delenv(ENV_NAME, raising=False)
    else:
        monkeypatch.setenv(ENV_NAME, mode)
    return Fp8LinearMethod(_config())


@pytest.mark.parametrize(
    "capability, mode, expected",
    [
        ((8, 6), "auto", True),
        ((9, 0), "auto", False),
        ((8, 6), "off", False),
        ((8, 6), "0", False),
        ((8, 6), "on", True),
        ((9, 0), "1", True),
    ],
)
def test_capability_env_gate(monkeypatch, capability, mode, expected):
    """auto fires only below SM90; on/off override it; off keeps Marlin."""
    method = _method(monkeypatch, capability, mode)
    assert method.dequant_block_to_bf16 is expected
    if expected:
        # The dequant path must own the layer, so auto-Marlin is suppressed.
        assert method.use_marlin is False
    else:
        assert method.use_marlin is True
    assert method.block_quant is True


def test_sm86_process_weights_dequants_to_bf16(monkeypatch):
    """SM86: weight becomes bf16, scales are dropped, Marlin is off."""
    method = _method(monkeypatch, (8, 6))
    qweight, scale, reference = _make_case()
    layer = FakeFp8Layer(qweight, scale)

    method.process_weights_after_loading(layer)

    assert method.use_marlin is False
    assert layer.weight.dtype == torch.bfloat16
    assert layer.weight.shape == (N, K)  # same [out, in] layout as the fp8 weight
    assert layer.weight_scale_inv is None
    assert layer.input_scale is None
    assert layer._block_fp8_dequanted_to_bf16 is True
    # E4M3 values and pow2 scales are exact in bf16, so this is bit-exact.
    assert torch.equal(layer.weight, reference.to(torch.bfloat16))


def test_sm86_dequant_accepts_both_scale_containers(monkeypatch):
    """ue8m0 bytes and already-decoded fp32 scales must agree exactly."""
    _method(monkeypatch, (8, 6))
    qweight, e8m0_scale, reference = _make_case(seed=1, scale_form="e8m0")
    expected = reference.to(torch.bfloat16)
    for name, scale in (
        ("e8m0", e8m0_scale),
        ("fp32", e8m0_to_float(e8m0_scale)),
        ("uint8", e8m0_scale.view(torch.uint8)),
    ):
        got = dequant_block_fp8_ue8m0(qweight, scale, block=BLOCK)
        assert torch.equal(got, expected), name
    # Layout check: transposing weight and scale together must not reproduce
    # the [out, in] result (i.e. the helper respects the row-major layout).
    wrong = dequant_block_fp8_ue8m0(
        qweight.t().contiguous(), e8m0_scale.t().contiguous(), block=BLOCK
    )
    assert not torch.equal(wrong, expected)


def test_sm86_apply_is_plain_bf16_linear(monkeypatch):
    """``apply`` must skip activation quantization and match F.linear."""
    method = _method(monkeypatch, (8, 6))
    qweight, scale, reference = _make_case(seed=2)
    layer = FakeFp8Layer(qweight, scale)
    method.process_weights_after_loading(layer)
    ref_weight = reference.to(torch.bfloat16)

    torch.manual_seed(3)
    for shape in ((4, K), (2, 3, K)):
        x = torch.randn(*shape, dtype=torch.bfloat16)
        out = method.apply(layer, x)
        expected = F.linear(x, ref_weight)
        assert out.shape == (*shape[:-1], N)
        assert out.dtype == torch.bfloat16
        assert torch.allclose(out, expected, atol=1e-3, rtol=1e-3)

    # A pre-quantized (fp8, per-token-group scale) activation tuple, as a fused
    # RMSNorm+FP8 producer would hand it over: dequantized, not quantized again.
    x = torch.randn(4, K, dtype=torch.bfloat16)
    xq, x_scale = _quantize_act(x, group=BLOCK)
    out = method.apply(layer, (xq, x_scale))
    x_deq = _dequant_act(xq, x_scale, group=BLOCK)
    assert torch.allclose(
        out, F.linear(x_deq.to(torch.bfloat16), ref_weight), atol=1e-3, rtol=1e-3
    )


def test_process_weights_is_idempotent(monkeypatch):
    """A repeated post-load pass must not fall through to the fp8 tail."""
    method = _method(monkeypatch, (8, 6))
    qweight, scale, _ = _make_case(seed=4)
    layer = FakeFp8Layer(qweight, scale)
    method.process_weights_after_loading(layer)
    first = layer.weight.clone()
    method.process_weights_after_loading(layer)
    assert layer.weight.dtype == torch.bfloat16
    assert torch.equal(layer.weight, first)


def test_sm80_128_block_keeps_marlin(monkeypatch):
    """Only the V4.1 [32,32] format is taken over; 128x128 keeps Marlin."""
    monkeypatch.setattr(fp8_mod, "_is_cuda", True)
    monkeypatch.setattr(fp8_mod, "get_device_capability", lambda: (8, 6))
    monkeypatch.setattr(fp8_mod, "can_auto_enable_marlin_fp8", lambda: True)
    monkeypatch.setenv(ENV_NAME, "auto")
    method = Fp8LinearMethod(_config(block_size=(128, 128)))
    assert method.dequant_block_to_bf16 is False
    assert method.use_marlin is True


def test_sm90_does_not_dequantize(monkeypatch):
    """Hopper keeps the native fp8 path; the flags stay untouched."""
    method = _method(monkeypatch, (9, 0))
    assert method.dequant_block_to_bf16 is False
    assert method.block_quant is True
    assert method.use_marlin is True  # auto-Marlin still wins here (test stub)
    # No process_weights_after_loading call: that needs the real fp8 kernels.


def test_off_keeps_existing_behaviour(monkeypatch):
    """=off restores today's auto-Marlin routing for [32,32] on SM86."""
    method = _method(monkeypatch, (8, 6), mode="off")
    assert method.dequant_block_to_bf16 is False
    assert method.use_marlin is True


# --------------------------------------------------------------------------- #
# helpers local to the test (independent of the code under test)
# --------------------------------------------------------------------------- #
def _quantize_act(x: torch.Tensor, group: int = BLOCK):
    fp8_max = 448.0
    groups = x.to(torch.float32).reshape(x.shape[0], -1, group)
    amax = groups.abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2(amax.clamp_min(1e-30) / fp8_max)).clamp(-127, 127)
    scale = torch.pow(2.0, exponent)
    q = (groups / scale[..., None]).clamp(-fp8_max, fp8_max).reshape_as(x)
    return q.to(torch.float8_e4m3fn), scale


def _dequant_act(q: torch.Tensor, scale: torch.Tensor, group: int = BLOCK):
    k = q.shape[-1]
    view = q.to(torch.float32).reshape(q.shape[0], k // group, group)
    return (view * scale[..., None]).reshape(q.shape)
