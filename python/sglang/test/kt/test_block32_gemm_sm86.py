"""M3a: the 32x32-block fp8 GEMM with ue8m0 scales on SM86 (Ampere/Ada).

The V4.1 checkpoint's non-expert linears are E4M3 with ``[32, 32]`` blocks and
ue8m0 scales. SM86 has no fp8 tensor-core ``mma`` -- and Triton refuses the
``fp8e4nv`` dtype there altogether -- so the new Triton block GEMM takes the
operands as raw bytes, decodes E4M3 to bf16 and uses the bf16 tensor cores.
These tests pin that decode, the kernel's arithmetic, and the dispatcher's
pre-Ada/Hopper selection.

Every kernel runs under ``TRITON_INTERPRET=1`` so it can run on CPU at all,
hence the small shapes (M=64, N=128, K=256). The interpreter stores bf16 as raw
uint16, so an unpatched bf16 ``tl.dot`` multiplies bit patterns; the autouse
fixture below widens bf16 dot operands to fp32 for the interpreted run only.
It also truncates rather than rounds fp32->bf16 stores (hardware rounds), which
is why the GEMM comparisons allow ~1 bf16 ulp of output error (the 2e-2
tolerance) while the decode test can compare values exactly.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm import fp8_kernel

from tests_tools.tiny_model import (
    E8M0_BIAS,
    FP8_MAX,
    dequant_block_fp8,
    e8m0_to_float,
    quantize_block_fp8,
)

pytestmark = [pytest.mark.cpu, pytest.mark.interpret]

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_requires_interpreter = pytest.mark.skipif(
    not _INTERPRET,
    reason="the Triton kernel needs TRITON_INTERPRET=1 to run on CPU",
)

# Checkpoint block layout and the A6000-sized tile used by the tests.
BLOCK = 32
M, N, K = 64, 128, 256
ATOL = RTOL = 2e-2


@pytest.fixture(scope="module", autouse=True)
def _interpreter_bf16_dot():
    """Teach Triton's interpreter to do a real bf16 ``tl.dot``.

    ``triton.runtime.interpreter`` keeps bf16 as raw uint16 and hands it to
    ``np.matmul``, i.e. multiplies the bit patterns (results around 1e10).
    Widen both operands through the interpreter's own fp32 converter first so
    the upcast kernel can be checked numerically on CPU. Nothing here touches
    the CUDA lowering.
    """
    if not _INTERPRET:
        yield
        return

    from triton.runtime import interpreter as ti

    original_create_dot = ti.InterpreterBuilder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        if a.dtype == tl.bfloat16 and b.dtype == tl.bfloat16:
            lhs = ti._convert_float(a.data, a.dtype, tl.float32, None).view(np.float32)
            rhs = ti._convert_float(b.data, b.dtype, tl.float32, None).view(np.float32)
            acc = np.matmul(lhs, rhs, dtype=np.float32) + d.data
            return ti.TensorHandle(acc, d.dtype.scalar)
        return original_create_dot(
            self, a, b, d, input_precision, max_num_imprecise_acc
        )

    ti.InterpreterBuilder.create_dot = create_dot
    try:
        yield
    finally:
        ti.InterpreterBuilder.create_dot = original_create_dot


def _quantize_act_ue8m0(x: torch.Tensor, block: int = BLOCK):
    """Per-token-group E4M3 + ue8m0 scales, as the runtime quantizes activations.

    ``sglang_per_token_group_quant_fp8(..., scale_ue8m0=True)`` produces the
    same power-of-two exponents, one scale per (row, 32-wide K group) rather
    than per 32-row tile; doing it in torch keeps this test CPU-only.
    """
    groups = x.to(torch.float32).reshape(x.shape[0], -1, block)
    amax = groups.abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2(amax.clamp_min(1e-30) / FP8_MAX)).clamp(-127, 127)
    scale = torch.pow(2.0, exponent)
    q = (groups / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).reshape_as(x)
    scale_u8 = (exponent.to(torch.int32) + E8M0_BIAS).to(torch.uint8)
    return q.to(torch.float8_e4m3fn), scale_u8.view(torch.float8_e8m0fnu)


def _dequant_act_ue8m0(q: torch.Tensor, scale: torch.Tensor, block: int = BLOCK):
    groups = q.to(torch.float32).reshape(q.shape[0], -1, block)
    return (groups * e8m0_to_float(scale)[..., None]).reshape_as(q)


def _make_case(m: int = M, n: int = N, k: int = K, seed: int = 0):
    """fp8 operands, ue8m0 scales and the fp32 dequantized ``A @ B.T``."""
    torch.manual_seed(seed)
    a = torch.randn(m, k, dtype=torch.bfloat16) * 0.5
    b = torch.randn(n, k, dtype=torch.bfloat16) * 0.5
    A, As = _quantize_act_ue8m0(a.to(torch.float32))
    B, Bs = quantize_block_fp8(b)
    assert A.shape == (m, k) and A.dtype == torch.float8_e4m3fn
    assert As.shape == (m, k // BLOCK) and As.dtype == torch.float8_e8m0fnu
    assert B.shape == (n, k) and Bs.shape == (n // BLOCK, k // BLOCK)
    ref = _dequant_act_ue8m0(A, As) @ dequant_block_fp8(B, Bs).T
    return A, B, As, Bs, ref


def _run_upcast_kernel(A, B, As, Bs, block_k: int = BLOCK, block_m: int = 64):
    """Launch the new kernel directly; ``As``/``Bs`` must be fp32 scales.

    As in the launcher, the fp8 operands are handed over as raw bytes because
    Triton has no E4M3 dtype on SM8x. The checkpoint's ue8m0 bytes are exact
    powers of two, and the runtime stores them in fp32 (``format_ue8m0``), so
    ``e8m0_to_float`` here reproduces the production operand rather than
    approximating it.
    """
    m, k = A.shape
    n = B.shape[0]
    a_bytes, b_bytes = A.view(torch.uint8), B.view(torch.uint8)
    C = torch.empty(m, n, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, BLOCK),)
    fp8_kernel._w8a8_block_fp8_matmul_bf16_upcast[grid](
        a_bytes,
        b_bytes,
        C,
        As,
        Bs,
        m,
        n,
        k,
        BLOCK,
        BLOCK,
        A.stride(0),
        A.stride(1),
        B.stride(1),
        B.stride(0),
        C.stride(0),
        C.stride(1),
        As.stride(0),
        As.stride(1),
        Bs.stride(1),
        Bs.stride(0),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=BLOCK,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=32,
        needs_masking=(k % block_k != 0),
    )
    return C


@pytest.fixture()
def simulated_sm86(monkeypatch):
    """Make the dispatcher believe it is on an A6000 (capability 8.6)."""
    monkeypatch.setattr(fp8_kernel, "_is_cuda", True)
    monkeypatch.setattr(fp8_kernel, "get_device_capability", lambda *a, **kw: (8, 6))
    monkeypatch.setattr(
        fp8_kernel, "get_device_name", lambda *a, **kw: "NVIDIA_RTX_A6000"
    )
    fp8_kernel._is_pre_ada.cache_clear()
    try:
        yield
    finally:
        fp8_kernel._is_pre_ada.cache_clear()


@_requires_interpreter
def test_e4m3_decode_matches_torch() -> None:
    """Every E4M3FN byte except NaN must decode exactly through the kernel.

    This pins the hand-written byte decoder against torch's own E4M3
    semantics; B is the identity, so the GEMM reads the decoded A back out.
    """
    patterns = torch.arange(256, dtype=torch.uint8).reshape(1, 256)
    A = patterns.view(torch.float8_e4m3fn)
    B = torch.eye(256, dtype=torch.float32).to(torch.float8_e4m3fn)  # 1.0 is exact
    C = _run_upcast_kernel(
        A,
        B,
        torch.ones(1, 256 // BLOCK),
        torch.ones(256 // BLOCK, 256 // BLOCK),
    )
    ref = A.float().reshape(-1)
    finite = torch.isfinite(ref)
    assert int(finite.sum()) == 254  # only 0x7F / 0xFF are NaN
    assert torch.equal(C.float().reshape(-1)[finite], ref[finite])


@_requires_interpreter
@pytest.mark.parametrize(("m", "n"), [(64, 128), (48, 96)])
def test_upcast_kernel_matches_dequant_reference(m: int, n: int) -> None:
    # (48, 96) leaves partial M/N tiles, exercising the explicit masks.
    A, B, As, Bs, ref = _make_case(m, n)
    C = _run_upcast_kernel(A, B, e8m0_to_float(As), e8m0_to_float(Bs))
    assert C.shape == (m, n) and C.dtype == torch.bfloat16
    assert torch.allclose(C.float(), ref, atol=ATOL, rtol=RTOL), (
        (C.float() - ref).abs().max().item()
    )


@_requires_interpreter
def test_upcast_kernel_scale_stepping_inside_a_block() -> None:
    # BLOCK_SIZE_K=16 splits every 32-wide K block into two tiles, so the A/B
    # scale pointers must advance only after the second tile.
    A, B, As, Bs, ref = _make_case()
    C = _run_upcast_kernel(
        A, B, e8m0_to_float(As), e8m0_to_float(Bs), block_k=BLOCK // 2
    )
    assert torch.allclose(C.float(), ref, atol=ATOL, rtol=RTOL), (
        (C.float() - ref).abs().max().item()
    )


@_requires_interpreter
def test_dispatcher_uses_upcast_kernel_on_sm86(simulated_sm86, monkeypatch) -> None:
    A, B, As, Bs, ref = _make_case()
    assert fp8_kernel._is_pre_ada()

    # Record which kernel the dispatcher really launches: on the interpreter
    # even an fp8-dot kernel would produce the right numbers, so the choice
    # itself has to be asserted.
    chosen = {}
    select = fp8_kernel.select_w8a8_block_fp8_matmul_kernel

    def record_select(m, n, meta):
        chosen["kernel"] = select(m, n, meta)
        return chosen["kernel"]

    monkeypatch.setattr(
        fp8_kernel, "select_w8a8_block_fp8_matmul_kernel", record_select
    )
    C = fp8_kernel.w8a8_block_fp8_matmul_triton(
        A,
        B,
        e8m0_to_float(As),
        e8m0_to_float(Bs),
        [BLOCK, BLOCK],
        output_dtype=torch.bfloat16,
    )
    assert chosen["kernel"] is fp8_kernel._w8a8_block_fp8_matmul_bf16_upcast
    assert C.shape == (M, N) and C.dtype == torch.bfloat16
    assert torch.allclose(C.float(), ref, atol=ATOL, rtol=RTOL), (
        (C.float() - ref).abs().max().item()
    )


def test_selects_bf16_upcast_only_before_hopper(monkeypatch) -> None:
    """Pure-CPU: the dispatcher's seam is capability major < 9 on CUDA."""
    if fp8_kernel._is_hip:
        pytest.skip("HIP keeps its own gfx1250/unrolled selection")
    meta = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": BLOCK,
        "BLOCK_SIZE_K": BLOCK,
        "GROUP_SIZE_M": 32,
        "num_stages": 3,
    }
    upcast = fp8_kernel._w8a8_block_fp8_matmul_bf16_upcast
    fp8_dot = fp8_kernel._w8a8_block_fp8_matmul
    monkeypatch.setattr(fp8_kernel, "_is_cuda", True)
    try:
        for capability, expected in (
            ((8, 0), upcast),  # A100 / SM80
            ((8, 6), upcast),  # A6000 / SM86 -- the target
            ((8, 9), upcast),  # Ada / SM89
            ((9, 0), fp8_dot),  # Hopper keeps the native fp8 dot
            ((10, 0), fp8_dot),  # Blackwell
        ):
            monkeypatch.setattr(
                fp8_kernel,
                "get_device_capability",
                lambda *a, _cap=capability, **kw: _cap,
            )
            fp8_kernel._is_pre_ada.cache_clear()
            assert fp8_kernel._is_pre_ada() is (capability[0] < 9)
            kernel = fp8_kernel.select_w8a8_block_fp8_matmul_kernel(M, N, meta)
            assert kernel is expected, capability
    finally:
        fp8_kernel._is_pre_ada.cache_clear()
    # Without CUDA (this CPU-only environment), keep the existing fp8-dot path.
    monkeypatch.setattr(fp8_kernel, "_is_cuda", False)
    fp8_kernel._is_pre_ada.cache_clear()
    assert fp8_kernel._is_pre_ada() is False
    assert fp8_kernel.select_w8a8_block_fp8_matmul_kernel(M, N, meta) is fp8_dot


def test_upcast_num_stages_fit_sm86_smem() -> None:
    # Default 64x32x32 tile keeps the tuned 3 stages...
    default = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": BLOCK,
        "BLOCK_SIZE_K": BLOCK,
        "num_stages": 3,
    }
    assert fp8_kernel._cap_upcast_num_stages(default) == 3
    # ...while a Hopper-style 128-cube 4-stage schedule is cut to one stage.
    oversized = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "num_stages": 4,
    }
    assert fp8_kernel._cap_upcast_num_stages(oversized) == 1
