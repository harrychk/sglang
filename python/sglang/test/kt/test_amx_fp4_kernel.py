"""AMXFP4: MXFP4 weights consumed directly by AMX BF16 tiles.

Three layers of coverage, all CPU only:

* ``test_amxfp4_pack_layout_matches_dequant`` -- re-implements the kernel's
  weight repack (16x16 byte transpose into AMX VNNI chunk order) and its
  in-register decode (E2M1 LUT + E8M0 exponent add) in numpy and checks it
  against the reference ``dequant_mxfp4`` on the real layer-6 fixture.  This
  pins the byte layout contract the C++ buffer implements.
* ``test_amxfp4_registered`` -- the pybind entry point exists when AMX is
  compiled in.
* ``test_amxfp4_kernel_matches_mxfp4_kernel`` -- drives ``AMXFP4_MOE`` and the
  existing AVX512 ``AMXFP4_KGroup_MOE`` from the same real expert weights and
  the same input, and compares against a float64 torch reference.  Same
  weights + same decode means the only difference is fp32 accumulation order.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tests_tools.tiny_model import MXFP4_BLOCK, dequant_mxfp4, e8m0_to_float

pytestmark = pytest.mark.cpu

_REPO = Path(__file__).resolve().parents[5]
FIXTURE = _REPO / ".cache" / "fixtures" / "layer6.safetensors"
EXPERT = "layers.6.ffn.experts.0"
HIDDEN = 5120
INTER = 2304
TOPK = 2
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _load_fixture(name: str) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(FIXTURE), framework="pt") as f:
        return f.get_tensor(f"{EXPERT}.{name}")


def _pack_vnni_chunks(packed: np.ndarray) -> np.ndarray:
    """[n, k/2] row-major nibbles -> the kernel's chunk-transposed layout.

    chunk block (nb, g) holds 16 chunks of 16 bytes:
      chunk[kp][j] = packed[nb*16 + j][g*16 + kp]
    """
    n, kh = packed.shape
    k = kh * 2
    groups = k // MXFP4_BLOCK
    assert n % 16 == 0 and kh == groups * (MXFP4_BLOCK // 2)
    view = packed.reshape(n // 16, 16, groups, MXFP4_BLOCK // 2)
    # -> (nb, g, kp, j)
    return view.transpose(0, 2, 3, 1).copy()


def _decode_chunks(chunks: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Chunk-transposed nibbles + E8M0 codes -> bf16 values in VNNI tile order.

    Returns [nb, g, 16 chunks, 16 rows, 2] bf16 bits: exactly one AMX B tile per
    (nb, g) with row kp = [n0 k2kp, n0 k2kp+1, n1 k2kp, ...].
    """
    nb, g, kp, j = chunks.shape
    lo = chunks & 0x0F
    hi = (chunks >> 4) & 0x0F
    vals = np.empty((nb, g, kp, j, 2), dtype=np.float32)
    vals[..., 0] = np.where(lo & 0x8, -E2M1[lo & 0x7], E2M1[lo & 0x7])
    vals[..., 1] = np.where(hi & 0x8, -E2M1[hi & 0x7], E2M1[hi & 0x7])
    # E8M0 code c -> 2^(c-127), applied as an exact exponent add in the kernel
    scale = np.pow(2.0, codes.astype(np.int32) - 127).astype(np.float32)
    out = vals * scale[:, :, None, :, None]
    return torch.from_numpy(out).to(torch.bfloat16)


def test_amxfp4_pack_layout_matches_dequant() -> None:
    if not FIXTURE.exists():
        pytest.skip(f"missing {FIXTURE}")
    for name in ("w1", "w2"):
        packed_t = _load_fixture(f"{name}.weight").view(torch.uint8)
        packed = packed_t.numpy()
        scale = _load_fixture(f"{name}.scale").view(torch.uint8)
        chunks = _pack_vnni_chunks(packed)
        codes = scale.numpy()  # [n, k/32]
        codes_nb = codes.reshape(-1, 16, codes.shape[1]).transpose(0, 2, 1)  # (nb, g, j)

        got_tile = _decode_chunks(chunks, codes_nb)  # (nb, g, kp, j, 2)

        # Kernel tile order -> logical [n, k]: value (n = nb*16+j, k = g*32+2kp+t)
        nb, g, kp, j, _ = got_tile.shape
        # (nb, j, g, kp, t) is already logical [n][k] with k = g*32 + 2*kp + t
        got = got_tile.permute(0, 3, 1, 2, 4).reshape(nb * 16, g * kp * 2)

        ref = dequant_mxfp4(packed_t, scale).to(torch.bfloat16)
        assert got.shape == ref.shape
        assert torch.equal(got, ref), (
            f"{name}: AMXFP4 pack/decode is not bit-identical to dequant_mxfp4 "
            f"(mismatches={(got != ref).sum().item()}/{got.numel()})"
        )


def _import_ext():
    """kt_kernel registers the `kt_kernel_ext` alias after loading the .so."""
    pytest.importorskip("kt_kernel")
    try:
        import kt_kernel_ext  # noqa: F401
    except ImportError as exc:  # pragma: no cover - build without the extension
        pytest.skip(f"kt_kernel_ext unavailable: {exc}")
    return kt_kernel_ext


def test_amxfp4_registered() -> None:
    ext = _import_ext()
    moe = getattr(ext, "moe", None)
    assert moe is not None
    assert hasattr(moe, "AMXFP4_MOE"), "AMXFP4_MOE binding missing (needs AMX-BF16 build)"
    assert hasattr(moe, "AMXFP4_KGroup_MOE"), "reference MXFP4 binding missing"


def _direct_moe(class_name: str, cfg, gate, up, down, gate_s, up_s, down_s):
    import kt_kernel  # noqa: F401  registers the kt_kernel_ext alias
    import kt_kernel_ext

    moe_cfg = kt_kernel_ext.moe.MOEConfig(1, TOPK, HIDDEN, INTER)
    moe_cfg.layer_idx = 6
    moe_cfg.pool = cfg
    moe_cfg.max_len = 64
    moe_cfg.swiglu_limit = 10.0
    p2l = torch.arange(1, dtype=torch.int64)
    moe_cfg.physical_to_logical_map = p2l.data_ptr()
    moe_cfg.quant_config.bits = 4
    moe_cfg.quant_config.group_size = 32
    moe_cfg.quant_config.zero_point = False
    moe_cfg.gate_projs = [[t.data_ptr() for t in gate]]
    moe_cfg.up_projs = [[t.data_ptr() for t in up]]
    moe_cfg.down_projs = [[t.data_ptr() for t in down]]
    moe_cfg.gate_scales = [[t.data_ptr() for t in gate_s]]
    moe_cfg.up_scales = [[t.data_ptr() for t in up_s]]
    moe_cfg.down_scales = [[t.data_ptr() for t in down_s]]
    moe = getattr(kt_kernel_ext.moe, class_name)(moe_cfg)
    moe.load_weights()
    return moe


def _forward(moe, x: torch.Tensor) -> torch.Tensor:
    t = x.shape[0]
    x_np = np.ascontiguousarray(x.view(torch.uint16).numpy())
    ids = np.zeros((t, TOPK), dtype=np.int64)  # single expert, all slots
    w = np.full((t, TOPK), 1.0 / TOPK, dtype=np.float32)
    out = np.zeros((t, HIDDEN), dtype=np.uint16)
    qlen = np.array([t], dtype=np.int32)
    moe.forward(qlen.ctypes.data, TOPK, ids.ctypes.data, w.ctypes.data, x_np.ctypes.data, out.ctypes.data, False)
    return torch.from_numpy(out.view(np.int16)).view(torch.bfloat16).float()


@pytest.mark.parametrize("tokens", [4, 16])
@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="kt_kernel pins the CPU expert buffers in CUDA memory",
)
def test_amxfp4_kernel_matches_mxfp4_kernel(tokens: int) -> None:
    if not FIXTURE.exists():
        pytest.skip(f"missing {FIXTURE}")
    ext = _import_ext()
    if not hasattr(ext.moe, "AMXFP4_MOE"):
        pytest.skip("AMXFP4_MOE not compiled in")

    packed = {n: _load_fixture(f"{n}.weight").view(torch.uint8).contiguous() for n in ("w1", "w3", "w2")}
    scale = {n: _load_fixture(f"{n}.scale").view(torch.uint8) for n in ("w1", "w3", "w2")}
    scales_bf16 = {}
    for n in ("w1", "w3", "w2"):
        raw = scale[n].to(torch.int32)
        bits = torch.where(raw == 0, torch.full_like(raw, 0x0040), raw << 7)
        scales_bf16[n] = bits.to(torch.int16).view(torch.bfloat16).contiguous()

    from kt_kernel import KTMoEWrapper

    pool_wrapper = KTMoEWrapper(
        layer_idx=6,
        num_experts=1,
        num_experts_per_tok=TOPK,
        hidden_size=HIDDEN,
        moe_intermediate_size=INTER,
        gpu_experts_mask=None,
        cpuinfer_threads=16,
        threadpool_count=2,
        weight_path=str(_REPO / ".cache" / "fixtures"),
        chunked_prefill_size=64,
        method="AMXFP4",
        max_deferred_experts_per_token=0,
        numa_nodes=[0, 1],
        swiglu_limit=10.0,
    )
    pool = pool_wrapper.cpu_infer.backend_

    args = (pool, [packed["w1"]], [packed["w3"]], [packed["w2"]], [scales_bf16["w1"]], [scales_bf16["w3"]],
            [scales_bf16["w2"]])
    amx = _direct_moe("AMXFP4_MOE", *args)
    ref_k = _direct_moe("AMXFP4_KGroup_MOE", *args)

    g = torch.Generator().manual_seed(11)
    x = (torch.randn(tokens, HIDDEN, generator=g) * 0.05).to(torch.bfloat16)
    got = _forward(amx, x)
    ref = _forward(ref_k, x)

    d = (got - ref).abs()
    rel = d.mean() / ref.abs().mean().clamp_min(1e-9)
    assert torch.isfinite(got).all()
    # Same weights, same exact FP4 decode: only the fp32 accumulation order can
    # differ, so agreement is at the bf16-output ulp level (measured 9e-10).
    assert d.max().item() < 1e-4, f"max_abs={d.max().item():.3e}"
    assert rel.item() < 1e-5, f"rel_mean={rel.item():.3e}"

    # float64 reference on the same real weights (decode is exact, so the only
    # error source is the fp32 accumulation order)
    w1 = dequant_mxfp4(packed["w1"], scale["w1"]).to(torch.float64)
    w3 = dequant_mxfp4(packed["w3"], scale["w3"]).to(torch.float64)
    w2 = dequant_mxfp4(packed["w2"], scale["w2"]).to(torch.float64)
    xf = x.double()
    gate_v = (xf @ w1.T).clamp(max=10.0)
    up_v = (xf @ w3.T).clamp(-10.0, 10.0)
    act = (torch.nn.functional.silu(gate_v) * up_v) @ w2.T
    ref64 = act.float()
    d64 = (got - ref64).abs()
    rel64 = d64.mean() / ref64.abs().mean().clamp_min(1e-9)
    assert rel64.item() < 1e-2, f"vs float64 rel_mean={rel64.item():.3e}"
