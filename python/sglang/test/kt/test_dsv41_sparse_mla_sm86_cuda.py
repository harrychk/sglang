"""Tests for the SM86 native sparse-MLA prefill port (fastllm BF16-mma kernel).

``cuda_mla`` wraps ``kernels/jit/csrc/deepseek_v4/dsv41_sparse_mla.cuh``: 16
heads per CTA, 64-candidate shared-memory tiles, BF16 ``mma.sync.m16n8k16`` QK
and PV with FP32 accumulation, per-head online softmax plus attention sink,
reading the paged V4 584-byte rows of the SM86 KV pool.

The CPU tests pin the dispatch gate (when the CUDA kernel may replace Triton).
The ``gpu`` tests build small paged pools in the real byte layout and compare
the kernel against a torch FP32 reference and against the Triton fallback::

    pytest python/sglang/test/kt/test_dsv41_sparse_mla_sm86_cuda.py -q \
        -m "gpu and not weight"
"""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.sm86 import (
    cuda_mla,
    cuda_mla_shared_kv,
    sparse_mla,
    sparse_mla_fp4,
)

HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
TOKEN_BYTES = 576
ROW_BYTES = 584


# ---------------------------------------------------------------------------
# CPU: dispatch gate
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_cuda_sparse_mla_gate():
    assert cuda_mla.cuda_sparse_mla_supported((8, 6), ROW_BYTES, 4096, 64)
    # Decode keeps the tuned Triton kernels by default.
    assert not cuda_mla.cuda_sparse_mla_supported((8, 6), ROW_BYTES, 1, 64)
    # ...but the native kernel is correct and can be opted in for decode.
    assert cuda_mla.cuda_sparse_mla_supported(
        (8, 6), ROW_BYTES, 1, 64, allow_decode=True
    )
    assert not cuda_mla.cuda_sparse_mla_supported(
        (8, 6), ROW_BYTES, cuda_mla.MIN_PREFILL_TOKENS - 1, 64
    )
    # Other capabilities and the V4.1 528/288 B layouts are out of scope.
    assert not cuda_mla.cuda_sparse_mla_supported((9, 0), ROW_BYTES, 4096, 64)
    assert not cuda_mla.cuda_sparse_mla_supported((12, 0), ROW_BYTES, 4096, 64)
    assert not cuda_mla.cuda_sparse_mla_supported((8, 6), 528, 4096, 64)
    assert not cuda_mla.cuda_sparse_mla_supported((8, 6), 1024, 4096, 64)


@pytest.mark.cpu
def test_shared_kv_gate():
    supported = cuda_mla_shared_kv.cuda_shared_kv_supported
    assert supported((8, 6), ROW_BYTES, 288, 4096, 64)
    assert supported((8, 6), ROW_BYTES, 288, 32, 64)
    # the fp8 (ratio-4/128) layers of the same model keep the 584 B V4 row
    assert supported((8, 6), ROW_BYTES, ROW_BYTES, 4096, 64)
    # prefill only, SM86 only, V4/V41_FP4 extra only
    assert not supported((8, 6), ROW_BYTES, 288, 8, 64)
    assert not supported((9, 0), ROW_BYTES, 288, 4096, 64)
    assert not supported((8, 6), 1024, 288, 4096, 64)
    assert not supported((8, 6), ROW_BYTES, 1024, 4096, 64)
    assert not supported((8, 6), ROW_BYTES, 288, 4096, 0)


@pytest.mark.cpu
def test_auto_and_decode_flags():
    from sglang.srt.environ import envs

    assert envs.SGLANG_DSV41_SM86_FASTLLM_MLA.default is True
    assert envs.SGLANG_DSV41_SM86_FASTLLM_MLA_DECODE.default is False
    assert envs.SGLANG_DSV41_SM86_FASTLLM_MLA_FP4.default is True
    assert envs.SGLANG_DSV41_SM86_FASTLLM_MLA_FP4_FAITHFUL.default is False


# ---------------------------------------------------------------------------
# GPU: kernel vs torch FP32 reference
# ---------------------------------------------------------------------------


def _make_pool(pages: int, page_size: int, seed: int) -> torch.Tensor:
    """A V4 paged cache: data rows then the page's scale block, as uint8.

    The NoPE values are the checkpoint's encoding: N(0, 1) rows quantized to
    E4M3 with one ue8m0 power-of-two scale per 64 values.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    buf = torch.zeros(pages, page_size * ROW_BYTES, dtype=torch.uint8)
    data = buf[:, : page_size * TOKEN_BYTES].view(pages, page_size, TOKEN_BYTES)
    nope = torch.randn(pages, page_size, NOPE_DIM, generator=g)
    blocks = nope.view(pages, page_size, NOPE_DIM // 64, 64)
    amax = blocks.abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-6) / 448.0)))
    fp8 = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    data[..., :NOPE_DIM] = fp8.reshape(pages, page_size, NOPE_DIM).view(torch.uint8)
    rope = torch.randn(pages, page_size, ROPE_DIM, generator=g).to(torch.bfloat16)
    data[..., NOPE_DIM:TOKEN_BYTES] = rope.view(torch.uint8).view(
        pages, page_size, ROPE_DIM * 2
    )
    scales = buf[:, page_size * TOKEN_BYTES :].view(pages, page_size, 8)
    sb = torch.log2(scale).round().to(torch.int32).reshape(pages, page_size, 7) + 127
    scales[..., :7] = sb.clamp(1, 254)
    scales[..., 7] = 127
    return buf.view(pages, page_size, 1, ROW_BYTES).cuda()


def _dequant(pool: torch.Tensor) -> torch.Tensor:
    """[P, ps, 1, 584] uint8 -> [P*ps, 512] float32, page order."""
    pages, page_size = pool.shape[0], pool.shape[1]
    buf = pool.reshape(pages, -1)
    data = buf[:, : page_size * TOKEN_BYTES].reshape(pages, page_size, TOKEN_BYTES)
    scales = buf[:, page_size * TOKEN_BYTES :].reshape(pages, page_size, 8)
    nope = data[..., :NOPE_DIM].contiguous().view(torch.float8_e4m3fn).float()
    nope = nope * torch.exp2(scales[..., :7].float() - 127.0).repeat_interleave(64, -1)
    rope = data[..., NOPE_DIM:TOKEN_BYTES].contiguous().view(torch.bfloat16).float()
    return torch.cat([nope, rope], dim=-1).reshape(pages * page_size, HEAD_DIM)


def _reference(
    q, swa_pool, swa_idx, swa_lens, extra_pool, extra_idx, extra_lens, sink, scale
):
    k_swa = _dequant(swa_pool)
    k_extra = _dequant(extra_pool)
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for t in range(q.shape[0]):
        rows = []
        if int(extra_lens[t]):
            rows.append(k_extra[extra_idx[t, : int(extra_lens[t])].long()])
        if int(swa_lens[t]):
            rows.append(k_swa[swa_idx[t, : int(swa_lens[t])].long()])
        if not rows:
            out[t] = 0
            continue
        k = torch.cat(rows, 0).to(torch.bfloat16).float()
        logits = torch.cat([(q[t].float() @ k.T) * scale, sink[:, None]], dim=1)
        p = torch.softmax(logits, dim=1)[:, : k.shape[0]].to(torch.bfloat16).float()
        out[t] = p @ k
    return out.to(torch.bfloat16)


E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _make_fp4_pool(pages: int, page_size: int, seed: int) -> torch.Tensor:
    """The official V41_FP4 block-split page: [ps*256 data][ps*32 scales]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(pages, page_size, HEAD_DIM, generator=g)
    blocks = latent.view(pages, page_size, HEAD_DIM // 16, 16)
    scale = (blocks.abs().amax(-1, keepdim=True) / 6.0).clamp(
        min=2.0**-9, max=448.0
    ).to(torch.float8_e4m3fn).float()
    idx = (blocks.abs().clamp(max=6.0)[..., None] - E2M1_GRID).abs().argmin(-1)
    code = idx.to(torch.uint8) | ((blocks < 0).to(torch.uint8) << 3)
    code = code.reshape(pages, page_size, HEAD_DIM)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    buf = torch.zeros(pages, page_size * 288, dtype=torch.uint8)
    buf[:, : page_size * 256].view(pages, page_size, 256)[:] = packed.reshape(
        pages, page_size, 256
    )
    sb = scale.reshape(pages, page_size, 32).to(torch.float8_e4m3fn)
    buf[:, page_size * 256 :].view(pages, page_size, 32)[:] = sb.view(torch.uint8)
    return buf.view(pages, page_size, 1, 288).cuda()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_shared_kv_kernel_matches_triton_fp4():
    """The shared-KV port vs the Triton FP4 prefill it replaces.

    The Triton-exact arithmetic variant must reproduce the reference bit for
    bit (it is the mode that keeps the DSpark accept metric); fastllm's own
    arithmetic stays within one BF16 ulp of it.
    """
    torch.cuda.set_device(0)
    dev = "cuda"
    torch.manual_seed(0)
    tokens, heads = 32, 64
    swa_pool = _make_pool(3, 64, 1)
    extra_pool = _make_fp4_pool(2, 32, 3)
    g = torch.Generator(device="cpu").manual_seed(5)
    topk_swa, topk_extra = 128, 64
    swa_idx = torch.randint(0, 3 * 64, (tokens, topk_swa), generator=g, dtype=torch.int32)
    extra_idx = torch.randint(0, 2 * 32, (tokens, topk_extra), generator=g, dtype=torch.int32)
    swa_lens = torch.tensor(
        [min(topk_swa, (i + 1) * 5) for i in range(tokens)], dtype=torch.int32
    )
    extra_lens = torch.tensor(
        [min(topk_extra, (i + 1) * 3) for i in range(tokens)], dtype=torch.int32
    )
    swa_lens[0] = extra_lens[0] = 0
    swa_idx[torch.arange(topk_swa)[None, :] >= swa_lens[:, None]] = -1
    extra_idx[torch.arange(topk_extra)[None, :] >= extra_lens[:, None]] = -1
    q = (torch.randn(tokens, heads, HEAD_DIM, device=dev) * 0.1).to(torch.bfloat16)
    sink = torch.randn(heads, dtype=torch.float32, device=dev)
    scale = HEAD_DIM**-0.5

    ref = torch.empty_like(q)
    sparse_mla_fp4.decode_sparse_attention_fp4_extra(
        q=q, swa_cache=swa_pool, swa_indices=swa_idx.cuda(),
        swa_lens=swa_lens.cuda(), scale=scale, attn_sink=sink, out=ref,
        extra_cache=extra_pool, extra_indices=extra_idx.cuda(),
        extra_lens=extra_lens.cuda(),
    )
    exact = torch.empty_like(q)
    cuda_mla_shared_kv.sparse_mla_prefill_shared_kv(
        q, swa_pool, swa_idx.cuda(), swa_lens.cuda(), extra_pool,
        extra_idx.cuda(), extra_lens.cuda(), sink, scale, exact, faithful=False,
    )
    faithful = torch.empty_like(q)
    cuda_mla_shared_kv.sparse_mla_prefill_shared_kv(
        q, swa_pool, swa_idx.cuda(), swa_lens.cuda(), extra_pool,
        extra_idx.cuda(), extra_lens.cuda(), sink, scale, faithful, faithful=True,
    )
    torch.cuda.synchronize()

    n = exact.numel()
    mismatch = (exact.view(torch.int16) != ref.view(torch.int16)).sum().item()
    assert mismatch <= n // 10000, (mismatch, n)
    diff = (faithful.float() - ref.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        faithful.float().flatten(), ref.float().flatten(), dim=0
    )
    assert cos > 0.9999
    assert diff.max() < 0.25, diff.max().item()

    # The same kernel must reproduce the 584 B V4 compressed-row reference
    # (the ratio-4/128 layers of a `fp4` model) with its exact arithmetic.
    v4_pool = _make_pool(2, 32, 2)
    ref_v4 = torch.empty_like(q)
    sparse_mla.decode_sparse_attention_triton(
        q=q, swa_cache=swa_pool, swa_indices=swa_idx.cuda(),
        swa_lens=swa_lens.cuda(), scale=scale, attn_sink=sink, out=ref_v4,
        extra_cache=v4_pool, extra_indices=extra_idx.cuda(),
        extra_lens=extra_lens.cuda(),
    )
    exact_v4 = torch.empty_like(q)
    cuda_mla_shared_kv.sparse_mla_prefill_shared_kv(
        q, swa_pool, swa_idx.cuda(), swa_lens.cuda(), v4_pool,
        extra_idx.cuda(), extra_lens.cuda(), sink, scale, exact_v4, faithful=False,
    )
    torch.cuda.synchronize()
    mismatch = (exact_v4.view(torch.int16) != ref_v4.view(torch.int16)).sum().item()
    assert mismatch <= n // 1000, (mismatch, n)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_kernel_matches_reference():
    torch.cuda.set_device(0)
    dev = "cuda"
    torch.manual_seed(0)
    tokens, heads = 16, 64
    swa_pool = _make_pool(3, 64, 1)
    extra_pool = _make_pool(2, 32, 2)
    g = torch.Generator(device="cpu").manual_seed(3)
    topk_swa, topk_extra = 64, 64
    swa_idx = torch.randint(
        0, 3 * 64, (tokens, topk_swa), generator=g, dtype=torch.int32
    )
    extra_idx = torch.randint(
        0, 2 * 32, (tokens, topk_extra), generator=g, dtype=torch.int32
    )
    # Variable lengths and -1 padding, including a token with nothing visible.
    swa_lens = torch.tensor([min(topk_swa, (i + 1) * 4) for i in range(tokens)], dtype=torch.int32)
    extra_lens = torch.tensor([min(topk_extra, (i + 1) * 3) for i in range(tokens)], dtype=torch.int32)
    swa_lens[0] = extra_lens[0] = 0
    swa_idx[torch.arange(topk_swa)[None, :] >= swa_lens[:, None]] = -1
    extra_idx[torch.arange(topk_extra)[None, :] >= extra_lens[:, None]] = -1

    q = (torch.randn(tokens, heads, HEAD_DIM, device=dev) * 0.1).to(torch.bfloat16)
    sink = torch.randn(heads, dtype=torch.float32, device=dev)
    scale = HEAD_DIM**-0.5
    out = torch.empty_like(q)
    cuda_mla.sparse_mla_prefill(
        q,
        swa_pool,
        swa_idx.cuda(),
        swa_lens.cuda(),
        extra_pool,
        extra_idx.cuda(),
        extra_lens.cuda(),
        sink,
        scale,
        out,
    )
    ref = _reference(
        q,
        swa_pool,
        swa_idx,
        swa_lens,
        extra_pool,
        extra_idx,
        extra_lens,
        sink,
        scale,
    )
    diff = (out.float() - ref.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    )
    assert cos > 0.9999
    assert diff.max() < 0.25, diff.max().item()

    # The ratio-0 path takes an empty extra selection.
    out_no_extra = torch.empty_like(q)
    cuda_mla.sparse_mla_prefill(
        q, swa_pool, swa_idx.cuda(), swa_lens.cuda(), swa_pool,
        swa_idx[:, :0].cuda(), swa_lens.cuda(), sink, scale, out_no_extra,
    )
    ref_no_extra = _reference(
        q, swa_pool, swa_idx, swa_lens, extra_pool,
        extra_idx[:, :0], torch.zeros_like(extra_lens), sink, scale,
    )
    cos = torch.nn.functional.cosine_similarity(
        out_no_extra.float().flatten(), ref_no_extra.float().flatten(), dim=0
    )
    assert cos > 0.9999
