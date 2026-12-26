"""One-kernel mHC post + next combine + RMSNorm (S4 tiny-kernel fusion).

The unfused decode path (sm86, non-Blackwell) spends four launches per
hyper-connection seam::

    post   (_mhc_post / mhc_post_tilelang)   R'[i] = post[i]*y + sum_j comb[j][i]*R[j]
    combine(_mhc_combine_kernel)             z      = sum_k pre[k]*R'[k]
    norm   (RMSNorm)                         out    = z * rsqrt(mean(z^2)+eps) * w

``post`` writes ``R'`` (bf16) to global memory, ``combine`` reads it back and
normalizes.  The two can share one CTA per row: this kernel writes ``R'`` for the
next hyper-connection (the residual must stay materialized) and the normalized
sum for the next sublayer, i.e. exactly the ``HcNormed`` shortcut the Blackwell
mega-boundary kernel already produces.

Numerics (same order as the unfused kernels):

* ``acc[i] = post[i]*y`` then ``acc[i] += comb[j, i]*R[j]`` for j = 0..3, fp32,
  matching ``mhc_post_tilelang``'s ``x = c*d; for j: x += a[j,i]*b[j]``.
* ``R'`` is rounded to bf16 in memory before the combine reads it, so the
  combine here rounds through bf16 too (``value.to(bf16).to(f32)``), matching
  ``_mhc_combine_kernel`` writing a bf16 buffer and ``RMSNorm`` reading it.
* The RMS reduction is the same fp32 sum, replicated per output partition
  (``PARTS`` CTAs per row), which is the trick ``hc_combine_norm`` already uses.

Only used for small row counts (decode ``m=1`` builds hit it); everything else
keeps the production path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_HIDDEN = 5120
_HC = 4
_BLOCK = 8192  # next_power_of_2(hidden)


@triton.jit
def _mhc_post_combine_norm_kernel(
    Y,  # [m, H] bf16        sublayer output
    RES,  # [m, HC, H] bf16   current streams
    POST,  # [m, HC] fp32
    COMB,  # [m, HC, HC] fp32
    PRE,  # [m, HC] fp32      this hyper-connection's pre (next combine weights)
    W,  # [H] bf16          next hyper-connection's norm weight
    RES_OUT,  # [m, HC, H] bf16
    OUT,  # [m, H] bf16        normalized next sublayer input
    SY: tl.constexpr,
    SR: tl.constexpr,
    SP: tl.constexpr,
    SC: tl.constexpr,
    SW: tl.constexpr,
    SPRE: tl.constexpr,
    SRO: tl.constexpr,
    SO: tl.constexpr,
    EPS: tl.constexpr,
    PARTS: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    h = tl.arange(0, 8192)
    hm = h < 5120

    y = tl.load(Y + row * SY + h, hm, 0.0).to(tl.float32)

    acc0 = tl.full((8192,), 0.0, tl.float32)
    acc1 = tl.full((8192,), 0.0, tl.float32)
    acc2 = tl.full((8192,), 0.0, tl.float32)
    acc3 = tl.full((8192,), 0.0, tl.float32)

    p0 = tl.load(POST + row * SP + 0).to(tl.float32)
    p1 = tl.load(POST + row * SP + 1).to(tl.float32)
    p2 = tl.load(POST + row * SP + 2).to(tl.float32)
    p3 = tl.load(POST + row * SP + 3).to(tl.float32)
    acc0 += p0 * y
    acc1 += p1 * y
    acc2 += p2 * y
    acc3 += p3 * y

    for j in tl.static_range(4):
        r = tl.load(RES + row * SR + j * 5120 + h, hm, 0.0).to(tl.float32)
        c0 = tl.load(COMB + row * SC + j * 4 + 0).to(tl.float32)
        c1 = tl.load(COMB + row * SC + j * 4 + 1).to(tl.float32)
        c2 = tl.load(COMB + row * SC + j * 4 + 2).to(tl.float32)
        c3 = tl.load(COMB + row * SC + j * 4 + 3).to(tl.float32)
        acc0 += c0 * r
        acc1 += c1 * r
        acc2 += c2 * r
        acc3 += c3 * r

    store_ty = RES_OUT.dtype.element_ty
    b0 = acc0.to(tl.bfloat16)
    b1 = acc1.to(tl.bfloat16)
    b2 = acc2.to(tl.bfloat16)
    b3 = acc3.to(tl.bfloat16)

    # Each output partition writes its own 1/PARTS slice; all parts computed the
    # identical values and the identical RMS statistic.
    pm = hm & (h >= part * (5120 // PARTS)) & (h < (part + 1) * (5120 // PARTS))
    tl.store(RES_OUT + row * SRO + 0 * 5120 + h, b0.to(store_ty), pm)
    tl.store(RES_OUT + row * SRO + 1 * 5120 + h, b1.to(store_ty), pm)
    tl.store(RES_OUT + row * SRO + 2 * 5120 + h, b2.to(store_ty), pm)
    tl.store(RES_OUT + row * SRO + 3 * 5120 + h, b3.to(store_ty), pm)

    # combine on the bf16-rounded streams, exactly as the unfused pair does
    q0 = tl.load(PRE + row * SPRE + 0).to(tl.float32)
    q1 = tl.load(PRE + row * SPRE + 1).to(tl.float32)
    q2 = tl.load(PRE + row * SPRE + 2).to(tl.float32)
    q3 = tl.load(PRE + row * SPRE + 3).to(tl.float32)
    value = (
        q0 * b0.to(tl.float32)
        + q1 * b1.to(tl.float32)
        + q2 * b2.to(tl.float32)
        + q3 * b3.to(tl.float32)
    )
    value = value.to(tl.bfloat16).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(value * value, 0) / 5120 + EPS)
    weight = tl.load(W + h, hm, 0.0).to(tl.float32)
    tl.store(OUT + row * SO + h, (value * inv_rms * weight).to(store_ty), pm)


def mhc_post_combine_norm(
    y: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
):
    """Fused ``post`` + next ``combine`` + RMSNorm for the mHC decode seam.

    Returns ``(updated_streams, normalized_rows)``: the same tensors the
    unfused ``post(...)`` then ``norm(combine(...))`` produce.
    """
    m = y.shape[0]
    assert y.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16
    assert y.shape == (m, _HIDDEN) and y.stride(1) == 1
    assert residual.shape == (m, _HC, _HIDDEN) and residual.stride(2) == 1
    assert post_mix.shape == (m, _HC) and post_mix.stride(1) == 1
    assert comb.shape == (m, _HC, _HC) and comb.stride(2) == 1
    assert pre.shape == (m, _HC) and pre.stride(1) == 1
    assert weight.shape == (_HIDDEN,) and weight.dtype == torch.bfloat16

    updated = torch.empty_like(residual)
    normalized = torch.empty_like(y)
    parts = 4 if m <= 8 else (2 if m <= 48 else 1)
    _mhc_post_combine_norm_kernel[(m, parts)](
        y,
        residual,
        post_mix,
        comb,
        pre,
        weight,
        updated,
        normalized,
        y.stride(0),
        residual.stride(0),
        post_mix.stride(0),
        pre.stride(0),
        comb.stride(0),
        weight.stride(0),
        updated.stride(0),
        normalized.stride(0),
        eps,
        parts,
        num_warps=8,
        num_stages=1,
    )
    return updated, normalized
