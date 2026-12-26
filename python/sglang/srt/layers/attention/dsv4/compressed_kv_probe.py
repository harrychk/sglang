"""Env-gated probe: store the target compressed KV on the official FP4 grid.

Official DeepSeek-V4.1 (fastllm ``--kv_cache_dtype fp4_e2m1``) stores the
compressed KV as FP4 E2M1 codes with one E4M3 scale per 16 channels: 288 B per
token, and *bit-lossless*, because the compressor's fake quantization already
produces ``q * e4m3_scale`` values with ``q`` on the E2M1 grid. Our SM86 stack
writes those same latents into the V4 584 B row instead (448 e4m3 values with a
per-64 ue8m0 scale, 64 RoPE values in bf16), so every NoPE value is rounded a
second time onto an fp8 grid: up to 2^-4 relative error.

``SGLANG_DSV41_COMPRESSED_KV_FAKE_FP4`` selects what the ratio-1/2 compressed
KV write path stores (the 2.5 rows/token of the official budget). Default off:

* ``0`` / unset -- current behaviour: the official E4M3-scale FP4 rounding
  (``_rope_fq4(..., compressed_kv=True)``, identical to the reference
  ``DeepSeekV41QuantizeKV``), then the fp8 V4 store.
* ``1`` / ``e4m3`` -- enforce the official E2M1-per-16 / E4M3-scale grid at the
  write boundary. Replaces the upstream quantization with the same math, so it
  is bit-identical by construction on this stack; it is the machinery control
  (extra torch ops + graph capture must not move any number).
* ``pow2`` -- E2M1 per 16 channels with a power-of-two scale (UE8M0) instead of
  E4M3. Every such value is exact in the V4 e4m3 payload, whose block scale is a
  ue8m0 power of two, so this arm emulates the official *lossless* FP4 storage
  inside the existing 584 B layout. The grid is up to 2x coarser than the
  E4M3-scale one (a power-of-two rounding of ``amax / 6``), i.e. the arm
  perturbs the compressed KV by more than the fp8 re-round it is bounding.

Scope: only the ratio-1/2 kv_source layers that own compressed latents. SWA KV,
the draft KV ring and the indexer keys are untouched.
"""

from __future__ import annotations

import os
from typing import Optional

_MODE: Optional[str] = None

ENV = "SGLANG_DSV41_COMPRESSED_KV_FAKE_FP4"


def compressed_kv_probe_mode() -> str:
    """``""`` (off), ``"e4m3"`` or ``"pow2"``; read once per process."""
    global _MODE
    if _MODE is None:
        raw = os.environ.get(ENV, "").strip().lower()
        if raw in ("", "0", "off", "false", "no"):
            _MODE = ""
        elif raw in ("1", "on", "true", "yes", "e4m3", "fp4"):
            _MODE = "e4m3"
        elif raw in ("pow2", "ue8m0"):
            _MODE = "pow2"
        else:
            raise ValueError(
                f"unknown {ENV}={raw!r}; expected 0/1/e4m3/pow2"
            )
    return _MODE


def quantize_compressed_kv(latent, freqs, rope_dim):
    """Rotate the RoPE tail and round once onto the probe's fp4 grid.

    The caller passes the post-norm, pre-RoPE latent ``[n, 512]`` bf16, exactly
    the input of ``_rope_fq4(..., compressed_kv=True)``.
    """
    from sglang.kernels.ops.quantization.fp4_fake_quant import (
        fake_quant_compressed_kv,
        fake_quant_fp4,
    )
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import rope_tail

    rotated = rope_tail(latent, freqs, rope_dim)
    if compressed_kv_probe_mode() == "pow2":
        # One ue8m0 scale per 16 channels: a power of two, so the V4 store's
        # per-64 ue8m0 scale reproduces every code exactly.
        return fake_quant_fp4(rotated, 16)
    # Same math as the reference DeepSeekV41QuantizeKV (E4M3 scale per 16).
    return fake_quant_compressed_kv(rotated)
