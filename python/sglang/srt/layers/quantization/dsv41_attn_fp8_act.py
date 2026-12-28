"""DSV4.1 non-expert FP8 target path for pre-Hopper CUDA (SM86).

Why this exists
---------------
The V4.1 checkpoint stores every non-expert linear (attention ``wq_a``/``wkv``/
``wq_b``/``wo_b``, the shared-expert ``gate_up_proj``/``down_proj``, the engram
``wkv`` and the C4 indexer ``wq_b``) as ``[32, 32]`` block-FP8: E4M3 weights
with one UE8M0 (power-of-two) scale per 32x32 block.  The stock SM86 path
expands those weights to BF16 at load (``SGLANG_MXFP8_DENSE_BF16_DEQUANT=auto``)
and runs a BF16 activation GEMM, doubling static weight memory (about 12.8 GB
for V4.1-Flash; 6.4 GB of FP8 weights).

fastllm and the official DeepInfer instead keep the FP8 weights resident and
quantize the activation on the fastllm/official contract:

* prefill (> 8 rows) and 1-row decode: E4M3 activation on a 32-wide block grid
  with ``2**ceil(log2(amax/448))`` (UE8M0) scales;
* 2..8-row verify/draft: **BF16 activation** with the FP8 weight (W8A16), like
  fastllm's ``V41MarlinBf16Input`` / ``precisionRows`` path;
* official DeepInfer additionally runs FP8xFP8 on SM100 tensor cores.

SM86 has no E4M3 tensor-core MMA, so this module reproduces the *precision
contract* rather than the instruction:

* the checkpoint FP8 weight and its UE8M0 scales are kept at load;
* for the FP8-activation modes the existing native Triton quantizer
  (``_act_quant_block32_kernel``) fake-quantizes the BF16 activation to the
  E4M3 block-32 grid and writes the exact BF16 value of the quantized
  activation (E4M3 x 2**k is exactly representable in BF16);
* a new native fused Triton GEMM (``_fused_block32_gemm_kernel``) loads the
  FP8 weight bytes plus the UE8M0 block scales, decodes E4M3 -> BF16 per K
  tile in registers, multiplies by the (quantized or raw BF16) activation and
  accumulates on the BF16 tensor cores in FP32.  **There is no BF16 weight
  copy at load or on first use**: weight memory stays at the FP8 size (plus
  the fp32 block scales, ~0.4% of the FP8 weight bytes).

The fused kernel is capture-safe: it has no host synchronisation, no
data-dependent grid and no allocation of its own.  ``prepare_model_weights``
(the existing pre-capture hook) materialises the fp32 scale view and warms the
two small-M tile configurations outside CUDA-graph capture, so the captured
graph only contains launches.

Env gates (all default off / no effect when off):

* ``SGLANG_DSV41_FP8_NATIVE=1`` -- master gate.  Claims every non-expert
  block-FP8 linear selected by the module/layer selectors.
* ``SGLANG_DSV41_FP8_NATIVE_MODULES`` -- ``all`` (default) or a comma list of
  ``attn`` (``wqkv_a``/``wq_a``/``wkv``), ``attn_wide`` (``wq_b``/``wo_b``),
  ``mlp`` (any ``gate_up_proj``/``down_proj`` under ``mlp``, which includes
  the dense MLP and ``mlp.shared_experts``), ``engram`` (``engram.wkv``) and
  ``indexer`` (``indexer.wq_b``).
* ``SGLANG_DSV41_FP8_NATIVE_LAYERS`` -- ``all`` (default) or comma list /
  ranges of target layer indices; draft (DSpark stage) layers are included
  only by ``all``.
* ``SGLANG_DSV41_FP8_NATIVE_ACT_MODE`` -- ``bf16`` (default; the measured
  best configuration: it keeps the stock BF16 activation contract and only
  changes weight residency, see the A/B in ``.cache/target_fp8_native``),
  ``fastllm`` (the per-M fastllm/official contract: E4M3 activation grid for
  ``M > 8`` and ``M == 1``, raw BF16 for ``2 <= M <= 8``; implemented and
  selectable, but it measured pos1 .3227 / accept 1.686 on DSpark TP2
  thinking, a large regression), or ``quantize`` (E4M3 grid for every M).
* ``SGLANG_DSV41_FP8_NATIVE_KERNEL`` -- ``fused`` (default): the fused
  weight-dequant GEMM, no BF16 weight cache.  ``cache``: the previous
  first-use BF16 weight expansion + cuBLAS BF16 GEMM (kept as a numeric /
  performance reference, allocates a BF16 copy on first use).

Legacy gates are still accepted and map onto the same policy:
``SGLANG_DSV41_ATTN_FP8_ACT`` (+ ``_LAYERS``, ``_MODULES``, ``_WIDE``,
``_SMALL_M``) selects the attention modules only, uses the legacy
``_SMALL_M`` mode and the legacy ``cache`` kernel, so the earlier attention
A/B stays reproducible.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

ACT_BLOCK = 32
FP8_MAX = 448.0
FP8_AMAX_FLOOR = 1e-4
_INV_FP8_MAX = 1.0 / FP8_MAX
# Triton kernels can only read module globals declared as tl.constexpr.
_TL_FP8_MAX = tl.constexpr(FP8_MAX)
_TL_FP8_AMAX_FLOOR = tl.constexpr(FP8_AMAX_FLOOR)
_TL_INV_FP8_MAX = tl.constexpr(_INV_FP8_MAX)

# ---------------------------------------------------------------------------
# Module policy
# ---------------------------------------------------------------------------

# Group -> (regex, human description).  A group matches a *runtime* module
# suffix; expert storage is never matched (``Fp8MoEMethod`` owns it).
_GROUPS = {
    "attn": re.compile(r"(?:^|\.)self_attn\.(wqkv_a|wq_a|wkv)$"),
    "attn_wide": re.compile(r"(?:^|\.)self_attn\.(wq_b|wo_b)$"),
    # Dense MLP and shared experts are both DeepseekV2MLP instances:
    # ``...mlp.gate_up_proj`` / ``...mlp.shared_experts.down_proj``.
    "mlp": re.compile(
        r"(?:^|\.)(?:mlp|ffn)\.(?:shared_experts\.)?(gate_up_proj|down_proj)$"
    ),
    "engram": re.compile(r"(?:^|\.)engram\.wkv$"),
    "indexer": re.compile(r"(?:^|\.)indexer\.wq_b$"),
}
_ALL_GROUPS = frozenset(_GROUPS)
_CORE_ATTN_GROUPS = frozenset({"attn"})
_LEGACY_WIDE_GROUPS = frozenset({"attn", "attn_wide"})
# Short module names accepted by the legacy ``_MODULES`` env.
_LEGACY_MODULE_ALIASES = {
    "q_a": "attn",
    "q_b": "attn_wide",
    "kv": "attn",
    "wqkv_a": "attn",
    "wq_a": "attn",
    "wkv": "attn",
    "wq_b": "attn_wide",
    "wo_b": "attn_wide",
}
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_STAGE_LAYER_RE = re.compile(r"(?:^|\.)stages\.(\d+)\.")


@dataclass(frozen=True)
class Fp8NativePolicy:
    """Resolved, per-process policy (built once from the env)."""

    groups: frozenset
    # None means "all target and draft layers"; otherwise only these indices.
    layers: Optional[frozenset]
    # "quantize" | "fastllm" | "bf16"
    act_mode: str = "bf16"
    # "fused" | "cache"
    kernel: str = "fused"

    @property
    def modules(self) -> frozenset:
        """Legacy view: the module suffixes this policy can claim."""
        return frozenset().union(*(_group_modules(g) for g in self.groups))

    @property
    def small_m_bf16(self) -> bool:
        return self.act_mode in ("fastllm", "bf16")

    def module_name(self, prefix: str) -> Optional[str]:
        for group in self.groups:
            m = _GROUPS[group].search(prefix)
            if m is not None:
                return group
        return None

    def matches(self, prefix: str) -> bool:
        if self.module_name(prefix) is None:
            return False
        if self.layers is None:
            return True
        m = _LAYER_RE.search(prefix)
        if m is None:
            # Draft stages are only selected by LAYERS=all.
            return False
        return int(m.group(1)) in self.layers


# Backwards-compatible name for the attention-only policy of the first cut.
AttnFp8ActPolicy = Fp8NativePolicy

_POLICY: Optional[Fp8NativePolicy] = None
_POLICY_RESOLVED = False


def _group_modules(group: str) -> frozenset:
    return frozenset(
        {
            "attn": frozenset({"wqkv_a", "wq_a", "wkv"}),
            "attn_wide": frozenset({"wq_b", "wo_b"}),
            "mlp": frozenset({"gate_up_proj", "down_proj"}),
            "engram": frozenset({"wkv"}),
            "indexer": frozenset({"wq_b"}),
        }[group]
    )


def _parse_layer_selector(raw: str) -> Optional[frozenset]:
    raw = raw.strip().lower()
    if raw in ("", "all", "*"):
        return None
    layers = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            layers.update(range(int(lo), int(hi) + 1))
        else:
            layers.add(int(part))
    if not layers:
        raise ValueError(
            "SGLANG_DSV41_FP8_NATIVE_LAYERS selected no layer; use 'all' or "
            "a comma list of target layer indices"
        )
    return frozenset(layers)


def _parse_group_selector(raw: str, wide_extra: bool = False) -> frozenset:
    groups = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        key = part.lower()
        if key in ("all", "*"):
            groups.update(_ALL_GROUPS)
            continue
        if key in _GROUPS:
            groups.add(key)
            continue
        if key in _LEGACY_MODULE_ALIASES:
            groups.add(_LEGACY_MODULE_ALIASES[key])
            continue
        raise ValueError(
            f"unknown FP8-native module group {part!r}; supported: "
            f"{sorted(_GROUPS)} (or 'all')"
        )
    if wide_extra:
        groups.add("attn_wide")
    if not groups:
        raise ValueError("SGLANG_DSV41_FP8_NATIVE_MODULES selected no module")
    return frozenset(groups)


def _validate_act_mode(raw: str) -> str:
    mode = raw.strip().lower()
    if mode not in ("quantize", "fastllm", "bf16"):
        raise ValueError(
            "SGLANG_DSV41_FP8_NATIVE_ACT_MODE must be quantize/fastllm/bf16; "
            f"got {raw!r}"
        )
    return mode


def resolve_policy() -> Optional[Fp8NativePolicy]:
    """Build the policy from the env exactly once. Returns None when disabled."""
    global _POLICY, _POLICY_RESOLVED
    if _POLICY_RESOLVED:
        return _POLICY
    from sglang.srt.environ import envs

    if envs.SGLANG_DSV41_FP8_NATIVE.get():
        groups = _parse_group_selector(envs.SGLANG_DSV41_FP8_NATIVE_MODULES.get())
        act_mode = _validate_act_mode(envs.SGLANG_DSV41_FP8_NATIVE_ACT_MODE.get())
        kernel = envs.SGLANG_DSV41_FP8_NATIVE_KERNEL.get().strip().lower()
        if kernel not in ("fused", "cache"):
            raise ValueError(
                "SGLANG_DSV41_FP8_NATIVE_KERNEL must be fused/cache; "
                f"got {kernel!r}"
            )
        _POLICY = Fp8NativePolicy(
            groups=groups,
            layers=_parse_layer_selector(envs.SGLANG_DSV41_FP8_NATIVE_LAYERS.get()),
            act_mode=act_mode,
            kernel=kernel,
        )
        _POLICY_RESOLVED = True
        logger.info(
            "DSV4.1 FP8-native target path enabled: groups=%s layers=%s "
            "act_mode=%s kernel=%s (%s; SM86 keeps the checkpoint block-FP8 "
            "weights, no BF16 weight copy)",
            sorted(groups),
            "all" if _POLICY.layers is None else sorted(_POLICY.layers),
            act_mode,
            kernel,
            "E4M3 activation for M>8/M==1, BF16 for 2..8 (fastllm W8A16)"
            if act_mode == "fastllm"
            else ("E4M3 activation for every M" if act_mode == "quantize"
                  else "BF16 activation for every M"),
        )
        return _POLICY

    # Legacy attention-only gate: same policy object, legacy module/act/kernel
    # selection so the earlier attention A/B stays reproducible.
    if envs.SGLANG_DSV41_ATTN_FP8_ACT.get():
        groups = _parse_group_selector(
            envs.SGLANG_DSV41_ATTN_FP8_ACT_MODULES.get(),
            wide_extra=envs.SGLANG_DSV41_ATTN_FP8_ACT_WIDE.get(),
        )
        small_m = envs.SGLANG_DSV41_ATTN_FP8_ACT_SMALL_M.get().strip().lower()
        if small_m not in ("quantize", "bf16"):
            raise ValueError(
                "SGLANG_DSV41_ATTN_FP8_ACT_SMALL_M must be 'quantize' or "
                f"'bf16'; got {small_m!r}"
            )
        _POLICY = Fp8NativePolicy(
            groups=groups,
            layers=_parse_layer_selector(
                envs.SGLANG_DSV41_ATTN_FP8_ACT_LAYERS.get()
            ),
            act_mode="fastllm" if small_m == "bf16" else "quantize",
            kernel="cache",
        )
        _POLICY_RESOLVED = True
        logger.info(
            "DSV4.1 attention FP8-activation path enabled (legacy gate): "
            "groups=%s layers=%s small_m=%s, first-use BF16 weight cache",
            sorted(groups),
            "all" if _POLICY.layers is None else sorted(_POLICY.layers),
            small_m,
        )
        return _POLICY

    _POLICY = None
    _POLICY_RESOLVED = True
    return None


def policy_for_prefix(prefix: str) -> Optional[Fp8NativePolicy]:
    """Policy for one linear layer, or None when the layer stays on the old path."""
    policy = resolve_policy()
    if policy is None or not policy.matches(prefix):
        return None
    return policy


def reset_policy_cache() -> None:
    """Drop the cached env policy (tests / env changes between model loads)."""
    global _POLICY, _POLICY_RESOLVED
    _POLICY = None
    _POLICY_RESOLVED = False


# ---------------------------------------------------------------------------
# Activation quantize -> E4M3 grid -> exact BF16 value (fastllm/official recipe)
# ---------------------------------------------------------------------------


@triton.jit
def _act_quant_block32_kernel(
    X,
    Y,
    M,
    K,
    stride_xm,
    stride_ym,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Per-row, 32-wide block quantize/dequantize to the E4M3 grid, store BF16.

    ``Y`` holds the exact value of the quantized activation (E4M3 magnitude x
    power-of-two scale is exactly representable in BF16), so the following BF16
    GEMM computes the same product the reference FP8 GEMM does, with FP32
    accumulation.
    """
    nb: tl.constexpr = BLOCK_K // 32
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (rows < M)[:, None] & (cols < K)[None, :]
    x = tl.load(
        X + rows[:, None] * stride_xm + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    x3 = tl.reshape(x, (BLOCK_M, nb, 32))

    # Block amax, clamped to the reference floor.
    amax = tl.max(tl.abs(x3), axis=2)
    amax = tl.maximum(amax, _TL_FP8_AMAX_FLOOR)
    # dequant_sf = amax / 448, rounded *up* to a power of two (ue8m0):
    #   (bits + 0x7FFFFF) & 0x7F800000, exactly the official round_sf step.
    ds = amax * _TL_INV_FP8_MAX
    ds_bits = ds.to(tl.int32, bitcast=True)
    scale = ((ds_bits + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    inv = 1.0 / scale

    q = x3 * inv[:, :, None]
    q = tl.minimum(tl.maximum(q, -_TL_FP8_MAX), _TL_FP8_MAX)
    qa = tl.abs(q)

    # Round |q| to the nearest E4M3 value, ties to even.
    bits = qa.to(tl.int32, bitcast=True)
    efield = (bits >> 23) & 0xFF
    # Normal range: RNE to three mantissa bits (add half-ulp-1 + lsb, truncate).
    rb = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576
    rv = tl.minimum(rb.to(tl.float32, bitcast=True), _TL_FP8_MAX)
    # Subnormal range (|v| < 2^-6): the E4M3 grid is a fixed 2^-9 step.
    x512 = qa * 512.0
    f = tl.floor(x512)
    frac = x512 - f
    odd = (f.to(tl.int32) & 1) == 1
    up = (frac > 0.5) | ((frac == 0.5) & odd)
    qv = (f + up.to(tl.float32)) * (1.0 / 512.0)
    v = tl.where(efield < 121, qv, rv)
    v = tl.where(q < 0.0, -v, v) * scale[:, :, None]
    v = tl.reshape(v, (BLOCK_M, BLOCK_K))
    tl.store(
        Y + rows[:, None] * stride_ym + cols[None, :], v.to(tl.bfloat16), mask=mask
    )


# ---------------------------------------------------------------------------
# Native fused kernel: FP8 weight + UE8M0 block32 scale -> BF16 tile -> tensor
# cores.  No BF16 weight copy exists at load or first use.
# ---------------------------------------------------------------------------


@triton.jit
def _e4m3_bytes_to_bf16(x):
    """Decode E4M3FN bytes to bf16 exactly (SM86 has no fp8e4nv dtype).

    Mirrors ``sglang.kernels.ops.quantization.fp8_bytes.e4m3_bytes_to_bf16``:
    finite E4M3FN is ``(1 + m/8) * 2**(e-7)`` with subnormals ``m * 2**-9``;
    both map exactly onto bf16's 8-bit significand.
    """
    byte = x.to(tl.uint32)
    sign = (byte & 0x80) << 8
    exponent = (byte >> 3) & 0xF
    mantissa = byte & 0x7
    normal = sign | ((exponent + 120) << 7) | (mantissa << 4)
    leading = tl.where(mantissa >= 4, 2, tl.where(mantissa >= 2, 1, 0))
    fraction = tl.maximum(mantissa, 1) - (1 << leading)
    subnormal = sign | ((leading + 118) << 7) | (fraction << (7 - leading))
    subnormal = tl.where(mantissa == 0, sign, subnormal)
    bits = tl.where(exponent == 0, subnormal, normal)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _fused_block32_gemm_kernel(
    A,
    B,
    C,
    Bs,
    Bias,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    stride_bs_n,
    stride_bs_k,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """``C = A @ dequant(B)^T + bias`` with ``B`` kept as E4M3 bytes.

    * ``A`` is BF16 (raw for the W8A16 2..8-row mode, or the exact BF16 value
      of the E4M3 block-32 quantized activation for M>8 / M==1).
    * ``B`` is the checkpoint weight viewed as uint8 (SM86 Triton refuses the
      ``fp8e4nv`` dtype); each K tile (32 wide, i.e. exactly one scale block)
      is decoded to BF16 in registers and multiplied by its UE8M0 block scale
      before the BF16 tensor-core ``tl.dot``.  FP32 accumulation.
    * ``Bs`` holds the fp32 view of the power-of-two UE8M0 scales, shape
      ``[ceil(N/32), K/32]``.  Scaling the FP32 partial product by ``Bs`` is
      exact (power of two), so no extra rounding is introduced.
    """
    BLOCK_K: tl.constexpr = 32
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Explicit masks: no modulo-wrap index math (miscompiles on some drivers).
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    offs_mc = tl.where(m_mask, offs_m, 0)
    offs_nc = tl.where(n_mask, offs_n, 0)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + offs_mc[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_nc[None, :] * stride_bn + offs_k[:, None] * stride_bk
    bs_ptrs = Bs + (offs_nc // 32) * stride_bs_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k < K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
        b_s = tl.load(bs_ptrs + k * stride_bs_k, mask=n_mask, other=0.0)
        # Decode the FP8 weight tile in-register and fold the (power-of-two,
        # hence exact in bf16) block scale into the operand before the bf16
        # tensor-core dot.  Folding before the dot keeps every accumulated
        # term at its true magnitude, matching dequant-then-BF16-GEMM
        # accumulation more closely than scaling the fp32 partial sums.
        bf = (_e4m3_bytes_to_bf16(b) * b_s[None, :]).to(tl.bfloat16)
        acc += tl.dot(a, bf)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    out = acc.to(tl.bfloat16)
    if HAS_BIAS:
        out += tl.load(Bias + offs_nc, mask=n_mask, other=0.0)[None, :]
    c_ptrs = C + offs_mc[:, None] * stride_cm + offs_nc[None, :] * stride_cn
    tl.store(c_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


def _select_fused_config(m: int) -> Tuple[int, int, int, int, int]:
    """(BLOCK_M, BLOCK_N, GROUP_M, num_warps, num_stages) for this token count.

    Tuned on RTX A6000 (SM86) with the V4.1 shapes; small M is latency-bound so
    it wants narrow N tiles (more CTAs), large M is throughput-bound and wants
    the 64x128 tile.
    """
    if m <= 16:
        return 16, 32, 8, 4, 3
    if m <= 128:
        return 32, 64, 8, 4, 4
    return 64, 128, 8, 4, 4


# ---------------------------------------------------------------------------
# First-use (legacy) weight dequantization: FP8 bytes + UE8M0 -> BF16
# ---------------------------------------------------------------------------


@triton.jit
def _dequant_block32_bf16_kernel(
    W,
    S,
    Out,
    N,
    K,
    stride_wn,
    stride_sn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """E4M3 byte -> exact float, times the 32x32 block scale, stored as BF16.

    Only used by the legacy ``kernel=cache`` mode (attention A/B reproduction).
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_n < N)[:, None] & (offs_k < K)[None, :]
    b = tl.load(
        W + offs_n[:, None] * stride_wn + offs_k[None, :], mask=mask, other=0
    ).to(tl.int32)
    sign = (b >> 7) & 1
    efield = (b >> 3) & 0xF
    mant = b & 7
    pow2 = ((efield - 10 + 127) << 23).to(tl.float32, bitcast=True)
    val = tl.where(
        efield == 0,
        mant.to(tl.float32) * (1.0 / 512.0),
        (8 + mant).to(tl.float32) * pow2,
    )
    val = tl.where(sign != 0, -val, val)
    sn = offs_n // 32
    sk = offs_k // 32
    mult = tl.load(
        S + sn[:, None] * stride_sn + sk[None, :], mask=mask, other=1.0
    )
    tl.store(
        Out + offs_n[:, None] * K + offs_k[None, :],
        (val * mult).to(tl.bfloat16),
        mask=mask,
    )


def _ue8m0_scale_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Decode an fp32 / e8m0 / raw-uint8 UE8M0 scale tensor to fp32 multipliers."""
    if scale.dtype == torch.float32:
        return scale
    if scale.dtype == torch.uint8:
        return (scale.to(torch.int32) << 23).view(torch.float32)
    try:
        return scale.float()
    except RuntimeError:  # pragma: no cover - torch without E8M0 conversion
        return (scale.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)


def _scale_tensor(layer: torch.nn.Module) -> torch.Tensor:
    scale = getattr(layer, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(layer, "weight_scale", None)
    if scale is None:
        raise RuntimeError(
            "DSV4.1 FP8-native path needs weight_scale_inv; "
            f"missing on {getattr(layer, '_dsv41_prefix', '?')}"
        )
    return scale.data if isinstance(scale, torch.nn.Parameter) else scale


def _weight_scale_f32(layer: torch.nn.Module) -> torch.Tensor:
    """fp32 view of the UE8M0 block scales, cached once per layer.

    The scales are tiny (N/32 * K/32 * 4 B, ~0.4% of the FP8 weight bytes), so
    this cache is not a weight copy; it avoids a dtype conversion on every
    forward and, because ``prepare_model_weights`` builds it before capture,
    keeps it out of the captured graph.
    """
    cache = getattr(layer, "_dsv41_fp8_native_scale_f32", None)
    if cache is not None:
        return cache
    weight = layer.weight
    sf = _ue8m0_scale_to_fp32(_scale_tensor(layer)).float()
    if sf.device != weight.device:
        sf = sf.to(weight.device)
    if not sf.is_contiguous():
        sf = sf.contiguous()
    layer._dsv41_fp8_native_scale_f32 = sf
    return sf


def _dequant_input_tuple(x: tuple, dtype: torch.dtype) -> torch.Tensor:
    """Bring a pre-quantized fp8 activation tuple back to BF16 before re-quantizing."""
    q, mult = x[0], _ue8m0_scale_to_fp32(x[1]).to(x[0].device).float()
    q_float = q.float()
    rows = q_float.numel() // q_float.shape[-1]
    if mult.numel() in (1, rows):
        scaled = q_float * mult.reshape(*q_float.shape[:-1], 1)
    else:
        groups = q_float.shape[-1] // mult.shape[-1]
        if groups * mult.shape[-1] != q_float.shape[-1]:
            raise ValueError(
                f"cannot dequantize fp8 activation {tuple(q.shape)} with scale "
                f"of shape {tuple(mult.shape)}"
            )
        scaled = q_float.reshape(*q_float.shape[:-1], -1, groups) * mult.unsqueeze(-1)
        scaled = scaled.reshape(q_float.shape)
    return scaled.to(dtype)


# ---------------------------------------------------------------------------
# Layer hooks
# ---------------------------------------------------------------------------

_DEQUANT_LOGGED: set = set()
_WARNED_CAPTURE = False
_QUANT_GRID_CACHE: dict = {}
_WARMED_PREFIXES: set = set()


def prepare_layer(layer: torch.nn.Module) -> bool:
    """Keep the checkpoint FP8 weight; (re)arm the derived state. Idempotent."""
    weight = layer.weight
    scale = getattr(layer, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(layer, "weight_scale", None)
    if weight.dtype != torch.float8_e4m3fn or scale is None:
        return False
    if not weight.data.is_contiguous():
        weight.data = weight.data.contiguous()
    # A repeated process_weights_after_loading (weight reload) invalidates any
    # derived state built from the previous bytes.
    layer._dsv41_fp8_native_scale_f32 = None
    layer._dsv41_fp8_native_warmed = False
    layer._dsv41_attn_fp8_act_weight_bf16 = None
    layer._dsv41_attn_fp8_act_ready = True
    layer.weight.requires_grad_(False)
    scale.requires_grad_(False)
    if hasattr(layer, "input_scale"):
        layer.input_scale = None
    # The fused path has no derived weight cache, so online weight updates stay
    # supported; the legacy cache path documents the opposite.
    policy = resolve_policy()
    if policy is not None and policy.kernel == "cache":
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported while the legacy "
            "DSV4.1 FP8-native cache kernel is selected: the first-use BF16 "
            "weight expansion is retained by captured CUDA graphs. Restart "
            "with the gate off or SGLANG_DSV41_FP8_NATIVE_KERNEL=fused."
        )
    else:
        layer._derived_weight_cache_error = None
    return True


def _weight_bf16(layer: torch.nn.Module) -> torch.Tensor:
    """Legacy ``kernel=cache``: first-use BF16 expansion of the FP8 weight."""
    cache = getattr(layer, "_dsv41_attn_fp8_act_weight_bf16", None)
    if cache is not None:
        return cache
    weight = layer.weight
    if weight.dtype != torch.float8_e4m3fn:
        raise RuntimeError(
            "DSV4.1 FP8-native path (kernel=cache) expected an FP8 weight; "
            f"got {weight.dtype} for {getattr(layer, '_dsv41_prefix', '?')}"
        )
    n, k = weight.shape
    w_u8 = weight.data.view(torch.uint8)
    if not w_u8.is_contiguous():
        w_u8 = w_u8.contiguous()
    scale_f32 = _weight_scale_f32(layer)
    cache = torch.empty((n, k), dtype=torch.bfloat16, device=weight.device)
    grid = (triton.cdiv(n, 32), triton.cdiv(k, 128))
    _dequant_block32_bf16_kernel[grid](
        w_u8,
        scale_f32,
        cache,
        n,
        k,
        w_u8.stride(0),
        scale_f32.stride(0),
        BLOCK_N=32,
        BLOCK_K=128,
    )
    if torch.cuda.is_current_stream_capturing():
        global _WARNED_CAPTURE
        if not _WARNED_CAPTURE:
            _WARNED_CAPTURE = True
            logger.warning(
                "DSV4.1 FP8-native (kernel=cache): first-use weight dequant "
                "inside CUDA graph capture for a [%d, %d] layer; the "
                "dequantization is recorded into the graph.",
                n,
                k,
            )
    layer._dsv41_attn_fp8_act_weight_bf16 = cache
    key = (n, k)
    if key not in _DEQUANT_LOGGED:
        _DEQUANT_LOGGED.add(key)
        logger.info(
            "DSV4.1 FP8-native (kernel=cache): first-use dequant of a [%d, %d] "
            "block-FP8 weight into a cached BF16 buffer (no load-time expansion)",
            n,
            k,
        )
    return cache


def _quantize_activation(x: torch.Tensor) -> torch.Tensor:
    if isinstance(x, tuple):
        x = _dequant_input_tuple(x, torch.bfloat16)
    orig_shape = x.shape
    if x.dim() == 1:
        x2d = x.view(1, -1)
    elif x.dim() == 2:
        x2d = x
    else:
        x2d = x.reshape(-1, x.shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    if x2d.dtype != torch.bfloat16:
        x2d = x2d.to(torch.bfloat16)
    m, k = x2d.shape
    if k % ACT_BLOCK:
        raise ValueError(
            f"DSV4.1 FP8-native path needs K % {ACT_BLOCK} == 0, got {k}"
        )
    out = torch.empty_like(x2d, dtype=torch.bfloat16)
    grid = _QUANT_GRID_CACHE.get(m)
    if grid is None:
        grid = (triton.cdiv(m, 4), triton.cdiv(k, 256))
        _QUANT_GRID_CACHE[m] = grid
    _act_quant_block32_kernel[grid](
        x2d,
        out,
        m,
        k,
        x2d.stride(0),
        out.stride(0),
        BLOCK_M=4,
        BLOCK_K=256,
    )
    return out.view(orig_shape)


def _as_2d(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Size]:
    shape = x.shape
    if x.dim() == 1:
        return x.view(1, -1), shape
    if x.dim() == 2:
        return x, shape
    return x.reshape(-1, shape[-1]), shape


def _fused_linear(
    layer: torch.nn.Module,
    x2d: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Fused FP8-weight x BF16-activation GEMM (SM86 bf16 tensor cores)."""
    weight = layer.weight
    n, k = weight.shape
    m = x2d.shape[0]
    if x2d.shape[1] != k:
        raise ValueError(
            f"DSV4.1 FP8-native path got activation K={x2d.shape[1]} for weight "
            f"[{n}, {k}]"
        )
    if k % ACT_BLOCK:
        raise ValueError(
            f"DSV4.1 FP8-native fused kernel needs K % {ACT_BLOCK} == 0, got {k}"
        )
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    if x2d.dtype != torch.bfloat16:
        x2d = x2d.to(torch.bfloat16)
    w_u8 = weight.data.view(torch.uint8)
    bs = _weight_scale_f32(layer)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=weight.device)
    bm, bn, group_m, warps, stages = _select_fused_config(m)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    has_bias = bias is not None
    if has_bias and bias.dtype != torch.bfloat16:
        bias = bias.to(torch.bfloat16)
    bias_arg = bias if has_bias else out
    _fused_block32_gemm_kernel[grid](
        x2d,
        w_u8,
        out,
        bs,
        bias_arg,
        m,
        n,
        k,
        x2d.stride(0),
        x2d.stride(1),
        w_u8.stride(0),
        w_u8.stride(1),
        out.stride(0),
        out.stride(1),
        bs.stride(0),
        bs.stride(1),
        BLOCK_M=bm,
        BLOCK_N=bn,
        GROUP_M=group_m,
        HAS_BIAS=has_bias,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def _should_quantize_activation(policy: Fp8NativePolicy, m: int) -> bool:
    if policy.act_mode == "quantize":
        return True
    if policy.act_mode == "bf16":
        return False
    # fastllm: prefill (>8) and 1-row decode use the E4M3 grid; 2..8-row
    # verify/draft runs W8A16 with BF16 activations.
    return not (2 <= m <= 8)


def apply_linear(
    layer: torch.nn.Module,
    x,
    bias: Optional[torch.Tensor] = None,
    policy: Optional[Fp8NativePolicy] = None,
) -> torch.Tensor:
    """Route one non-expert linear through the FP8-native path."""
    if policy is None:
        policy = resolve_policy()
    weight = layer.weight
    if weight.dtype != torch.float8_e4m3fn:
        # A prior pass turned this layer into BF16 (reload with the gate off):
        # behave exactly like the dequant-at-load path.
        if isinstance(x, tuple):
            x = _dequant_input_tuple(x, weight.dtype)
        elif x.dtype != weight.dtype:
            x = x.to(weight.dtype)
        return F.linear(x, weight, bias)

    if policy is not None and policy.kernel == "cache":
        w_bf16 = _weight_bf16(layer)
        if policy.small_m_bf16 and isinstance(x, torch.Tensor):
            rows = x.numel() // x.shape[-1]
            if 2 <= rows <= 8:
                return F.linear(x.to(torch.bfloat16), w_bf16, bias)
        xq = _quantize_activation(x)
        return F.linear(xq, w_bf16, bias)

    if policy is None:
        policy = Fp8NativePolicy(
            groups=frozenset({"attn"}), layers=None, act_mode="quantize", kernel="fused"
        )
    if isinstance(x, tuple):
        x = _dequant_input_tuple(x, torch.bfloat16)
    x2d, shape = _as_2d(x)
    m = x2d.shape[0]
    if _should_quantize_activation(policy, m):
        xa = _quantize_activation(x2d)
    else:
        xa = x2d.to(torch.bfloat16)
    out = _fused_linear(layer, xa, bias)
    return out.view(*shape[:-1], out.shape[-1])


def prepare_model_weights(model: torch.nn.Module) -> int:
    """Materialise derived state / warm the kernels before CUDA-graph capture.

    SGLang captures its decode/verify graphs by recording a dummy forward.  The
    fused kernel and the fp32 scale view would otherwise be built *inside* the
    capture (Triton JIT compilation synchronises and is not capturable, and the
    allocations would come from the capture pool).  The model runner already
    calls ``prepare_before_cuda_graph_capture`` before capture; this hook keeps
    the lazy first-use contract (nothing happens during loading) while keeping
    the captured graph launch-only.  Eager-only runs still warm lazily.

    Returns the number of layers prepared on this call.
    """
    policy = resolve_policy()
    if policy is None or not torch.cuda.is_available():
        return 0
    prepared = 0
    fp8_bytes = 0
    scale_bytes = 0
    bf16_equiv = 0
    shapes = {}
    for module in model.modules():
        if not getattr(module, "_dsv41_attn_fp8_act_ready", False):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.dtype != torch.float8_e4m3fn:
            continue
        if getattr(module, "_dsv41_fp8_native_warmed", False):
            continue
        if policy.kernel == "cache":
            _weight_bf16(module)
        else:
            _weight_scale_f32(module)
            # Warm both captured small-M modes (M=1: E4M3 activation grid;
            # M=5: raw BF16 W8A16) plus the prefill tile config.  The kernel is
            # shape-polymorphic, so these compile the two config families once.
            for rows in (1, 5, 17):
                k = weight.shape[1]
                dummy = torch.zeros(
                    (rows, k), dtype=torch.bfloat16, device=weight.device
                )
                with torch.no_grad():
                    apply_linear(module, dummy, None, policy)
                del dummy
        module._dsv41_fp8_native_warmed = True
        prepared += 1
        fp8_bytes += weight.numel()
        scale_bytes += _weight_scale_f32(module).numel() * 4 if policy.kernel == "fused" else 0
        bf16_equiv += 2 * weight.numel()
        shapes[(weight.shape[0], weight.shape[1])] = (
            shapes.get((weight.shape[0], weight.shape[1]), 0) + 1
        )
    if prepared:
        allocated = torch.cuda.memory_allocated() / 2**30
        logger.info(
            "DSV4.1 FP8-native: prepared %d non-expert linear layers "
            "(kernel=%s act_mode=%s): %.3f GB FP8 weights + %.3f GB fp32 scales "
            "kept resident; the BF16 expansion avoided is %.3f GB "
            "(-%.3f GB); cuda allocated after warmup %.3f GB; shapes=%s",
            prepared,
            policy.kernel,
            policy.act_mode,
            fp8_bytes / 2**30,
            scale_bytes / 2**30,
            bf16_equiv / 2**30,
            (bf16_equiv - fp8_bytes - scale_bytes) / 2**30,
            allocated,
            dict(sorted(shapes.items())),
        )
    return prepared
