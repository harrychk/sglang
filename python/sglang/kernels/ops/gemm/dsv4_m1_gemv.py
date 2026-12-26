"""m=1 (single-token decode) fused GEMV for row-major BF16 weights.

Motivation (S3): at batch 1 every projection in the DSV4.1 decode path is a
memory-bound GEMV, but the cuBLAS/CUTLASS kernels the generic path picks reach
only 410-540 GB/s on the shapes this model uses (``wq_b`` 16384x1280,
``wo_b`` 5120x4096, ``wo_a`` 4x1024x4096, ``wqkv_a`` 1792x5120, shared-expert
gate/up 2304x5120, shared down 5120x1152).  A plain row-major streaming GEMV
(one CTA per output-row block, 16-byte vectorised loads, FP32 accumulation, no
split-K and therefore no ``splitKreduce``) reaches ~600 GB/s, i.e. within a few
percent of this GPU's measured pure-read ceiling (~627 GB/s).

Scope / safety:

* only fires for ``x`` with exactly one token row, and only when
  ``SGLANG_KT_FUSED_GEMV=1`` (default 0 -> completely inert);
* only BF16/FP16 weights with ``weight.dtype == x.dtype``, 2-D and contiguous,
  so every quantized / FP4 / GGUF / CPU path keeps its own implementation;
* prefill and any ``m > 1`` shape keep the original cuBLAS call;
* pure device-side Triton kernel: no host callback, no allocation churn beyond
  the output tensor, so it is CUDA-graph capturable.  During capture it is only
  used if the exact shape was already compiled+launched before capture
  (Triton's first launch does host-side work that is illegal inside a capture);
  otherwise we fall back to cuBLAS for that step.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

__all__ = ["enabled", "m1_gemv", "m1_gemv_batched", "try_gemv", "try_gemv_batched"]

logger = logging.getLogger(__name__)

_COMPILED: set = set()
_WARNED_CAPTURE = [False]

# ---------------------------------------------------------------------------
# Module whitelist (name based, NOT shape based).
#
# Only these projections were microbenchmarked (see S3_REPORT.md) and only these
# may use the fused kernel.  Everything else (vision tower, aligner, embed_tokens,
# engram, compressor, indexer, router gate, shared-expert down_proj, ...) keeps
# cuBLAS: the first E2E run with a shape-only gate fused 293 shapes and lost
# ~5 ms/token, because on those small/irregular m=1 GEMMs cuBLAS is faster.
# ---------------------------------------------------------------------------
_NAME_SUFFIXES = (
    ".self_attn.wqkv_a",                     # fused wq_a + wkv (production)
    ".self_attn.wq_a",                       # when SGLANG_OPT_FUSE_WQA_WKV=0
    ".self_attn.wkv",
    ".self_attn.wq_b",                       # q_b_proj, the largest GEMV
    ".self_attn.wo_b",                       # o_proj second stage
    ".mlp.shared_experts.gate_up_proj",      # shared expert gate/up
)
_NAME_EXACT = ("lm_head",)

# id(module) -> qualified name, filled by precompile_for_model(); lets the
# runtime gate recognise a whitelisted module even if it carries no `.prefix`.
_ALLOWED_IDS: "dict[int, str]" = {}


def _name_allowed(name) -> bool:
    """True only for the six microbenchmarked projections (name based)."""
    if not name:
        return False
    return name.endswith(_NAME_SUFFIXES) or name in _NAME_EXACT or name.endswith(
        ".lm_head"
    )


def _module_allowed(module) -> bool:
    """Whitelist check used by the runtime gate (same rule as the precompiler)."""
    if module is None:
        return False
    if id(module) in _ALLOWED_IDS:
        return True
    return _name_allowed(getattr(module, "prefix", None))


def _warn_capture_fallback(shape) -> None:
    """One-shot notice: this shape was not precompiled before CUDA graph capture,
    so that capture records cuBLAS for it.  Safe (identical math) but silently
    loses the win -- precompile_for_model() is what prevents it."""
    logger.warning(
        "fused GEMV fallback at capture: shape=%s dtype=%s (not precompiled; this "
        "capture records cuBLAS for it). Call precompile_for_model() before capture.",
        tuple(shape),
        "bf16",
    )


@triton.jit
def _m1_gemv_kernel(X, W, Y, N, K, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for k0 in tl.range(0, tl.cdiv(K, BK)):
        cols = k0 * BK + tl.arange(0, BK)
        x = tl.load(X + cols, mask=cols < K, other=0.0).to(tl.float32)
        w = tl.load(
            W + rows[:, None] * K + cols[None, :],
            mask=(rows[:, None] < N) & (cols[None, :] < K),
            other=0.0,
        )
        acc += tl.sum(w.to(tl.float32) * x[None, :], axis=1)
    tl.store(Y + rows, acc.to(Y.dtype.element_ty), mask=rows < N)


@triton.jit
def _m1_gemv_batched_kernel(X, W, Y, R, D, BN: tl.constexpr, BK: tl.constexpr):
    """batched contraction ``einsum('tgd,grd->tgr')`` for a single token."""
    g = tl.program_id(1)
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for k0 in tl.range(0, tl.cdiv(D, BK)):
        cols = k0 * BK + tl.arange(0, BK)
        x = tl.load(X + g * D + cols, mask=cols < D, other=0.0).to(tl.float32)
        w = tl.load(
            W + (g * R + rows[:, None]) * D + cols[None, :],
            mask=rows[:, None] < R,
            other=0.0,
        )
        acc += tl.sum(w.to(tl.float32) * x[None, :], axis=1)
    tl.store(Y + g * R + rows, acc.to(Y.dtype.element_ty), mask=rows < R)


def enabled() -> bool:
    from sglang.srt.environ import envs

    if not envs.SGLANG_KT_FUSED_GEMV.get():
        return False
    return torch.cuda.is_available() and not _is_hip()


def _is_hip() -> bool:
    return torch.version.hip is not None


def _capturing() -> bool:
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _pick(n: int, k: int):
    """Shape-specialised launch config; A/B-tuned on RTX A6000 (sm86), see
    .cache/gguf_amx/S3_REPORT.md.  Winning configs per runtime shape:
    wqkv_a 1792x5120 -> (2,512,1), wq_b 16384x1280 -> (1,1024,4),
    wo_b 5120x4096 -> (1,512,1), sh_gate_up 2304x5120 -> (1,1024,4),
    sh_down 5120x1152 -> (1,1024,1), lm_head 64640x5120 -> (2,1024,8).
    """
    if n >= 32768:
        return 2, 1024, 8
    if n >= 4096:
        return (1, 1024, 1) if k <= 2048 else (1, 512, 1)
    if n >= 2048:
        return 1, 1024, 4
    if n >= 1024:
        return 2, 512, 1
    return 1, 512, 2


def _pick_batched(r: int, d: int):
    if d >= 4096:
        return 1, 1024, 4
    return _pick(r, d)


def m1_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``y = x @ weight.T`` for a single token row; ``[1, N]`` output."""
    assert x.numel() == weight.shape[1] and x.dtype == weight.dtype
    n, k = weight.shape
    xf = x.reshape(-1)
    out_dtype = x.dtype
    y = torch.empty((1, n), dtype=out_dtype, device=x.device)
    bn, bk, nw = _pick(n, k)
    _m1_gemv_kernel[(triton.cdiv(n, bn),)](xf, weight, y.view(-1), n, k, bn, bk, num_warps=nw)
    _COMPILED.add((n, k, bn, bk, nw, out_dtype))
    return y


def m1_gemv_batched(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``einsum('tgd,grd->tgr', x, weight)`` for a single token row."""
    g, r, d = weight.shape
    assert x.shape == (1, g, d) and x.dtype == weight.dtype
    y = torch.empty((1, g, r), dtype=x.dtype, device=x.device)
    bn, bk, nw = _pick_batched(r, d)
    _m1_gemv_batched_kernel[(triton.cdiv(r, bn), g)](
        x, weight, y, r, d, bn, bk, num_warps=nw
    )
    _COMPILED.add(("b", g, r, d, bn, bk, nw))
    return y


def _shape_ok(n: int, k: int) -> bool:
    """Shape rules shared by the runtime gate and the precompiler.

    Only the shared-expert down projection (5120x1152, 5.9 M weights, 11.8 MB) is
    left on cuBLAS: there the fused kernel is at parity/slightly behind because
    11.8 MB does not amortise the fixed cost of a 5120-CTA launch.  Everything
    larger wins (measured 1.21x-1.52x, see S3_REPORT.md).
    """
    if n < 32:
        return False
    if k <= 1280 and n * k < 8_000_000:
        return False
    return True


def _eligible(x: torch.Tensor, weight: torch.Tensor, bias) -> bool:
    if bias is not None or not x.is_cuda or weight.dim() != 2:
        return False
    if weight.dtype != x.dtype or weight.dtype not in (torch.bfloat16, torch.float16):
        return False
    k = weight.shape[1]
    if x.numel() != k or x.numel() == 0:
        return False
    if not weight.is_contiguous() or x.stride(-1) != 1:
        return False
    if not _shape_ok(weight.shape[0], k):
        return False
    if _capturing():
        bn, bk, nw = _pick(weight.shape[0], k)
        if (weight.shape[0], k, bn, bk, nw, x.dtype) not in _COMPILED:
            _warn_capture_fallback((weight.shape[0], k))
            return False
    return True


def _precompile_one(n: int, k: int, weight: torch.Tensor) -> None:
    """Compile+launch the m=1 GEMV once for (n, k) on `weight` (read-only)."""
    bn, bk, nw = _pick(n, k)
    key = (n, k, bn, bk, nw, weight.dtype)
    if key in _COMPILED:
        return
    x = torch.zeros((1, k), dtype=weight.dtype, device=weight.device)
    y = torch.empty((1, n), dtype=weight.dtype, device=weight.device)
    _m1_gemv_kernel[(triton.cdiv(n, bn),)](
        x.view(-1), weight, y.view(-1), n, k, bn, bk, num_warps=nw
    )
    _COMPILED.add(key)


def _precompile_one_batched(g: int, r: int, d: int, weight: torch.Tensor) -> None:
    bn, bk, nw = _pick_batched(r, d)
    key = ("b", g, r, d, bn, bk, nw)
    if key in _COMPILED:
        return
    x = torch.zeros((1, g, d), dtype=weight.dtype, device=weight.device)
    y = torch.empty((1, g, r), dtype=weight.dtype, device=weight.device)
    _m1_gemv_batched_kernel[(triton.cdiv(r, bn), g)](
        x, weight, y, r, d, bn, bk, num_warps=nw
    )
    _COMPILED.add(key)


def plan_for_model(model):
    """Whitelist plan for `model`: which modules fuse, which shapes compile.

    Pure inspection (no kernel launch, no allocation): used both by
    `precompile_for_model` and by the dry-run check, so the runtime gate and the
    precompiler can never disagree about what is allowed.
    """
    mods = list(model.named_modules())

    # wo_a is consumed by the grouped kernel through `.weight`, never by the plain
    # 2-D linear path; collect it first and keep it out of the generic branch.
    wo_a_ids, wo_a_specs = set(), []
    for walk_name, mod in mods:
        name = getattr(mod, "prefix", None) or walk_name
        if not name.endswith(".self_attn"):
            continue
        groups = getattr(mod, "n_local_groups", None)
        rank = getattr(mod, "o_lora_rank", None)
        wa = getattr(getattr(mod, "wo_a", None), "weight", None)
        if (
            groups
            and rank
            and isinstance(wa, torch.Tensor)
            and wa.dim() == 2
            and wa.dtype in (torch.bfloat16, torch.float16)
            and wa.is_cuda
            and wa.is_contiguous()
            and wa.shape[0] == groups * rank
        ):
            wo_a_ids.add(id(wa))
            wo_a_specs.append((name, groups, rank, wa))

    modules, tasks, rejected = [], [], 0
    seen = {}  # triton cache key -> display name

    for walk_name, mod in mods:
        name = getattr(mod, "prefix", None) or walk_name
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dim() != 2 or id(w) in wo_a_ids:
            continue
        if not _name_allowed(name):
            rejected += 1
            continue
        if (
            w.dtype not in (torch.bfloat16, torch.float16)
            or not w.is_cuda
            or not w.is_contiguous()
            or not _shape_ok(w.shape[0], w.shape[1])
        ):
            rejected += 1
            continue
        n, k = w.shape
        modules.append(f"{name}[{n}x{k}]")
        _ALLOWED_IDS[id(mod)] = name
        bn, bk, nw = _pick(n, k)
        key = (n, k, bn, bk, nw, w.dtype)
        if key in _COMPILED or key in seen:
            continue
        seen[key] = f"{n}x{k}"
        tasks.append((f"{name}[{n}x{k}]", lambda n=n, k=k, w=w: _precompile_one(n, k, w)))

    for name, groups, rank, wa in wo_a_specs:
        w3 = wa.view(groups, rank, -1)
        d = w3.shape[2]
        modules.append(f"{name}.wo_a[{groups}x{rank}x{d}]")
        bn, bk, nw = _pick_batched(rank, d)
        key = ("b", groups, rank, d, bn, bk, nw)
        if key in _COMPILED or key in seen:
            continue
        seen[key] = f"{groups}x{rank}x{d}"
        tasks.append(
            (
                f"{name}.wo_a[{groups}x{rank}x{d}]",
                lambda w3=w3, groups=groups, rank=rank, d=d: _precompile_one_batched(
                    groups, rank, d, w3
                ),
            )
        )
    return {
        "modules": modules,
        "shapes": list(seen.values()),
        "tasks": tasks,
        "rejected": rejected,
    }


def precompile_for_model(model, tag: str = "model", dry_run: bool = False) -> dict:
    """Precompile the m=1 fused-GEMV shapes of `model` before CUDA graph capture.

    Only the whitelisted projections (``_NAME_SUFFIXES`` + ``lm_head`` + the
    grouped ``wo_a``) are considered -- see `plan_for_model`.  The kernels are
    launched once per distinct shape on the module's own (read-only) weight with
    a zeroed activation, so the Triton cache and ``_COMPILED`` are warm and the
    capture below records the fused kernel instead of falling back to cuBLAS
    (which is what ``--skip-server-warmup`` would otherwise cause).

    ``dry_run=True`` only builds the plan and logs it (no launch, no compile).

    Never raises: a failure is logged and that shape keeps cuBLAS.
    """
    if not enabled():
        logger.info(
            "SGLANG_KT_FUSED_GEMV=0: skip m=1 fused-GEMV precompile (%s)", tag
        )
        return {"ok": [], "shapes": [], "failed": [], "skipped": True}

    plan = plan_for_model(model)
    failed = []
    if dry_run:
        ok = []
    else:
        ok = []
        for desc, fn in plan["tasks"]:
            try:
                fn()
                ok.append(desc)
            except Exception as exc:  # pragma: no cover - defensive
                failed.append(f"{desc}: {exc!r}")
                logger.warning(
                    "fused GEMV precompile FAILED for %s (%s); that shape will use "
                    "cuBLAS at capture time",
                    desc,
                    exc,
                )

    logger.info(
        "SGLANG_KT_FUSED_GEMV precompile (%s%s): %d whitelisted module(s) -> "
        "%d unique shape(s): %s",
        tag,
        " dry-run" if dry_run else "",
        len(plan["modules"]),
        len(plan["shapes"]),
        ", ".join(plan["shapes"]) if plan["shapes"] else "-",
    )
    if failed:
        logger.warning(
            "SGLANG_KT_FUSED_GEMV precompile (%s): %d FAILED: %s",
            tag,
            len(failed),
            "; ".join(failed),
        )
    return {
        "ok": ok,
        "modules": plan["modules"],
        "shapes": plan["shapes"],
        "rejected": plan["rejected"],
        "failed": failed,
        "skipped": False,
        "dry_run": dry_run,
    }


def try_gemv(x: torch.Tensor, weight, bias=None, module=None):
    """Fused GEMV if the flag/module/shape allow it, else ``None`` (caller falls back).

    ``module`` must be the owning ``nn.Module``: the whitelist is name based, so a
    bare weight tensor is never enough to opt in.
    """
    if weight is None or not enabled():
        return None
    if not _module_allowed(module):
        return None
    if not _eligible(x, weight, bias):
        return None
    return m1_gemv(x, weight)


def try_gemv_batched(x: torch.Tensor, weight, bias=None):
    if weight is None or not enabled():
        return None
    if bias is not None or not x.is_cuda or weight.dim() != 3:
        return False
    if weight.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
        return None
    g, r, d = weight.shape
    if x.shape != (1, g, d) or not weight.is_contiguous() or x.stride(1) != d or x.stride(2) != 1:
        return None
    if _capturing():
        bn, bk, nw = _pick_batched(r, d)
        if ("b", g, r, d, bn, bk, nw) not in _COMPILED:
            _warn_capture_fallback((g, r, d))
            return None
    return m1_gemv_batched(x, weight)
