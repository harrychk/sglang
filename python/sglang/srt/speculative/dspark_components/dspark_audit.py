"""Env-gated DSpark draft/target audit dumps (no effect unless
``SGLANG_DSPARK_AUDIT_DIR`` is set).

Writes one ``.pt`` file per decode step on TP rank 0 with the draft step
logits/tokens, the target verify logits and the captured target hidden, and a
few committed-context projections (prefill-side, where the commit runs
eagerly).  The decode-time context commit is folded into the verify CUDA graph,
so its runtime tensors are not Python-visible; the same projection/commit code
runs eagerly on the prefill side and is captured there instead.

Never dumps during CUDA graph capture (no CPU<->CUDA copies are legal there).
The production path is untouched when the env is unset.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, Optional

import torch

_DIR = os.environ.get("SGLANG_DSPARK_AUDIT_DIR", "")
_TOP_K = int(os.environ.get("SGLANG_DSPARK_AUDIT_TOPK", "64"))
# Committed context rows per commit that are dumped (prompt prefills exceed the
# decode verify row count); a cap keeps the forced-prefix arm's writes bounded.
_MAX_CTX_ROWS = int(os.environ.get("SGLANG_DSPARK_AUDIT_MAX_CTX_ROWS", "512"))
_MAX_CTX_DUMPS = int(os.environ.get("SGLANG_DSPARK_AUDIT_MAX_CTX_DUMPS", "24"))

_lock = threading.Lock()
_step = 0
_ctx = 0
_loc = 0


def enabled() -> bool:
    return bool(_DIR)


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _path(tag: str, idx: int) -> str:
    return os.path.join(_DIR, f"{tag}_{idx:05d}.pt")


def _save(tag: str, idx: int, tensors: Dict[str, object]) -> None:
    out = {}
    for key, value in tensors.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.detach().to("cpu", non_blocking=False).clone()
        else:
            out[key] = value
    torch.save(out, _path(tag, idx))


def topk(logits: torch.Tensor, k: Optional[int] = None) -> Dict[str, torch.Tensor]:
    k = _TOP_K if k is None else int(k)
    k = min(k, int(logits.shape[-1]))
    values, ids = torch.topk(logits.detach().float(), k, dim=-1)
    return {"val": values, "idx": ids.to(torch.int32)}


def dump_step(*, step: int, **tensors) -> None:
    """Dump one decode step's audit tensors (never inside graph capture)."""
    if not _DIR or _capturing():
        return
    global _step
    with _lock:
        idx = _step
        _step += 1
    _save("step", idx, {"audit_step": idx, "forward_ct": step, **tensors})


def dump_commit_ctx(**tensors) -> None:
    """Dump a committed context hidden projection (eager prefill commits only)."""
    if not _DIR or _capturing():
        return
    rows = tensors.get("main_x")
    if rows is not None and int(rows.shape[0]) > _MAX_CTX_ROWS:
        return
    global _ctx
    with _lock:
        if _ctx >= _MAX_CTX_DUMPS:
            return
        idx = _ctx
        _ctx += 1
    _save("ctx", idx, {"audit_ctx": idx, **tensors})


def dump_commit_loc(**tensors) -> None:
    """Dump a committed context's positions / SWA rows (eager prefill only)."""
    if not _DIR or _capturing():
        return
    positions = tensors.get("positions")
    if positions is not None and int(positions.numel()) > _MAX_CTX_ROWS:
        return
    global _loc
    with _lock:
        if _loc >= _MAX_CTX_DUMPS:
            return
        idx = _loc
        _loc += 1
    _save("loc", idx, {"audit_loc": idx, **tensors})
