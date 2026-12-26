"""Test environment for the DSV4.1-Flash x SGLang x kt-kernel port.

Adds the repo root (which holds ``tests_tools/``) to ``sys.path`` and registers
the markers used by this suite. Every test starts CPU-only; ``gpu`` tests are
skipped automatically when CUDA is unavailable, and ``weight`` tests are skipped
unless the local checkpoint shard is present.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def pytest_configure(config: pytest.Config) -> None:
    for marker, description in (
        ("cpu", "CPU-only test; runs everywhere"),
        ("gpu", "needs a CUDA device (real A6000)"),
        ("interpret", "runs a Triton kernel under TRITON_INTERPRET=1"),
        ("weight", "reads real checkpoint shards from /backup2 or the model dir"),
        ("slow", "takes more than a few seconds"),
    ):
        config.addinivalue_line("markers", f"{marker}: {description}")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return _REPO_ROOT


@pytest.fixture()
def tiny_ckpt(tmp_path: Path):
    """A freshly written tiny V4.1 checkpoint (one shard, a few MB)."""
    from tests_tools.tiny_model import write_tiny_checkpoint

    root = tmp_path / "tiny_ckpt"
    cfg = write_tiny_checkpoint(root)
    return root, cfg
