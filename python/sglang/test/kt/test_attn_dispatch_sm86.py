"""CPU tests for the SM86 sparse-MLA dispatch wiring (M4b).

Nothing here needs CUDA or a tensor: the capability probe is mocked and the
backend predicate/metadata paths are exercised on a bare ``object.__new__``
instance. The import-safety check runs in a subprocess so ``flash_mla`` cannot
already be in ``sys.modules`` from another test module's imports.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from sglang.kernels.ops.attention.dsv4.sm86 import dispatch
from sglang.srt.layers.attention import deepseek_v4_backend as backend_mod

pytestmark = pytest.mark.cpu


@pytest.fixture(autouse=True)
def _reset_dispatch_caches():
    """The backend helpers are lru_cached; keep mocked capabilities honest."""
    for helper in (
        backend_mod._triton_sparse_mla_path,
        backend_mod._flashmla_metadata_enabled,
    ):
        helper.cache_clear()
    yield
    for helper in (
        backend_mod._triton_sparse_mla_path,
        backend_mod._flashmla_metadata_enabled,
    ):
        helper.cache_clear()


def _bare_backend(*, triton_attn: bool):
    backend = object.__new__(backend_mod.DeepseekV4AttnBackend)
    backend._sm86_triton_attn = triton_attn
    backend.trtllm_attn = False
    backend.forward_metadata = SimpleNamespace(late_layer_tail=None)
    return backend


def test_should_use_triton_fallback(monkeypatch):
    monkeypatch.setattr(dispatch, "device_capability", lambda: (8, 6))
    assert dispatch.should_use_triton_fallback() is True
    monkeypatch.setattr(dispatch, "device_capability", lambda: (9, 0))
    assert dispatch.should_use_triton_fallback() is False


def test_select_sparse_mla_backend():
    assert dispatch.select_sparse_mla_backend((8, 6)) == "triton"
    assert dispatch.select_sparse_mla_backend((8, 6), backend="triton") == "triton"
    assert dispatch.select_sparse_mla_backend((9, 0)) == "flash_mla"
    assert dispatch.select_sparse_mla_backend((9, 0), backend="triton") == "triton"
    assert dispatch.select_sparse_mla_backend((12, 0)) == "flashinfer_sm120"
    with pytest.raises(ValueError):
        dispatch.select_sparse_mla_backend((8, 6), backend="bogus")


def test_triton_path_selection(monkeypatch):
    monkeypatch.setattr(dispatch, "device_capability", lambda: (8, 6))
    assert backend_mod._triton_sparse_mla_path() is True
    assert backend_mod._flashmla_metadata_enabled() is False

    monkeypatch.setattr(dispatch, "device_capability", lambda: (9, 0))
    backend_mod._triton_sparse_mla_path.cache_clear()
    backend_mod._flashmla_metadata_enabled.cache_clear()
    assert backend_mod._triton_sparse_mla_path() is False
    assert backend_mod._flashmla_metadata_enabled() is True


def test_metadata_disabled_on_triton(monkeypatch):
    monkeypatch.setattr(dispatch, "device_capability", lambda: (8, 6))
    assert backend_mod._create_flashmla_metadata() is None
    metadata = object.__new__(backend_mod.DSV4AttnMetadata)
    for compress_ratio in (0, 1, 2, 4, 128):
        assert metadata.get_flashmla_metadata(compress_ratio) is None


def test_sm100_keeps_the_native_path(monkeypatch):
    # The dispatch table alone would say "triton" for (10, 0); the backend
    # keeps SM100 on FlashMLA because the installed wheel ships sm_100 cubins.
    monkeypatch.setattr(dispatch, "device_capability", lambda: (10, 0))
    monkeypatch.setattr(
        backend_mod,
        "get_platform",
        lambda: SimpleNamespace(is_sm100=True, is_sm120=False),
    )
    assert backend_mod._triton_sparse_mla_path() is False
    assert backend_mod._flashmla_metadata_enabled() is True


def test_use_sparse_prefill_false_on_triton():
    backend = _bare_backend(triton_attn=True)
    # The early return must not touch the batch: a bare object() would fail
    # if it read forward_mode/is_cp_active.
    assert backend._use_sparse_prefill(object(), num_qo_tokens=1 << 20) is False


def test_use_sparse_prefill_native_predicate_unchanged(monkeypatch):
    backend = _bare_backend(triton_attn=False)
    monkeypatch.setattr(backend_mod, "is_cp_active", lambda _batch: False)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True)
    )
    assert backend._use_sparse_prefill(batch, num_qo_tokens=1 << 20) is True


_IMPORT_CHECK = textwrap.dedent(
    """
    import sys
    from unittest.mock import patch

    from sglang.kernels.ops.attention.dsv4.sm86 import dispatch

    with patch.object(dispatch, "device_capability", return_value=(8, 6)):
        from sglang.srt.layers.attention import deepseek_v4_backend as backend

        backend._triton_sparse_mla_path.cache_clear()
        backend._flashmla_metadata_enabled.cache_clear()
        assert backend._triton_sparse_mla_path() is True
        assert backend._flashmla_metadata_enabled() is False
        assert backend._create_flashmla_metadata() is None

    assert "flash_mla" not in sys.modules, sorted(
        name for name in sys.modules if name.startswith("flash_mla")
    )
    """
)


def test_backend_import_and_metadata_never_import_flash_mla():
    # A fresh interpreter: other test modules may have imported flash_mla.
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_CHECK],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
