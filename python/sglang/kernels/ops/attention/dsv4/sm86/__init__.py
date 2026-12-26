"""SM_86 (Ampere) sparse-MLA decode kernels for DeepSeek-V4.

Standalone package: portable Triton kernels plus the capability dispatcher and
the ABI translation from the backend's ``flash_mla_with_kvcache`` call
signature. ``DeepseekV4AttnBackend`` selects this path on capabilities with no
``flash_mla`` binary; nothing here imports a CUDA-only extension, so the
kernels run on CPU under ``TRITON_INTERPRET=1``.
"""

from .dispatch import (
    BF16_ROW_BYTES,
    FP8_ROW_BYTES,
    device_capability,
    flash_mla_with_kvcache_triton,
    is_sm86_decode_fast_path,
    select_decode_kernel,
    select_sparse_mla_backend,
    should_use_triton_fallback,
)
from .sparse_mla import (
    decode_sparse_attention_bf16,
    decode_sparse_attention_bf16_legacy,
    decode_sparse_attention_triton,
)

__all__ = [
    "BF16_ROW_BYTES",
    "FP8_ROW_BYTES",
    "decode_sparse_attention_bf16",
    "decode_sparse_attention_bf16_legacy",
    "decode_sparse_attention_triton",
    "device_capability",
    "flash_mla_with_kvcache_triton",
    "is_sm86_decode_fast_path",
    "select_decode_kernel",
    "select_sparse_mla_backend",
    "should_use_triton_fallback",
]
