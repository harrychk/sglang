# Vendored legacy `triton_kernels` (matmul_ogs) for the V4 MXFP4 runner

SGLang 0.5.23's Python environment ships a **newer** `triton_kernels`
(site-packages) whose MoE-facing module is `matmul.py`; it no longer contains
`matmul_ogs.py`, `routing.py`, or `matmul_ogs_details/` — the gather-or-scatter
grouped GEMM `sglang/srt/layers/quantization/v4_triton_kernels_moe.py` needs.

The kt-sglang fork's MXFP4 GPU runner was validated against the older
Triton-repo `triton_kernels` package (pure Python + Triton JIT, no compiled
extensions). This directory is a verbatim copy of that package from

    /home/jhyt/miniconda3/envs/kt06-2/lib/python3.11/site-packages/triton_kernels

which is the Triton source tree's `python/triton_kernels` (MIT; upstream:
https://github.com/triton-lang/triton). It has been exercised on this host
with Triton 3.8.0 / torch 2.14.1+cu130 on SM86 (NVIDIA A6000) for both the
small correctness probe and the 4096-token × 384-expert × top-6 layer probe.

`v4_triton_kernels_moe._ensure_triton_kernels()` prepends this directory to
`sys.path` only when `triton_kernels.matmul_ogs` cannot be imported from the
installed package, so a proper installation of the old package (or a fork
environment) still wins when present. No other module in this SGLang tree
imports `triton_kernels`.

Do not edit these files; re-sync from the source tree instead.
