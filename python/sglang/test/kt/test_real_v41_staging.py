"""M8: real DeepSeek-V4.1-Flash no-engram staging (CPU only).

The real checkpoint is 48 shards / 510 GB; shards 47-48 hold only the two
engram tables (12 keys) and are the expensive part to download.  The staging
built by ``tests_tools/build_real_v41_noengram.py`` symlinks shards 1-46,
drops the engram keys from the index and clears the engram config fields, so
the 40-layer model can run with kt all-CPU experts before the engram shards
arrive.

These tests pin the staging contract:

* 46 symlinks only (no copies), sizes recorded in the manifest,
* 96,073 non-engram keys, zero ``.engram.`` keys, every key mapped to one of
  the staged shards and present in that shard's safetensors header,
* ``metadata.total_size`` equals the header tensor-byte sum,
* the config loader parses the staging with an empty engram layout,
* the loader's own index check accepts the staging -- and rejects an index that
  points at the missing engram shards,
* the build is reproducible: a fresh build into ``tmp_path`` is byte-identical
  to the staging on disk.

No tensor data is read (headers only) and no GPU is touched.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests_tools.build_real_v41_noengram import (
    CONFIG_NAME,
    COPY_FILES,
    DEFAULT_DEST,
    DEFAULT_SOURCE,
    INDEX_NAME,
    MANIFEST_NAME,
    N_SHARDS,
    build,
    check,
    read_header,
    shard_name,
)

pytestmark = [pytest.mark.cpu]

SOURCE = DEFAULT_SOURCE
STAGING = Path(os.environ.get("KT_V41_STAGING_DIR", str(DEFAULT_DEST)))
STAGED_SHARDS = [shard_name(i) for i in range(1, N_SHARDS + 1)]
EXPECTED_KEYS = 96073
DROPPED_ENGRAM_KEYS = 12

if not (SOURCE / INDEX_NAME).is_file():
    pytest.skip(
        f"real DSV4.1-Flash checkpoint not present at {SOURCE}", allow_module_level=True
    )


@pytest.fixture(scope="module")
def staging_dir() -> Path:
    manifest_path = STAGING / MANIFEST_NAME
    source = None
    if manifest_path.is_file():
        source = json.loads(manifest_path.read_text()).get("source")
    if (
        not (STAGING / INDEX_NAME).is_file()
        or source is None
        or Path(source).resolve() != SOURCE.resolve()
    ):
        build(SOURCE, STAGING)
    return STAGING


@pytest.fixture(scope="module")
def filtered_index(staging_dir: Path) -> dict:
    return json.loads((staging_dir / INDEX_NAME).read_text())


@pytest.fixture(scope="module")
def source_weight_map() -> dict:
    return json.loads((SOURCE / INDEX_NAME).read_text())["weight_map"]


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def test_staging_layout_is_46_symlinks(staging_dir: Path):
    links = sorted(p.name for p in staging_dir.glob("*.safetensors"))
    assert links == STAGED_SHARDS, "staging must hold exactly the 46 non-engram shards"

    manifest = json.loads((staging_dir / MANIFEST_NAME).read_text())
    assert manifest["n_staged_shards"] == N_SHARDS
    assert manifest["shards"].keys() == set(STAGED_SHARDS)

    for name in STAGED_SHARDS:
        link = staging_dir / name
        assert link.is_symlink(), f"{name} must be a symlink, not a copy"
        assert Path(os.readlink(link)) == SOURCE / name
        assert link.stat().st_size == manifest["shards"][name]

    for name in (CONFIG_NAME, INDEX_NAME, *COPY_FILES):
        path = staging_dir / name
        assert path.is_file() and not path.is_symlink(), f"{name} must be a real file"


# --------------------------------------------------------------------------- #
# Index filtering
# --------------------------------------------------------------------------- #
def test_filtered_index_has_no_engram_keys(filtered_index: dict, source_weight_map: dict):
    weight_map = filtered_index["weight_map"]
    assert len(weight_map) == EXPECTED_KEYS
    assert not [k for k in weight_map if ".engram." in f".{k}"]

    dropped = {k for k in source_weight_map if ".engram." in f".{k}"}
    assert len(dropped) == DROPPED_ENGRAM_KEYS
    assert {k.split(".")[1] for k in dropped} == {"1", "14"}
    assert set(weight_map) == set(source_weight_map) - dropped


def test_every_key_maps_to_a_staged_shard(filtered_index: dict):
    weight_map = filtered_index["weight_map"]
    referenced = set(weight_map.values())
    assert referenced <= set(STAGED_SHARDS), (
        f"index references unstaged shards: {sorted(referenced - set(STAGED_SHARDS))}"
    )
    assert shard_name(47) not in referenced and shard_name(48) not in referenced


def test_every_key_exists_in_its_shard_header(staging_dir: Path, filtered_index: dict):
    from safetensors import safe_open

    weight_map = filtered_index["weight_map"]
    total_size = 0
    for name in STAGED_SHARDS:
        path = staging_dir / name
        with safe_open(str(path), framework="numpy") as handle:
            header_keys = set(handle.keys())
        mapped = {k for k, v in weight_map.items() if v == name}
        assert mapped == header_keys, (
            f"{name}: index maps {len(mapped)} keys but the header has {len(header_keys)}"
        )
        header = read_header(path)
        total_size += sum(
            entry["data_offsets"][1] - entry["data_offsets"][0]
            for key, entry in header.items()
            if key != "__metadata__"
        )
    assert filtered_index["metadata"] == {"total_size": total_size}
    # 307.21 GB, i.e. 510.29 GB source total_size minus both engram shards.
    assert total_size == 307212946760


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_config_engram_fields_are_empty():
    text = json.loads((STAGING / CONFIG_NAME).read_text())["text_config"]
    assert text["engram_layer_ids"] == []
    assert text["engram_num_embeddings"] == []
    for field in (
        "engram_vocab_size",
        "engram_n_heads",
        "engram_head_dim",
        "engram_compressed_vocab_size",
    ):
        assert text[field] == 0, f"{field} must be 0"
    assert text["engram_max_ngram_size"] == 1
    # Everything that defines the 40-layer model must be untouched.
    assert text["num_hidden_layers"] == 40
    assert text["hidden_size"] == 5120
    assert text["n_routed_experts"] == 384
    assert text["num_experts_per_tok"] == 6
    assert text["dspark_target_layer_ids"] == [37, 38, 39]


def test_config_loader_parses_empty_engram():
    from sglang.srt.configs.deepseek_v41 import DeepseekV41Config

    cfg = DeepseekV41Config.from_pretrained(str(STAGING))
    assert not cfg.engram_layer_ids
    assert not cfg.engram_num_embeddings
    assert cfg.engram_max_ngram_size == 1
    assert cfg.num_hidden_layers == 40
    assert cfg.hidden_size == 5120


# --------------------------------------------------------------------------- #
# Loader view / reproducibility
# --------------------------------------------------------------------------- #
def test_loader_index_check_accepts_staging(staging_dir: Path):
    from sglang.srt.model_loader.weight_utils import (
        filter_duplicate_safetensors_files,
    )

    files = sorted(str(p) for p in staging_dir.glob("*.safetensors"))
    kept = filter_duplicate_safetensors_files(
        files, str(staging_dir), INDEX_NAME, allow_patterns=None
    )
    assert len(kept) == N_SHARDS


def test_loader_index_check_rejects_missing_engram_shard(tmp_path: Path, filtered_index: dict):
    from sglang.srt.model_loader.weight_utils import (
        filter_duplicate_safetensors_files,
    )

    tampered = tmp_path / "tampered"
    tampered.mkdir()
    for name in STAGED_SHARDS:
        os.symlink(SOURCE / name, tampered / name)
    bad = json.loads(json.dumps(filtered_index))
    bad["weight_map"]["layers.1.engram.embed.weight"] = shard_name(47)
    (tampered / INDEX_NAME).write_text(json.dumps(bad))

    files = sorted(str(p) for p in tampered.glob("*.safetensors"))
    with pytest.raises(RuntimeError, match="missing"):
        filter_duplicate_safetensors_files(files, str(tampered), INDEX_NAME)


def test_staging_is_reproducible(staging_dir: Path, tmp_path: Path):
    fresh = tmp_path / "fresh"
    build(SOURCE, fresh)
    for name in (CONFIG_NAME, INDEX_NAME, MANIFEST_NAME):
        assert (fresh / name).read_bytes() == (staging_dir / name).read_bytes(), (
            f"{name} changes between builds"
        )
    assert len(list(fresh.glob("*.safetensors"))) == N_SHARDS
    assert check(SOURCE, staging_dir) == []
