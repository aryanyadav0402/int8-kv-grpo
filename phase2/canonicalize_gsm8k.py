"""Freeze the already validated strict GSM8K parquets on shared storage.

Run on an allocated compute node with pyarrow available. Existing canonical files
are verified and never silently replaced.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import pyarrow.parquet as pq

from prepare_gsm8k_strict import SUFFIXES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(path: Path, expected_rows: int, suffix: str, version: str) -> dict:
    table = pq.read_table(path)
    assert table.num_rows == expected_rows, (path, table.num_rows)
    for messages in table["prompt"].to_pylist():
        assert len(messages) == 1 and messages[0]["role"] == "user"
        content = messages[0]["content"]
        assert content.endswith(suffix), path
        if version == "v2":
            assert "#### 42" not in content, path
    return {"sha256": sha256(path), "rows": table.num_rows}


def canonicalize(source_dir: Path, destination_dir: Path, version: str = "v1") -> dict:
    suffix = SUFFIXES[version]
    destination_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, rows in (("train", 7473), ("test", 1319)):
        source = source_dir / f"{name}.parquet"
        target = destination_dir / f"{name}.parquet"
        source_info = inspect(source, rows, suffix, version)
        if target.exists():
            assert sha256(target) == source_info["sha256"], f"Canonical file drift: {target}"
        else:
            temporary = destination_dir / f".{name}.{os.getpid()}.parquet"
            shutil.copyfile(source, temporary)
            assert sha256(temporary) == source_info["sha256"]
            os.replace(temporary, target)
        entries[name] = {"path": str(target), **inspect(target, rows, suffix, version)}
    registry = {
        "dataset": f"gsm8k_strict_{version}",
        "source_dataset": "openai/gsm8k",
        "deviation_from_brief": "Replace verl's ambiguous GSM8K prompt with an explicit final line: #### <number>.",
        "prompt_suffix": suffix,
        "prompt_suffix_sha256": hashlib.sha256(suffix.encode()).hexdigest(),
        "files": entries,
    }
    if version == "v2":
        registry["supersedes"] = "gsm8k_strict_v1"
        registry["reason"] = "v1 example number '42' was copied verbatim by OLMo-2-1B (gate 3662246)"
    registry_path = destination_dir / "dataset_manifest.json"
    serialized = json.dumps(registry, indent=2, sort_keys=True) + "\n"
    if registry_path.exists():
        assert registry_path.read_text() == serialized, "Canonical registry drift"
    else:
        registry_path.write_text(serialized)
    return registry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--destination-dir", type=Path, required=True)
    parser.add_argument("--version", choices=SUFFIXES, default="v1")
    args = parser.parse_args()
    print(json.dumps(canonicalize(args.source_dir, args.destination_dir, args.version), indent=2))
