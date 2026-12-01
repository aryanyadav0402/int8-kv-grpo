"""Freeze hashes and prompt metadata for a non-GSM8K dataset pair."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prompt-note", required=True)
    args = parser.parse_args()
    files = {}
    for split in ("train", "test"):
        path = args.directory / f"{split}.parquet"
        table = pq.read_table(path)
        prompts = table["prompt"].to_pylist()
        assert all(isinstance(prompt, list) and len(prompt) >= 1 for prompt in prompts)
        files[split] = {"path": str(path), "sha256": sha256(path), "rows": table.num_rows}
    payload = {"dataset": args.dataset, "prompt_note": args.prompt_note, "files": files}
    target = args.directory / "dataset_manifest.json"
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if target.exists():
        assert target.read_text() == serialized, "Dataset manifest drift"
    else:
        target.write_text(serialized)
    print(serialized)


if __name__ == "__main__":
    main()
