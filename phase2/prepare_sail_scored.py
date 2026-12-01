"""Version the sail sanity set with a verl-compatible math reward source."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_COMMIT = "a4a7659dfababdc94c74c76c3c0155e561d71748"
SOURCE_SHA256 = "6515f853a33f9c72778f9fc2f8d481c8de383d983b385420aee72de23e2a5dd7"
SCORER = "DigitalLearningGmbH/MATH-lighteval"


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination-dir", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.source) != SOURCE_SHA256:
        raise ValueError("Sail source parquet differs from the pinned commit")
    original = pq.read_table(args.source)
    if original.num_rows != 1460 or any(original["data_source"].to_pylist()):
        raise ValueError("Unexpected sail sanity schema or data_source")
    if not all("\\boxed" in prompt[-1]["content"] for prompt in original["prompt"].to_pylist()):
        raise ValueError("Sail prompts do not request boxed final answers")
    scored = original.set_column(
        original.schema.get_field_index("data_source"), "data_source",
        pa.array([SCORER] * original.num_rows),
    )
    args.destination_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split in ("train", "test"):
        path = args.destination_dir / f"{split}.parquet"
        if not path.exists():
            pq.write_table(scored, path, compression="zstd")
        if not pq.read_table(path).equals(scored):
            raise ValueError(f"Derived {split} parquet differs from frozen source content")
        files[split] = {"path": str(path), "sha256": sha256(path), "rows": scored.num_rows}
    manifest = {
        "dataset": "sail-sg/Precision-RL-verl/sanity_test/math_1460",
        "source_commit": SOURCE_COMMIT,
        "source_path": str(args.source), "source_sha256": SOURCE_SHA256,
        "deviation": "The source data_source is empty; assign the pinned verl boxed MATH scorer without changing prompts or answers.",
        "scorer_data_source": SCORER,
        "prompt_note": "The original sail prompt requests a boxed final answer. Train and validation use the same 1460 rows.",
        "files": files,
    }
    target = args.destination_dir / "dataset_manifest.json"
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if target.exists():
        if target.read_text() != payload:
            raise ValueError("Sail v2 manifest drift")
    else:
        target.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
