"""Freeze the MATH val500 subset and summarize its TK-08 baseline predictions."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


BASE = Path("/home/USER/mismatch-lab")
SOURCE = BASE / "data/math_lighteval/v1"
TARGET = BASE / "data/math_lighteval/v1-val500"
PREDICTIONS = BASE / "results/baseline-qwen3-math-3664018/predictions.jsonl"
SELECTION = "sorted(numpy.random.default_rng(0).choice(5000, 500, replace=False))"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    source_manifest = json.loads((SOURCE / "dataset_manifest.json").read_text())
    source_test = SOURCE / "test.parquet"
    source_train = SOURCE / "train.parquet"
    assert sha256(source_test) == source_manifest["files"]["test"]["sha256"]
    assert sha256(source_train) == source_manifest["files"]["train"]["sha256"]
    table = pq.read_table(source_test)
    assert table.num_rows == 5000
    indices = sorted(np.random.default_rng(0).choice(5000, 500, replace=False).tolist())
    assert len(indices) == len(set(indices)) == 500
    subset = table.take(pa.array(indices, type=pa.int64()))
    assert subset.num_rows == 500 and subset.schema.equals(table.schema)

    predictions = {}
    with PREDICTIONS.open() as stream:
        for line in stream:
            row = json.loads(line)
            index = row["index"]
            assert index not in predictions
            predictions[index] = row
    assert len(predictions) == 5000
    truths = subset["reward_model"].to_pylist()
    selected = []
    for index, reward_model in zip(indices, truths):
        prediction = predictions[index]
        assert prediction["ground_truth"] == reward_model["ground_truth"], index
        selected.append(prediction)
    baseline = {
        "job_id": "3664018",
        "predictions_sha256": sha256(PREDICTIONS),
        "count": len(selected),
        "accuracy": sum(row["score"] for row in selected) / len(selected),
        "clip_ratio": sum(row["clipped"] for row in selected) / len(selected),
        "mean_response_length": sum(row["response_length"] for row in selected) / len(selected),
    }

    TARGET.mkdir(parents=True, exist_ok=False)
    target_train = TARGET / "train.parquet"
    target_test = TARGET / "test.parquet"
    shutil.copyfile(source_train, target_train)
    pq.write_table(subset, target_test, compression="zstd")
    assert sha256(target_train) == source_manifest["files"]["train"]["sha256"]
    manifest = {
        "dataset": source_manifest["dataset"],
        "prompt_note": source_manifest["prompt_note"],
        "files": {
            "train": {"path": str(target_train), "rows": 7500, "sha256": sha256(target_train)},
            "test": {"path": str(target_test), "rows": 500, "sha256": sha256(target_test)},
        },
        "source_test_sha256": sha256(source_test),
        "selection": SELECTION,
        "indices": indices,
        "numpy_version": np.__version__,
        "baseline_tk08": baseline,
    }
    (TARGET / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"test_sha256": manifest["files"]["test"]["sha256"],
                      "train_sha256": manifest["files"]["train"]["sha256"],
                      "baseline_tk08": baseline}, indent=2), flush=True)


if __name__ == "__main__":
    main()
