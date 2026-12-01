"""Count equal-reward rollout groups in a completed TK-20 pilot."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def analyze_step(path: Path, step: int, expected_rows: int) -> dict:
    groups = defaultdict(list)
    rows = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            required = {"input", "output", "gts", "score", "step", "acc"}
            missing = required - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number}: missing {sorted(missing)}")
            if row["step"] != step:
                raise ValueError(f"{path}:{line_number}: step {row['step']} != {step}")
            if not isinstance(row["input"], str):
                raise ValueError(f"{path}:{line_number}: input is not text")
            assert row["score"] in {0.0, 1.0}, f"{path}:{line_number}: non-binary score {row['score']}"
            groups[row["input"]].append(row["score"])
            rows += 1
    if rows != expected_rows:
        raise ValueError(f"{path}: {rows} rows, expected {expected_rows}")

    histogram = Counter(map(len, groups.values()))
    size_eight = [scores for scores in groups.values() if len(scores) == 8]
    equal = sum(all(score == scores[0] for score in scores) for scores in size_eight)
    all_correct = sum(all(score == 1.0 for score in scores) for scores in size_eight)
    all_wrong = sum(all(score == 0.0 for score in scores) for scores in size_eight)
    anomalous = [
        {
            "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "input": text,
            "group_size": len(scores),
        }
        for text, scores in groups.items() if len(scores) != 8
    ]
    return {
        "step": step,
        "path": str(path.resolve()),
        "rows": rows,
        "groups": len(groups),
        "group_size_histogram": dict(sorted(histogram.items())),
        "non_size_eight_groups": anomalous,
        "size_eight_groups": len(size_eight),
        "size_eight_equal_score_groups": equal,
        "zero_advantage_fraction": equal / len(size_eight) if size_eight else None,
        "all_correct_groups": all_correct,
        "all_wrong_groups": all_wrong,
        "all_correct_fraction": all_correct / len(size_eight) if size_eight else None,
        "all_wrong_fraction": all_wrong / len(size_eight) if size_eight else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--rows-per-step", type=int, default=512)
    args = parser.parse_args()
    if args.steps < 1 or args.rows_per_step < 1:
        parser.error("steps and rows-per-step must be positive")
    expected = {f"{step}.jsonl" for step in range(1, args.steps + 1)}
    found = {path.name for path in args.input_dir.glob("*.jsonl")}
    if found != expected:
        raise ValueError(f"rollout files differ: missing={sorted(expected - found)}, extra={sorted(found - expected)}")
    result = {
        "input_dir": str(args.input_dir.resolve()),
        "expected_steps": args.steps,
        "expected_rows_per_step": args.rows_per_step,
        "steps": [analyze_step(args.input_dir / f"{step}.jsonl", step, args.rows_per_step)
                  for step in range(1, args.steps + 1)],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"steps": len(result["steps"]), "out": str(args.out.resolve())}))


if __name__ == "__main__":
    main()
