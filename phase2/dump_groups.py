"""Write one line per prompt group of a rollout directory: step, prompt hash, rows, score sum."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines = ["step\tinput_sha256_16\trows\tscore_sum"]
    for step in range(1, args.steps + 1):
        groups = {}
        with (args.input_dir / f"{step}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["step"] != step:
                    raise ValueError(f"{step}.jsonl: row with step {row['step']}")
                key = hashlib.sha256(row["input"].encode("utf-8")).hexdigest()[:16]
                group = groups.setdefault(key, [0, 0.0])
                group[0] += 1
                group[1] += float(row["score"])
        for key, (rows, total) in groups.items():
            lines.append(f"{step}\t{key}\t{rows}\t{total:g}")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"groups written: {len(lines) - 1}")


if __name__ == "__main__":
    main()
