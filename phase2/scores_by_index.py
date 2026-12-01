#!/usr/bin/env python3
"""Write headerless index, score, clipped, response_length, finish_reason TSV.

Rows must be in index order 0..N-1. Scores use Python's numeric string form;
clipped uses lowercase true/false. Finish reasons must be strings without tabs,
CR or LF; null is rejected. Values are copied, never inferred from other fields.
All input is validated before writing; output is atomically replaced on success.
"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="\n") as stream:
        rows = []
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("line {} is not an object".format(number))
            rows.append(row)
    return rows


def scores_lines(rows):
    if not rows:
        raise ValueError("empty predictions")
    lines = []
    fields = ("index", "score", "clipped", "response_length", "finish_reason")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("row is not an object")
        for field in fields:
            if field not in row:
                raise ValueError("row {} missing {}".format(index, field))
        if type(row["index"]) is not int or row["index"] != index:
            raise ValueError("row {} must have index {}".format(index, index))
        score = row["score"]
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("row {} invalid score".format(index))
        if type(row["clipped"]) is not bool:
            raise ValueError("row {} invalid clipped".format(index))
        length = row["response_length"]
        if type(length) is not int or length < 0:
            raise ValueError("row {} invalid response_length".format(index))
        reason = row["finish_reason"]
        if not isinstance(reason, str) or any(c in reason for c in "\t\r\n"):
            raise ValueError("row {} invalid finish_reason".format(index))
        lines.append("{}\t{}\t{}\t{}\t{}\n".format(
            index, score, str(row["clipped"]).lower(), length, reason))
    return lines


def write_scores(path, lines):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=str(path.parent), delete=False) as stream:
            temporary = Path(stream.name)
            stream.writelines(lines)
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def fixture_check():
    rows = [
        dict(index=0, score=1.0, clipped=False, response_length=17, finish_reason="stop"),
        dict(index=1, score=0.0, clipped=True, response_length=4096, finish_reason="length"),
        dict(index=2, score=1.0, clipped=True, response_length=4095, finish_reason="stop"),
    ]
    rows[0]["output"] = "tab\tnewline\nseparators\u2028\u2029\u0085"
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "predictions.jsonl"
        source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                          encoding="utf-8")
        loaded = read_rows(source)
        assert loaded == rows
        expected = ["0\t1.0\tfalse\t17\tstop\n",
                    "1\t0.0\ttrue\t4096\tlength\n",
                    "2\t1.0\ttrue\t4095\tstop\n"]
        assert scores_lines(loaded) == expected
        target = Path(directory) / "scores.tsv"
        write_scores(target, expected)
        assert target.read_bytes() == "".join(expected).encode("utf-8")
        source.write_text("[]\n", encoding="utf-8")
        try:
            read_rows(source)
        except ValueError:
            pass
        else:
            raise AssertionError("non-object accepted")
    bad = [[]]
    for field in ("index", "score", "clipped", "response_length", "finish_reason"):
        row = dict(rows[0]); del row[field]
        bad.append([row])
    for field, values in (
        ("index", [True, 0.0, "0", 1]),
        ("score", [float("nan"), float("inf"), "1", True, None]),
        ("clipped", [0, "false", None]),
        ("response_length", [-1, 1.5, True, None]),
        ("finish_reason", [None, "s\tt", "s\nt", "s\rt"]),
    ):
        for value in values:
            row = dict(rows[0]); row[field] = value
            bad.append([row])
    bad.append([dict(rows[0]), dict(rows[0])])
    bad.append([dict(rows[0]), dict(rows[2])])
    for case in bad:
        try:
            scores_lines(case)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid fixture accepted: {!r}".format(case))
    return {"passed": True, "rows": len(rows), "invalid_cases": len(bad) + 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input_path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fixture = fixture_check()
    if args.out.exists():
        raise ValueError("output already exists: {}".format(args.out))
    if args.input_path.resolve() == args.out.resolve():
        raise ValueError("input and output paths must differ")
    lines = scores_lines(read_rows(args.input_path))
    write_scores(args.out, lines)
    print("fixture passed ({} invalid cases); wrote {} rows to {}".format(
        fixture["invalid_cases"], len(lines), args.out))


if __name__ == "__main__":
    main()
