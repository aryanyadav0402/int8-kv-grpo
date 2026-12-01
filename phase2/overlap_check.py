#!/usr/bin/env python3
"""Compare user prompts and inferred problem statements; --out is a JSON file."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


LEVELS = ("exact_prompt", "statement_whitespace", "statement_lower_no_whitespace")
PAIRS = (("sanity", "math_train"), ("sanity", "math_test"),
         ("sanity", "val500"), ("math_train", "math_test"))


def user_texts(rows, name):
    texts = []
    for index, row in enumerate(rows):
        messages = row.get("prompt") if isinstance(row, dict) else None
        if not isinstance(messages, (list, tuple)):
            raise ValueError("{} row {}: prompt must be a message list".format(name, index))
        users = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
        if len(users) != 1 or not isinstance(users[0].get("content"), str):
            raise ValueError("{} row {}: require exactly one user with string content".format(name, index))
        texts.append(users[0]["content"])
    if not texts:
        raise ValueError("{}: empty file".format(name))
    return texts


def instructions(texts, name):
    prefix = os.path.commonprefix(texts)
    suffix = os.path.commonprefix([t[::-1] for t in texts])[::-1]
    if not prefix and not suffix:
        raise ValueError("{}: no common instruction prefix or suffix".format(name))
    statements = []
    for index, text in enumerate(texts):
        if len(prefix) + len(suffix) >= len(text):
            raise ValueError("{} row {}: instruction boundaries overlap or statement is empty".format(name, index))
        statement = text[len(prefix):len(text) - len(suffix) if suffix else len(text)]
        if not statement.strip():
            raise ValueError("{} row {}: empty statement".format(name, index))
        statements.append(statement)
    return {"prefix": prefix, "suffix": suffix}, statements


def compare_rows(files):
    keys = {}
    detected = {}
    for name, rows in files.items():
        texts = user_texts(rows, name)
        detected[name], statements = instructions(texts, name)
        collapsed = [" ".join(t.split()) for t in statements]
        keys[name] = (texts, collapsed, ["".join(t.lower().split()) for t in collapsed])
    counts = {}
    union = set()
    for left, right in PAIRS:
        pair = {}
        for level, label in enumerate(LEVELS):
            a, b = keys[left][level], keys[right][level]
            aset, bset = set(a), set(b)
            pair[label] = {"left_file": left, "right_file": right,
                           "left_rows": len(a), "right_rows": len(b),
                           "left_rows_matched_in_right": sum(t in bset for t in a),
                           "right_rows_matched_in_left": sum(t in aset for t in b)}
            if (left, right) == ("sanity", "math_test"):
                union.update(i for i, text in enumerate(b) if text in aset)
        counts[left + "_vs_" + right] = pair
    controls = {}
    for label, left, right in (("sanity_in_math_train", "sanity", "math_train"),
                               ("val500_in_math_test", "val500", "math_test")):
        reference_sets = [set(values) for values in keys[right]]
        matched = {level: sum(text in reference_sets[i] for text in keys[left][i])
                   for i, level in enumerate(LEVELS)}
        controls[label] = {"controlled_file": left, "reference_file": right,
                           "controlled_rows": len(files[left]),
                           "matched_controlled_rows": matched,
                           "passed": matched[LEVELS[2]] == len(files[left])}
    return {"instructions": detected, "counts": counts,
            "sanity_math_test_union_indices": sorted(union), "controls": controls}


def failed_controls(result):
    return [name for name, control in result["controls"].items() if not control["passed"]]


def fixture_rows():
    def rows(texts):
        return [{"prompt": [{"role": "user", "content": t}]} for t in texts]
    return {
        "sanity": rows(["Alpha SOLVE", "Beta  two SOLVE", "Gamma X SOLVE", "Alpha SOLVE", "Zeta SOLVE"]),
        "math_train": rows(["Alpha SOLVE", "Beta two SOLVE", "Gamma X SOLVE", "Alpha SOLVE", "Alpha SOLVE", "Zeta SOLVE", "Omega SOLVE"]),
        "math_test": rows(["Alpha SOLVE", "Beta two SOLVE", "gamma  x SOLVE", "Alpha SOLVE", "Delta SOLVE"]),
        "val500": rows(["ANSWER Alpha", "ANSWER Beta two", "ANSWER gamma x", "ANSWER Alpha", "ANSWER Delta"]),
    }


def basic_fixture_check():
    files = fixture_rows()
    result = compare_rows(files)
    expected = {
        "sanity_vs_math_train": [(4, 5), (5, 6), (5, 6)],
        "sanity_vs_math_test": [(2, 2), (3, 3), (4, 4)],
        "sanity_vs_val500": [(0, 0), (3, 3), (4, 4)],
        "math_train_vs_math_test": [(4, 3), (4, 3), (5, 4)],
    }
    for pair, values in expected.items():
        for level, (left, right) in zip(LEVELS, values):
            actual = result["counts"][pair][level]
            assert actual["left_rows_matched_in_right"] == left, (pair, level)
            assert actual["right_rows_matched_in_left"] == right, (pair, level)
    assert result["sanity_math_test_union_indices"] == [0, 1, 2, 3]
    assert result["instructions"] == {
        "sanity": {"prefix": "", "suffix": " SOLVE"},
        "math_train": {"prefix": "", "suffix": " SOLVE"},
        "math_test": {"prefix": "", "suffix": " SOLVE"},
        "val500": {"prefix": "ANSWER ", "suffix": ""}}
    assert result["controls"]["sanity_in_math_train"]["passed"]
    failed = fixture_rows()
    failed["math_train"] = failed["math_train"][1:]
    failed["math_train"] = [r for r in failed["math_train"] if r["prompt"][0]["content"] != "Alpha SOLVE"]
    assert not compare_rows(failed)["controls"]["sanity_in_math_train"]["passed"]
    invalid = [[], [{"prompt": []}], [{"prompt": [{"role": "user", "content": 1}]}],
               [{"prompt": [{"role": "user", "content": "x"}] * 2}], [{}]]
    for rows in invalid:
        try:
            user_texts(rows, "bad")
        except ValueError:
            pass
        else:
            raise AssertionError("invalid user shape accepted")
    for texts in (["abc", "xyz"], ["SOLVE", "problem SOLVE"], ["abc", "abc"]):
        try:
            instructions(texts, "bad")
        except ValueError:
            pass
        else:
            raise AssertionError("invalid instruction boundaries accepted")
    return {"passed": True, "expected_pair_counts": expected,
            "union_indices": [0, 1, 2, 3], "failed_positive_control_detected": True,
            "invalid_user_cases": len(invalid), "invalid_instruction_cases": 3}


def fixture_check():
    basic = basic_fixture_check()
    def rows(texts):
        return [{"prompt": [{"role": "user", "content": text}]} for text in texts]
    files = {
        "sanity": rows(["Alpha SAIL", "x+1 SAIL", "CaseQ SAIL", " Beta  two SAIL", "Alpha SAIL", "MissZ SAIL"]),
        "math_train": rows(["MATH Alpha", "MATH x + 1", "MATH caseq", "MATH Beta two", "MATH Alpha", "MATH MissZ", "MATH OtherK"]),
        "math_test": rows(["Other0 TEST", "Beta two TEST", "Other2 TEST", "x + 1 TEST", "caseq TEST", "Alpha TEST", "Alpha TEST"]),
        "val500": rows(["VAL Alpha", "VAL MissZ", "VAL OtherJ", "VAL caseq"]),
    }
    result = compare_rows(files)
    expected = {
        "sanity_vs_math_train": [(0, 0), (4, 4), (6, 6)],
        "sanity_vs_math_test": [(0, 0), (3, 3), (5, 5)],
        "sanity_vs_val500": [(0, 0), (3, 2), (4, 3)],
        "math_train_vs_math_test": [(0, 0), (5, 5), (5, 5)],
    }
    for pair, values in expected.items():
        for level, (left, right) in zip(LEVELS, values):
            actual = result["counts"][pair][level]
            assert actual["left_rows_matched_in_right"] == left, (pair, level, actual)
            assert actual["right_rows_matched_in_left"] == right, (pair, level, actual)
            assert actual["left_rows"] == len(files[actual["left_file"]])
            assert actual["right_rows"] == len(files[actual["right_file"]])
    assert result["instructions"] == {
        "sanity": {"prefix": "", "suffix": " SAIL"},
        "math_train": {"prefix": "MATH ", "suffix": ""},
        "math_test": {"prefix": "", "suffix": " TEST"},
        "val500": {"prefix": "VAL ", "suffix": ""}}
    assert result["sanity_math_test_union_indices"] == [1, 3, 4, 5, 6]
    assert result["controls"]["sanity_in_math_train"]["passed"]
    assert result["controls"]["sanity_in_math_train"]["matched_controlled_rows"][LEVELS[1]] == 4
    failed = dict(files)
    failed["math_train"] = rows(["MATH Alpha", "MATH x + 1", "MATH caseq", "MATH Beta two",
                                "MATH Alpha", "MATH Alpha", "MATH Alpha", "MATH OtherK"])
    failure = compare_rows(failed)
    assert not failure["controls"]["sanity_in_math_train"]["passed"]
    assert failure["counts"]["sanity_vs_math_train"][LEVELS[2]]["right_rows_matched_in_left"] >= len(files["sanity"])
    # A whole-prompt match can disappear after independently inferred instructions.
    exact_files = {name: rows(["Alpha SOLVE", "Bet SOLVE", "Gam? SOLVE"])
                   for name in ("sanity", "math_train", "val500")}
    exact_files["math_test"] = rows(["Kappa GIVE", "Alpha SOLVE", "Lambda SOLVE"])
    exact = compare_rows(exact_files)
    assert exact["instructions"]["math_test"] == {"prefix": "", "suffix": "VE"}
    assert exact["sanity_math_test_union_indices"] == [1]
    assert [exact["counts"]["sanity_vs_math_test"][k]["left_rows_matched_in_right"]
            for k in LEVELS] == [1, 0, 0]
    # Leading/trailing statement spaces must collapse, but whole prompts stay exact.
    edge_files = {name: rows(["DO Alpha", "DO Bet", "DO Gam?"])
                  for name in ("sanity", "math_train", "val500")}
    edge_files["math_test"] = rows(["DO Alpha ", "DO  Bet", "DO OtherZ"])
    edge = compare_rows(edge_files)
    assert edge["instructions"]["math_test"] == {"prefix": "DO ", "suffix": ""}
    assert [edge["counts"]["sanity_vs_math_test"][k]["left_rows_matched_in_right"]
            for k in LEVELS] == [0, 2, 2]
    controlled = {
        "sanity": rows(["Alpha SAIL", "Bet SAIL", "X+1 SAIL"]),
        "math_train": rows(["TRAIN Alpha", "TRAIN Bet", "TRAIN x + 1"]),
        "math_test": rows(["Alpha TEST", "Bet TEST", "X+1 TEST", "Alpha TEST"]),
        "val500": rows(["VAL Alpha", "VAL Bet", "VAL x + 1"]),
    }
    both = compare_rows(controlled)
    assert failed_controls(both) == []
    for name in ("sanity_in_math_train", "val500_in_math_test"):
        control = both["controls"][name]
        assert control["controlled_rows"] == 3
        assert control["matched_controlled_rows"][LEVELS[1]] == 2
        assert control["matched_controlled_rows"][LEVELS[2]] == 3
    for sanity_fails, val_fails in ((True, False), (False, True), (True, True)):
        changed = dict(controlled)
        if sanity_fails:
            changed["math_train"] = rows(["TRAIN Alpha", "TRAIN Alpha", "TRAIN Bet", "TRAIN OtherZ"])
        if val_fails:
            changed["val500"] = rows(["VAL Alpha", "VAL Bet", "VAL MissingQ"])
        result = compare_rows(changed)
        expected_failures = []
        if sanity_fails:
            expected_failures.append("sanity_in_math_train")
        if val_fails:
            expected_failures.append("val500_in_math_test")
        assert failed_controls(result) == expected_failures
        # Repeated reference rows make the wrong counting direction look sufficient.
        if sanity_fails:
            reference = user_texts(changed["math_train"], "math_train")
            _, statements = instructions(reference, "math_train")
            assert sum(t in {"Alpha", "Bet", "X+1"} for t in statements) >= 3
        if val_fails:
            reference = user_texts(changed["math_test"], "math_test")
            _, statements = instructions(reference, "math_test")
            assert sum(t in {"Alpha", "Bet", "MissingQ"} for t in statements) >= 3
    return {"passed": True, "basic": basic, "real_layout_expected_counts": expected,
            "real_layout_union": [1, 3, 4, 5, 6], "control_requires_level_3": True,
            "control_uses_sanity_direction": True, "level_1_only_union": [1],
            "end_whitespace_counts": [0, 2, 2],
            "both_controls_require_level_3": True, "control_failure_combinations": 4}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sanity", "math-train", "math-test", "val500"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fixture = fixture_check()
    output = {"fixture": fixture, "inputs": {}, "script_sha256": sha256(__file__),
              "conventions": {
                  "instruction": "Longest common prefix and suffix of all user texts, exactly as saved; overlapping boundaries, empty statements and no common text are errors. Common text is inferred, not a semantic classification.",
                  "levels": "Whole user text unchanged; remove inferred prefix/suffix then collapse Python str.split whitespace and trim; then lower() and remove all str.split whitespace (Unicode whitespace).",
                  "counts": "Count each matching row in each direction, including duplicates; not Cartesian pairs or unique statements.",
                  "union": "Sorted 0-based math_test row positions matched by sanity at any level, including all duplicate rows.",
                  "controls": "Every sanity row must match math_train and every val500 row must match math_test at level 3. Counts follow the controlled-file direction. Write full JSON, print one stderr line per failed control, and exit non-zero if either fails."}}
    try:
        import pyarrow.parquet as pq
        files = {}
        for name in ("sanity", "math_train", "math_test", "val500"):
            path = getattr(args, name)
            rows = pq.read_table(path).to_pylist()
            output["inputs"][name] = {"path": str(path), "sha256": sha256(path), "rows": len(rows)}
            files[name] = rows
        output.update(compare_rows(files))
    except Exception as error:
        output["error"] = "{}: {}".format(type(error).__name__, error)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        raise
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    failures = failed_controls(output)
    for name in failures:
        print("control failed: " + name, file=sys.stderr)
    if failures:
        sys.exit(1)
    print("wrote overlap report to {}".format(args.out))


if __name__ == "__main__":
    main()
