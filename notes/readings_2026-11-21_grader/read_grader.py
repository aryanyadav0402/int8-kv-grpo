#!/usr/bin/env python3
"""Grader check (21 Nov 2026): does verl's MATH grader treat thinking-style answers differently?

The rules are fixed in README.md, written before any answer was read. This script applies them to E's
saved greedy answers (`predictions.jsonl`) and prints per-run counts, accuracy under rules R0 to R4,
the arm means, and which arm-mean differences move by 1.0 pp or more under R1 or R2.

    python3 -I read_grader.py B1=/path/predictions.jsonl C1=... [B1_8k=...]

A label's first letter is its arm (A, B or C); "_8k" in a label marks the 8k cap, otherwise 4k.
Standard library only (Python 3.9). Nothing here is run by any job.
"""
import contextlib
import io
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math_reward_verl_6093e007 as mr  # noqa: E402  verl's grader at the pinned commit, unchanged

MATTERS_PP = 1.0
RULES = ("R0", "R1", "R2", "R3", "R4")


def think_style(text):
    """Opens with "Okay", or carries a think tag (the test of read_rollouts.py and read_b1_extra.py)."""
    return text.lstrip().startswith("Okay") or "<think>" in text or "</think>" in text


def quiet(fn, *args):
    """The grader prints the exceptions it swallows; count them instead of printing them."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*args)
    return out, bool(buf.getvalue().strip())


def boxed_all(text):
    """Every boxed answer, left to right, extracted the way last_boxed_only_string extracts the last."""
    found = []
    start = 0
    while True:
        idx = text.find("\\boxed", start)
        if idx < 0:
            break
        if text.startswith("\\boxed ", idx):
            found.append("\\boxed " + text[idx + len("\\boxed "):].split("$")[0])
            start = idx + 1
            continue
        depth, end, i = 0, None, idx
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
            i += 1
        if end is not None:
            found.append(text[idx:end + 1])
        start = idx + 1
    return found


def match(boxed, gt):
    try:
        return 1.0 if mr.is_equiv(mr.remove_boxed(boxed), gt) else 0.0
    except Exception:
        return 0.0


def norm(boxed):
    try:
        return mr.strip_string(mr.remove_boxed(boxed))
    except Exception:
        return boxed


def grade(rec):
    text, gt = rec["output"], rec["ground_truth"]
    r0, noisy = quiet(mr.compute_score, text, gt)
    after = text.rsplit("</think>", 1)[1] if "</think>" in text else text
    r1, _ = quiet(mr.compute_score, after, gt)
    cut = rec.get("finish_reason") != "stop"
    r2 = 0.0 if cut else r0
    boxes = boxed_all(text)
    r3 = match(boxes[0], gt) if boxes else 0.0
    r4 = max((match(b, gt) for b in boxes), default=0.0)
    return {
        "R0": r0, "R1": r1, "R2": r2, "R3": r3, "R4": r4,
        "recorded": float(rec["score"]), "think": think_style(text),
        "tag": "<think>" in text or "</think>" in text, "cut": cut,
        "nobox": "\\boxed" not in text, "multi": len({norm(b) for b in boxes}) >= 2,
        "fbox_only": "\\boxed" not in text and "\\fbox" in text, "noisy": noisy,
    }


def summarize(rows):
    n = len(rows)
    out = {"n": n}
    for r in RULES:
        out[r] = 100.0 * sum(x[r] for x in rows) / n if n else float("nan")
    for k in ("nobox", "multi", "tag", "cut", "fbox_only", "noisy"):
        out[k] = sum(x[k] for x in rows)
    out["cut_credited"] = sum(1 for x in rows if x["cut"] and x["R0"] == 1.0)
    return out


def line(label, s):
    return ("%-8s n %5d | R0 %6.2f R1 %6.2f R2 %6.2f R3 %6.2f R4 %6.2f | no box %4d, 2+ boxes %4d, "
            "think tag %4d, cut %4d (credited %3d), fbox only %d" % (
                label, s["n"], s["R0"], s["R1"], s["R2"], s["R3"], s["R4"], s["nobox"], s["multi"],
                s["tag"], s["cut"], s["cut_credited"], s["fbox_only"]))


def main(argv):
    runs = []
    for arg in argv:
        label, _, path = arg.partition("=")
        if not path or label[:1] not in "ABC":
            sys.exit("usage: read_grader.py LABEL=predictions.jsonl ... (labels start with A, B or C)")
        runs.append((label, path))

    mismatched = 0
    per_run = {}
    for label, path in runs:
        with open(path) as f:
            recs = [json.loads(l) for l in f if l.strip()]
        rows = [grade(r) for r in recs]
        bad = sum(1 for x in rows if x["R0"] != x["recorded"])
        mismatched += bad
        per_run[label] = rows
        print("%s: %d answers from %s; R0 differs from the recorded score on %d" % (label, len(rows), path, bad))
    if mismatched:
        print("\nIDENTITY CHECK FAILED: R0 does not reproduce the recorded scores. Nothing else is read (README).")
        return 1
    print("IDENTITY CHECK PASSED: R0 reproduces every recorded score.\n")

    print("Per run, all answers (accuracy in %):")
    for label, rows in per_run.items():
        print(line(label, summarize(rows)))
    print("\nPer run, thinking-style answers only:")
    for label, rows in per_run.items():
        t = [x for x in rows if x["think"]]
        print(line(label, summarize(t)) if t else "%-8s none" % label)

    groups = defaultdict(list)
    for label, rows in per_run.items():
        cap = "8k" if "_8k" in label else "4k"
        groups[(label[0], cap)].append(summarize(rows))
    means = {}
    print("\nArm means of run accuracy (%), and the change from R0:")
    for key in sorted(groups):
        ss = groups[key]
        m = {r: sum(s[r] for s in ss) / len(ss) for r in RULES}
        means[key] = m
        print("%s %s (%d runs): " % (key[0], key[1], len(ss)) + ", ".join(
            "%s %.2f (%+.2f)" % (r, m[r], m[r] - m["R0"]) for r in RULES))

    print("\nWhat matters (README): under R1 or R2, an arm mean or a difference of arm means moving >= %.1f pp." % MATTERS_PP)
    flagged = []
    for key, m in means.items():
        for r in ("R1", "R2"):
            if abs(m[r] - m["R0"]) >= MATTERS_PP:
                flagged.append("arm %s %s moves %+.2f pp under %s" % (key[0], key[1], m[r] - m["R0"], r))
    for cap in ("4k", "8k"):
        for a, b in (("B", "A"), ("B", "C"), ("C", "A")):
            if (a, cap) in means and (b, cap) in means:
                ma, mb = means[(a, cap)], means[(b, cap)]
                d0 = ma["R0"] - mb["R0"]
                for r in RULES:
                    d = ma[r] - mb[r]
                    note = ""
                    if r in ("R1", "R2") and abs(d - d0) >= MATTERS_PP:
                        note = "  <- MATTERS"
                        flagged.append("%s - %s at %s moves %+.2f pp under %s" % (a, b, cap, d - d0, r))
                    print("%s - %s at %s under %s: %+.2f pp (R0 %+.2f, change %+.2f)%s" % (a, b, cap, r, d, d0, d - d0, note))
            elif (a, cap) in means or (b, cap) in means:
                print("%s - %s at %s: not read (one arm's files are not in)" % (a, b, cap))
    print("\nFLAGGED: " + ("; ".join(flagged) if flagged else "nothing moves by 1.0 pp or more under R1 or R2"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
