#!/usr/bin/env python3
"""When did the thinking style appear in training? (our check for TK-45, 13 Oct 2026)

Reads the per-step rollout files a training run wrote (`<step>.jsonl`, one row per sampled
answer with `step`, `input`, `output` and `score`) from local copies, and prints, per run:
how many answers are in Qwen3's thinking style at each step, how they scored against the
other answers of the same prompt and step, and how the usual openings changed.

What is read from it was fixed in TK-45 before the copies existed. Standard library only
(Python 3.9). Nothing here is run by any job.

    python3 -I read_rollouts.py --runs B1=DIR A1=DIR A2=DIR REH=DIR [--steps 44]

DIR is a run's rollout folder (the one that holds 1.jsonl, 2.jsonl, ...). A run with fewer
step files than --steps is read as far as it goes.
"""
import argparse
import collections
import hashlib
import json
import os
import re

RX_LETME = re.compile(r"(?i)\blet me\b|\blet's\b")
RX_VERIFY = re.compile(r"(?i)\b(verify|verif\w*|check|double-check|confirm)")
RX_WAIT = re.compile(r"(?i)\bwait\b")
WINDOWS = ((1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30), (31, 35), (36, 40), (41, 44))


def think_style(text):
    """Opens with "Okay", or carries a think tag (the same test as read_b1_extra.py)."""
    return text.lstrip().startswith("Okay") or "<think>" in text or "</think>" in text


def opener(text):
    return " ".join(text.lstrip().split()[:2])


def load_run(folder, max_steps):
    steps = {}
    for step in range(1, max_steps + 1):
        path = os.path.join(folder, "%d.jsonl" % step)
        if not os.path.exists(path):
            break
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["step"] != step:
                    raise SystemExit("%s: row with step %s" % (path, r["step"]))
                out = r["output"]
                rows.append({
                    "group": hashlib.sha256(r["input"].encode("utf-8")).hexdigest()[:16],
                    "score": float(r["score"]),
                    "think": think_style(out),
                    "okay": out.lstrip().startswith("Okay"),
                    "close": "</think>" in out,
                    "open": "<think>" in out,
                    "opener": opener(out),
                    "chars": len(out),
                    "letme": len(RX_LETME.findall(out)),
                    "verify": len(RX_VERIFY.findall(out)),
                    "wait": len(RX_WAIT.findall(out)),
                    "head": out.lstrip()[:90].replace("\n", " "),
                })
        steps[step] = rows
    return steps


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def part_per_step(name, steps):
    print("=== %s: thinking-style answers per step (%d steps read, %d answers)"
          % (name, len(steps), sum(len(v) for v in steps.values())))
    print("step  rows  think  okay  </think>  <think>  'We are'   score think / other    chars think / other")
    for step in sorted(steps):
        rows = steps[step]
        t = [r for r in rows if r["think"]]
        o = [r for r in rows if not r["think"]]
        print("%4d  %4d  %5d  %4d  %8d  %7d  %7.1f%%   %s / %.3f   %s / %.0f"
              % (step, len(rows), len(t), sum(r["okay"] for r in rows), sum(r["close"] for r in rows),
                 sum(r["open"] for r in rows), 100 * mean(r["opener"] == "We are" for r in rows),
                 ("%.3f" % mean(r["score"] for r in t)) if t else "    -", mean(r["score"] for r in o),
                 ("%.0f" % mean(r["chars"] for r in t)) if t else "    -", mean(r["chars"] for r in o)))
    first = [(s, r) for s in sorted(steps) for r in steps[s] if r["think"]]
    print("first thinking-style answers of %s: %s" % (name, "none" if not first else ""))
    for s, r in first[:6]:
        print("   step %d, score %g, %d chars: %s" % (s, r["score"], r["chars"], r["head"]))
    print()


def part_windows(name, steps):
    print("=== %s: by window of steps" % name)
    print("steps    think share   prompts with any   score think / other, same prompt and step (groups with both)   top openings")
    for a, b in WINDOWS:
        rows = [r for s in range(a, b + 1) for r in steps.get(s, [])]
        if not rows:
            continue
        groups = collections.defaultdict(list)
        for s in range(a, b + 1):
            for r in steps.get(s, []):
                groups[(s, r["group"])].append(r)
        with_any = sum(1 for g in groups.values() if any(r["think"] for r in g))
        both = [g for g in groups.values() if any(r["think"] for r in g) and any(not r["think"] for r in g)]
        diffs = [mean(r["score"] for r in g if r["think"]) - mean(r["score"] for r in g if not r["think"]) for g in both]
        top = collections.Counter(r["opener"] for r in rows).most_common(3)
        print("%2d-%2d   %9.2f%%   %7d of %4d   %s   %s"
              % (a, b, 100 * mean(r["think"] for r in rows), with_any, len(groups),
                 ("%.3f / %.3f, difference %+.3f over %d groups"
                  % (mean(mean(r["score"] for r in g if r["think"]) for g in both),
                     mean(mean(r["score"] for r in g if not r["think"]) for g in both),
                     mean(diffs), len(both))) if both else "no group has both",
                 "; ".join("%r %.0f%%" % (k, 100 * v / len(rows)) for k, v in top)))
    print()


def part_phrases(runs):
    """How the wording drifted inside the usual style: mean count per answer, by window."""
    print("=== wording by window of steps: mean count per answer (%s)" % " / ".join(runs))
    print("steps    'let me' or 'let's'       verify, check, confirm       'wait'                 characters")
    for a, b in WINDOWS:
        cells = []
        for key in ("letme", "verify", "wait", "chars"):
            vals = []
            for steps in runs.values():
                rows = [r for s in range(a, b + 1) for r in steps.get(s, [])]
                vals.append(mean(r[key] for r in rows) if rows else float("nan"))
            cells.append(" / ".join(("%.0f" if key == "chars" else "%.2f") % v for v in vals))
        print("%2d-%2d   %-25s %-28s %-22s %s" % (a, b, cells[0], cells[1], cells[2], cells[3]))
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=44)
    a = ap.parse_args()
    runs = {}
    for item in a.runs:
        name, _, folder = item.partition("=")
        if not folder:
            raise SystemExit("expected NAME=DIR, got %r" % item)
        runs[name] = load_run(folder, a.steps)
    print("=== summary: thinking-style answers (opens with 'Okay', or carries a think tag)")
    for name, steps in runs.items():
        total = sum(len(v) for v in steps.values())
        think = sum(r["think"] for v in steps.values() for r in v)
        first = next((s for s in sorted(steps) if any(r["think"] for r in steps[s])), None)
        s1 = steps.get(1, [])
        print("%s: %d steps, %d answers, %d thinking-style (%.3f%%); first at step %s; at step 1: %d of %d; "
              "in steps 1-5: %d of %d"
              % (name, len(steps), total, think, 100 * think / max(1, total), first,
                 sum(r["think"] for r in s1), len(s1),
                 sum(r["think"] for s in range(1, 6) for r in steps.get(s, [])),
                 sum(len(steps.get(s, [])) for s in range(1, 6))))
    print()
    part_phrases(runs)
    for name, steps in runs.items():
        part_per_step(name, steps)
        part_windows(name, steps)


if __name__ == "__main__":
    main()
