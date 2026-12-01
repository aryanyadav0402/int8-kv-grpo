#!/usr/bin/env python3
"""Post hoc: D24's ratio for the replication's own twelve step-44 models. Written on 26 Nov 2026, after D24's
reading, to see what the replication's models give, since they scored the same six text sets.
A description, chosen after the data; no rule.

D24's scorers (the untrained model and the first study's C1 to C3) include no BF16-trained and no uncorrected 8-bit
model. The replication's models scored the same texts on the same path (TK-57's main prefill path), so for each of them
the same ratio is computed, as read_d24_same_path.py defines it and verify_d24_rest.py recomputes it: k2 on B1 to B3's
texts pooled over k2 on A1 to A3's texts pooled, and the same with the mean |l|, under int8 and BF16, with 95%
percentile intervals from the same 10,000 draws of the 256 prompts (seed 20261027). The intervals hold each model
fixed and resample prompts only.

It reads the Mac's archived scoring folders (~/Projects/mismatch-lab-results/v3/<run>/results/tk57-v3-*-step44-*/),
checks each per_prompt.json against the SHA-256 that the folder's corpus.json lists, and prints each model, then the
range of each arm. As further point values under int8: the ratio by position bucket (k2) and the equal-prompt ratio
(per set, the mean over prompts of each prompt's value; the mean of the three sets; B's over A's). Usage (standard library only): python3 -I notes/readings_v2/v3_text_ratios.py
"""
import glob
import hashlib
import json
import operator
import os
import random
import sys

V3 = os.path.expanduser("~/Projects/mismatch-lab-results/v3")
RUNS = [("run01-S2C1-s11", "C", 1), ("run02-S2C0-s11", "B", 1), ("run03-S0C0-s11", "A", 1), ("run04-S0T0-s11", "AT", 1),
        ("run05-S2C1-s12", "C", 2), ("run06-S0C0-s12", "A", 2), ("run07-S2C0-s12", "B", 2), ("run08-S0T0-s12", "AT", 2),
        ("run09-S0T0-s13", "AT", 3), ("run10-S2C0-s13", "B", 3), ("run11-S0C0-s13", "A", 3), ("run12-S2C1-s13", "C", 3)]
ARMS = ["A", "AT", "B", "C"]
CACHES = ["int8", "bf16"]
A_SETS, B_SETS = ["A1", "A2", "A3"], ["B1", "B2", "B3"]
COL = {"k2": (2, 2.0), "mabs": (1, 1.0)}  # index into [n, sum |l|, sum l^2], divisor per token
SEED, NRES = 20261027, 10000


def folder(run):
    found = glob.glob(os.path.join(V3, run, "results", "tk57-v3-*-step44-*"))
    assert len(found) == 1, (run, found)
    return found[0]


def load(path, cache, texts, listed):
    rel = "%s/%s/per_prompt.json" % (cache, texts)
    with open(os.path.join(path, rel), "rb") as f:
        raw = f.read()
    assert hashlib.sha256(raw).hexdigest() == listed[rel], ("SHA-256 differs from corpus.json", path, rel)
    d = json.loads(raw)
    assert d["texts"] == texts and d["cache"] == cache and d["mode"] == "prefill", (path, rel)
    return d["per_prompt"]


def totals(sets, pids, buckets=("0", "1", "2", "3")):
    out = [[0.0] * len(pids) for _ in range(3)]
    for pp in sets:
        for i, p in enumerate(pids):
            for bk in buckets:
                r = pp[p][bk]
                out[0][i] += r[0]
                out[1][i] += r[2]
                out[2][i] += r[3]
    return out


def equal_prompt(pp, pids, stat):
    j, div = COL[stat]
    c = totals([pp], pids)
    vals = [c[j][k] / (div * c[0][k]) for k in range(len(pids)) if c[0][k]]
    return sum(vals) / len(vals)


def dot(m, xs):
    return sum(map(operator.mul, m, xs))


def value(c, stat, m=None):
    j, div = COL[stat]
    if m is None:
        return sum(c[j]) / (div * sum(c[0]))
    return dot(m, c[j]) / (div * dot(m, c[0]))


def quantile(xs, q):
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def main():
    rng = random.Random(SEED)
    draws = None
    res = {}
    print("Post hoc: k2 (and the mean |l|) on B1 to B3's texts pooled over A1 to A3's, per replication model at step 44;")
    print("95% percentile intervals from 10,000 draws of the 256 prompts, seed 20261027 (a description)")
    for run, arm, block in RUNS:
        path = folder(run)
        with open(os.path.join(path, "corpus.json")) as f:
            listed = json.load(f)["files"]
        cells = []
        for cache in CACHES:
            a_files = [load(path, cache, t, listed) for t in A_SETS]
            b_files = [load(path, cache, t, listed) for t in B_SETS]
            pids = sorted(a_files[0])
            assert len(pids) == 256 and all(sorted(pp) == pids for pp in a_files + b_files)
            if draws is None:
                draws = []
                for _ in range(NRES):
                    m = [0] * len(pids)
                    for _ in range(len(pids)):
                        m[rng.randrange(len(pids))] += 1
                    draws.append(m)
            a, b = totals(a_files, pids), totals(b_files, pids)
            for stat in ("k2", "mabs"):
                boot = [value(b, stat, m) / value(a, stat, m) for m in draws]
                r = (value(b, stat) / value(a, stat), quantile(boot, 0.025), quantile(boot, 0.975))
                res[(arm, block, cache, stat)] = r
                cells.append("%s %s %.4f (%.4f to %.4f)" % ("k2" if stat == "k2" else "mean|l|", cache, r[0], r[1], r[2]))
            if cache == "int8":
                for bk in ("0", "1", "2", "3"):
                    ab, bb = totals(a_files, pids, (bk,)), totals(b_files, pids, (bk,))
                    res[(arm, block, "bucket", bk)] = value(bb, "k2") / value(ab, "k2")
                for stat in ("k2", "mabs"):
                    ea = sum(equal_prompt(pp, pids, stat) for pp in a_files) / 3
                    eb = sum(equal_prompt(pp, pids, stat) for pp in b_files) / 3
                    res[(arm, block, "equal", stat)] = eb / ea
        print("  %-2s-b%d  %s  [%s]" % (arm, block, " | ".join(cells), os.path.basename(path)))
        print("         int8, point values: k2 by bucket [0,64) %.4f, [64,256) %.4f, [256,1024) %.4f, [1024,4096) %.4f; "
              "equal-prompt k2 %.4f, mean|l| %.4f" % tuple([res[(arm, block, "bucket", bk)] for bk in "0123"] +
                                                       [res[(arm, block, "equal", s)] for s in ("k2", "mabs")]))
    print("ranges by arm over the three blocks: point values (lowest lower limit to highest upper limit)")
    for arm in ARMS:
        cells = []
        for cache in CACHES:
            for stat in ("k2", "mabs"):
                v = [res[(arm, b, cache, stat)] for b in (1, 2, 3)]
                cells.append("%s %s %.4f to %.4f (%.4f to %.4f)" % (
                    "k2" if stat == "k2" else "mean|l|", cache, min(x[0] for x in v), max(x[0] for x in v),
                    min(x[1] for x in v), max(x[2] for x in v)))
        print("  %-2s  %s" % (arm, " | ".join(cells)))
    for label, arms in (("the three 8-bit models (B)", ("B",)), ("the nine others (A, AT, C)", ("A", "AT", "C"))):
        cells = []
        for cache in CACHES:
            for stat in ("k2", "mabs"):
                v = [res[(arm, b, cache, stat)] for arm in arms for b in (1, 2, 3)]
                cells.append("%s %s %.4f to %.4f (limits %.4f to %.4f)" % (
                    "k2" if stat == "k2" else "mean|l|", cache, min(x[0] for x in v), max(x[0] for x in v),
                    min(x[1] for x in v), max(x[2] for x in v)))
        first = [res[(arm, b, "bucket", "0")] for arm in arms for b in (1, 2, 3)]
        later = [res[(arm, b, "bucket", bk)] for arm in arms for b in (1, 2, 3) for bk in "123"]
        eq = [res[(arm, b, "equal", s)] for arm in arms for b in (1, 2, 3) for s in ("k2",)]
        eqm = [res[(arm, b, "equal", s)] for arm in arms for b in (1, 2, 3) for s in ("mabs",)]
        print("  %s: %s" % (label, " | ".join(cells)))
        print("     int8 point values: k2 in [0,64) %.4f to %.4f, in the three later buckets %.4f to %.4f; equal-prompt k2 "
              "%.4f to %.4f, mean|l| %.4f to %.4f" % (min(first), max(first), min(later), max(later), min(eq), max(eq),
                                                      min(eqm), max(eqm)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
