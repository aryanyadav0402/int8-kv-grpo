#!/usr/bin/env python3
"""An independent recomputation of the parts of D24's same-path reading that verify_d24_reading.py did not check: the 16
bootstrap intervals, the 32 position-bucket ratios and the 16 equal-prompt ratios. Written on 26 Nov 2026,
after the reading, on the advice of a review. It imports nothing from the reading scripts. It follows the
procedure that read_d24_same_path.py states:
  - per prompt, the totals [n, sum |l|, sum l^2] of a text set, summed over the position buckets asked for;
  - B1 to B3 pooled over A1 to A3 pooled: (sum l^2 / 2n on B) / (sum l^2 / 2n on A) for k2, and the same with
    sum |l| / n for the mean |l|;
  - prompts in sorted order of their ids (strings); 10,000 draws of multiplicities, random.Random(20261027), each draw
    256 calls of randrange(256), the same draws for every scorer, cache and measure; numerator and denominator from the
    same draw;
  - the interval: the 2.5th and 97.5th percentiles, interpolated linearly at q * (draws - 1) of the sorted values;
  - the equal-prompt ratio: per set, the mean over prompts with tokens of each prompt's value; the mean of the three sets'
    values; B's over A's.
It reads the Mac's archived copies (~/Projects/mismatch-lab-results/tk57/d24-desc/, hashes equal to the cluster's, list
in tk57/d24-desc.sha256), recomputes every value and compares it with read_d24_same_path_output.txt at the four decimals
printed there. Usage (standard library only): python3 -I notes/readings_v2/verify_d24_rest.py
"""
import json
import operator
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser("~/Projects/mismatch-lab-results/tk57/d24-desc/results")
RUNS = [("untrained", "tk57-desc-untrained-3743877"), ("C1", "tk57-desc-tk51-C1-3743878"),
        ("C2", "tk57-desc-tk51-C2-3743901"), ("C3", "tk57-desc-tk51-C3-3743902")]
CACHES = ["int8", "bf16"]
A_SETS, B_SETS = ["A1", "A2", "A3"], ["B1", "B2", "B3"]
BUCKETS = ["0", "1", "2", "3"]
COL = {"k2": (2, 2.0), "mabs": (1, 1.0)}  # index into [n, sum |l|, sum l^2], and the divisor per token
SEED, NRES = 20261027, 10000


def per_prompt(run, cache, texts):
    with open(os.path.join(BASE, run, cache, texts, "per_prompt.json")) as f:
        d = json.load(f)
    assert d["texts"] == texts and d["cache"] == cache and d["mode"] == "prefill", (run, cache, texts)
    return d["per_prompt"]


def totals(pp, pids, buckets):
    out = [[0.0] * len(pids) for _ in range(3)]
    for i, p in enumerate(pids):
        for b in buckets:
            r = pp[p][b]
            out[0][i] += r[0]
            out[1][i] += r[2]
            out[2][i] += r[3]
    return out


def add(cols):
    return [[sum(c[j][i] for c in cols) for i in range(len(cols[0][0]))] for j in range(3)]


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


def equal_prompt(c, stat):
    j, div = COL[stat]
    vals = [c[j][k] / (div * c[0][k]) for k in range(len(c[0])) if c[0][k]]
    return sum(vals) / len(vals)


def printed(text):
    """The reading's printed intervals, bucket ratios and equal-prompt ratios."""
    iv, bk, ep = {}, {}, {}
    for sec in re.split(r"^=== ", text, flags=re.M):
        m = re.match(r"T = (k2|mean \|l\|)\(s on B1 to B3 pooled\) / (?:k2|mean \|l\|)\(s on A1 to A3 pooled\), (int8|bf16)", sec)
        if m:
            stat = "k2" if m.group(1) == "k2" else "mabs"
            for mm in re.finditer(r"(untrained|C1|C2|C3)\s+T (\d\.\d{4}) \((\d\.\d{4}) to (\d\.\d{4})\)", sec):
                iv[(stat, m.group(2), mm.group(1))] = mm.groups()[1:]
    for stat, head in (("k2", "T by position bucket, k2, int8:"), ("mabs", "T by position bucket, mean |l|, int8:")):
        block = text.split(head, 1)[1].split("equal-prompt", 1)[0]
        for bi, mm in enumerate(re.finditer(r"\[[\d,]+\)\s+untrained (\S+); C1 (\S+); C2 (\S+); C3 (\S+)", block)):
            for label, v in zip(["untrained", "C1", "C2", "C3"], mm.groups()):
                bk[(stat, BUCKETS[bi], label)] = v
    for mm in re.finditer(r"equal-prompt T \(mean over the three sets of each set's equal-prompt (k2|mean \|l\|)\), (int8|bf16): "
                          r"untrained (\S+); C1 (\S+); C2 (\S+); C3 (\S+)", text):
        stat = "k2" if mm.group(1) == "k2" else "mabs"
        for label, v in zip(["untrained", "C1", "C2", "C3"], mm.groups()[2:]):
            ep[(stat, mm.group(2), label)] = v
    assert len(iv) == 16 and len(bk) == 32 and len(ep) == 16, (len(iv), len(bk), len(ep))
    return iv, bk, ep


def main():
    iv, bk, ep = printed(open(os.path.join(HERE, "read_d24_same_path_output.txt")).read())
    files = {(label, cache, t): per_prompt(run, cache, t) for label, run in RUNS for cache in CACHES for t in A_SETS + B_SETS}
    pids = sorted(files[("untrained", "int8", "A1")])
    assert len(pids) == 256 and all(sorted(pp) == pids for pp in files.values())
    rng = random.Random(SEED)
    draws = []
    for _ in range(NRES):
        m = [0] * len(pids)
        for _ in range(len(pids)):
            m[rng.randrange(len(pids))] += 1
        draws.append(m)
    agree = total = 0
    lines = []

    def check(kind, key, got, want):
        nonlocal agree, total
        total += 1
        ok = "%.4f" % got == want
        agree += ok
        lines.append("  %-14s %-24s recomputed %.6f, printed %s%s" % (kind, " ".join(key), got, want, "" if ok else "  DIFFERS"))

    for label, _ in RUNS:
        for cache in CACHES:
            a = add([totals(files[(label, cache, t)], pids, BUCKETS) for t in A_SETS])
            b = add([totals(files[(label, cache, t)], pids, BUCKETS) for t in B_SETS])
            for stat in ("k2", "mabs"):
                boot = [value(b, stat, m) / value(a, stat, m) for m in draws]
                point, lo, hi = value(b, stat) / value(a, stat), quantile(boot, 0.025), quantile(boot, 0.975)
                want = iv[(stat, cache, label)]
                check("point", (stat, cache, label), point, want[0])
                check("lower limit", (stat, cache, label), lo, want[1])
                check("upper limit", (stat, cache, label), hi, want[2])
    for label, _ in RUNS:
        for stat in ("k2", "mabs"):
            for bucket in BUCKETS:
                a = add([totals(files[(label, "int8", t)], pids, [bucket]) for t in A_SETS])
                b = add([totals(files[(label, "int8", t)], pids, [bucket]) for t in B_SETS])
                check("bucket", (stat, "int8", label, bucket), value(b, stat) / value(a, stat), bk[(stat, bucket, label)])
            for cache in CACHES:
                ea = sum(equal_prompt(totals(files[(label, cache, t)], pids, BUCKETS), stat) for t in A_SETS) / 3
                eb = sum(equal_prompt(totals(files[(label, cache, t)], pids, BUCKETS), stat) for t in B_SETS) / 3
                check("equal-prompt", (stat, cache, label), eb / ea, ep[(stat, cache, label)])
    print("D24's reading against an independent recomputation from the archived per_prompt.json files")
    for line in lines:
        print(line)
    print("%d of %d values agree at the four decimals printed (16 points, 32 interval limits, 32 bucket ratios, "
          "16 equal-prompt ratios)" % (agree, total))
    return 0 if agree == total else 1


if __name__ == "__main__":
    sys.exit(main())
