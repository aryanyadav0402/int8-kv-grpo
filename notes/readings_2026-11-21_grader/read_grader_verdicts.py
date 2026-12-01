#!/usr/bin/env python3
"""Grader check, added after stage 2 was read (post hoc): the paper's own E sentences under R0, R1 and R2.

Stage 2 moved no arm mean by 1.0 pp (README's rule), but B's spread across runs grew under R1 and R2,
and the paper also says that E's 4k interval "excludes a loss as large as T". This script recomputes,
exactly as D19 and notes/readings_2026-10-13_c1b/read_run.py do (4,999 problems without row 4656,
pooled spread, 4 df, t = 2.776, T = 1.77 pp), B - A on E at each cap with its verdict, and an earlier
Welch interval for "B gains more from the 8k cap".
Under R0 it must reproduce the paper's numbers first.

    python3 -I read_grader_verdicts.py A1=... A2=... A3=... B1=... B2=... B3=... A1_8k=... ... B3_8k=...

Standard library only (Python 3.9).
"""
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_grader import grade  # noqa: E402

LEFT_OUT = 4656  # the one training problem inside the MATH test file (TK-40's overlap check)
T_CRIT_4DF = 2.776
T_E = 0.0177
RULES = ("R0", "R1", "R2")


def tq(df, q=0.975):
    """Student t quantile by bisection on the regularized incomplete beta."""
    def betacf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1 - qab * x / qap
        d = 1 / d if abs(d) > 1e-300 else 1e300
        h = d
        for m in range(1, 501):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d
            d = 1 / d if abs(d) > 1e-300 else 1e300
            c = 1 + aa / c if abs(c) > 1e-300 else 1e300
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d
            d = 1 / d if abs(d) > 1e-300 else 1e300
            c = 1 + aa / c if abs(c) > 1e-300 else 1e300
            de = d * c
            h *= de
            if abs(de - 1) < 3e-14:
                break
        return h

    def betai(a, b, x):
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
        return bt * betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * betacf(b, a, 1 - x) / b

    def tcdf(t):
        p = 0.5 * betai(df / 2, 0.5, df / (df + t * t))
        return 1 - p if t > 0 else p

    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tcdf(mid) < q else (lo, mid)
    return (lo + hi) / 2


def accuracies(path):
    with open(path) as f:
        rows = [(int(r["index"]), grade(r)) for r in (json.loads(l) for l in f if l.strip())]
    kept = [g for i, g in rows if i != LEFT_OUT]
    assert len(kept) == 4999, (path, len(kept))
    return {r: sum(g[r] for g in kept) / len(kept) for r in RULES}


def d19(a, b):
    delta = statistics.mean(b) - statistics.mean(a)
    sp = math.sqrt((2 * statistics.variance(a) + 2 * statistics.variance(b)) / 4)
    half = T_CRIT_4DF * sp * math.sqrt(2 / 3)
    lo, hi = delta - half, delta + half
    if max(b) < min(a) and delta <= -T_E:
        v = "HURTS"
    elif min(b) > max(a) and delta >= T_E:
        v = "HELPS"
    else:
        v = "NO DIFFERENCE SHOWN" + ("; no loss as large as T" if lo > -T_E else "; a loss as large as T is NOT excluded")
    return delta, lo, hi, v


def welch(a, b):
    d = statistics.mean(b) - statistics.mean(a)
    va, vb = statistics.stdev(a) ** 2 / len(a), statistics.stdev(b) ** 2 / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = tq(df)
    return d, df, d - t * se, d + t * se


def main(argv):
    acc = {}
    for arg in argv:
        label, _, path = arg.partition("=")
        acc[label] = accuracies(path)
    pp = lambda x: 100 * x
    for r in RULES:
        print("=== %s" % r)
        for cap, suf in (("4k", ""), ("8k", "_8k")):
            a = [acc["A%d%s" % (i, suf)][r] for i in (1, 2, 3)]
            b = [acc["B%d%s" % (i, suf)][r] for i in (1, 2, 3)]
            delta, lo, hi, v = d19(a, b)
            print("E %s: A %s, B %s; B - A %+.2f pp (95%% %+.2f to %+.2f, pooled, 4 df); D19: %s" % (
                cap, [round(pp(x), 2) for x in a], [round(pp(x), 2) for x in b], pp(delta), pp(lo), pp(hi), v))
        ga = [pp(acc["A%d_8k" % i][r] - acc["A%d" % i][r]) for i in (1, 2, 3)]
        gb = [pp(acc["B%d_8k" % i][r] - acc["B%d" % i][r]) for i in (1, 2, 3)]
        d, df, lo, hi = welch(ga, gb)
        print("E gain from the 8k cap: A %s, B %s; B - A %+.2f pp (Welch, %.2f df, 95%% %+.2f to %+.2f)" % (
            [round(x, 2) for x in ga], [round(x, 2) for x in gb], d, df, lo, hi))
    print("\nThe paper (R0): E at 4k B - A -0.81 pp (-1.43 to -0.20), no difference shown, and the interval excludes a loss "
          "as large as T; an earlier Welch interval for the E gain: -0.17 to +4.83.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
