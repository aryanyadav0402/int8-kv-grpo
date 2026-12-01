#!/usr/bin/env python3
"""Table 8 of paper v1.2 from the raw files, without double rounding: every step-44 model's k2 on the fixed corpus
under int8 and BF16 and its mean |l| under int8, computed from <run>/<cache>/<source>/per_prompt.json at full
precision and rounded once (k2 to three significant digits, the mean |l| to four decimals), as the table prints them.
Written on 26 Nov 2026 after a review found that two cells had been rounded from the reading's printed
values (B block 2's 1.6950e-01 and B block 3's 0.14565), which could round either way. Descriptions only.
Usage (standard library only; on the cluster's head node): python3 -I table8_precise_v3.py MANIFEST.json
"""
import json
import os
import sys

SOURCES = ["untrained_int8", "A1", "A2", "A3", "B1", "B2", "B3"]
ARMS = ["A", "AT", "B", "C"]


def fixed(run, cache):
    k2, mabs = [], []
    for s in SOURCES:
        with open(os.path.join(run, cache, s, "per_prompt.json")) as f:
            d = json.load(f)
        assert d["texts"] == s and d["cache"] == cache
        n = sa = sl2 = 0.0
        for row in d["per_prompt"].values():
            for r in row.values():
                n += r[0]
                sa += r[2]
                sl2 += r[3]
        k2.append(sl2 / (2.0 * n))
        mabs.append(sa / n)
    return sum(k2) / 7, sum(mabs) / 7


def e3(x):
    mant, ex = ("%.2e" % x).split("e")
    return "%se%d" % (mant, int(ex))


def main():
    with open(sys.argv[1]) as f:
        man = json.load(f)
    for key in sorted(man["models"], key=lambda k: (man["models"][k]["block"], ARMS.index(man["models"][k]["arm"]))):
        e = man["models"][key]
        k2i, mai = fixed(e["fixed_text"]["44"], "int8")
        k2b, _ = fixed(e["fixed_text"]["44"], "bf16")
        print("%-6s k2 int8 %.10e  k2 bf16 %.10e  mean|l| int8 %.10f  | as printed: %s & %d & %s & %s & %.4f" % (
            key, k2i, k2b, mai, e["arm"], e["block"], e3(k2i), e3(k2b), mai))
    return 0


if __name__ == "__main__":
    sys.exit(main())
