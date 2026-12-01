#!/usr/bin/env python3
"""Exact values for two kinds of number in paper v1.2's Section 4, written on 26 Nov 2026 after a review
found that paper_v3_numbers.py had computed them from the reading's printed, rounded values:
  1. E and P differences between arms, in pp, from the counts: E = (correct of the 4,999 scored test problems) / 4999
     (scores.tsv, problem 4656 left out, as read_tk56.py does), P = correct / 2048 (summary.json);
  2. how far the checks V2 (forced decoding, score set int8_decode) and V3 (another batching and order, int8_alt) move
     the k2 contrasts of P1 (B - AT) and R5 (C - B), from Y at full precision: Y = log of the mean over the 7 sources
     of (sum l^2) / (2 n), as read_tk56.py's fix_stat computes it; the move is |mean(V) - mean(int8)| / |mean(int8)|.
Descriptions and arithmetic only; nothing here is a statement of D25.
Usage (standard library only; on the cluster's head node): python3 -I ep_moves_v3.py MANIFEST.json
"""
import json
import math
import os
import sys

SOURCES = ["untrained_int8", "A1", "A2", "A3", "B1", "B2", "B3"]
LEFT_OUT = 4656


def counts(e):
    rows = []
    with open(os.path.join(e["e4k"], "scores.tsv")) as f:
        for n, line in enumerate(f):
            i, s, c, length, fin = line.rstrip("\n").split("\t")
            assert int(i) == n
            rows.append(int(float(s)))
    assert len(rows) == 5000
    kE = sum(rows[i] for i in range(5000) if i != LEFT_OUT)
    with open(os.path.join(e["p4k"], "summary.json")) as f:
        s = json.load(f)
    assert s["n_prompts"] == 256 and s["samples_per_prompt"] == 8 and s["scored_samples"] == 2048
    return kE, s["correct"]


def Y(run, cache):
    k2 = []
    for src in SOURCES:
        with open(os.path.join(run, cache, src, "per_prompt.json")) as f:
            d = json.load(f)
        assert d["texts"] == src
        n = sl2 = 0.0
        for row in d["per_prompt"].values():
            for r in row.values():
                n += r[0]
                sl2 += r[3]
        k2.append(sl2 / (2.0 * n))
    return math.log(sum(k2) / 7)


def main():
    with open(sys.argv[1]) as f:
        man = json.load(f)
    m = {(e["arm"], e["block"]): e for e in man["models"].values()}
    c = {k: counts(e) for k, e in m.items()}
    print("counts: E = correct of 4999, P = correct of 2048")
    for b in (1, 2, 3):
        print("  block %d: %s" % (b, "; ".join("%s E %d (%.4f) P %d (%.4f)" % (a, c[(a, b)][0], c[(a, b)][0] / 4999.0,
                                                                              c[(a, b)][1], c[(a, b)][1] / 2048.0)
                                                for a in ("A", "AT", "B", "C"))))
    print("differences in pp, from the counts")
    for x, y in (("B", "AT"), ("B", "A"), ("C", "B"), ("C", "AT"), ("C", "A")):
        dE = [100.0 * (c[(x, b)][0] - c[(y, b)][0]) / 4999.0 for b in (1, 2, 3)]
        dP = [100.0 * (c[(x, b)][1] - c[(y, b)][1]) / 2048.0 for b in (1, 2, 3)]
        print("  E %s - %s: %s; mean %+.2f | P %s - %s: %s; mean %+.2f" % (
            x, y, ", ".join("%+.2f" % d for d in dE), sum(dE) / 3, x, y, ", ".join("%+.2f" % d for d in dP), sum(dP) / 3))
    print("V2 and V3 moves of the made k2 contrasts, from Y at full precision")
    for x, y, label in (("B", "AT", "P1 B - AT"), ("C", "B", "R5 C - B")):
        base = None
        for cache, name in (("int8", "primary (int8)"), ("int8_decode", "V2 forced decode"),
                            ("int8_alt", "V3 other batching and order")):
            ds = [Y(m[(x, b)]["fixed_text"]["44"], cache) - Y(m[(y, b)]["fixed_text"]["44"], cache) for b in (1, 2, 3)]
            mean = sum(ds) / 3
            if base is None:
                base = mean
                print("  %-9s %-30s per block %s; mean %+.6f" % (label, name, ", ".join("%+.6f" % d for d in ds), mean))
            else:
                print("  %-9s %-30s per block %s; mean %+.6f; moved %.3f%% (rounded %.2f%%); sign flips %s" % (
                    label, name, ", ".join("%+.6f" % d for d in ds), mean, 100 * abs(mean - base) / abs(base),
                    100 * abs(mean - base) / abs(base), [b + 1 for b, d in enumerate(ds) if (d > 0) != (base > 0)] or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
