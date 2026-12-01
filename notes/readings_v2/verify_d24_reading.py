#!/usr/bin/env python3
"""An independent recomputation of the point values of D24's same-path reading (read_d24_same_path.py), written
on 25 Nov 2026 before that reading ran and run after it. It is not part of the reading and changes none of it: it
checks the frozen script's arithmetic against the files, written separately from it (it imports neither reading
script), from the definitions in that script's docstring.

For each scorer s in the manifest (untrained, C1, C2, C3) and each cache (int8, bf16), from
<run>/<cache>/<texts>/per_prompt.json, whose rows are [n, sum K3, sum |l|, sum l^2] per position bucket:
    k2(s, sets)   = (sum of l^2 over every token of the sets) / (2 * number of tokens)   "pooled": tokens weighted alike
    mabs(s, sets) = (sum of |l|) / (number of tokens)
    T_k2(s)   = k2(s, B1+B2+B3) / k2(s, A1+A2+A3);   T_mabs(s) = the same with mabs
It prints k2 and mean |l| per scorer, cache and text set, then T_k2 and T_mabs. No bootstrap: point values only.
Usage (standard library only): python3 -I verify_d24_reading.py MANIFEST.json
"""
import json
import os
import sys

A_SETS, B_SETS = ["A1", "A2", "A3"], ["B1", "B2", "B3"]


def sums(run, cache, texts):
    with open(os.path.join(run, cache, texts, "per_prompt.json")) as f:
        d = json.load(f)
    assert d["texts"] == texts and d["cache"] == cache, (run, cache, texts, d["texts"], d["cache"])
    n = s_abs = s_l2 = 0.0
    for row in d["per_prompt"].values():
        for r in row.values():
            n += r[0]
            s_abs += r[2]
            s_l2 += r[3]
    return n, s_abs, s_l2


def pooled(run, cache, sets):
    tot = [0.0, 0.0, 0.0]
    for t in sets:
        tot = [a + b for a, b in zip(tot, sums(run, cache, t))]
    n, s_abs, s_l2 = tot
    return s_l2 / (2.0 * n), s_abs / n


def main():
    with open(sys.argv[1]) as f:
        man = json.load(f)
    for scorer in ("untrained", "C1", "C2", "C3"):
        run = man[scorer]
        for cache in ("int8", "bf16"):
            per = []
            for t in A_SETS + B_SETS:
                n, s_abs, s_l2 = sums(run, cache, t)
                per.append("%s k2 %.4e |l| %.5f" % (t, s_l2 / (2 * n), s_abs / n))
            k2a, ma = pooled(run, cache, A_SETS)
            k2b, mb = pooled(run, cache, B_SETS)
            print("%-9s %-4s pooled A k2 %.4e |l| %.5f | pooled B k2 %.4e |l| %.5f | T_k2 %.4f T_mabs %.4f" % (
                scorer, cache, k2a, ma, k2b, mb, k2b / k2a, mb / ma))
            print("          per set: " + "; ".join(per))
    return 0


if __name__ == "__main__":
    sys.exit(main())
