#!/usr/bin/env python3
"""The mean |l| contrasts of the second study (D25, v3) that the frozen reading did not print, written on
26 Nov 2026 after the reading, for paper v1.2. D25 as amended on 28 Oct says: "The mean |l| contrast is reported
beside each k2 contrast." read_tk56.py printed it beside P1 (B - AT) and beside R5's C - B, but not beside R2's
AT - A, nor beside the reported B - A, C - AT and C - A, nor beside the cache-specific difference. This computes all of
them from the files, in the reading's way (the cache-specific one with the mean |l| under the BF16 cache too):
the mean |l| on the fixed corpus is the mean over the 7 sources of (sum |l|) / n within each source, from
<step-44 run>/<cache>/<source>/per_prompt.json (rows [n, sum K3, sum |l|, sum l^2] per position bucket); each contrast
is the log of it, paired by block, with the 95% interval mean +- t(0.975, 2 df) * sd / sqrt(3). B - AT and C - B are
recomputed as a check against the reading's own lines. Labelled in the paper as computed after the reading.
Usage (standard library only; on the cluster's head node): python3 -I mabs_contrasts_v3.py MANIFEST.json
"""
import json
import math
import os
import sys

SOURCES = ["untrained_int8", "A1", "A2", "A3", "B1", "B2", "B3"]
T2 = 4.302652729911275


def mabs(run, cache="int8"):
    vals = []
    for s in SOURCES:
        with open(os.path.join(run, cache, s, "per_prompt.json")) as f:
            d = json.load(f)
        assert d["texts"] == s and d["cache"] == cache
        n = sa = 0.0
        for row in d["per_prompt"].values():
            for r in row.values():
                n += r[0]
                sa += r[2]
        vals.append(sa / n)
    return sum(vals) / len(vals)


def main():
    with open(sys.argv[1]) as f:
        man = json.load(f)
    v, vb = {}, {}
    for key, e in man["models"].items():
        v[(e["arm"], e["block"])] = math.log(mabs(e["fixed_text"]["44"]))
        vb[(e["arm"], e["block"])] = math.log(mabs(e["fixed_text"]["44"], "bf16"))
    cs = {k: v[k] - vb[k] for k in v}  # log mean|l| int8 minus BF16, for the cache-specific difference
    rows = [("B", "AT", "P1's robustness, in the reading", v), ("C", "B", "R5's robustness, in the reading", v),
            ("AT", "A", "R2, not printed by the reading", v), ("B", "A", "beside P1's B - A, not printed by the reading", v),
            ("C", "AT", "not printed by the reading", v), ("C", "A", "not printed by the reading", v),
            ("B", "AT", "cache-specific (int8 minus BF16), not printed by the reading", cs)]
    for x, y, note, table in rows:
        ds = [table[(x, b)] - table[(y, b)] for b in (1, 2, 3)]
        m = sum(ds) / 3
        sd = math.sqrt(sum((d - m) ** 2 for d in ds) / 2)
        h = T2 * sd / math.sqrt(3)
        print("%-2s - %-2s log mean|l| %s: per block %s; mean %+.4f (95%%, 2 df: %+.4f to %+.4f); rounded %s & %+.2f (%+.2f to %+.2f)  [%s]" % (
            x, y, "int8" if table is v else "int8-bf16", ", ".join("%+.4f" % d for d in ds), m, m - h, m + h, " & ".join("%+.2f" % d for d in ds), m,
            m - h, m + h, note))
    return 0


if __name__ == "__main__":
    sys.exit(main())
