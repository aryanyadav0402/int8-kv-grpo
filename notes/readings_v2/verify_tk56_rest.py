#!/usr/bin/env python3
"""The three rows of the paper's Table 5 that neither verify_tk56_reading.py nor mabs_contrasts_v3.py recomputed:
R2's AT - A in log F8, and the reported C - AT and C - A in alpha. Written on 26 Nov 2026 after the
reading, separately from read_tk56.py (it imports nothing from it), to check its printed lines against the files.
F8 is the probe's K3 (analysis/summary.json, configs[0], its primary stats), alpha is alpha.json's plain key; each
contrast is paired by block with the 95% interval mean +- t(0.975, 2 df) * sd / sqrt(3), F8 in natural log.
Usage (standard library only; on the cluster's head node): python3 -I verify_tk56_rest.py MANIFEST.json
"""
import json
import math
import os
import sys

T2 = 4.302652729911275


def f8(path):
    with open(os.path.join(path, "analysis", "summary.json")) as f:
        c = json.load(f)["configs"]
    assert len(c) == 1
    return c[0]["stats"][c[0]["primary"]]["k3"]


def paired(ds):
    m = sum(ds) / 3
    sd = math.sqrt(sum((d - m) ** 2 for d in ds) / 2)
    h = T2 * sd / math.sqrt(3)
    return m, m - h, m + h


def main():
    with open(sys.argv[1]) as f:
        man = json.load(f)
    with open(man["alpha_json"]) as f:
        alpha = json.load(f)["models"]
    v = {}
    for e in man["models"].values():
        v[(e["arm"], e["block"])] = {"logF8": math.log(f8(e["f8"])), "alpha": alpha[e["alpha_key"]]["alpha"]}
    for x, y, q, label in (("AT", "A", "logF8", "R2 AT - A, F8 (log)"), ("C", "AT", "alpha", "C - AT, alpha"),
                           ("C", "A", "alpha", "C - A, alpha")):
        ds = [v[(x, b)][q] - v[(y, b)][q] for b in (1, 2, 3)]
        m, lo, hi = paired(ds)
        print("%-20s per block %s; mean %+.4f (95%%, 2 df: %+.4f to %+.4f)" % (
            label, ", ".join("%+.4f" % d for d in ds), m, lo, hi))
    return 0


if __name__ == "__main__":
    sys.exit(main())
