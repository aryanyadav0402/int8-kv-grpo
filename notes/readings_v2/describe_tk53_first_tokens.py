#!/usr/bin/env python3
"""Describe the 8-bit final models' first answer tokens in TK-53's data (post hoc, 27 Oct 2026; added after
a review of the paper, so that the paper does not quote only the thinking-style openers).

From the job's strings table, pooled over B1 to B3: for each first-token string, its count, mean TIS weight w,
mean shortfall (the mean of max(0, 1 - w)) and share of the first tokens' total shortfall.
Mean w is 1 - down/n + up/n, as down and up are the sums of max(0, 1 - w) and max(0, w - 1).
The table drops rare strings, so the shares are of the kept first tokens' total.
Usage: python3 -I notes/readings_v2/describe_tk53_first_tokens.py <token_weights.json>
"""
import json
import sys
from collections import defaultdict


def main():
    probes = json.load(open(sys.argv[1]))["probes"]
    n = defaultdict(int)
    down = defaultdict(float)
    up = defaultdict(float)
    for p in ("B1", "B2", "B3"):
        for s, v in probes[p]["strings"].items():
            if s.startswith("0|"):
                n[s] += v[0]
                down[s] += v[5]
                up[s] += v[6]
    total_n = sum(n.values())
    total_down = sum(down.values())
    print("8-bit final models, first tokens kept in the strings table: %d, total shortfall %.1f" % (total_n, total_down))
    for s in sorted(down, key=lambda k: -down[k])[:8]:
        print("  %-16r n %5d  mean w %.4f  mean shortfall %.4f  share of total shortfall %5.1f%%"
              % (s, n[s], 1 - down[s] / n[s] + up[s] / n[s], down[s] / n[s], 100 * down[s] / total_down))


if __name__ == "__main__":
    main()
