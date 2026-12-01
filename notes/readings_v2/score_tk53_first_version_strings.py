#!/usr/bin/env python3
"""Score D22's first-version strings guess on TK-53's data (post hoc, 27 Oct 2026; added after a review of the paper).

D22 as first written (04:12 GMT) ranked "the 30 token strings with the largest total down-weighting,
sum of max(0, 1 - w)", with strings keyed by the token's key (whitespace and surrounding .,:;!? stripped,
lower-cased; no first/later split), and guessed a thinking marker among them at 55% for arm B and 25% for
the untrained int8 probe. The amendment (04:41, before the data) moved the guess to raw strings ranked by
mean. This script applies the first version's ranking to the job's strings table.

The table keeps every marker string but not every rare string, so other keys' totals can only be
undercounted: a marker's true rank is never better than the one printed here.
Usage: python3 -I notes/readings_v2/score_tk53_first_version_strings.py <token_weights.json>
"""
import json
import sys
from collections import defaultdict

V1_MARKERS = {"wait", "hmm", "hmmm", "alternatively", "actually", "okay", "oops", "<think>", "</think>"}
GROUPS = (("untrained_int8", ["untrained_int8"]), ("arm B", ["B1", "B2", "B3"]))


def key_v1(text):
    return text.strip().strip(".,:;!?").strip().lower()


def main():
    probes = json.load(open(sys.argv[1]))["probes"]
    for name, members in GROUPS:
        total = defaultdict(float)
        for p in members:
            for s, v in probes[p]["strings"].items():
                total[key_v1(s.split("|", 1)[1])] += v[5]
        ranked = sorted(total.items(), key=lambda kv: -kv[1])
        rank = {k: i + 1 for i, (k, _) in enumerate(ranked)}
        hits = [k for k, _ in ranked[:30] if k in V1_MARKERS]
        best = min((rank[k], k) for k in V1_MARKERS if k in rank)
        print("%s: markers among the 30 keys with the largest total down-weighting: %s; "
              "the highest marker is '%s' at rank %d (30th total %.1f, its total %.1f)"
              % (name, ", ".join(hits) if hits else "none", best[1], best[0], ranked[29][1], total[best[1]]))
    print("first-version strings guess (arm B 55%, untrained int8 25%): scored no and no if both lines say none")


if __name__ == "__main__":
    main()
