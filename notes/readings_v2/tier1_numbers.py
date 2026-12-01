#!/usr/bin/env python3
"""Numbers for D23's tier-1 text fixes, recomputed from the jobs' own outputs (27 Oct 2026; post hoc arithmetic on
published results, added after a review of v1).

1. The empty block's share of the step-0 push at layer 14: (Q1 - Q2) / Q1 with the interval of Q1 - Q2, from TK-50's
   alpha.json (job 3678522), unrounded. The paper had "20% to 90%".
2. The step-0 push (Q1, the untrained model under the emulated int8 cache, paired against BF16) as a share of the B - A
   gap of the arm means, at every fourth layer and at layer 14, from TK-49's alpha_layers.json (job 3678514), and
   whether Q1 exceeds every A model's alpha at that layer. The paper had "about 2% of the gap" without the layer.
Usage: python3 -I notes/readings_v2/tier1_numbers.py
"""
import hashlib
import json
import os

ROOT = os.path.expanduser("~/Projects/mismatch-lab-results/v1/results")
TK49 = ROOT + "/tk49-think-direction-3678514/alpha_layers.json"
TK50 = ROOT + "/tk50-think-block-3678522/alpha.json"
SHA = {TK49: None, TK50: "ce35dc7d697c95b2ab724a65e6813522e0053675bcf25a650e7cc876649e6b3e"}


def main():
    for path, want in SHA.items():
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print("sha256 %s  %s" % (got[:12], path.replace(os.path.expanduser("~"), "~")))
        assert want is None or got == want
    t50 = json.load(open(TK50))
    q1 = t50["conditions"]["C1"]["alpha"]
    d = t50["paired_differences"]["C1_minus_C2"]
    print("1. layer 14: Q1 %.6f; Q1 - Q2 %.6f (%.6f to %.6f)" % (q1, d["alpha"], d["ci95"][0], d["ci95"][1]))
    print("   share of the push carried by the block: %.1f%% (interval %.1f%% to %.1f%%)" % (
        100 * d["alpha"] / q1, 100 * d["ci95"][0] / q1, 100 * d["ci95"][1] / q1))
    layers = json.load(open(TK49))["models"]
    A, B = ["A1", "A2", "A3"], ["B1", "B2", "B3"]
    print("2. the step-0 push against the B - A gap, by layer (Q1 = untrained_int8_paired):")
    for layer in range(1, 29):
        q = layers["untrained_int8_paired"][layer]["alpha"]
        a = [layers[k][layer]["alpha"] for k in A]
        b = [layers[k][layer]["alpha"] for k in B]
        gap = sum(b) / 3 - sum(a) / 3
        mark = " <- every fourth / primary" if layer % 4 == 0 or layer == 14 else ""
        row = layers["untrained_int8_paired"][layer]
        print("   layer %2d: Q1 %+.4f (%+.4f to %+.4f); ||v|| halves %.3f, %.3f; mean B %.4f, mean A %.4f, gap %+.4f;"
              " Q1 / gap %6.1f%%; Q1 above every A: %s%s" % (
                  layer, q, row["ci95"][0], row["ci95"][1], row["v_norm_even"], row["v_norm_odd"], sum(b) / 3,
                  sum(a) / 3, gap, 100 * q / gap if gap else float("nan"), q > max(a), mark))
    # The paper's roundings (added for its number check; the lines above are unchanged).
    print("3. numbers as rounded in the paper")
    print("   block share %.0f%%, interval %.0f%% to %.0f%%; point %.1f%%" % (
        100 * d["alpha"] / q1, 100 * d["ci95"][0] / q1, 100 * d["ci95"][1] / q1, 100 * d["alpha"] / q1))
    share = {}
    for layer in range(1, 29):
        q = layers["untrained_int8_paired"][layer]["alpha"]
        gap = sum(layers[k][layer]["alpha"] for k in B) / 3 - sum(layers[k][layer]["alpha"] for k in A) / 3
        share[layer] = 100 * q / gap
    print("   layers 3 to 9: %.0f%% to %.0f%% of the gap; layer 4 %.0f%%, layer 8 %.0f%%; layer 14 %.1f%%" % (
        min(share[l] for l in range(3, 10)), max(share[l] for l in range(3, 10)), share[4], share[8], share[14]))
    print("   Q1 at layers 1, 2, 3: %+.3f, %+.3f, %+.3f" % tuple(layers["untrained_int8_paired"][l]["alpha"] for l in (1, 2, 3)))
    norm = {l: (layers["untrained_int8_paired"][l]["v_norm_even"] + layers["untrained_int8_paired"][l]["v_norm_odd"]) / 2
            for l in (1, 2, 14)}
    print("   ||v|| (mean of the halves): layer 1 %.2f, layer 2 %.2f, layer 14 %.1f" % (norm[1], norm[2], norm[14]))


if __name__ == "__main__":
    main()
