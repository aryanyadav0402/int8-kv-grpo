#!/usr/bin/env python3
"""Our reading of TK-50 by the rule fixed before the data (15 Oct 2026).

Rule (TK-50): read only if valid (C1 reproduces TK-49's alpha within 1e-5, C0's
layer-14 sums equal TK-49's, v's norms equal). Then, with "above 0" = the 95% interval's lower end > 0
and "includes 0" = lower end <= 0 <= upper end:
 (i)   the step-0 push goes through the block's keys and values: C1-C2 above 0 and C2 includes 0
 (ii)  the block carries part of the push:                      C1-C2 above 0 and C2 above 0
 (iii) the push does not go through the block:                  C2 above 0 and C1-C2 includes 0
       otherwise (i to iii): not resolved at this resolution
 (iv)  quantising the block alone moves the model towards think mode: C3 above 0
 (v)   the push goes through Zhu et al.'s three heads:          C1-C4 above 0 and C4 includes 0
Everything else printed is description.

Usage: python3 -I read_tk50.py RESULTS_DIR   (standard library only)
"""
import json
import os
import sys


def load(d, name):
    path = os.path.join(d, name)
    if not os.path.exists(path):
        print("MISSING", name)
        return {}
    with open(path) as f:
        return json.load(f)


def ci(row):
    c = (row or {}).get("ci95") or [None, None]
    return c[0], c[1]


def above(row):
    lo, _ = ci(row)
    return lo is not None and lo > 0


def includes(row):
    lo, hi = ci(row)
    return lo is not None and hi is not None and lo <= 0 <= hi


def fmt(row):
    if not row or row.get("alpha") is None:
        return "MISSING"
    lo, hi = ci(row)
    return "%+.4f (%+.4f to %+.4f); halves %+.4f, %+.4f" % (
        row["alpha"], lo, hi, row.get("even_v_odd_delta"), row.get("odd_v_even_delta"))


def main():
    d = sys.argv[1]
    alpha = load(d, "alpha.json")
    layers = load(d, "alpha_layers.json")
    kl = load(d, "kl.json")
    heads = load(d, "heads.json")
    validity = load(d, "validity.json")
    texts = load(d, "texts.json")
    cond = alpha.get("conditions", {})
    diffs = alpha.get("paired_differences", {})

    print("=== validity")
    print("   texts: %d; primary hidden state: %s" % (len(texts.get("indices", [])), alpha.get("primary_hidden_state")))
    print("   C1 alpha %s against TK-49's %s: within 1e-5: %s" % (
        validity.get("C1_alpha"), validity.get("TK49_untrained_int8_alpha"), validity.get("C1_alpha_within_1e_minus5")))
    print("   C0 layer-14 sums equal TK-49's: %s; v norms: %s" % (
        validity.get("C0_hidden_sums_equal_TK49"), json.dumps(validity.get("v_norms"))))
    valid = validity.get("all_valid") is True
    print("   ALL VALID: %s" % valid)

    print("\n=== alpha at hidden_states[14], paired against C0 (BF16), cross-fitted, 95% interval")
    names = {"C1": "int8 everywhere", "C2": "int8 except the block", "C3": "int8 on the block only",
             "C4": "int8, Zhu et al.'s heads read BF16"}
    for c in ["C0", "C1", "C2", "C3", "C4"]:
        print("   %s %-36s %s" % (c, names.get(c, "BF16 (reference)"), fmt(cond.get(c))))
    for n in ["C1_minus_C2", "C1_minus_C4"]:
        print("   %-40s %s" % (n.replace("_minus_", " - "), fmt(diffs.get(n))))

    print("\n=== the reading")
    if not valid:
        print("   READING: NOT READ (validity failed or missing)")
    else:
        c2, d12 = cond.get("C2"), diffs.get("C1_minus_C2")
        if above(d12) and includes(c2):
            r = "(i) THE STEP-0 PUSH GOES THROUGH THE BLOCK'S KEYS AND VALUES"
        elif above(d12) and above(c2):
            r = "(ii) THE BLOCK CARRIES PART OF THE PUSH"
        elif above(c2) and includes(d12):
            r = "(iii) THE PUSH DOES NOT GO THROUGH THE BLOCK"
        else:
            r = "not resolved at this resolution"
        print("   READING (i-iii): " + r)
        print("   READING (iv): " + ("QUANTISING THE BLOCK ALONE MOVES THE MODEL TOWARDS THINK MODE"
                                   if above(cond.get("C3")) else "not made"))
        c4, d14 = cond.get("C4"), diffs.get("C1_minus_C4")
        print("   READING (v): " + ("THE PUSH GOES THROUGH ZHU ET AL.'S THREE HEADS"
                                  if above(d14) and includes(c4) else "not made"))

    print("\n=== description: the output disturbance, KL(p_condition || p_C0) per token")
    base = (kl.get("C1") or {}).get("kl_condition_C0_token_mean")
    for c in ["C1", "C2", "C3", "C4"]:
        v = (kl.get(c) or {}).get("kl_condition_C0_token_mean")
        share = (" (%.0f%% of C1)" % (100 * v / base)) if (v is not None and base) else ""
        print("   %s %s%s" % (c, "%.3e" % v if v is not None else "MISSING", share))

    print("\n=== description: attention to the empty block (paper heads first, then C0's strongest readers)")
    hc = heads.get("conditions", {})
    sel = [(e["layer0"], e["head"]) for e in hc.get("C0", [])]
    print("   %-10s %s" % ("module/head", "  ".join("%-30s" % c for c in ["C0", "C1", "C2", "C3", "C4"])))
    for i, (l, h) in enumerate(sel):
        cells = []
        for c in ["C0", "C1", "C2", "C3", "C4"]:
            e = hc.get(c, [])[i] if i < len(hc.get(c, [])) else None
            if not e:
                cells.append("%-30s" % "n/a")
                continue
            dc = e.get("difference_ci95") or [None, None]
            cells.append("%-30s" % ("%.4f" % e["mass"] if c == "C0" else
                                    "%.4f %+.4f (%+.4f,%+.4f)" % (e["mass"], e["condition_minus_C0"], dc[0], dc[1])))
        print("   L%-2dH%-6d %s" % (l, h, "  ".join(cells)))

    print("\n=== description: alpha by layer, paired against C0")
    lc = layers.get("conditions", {})
    picks = [4, 8, 12, 14, 16, 20, 24, 28]
    print("   %-12s %s" % ("layer", "  ".join("%7d" % p for p in picks)))
    for c in ["C1", "C2", "C3", "C4", "C1_minus_C2", "C1_minus_C4"]:
        layer_rows = lc.get(c) or []
        vals = []
        for p in picks:
            v = layer_rows[p].get("alpha") if p < len(layer_rows) else None
            vals.append("%+7.3f" % v if v is not None else "    n/a")
        print("   %-12s %s" % (c, "  ".join(vals)))

    print("\n=== our guesses, written before the data, scored")
    print("   valid (95%%): %s" % ("YES" if valid else "NO"))
    if valid:
        print("   (i) 30%%, (ii) 15%%, (iii) 35%%, not resolved 20%% -> %s" % r)
        print("   (iv) block alone moves it (40%%): %s" % ("YES" if above(cond.get("C3")) else "NO"))
        print("   (v) through the three heads (10%%): %s" % ("YES" if above(d14) and includes(c4) else "NO"))


if __name__ == "__main__":
    main()
