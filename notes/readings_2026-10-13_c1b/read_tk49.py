#!/usr/bin/env python3
"""Our reading of TK-49 by the rule fixed before the data (15 Oct 2026).

Rule (TK-49, "How it will be read", with the amendment of 06:18):
(a) "The 8-bit models lie further along the thinking direction" if all three B have a larger alpha
    than all three A; "the two drifts move together" if, in addition, B3's alpha is the lowest of B.
    Otherwise the six alpha are reported with their intervals.
(b) Read only if the emulation is faithful: the token-pooled full next-token KL(p_int8 || p_bf16) of
    the untrained model lies in [1e-3, 2e-2]. Then: "the int8 cache alone moves the untrained model
    towards think mode" only if alpha under the emulated cache has its whole 95% interval above 0;
    "it weakens the heads that hold no-think mode" only if at least two of the three named heads
    (0-based module index) put less attention on the empty block under the emulated cache, each with
    the interval of the difference excluding 0. If neither: "no step-0 effect found at this resolution."
Everything else printed here is description.

Usage: python3 -I read_tk49.py RESULTS_DIR   (standard library only)
"""
import csv
import json
import os
import sys

A, B = ["A1", "A2", "A3"], ["B1", "B2", "B3"]
MODELS = ["untrained"] + A + B
NAMED = [("L19H13", 19, 13), ("L16H9", 16, 9), ("L20H15", 20, 15)]
BAND = (1e-3, 2e-2)
EXPECTED_WEIGHTS = {  # model.safetensors, as recorded for TK-48
    "A1": "aa0c56d1cb6c800f6122e7a2251c3121dff6579ce7c7a720bfed0205e773934d",
    "A2": "3b0005a6bb445d1cf76cb7788b4cb6d730a2ca99bd45edd9f9f61867b1eb4901",
    "A3": "9d6dbf570a1dbc0edea3970d1aa40ef4577b06d96e6e951a25e3293f7a21f48d",
    "B1": "d8a5b086f0fcd0e0c09b1181956764d1840f2b59f2dc6b3498e4ec71dcc20205",
    "B2": "e8f7da7a006f2c639a921b580efc398a5db28f27fe0e0f40765f764c470961cc",
    "B3": "3a270dd6879a35f9b9f07732ae48357565483302c87c9b03bcbe3bbd173f8258",
}
FIRST_TEN = [12, 75, 79, 85, 91, 105, 108, 141, 151, 176]  # separate earlier draws
LAST_FIVE = [4879, 4885, 4898, 4906, 4938]


def load(d, name):
    path = os.path.join(d, name)
    if not os.path.exists(path):
        print("MISSING", name)
        return None
    with open(path) as f:
        return json.load(f)


def fmt(row):
    if not row:
        return "MISSING"
    a, ci = row.get("alpha"), row.get("ci95") or [None, None]
    if a is None:
        return "undefined (%s)" % row.get("undefined_reason")
    return "%+.4f (%+.4f to %+.4f); halves %+.4f, %+.4f" % (
        a, ci[0], ci[1], row.get("even_v_odd_delta"), row.get("odd_v_even_delta"))


def main():
    d = sys.argv[1]
    alpha = load(d, "alpha.json")
    layers = load(d, "alpha_layers.json")
    emu = load(d, "emulation_check.json")
    texts = load(d, "texts.json")
    rows = []
    if os.path.exists(os.path.join(d, "heads.tsv")):
        with open(os.path.join(d, "heads.tsv")) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    models = (alpha or {}).get("models", {})

    print("=== part 0: is this the intended job?")
    idx = (texts or {}).get("indices", [])
    print("   texts: %d; first ten as drawn: %s; last five as drawn: %s" % (
        len(idx), idx[:10] == FIRST_TEN, idx[-5:] == LAST_FIVE))
    print("   primary hidden state: %s; bootstrap resamples: %s" % (
        (alpha or {}).get("primary_hidden_state"), (alpha or {}).get("bootstrap_resamples")))
    prov = (alpha or {}).get("provenance", {})
    for m in A + B:
        got = ((prov.get(m) or {}).get("weight_sha256") or {}).get("model.safetensors")
        print("   %s weights equal TK-48's: %s" % (m, got == EXPECTED_WEIGHTS[m]))
    un = (prov.get("untrained") or {})
    print("   untrained: %s; weight files hashed: %d" % (
        un.get("resolved_path"), len(un.get("weight_sha256") or {})))
    expected_keys = [m + s for m in MODELS for s in ("", "_int8", "_int8_paired")]
    print("   alpha entries present: %d of %d; heads.tsv rows: %d (expected %d)" % (
        sum(k in models for k in expected_keys), len(expected_keys), len(rows), 7 * 2 * 448))

    print("\n=== part (a): alpha at hidden_states[14], BF16 cache, cross-fitted, 95% bootstrap interval")
    for m in MODELS:
        print("   %-9s %s" % (m, fmt(models.get(m))))
    va = [models[m]["alpha"] for m in A if models.get(m) and models[m].get("alpha") is not None]
    vb = [models[m]["alpha"] for m in B if models.get(m) and models[m].get("alpha") is not None]
    if len(va) == 3 and len(vb) == 3:
        above = min(vb) > max(va)
        b3_lowest = models["B3"]["alpha"] < min(models["B1"]["alpha"], models["B2"]["alpha"])
        pairs = sum(1 for x in vb for y in va if x > y)
        print("   B above A in %d of 9 pairs; all three B above all three A: %s; B3 lowest of B: %s"
              % (pairs, above, b3_lowest))
        if above and b3_lowest:
            print("   READING (a): THE 8-BIT MODELS LIE FURTHER ALONG THE THINKING DIRECTION, AND THE TWO DRIFTS MOVE TOGETHER")
        elif above:
            print("   READING (a): THE 8-BIT MODELS LIE FURTHER ALONG THE THINKING DIRECTION (B3 not the lowest of B)")
        else:
            print("   READING (a): neither statement; the six alpha are reported with their intervals")
    else:
        print("   READING (a): NOT AVAILABLE (missing alpha)")

    print("\n=== part (b): the emulated int8 cache on the untrained model")
    kl = (emu or {}).get("kl_int8_bf16_token_mean")
    faithful = kl is not None and BAND[0] <= kl <= BAND[1]
    print("   gate: KL(p_int8 || p_bf16), token mean = %s; band %s to %s -> faithful: %s" % (
        "%.3e" % kl if kl is not None else "MISSING", BAND[0], BAND[1], faithful))
    print("   (description) reverse KL %s; greedy-token K3 %s; mean |dlogp| %s; tokens %s" % (
        (emu or {}).get("kl_bf16_int8_token_mean"), (emu or {}).get("k3"),
        (emu or {}).get("mean_absolute_logprob_difference"), (emu or {}).get("tokens")))
    print("   (description) noise floor, a second BF16 pass: %s" % json.dumps((emu or {}).get("noise_floor")))
    row = models.get("untrained_int8")
    print("   alpha, untrained under the emulated cache: %s" % fmt(row))
    moves = bool(row and row.get("ci95") and row["ci95"][0] is not None and row["ci95"][0] > 0)
    named = ((emu or {}).get("named_heads") or {}).get("untrained", [])
    weakened = 0
    for rec in named:
        if rec.get("reading") != "zero_based_module_primary":
            continue
        ci = rec.get("difference_ci95") or [None, None]
        weak = rec.get("int8_minus_bf16") is not None and rec["int8_minus_bf16"] < 0 and ci[1] is not None and ci[1] < 0
        weakened += weak
        print("   %s (layer0 %s, head %s): BF16 %.5f, int8 %.5f, int8-BF16 %+.6f (%+.6f to %+.6f) weakened: %s" % (
            rec["name"], rec["layer0"], rec["head"], rec["bf16"], rec["int8"],
            rec["int8_minus_bf16"], ci[0], ci[1], weak))
    if not faithful:
        print("   READING (b): NOT READ (the emulation is outside the band)")
    else:
        said = []
        if moves:
            said.append("THE INT8 CACHE ALONE MOVES THE UNTRAINED MODEL TOWARDS THINK MODE")
        if weakened >= 2:
            said.append("IT WEAKENS THE HEADS THAT HOLD NO-THINK MODE (%d of 3)" % weakened)
        print("   READING (b): " + ("; ".join(said) if said else "no step-0 effect found at this resolution")
              + " [alpha interval above 0: %s; heads weakened: %d of 3]" % (moves, weakened))

    print("\n=== description: the six final models under the emulated cache (alpha against the untrained BF16, and paired against their own BF16)")
    for m in A + B:
        print("   %s  int8: %s\n       paired: %s" % (m, fmt(models.get(m + "_int8")), fmt(models.get(m + "_int8_paired"))))

    print("\n=== description: the named heads' attention to the empty block (BF16 cache, 0-based), per model; and the 1-based reading on the untrained model")
    allnamed = (emu or {}).get("named_heads") or {}
    for m in MODELS:
        recs = [r for r in allnamed.get(m, []) if r.get("reading") == "zero_based_module_primary"]
        print("   %-9s %s" % (m, "  ".join("%s %.4f->%.4f" % (r["name"], r["bf16"], r["int8"]) for r in recs)))
    for rec in named:
        if rec.get("reading") == "one_based":
            print("   one-based %s (layer0 %s, head %s): int8-BF16 %+.6f (%+.6f to %+.6f)" % (
                rec["name"], rec["layer0"], rec["head"], rec["int8_minus_bf16"],
                rec["difference_ci95"][0], rec["difference_ci95"][1]))

    print("\n=== description: are the named heads among the strongest readers of the empty block? (untrained, BF16, rank of 448)")
    un_rows = [r for r in rows if r["model"] == "untrained" and r["cache"] == "bf16"]
    ranked = sorted(un_rows, key=lambda r: -float(r["mass"]))
    rank = {(int(r["layer0"]), int(r["head"])): i + 1 for i, r in enumerate(ranked)}
    for name, l, h in NAMED:
        print("   %s 0-based (%d,%d): rank %s; 1-based (%d,%d): rank %s" % (
            name, l, h, rank.get((l, h)), l - 1, h - 1, rank.get((l - 1, h - 1))))
    print("   top five: %s" % ", ".join("L%sH%s %.3f" % (r["layer0"], r["head"], float(r["mass"])) for r in ranked[:5]))

    print("\n=== description: alpha by layer (every fourth hidden state), BF16 cache")
    lm = (layers or {}).get("models", {})
    picks = [0, 4, 8, 12, 14, 16, 20, 24, 28]
    print("   %-9s %s" % ("layer", "  ".join("%7d" % p for p in picks)))
    for m in A + B + ["untrained_int8"]:
        r = lm.get(m) or []
        vals = []
        for p in picks:
            v = r[p].get("alpha") if p < len(r) else None
            vals.append("%+7.3f" % v if v is not None else "    n/a")
        print("   %-9s %s" % (m, "  ".join(vals)))

    print("\n=== our guesses, written before the data, scored")
    if len(va) == 3 and len(vb) == 3:
        print("   (a) all three B above all three A (70%%): %s" % ("YES" if min(vb) > max(va) else "NO"))
        print("   (a) B3 the lowest of B (55%%): %s" % ("YES" if models["B3"]["alpha"] < min(models["B1"]["alpha"], models["B2"]["alpha"]) else "NO"))
    print("   (b) the emulation faithful by the amended line (80%%; 75%% for the old line): %s" % ("YES" if faithful else "NO"))
    print("   (b) alpha under the emulated cache above 0 with its interval (30%%): %s" % ("YES" if moves else "NO"))
    print("   (b) two of the three heads weakened (25%%): %s" % ("YES" if weakened >= 2 else "NO"))


if __name__ == "__main__":
    main()
