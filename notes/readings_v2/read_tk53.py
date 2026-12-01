#!/usr/bin/env python3
"""TK-53's reading (D22 as amended at 04:41 GMT on 27 Oct 2026, before the data): which tokens does token-level TIS
down-weight under the int8 KV cache, and does the int8 engine favour Qwen3's thinking markers relative to the trainer?

Input: the JSON written by phase2/token_weights.py on the cluster. Standard library only (Python 3.9). Run by no job.

    python3 -I read_tk53.py TK53.json

The measure, for a class X against a reference class R on one probe: D_w = the mean TIS weight w over X's tokens minus that
over R's tokens of the same stratum (rollout-probability bin x position bucket), averaged over the strata with X's token
counts as weights. D_w < 0: token-level TIS gives X's tokens lower weights than R's tokens of the same probability and
position. D_l is the same with l (trainer minus rollout log-prob) in place of w; l is heavy-tailed, so D_l is only described.
Intervals: percentiles of bootstrap resamples of the 256 prompts (seed 20261027); 99% for the readings, 95% for the
descriptions; contrasts between two probes, or two classes of one probe, use the same draws for both.
"""
import json
import math
import random
import sys

EXPECT = ("untrained_int8", "untrained_bf16", "A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3")
MODEL_TAGS = {"A1": ("A1",), "A2": ("S0C0", "cmp-rs2"), "A3": ("S0C0", "cmp-rs3"), "B1": ("S2C0", "cmp-rs1"),
              "B2": ("S2C0", "cmp-rs2"), "B3": ("S2C0", "cmp-rs3"), "C1": ("S2C1", "cmp-rs1"), "C2": ("S2C1", "cmp-rs2"),
              "C3": ("S2C1", "cmp-rs3"), "untrained_int8": ("Qwen3-1.7B",), "untrained_bf16": ("Qwen3-1.7B",)}
NP, NQ = 5, 4
STRATA = ["%d,%d" % (p, q) for p in range(NP) for q in range(NQ)]
FIRST_STRATA = ["%d,0" % p for p in range(NP)]  # M2: positions 0 to 63 only
SEED = 20261027
FAILED = []


def check(ok, what):
    print("   [%s] %s" % ("ok" if ok else "FAILED", what))
    if not ok:
        FAILED.append(what)


def table(probe, cls, stat, strata):
    """{prompt: ([n per stratum], [sum per stratum])}; stat 'w' (sum w = n - down + up) or 'l'."""
    out = {}
    for pid, by_cls in probe["cells"].items():
        cells = by_cls.get(cls, {})
        ns, ss = [], []
        for st in strata:
            c = cells.get(st)
            ns.append(c[0] if c else 0)
            ss.append((c[0] - c[5] + c[6] if stat == "w" else c[1]) if c else 0.0)
        out[pid] = (ns, ss)
    return out


def d_from(tx, tr, draw):
    k = len(next(iter(tx.values()))[0])
    nx, sx, nr, sr = [0] * k, [0.0] * k, [0] * k, [0.0] * k
    for pid, m in draw:
        a, b = tx[pid], tr[pid]
        for i in range(k):
            nx[i] += m * a[0][i]
            sx[i] += m * a[1][i]
            nr[i] += m * b[0][i]
            sr[i] += m * b[1][i]
    num = den = 0.0
    for i in range(k):
        if nx[i] > 0 and nr[i] > 0:
            num += nx[i] * (sx[i] / nx[i] - sr[i] / nr[i])
            den += nx[i]
    return num / den if den else float("nan")


def boot_draws(prompts, n_resamples):
    rnd = random.Random(SEED)
    for _ in range(n_resamples):
        d = {}
        for _ in prompts:
            p = prompts[rnd.randrange(len(prompts))]
            d[p] = d.get(p, 0) + 1
        yield list(d.items())


def pct(xs, q):
    xs = sorted(x for x in xs if not math.isnan(x))
    if not xs:
        return float("nan")
    i = q * (len(xs) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def measure(pairs, level, n_resamples, contrast=False):
    """pairs: list of (tx, tr); returns points and intervals for each, and for pairs[0] - pairs[1] if contrast."""
    prompts = sorted(pairs[0][0])
    full = [(p, 1) for p in prompts]
    point = [d_from(tx, tr, full) for tx, tr in pairs]
    boots = [[] for _ in pairs]
    diff = []
    for draw in boot_draws(prompts, n_resamples):
        vals = [d_from(tx, tr, draw) for tx, tr in pairs]
        for i, v in enumerate(vals):
            boots[i].append(v)
        if contrast:
            diff.append(vals[0] - vals[1])
    a = (1 - level) / 2
    out = dict(point=point, ci=[(pct(b, a), pct(b, 1 - a)) for b in boots])
    if contrast:
        out["diff"] = (point[0] - point[1], pct(diff, a), pct(diff, 1 - a))
    return out


def total(probe, cls):
    s = [0, 0.0, 0.0, 0, 0, 0.0, 0.0]
    for by_cls in probe["cells"].values():
        for cell in by_cls.get(cls, {}).values():
            s = [x + y for x, y in zip(s, cell)]
    return s


def first_total(probe):
    return sum(probe["cells"][pid].get("FIRST", {}).get(st, [0])[0] for pid in probe["cells"] for st in FIRST_STRATA)


def fmt(d, ci):
    return "%+.4f (%+.4f to %+.4f)" % (d, ci[0], ci[1])


def main():
    data = json.load(open(sys.argv[1]))
    probes = data["probes"]
    defs = data["definitions"]
    markers, connectives = set(defs["think_words"]), set(defs["placebo_words"])
    key_of = lambda text: text.strip().strip(defs["strip"]).lower()

    print("=== part 0: identity")
    check(sorted(probes) == sorted(EXPECT), "the eleven probes are present: %s" % ", ".join(sorted(probes)))
    gens = set()
    for n in EXPECT:
        if n not in probes:
            continue
        i = probes[n]["identity"]
        kv = None if n == "untrained_bf16" else "int8_per_token_head"
        gens.add(json.dumps(i["generation"], sort_keys=True))
        check(i["k3_matches"] and i["tokens_match"] and i["parquet_matches_record"] and i["kv_cache_dtype"] == kv
              and i["attention_backend"] == "TRITON_ATTN" and i["rows"] == 1024 and all(t in (i["model"] or "") for t in MODEL_TAGS[n]),
              "%-14s %s | %s %s | rows %d | K3 %.4e (summary %.4e) | parquet %s, as recorded: %s"
              % (n, i["model"], i["kv_cache_dtype"], i["attention_backend"], i["rows"], probes[n]["k3"], i["summary_k3"],
                 i["parquet_sha256"][:12], i["parquet_matches_record"]))
    check(len(gens) == 1, "every probe has the same generation settings (prompts, samples, seed, temperature, top-p/k, cap, log-prob mode)")
    sets = {n: frozenset(probes[n]["cells"]) for n in probes}
    check(len(set(sets.values())) == 1 and len(next(iter(sets.values()))) == 256, "every probe has the same 256 prompt ids")
    scan = data.get("vocab_scan", [])
    found = {}
    for tid, text, k in scan:
        if k in markers or k in connectives or k == "let":
            found.setdefault(k, []).append(text)
    print("   vocabulary: %s" % "; ".join("%s %d token(s)" % (k, len(v)) for k, v in sorted(found.items())))
    print("   words with no token of their own: %s" % (", ".join(sorted((markers | connectives | {"let"}) - set(found))) or "none"))
    if FAILED:
        print("\nIDENTITY FAILED: no reading.")
        return

    u8, u16 = probes["untrained_int8"], probes["untrained_bf16"]
    print("\n=== part 1: D22's reading (fixed before the data; 99% intervals, 2,000 resamples)")
    n8, n16 = total(u8, "THINK")[0], total(u16, "THINK")[0]
    m1 = measure([(table(u8, "THINK", "w", STRATA), table(u8, "OTHER", "w", STRATA)),
                  (table(u16, "THINK", "w", STRATA), table(u16, "OTHER", "w", STRATA))], 0.99, 2000, contrast=True)
    pl = measure([(table(u8, "THINK", "w", STRATA), table(u8, "OTHER", "w", STRATA)),
                  (table(u8, "PLACEBO", "w", STRATA), table(u8, "OTHER", "w", STRATA))], 0.99, 2000, contrast=True)
    print("   M1, thinking markers against other tokens of the same probability and position (primary):")
    print("      untrained, int8 cache:   D_w %s, %d marker tokens" % (fmt(m1["point"][0], m1["ci"][0]), n8))
    print("      untrained, BF16 control: D_w %s, %d marker tokens" % (fmt(m1["point"][1], m1["ci"][1]), n16))
    print("      int8 minus BF16 (paired):     %+.4f (%+.4f to %+.4f)" % m1["diff"])
    print("      markers minus connectives, int8 (paired): %+.4f (%+.4f to %+.4f); connectives alone D_w %s"
          % (pl["diff"] + (fmt(pl["point"][1], pl["ci"][1]),)))
    lo8, hi8 = m1["ci"][0]
    if hi8 < 0 and m1["diff"][2] < 0:
        verdict = ("AT THE START, THE INT8 ENGINE FAVOURS QWEN3'S THINKING MARKERS RELATIVE TO THE TRAINER, MORE THAN SENTENCE-OPENING CONNECTIVES"
                   if pl["diff"][2] < 0 else
                   "AT THE START, THE INT8 ENGINE FAVOURS QWEN3'S THINKING MARKERS RELATIVE TO THE TRAINER (NOT SHOWN TO EXCEED SENTENCE-OPENING CONNECTIVES)")
    elif lo8 > 0 and m1["diff"][1] > 0:
        verdict = "AT THE START, THE INT8 ENGINE DISFAVOURS QWEN3'S THINKING MARKERS RELATIVE TO THE TRAINER"
    else:
        verdict = "NOT SHOWN AT THIS RESOLUTION"
    flag = "" if min(n8, n16) >= 100 else " (fewer than 100 marker tokens in a probe: read with care)"
    print("      -> %s%s; the markers' weights differ from other tokens' by %+.1f%%" % (verdict, flag, 100 * m1["point"][0]))

    m2 = measure([(table(u8, "FIRST", "w", FIRST_STRATA), table(u8, "OTHER", "w", FIRST_STRATA)),
                  (table(u16, "FIRST", "w", FIRST_STRATA), table(u16, "OTHER", "w", FIRST_STRATA))], 0.99, 2000, contrast=True)
    print("   M2, the first answer token against other tokens at positions 1 to 63 (secondary):")
    print("      untrained, int8 cache:   D_w %s, %d first tokens" % (fmt(m2["point"][0], m2["ci"][0]), first_total(u8)))
    print("      untrained, BF16 control: D_w %s" % fmt(m2["point"][1], m2["ci"][1]))
    print("      int8 minus BF16 (paired):     %+.4f (%+.4f to %+.4f)" % m2["diff"])
    if m2["ci"][0][1] < 0 and m2["diff"][2] < 0:
        v2 = "AT THE START, THE INT8 ENGINE FAVOURS ITS SAMPLED FIRST ANSWER TOKENS RELATIVE TO THE TRAINER"
    elif m2["ci"][0][0] > 0 and m2["diff"][1] > 0:
        v2 = "AT THE START, THE INT8 ENGINE DISFAVOURS ITS SAMPLED FIRST ANSWER TOKENS RELATIVE TO THE TRAINER"
    else:
        v2 = "NOT SHOWN AT THIS RESOLUTION"
    print("      -> %s" % v2)
    lm = measure([(table(u8, "LETME", "w", STRATA), table(u8, "OTHER", "w", STRATA)),
                  (table(u16, "LETME", "w", STRATA), table(u16, "OTHER", "w", STRATA))], 0.99, 2000, contrast=True)
    print("   LETME ('let me', 'let's', 'let us'; a description): int8 D_w %s, %d tokens; BF16 %s; int8 minus BF16 %+.4f (%+.4f to %+.4f)"
          % ((fmt(lm["point"][0], lm["ci"][0]), total(u8, "LETME")[0], fmt(lm["point"][1], lm["ci"][1])) + lm["diff"]))

    print("\n=== part 2: the final models under the int8 cache (descriptions; 95% intervals, 1,000 resamples)")
    for cls, strata in (("THINK", STRATA), ("LETME", STRATA), ("PLACEBO", STRATA), ("FIRST", FIRST_STRATA)):
        print("   %s against OTHER, D_w (tokens):" % cls)
        for arm in "ABC":
            ks = [arm + str(i) for i in (1, 2, 3)]
            ms = [measure([(table(probes[k], cls, "w", strata), table(probes[k], "OTHER", "w", strata))], 0.95, 1000) for k in ks]
            cells = ["%s %s (%d)" % (k, fmt(m["point"][0], m["ci"][0]), first_total(probes[k]) if cls == "FIRST" else total(probes[k], cls)[0])
                     for k, m in zip(ks, ms)]
            print("      " + " | ".join(cells) + " | mean %+.4f" % (sum(m["point"][0] for m in ms) / 3))
    print("   D_l (log-ratio; heavy-tailed, a description only), THINK against OTHER:")
    for k in EXPECT:
        m = measure([(table(probes[k], "THINK", "l", STRATA), table(probes[k], "OTHER", "l", STRATA))], 0.95, 1000)
        print("      %-14s %s" % (k, fmt(m["point"][0], m["ci"][0])))

    print("\n=== part 3: by class, every probe: share of tokens, share with w < 1/2, share capped (r > 2), mean w (descriptions)")
    for n in EXPECT:
        all_n = sum(total(probes[n], c)[0] for c in defs["classes"])
        cols = []
        for cls in defs["classes"]:
            s = total(probes[n], cls)
            if s[0]:
                cols.append("%s %.3f%%, low %.3f%%, capped %.3f%%, w %.4f" % (cls, 100 * s[0] / all_n, 100 * s[3] / s[0], 100 * s[4] / s[0],
                                                                             1 - s[5] / s[0] + s[6] / s[0]))
        print("   %-14s %s" % (n, " | ".join(cols)))

    print("\n=== part 4: which token strings TIS down-weights (raw decoded strings; '0|' = first token, '1|' = later; descriptions)")
    groups = (("untrained, int8", ["untrained_int8"]), ("untrained, BF16 control", ["untrained_bf16"]), ("arm A, int8", ["A1", "A2", "A3"]),
              ("arm B, int8", ["B1", "B2", "B3"]), ("arm C, int8", ["C1", "C2", "C3"]))
    tally = {}
    for label, names in groups:
        pooled, all_down = {}, 0.0
        for n in names:
            for k, s in probes[n]["strings"].items():
                acc = pooled.setdefault(k, [0, 0.0, 0.0, 0, 0, 0.0, 0.0])
                for i in range(7):
                    acc[i] += s[i]
            all_down += sum(total(probes[n], c)[5] for c in defs["classes"])
        mark = lambda k: "*" if key_of(k[2:]) in markers else ""
        by_total = sorted(pooled.items(), key=lambda kv: -kv[1][5])[:30]
        by_mean = sorted(((k, s) for k, s in pooled.items() if s[0] >= 100), key=lambda kv: -kv[1][5] / kv[1][0])[:30]
        tally[label] = (sum(1 for k, _ in by_total if mark(k)), sum(1 for k, _ in by_mean if mark(k)))
        print("   %s: by total down-weighting, %d of the top 30 are thinking markers (they carry %.1f%% of it):"
              % (label, tally[label][0], 100 * sum(s[5] for _, s in by_total) / all_down if all_down else float("nan")))
        print("      " + "; ".join("%r%s n %d, %.2f%%" % (k, mark(k), s[0], 100 * s[5] / all_down) for k, s in by_total))
        print("   %s: by mean down-weighting per token (strings with n >= 100), %d of the top 30 are thinking markers:" % (label, tally[label][1]))
        print("      " + "; ".join("%r%s n %d, mean %.4f" % (k, mark(k), s[0], s[5] / s[0]) for k, s in by_mean))
        mk = sorted((k, s) for k, s in pooled.items() if mark(k))
        print("      every thinking-marker string: " + ("; ".join("%r n %d, mean w %.4f, low %d" % (k, s[0], 1 - s[5] / s[0] + s[6] / s[0], s[3])
                                                                for k, s in mk) if mk else "none"))

    print("\n=== part 5: our guesses (D22 as amended, before the data), scored")
    s1 = "FAVOURS, MORE THAN" if "MORE THAN SENTENCE" in verdict else "FAVOURS" if "FAVOURS QWEN3" in verdict and "DIS" not in verdict else (
        "DISFAVOURS" if "DISFAVOURS" in verdict else "NOT SHOWN")
    print("   M1: favours 20%% (of which also more than the connectives 10%%), disfavours 10%%, not shown 70%% -> %s" % s1)
    print("   M2 favours: 30%% -> %s" % ("yes" if v2.startswith("AT THE START, THE INT8 ENGINE FAVOURS") else "no"))
    mb = [measure([(table(probes[k], "THINK", "w", STRATA), table(probes[k], "OTHER", "w", STRATA))], 0.95, 200)["point"][0] for k in ("B1", "B2", "B3")]
    print("   B's three models all with D_w < 0 on THINK: 50%% -> %s" % ("yes" if all(x < 0 for x in mb) else "no"))
    print("   at least one thinking marker among the 30 strings with the largest mean down-weighting: arm B 50%% -> %s; untrained int8 20%% -> %s"
          % ("yes" if tally["arm B, int8"][1] else "no", "yes" if tally["untrained, int8"][1] else "no"))
    print("\nIDENTITY CHECKS: %s" % ("ALL PASSED" if not FAILED else "FAILED"))


if __name__ == "__main__":
    main()
