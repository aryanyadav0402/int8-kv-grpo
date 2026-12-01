#!/usr/bin/env python3
"""Score D22's first-version tests on TK-53's data (post hoc, 27 Oct 2026; added after a review of the paper).

D22 as first written (04:12 GMT) read D on l, the trainer's minus the engine's log-probability: a class's mean l
minus that of the other tokens in the same rollout-probability bin (bins alone), averaged over bins with the
class's counts as weights, with 95% intervals from 1,000 bootstrap resamples of the prompts (seed 20261027).
M1: the markers on the untrained model under the int8 cache, with the paired difference from BF16 on Triton;
M2: the first token. Guesses: M1 favours 25%, disfavours 10%, not shown 65%; M2's interval below 0 35%;
B's three models all with D(THINK) < 0 50%. The amendment (04:41, before the data) replaced l by w.

The job stored the amended classes, so this is an approximation of the first version: its reference class is
OTHER + LETME + PLACEBO (the first version had no let or connective class), and its markers are the amended
ones (which add hm, alright and oh, and strip a few more characters). Part 2 describes the first token at the
start: how many fall in the top probability bin, and their mean w against the reference tokens there.
Usage: python3 -I notes/readings_v2/score_tk53_first_version_tests.py <token_weights.json>
"""
import json
import math
import random
import sys

NP, NQ = 5, 4
SEED = 20261027
REF = ("OTHER", "LETME", "PLACEBO")


def table(probe, classes):
    """{prompt: ([n per bin], [sum of l per bin])}, summing the position buckets."""
    out = {}
    for pid, by_cls in probe["cells"].items():
        ns, ss = [0] * NP, [0.0] * NP
        for cls in classes:
            for st, c in by_cls.get(cls, {}).items():
                b = int(st.split(",")[0])
                ns[b] += c[0]
                ss[b] += c[1]
        out[pid] = (ns, ss)
    return out


def d_from(tx, tr, draw):
    nx, sx, nr, sr = [0] * NP, [0.0] * NP, [0] * NP, [0.0] * NP
    for pid, m in draw:
        a, b = tx[pid], tr[pid]
        for i in range(NP):
            nx[i] += m * a[0][i]
            sx[i] += m * a[1][i]
            nr[i] += m * b[0][i]
            sr[i] += m * b[1][i]
    num = den = 0.0
    for i in range(NP):
        if nx[i] > 0 and nr[i] > 0:
            num += nx[i] * (sx[i] / nx[i] - sr[i] / nr[i])
            den += nx[i]
    return num / den if den else float("nan")


def pct(xs, q):
    xs = sorted(x for x in xs if not math.isnan(x))
    i = q * (len(xs) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def measure(pairs, n_resamples=1000, level=0.95):
    prompts = sorted(pairs[0][0])
    point = [d_from(tx, tr, [(p, 1) for p in prompts]) for tx, tr in pairs]
    rnd = random.Random(SEED)
    boots, diff = [[] for _ in pairs], []
    for _ in range(n_resamples):
        draw = {}
        for _ in prompts:
            p = prompts[rnd.randrange(len(prompts))]
            draw[p] = draw.get(p, 0) + 1
        vals = [d_from(tx, tr, list(draw.items())) for tx, tr in pairs]
        for i, v in enumerate(vals):
            boots[i].append(v)
        diff.append(vals[0] - vals[1])
    a = (1 - level) / 2
    return point, [(pct(b, a), pct(b, 1 - a)) for b in boots], (point[0] - point[1], pct(diff, a), pct(diff, 1 - a))


def reading(ci, dci):
    if ci[1] < 0 and dci[2] < 0:
        return "favours"
    if ci[0] > 0 and dci[1] > 0:
        return "disfavours"
    return "not shown at this resolution"


def main():
    probes = json.load(open(sys.argv[1]))["probes"]
    u8, u16 = probes["untrained_int8"], probes["untrained_bf16"]
    print("=== part 1: the first version's tests (D on l, bins alone, 95%, 1,000 resamples; post hoc)")
    for name, cls in (("M1, the markers", "THINK"), ("M2, the first token", "FIRST")):
        pairs = [(table(u8, (cls,)), table(u8, REF)), (table(u16, (cls,)), table(u16, REF))]
        point, ci, d = measure(pairs)
        print("   %s: int8 D %+.4f (%+.4f to %+.4f); BF16 %+.4f (%+.4f to %+.4f); int8 - BF16 %+.4f (%+.4f to %+.4f) -> %s"
              % (name, point[0], ci[0][0], ci[0][1], point[1], ci[1][0], ci[1][1], d[0], d[1], d[2], reading(ci[0], d)))
    full = None
    vals = []
    for m in ("B1", "B2", "B3"):
        tx, tr = table(probes[m], ("THINK",)), table(probes[m], REF)
        full = [(p, 1) for p in sorted(tx)]
        vals.append("%s %+.4f" % (m, d_from(tx, tr, full)))
    print("   B's D(THINK), point estimates: " + ", ".join(vals))
    print("=== part 2: the first token at the start, in the top rollout-probability bin [0.8, 1] (a description)")
    for name, p in (("untrained_int8", u8), ("untrained_bf16", u16)):
        def sums(cls, st):
            n = s = 0.0
            for by_cls in p["cells"].values():
                c = by_cls.get(cls, {}).get(st)
                if c:
                    n += c[0]
                    s += c[0] - c[5] + c[6]
            return n, s
        nf = sum(sums("FIRST", "%d,0" % b)[0] for b in range(NP))
        n4, s4 = sums("FIRST", "4,0")
        r4, rs4 = sums("OTHER", "4,0")
        print("   %s: %d of %d first tokens in the top bin; mean w there %.4f, against %.4f for the tokens in none of the classes at positions 1 to 63 in that bin"
              % (name, n4, nf, s4 / n4, rs4 / r4))


if __name__ == "__main__":
    main()
