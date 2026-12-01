#!/usr/bin/env python3
"""Numbers for the paper's account of D24's same-path description and of the same ratio for the replication's models
(v1.3): every cell of its Table 10 and every range in its text, computed at full precision from the archived scoring
files and rounded once to two decimals. Written on 26 Nov 2026, after D24's reading.

The ratio rho is a model's k2 (or mean |l|) on the first study's saved int8 probe answers of B1 to B3, every token of the
three sets weighted alike, over the same on those of A1 to A3, along TK-57's main prefill path. Its interval: the 2.5th
and 97.5th percentiles of 10,000 draws of the 256 prompts (random.Random(20261027), each draw 256 calls of randrange(256),
prompts in sorted order of their ids, numerator and denominator from the same draw), as read_d24_same_path.py states it.
Also the ratio by position bucket and with every prompt weighted equally (per set, the mean over prompts of each prompt's
value; the mean of the three sets; B's over A's), as point values.

D24's four scorers (the untrained model, the first study's C1 to C3) are read from ~/Projects/mismatch-lab-results/tk57/
d24-desc/, and every value is first checked against the frozen reading's printed output (read_d24_same_path_output.txt,
four decimals); the replication's twelve step-44 models from ~/Projects/mismatch-lab-results/v3/ (post hoc, as in
v3_text_ratios_output.txt). Each per_prompt.json is checked against the SHA-256 its folder's corpus.json lists.
Usage (standard library only, from the repo root): python3 -I notes/readings_v2/paper_d24_numbers.py
"""
import glob
import hashlib
import json
import operator
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.expanduser("~/Projects/mismatch-lab-results")
D24 = [("untrained", "tk57/d24-desc/results/tk57-desc-untrained-3743877"), ("C1", "tk57/d24-desc/results/tk57-desc-tk51-C1-3743878"),
       ("C2", "tk57/d24-desc/results/tk57-desc-tk51-C2-3743901"), ("C3", "tk57/d24-desc/results/tk57-desc-tk51-C3-3743902")]
V3 = [("A", 1, "run03-S0C0-s11"), ("A", 2, "run06-S0C0-s12"), ("A", 3, "run11-S0C0-s13"),
      ("AT", 1, "run04-S0T0-s11"), ("AT", 2, "run08-S0T0-s12"), ("AT", 3, "run09-S0T0-s13"),
      ("B", 1, "run02-S2C0-s11"), ("B", 2, "run07-S2C0-s12"), ("B", 3, "run10-S2C0-s13"),
      ("C", 1, "run01-S2C1-s11"), ("C", 2, "run05-S2C1-s12"), ("C", 3, "run12-S2C1-s13")]
CACHES = ["int8", "bf16"]
STATS = ["k2", "mabs"]
COL = {"k2": (2, 2.0), "mabs": (1, 1.0)}
A_SETS, B_SETS = ["A1", "A2", "A3"], ["B1", "B2", "B3"]
BUCKETS = ["0", "1", "2", "3"]
SEED, NRES = 20261027, 10000


def files_of(folder):
    with open(os.path.join(folder, "corpus.json")) as f:
        listed = json.load(f)["files"]
    out = {}
    for cache in CACHES:
        for t in A_SETS + B_SETS:
            rel = "%s/%s/per_prompt.json" % (cache, t)
            with open(os.path.join(folder, rel), "rb") as f:
                raw = f.read()
            assert hashlib.sha256(raw).hexdigest() == listed[rel], (folder, rel)
            d = json.loads(raw)
            assert d["texts"] == t and d["cache"] == cache and d["mode"] == "prefill", (folder, rel)
            out[(cache, t)] = d["per_prompt"]
    return out


def totals(pps, pids, buckets=BUCKETS):
    out = [[0.0] * len(pids) for _ in range(3)]
    for pp in pps:
        for i, p in enumerate(pids):
            for b in buckets:
                r = pp[p][b]
                out[0][i] += r[0]
                out[1][i] += r[2]
                out[2][i] += r[3]
    return out


def dot(m, xs):
    return sum(map(operator.mul, m, xs))


def value(c, stat, m=None):
    j, div = COL[stat]
    if m is None:
        return sum(c[j]) / (div * sum(c[0]))
    return dot(m, c[j]) / (div * dot(m, c[0]))


def quantile(xs, q):
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def equal_prompt(pp, pids, stat):
    j, div = COL[stat]
    c = totals([pp], pids)
    vals = [c[j][k] / (div * c[0][k]) for k in range(len(pids)) if c[0][k]]
    return sum(vals) / len(vals)


def ratios(fs, pids, draws):
    """{(cache, stat): (point, lo, hi)}, {(bucket, stat): point} under int8, {(cache, stat): equal-prompt point}."""
    iv, bk, ep = {}, {}, {}
    for cache in CACHES:
        a = totals([fs[(cache, t)] for t in A_SETS], pids)
        b = totals([fs[(cache, t)] for t in B_SETS], pids)
        for stat in STATS:
            boot = [value(b, stat, m) / value(a, stat, m) for m in draws]
            iv[(cache, stat)] = (value(b, stat) / value(a, stat), quantile(boot, 0.025), quantile(boot, 0.975))
            ea = sum(equal_prompt(fs[(cache, t)], pids, stat) for t in A_SETS) / 3
            eb = sum(equal_prompt(fs[(cache, t)], pids, stat) for t in B_SETS) / 3
            ep[(cache, stat)] = eb / ea
    for bucket in BUCKETS:
        a = totals([fs[("int8", t)] for t in A_SETS], pids, [bucket])
        b = totals([fs[("int8", t)] for t in B_SETS], pids, [bucket])
        for stat in STATS:
            bk[(bucket, stat)] = value(b, stat) / value(a, stat)
    return iv, bk, ep


def reading_printed():
    text = open(os.path.join(HERE, "read_d24_same_path_output.txt")).read()
    got = {}
    for sec in re.split(r"^=== ", text, flags=re.M):
        m = re.match(r"T = (k2|mean \|l\|)\(s on B1 to B3 pooled\) / (?:k2|mean \|l\|)\(s on A1 to A3 pooled\), (int8|bf16)", sec)
        if m:
            stat = "k2" if m.group(1) == "k2" else "mabs"
            for mm in re.finditer(r"(untrained|C1|C2|C3)\s+T (\d\.\d{4}) \((\d\.\d{4}) to (\d\.\d{4})\)", sec):
                got[(mm.group(1), m.group(2), stat)] = tuple(mm.groups()[1:])
    return got


def f2(x):
    return "%.2f" % x


def cell(t):
    return "%s (%s to %s)" % (f2(t[0]), f2(t[1]), f2(t[2]))


def main():
    rng = random.Random(SEED)
    draws = None
    data = {}
    for label, rel in D24:
        data[("d24", label)] = files_of(os.path.join(RES, rel))
    for arm, block, run in V3:
        found = glob.glob(os.path.join(RES, "v3", run, "results", "tk57-v3-*-step44-*"))
        assert len(found) == 1, (run, found)
        data[("v3", arm, block)] = files_of(found[0])
    pids = sorted(data[("d24", "untrained")][("int8", "A1")])
    assert len(pids) == 256 and all(sorted(pp) == pids for fs in data.values() for pp in fs.values())
    draws = []
    for _ in range(NRES):
        m = [0] * len(pids)
        for _ in range(len(pids)):
            m[rng.randrange(len(pids))] += 1
        draws.append(m)
    out = {key: ratios(fs, pids, draws) for key, fs in data.items()}

    printed = reading_printed()
    n = 0
    for label, _ in D24:
        iv = out[("d24", label)][0]
        for cache in CACHES:
            for stat in STATS:
                want = printed[(label, cache, stat)]
                assert tuple("%.4f" % x for x in iv[(cache, stat)]) == want, (label, cache, stat, iv[(cache, stat)], want)
                n += 3
    print("== cross-check: %d of D24's printed values (points and limits) equal these at four decimals" % n)

    print("== Table 10, top (D24): cells as printed in the paper")
    for label, _ in D24:
        iv = out[("d24", label)][0]
        print("  table10 top: %s & %s \\\\" % (label, " & ".join(cell(iv[(c, s)]) for s in STATS for c in CACHES)))
    print("== Table 10, middle (D24, int8; point values, k2 / mean |l|)")
    names = {"0": "[0, 64)", "1": "[64, 256)", "2": "[256, 1024)", "3": "[1024, 4096)"}
    for bucket in BUCKETS:
        print("  table10 middle: %s & %s \\\\" % (names[bucket], " & ".join(
            "%s / %s" % (f2(out[("d24", l)][1][(bucket, "k2")]), f2(out[("d24", l)][1][(bucket, "mabs")])) for l, _ in D24)))
    for cache in CACHES:
        print("  table10 middle: equal-prompt, %s & %s \\\\" % (cache, " & ".join(
            "%s / %s" % (f2(out[("d24", l)][2][(cache, "k2")]), f2(out[("d24", l)][2][(cache, "mabs")])) for l, _ in D24)))
    print("== Table 10, bottom (post hoc: the replication's models at step 44)")
    for arm, block, _ in sorted(V3, key=lambda r: (r[1], ["A", "AT", "B", "C"].index(r[0]))):
        iv = out[("v3", arm, block)][0]
        print("  table10 bottom: %s, block %d & %s \\\\" % (arm, block, " & ".join(cell(iv[(c, s)]) for s in STATS for c in CACHES)))

    def span(keys, getter):
        vals = [getter(out[k]) for k in keys]
        return min(vals), max(vals)

    d24 = [("d24", l) for l, _ in D24]
    b8 = [("v3", "B", b) for b in (1, 2, 3)]
    nine = [("v3", a, b) for a in ("A", "AT", "C") for b in (1, 2, 3)]
    print("== ranges for the text (each extreme at full precision, then rounded once)")
    for name, keys in (("D24's four scorers", d24), ("the replication's 8-bit models", b8),
                       ("the replication's nine others", nine)):
        for cache in CACHES:
            for stat in STATS:
                p = span(keys, lambda r: r[0][(cache, stat)][0])
                lo = span(keys, lambda r: r[0][(cache, stat)][1])
                hi = span(keys, lambda r: r[0][(cache, stat)][2])
                print("  %-32s %-8s %-4s points %s to %s; lower limits %s to %s; upper limits %s to %s" % (
                    name, "k2" if stat == "k2" else "mean|l|", cache, f2(p[0]), f2(p[1]), f2(lo[0]), f2(lo[1]),
                    f2(hi[0]), f2(hi[1])))
        first = span(keys, lambda r: min(r[1][("0", "k2")], r[1][("0", "mabs")]))
        first_k2 = span(keys, lambda r: r[1][("0", "k2")])
        first_ma = span(keys, lambda r: r[1][("0", "mabs")])
        later_k2 = (min(min(out[k][1][(b, "k2")] for b in "123") for k in keys), max(max(out[k][1][(b, "k2")] for b in "123") for k in keys))
        later_ma = (min(min(out[k][1][(b, "mabs")] for b in "123") for k in keys), max(max(out[k][1][(b, "mabs")] for b in "123") for k in keys))
        ep = {(c, s): span(keys, lambda r, c=c, s=s: r[2][(c, s)]) for c in CACHES for s in STATS}
        print("  %-32s int8 by position: first 64 tokens k2 %s to %s, mean|l| %s to %s; later buckets k2 %s to %s, "
              "mean|l| %s to %s" % (name, f2(first_k2[0]), f2(first_k2[1]), f2(first_ma[0]), f2(first_ma[1]),
                                    f2(later_k2[0]), f2(later_k2[1]), f2(later_ma[0]), f2(later_ma[1])))
        print("  %-32s equal-prompt: k2 int8 %s to %s, k2 bf16 %s to %s, mean|l| int8 %s to %s, mean|l| bf16 %s to %s" % (
            name, *[f2(x) for c, s in (("int8", "k2"), ("bf16", "k2"), ("int8", "mabs"), ("bf16", "mabs")) for x in ep[(c, s)]]))
        assert first[0] > 0
    order = []
    for cache in CACHES:
        for stat in STATS:
            pts = {l: out[("d24", l)][0][(cache, stat)][0] for l, _ in D24}
            order.append("%s %s: highest %s, lowest %s" % ("k2" if stat == "k2" else "mean|l|", cache,
                                                         max(pts, key=pts.get), min(pts, key=pts.get)))
    print("  D24's four scorers, highest and lowest point value per column: %s" % "; ".join(order))
    for label, _ in D24:
        iv = out[("d24", label)][0]
        print("  D24 %-9s k2 int8 interval contains 1: %s; k2 bf16 interval above 1: %s; mean|l| intervals below 1: %s" % (
            label, iv[("int8", "k2")][1] <= 1 <= iv[("int8", "k2")][2], iv[("bf16", "k2")][1] > 1,
            all(iv[(c, "mabs")][2] < 1 for c in CACHES)))
    mab = [out[k][0][(c, "mabs")][0] for k in d24 for c in CACHES]
    print("  D24 mean|l| lower by %d to %d%% (1 minus the largest and the smallest point value)" % (
        round(100 * (1 - max(mab))), round(100 * (1 - min(mab)))))
    # The confirmatory reading's per-source description of P1's contrast (printed there to four decimals), rounded once.
    text = open(os.path.join(HERE, "read_tk56_output.txt")).read()
    block = text.split("per source, B - AT (log k2), mean over blocks:", 1)[1].split("concentration", 1)[0]
    src = dict(re.findall(r"^\s+(untrained_int8|A1|A2|A3|B1|B2|B3)\s+([-+]\d+\.\d{4}) \(blocks", block, re.M))
    assert len(src) == 7, src
    bad = [v for v in src.values() if v[-2:] == "50"]
    assert not bad, ("5 at the cut", bad)
    a = [float(src[t]) for t in A_SETS]
    b = [float(src[t]) for t in B_SETS]
    print("== the confirmatory reading's per-source B - AT in log k2 (means over blocks; printed to four decimals there)")
    print("  on A1 to A3's texts %+.2f to %+.2f; on B1 to B3's texts %+.2f to %+.2f" % (min(a), max(a), min(b), max(b)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
