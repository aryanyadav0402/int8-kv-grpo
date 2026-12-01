#!/usr/bin/env python3
"""Our reading of D24's same-path question, as folded into TK-57 (the decision log, 29 Oct 2026 04:22 GMT, and
"TK-57 step 4", 21 Nov 14:37 GMT): are B's saved texts harder than A's for weights not trained with the int8 cache?
A description only, with no statement. Written on 21 Nov 2026, before any of its four scoring jobs had an output
(queued then: desc-untrained 3743877, desc-tk51-C1 3743878, desc-tk51-C2 3743901, desc-tk51-C3 3743902).

For each scorer s (the untrained Qwen3-1.7B, v1's C1, C2 and C3) and each cache (int8, and the BF16 control), both
on TK-57's main prefill path:
    T_k2(s)   = k2(s on B1 to B3's tokens pooled) / k2(s on A1 to A3's tokens pooled), with k2 = mean of l^2 / 2
    T_mabs(s) = the same with the mean |l|
"Pooled" weights every token of the three text sets alike, as D24 defined T. Intervals: percentiles of 10,000
bootstrap draws of the 256 prompts, seed 20261027, drawn as D24's reading drew them; the same prompt ids in every
draw for every scorer, cache and text set; numerator and denominator from the same draw; conditional on these texts
and weights.
Further descriptions, point values: T by position bucket, the equal-prompt T (each prompt's mean, then the mean over
prompts), and k2 and the mean |l| per scorer and text set.

Before any number of a scorer is read, its job must pass read_tk56.gate at step 44, the confirmatory reading's gate,
imported unchanged: exit code 0; corpus.json completed, with no error and not a smoke run; V1 passed for all seven
sources in both caches; G2 checked and passed; G5 zero; every per_prompt.json read with the SHA-256 that corpus.json
lists. A scorer that fails is reported and left out: "not read (check failed: ...)". Also checked here: each file's
scorer, texts, cache and mode fields; 256 prompt ids; the same ids in every file.

Seen before this was written: the scale test 3743560 (C1, with the superseded scorer), printed in a terminal
on 21 Nov at 14:10, showed C1's V3 summaries (reversed order, 128 sequences) on A1's and untrained_int8's texts and
C1's V1 numbers on the validation subset of untrained_int8. No number on a B text, and no main-path number on an A
text. 3743560 is a timing test and is never read here.

Usage: python3 -I notes/readings_v2/read_d24_same_path.py MANIFEST.json
           MANIFEST = {"untrained": RUN, "C1": RUN, "C2": RUN, "C3": RUN}, RUN = a TK-57 run folder
       python3 -I notes/readings_v2/read_d24_same_path.py --self-test DIR
Standard library only.
"""
import hashlib
import json
import math
import operator
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import read_tk56  # noqa: E402  (the confirmatory gate, unchanged)

SEED = 20261027
NRES = 10000
SCORERS = [("untrained", "untrained"), ("C1", "tk51-C1"), ("C2", "tk51-C2"), ("C3", "tk51-C3")]  # label, scorer field
CACHES = ["int8", "bf16"]
A_SETS, B_SETS = ["A1", "A2", "A3"], ["B1", "B2", "B3"]
BUCKETS = ["0", "1", "2", "3"]
BUCKET_NAMES = ["[0,64)", "[64,256)", "[256,1024)", "[1024,4096)"]
STATS = {"k2": (3, 2.0), "mabs": (2, 1.0)}  # index into a bucket row [n, sum K3, sum |l|, sum l^2], divisor per token
STAT_NAMES = {"k2": "k2", "mabs": "mean |l|"}


def pct(xs, q):
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def dot(m, xs):
    return sum(map(operator.mul, m, xs))


def draws(n, nres):
    """D24's draws: multiplicities of the n prompts, random.Random(SEED), n picks with randrange per draw."""
    rng = random.Random(SEED)
    out = []
    for _ in range(nres):
        m = [0] * n
        for _ in range(n):
            m[rng.randrange(n)] += 1
        out.append(m)
    return out


def columns(per_prompt, pids, buckets=BUCKETS):
    """Per-prompt totals over the given buckets: [n], [sum K3], [sum |l|], [sum l^2]."""
    out = [[0.0] * len(pids) for _ in range(4)]
    for i, p in enumerate(pids):
        row = per_prompt[p]
        for b in buckets:
            for j in range(4):
                out[j][i] += row[b][j]
    return out


def pooled(cols_list):
    """Sum per-prompt columns over text sets (pooling their tokens)."""
    return [[sum(c[j][i] for c in cols_list) for i in range(len(cols_list[0][0]))] for j in range(4)]


def ratio(b, a, stat, m=None):
    i, div = STATS[stat]
    if m is None:
        return (sum(b[i]) / (div * sum(b[0]))) / (sum(a[i]) / (div * sum(a[0])))
    return (dot(m, b[i]) / (div * dot(m, b[0]))) / (dot(m, a[i]) / (div * dot(m, a[0])))


def equal_prompt(c, stat):
    i, div = STATS[stat]
    vals = [c[i][k] / (div * c[0][k]) for k in range(len(c[0])) if c[0][k]]
    return sum(vals) / len(vals)


def load(run, label, field):
    """Gate one scorer's job; return (reasons, {(cache, source): per_prompt}) with the identity checks done."""
    reasons, paths = read_tk56.gate(run, "44")
    if reasons:
        return reasons, {}
    files = {}
    for cache in CACHES:
        for source, path in zip(read_tk56.SOURCES, paths[cache]):
            if source not in A_SETS + B_SETS:
                continue
            with open(path) as f:
                d = json.load(f)
            want = dict(scorer=field, texts=source, cache=cache, mode="prefill")
            got = {k: d.get(k) for k in want}
            assert got == want, ("per_prompt.json fields", label, path, got, want)
            files[(cache, source)] = d["per_prompt"]
    return [], files


def read(manifest, nres=NRES, out=print):
    """Print the reading; return {(label, cache, stat): (point, low, high)} for the scorers read."""
    out("=== D24's same-path question (a description; no statement), %d draws of the prompts, seed %d" % (nres, SEED))
    out("=== gates (read_tk56.gate at step 44)")
    data, results = {}, {}
    for label, field in SCORERS:
        run = manifest[label]
        reasons, files = load(run, label, field)
        if reasons:
            out("   %-9s not read (check failed: %s)" % (label, "; ".join(reasons)))
            continue
        out("   %-9s passed: %s" % (label, run))
        data[label] = files
    if not data:
        out("   no scorer passed its gate; nothing is read")
        return results
    pids = sorted(next(iter(next(iter(data.values())).values())))
    for label, files in data.items():
        for key, pp in files.items():
            assert sorted(pp) == pids, ("prompt ids differ", label, key)
    assert len(pids) == 256, ("prompt count", len(pids))
    out("   identity: %d scorers read, %d files each, %d prompts, the same ids in every file" % (
        len(data), len(CACHES) * 6, len(pids)))
    ms = draws(len(pids), nres)

    for stat in ("k2", "mabs"):
        for cache in CACHES:
            out("\n=== T = %s(s on B1 to B3 pooled) / %s(s on A1 to A3 pooled), %s (95%%, percentile)" % (
                STAT_NAMES[stat], STAT_NAMES[stat], cache))
            for label, _ in SCORERS:
                if label not in data:
                    out("   %-9s not read" % label)
                    continue
                files = data[label]
                a = pooled([columns(files[(cache, t)], pids) for t in A_SETS])
                b = pooled([columns(files[(cache, t)], pids) for t in B_SETS])
                point = ratio(b, a, stat)
                boot = [ratio(b, a, stat, m) for m in ms]
                lo, hi = pct(boot, 0.025), pct(boot, 0.975)
                results[(label, cache, stat)] = (point, lo, hi)
                out("   %-9s T %.4f (%.4f to %.4f)" % (label, point, lo, hi))

    out("\n=== descriptions (point values)")
    for stat in ("k2", "mabs"):
        out("   T by position bucket, %s, int8:" % STAT_NAMES[stat])
        for bi, bucket in enumerate(BUCKETS):
            row = []
            for label in data:
                files = data[label]
                a = pooled([columns(files[("int8", t)], pids, [bucket]) for t in A_SETS])
                b = pooled([columns(files[("int8", t)], pids, [bucket]) for t in B_SETS])
                row.append("%s %s" % (label, "%.4f" % ratio(b, a, stat) if sum(a[0]) and sum(b[0]) else "no tokens"))
            out("     %-12s %s" % (BUCKET_NAMES[bi], "; ".join(row)))
        for cache in CACHES:
            row = []
            for label in data:
                files = data[label]
                ea = sum(equal_prompt(columns(files[(cache, t)], pids), stat) for t in A_SETS) / len(A_SETS)
                eb = sum(equal_prompt(columns(files[(cache, t)], pids), stat) for t in B_SETS) / len(B_SETS)
                row.append("%s %.4f" % (label, eb / ea))
            out("   equal-prompt T (mean over the three sets of each set's equal-prompt %s), %s: %s" % (
                STAT_NAMES[stat], cache, "; ".join(row)))
    for cache in CACHES:
        out("   k2 / mean |l| per scorer and text set, %s:" % cache)
        for label in data:
            cells = []
            for t in A_SETS + B_SETS:
                c = columns(data[label][(cache, t)], pids)
                cells.append("%s %.3e/%.4f" % (t, sum(c[3]) / (2 * sum(c[0])), sum(c[2]) / sum(c[0])))
            out("     %-9s %s" % (label, "; ".join(cells)))
    return results


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        return self_test(sys.argv[2])
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 2
    with open(sys.argv[1]) as f:
        manifest = json.load(f)
    assert sorted(manifest) == sorted(label for label, _ in SCORERS), ("manifest keys", sorted(manifest))
    read(manifest)
    return 0


# ---------------------------------------------------------------------------------------------------------------
def _fake_run(root, name, field, value, exit_code="0", v1_ok=True, pids=None, wrong_field=False):
    """A TK-57 run folder that read_tk56.gate accepts, with per-prompt sums value(cache, source, prompt, bucket)."""
    run = os.path.join(root, name)
    os.makedirs(run)
    pids = pids or ["p%03d" % i for i in range(256)]
    files, g5 = {}, {}
    for cache in CACHES:
        g5[cache] = {}
        for source in read_tk56.SOURCES:
            folder = os.path.join(run, cache, source)
            os.makedirs(folder)
            pp = {p: {b: value(cache, source, k, int(b)) for b in BUCKETS} for k, p in enumerate(pids)}
            env = dict(scorer="wrong" if wrong_field else field, texts=source, cache=cache, mode="prefill",
                       per_prompt=pp, recorded=pp)
            path = os.path.join(folder, "per_prompt.json")
            with open(path, "w") as f:
                json.dump(env, f)
            with open(path, "rb") as f:
                files["/".join((cache, source, "per_prompt.json"))] = hashlib.sha256(f.read()).hexdigest()
            g5[cache][source] = {"differences": 0, "missing": 0, "nonfinite": 0}
    v1 = {c: {s: {"passed": v1_ok} for s in read_tk56.SOURCES} for c in CACHES}
    index = dict(completed=True, smoke=False, files=files, G5=g5, V1=v1, outputs={c: {} for c in CACHES},
                 G2=dict(status="checked", passed=True))
    with open(os.path.join(run, "corpus.json"), "w") as f:
        json.dump(index, f)
    with open(os.path.join(run, "exit_code.txt"), "w") as f:
        f.write(exit_code + "\n")
    return run


def self_test(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    failures = []
    quiet = lambda *a: None

    def row(n, k2, mabs):  # [n, sum K3, sum |l|, sum l^2] for n tokens with mean l^2/2 = k2 and mean |l| = mabs
        return [n, 0.0, mabs * n, 2 * k2 * n]

    # 1. B is exactly twice A for every prompt: T = 2 at every draw, for both statistics and caches.
    def double(cache, source, k, b):
        base = row(10 + (k % 7) + b, 1e-3 * (1 + k % 5), 0.02 * (1 + k % 3))
        return [base[0], 0.0, base[2] * (2 if source.startswith("B") else 1), base[3] * (2 if source.startswith("B") else 1)]
    root = os.path.join(out_dir, "case1")
    man = {label: _fake_run(root, label, field, double) for label, field in SCORERS}
    res = read(man, nres=200, out=quiet)
    if len(res) != 16 or any(abs(v - 2.0) > 1e-9 for t in res.values() for v in t):
        failures.append("case 1: T should be 2 with a degenerate interval, got %r" % sorted(set(
            round(v, 12) for t in res.values() for v in t)))

    # 2. A hand-computed ratio with unequal token counts: point T equals the pooled formula.
    def varied(cache, source, k, b):
        n = 5 + (k * 7 + b * 3) % 11
        scale = {"A1": 1.0, "A2": 1.5, "A3": 0.5, "B1": 3.0, "B2": 1.0, "B3": 2.0, "untrained_int8": 9.0}[source]
        return row(n * (2 if source == "B2" else 1), 1e-3 * scale * (1 + (k % 4)), 0.01 * scale)
    root = os.path.join(out_dir, "case2")
    man = {label: _fake_run(root, label, field, varied) for label, field in SCORERS}
    res = read(man, nres=50, out=quiet)
    pids = ["p%03d" % i for i in range(256)]
    tot = lambda sets, j: sum(varied("int8", s, k, int(b))[j] for s in sets for k in range(256) for b in BUCKETS)
    want = (tot(B_SETS, 3) / tot(B_SETS, 0)) / (tot(A_SETS, 3) / tot(A_SETS, 0))
    got = res[("C2", "int8", "k2")][0]
    if abs(got - want) > 1e-12 * want:
        failures.append("case 2: pooled T_k2 %r, expected %r" % (got, want))
    want_m = (tot(B_SETS, 2) / tot(B_SETS, 0)) / (tot(A_SETS, 2) / tot(A_SETS, 0))
    if abs(res[("untrained", "bf16", "mabs")][0] - want_m) > 1e-12 * want_m:
        failures.append("case 2: pooled T_mabs differs from the hand value")
    lo, hi = res[("C2", "int8", "k2")][1:]
    if not lo <= got <= hi:
        failures.append("case 2: point outside its interval (%r, %r, %r)" % (lo, got, hi))

    # 3. Gate failures leave a scorer out and the rest are read: exit code 1, and a V1 failure.
    root = os.path.join(out_dir, "case3")
    man = {label: _fake_run(root, label, field, double,
                            exit_code="1" if label == "C1" else "0", v1_ok=(label != "C3"))
           for label, field in SCORERS}
    lines = []
    res = read(man, nres=20, out=lines.append)
    read_labels = sorted(set(k[0] for k in res))
    if read_labels != ["C2", "untrained"]:
        failures.append("case 3: read %r, want C2 and untrained" % read_labels)
    if not any("C1" in l and "not read (check failed" in l and "exit_code" in l for l in lines):
        failures.append("case 3: C1's exit-code failure not reported")
    if not any("C3" in l and "not read (check failed" in l and "V1 not passed" in l for l in lines):
        failures.append("case 3: C3's V1 failure not reported")

    # 4. Identity: a wrong scorer field, and prompt ids that differ between scorers, are refused.
    for case, kwargs in (("case4a", dict(wrong_field=True)), ("case4b", dict(pids=["q%03d" % i for i in range(256)]))):
        root = os.path.join(out_dir, case)
        man = {label: _fake_run(root, label, field, double, **(kwargs if label == "C2" else {}))
               for label, field in SCORERS}
        try:
            read(man, nres=5, out=quiet)
            failures.append("%s: not refused" % case)
        except AssertionError:
            pass

    # 5. A tampered per_prompt.json fails the gate's SHA-256 check.
    root = os.path.join(out_dir, "case5")
    man = {label: _fake_run(root, label, field, double) for label, field in SCORERS}
    with open(os.path.join(man["untrained"], "int8", "B1", "per_prompt.json"), "a") as f:
        f.write(" ")
    lines = []
    res = read(man, nres=5, out=lines.append)
    if any(k[0] == "untrained" for k in res) or not any("SHA-256 differs" in l for l in lines):
        failures.append("case 5: a changed file was read")

    # 6. The draws are D24's: the first draw's first multiplicities are fixed by the seed.
    first = draws(256, 1)[0]
    if sum(first) != 256 or first != draws(256, 2)[0]:
        failures.append("case 6: draws not reproducible")

    for failure in failures:
        print("SELF_TEST_FAILED read_d24_same_path: %s" % failure)
    if failures:
        return 1
    print("SELF_TEST_PASSED read_d24_same_path: 6 cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
