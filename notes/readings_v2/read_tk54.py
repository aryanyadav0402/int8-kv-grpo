#!/usr/bin/env python3
"""Our reading of TK-54, the text-swap probe (D24, fixed at 12:18 GMT on 27 Oct 2026, before any swapped number).

Reads the swap job's per_prompt.json files (scorer x text set x cache, prefill mode) and the gates file.
W_k(s) = K3_orig(B_k) / K3_fix(s on B_k's tokens) under int8, for the 3 B text sets and the 4 scorers.
T(s) = K3_fix(s on B tokens pooled) / K3_fix(s on A tokens pooled).
Intervals: 10,000 bootstrap draws of the 256 prompts (seed 20261027); the same prompt ids for every file; numerator and
denominator from the same draw; conditional on these trained models.
S5: all 12 W lower bounds above 1.25, and still so with every replay denominator moved by +10% (lower / 1.1 > 1.25).
S6: all 12 W intervals inside [0.8, 1.25], also under +-10% (lower / 1.1 >= 0.8 and upper / 0.9 <= 1.25).
Otherwise "not resolved". Descriptions: T(s); W and T per position bucket and under BF16 on Triton; equal-prompt
versions; mean |l| and k2. K3 = expm1(l) - l with l = trainer - engine log-prob; a fixed-token discrepancy on swapped
tokens, not a KL.
Standard library only.
Usage: python3 -I notes/readings_v2/read_tk54.py --gates GATES.json PER_PROMPT.json [...]
       python3 -I notes/readings_v2/read_tk54.py --self-test DIR
"""
import argparse
import json
import math
import os
import random
import sys

SEED = 20261027
NRES = 10000
SCORERS = ["untrained", "C1", "C2", "C3"]
A_SETS, B_SETS = ["A1", "A2", "A3"], ["B1", "B2", "B3"]
BUCKETS = ["0", "1", "2", "3"]
BUCKET_NAMES = ["[0,64)", "[64,256)", "[256,1024)", "[1024,4096)"]


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None and not math.isnan(x))
    i = q * (len(xs) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def ci(xs):
    return pct(xs, 0.025), pct(xs, 0.975)


def dot(m, xs):
    return sum(a * b for a, b in zip(m, xs))


def load(paths, prompts=None):
    files = {}
    for path in paths:
        d = json.load(open(path))
        key = (d["scorer"], d["texts"], d["cache"], d["mode"])
        assert key not in files, ("duplicate", key)
        files[key] = d
    pids = sorted(next(iter(files.values()))["per_prompt"])
    for key, d in files.items():
        assert sorted(d["per_prompt"]) == pids, ("prompt ids differ", key)
        assert sorted(d["recorded"]) == pids, ("recorded prompt ids differ", key)
    if prompts is not None:
        assert len(pids) == prompts, (len(pids), prompts)
    return files, pids


def columns(block, pids, buckets=BUCKETS):
    """Per-prompt totals over the given buckets: n, sum K3, sum |l|, sum l^2."""
    out = [[0.0] * len(pids) for _ in range(4)]
    for i, p in enumerate(pids):
        for b in buckets:
            row = block[p][b]
            for j in range(4):
                out[j][i] += row[j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates")
    ap.add_argument("--self-test")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if a.self_test:
        return self_test(a.self_test)
    if a.gates:
        # gates.json as TK-54's score_fixed_text.py writes it: {"checks": {name: {quantity, tolerance, passed}}, "passed": bool}
        g = json.load(open(a.gates))
        checks = g.get("checks", {})
        failed = [k for k, v in checks.items() if not v.get("passed")]
        print("gates: %d checks, failed: %s; top-level passed: %s" % (len(checks), failed or "none", g.get("passed")))
        if failed or g.get("passed") is not True or not checks:
            print("THE GATES DID NOT ALL PASS: no swapped number is read (D24).")
            return 1
    files, pids = load(a.files, prompts=256)
    read(files, pids)
    return 0


def read(files, pids):
    n = len(pids)
    need = [(s, t, c, "prefill") for s in SCORERS for t in A_SETS + B_SETS for c in ("int8", "bf16")]
    missing = [k for k in need if k not in files]
    assert not missing, ("missing files", missing)
    print("=== identity: %d files, %d prompts, every file has the same prompt ids" % (len(files), n))
    # recorded K3 of B_k on its own tokens must be the same in every scorer's file of that text set
    for t in A_SETS + B_SETS:
        tots = set()
        for s in SCORERS:
            rec = files[(s, t, "int8", "prefill")]["recorded"]
            c = columns(rec, pids)
            tots.add(round(sum(c[1]) / sum(c[0]), 12))
        assert len(tots) == 1, ("recorded K3 differs between scorers' files", t, tots)
    cols = {}
    for key, d in files.items():
        cols[key] = columns(d["per_prompt"], pids)
        cols[key + ("recorded",)] = columns(d["recorded"], pids)

    def k3(c, m=None):
        if m is None:
            return sum(c[1]) / sum(c[0])
        return dot(m, c[1]) / dot(m, c[0])

    rng = random.Random(SEED)
    draws = []
    for _ in range(NRES):
        m = [0] * n
        for _ in range(n):
            m[rng.randrange(n)] += 1
        draws.append(m)

    def orig(t):
        return cols[("untrained", t, "int8", "prefill", "recorded")]

    def W(t, s, cache="int8", m=None):
        return k3(orig(t), m) / k3(cols[(s, t, cache, "prefill")], m)

    print("\n=== W_k(s) = K3_orig(B_k) / K3_fix(s on B_k's tokens), int8 (95%, 10,000 draws of the prompts)")
    ws = {}
    for t in B_SETS:
        for s in SCORERS:
            point = W(t, s)
            boot = [W(t, s, m=m) for m in draws]
            lo, hi = ci(boot)
            ws[(t, s)] = (point, lo, hi)
            print("   %s scored by %-9s K3_orig %.4e  K3_fix %.4e  W %.3f (%.3f to %.3f)" % (
                t, s, k3(orig(t)), k3(cols[(s, t, "int8", "prefill")]), point, lo, hi))
    s5 = all(lo > 1.25 for _, lo, _ in ws.values())
    s5_robust = all(lo / 1.1 > 1.25 for _, lo, _ in ws.values())
    s6 = all(0.8 <= lo and hi <= 1.25 for _, lo, hi in ws.values())
    s6_robust = all(0.8 <= lo / 1.1 and hi / 0.9 <= 1.25 for _, lo, hi in ws.values())
    print("   S5 (all 12 lower bounds > 1.25): %s; with replay denominators +10%%: %s" % (s5, s5_robust))
    print("   S6 (all 12 intervals inside [0.8, 1.25]): %s; with replay denominators +-10%%: %s" % (s6, s6_robust))
    if s5 and s5_robust:
        verdict = "S5 made: on B's saved tokens, B's recorded rollout-trainer discrepancy exceeds each surviving scorer's replayed discrepancy"
    elif s6 and s6_robust:
        verdict = "S6 made: the surviving scorers reproduce B-level discrepancy on B's saved tokens within [0.8, 1.25] (this does not show that the tokens alone carry it)"
    else:
        verdict = "not resolved"
    print("   READING: " + verdict)

    print("\n=== descriptions")
    for cache in ("int8", "bf16"):
        print("   T(s) = K3_fix(s on B pooled) / K3_fix(s on A pooled), %s:" % cache)
        for s in SCORERS:
            def T(m=None):
                bn = sum(dot(m, cols[(s, t, cache, "prefill")][1]) if m else sum(cols[(s, t, cache, "prefill")][1]) for t in B_SETS)
                bd = sum(dot(m, cols[(s, t, cache, "prefill")][0]) if m else sum(cols[(s, t, cache, "prefill")][0]) for t in B_SETS)
                an = sum(dot(m, cols[(s, t, cache, "prefill")][1]) if m else sum(cols[(s, t, cache, "prefill")][1]) for t in A_SETS)
                ad = sum(dot(m, cols[(s, t, cache, "prefill")][0]) if m else sum(cols[(s, t, cache, "prefill")][0]) for t in A_SETS)
                return (bn / bd) / (an / ad)
            lo, hi = ci([T(m) for m in draws[:2000]])
            print("     %-9s T %.3f (%.3f to %.3f; 2,000 draws)" % (s, T(), lo, hi))
    print("   W under BF16 on Triton (K3_orig is the int8 one, so this mixes caches; a description):")
    for t in B_SETS:
        print("     %s: %s" % (t, ", ".join("%s %.3f" % (s, W(t, s, "bf16")) for s in SCORERS)))
    print("   W by position bucket, int8:")
    for bi, b in enumerate(BUCKETS):
        row = []
        for t in B_SETS:
            o = columns(files[("untrained", t, "int8", "prefill")]["recorded"], pids, [b])
            for s in SCORERS:
                f = columns(files[(s, t, "int8", "prefill")]["per_prompt"], pids, [b])
                row.append("%s/%s %.2f" % (t, s, (sum(o[1]) / sum(o[0])) / (sum(f[1]) / sum(f[0])) if sum(f[0]) and sum(o[0]) else float("nan")))
        print("     %-12s %s" % (BUCKET_NAMES[bi], "; ".join(row)))
    print("   equal-prompt W (each prompt's mean K3, then the mean over prompts), int8:")
    for t in B_SETS:
        o = orig(t)
        eo = sum(o[1][i] / o[0][i] for i in range(n) if o[0][i]) / sum(1 for i in range(n) if o[0][i])
        vals = []
        for s in SCORERS:
            f = cols[(s, t, "int8", "prefill")]
            ef = sum(f[1][i] / f[0][i] for i in range(n) if f[0][i]) / sum(1 for i in range(n) if f[0][i])
            vals.append("%s %.3f" % (s, eo / ef))
        print("     %s: %s" % (t, ", ".join(vals)))
    print("   mean |l| and k2 (mean l^2/2), int8, per scorer and text set:")
    for s in SCORERS:
        print("     %-9s %s" % (s, "; ".join("%s %.4f/%.2e" % (t, sum(cols[(s, t, "int8", "prefill")][2]) / sum(cols[(s, t, "int8", "prefill")][0]),
                                                                 sum(cols[(s, t, "int8", "prefill")][3]) / (2 * sum(cols[(s, t, "int8", "prefill")][0])))
                                             for t in A_SETS + B_SETS)))


def self_test(out_dir):
    """Synthetic files with planted effects: B's recorded K3 is 4x A's; the scorers see B's tokens at 1x A's level (S5),
    then at 4x (S6). Checks that the reading finds each, and that the identity checks catch a missing file."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(7)
    pids = ["p%03d" % i for i in range(256)]

    def block(level, noise=0.15):
        d = {}
        for p in pids:
            d[p] = {}
            for b in BUCKETS:
                nb = 200 + rng.randrange(400)
                k = level * nb * math.exp(rng.gauss(0, noise))
                d[p][b] = [nb, k, 3 * k, 2 * k]
        return d

    def write(case, b_scored_level):
        paths = []
        base = {t: block(0.005) for t in A_SETS}
        base.update({t: block(0.020) for t in B_SETS})
        for s in SCORERS:
            for t in A_SETS + B_SETS:
                for c in ("int8", "bf16"):
                    lvl = (0.005 if t in A_SETS else b_scored_level) * (1.0 if c == "int8" else 0.1)
                    path = os.path.join(out_dir, "%s_%s_%s_%s.json" % (case, s, t, c))
                    json.dump(dict(scorer=s, texts=t, cache=c, mode="prefill", per_prompt=block(lvl), recorded=base[t]), open(path, "w"))
                    paths.append(path)
        return paths

    ok = True
    for case, level, want in (("s5", 0.005, "S5 made"), ("s6", 0.020, "S6 made")):
        paths = write(case, level)
        files, got_pids = load(paths, prompts=256)
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            read(files, got_pids)
        text = buf.getvalue()
        line = [l for l in text.splitlines() if "READING" in l][0]
        print("self-test %s: %s" % (case, line.strip()))
        ok &= want in line
    paths = write("missing", 0.005)
    files, got_pids = load(paths[1:], prompts=256)
    try:
        read(files, got_pids)
        ok = False
        print("self-test missing: NOT caught")
    except AssertionError:
        print("self-test missing: caught")
    print("SELF_TEST_PASSED" if ok else "SELF_TEST_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
