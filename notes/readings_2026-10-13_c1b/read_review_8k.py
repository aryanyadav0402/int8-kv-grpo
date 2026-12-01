#!/usr/bin/env python3
"""Our check of a review of the TK-48 reading (15 Oct 2026).

Four questions, all on files already copied from the cluster (no new runs, nothing on the cluster):
1. E on the problems that every one of the six models finishes, at 4k and at 8k
   (removes the selection that "accuracy among finished answers" has when one arm is cut off more).
2. P on the prompts where no sample of any of the six models is cut off, at 4k and at 8k.
3. How much more B gains than A from the larger cap (each model's change from 4k to 8k), on E and P.
4. Is each run's training K3 still speeding up at the end? Slope of log10 K3 per 10 steps, by quarter.

All of this is post hoc: none of it was fixed before the data. The intervals use D19's pooled SD
with t = 2.776 (4 df), as the TK-48 reading did.

Usage: python3 -I read_review_8k.py COPIES   (standard library only)
"""
import json
import math
import os
import sys

T4 = 2.776
EXCLUDED = {4656}
MODELS = ["A1", "A2", "A3", "B1", "B2", "B3"]

E4K = {
    "A1": "c0_read/baseline-a1-math5000-3676531",
    "A2": "c1a/results/baseline-S0C0-cmp-rs2-math5000-3676628",
    "A3": "a3/results/baseline-S0C0-cmp-rs3-math5000-3677323",
    "B1": "b1/results/baseline-S2C0-cmp-rs1-math5000-3677312",
    "B2": "b2/results/baseline-S2C0-cmp-rs2-math5000-3677466",
    "B3": "b3/results/baseline-S2C0-cmp-rs3-math5000-3677477",
}
E8K = {m: "tk48/results/baseline-cap8k-%s-math5000-%s" % (m, j) for m, j in [
    ("A1", "3678457"), ("A2", "3678461"), ("A3", "3678465"),
    ("B1", "3678458"), ("B2", "3678462"), ("B3", "3678466")]}
P4K = {
    "A1": "c0_read/pass-rate-p-a1-3676535",
    "A2": "c1a/results/pass-rate-p-S0C0-cmp-rs2-3676629",
    "A3": "a3/results/pass-rate-p-S0C0-cmp-rs3-3677324",
    "B1": "b1/results/pass-rate-p-S2C0-cmp-rs1-3677313",
    "B2": "b2/results/pass-rate-p-S2C0-cmp-rs2-3677467",
    "B3": "b3/results/pass-rate-p-S2C0-cmp-rs3-3677478",
}
P8K = {m: "tk48/results/pass-rate-p8k-%s-%s" % (m, j) for m, j in [
    ("A1", "3678459"), ("A2", "3678463"), ("A3", "3678467"),
    ("B1", "3678460"), ("B2", "3678464"), ("B3", "3678468")]}
K3 = {  # the six files the figure was made from (make_figure_k3.py, 14 Oct)
    "A1": "tk26/run/run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889/metrics-3675889.jsonl",
    "A2": "c1a/results/run-arm-S0C0-s1-b8192-cmp-rs2-3676626/metrics-3676626.jsonl",
    "A3": "a3/results/run-arm-S0C0-s1-b8192-cmp-rs3-3677321/metrics-3677321.jsonl",
    "B1": "b1/results/run-arm-S2C0-s1-b8192-cmp-rs1-3677310/metrics-3677310.jsonl",
    "B2": "b2/results/run-arm-S2C0-s1-b8192-cmp-rs2-3677464/metrics-3677464.jsonl",
    "B3": "b3/results/run-arm-S2C0-s1-b8192-cmp-rs3-3677475/metrics-3677475.jsonl",
}


def read_scores(path):
    out = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) < 5 or not f[0].isdigit():
            continue
        idx = int(f[0])
        if idx in EXCLUDED:
            continue
        out[idx] = (float(f[1]), f[2] == "true")
    assert len(out) == 4999, (path, len(out))
    return out


def read_prompts(path):
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            out[r["row_index"]] = (r["k_correct"], r["n_clipped"])
    assert len(out) == 256, (path, len(out))
    return out


def arms(vals):
    a = [vals[m] for m in MODELS[:3]]
    b = [vals[m] for m in MODELS[3:]]
    ma, mb = sum(a) / 3, sum(b) / 3
    va = sum((x - ma) ** 2 for x in a) / 2
    vb = sum((x - mb) ** 2 for x in b) / 2
    se = math.sqrt((va + vb) / 2) * math.sqrt(2 / 3)
    d = mb - ma
    pairs = sum(1 for x in b for y in a if x > y)
    return "B-A %+.2f pp (%+.2f to %+.2f); B above A in %d of 9 pairs" % (
        100 * d, 100 * (d - T4 * se), 100 * (d + T4 * se), pairs)


def row(label, vals, fmt="%.4f", scale=1.0):
    return "   %-34s %s | %s" % (label, "  ".join(fmt % (scale * vals[m]) for m in MODELS), arms(vals))


def slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    resid = [y - (my + b * (x - mx)) for x, y in zip(xs, ys)]
    se = math.sqrt(sum(r * r for r in resid) / (n - 2) / sxx)
    return b, se


def main():
    s = sys.argv[1]
    print("models, left to right:", "  ".join(MODELS))

    print("\n=== 1. E (greedy, 4,999 problems): all problems, finished only, and the common finished set")
    for cap, src in (("4k", E4K), ("8k", E8K)):
        sc = {m: read_scores(os.path.join(s, src[m], "scores.tsv")) for m in MODELS}
        idx = sorted(sc["A1"])
        e = {m: sum(sc[m][i][0] for i in idx) / len(idx) for m in MODELS}
        cut = {m: sum(sc[m][i][1] for i in idx) / len(idx) for m in MODELS}
        fin = {m: [i for i in idx if not sc[m][i][1]] for m in MODELS}
        fin_acc = {m: sum(sc[m][i][0] for i in fin[m]) / len(fin[m]) for m in MODELS}
        common = [i for i in idx if not any(sc[m][i][1] for m in MODELS)]
        com_acc = {m: sum(sc[m][i][0] for i in common) / len(common) for m in MODELS}
        print(" cap %s" % cap)
        print(row("E, all 4,999 (cut off = wrong)", e))
        print(row("share cut off", cut, "%.3f "))
        print(row("right among its own finished", fin_acc))
        print(row("common finished set (n=%d)" % len(common), com_acc))

    print("\n=== 2. P (256 training prompts x 8 samples): all prompts, and the prompts no model cuts off")
    for cap, src in (("4k", P4K), ("8k", P8K)):
        pr = {m: read_prompts(os.path.join(s, src[m], "per_prompt.jsonl")) for m in MODELS}
        rows = sorted(pr["A1"])
        p = {m: sum(pr[m][r][0] for r in rows) / (8.0 * len(rows)) for m in MODELS}
        common = [r for r in rows if not any(pr[m][r][1] for m in MODELS)]
        pc = {m: sum(pr[m][r][0] for r in common) / (8.0 * len(common)) for m in MODELS}
        print(" cap %s" % cap)
        print(row("P, all 256 (cut off = wrong)", p))
        print(row("prompts no model cuts off (n=%d)" % len(common), pc))

    print("\n=== 3. each model's change from 4k to 8k (does B gain more from the larger cap?)")
    for name, src4, src8, kind in (("E", E4K, E8K, "e"), ("P", P4K, P8K, "p")):
        ch = {}
        for m in MODELS:
            if kind == "e":
                v4 = read_scores(os.path.join(s, src4[m], "scores.tsv"))
                v8 = read_scores(os.path.join(s, src8[m], "scores.tsv"))
                ch[m] = (sum(v[0] for v in v8.values()) - sum(v[0] for v in v4.values())) / 4999.0
            else:
                v4 = read_prompts(os.path.join(s, src4[m], "per_prompt.jsonl"))
                v8 = read_prompts(os.path.join(s, src8[m], "per_prompt.jsonl"))
                ch[m] = (sum(v[0] for v in v8.values()) - sum(v[0] for v in v4.values())) / 2048.0
        print(row("%s change, 8k minus 4k (pp)" % name, ch, "%+.2f", 100.0))

    print("\n=== 4. training K3 per run: mean by quarter, and slope of log10 K3 per 10 steps by quarter (+- 1 SE)")
    quarters = [(1, 11), (12, 22), (23, 33), (34, 44)]
    for m in MODELS:
        vals = {}
        for line in open(os.path.join(s, K3[m])):
            if line.strip():
                r = json.loads(line)
                if "rollout_corr/k3_kl" in r["data"]:
                    vals[int(r["step"])] = r["data"]["rollout_corr/k3_kl"]
        ks = [vals[t] for t in range(1, 45)]
        means = ["%.2e" % (sum(ks[a - 1:b]) / (b - a + 1)) for a, b in quarters]
        sl = []
        for a, b in quarters:
            bb, se = slope(list(range(a, b + 1)), [math.log10(v) for v in ks[a - 1:b]])
            sl.append("%+.3f+-%.3f" % (10 * bb, 10 * se))
        last = sum(ks[39:44]) / 5
        print("   %s  step1 %.2e | means %s | log slopes %s | steps 40-44 / 1-5: %.2fx"
              % (m, ks[0], " ".join(means), " ".join(sl), last / (sum(ks[0:5]) / 5)))


if __name__ == "__main__":
    main()
