#!/usr/bin/env python3
"""How much run time did the int8 KV cache save in training? A description, post hoc (paper v1.1, Setup and
Appendix G, "Speed"). Written on 21 Nov 2026 for paper v1.1.

For each int8 run (B1 to B3, C1 to C3) and each training step, the generation time is replaced by the time
the same tokens would have taken at the BF16 runs' speed, matched by answer length, and the change in the
run's total time is reported. The method:
  - a step's length is verl's response_length/mean, binned at 1,450, 1,650, ..., 2,450 tokens;
  - its speed is timing_per_token_ms/gen, generation milliseconds per generated token
    (= 1000 * timing_s/gen / (512 * response_length/mean));
  - A's speed in a bin is the mean over A1 to A3 of each run's mean over its steps in that bin, counting
    only runs with at least 2 steps there (q5b's arm line).
For an int8 step in bin b: counterfactual generation time = timing_s/gen * A(b) / timing_per_token_ms/gen.
A run's total time is the sum of timing_s/step over steps 1 to 44 (it includes the validation passes at
steps 10, 20, 30, 40 and 44, not the start-up). The gain is (counterfactual total - actual total) / actual.

A has fewer than 2 steps above 2,450 tokens (A2 has one), so that bin needs a fallback. Primary: carry A's
2,250 to 2,450 value forward, which understates A's time at longer answers and so the int8 gain.
Sensitivities: A2's single step there; and every bin's A value from all A steps pooled.

Usage (standard library only): python3 -I speed_gain.py [--self-test]
"""
import hashlib
import json
import os
import sys

ROOT = os.path.expanduser("~/Projects/mismatch-lab-results")
RUNS = {
    "A1": "v1/results/run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889",
    "A2": "v1/results/run-arm-S0C0-s1-b8192-cmp-rs2-3676626",
    "A3": "v1/results/run-arm-S0C0-s1-b8192-cmp-rs3-3677321",
    "B1": "v1/results/run-arm-S2C0-s1-b8192-cmp-rs1-3677310",
    "B2": "v1/results/run-arm-S2C0-s1-b8192-cmp-rs2-3677464",
    "B3": "v1/results/run-arm-S2C0-s1-b8192-cmp-rs3-3677475",
    "C1": "v2/cluster_copies/run-arm-S2C1-s1-b8192-cmp-rs1-3688056",
    "C2": "v2/cluster_copies/run-arm-S2C1-s1-b8192-cmp-rs2-3688074",
    "C3": "v2/cluster_copies/run-arm-S2C1-s1-b8192-cmp-rs3-3688092",
}
BINS = [(0, 1450), (1450, 1650), (1650, 1850), (1850, 2050), (2050, 2250), (2250, 2450), (2450, 99999)]
STEPS = range(1, 45)
LEN, MS, GEN, STEP = "response_length/mean", "timing_per_token_ms/gen", "timing_s/gen", "timing_s/step"


def load(label):
    d = os.path.join(ROOT, RUNS[label])
    if "v3" in d:
        raise RuntimeError("blind data")
    files = [f for f in os.listdir(d) if f.startswith("metrics-") and f.endswith(".jsonl")]
    assert len(files) == 1, (label, files)
    path = os.path.join(d, files[0])
    out = {}
    for line in open(path):
        if line.strip():
            rec = json.loads(line)
            out.setdefault(rec["step"], {}).update(rec["data"])
    return out, hashlib.sha256(open(path, "rb").read()).hexdigest()


def bin_of(length):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= length < hi:
            return i
    raise ValueError(length)


def a_speeds(runs, min_steps=2, pooled=False):
    """A's ms per generated token in each bin, or None where no A run has min_steps steps there."""
    speeds = []
    for i in range(len(BINS)):
        per_run, allv = [], []
        for r in runs:
            v = [r[s][MS] for s in STEPS if bin_of(r[s][LEN]) == i]
            allv += v
            if len(v) >= min_steps:
                per_run.append(sum(v) / len(v))
        if pooled:
            speeds.append(sum(allv) / len(allv) if allv else None)
        else:
            speeds.append(sum(per_run) / len(per_run) if per_run else None)
    return speeds


def fill_forward(speeds):
    out, last = [], None
    for v in speeds:
        last = v if v is not None else last
        out.append(last)
    return out


def gain(run, speeds):
    """(actual total s, counterfactual total s, gain as a share of the actual total, generation share)."""
    actual = sum(run[s][STEP] for s in STEPS)
    gen = sum(run[s][GEN] for s in STEPS)
    delta = sum(run[s][GEN] * (speeds[bin_of(run[s][LEN])] / run[s][MS] - 1.0) for s in STEPS)
    return actual, actual + delta, delta / actual, gen / actual


def self_test():
    a = {s: {LEN: 1000.0, MS: 0.3, GEN: 100.0, STEP: 200.0} for s in STEPS}
    b = {s: {LEN: 1000.0, MS: 0.25, GEN: 100.0, STEP: 200.0} for s in STEPS}
    sp = fill_forward(a_speeds([a, a, a]))
    act, cf, g, gs = gain(b, sp)
    # each step: generation 100 s at 0.25 ms; at A's 0.3 ms it would take 120 s, so +20 s of 200 s = 10%
    assert abs(g - 0.10) < 1e-12 and abs(gs - 0.5) < 1e-12, (g, gs)
    print("self-test passed")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    R, out = {}, []
    for label in RUNS:
        R[label], sha = load(label)
        out.append("%s %s sha256 %s" % (label, RUNS[label], sha))
    A = [R[l] for l in ("A1", "A2", "A3")]
    primary = a_speeds(A)
    out.append("")
    out.append("A's ms per generated token by bin (runs with >= 2 steps in the bin; None = no such run):")
    for (lo, hi), v in zip(BINS, primary):
        out.append("  %5d-%-5d %s" % (lo, hi, "%.4f" % v if v is not None else "None"))
    variants = [
        ("primary: top bin carries A's 2250-2450 value forward", fill_forward(primary)),
        ("sensitivity: top bin from A2's single step there", fill_forward(primary[:-1] + [a_speeds(A, min_steps=1)[-1]])),
        ("sensitivity: every bin from all A steps pooled", fill_forward(a_speeds(A, pooled=True))),
    ]
    results = {}
    for name, sp in variants:
        out.append("")
        out.append("== " + name + ": " + ", ".join("%.4f" % v for v in sp))
        for label in ("B1", "B2", "B3", "C1", "C2", "C3"):
            act, cf, g, gs = gain(R[label], sp)
            top = sum(1 for s in STEPS if bin_of(R[label][s][LEN]) == len(BINS) - 1)
            out.append("  %s actual %.2f h, at A's speed %.2f h: the int8 cache saved %+.2f%% of the run's time "
                       "(generation %.0f%% of it; %d of 44 steps above 2,450 tokens)" % (
                           label, act / 3600, cf / 3600, 100 * g, 100 * gs, top))
            results.setdefault(name, []).append(100 * g)
        v = results[name]
        out.append("  range over the six int8 runs: %+.2f%% to %+.2f%%" % (min(v), max(v)))
    p = results[variants[0][0]]
    out.append("")
    out.append("roundings for the paper (primary): the int8 cache saved about %.1f to %.1f%% of a run's time"
               % (min(p), max(p)))
    print("\n".join(out))


if __name__ == "__main__":
    main()
