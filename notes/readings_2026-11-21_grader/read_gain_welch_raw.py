#!/usr/bin/env python3
"""The gain from the 8k cap, B minus A, with Welch's interval, from raw counts (21 Nov 2026; for paper v1.1).

E: from predictions.jsonl (4,999 problems without row 4656), via read_grader_verdicts.py's R0.
P: from per_prompt.jsonl (k_correct of 8 samples, 256 prompts), as sampled_pass_rate.py wrote it.
Earlier Welch intervals used the paper's table values, rounded to 0.01 pp.

    python3 -I read_gain_welch_raw.py RESULTS_DIR      (e.g. ~/Projects/mismatch-lab-results/v1/results)
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_grader_verdicts import accuracies, tq  # noqa: E402

E4 = {"A1": "baseline-a1-math5000-3676531", "A2": "baseline-S0C0-cmp-rs2-math5000-3676628", "A3": "baseline-S0C0-cmp-rs3-math5000-3677323",
      "B1": "baseline-S2C0-cmp-rs1-math5000-3677312", "B2": "baseline-S2C0-cmp-rs2-math5000-3677466", "B3": "baseline-S2C0-cmp-rs3-math5000-3677477"}
E8 = {"A1": "baseline-cap8k-A1-math5000-3678457", "A2": "baseline-cap8k-A2-math5000-3678461", "A3": "baseline-cap8k-A3-math5000-3678465",
      "B1": "baseline-cap8k-B1-math5000-3678458", "B2": "baseline-cap8k-B2-math5000-3678462", "B3": "baseline-cap8k-B3-math5000-3678466"}
P4 = {"A1": "pass-rate-p-a1-3676535", "A2": "pass-rate-p-S0C0-cmp-rs2-3676629", "A3": "pass-rate-p-S0C0-cmp-rs3-3677324",
      "B1": "pass-rate-p-S2C0-cmp-rs1-3677313", "B2": "pass-rate-p-S2C0-cmp-rs2-3677467", "B3": "pass-rate-p-S2C0-cmp-rs3-3677478"}
P8 = {k: "pass-rate-p8k-%s-%s" % (k, j) for k, j in (("A1", "3678459"), ("A2", "3678463"), ("A3", "3678467"),
                                                      ("B1", "3678460"), ("B2", "3678464"), ("B3", "3678468"))}


def p_rate(folder):
    rows = [json.loads(l) for l in open(os.path.join(folder, "per_prompt.jsonl")) if l.strip()]
    s = json.load(open(os.path.join(folder, "summary.json")))
    n = s.get("samples_per_prompt", 8)
    assert len(rows) == 256, (folder, len(rows))
    return sum(r["k_correct"] for r in rows) / (len(rows) * n)


def welch(a, b):
    d = statistics.mean(b) - statistics.mean(a)
    va, vb = statistics.stdev(a) ** 2 / len(a), statistics.stdev(b) ** 2 / len(b)
    se = (va + vb) ** 0.5
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = tq(df)
    return d, df, d - t * se, d + t * se


def main(root):
    for label, d4, d8, fn in (("E", E4, E8, lambda f: accuracies(os.path.join(f, "predictions.jsonl"))["R0"]),
                              ("P", P4, P8, p_rate)):
        g = {k: 100 * (fn(os.path.join(root, d8[k])) - fn(os.path.join(root, d4[k]))) for k in d4}
        ga, gb = [g["A%d" % i] for i in (1, 2, 3)], [g["B%d" % i] for i in (1, 2, 3)]
        d, df, lo, hi = welch(ga, gb)
        print("%s gain from the 8k cap: A %s, B %s; B - A %+.2f pp (Welch, %.2f df, 95%% %+.2f to %+.2f)" % (
            label, [round(x, 2) for x in ga], [round(x, 2) for x in gb], d, df, lo, hi))


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]))
