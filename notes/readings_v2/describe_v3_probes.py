#!/usr/bin/env python3
"""Per-model descriptions of the second study (D25, v3) for the paper, written on 26 Nov 2026, after the
confirmatory reading (read_tk56_output.txt) had run once. Descriptions only: nothing here is a statement of D25.

From the manifest the reading used (tk56_manifest.json), for each of the 12 step-44 models:
  F8 and F16  the probe's K3, read as read_tk56.probe_k3 reads it (analysis/summary.json, configs[0], its primary
              stats), with the first study's lines: F8 >= 1.0e-2 "more disturbed", <= 7e-3 "as untrained", else unclear;
              F16 >= 1.0e-3 and <= 7e-4 likewise (paper, Section 3.3); and the ratio to the untrained model's values
              there (F8 4.511e-3, F16 4.748e-4);
  alpha       alpha.json's plain key (BF16 cache, layer 14) with its 95% interval (ci95, 1,000 bootstrap resamples
              of the 200 texts, as in the paper's Section 3.4).
Usage (standard library only; on the cluster's head node): python3 -I describe_v3_probes.py MANIFEST.json
"""
import json
import os
import sys

UNTRAINED = {"F8": 4.511e-3, "F16": 4.748e-4}
LINES = {"F8": (1.0e-2, 7e-3), "F16": (1.0e-3, 7e-4)}
ARMS = ["A", "AT", "B", "C"]


def probe_k3(path):
    with open(os.path.join(path, "analysis", "summary.json")) as f:
        j = json.load(f)
    assert len(j["configs"]) == 1, path
    c = j["configs"][0]
    return c["stats"][c["primary"]]["k3"]


def line(name, v):
    hi, lo = LINES[name]
    return "more disturbed" if v >= hi else ("as untrained" if v <= lo else "unclear")


def main():
    with open(sys.argv[1]) as f:
        man = json.load(f)
    with open(man["alpha_json"]) as f:
        aj = json.load(f)
    alpha = aj["models"]
    print("alpha.json: bootstrap_resamples %s, bootstrap_seed %s, primary_hidden_state %s" % (
        aj["bootstrap_resamples"], aj["bootstrap_seed"], aj["primary_hidden_state"]))
    rows = []
    for key in sorted(man["models"], key=lambda k: (man["models"][k]["block"], ARMS.index(man["models"][k]["arm"]))):
        m = man["models"][key]
        f8, f16 = probe_k3(m["f8"]), probe_k3(m["f16"])
        a = alpha[m["alpha_key"]]
        rows.append((m["arm"], f8, f16))
        print("%-6s F8 %.4e (x%.2f, %s) | F16 %.4e (x%.2f, %s) | alpha %.3f (%.3f to %.3f)" % (
            key, f8, f8 / UNTRAINED["F8"], line("F8", f8), f16, f16 / UNTRAINED["F16"], line("F16", f16),
            a["alpha"], a["ci95"][0], a["ci95"][1]))
    for arm in ARMS:
        f8s = [r[1] for r in rows if r[0] == arm]
        f16s = [r[2] for r in rows if r[0] == arm]
        print("arm %-2s F8 %.4e to %.4e (x%.2f to x%.2f) | F16 %.4e to %.4e (x%.2f to x%.2f)" % (
            arm, min(f8s), max(f8s), min(f8s) / UNTRAINED["F8"], max(f8s) / UNTRAINED["F8"],
            min(f16s), max(f16s), min(f16s) / UNTRAINED["F16"], max(f16s) / UNTRAINED["F16"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
