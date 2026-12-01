#!/usr/bin/env python3
"""Our independent check of TK-54's gates (D24), from the gate job's per_prompt.json files (27 Oct 2026, before
any gate data). Recomputes the K3-based parts of G1, G3, G4 and G6 from the per-prompt sums:
  G1: each scorer on its own int8 texts, replayed K3 within 5% of the recorded K3 overall and 10% per position bucket;
  G3: the untrained model on its BF16-on-Triton texts, replayed K3 within 10% of 4.748e-4 (and of the recorded value);
  G4: a second pass (pass 2) within 2% of the first, per scorer, text set and cache;
  G6: on the "g6" subsets, prefill K3 within 5% of decode K3 overall and 10% per bucket, per scorer and A/B source.
The per-token parts (log-prob errors, G2's trainer error, G5's alignment) need the per-token parquets; they are read
from gates.json and reported, not recomputed. Standard library only.
Usage: python3 -I notes/readings_v2/check_tk54_gates.py GATE_DIR      (per_prompt*.json and gates.json inside)
       python3 -I notes/readings_v2/check_tk54_gates.py --self-test DIR
"""
import glob
import json
import math
import os
import random
import sys

OWN = {"untrained": "untrained_int8", "C1": "C1", "C2": "C2", "C3": "C3"}
SOURCES = ["A1", "A2", "A3", "B1", "B2", "B3"]
BUCKETS = ["0", "1", "2", "3"]


def k3(block, buckets=BUCKETS):
    n = sum(row[b][0] for row in block.values() for b in buckets)
    s = sum(row[b][1] for row in block.values() for b in buckets)
    return s / n if n else float("nan")


def rel(a, b):
    return abs(a / b - 1.0)


def check(folder):
    files = {}
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)):
        if os.path.basename(path) == "gates.json":
            continue
        d = json.load(open(path))
        if "per_prompt" not in d:
            continue
        key = (d["scorer"], d["texts"], d["cache"], d["mode"], d.get("pass", 1), d.get("subset"))
        assert key not in files, ("duplicate", key)
        files[key] = d
    results = {}
    lines = []
    ok_all = True

    def verdict(name, ok, text):
        nonlocal ok_all
        ok_all &= ok
        results[name] = ok
        lines.append("   %-34s %s  %s" % (name, "PASS" if ok else "FAIL", text))

    for s, t in OWN.items():
        f = files.get((s, t, "int8", "prefill", 1, None))
        if f is None:
            verdict("G1 %s" % s, False, "missing file")
            continue
        overall = rel(k3(f["per_prompt"]), k3(f["recorded"]))
        worst = max(rel(k3(f["per_prompt"], [b]), k3(f["recorded"], [b])) for b in BUCKETS)
        verdict("G1 %s (K3 replay vs recorded)" % s, overall <= 0.05 and worst <= 0.10,
                "overall %.2f%% (<= 5%%), worst bucket %.2f%% (<= 10%%); replay %.4e, recorded %.4e" % (
                    100 * overall, 100 * worst, k3(f["per_prompt"]), k3(f["recorded"])))
    f = files.get(("untrained", "untrained_bf16", "bf16", "prefill", 1, None))
    if f is None:
        verdict("G3 untrained BF16", False, "missing file")
    else:
        r1, r2 = rel(k3(f["per_prompt"]), 4.748e-4), rel(k3(f["per_prompt"]), k3(f["recorded"]))
        verdict("G3 untrained BF16 (vs 4.748e-4)", r1 <= 0.10 and r2 <= 0.10,
                "vs 4.748e-4 %.2f%%, vs recorded %.2f%% (each <= 10%%); replay %.4e" % (100 * r1, 100 * r2, k3(f["per_prompt"])))
    for key, f2 in sorted(files.items()):
        if key[4] != 2:
            continue
        f1 = files.get(key[:4] + (1, key[5]))
        name = "G4 %s on %s, %s" % (key[0], key[1], key[2])
        if f1 is None:
            verdict(name, False, "no first pass")
            continue
        r = rel(k3(f2["per_prompt"]), k3(f1["per_prompt"]))
        verdict(name, r <= 0.02, "second pass vs first %.3f%% (<= 2%%)" % (100 * r))
    for s in OWN:
        for src in SOURCES:
            pre = files.get((s, src, "int8", "prefill", 1, "g6"))
            dec = files.get((s, src, "int8", "decode", 1, "g6"))
            name = "G6 %s on %s" % (s, src)
            if pre is None or dec is None:
                verdict(name, False, "missing file")
                continue
            overall = rel(k3(pre["per_prompt"]), k3(dec["per_prompt"]))
            buckets = [b for b in BUCKETS if sum(row[b][0] for row in dec["per_prompt"].values())]
            worst = max(rel(k3(pre["per_prompt"], [b]), k3(dec["per_prompt"], [b])) for b in buckets)
            verdict(name, overall <= 0.05 and worst <= 0.10, "prefill vs decode overall %.2f%%, worst bucket %.2f%%; buckets with tokens %d of 4" % (
                100 * overall, 100 * worst, len(buckets)))
    g4_runs = sum(1 for k in files if k[4] == 2)
    expected_g4 = len(OWN) * 2
    verdict("G4 coverage", g4_runs >= expected_g4, "%d second passes (expected >= %d: every scorer, both caches)" % (g4_runs, expected_g4))
    return ok_all, results, lines


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        return self_test(sys.argv[2])
    folder = sys.argv[1]
    ok_all, results, lines = check(folder)
    print("=== our recomputation of TK-54's K3-based gates (%s)" % folder)
    print("\n".join(lines))
    print("   recomputed K3 gates: %s" % ("ALL PASS" if ok_all else "NOT ALL PASS"))
    gpath = os.path.join(folder, "gates.json")
    if os.path.exists(gpath):
        g = json.load(open(gpath))
        print("=== gates.json (the job's own verdicts; the per-token parts are taken from here)")
        for k, v in g.items():
            print("   %s: %s" % (k, json.dumps(v)[:240]))
    else:
        print("=== gates.json missing")
    return 0 if ok_all else 1


def self_test(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(3)

    def block(level):
        return {"p%03d" % i: {b: [100, level * 100 * math.exp(rng.gauss(0, 0.02)), 0, 0] for b in BUCKETS} for i in range(64)}

    def write(name, **d):
        json.dump(d, open(os.path.join(out_dir, name + ".json"), "w"))

    for s, t in OWN.items():
        rec = block(0.0045)
        write("g1_%s" % s, scorer=s, texts=t, cache="int8", mode="prefill", per_prompt=block(0.0045), recorded=rec)
        for c in ("int8", "bf16"):
            tt = t if c == "int8" else ("untrained_bf16" if s == "untrained" else t)
            if c == "bf16" and s != "untrained":
                write("g4b1_%s" % s, scorer=s, texts=tt, cache=c, mode="prefill", per_prompt=block(0.00047), recorded=block(0.00047))
            write("g4_%s_%s" % (s, c), scorer=s, texts=tt, cache=c, mode="prefill", per_prompt=block(0.0045 if c == "int8" else 0.0004748),
                  recorded=rec, **{"pass": 2})
        for src in SOURCES:
            lvl = 0.01
            write("g6p_%s_%s" % (s, src), scorer=s, texts=src, cache="int8", mode="prefill", per_prompt=block(lvl), recorded=block(lvl), subset="g6")
            write("g6d_%s_%s" % (s, src), scorer=s, texts=src, cache="int8", mode="decode", per_prompt=block(lvl), recorded=block(lvl), subset="g6")
    write("g3", scorer="untrained", texts="untrained_bf16", cache="bf16", mode="prefill", per_prompt=block(0.0004748), recorded=block(0.0004748))
    json.dump({"all_pass": True}, open(os.path.join(out_dir, "gates.json"), "w"))
    ok_all, results, lines = check(out_dir)
    good = ok_all
    # a planted failure: replay 8% above recorded for C2
    write("g1_C2", scorer="C2", texts="C2", cache="int8", mode="prefill", per_prompt=block(0.0045 * 1.08), recorded=block(0.0045))
    ok_bad, results_bad, _ = check(out_dir)
    caught = not ok_bad and not results_bad["G1 C2 (K3 replay vs recorded)"]
    print("self-test: clean set passes: %s; planted 8%% G1 failure caught: %s" % (good, caught))
    print("SELF_TEST_PASSED" if good and caught else "SELF_TEST_FAILED")
    return 0 if good and caught else 1


if __name__ == "__main__":
    sys.exit(main())
