#!/usr/bin/env python3
"""An independent recomputation of the numbers behind the confirmatory reading's statements (P1, R1, R5), written
on 25 Nov 2026 after read_tk56.py had run once (its output: read_tk56_output.txt). It is not part of the
pre-registered reading and changes none of it: it checks the frozen script's arithmetic against the files, written
separately from it (it does not import read_tk56.py) and from the description of D25 in that script's docstring.

From the manifest the reading used (tk56_manifest.json), for each of the 12 models:
  k2_fix(cache) = mean over the 7 sources of [sum of l^2 / (2 * n)] within the source (each source weighted equally,
                  tokens within a source), from <step-44 run>/<cache>/<source>/per_prompt.json, for int8 and bf16;
  mean|l|(int8) = the same with sum |l| / n;
  alpha         = alpha.json's models[<alpha_key>]["alpha"] (the plain key: BF16 cache, layer 14).
Then, paired by block (d_b for blocks 1 to 3; mean +- t(0.975, 2 df) * sd / sqrt(3)):
  P1 B - AT on log k2_fix(int8); its robustness on log mean|l|; the cache-specific difference; B - A;
  R1 B - AT and B - A on alpha; R5 C - B on alpha and on log k2_fix(int8); R2 AT - A on alpha and log k2_fix(int8).
Rows are [n, sum K3, sum |l|, sum l^2] per position bucket. No prompt is dropped (the reading drops none for these).
Usage (standard library only): python3 -I verify_tk56_reading.py MANIFEST.json
"""
import json
import math
import os
import sys

SOURCES = ["untrained_int8", "A1", "A2", "A3", "B1", "B2", "B3"]
T2 = 4.302652729911275  # t(0.975, 2 df)


def fixed(run, cache):
    k2, mabs = [], []
    for s in SOURCES:
        with open(os.path.join(run, cache, s, "per_prompt.json")) as f:
            d = json.load(f)
        assert d["texts"] == s, (run, cache, s, d["texts"])
        n = s_abs = s_l2 = 0.0
        for row in d["per_prompt"].values():
            for r in row.values():
                n += r[0]
                s_abs += r[2]
                s_l2 += r[3]
        k2.append(s_l2 / (2.0 * n))
        mabs.append(s_abs / n)
    return sum(k2) / len(k2), sum(mabs) / len(mabs)


def paired(ds):
    m = sum(ds) / len(ds)
    sd = math.sqrt(sum((d - m) ** 2 for d in ds) / (len(ds) - 1))
    h = T2 * sd / math.sqrt(len(ds))
    return m, m - h, m + h


def show(name, ds):
    m, lo, hi = paired(ds)
    made_pos = all(d > 0 for d in ds) and lo > 0
    made_neg = all(d < 0 for d in ds) and hi < 0
    print("  %-44s per block %s; mean %+.4f (95%%, 2 df: %+.4f to %+.4f)%s" % (
        name, ", ".join("%+.4f" % d for d in ds), m, lo, hi,
        "  all three > 0, interval above 0" if made_pos else ("  all three < 0, interval below 0" if made_neg else "")))


def main():
    with open(sys.argv[1]) as f:
        man = json.load(f)
    with open(man["alpha_json"]) as f:
        alpha_models = json.load(f)["models"]
    v = {}
    print("per model (step 44): k2_fix int8, k2_fix bf16, mean|l| int8, alpha")
    for key in sorted(man["models"], key=lambda k: (man["models"][k]["block"], man["models"][k]["arm"])):
        e = man["models"][key]
        k2_i, ma_i = fixed(e["fixed_text"]["44"], "int8")
        k2_b, _ = fixed(e["fixed_text"]["44"], "bf16")
        a = alpha_models[e["alpha_key"]]["alpha"]
        v[(e["arm"], e["block"])] = {"k2i": k2_i, "k2b": k2_b, "ma": ma_i, "alpha": a}
        print("  %-6s k2 int8 %.4e  bf16 %.4e  mean|l| int8 %.5f  alpha %.3f" % (key, k2_i, k2_b, ma_i, a))

    def d(x, y, f):
        return [f(v[(x, b)]) - f(v[(y, b)]) for b in (1, 2, 3)]

    lk2 = lambda r: math.log(r["k2i"])
    print("contrasts, paired by block")
    show("P1 B - AT, log k2_fix int8", d("B", "AT", lk2))
    show("P1 robustness B - AT, log mean|l| int8", d("B", "AT", lambda r: math.log(r["ma"])))
    show("cache-specific (B minus AT of log int8/bf16)",
         d("B", "AT", lambda r: math.log(r["k2i"]) - math.log(r["k2b"])))
    show("B - AT, log k2_fix bf16 (not in the reading)", d("B", "AT", lambda r: math.log(r["k2b"])))
    show("B - A, log k2_fix int8", d("B", "A", lk2))
    show("R1 B - AT, alpha", d("B", "AT", lambda r: r["alpha"]))
    show("R1 B - A, alpha", d("B", "A", lambda r: r["alpha"]))
    show("R2 AT - A, alpha", d("AT", "A", lambda r: r["alpha"]))
    show("R2 AT - A, log k2_fix int8", d("AT", "A", lk2))
    show("R5 C - B, alpha", d("C", "B", lambda r: r["alpha"]))
    show("R5 C - B, log k2_fix int8", d("C", "B", lk2))
    show("R5 C - AT, log k2_fix int8", d("C", "AT", lk2))
    show("R5 C - A, log k2_fix int8", d("C", "A", lk2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
