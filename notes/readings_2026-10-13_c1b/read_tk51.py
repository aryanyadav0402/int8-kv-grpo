#!/usr/bin/env python3
"""Our reading of TK-51 (arm C = int8 KV cache + token-level TIS at cap 2) by D21's rule as amended
after a review (25 Oct 2026), written before any of C's outcome data. Standard library only.

The rule (D21, "amended after a review", item 3): for each measure, C-A and C-B with D19's pooled-SD
95% interval (t = 2.776, 4 df); B lies above A on all four measures.
  A's side:  C-B interval below 0 and C-A interval contains 0
  B's side:  C-A interval above 0 and C-B interval contains 0
  between:   C-B interval below 0 and C-A interval above 0
  beyond A:  C-A interval below 0;   beyond B: C-B interval above 0;   unclear: otherwise
Primary: log10 F8 (the weights) and alpha (the think direction). Secondary: mean greedy length at 8k, K3 slope
over steps 34-44 (log10 per 10 steps). Overall = the pair (weights, think direction): both A's side -> "kept C
with BF16 within 44 steps"; both B's side -> "did not stop the drift within 44 steps (not: correction cannot)";
otherwise the pair by name. Fewer than three complete runs on a primary measure: no reading.
The old "all three beyond a cut point" statements are printed as descriptions.

Definitions are v1's: E on the 4,999 problems without row 4656 and mean length over all 5,000 rows
(read_tk48.py); P = correct / 2048; F8, F16 = the probe summary's stats[primary]["k3"], with read_tk46.py's
identity checks; alpha from alpha.json at hidden_states[14] (read_tk49.py); the K3 slope as
read_review_8k.py part 4.

Usage: python3 -I read_tk51.py --runs C1,C2,C3 --e4 D,D,D --p4 ... --e8 ... --p8 ... --f8 ... --f16 ...
       [--models PATH,PATH,PATH --shas PREFIX,PREFIX,PREFIX] --metrics F,F,F --alpha ALPHA_JSON [--alpha-names C1,C2,C3]
"""
import argparse
import json
import math
import os

LEFT_OUT = 4656
T4 = 2.776
T_E, T_P = 0.0177, 0.0473
UNTRAINED_F8 = 4.511e-3
V1 = {  # v1's per-run values (read_tk48_output.txt, read_tk46_output.txt, read_tk49_output.txt, read_review_8k_output.txt)
    "A": dict(E4=[0.7522, 0.7560, 0.7564], E8=[0.7678, 0.7696, 0.7660], P4=[0.5752, 0.5947, 0.5640], P8=[0.6753, 0.6572, 0.6357],
              F8=[4.747e-3, 4.726e-3, 5.026e-3], alpha=[0.5428, 0.3586, 0.2666], len8=[1525, 1494, 1496], slope=[0.026, 0.019, 0.040]),
    "B": dict(E4=[0.7431, 0.7481, 0.7487], E8=[0.7822, 0.7936, 0.7728], P4=[0.5034, 0.5190, 0.5166], P8=[0.6099, 0.6489, 0.6396],
              F8=[2.781e-2, 2.639e-2, 1.126e-2], alpha=[0.8733, 0.8342, 1.0632], len8=[1941, 1923, 1692], slope=[0.443, 0.414, 0.244]),
}
OLD_CUTS = dict(F8=(7e-3, 1.0e-2), alpha=(0.543, 0.834), len8=(1525, 1692), slope=(0.10, 0.24))  # D21 before the amendment
PROBE_WANT = dict(rows=1024, n_prompts=256, samples=4, seed=42, temperature=1.0, max_tokens=4096)


def split(s):
    return [x for x in s.split(",")] if s else []


def safe(fn, *args):
    try:
        return fn(*args), None
    except Exception as e:  # a failed check makes the value "not available", never stops the reading
        return None, "%s: %s" % (type(e).__name__, e)


def scores(path):
    rows = []
    for n, line in enumerate(open(os.path.join(path, "scores.tsv"))):
        i, s, c, length, fin = line.rstrip("\n").split("\t")
        if not (int(i) == n and s in ("0.0", "1.0") and c in ("true", "false")):
            raise ValueError("bad scores row %d" % n)
        rows.append((int(float(s)), c == "true", int(length)))
    if len(rows) != 5000:
        raise ValueError("%d rows, not 5000" % len(rows))
    return rows


def acc(rows):
    keep = [i for i in range(len(rows)) if i != LEFT_OUT]
    return sum(rows[i][0] for i in keep) / len(keep)


def mean_len(rows):
    return sum(r[2] for r in rows) / len(rows)


def prate(path):
    s = json.load(open(os.path.join(path, "summary.json")))
    if not (s["n_prompts"] == 256 and s["samples_per_prompt"] == 8 and s["scored_samples"] == 2048):
        raise ValueError("pass-rate summary is not 256 x 8")
    return s["correct"] / 2048, s["n_clipped"] / 2048


def probe(path, kind, want_model=None, want_sha=None):
    """read_tk46.py's load() checks, for one probe folder; returns K3 or raises."""
    j = json.load(open(os.path.join(path, "analysis", "summary.json")))
    if len(j["configs"]) != 1:
        raise ValueError("more than one config")
    c = j["configs"][0]
    gen, st = c["generation"], c["stats"][c["primary"]]
    kv, backend = {"F8": ("int8_per_token_head", "TRITON_ATTN"), "F16": (None, "TRITON_ATTN")}[kind]
    problems = []
    if gen.get("kv_cache_dtype") != kv:
        problems.append("kv_cache_dtype %r, need %r" % (gen.get("kv_cache_dtype"), kv))
    if gen.get("attention_backend") != backend:
        problems.append("attention_backend %r, need %r" % (gen.get("attention_backend"), backend))
    if gen.get("dtype") != "bfloat16" or gen.get("quantization") is not None:
        problems.append("dtype %r, quantization %r" % (gen.get("dtype"), gen.get("quantization")))
    for k, v in PROBE_WANT.items():
        if gen.get(k) != v:
            problems.append("%s is %r, expected %r" % (k, gen.get(k), v))
    if st["tokens_omitted_nonfinite"] != 0 or st["sequences_finite"] != 1024:
        problems.append("non-finite tokens %s, finite sequences %s" % (st["tokens_omitted_nonfinite"], st["sequences_finite"]))
    env_path = os.path.join(path, "config_env.txt")
    lines = open(env_path).read().strip().splitlines() if os.path.exists(env_path) else []
    sha_path = os.path.join(path, "model_sha256.txt")
    sha = open(sha_path).read().split()[0] if os.path.exists(sha_path) and open(sha_path).read().split() else None
    if want_model:
        if not lines or lines[-1] != "MODEL=" + want_model:
            problems.append("config_env.txt's last line is %r, not MODEL=%s" % (lines[-1] if lines else None, want_model))
        if gen.get("model") != want_model:
            problems.append("the generation manifest's model is %s" % gen.get("model"))
    if want_sha and not (sha and sha.startswith(want_sha)):
        problems.append("model_sha256.txt is %r, expected to start with %s" % (sha, want_sha))
    if problems:
        raise ValueError("; ".join(problems))
    return st["k3"], gen.get("model"), sha


def k3_series(path):
    vals = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            d = r.get("data", r)
            if "rollout_corr/k3_kl" in d:
                vals[int(r["step"])] = d["rollout_corr/k3_kl"]
    return vals


def slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def pooled(c, ref):
    mc, mr = sum(c) / 3, sum(ref) / 3
    vc = sum((x - mc) ** 2 for x in c) / 2
    vr = sum((x - mr) ** 2 for x in ref) / 2
    se = math.sqrt((vc + vr) / 2) * math.sqrt(2 / 3)
    d = mc - mr
    return d, d - T4 * se, d + T4 * se, sum(1 for x in c for y in ref if x > y), sum(1 for x in c for y in ref if x < y)


def classify(c, a, b):
    _, ca_lo, ca_hi, _, _ = pooled(c, a)
    _, cb_lo, cb_hi, _, _ = pooled(c, b)
    ca_contains, cb_contains = ca_lo <= 0 <= ca_hi, cb_lo <= 0 <= cb_hi
    if ca_hi < 0:
        return "beyond A"
    if cb_lo > 0:
        return "beyond B"
    if cb_hi < 0 and ca_contains:
        return "A's side"
    if ca_lo > 0 and cb_contains:
        return "B's side"
    if cb_hi < 0 and ca_lo > 0:
        return "between"
    return "unclear"


def old_side(values, key):
    lo, hi = OLD_CUTS[key]
    if all(v <= lo for v in values):
        return "all three at or below %s" % lo
    if all(v >= hi for v in values):
        return "all three at or above %s" % hi
    return "neither"


def main():
    ap = argparse.ArgumentParser()
    for k in ("runs", "e4", "p4", "e8", "p8", "f8", "f16", "models", "shas", "metrics", "alpha", "alpha_names"):
        ap.add_argument("--" + k.replace("_", "-"), default="")
    a = ap.parse_args()
    runs = split(a.runs) or ["C1", "C2", "C3"]
    models, shas = split(a.models), split(a.shas)
    C = {k: [None] * 3 for k in ("E4", "E8", "P4", "P8", "cut8", "len8", "F8", "F16", "alpha", "slope")}
    notes = []

    print("=== part 0: inputs and identity checks")
    for i, d in enumerate(split(a.e4)):
        r, err = safe(scores, d)
        C["E4"][i] = acc(r) if r else None
        if err: notes.append("E4 %s: %s" % (runs[i], err))
    for i, d in enumerate(split(a.e8)):
        r, err = safe(scores, d)
        if r: C["E8"][i], C["len8"][i] = acc(r), mean_len(r)
        if err: notes.append("E8 %s: %s" % (runs[i], err))
    for i, d in enumerate(split(a.p4)):
        r, err = safe(prate, d)
        if r: C["P4"][i] = r[0]
        if err: notes.append("P4 %s: %s" % (runs[i], err))
    for i, d in enumerate(split(a.p8)):
        r, err = safe(prate, d)
        if r: C["P8"][i], C["cut8"][i] = r
        if err: notes.append("P8 %s: %s" % (runs[i], err))
    for key, arg in (("F8", a.f8), ("F16", a.f16)):
        for i, d in enumerate(split(arg)):
            r, err = safe(probe, d, key, models[i] if i < len(models) else None, shas[i] if i < len(shas) else None)
            if r:
                C[key][i] = r[0]
                print("   %s %s: model %s, sha %s" % (key, runs[i], r[1], (r[2] or "-")[:12]))
            if err: notes.append("%s %s: %s" % (key, runs[i], err))
    for i, f in enumerate(split(a.metrics)):
        v, err = safe(k3_series, f)
        if v:
            steps = list(range(34, 45))
            if all(s in v for s in steps):
                C["slope"][i] = 10 * slope(steps, [math.log10(v[s]) for s in steps])
            print("   %s K3: step 1 %s, step 44 %s, steps present %d" % (runs[i], v.get(1), v.get(44), len(v)))
        if err: notes.append("metrics %s: %s" % (runs[i], err))
    if a.alpha:
        j, err = safe(lambda p: json.load(open(p)), a.alpha)
        if j:
            names = split(a.alpha_names) or runs
            m = j.get("models", {})
            for i, n in enumerate(names):
                C["alpha"][i] = (m.get(n) or {}).get("alpha")
            print("   alpha file: primary %s; untrained alpha %s (must be 0)" % (j.get("primary_hidden_state"), (m.get("untrained") or {}).get("alpha")))
        if err: notes.append("alpha: %s" % err)
    for n in notes:
        print("   NOT AVAILABLE: " + n)
    for k, v in C.items():
        print("   %-6s %s" % (k, "  ".join("-" if x is None else ("%.4g" % x) for x in v)))

    print("\n=== part 1: D21's reading (amended interval rule)")
    verdict = {}
    for label, key, log in (("weights, log10 F8 (primary)", "F8", True), ("think direction, alpha (primary)", "alpha", False),
                            ("length at 8k (secondary)", "len8", False), ("K3 slope, steps 34-44 (secondary)", "slope", False)):
        vals = C[key]
        if any(x is None for x in vals):
            verdict[key] = "no reading (fewer than three complete runs)"
            print("   %-36s %s" % (label, verdict[key]))
            continue
        f = (lambda xs: [math.log10(x) for x in xs]) if log else (lambda xs: xs)
        c, aa, bb = f(vals), f(V1["A"][key]), f(V1["B"][key])
        verdict[key] = classify(c, aa, bb)
        ca, cb = pooled(c, aa), pooled(c, bb)
        print("   %-36s C-A %+.4g (%+.4g to %+.4g), C-B %+.4g (%+.4g to %+.4g) -> %s" % (
            label, ca[0], ca[1], ca[2], cb[0], cb[1], cb[2], verdict[key].upper()))
        print("   %-36s (description: %s; C %s)" % ("", old_side(vals, key), " ".join("%.4g" % x for x in vals)))
    w, t = verdict["F8"], verdict["alpha"]
    if "no reading" in w or "no reading" in t:
        overall = "NO READING (a primary measure lacks three complete runs)"
    elif w == "A's side" and t == "A's side":
        overall = "TOKEN-LEVEL TIS AT CAP 2 KEPT C WITH BF16 WITHIN 44 STEPS"
    elif w == "B's side" and t == "B's side":
        overall = "TOKEN-LEVEL TIS AT CAP 2 DID NOT STOP THE DRIFT WITHIN 44 STEPS (not: correction cannot)"
    else:
        overall = "WEIGHTS %s, THINK DIRECTION %s (within 44 steps)" % (w.upper(), t.upper())
    print("   OVERALL: " + overall)
    if all(x is not None for x in C["F8"]):
        print("   F8 relative to the untrained model: " + ", ".join("%.2fx" % (x / UNTRAINED_F8) for x in C["F8"]))

    print("\n=== part 2: accuracy (description; pooled-SD 95% interval, t = 2.776, 4 df)")
    for key, T in (("E4", T_E), ("E8", T_E), ("P4", T_P), ("P8", T_P)):
        if any(x is None for x in C[key]):
            print("   %s: not available" % key)
            continue
        for ref in ("A", "B"):
            d, lo, hi, above, below = pooled(C[key], V1[ref][key])
            hurts = below == 9 and d <= -T
            print("   %s C-%s %+.2f pp (%+.2f to %+.2f); C above in %d of 9, below in %d of 9%s" % (
                key, ref, 100 * d, 100 * lo, 100 * hi, above, below, "; D19's 'hurts' test met" if hurts else ""))
    if all(x is not None for x in C["cut8"]):
        print("   sampled cut-off share at 8k: C " + ", ".join("%.1f%%" % (100 * x) for x in C["cut8"]) + " (A 4.2, 3.3, 2.1; B 14.1, 13.4, 13.6)")
    if all(x is not None for x in C["F16"]):
        print("   F16 (BF16 on Triton): C " + ", ".join("%.3e" % x for x in C["F16"]))

    print("\n=== part 3: our guesses (D21 as amended), scored")
    print("   weights: A's side 20%%, B's side 35%%, between 25%%, unclear or beyond 20%% -> %s" % w)
    print("   think direction: A's side 15%%, B's side 40%%, between 25%%, unclear or beyond 20%% -> %s" % t)
    print("   overall: both A's side 10%%, both B's side 30%% -> %s" % overall)


if __name__ == "__main__":
    main()
