#!/usr/bin/env python3
"""Our reading of TK-46: the offline probe on every final model (13 Oct 2026).

TK-44 probed one arm-B model and one arm-A model. TK-46 runs the same probe on all six final
models, with the 8-bit KV cache (F8) and under BF16 on the Triton backend (F16), and once on
B1 with the default backend. This script reads copies of each run's `analysis/summary.json`,
checks first that each run loaded the weights and used the engine it was meant to, and then
applies the reading TK-46 fixed on 13 Oct at 14:13, before A1's, A3's, B2's and B3's numbers
existed. Standard library only (Python 3.9). Nothing here is run by any job.

    python3 -I read_tk46.py DIR \
        --untrained int8=p1h-sail-int8kv-3673897 bf16=p1h-sail-bf16-triton-3673893 flash=p1h-sail-bf16-3673891 \
        --model A1,A,/disk/scratch/USER/mismatch-lab/models/A1-lr3e6,aa0c56d1cb6c,int8=p1t-a1-int8kv-JOB,bf16=p1t-a1-bf16-triton-JOB \
        --model B1,B,/disk/.../ckpt/S2C0-s1-b8192-cmp-rs1/global_step_44/actor/huggingface,d8a5b086f0fc,int8=p1t-b1-int8kv-3677491,bf16=p1t-b1-bf16-triton-3677493,flash=p1t-b1-bf16-flash-JOB \
        ... \
        [--metrics B1=PATH B2=PATH B3=PATH]

DIR holds the run folders copied from the cluster's results/phase1/. Each --model gives the
model's name, its arm (A or B), the exact folder its jobs must name in config_env.txt, the
first hex digits of its weight file's SHA-256 (from that model's greedy evaluation), and the
run folder of each probe. A run that isn't there yet is reported as missing and left out.
A run is read only if its config_env.txt ends with MODEL=<that folder>, its model_sha256.txt
starts with the given digits, and its engine settings are the ones its kind asks for.
--metrics gives an arm-B run's training metrics file, for K3 at steps 43 and 44 beside F8.
"""
import argparse
import json
import math
import os

HUB = "Qwen/Qwen3-1.7B"
# what each kind of probe must have used: (kv_cache_dtype, attention_backend)
KIND = {"int8": ("int8_per_token_head", "TRITON_ATTN"), "bf16": (None, "TRITON_ATTN"), "flash": (None, None)}
F8_HIGH, F8_LOW = 1.0e-2, 7e-3      # TK-44's lines, used again by TK-46
F16_HIGH, F16_LOW = 1.0e-3, 7e-4


def ess(logr, cap=None):
    w = [math.exp(max(-20.0, min(20.0, x))) for x in logr]
    if cap is not None:
        w = [min(x, cap) for x in w]
    s, s2 = math.fsum(w), math.fsum(x * x for x in w)
    return s * s / (len(w) * s2)


def pct(sorted_values, q):
    return sorted_values[int(q * (len(sorted_values) - 1))]


def read_text(path):
    return open(path).read() if os.path.exists(path) else None


def load(root, folder, kind, want_model, want_sha):
    """One probe run. want_model None means an untrained reference run (the hub model)."""
    d = os.path.join(root, folder)
    summary = os.path.join(d, "analysis", "summary.json")
    if not os.path.exists(summary):
        return dict(folder=folder, kind=kind, there=False, ok=False, problems=["not there yet (no analysis/summary.json)"])
    j = json.load(open(summary))
    assert len(j["configs"]) == 1, folder
    c = j["configs"][0]
    gen, st = c["generation"], c["stats"][c["primary"]]
    env = read_text(os.path.join(d, "config_env.txt")) or ""
    lines = env.strip().splitlines()
    env_model = next((l.split("=", 1)[1] for l in lines if l.startswith("MODEL=")), None)
    sha = read_text(os.path.join(d, "model_sha256.txt"))
    sha = sha.split()[0] if sha and sha.split() else None
    problems = []
    if want_model is None:
        if env_model not in (None, HUB):
            problems.append("expected the hub model, config_env.txt says MODEL=%s" % env_model)
        if gen.get("model") != HUB:
            problems.append("expected the hub model, the generation manifest says %s" % gen.get("model"))
    else:
        last = lines[-1] if lines else ""
        if last != "MODEL=" + want_model:
            problems.append("config_env.txt's last line is %r, not MODEL=%s" % (last, want_model))
        if not (sha and sha.startswith(want_sha)):
            problems.append("model_sha256.txt is %r, expected to start with %s" % (sha, want_sha))
        if gen.get("model") != want_model:
            problems.append("the generation manifest's model is %s" % gen.get("model"))
    kv, backend = KIND[kind]
    if gen.get("kv_cache_dtype") != kv:
        problems.append("kv_cache_dtype is %r, this kind of run needs %r" % (gen.get("kv_cache_dtype"), kv))
    if gen.get("attention_backend") != backend:
        problems.append("attention_backend is %r, this kind of run needs %r" % (gen.get("attention_backend"), backend))
    if gen.get("dtype") != "bfloat16" or gen.get("quantization") is not None:
        problems.append("dtype %r, quantization %r" % (gen.get("dtype"), gen.get("quantization")))
    want = dict(rows=1024, n_prompts=256, samples=4, seed=42, temperature=1.0, max_tokens=4096)
    for k, v in want.items():
        if gen.get(k) != v:
            problems.append("%s is %r, expected %r" % (k, gen.get(k), v))
    if st["tokens_omitted_nonfinite"] != 0 or st["sequences_finite"] != 1024:
        problems.append("non-finite tokens %s, finite sequences %s" % (st["tokens_omitted_nonfinite"], st["sequences_finite"]))
    return dict(folder=folder, kind=kind, there=True, ok=not problems, problems=problems, gen=gen, st=st,
                env_model=env_model, sha=sha, prompt=gen.get("prompt_sha256"))


def cls(value, high, low):
    if value is None:
        return "not read"
    if value >= high:
        return "more disturbed"
    if value <= low:
        return "as untrained"
    return "unclear"


def train_k3(path):
    """K3 at steps 43 and 44 of a training run, from its metrics file."""
    out = {}
    for line in open(path):
        line = line.strip()
        if line:
            r = json.loads(line)
            if int(r["step"]) in (43, 44):
                out[int(r["step"])] = r.get("data", r).get("rollout_corr/k3_kl")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--untrained", nargs="+", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--metrics", nargs="*", default=[])
    a = ap.parse_args()

    untrained = {}
    for item in a.untrained:
        kind, _, folder = item.partition("=")
        untrained[kind] = load(a.root, folder, kind, None, None)
    models = []
    for spec in a.model:
        parts = spec.split(",")
        name, arm, path, sha = parts[0], parts[1], parts[2], parts[3]
        runs = {}
        for p in parts[4:]:
            kind, _, folder = p.partition("=")
            runs[kind] = load(a.root, folder, kind, path, sha)
        models.append(dict(name=name, arm=arm, path=path, sha=sha, runs=runs))
    metrics = dict(item.split("=", 1) for item in a.metrics)

    print("=== part 1: did each run load the weights and use the engine it was meant to?")
    for kind, r in untrained.items():
        print("untrained %-6s %-34s %s" % (kind, r["folder"], "READ" if r["ok"] else "NOT READ: " + "; ".join(r["problems"])))
    for m in models:
        print("%s (arm %s): %s | weight hash must start with %s" % (m["name"], m["arm"], m["path"], m["sha"]))
        for kind, r in m["runs"].items():
            if not r["there"]:
                print("   %-6s %-34s %s" % (kind, r["folder"], r["problems"][0]))
                continue
            print("   %-6s %-34s MODEL line: %s | hash %s | kv_cache_dtype=%s attention_backend=%s | %s"
                  % (kind, r["folder"], "equal" if r["env_model"] == m["path"] else r["env_model"], (r["sha"] or "-")[:12],
                     r["gen"].get("kv_cache_dtype"), r["gen"].get("attention_backend"),
                     "READ" if r["ok"] else "NOT READ: " + "; ".join(r["problems"])))
    everything = list(untrained.values()) + [r for m in models for r in m["runs"].values()]
    good = [r for r in everything if r["ok"]]
    print("runs read: %d of %d named (%d not there yet); all took their prompts from the same file: %s"
          % (len(good), len(everything), sum(1 for r in everything if not r["there"]), len(set(r["prompt"] for r in good)) == 1))
    print()

    print("=== part 2: the job's numbers (trainer log-prob minus writer log-prob of the sampled token)")
    print("%-14s %5s %9s %9s %8s %8s %10s %10s %9s %7s %7s %8s %6s   %s"
          % ("run", "seqs", "tokens", "mean|d|", "p99|d|", "max|d|", "k1", "k3", "tok>2x", "ESSraw", "ESS C2", "mean len", "at cap", "our recount of k1 and ESS equal"))

    def row(label, r):
        s = r["st"]
        v, L = s["seq_log_ratio_values"], s["sequence_lengths"]
        same = (len(v) == len(L) == s["sequences_finite"] and sum(L) == s["tokens_total"]
                and abs(-math.fsum(v) / sum(L) - s["k1"]) < 1e-9 * max(1.0, abs(s["k1"])) + 1e-12
                and all(abs(x - y) < 1e-9 for x, y in ((ess(v), s["seq_ess_raw"]), (ess(v, 2), s["seq_ess_C2"]), (ess(v, 4), s["seq_ess_C4"]))))
        print("%-14s %5d %9d %9.5f %8.4f %8.3f %10.3e %10.3e %9.2e %7.4f %7.4f %8.1f %6d   %s"
              % (label, s["sequences_finite"], s["tokens_total"], s["abs_diff_mean"], s["abs_diff_p99"], s["abs_diff_max"], s["k1"], s["k3"],
                 s["token_tis_trunc_frac_C2"], s["seq_ess_raw"], s["seq_ess_C2"], sum(L) / len(L), sum(1 for n in L if n >= 4096), same))

    for kind, r in untrained.items():
        if r["ok"]:
            row("untrained/" + kind, r)
    for m in models:
        for kind, r in m["runs"].items():
            if r["ok"]:
                row(m["name"] + "/" + kind, r)
    print()

    def k3(r):
        return r["st"]["k3"] if r and r["ok"] else None

    u8, u16, uf = k3(untrained.get("int8")), k3(untrained.get("bf16")), k3(untrained.get("flash"))
    print("=== part 3: TK-46's reading (lines fixed on 13 Oct at 14:13; B1's and A2's F8 were known then)")
    print("F8 = K3 with the 8-bit cache; untrained %s. F16 = K3 under BF16 on Triton; untrained %s. Default backend, untrained: %s."
          % tuple("%.3e" % x if x else "-" for x in (u8, u16, uf)))
    print("%-5s %-4s %11s %7s %-15s %11s %7s %-15s   %s"
          % ("model", "arm", "F8", "x untr", "", "F16", "x untr", "", "K3 in training at steps 43 and 44 (arm B)"))
    table = {}
    for m in models:
        f8, f16 = k3(m["runs"].get("int8")), k3(m["runs"].get("bf16"))
        table[m["name"]] = (m["arm"], f8, f16)
        tk = ""
        if m["name"] in metrics and os.path.exists(metrics[m["name"]]):
            t = train_k3(metrics[m["name"]])
            tk = ", ".join("%.2e" % t[s] for s in sorted(t) if t[s] is not None)
        print("%-5s %-4s %11s %7s %-15s %11s %7s %-15s   %s"
              % (m["name"], m["arm"],
                 "%.3e" % f8 if f8 else "-", "%.2f" % (f8 / u8) if f8 and u8 else "-", cls(f8, F8_HIGH, F8_LOW),
                 "%.3e" % f16 if f16 else "-", "%.2f" % (f16 / u16) if f16 and u16 else "-", cls(f16, F16_HIGH, F16_LOW), tk))

    def arm_rule(label, idx, high, low):
        a_vals = [(n, t[idx]) for n, t in table.items() if t[0] == "A"]
        b_vals = [(n, t[idx]) for n, t in table.items() if t[0] == "B"]
        have_a = [v for _, v in a_vals if v is not None]
        have_b = [v for _, v in b_vals if v is not None]
        counts = "arm B at %.0e or more: %d of %d read; arm A at %.0e or less: %d of %d read; arm A at %.0e or more: %d" % (
            high, sum(1 for v in have_b if v >= high), len(have_b), low, sum(1 for v in have_a if v <= low), len(have_a),
            high, sum(1 for v in have_a if v >= high))
        if len(have_a) < 3 or len(have_b) < 3 or len(a_vals) != 3 or len(b_vals) != 3:
            print("%s: %s. The rule needs three models read in each arm; so far %d and %d. No statement about the arms." % (label, counts, len(have_a), len(have_b)))
            return
        if all(v >= high for v in have_b) and all(v <= low for v in have_a):
            print("%s: %s. ALL THREE arm-B models are more disturbed and ALL THREE arm-A models are as untrained: the statement about the arms is made." % (label, counts))
        else:
            extra = " An arm-A model is at the high line or above: training with BF16 can do it too." if any(v >= high for v in have_a) else ""
            print("%s: %s. Not the one case the rule names: the six numbers are reported with these counts and NO statement about the arms is made.%s" % (label, counts, extra))

    arm_rule("F8, the 8-bit cache", 1, F8_HIGH, F8_LOW)
    arm_rule("F16, BF16 on Triton", 2, F16_HIGH, F16_LOW)
    for m in models:
        r = m["runs"].get("flash")
        if r is None:
            continue
        v = k3(r)
        if v is None:
            print("%s on the default backend: %s" % (m["name"], "; ".join(r["problems"])))
            continue
        what = ("shows on both BF16 backends" if v >= F16_HIGH else "belongs to the Triton backend with these weights" if v <= F16_LOW else "unclear")
        f16 = k3(m["runs"].get("bf16"))
        print("%s on the default backend: %.3e (on Triton %s; untrained on the default backend %s) -> %s"
              % (m["name"], v, "%.3e" % f16 if f16 else "-", "%.3e" % uf if uf else "-", what))
    print()

    print("=== part 4: our guesses (TK-46), scored where the number exists")
    def score(label, value, lo=None, hi=None, at_least=None):
        if value is None:
            print("   %-34s not there yet" % label)
        elif at_least is not None:
            print("   %-34s %.3e -> %s" % (label, value, "YES, at %.0e or more" % at_least if value >= at_least else "NO, below %.0e" % at_least))
        else:
            print("   %-34s %.3e -> %s" % (label, value, "inside %.0e to %.0e" % (lo, hi) if lo <= value <= hi else "OUTSIDE %.0e to %.0e" % (lo, hi)))
    t = table
    for n in ("A1", "A3"):
        if n in t: score("%s on F8, guess 4e-3 to 6e-3 (85%%)" % n, t[n][1], 4e-3, 6e-3)
    for n in ("B2", "B3"):
        if n in t: score("%s on F8 at 1e-2 or more (60%%)" % n, t[n][1], at_least=F8_HIGH)
    for n in ("A1", "A2", "A3"):
        if n in t: score("%s on F16, guess 4e-4 to 7e-4 (85%%)" % n, t[n][2], 4e-4, 7e-4)
    for n in ("B2", "B3"):
        if n in t: score("%s on F16 at 1e-3 or more (50%%)" % n, t[n][2], at_least=F16_HIGH)
    for m in models:
        if m["name"] == "B1" and "flash" in m["runs"]:
            score("B1, default backend, 1e-3 or more (70%)", k3(m["runs"]["flash"]), at_least=F16_HIGH)


if __name__ == "__main__":
    main()
