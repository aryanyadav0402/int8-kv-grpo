#!/usr/bin/env python3
"""Our reading of TK-44: the offline mismatch of trained weights (13 Oct 2026).

Is B1's large K3 at the end of training a property of its weights, or of the engine after a
long run? Each run of the Phase 1 probe writes `analysis/summary.json`; this script reads
copies of them, checks first that each run really loaded the weights it was meant to, and
then applies the reading TK-44 fixed before the data. Standard library only (Python 3.9).

    python3 -I read_tk44.py DIR \
        --run untrained-bf16=p1h-sail-bf16-triton-3673893 \
        --run untrained-int8=p1h-sail-int8kv-3673897 \
        --run b1-int8=p1t-b1-int8kv-JOB,S2C0-s1-b8192-cmp-rs1,d8a5b086f0fc \
        --run a2-int8=p1t-a2-int8kv-JOB,S0C0-s1-b8192-cmp-rs2,3b0005a6bb44 \
        --run b1-bf16=p1t-b1-bf16-triton-JOB,S2C0-s1-b8192-cmp-rs1,d8a5b086f0fc \
        [--rejection DIR/rejection-prediction-JOB]

DIR holds the run folders copied from the cluster's results/phase1/. A run given with a
folder name and a hash prefix must name that folder in config_env.txt's MODEL line and have
a model_sha256.txt that starts with the prefix; otherwise it is NOT read (the review of the
launcher showed that a job which lost its MODEL would run the hub model and exit 0).
The labels b1-int8, a2-int8, b1-bf16, untrained-int8 and untrained-bf16 are the ones the
reading at the end looks for.
"""
import argparse
import json
import math
import os

EDGES = (0, 64, 256, 1024, 2048, 4096, 8192)
LOG2 = math.log(2.0)
HUB = "Qwen/Qwen3-1.7B"


def ess(logr, cap=None):
    w = [math.exp(max(-20.0, min(20.0, x))) for x in logr]
    if cap is not None:
        w = [min(x, cap) for x in w]
    s, s2 = math.fsum(w), math.fsum(x * x for x in w)
    return s * s / (len(w) * s2)


def read_text(path):
    return open(path).read() if os.path.exists(path) else None


def load(root, label, spec):
    parts = spec.split(",")
    folder = parts[0]
    want_model = parts[1] if len(parts) > 1 else None
    want_sha = parts[2] if len(parts) > 2 else None
    d = os.path.join(root, folder)
    problems = []
    summary = os.path.join(d, "analysis", "summary.json")
    if not os.path.exists(summary):
        return dict(label=label, folder=folder, ok=False, problems=["no analysis/summary.json (run missing or failed)"])
    j = json.load(open(summary))
    assert len(j["configs"]) == 1, label
    c = j["configs"][0]
    gen, st = c["generation"], c["stats"][c["primary"]]
    env = read_text(os.path.join(d, "config_env.txt")) or ""
    env_model = next((l.split("=", 1)[1] for l in env.splitlines() if l.startswith("MODEL=")), None)
    sha = read_text(os.path.join(d, "model_sha256.txt"))
    sha = sha.split()[0] if sha and sha.split() else None
    if want_model is None:
        # an untrained reference run: made before the MODEL line existed, or with MODEL unset
        if env_model not in (None, HUB):
            problems.append("expected the hub model, config_env.txt says MODEL=%s" % env_model)
        if gen.get("model") != HUB:
            problems.append("expected the hub model, the generation manifest says %s" % gen.get("model"))
    else:
        last = env.strip().splitlines()[-1] if env.strip() else ""
        if not (last.startswith("MODEL=") and want_model in last and last.endswith("/actor/huggingface")):
            problems.append("config_env.txt's last line is %r, not MODEL=<…%s…/actor/huggingface>" % (last, want_model))
        if not (sha and sha.startswith(want_sha)):
            problems.append("model_sha256.txt is %r, expected to start with %s" % (sha, want_sha))
        if gen.get("model") != env_model:
            problems.append("the generation manifest's model (%s) is not config_env.txt's" % gen.get("model"))
    return dict(label=label, folder=folder, ok=not problems, problems=problems, gen=gen, st=st, primary=c["primary"],
                env_model=env_model, sha=sha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--rejection", help="the analysis job's rejection-prediction file (optional; printed as part 6)")
    a = ap.parse_args()
    runs = []
    for item in a.run:
        label, _, spec = item.partition("=")
        runs.append(load(a.root, label, spec))

    print("=== part 1: did each run load the weights it was meant to?")
    for r in runs:
        if "gen" not in r:
            print("%-16s %s: %s" % (r["label"], r["folder"], "; ".join(r["problems"])))
            continue
        g = r["gen"]
        print("%-16s %s" % (r["label"], r["folder"]))
        print("%-16s   model in the generation manifest: %s" % ("", g.get("model")))
        print("%-16s   config_env.txt MODEL: %s | model_sha256.txt: %s" % ("", r["env_model"], (r["sha"] or "-")[:16]))
        print("%-16s   kv_cache_dtype=%s attention_backend=%s dtype=%s quantization=%s | rows=%s prompts=%s samples=%s seed=%s temperature=%s max_tokens=%s"
              % ("", g.get("kv_cache_dtype"), g.get("attention_backend"), g.get("dtype"), g.get("quantization"), g.get("rows"),
                 g.get("n_prompts"), g.get("samples"), g.get("seed"), g.get("temperature"), g.get("max_tokens")))
        print("%-16s   prompt file hash %s | %s" % ("", str(g.get("prompt_sha256"))[:16], "READ" if r["ok"] else "NOT READ: " + "; ".join(r["problems"])))
    good = [r for r in runs if r["ok"]]
    hashes = set(r["gen"].get("prompt_sha256") for r in good)
    print("the runs that are read took their prompts from the same file: %s" % (len(hashes) == 1))
    print("   (this is the dataset file's hash. That a saved folder's tokenizer renders the prompts as the hub model's does")
    print("    rests on TK-40: the same chat template file and the same largest prompt, 1,363 tokens.)")
    print()

    print("=== part 2: the job's numbers (primary comparison: trainer log-prob minus writer log-prob of the sampled token)")
    print("%-16s %5s %9s %6s %9s %8s %8s %10s %10s %9s %7s %7s %8s %6s"
          % ("run", "seqs", "tokens", "nonfin", "mean|d|", "p99|d|", "max|d|", "k1", "k3", "tok>2x", "ESSraw", "ESS C2", "mean len", "at cap"))
    for r in good:
        s = r["st"]
        L = s["sequence_lengths"]
        print("%-16s %5d %9d %6d %9.5f %8.4f %8.3f %10.3e %10.3e %9.2e %7.4f %7.4f %8.1f %6d"
              % (r["label"], s["sequences_finite"], s["tokens_total"], s["tokens_omitted_nonfinite"], s["abs_diff_mean"],
                 s["abs_diff_p99"], s["abs_diff_max"], s["k1"], s["k3"], s["token_tis_trunc_frac_C2"], s["seq_ess_raw"],
                 s["seq_ess_C2"], sum(L) / len(L), sum(1 for n in L if n >= g_max(r))))
    print()

    print("=== part 3: recomputed from the raw per-sequence lists")
    for r in good:
        s = r["st"]
        v, L = s["seq_log_ratio_values"], s["sequence_lengths"]
        assert len(v) == len(L) == s["sequences_finite"], r["label"]
        ok_ess = all(abs(x - y) < 1e-9 for x, y in ((ess(v), s["seq_ess_raw"]), (ess(v, 2), s["seq_ess_C2"]), (ess(v, 4), s["seq_ess_C4"])))
        k1 = -math.fsum(v) / sum(L) if s["tokens_omitted_nonfinite"] == 0 else None
        ok_k1 = k1 is not None and abs(k1 - s["k1"]) < 1e-9 * max(1.0, abs(s["k1"])) + 1e-12
        vs = sorted(v)
        print("%-16s ESS equal to the job's: %s | k1 from the sequence sums %s, equal: %s | sequences outside a 2x ratio %.1f%% | "
              "sequence log ratio: mean %.2f, median %.2f, 1st pct %.2f | sum of lengths %d vs tokens %d"
              % (r["label"], ok_ess, "-" if k1 is None else "%.4e" % k1, ok_k1,
                 100 * sum(1 for x in v if abs(x) > LOG2) / len(v), sum(v) / len(v), vs[len(vs) // 2], vs[int(0.01 * (len(vs) - 1))],
                 sum(L), s["tokens_total"]))
    print()

    print("=== part 3b: is it a few answers or all of them? k1 of each answer (its log ratio per token, sign turned), added after seeing the three results")
    print("%-16s %9s %9s %9s %9s %9s   %s" % ("run", "p01", "p10", "median", "p90", "p99", "answers above the untrained run's 99th / 90th percentile (same engine setting)"))
    per_seq = {}
    for r in good:
        s = r["st"]
        per_seq[r["label"]] = sorted(-x / n for x, n in zip(s["seq_log_ratio_values"], s["sequence_lengths"]))
    ref_of = {"b1-int8": "untrained-int8", "a2-int8": "untrained-int8", "b1-bf16": "untrained-bf16"}
    for r in good:
        q = per_seq[r["label"]]
        ref = per_seq.get(ref_of.get(r["label"]))
        note = "-"
        if ref:
            note = "%.1f%% / %.1f%%  (the untrained run's median %.2e, 90th %.2e, 99th %.2e)" % (
                100.0 * sum(1 for x in q if x > pct(ref, 0.99)) / len(q), 100.0 * sum(1 for x in q if x > pct(ref, 0.90)) / len(q),
                pct(ref, 0.5), pct(ref, 0.90), pct(ref, 0.99))
        print("%-16s %9.2e %9.2e %9.2e %9.2e %9.2e   %s" % (r["label"], pct(q, 0.01), pct(q, 0.10), pct(q, 0.5), pct(q, 0.90), pct(q, 0.99), note))
    print()

    print("=== part 4: mean |d| by token position, and by answer length (n, mean sequence log ratio per token)")
    for r in good:
        print("%-16s " % r["label"] + "  ".join("%s: %.5f" % (k, v) if v is not None else "%s: -" % k
                                                 for k, v in r["st"]["position_abs_diff_mean"].items()))
    for r in good:
        s = r["st"]
        v, L = s["seq_log_ratio_values"], s["sequence_lengths"]
        cells = []
        for lo, hi in zip(EDGES, EDGES[1:]):
            sel = [(x, n) for x, n in zip(v, L) if lo <= n < hi]
            cells.append("%d-%d: n=%d, k1 %.2e" % (lo, hi, len(sel), -sum(x for x, _ in sel) / sum(n for _, n in sel)) if sel
                         else "%d-%d: n=0" % (lo, hi))
        print("%-16s " % r["label"] + "  ".join(cells))
    print()

    print("=== part 5: TK-44's reading (fixed before the data)")
    by = {r["label"]: r for r in good}

    def k3(label):
        return by[label]["st"]["k3"] if label in by else None

    b1, a2, b1b, u8, ub = k3("b1-int8"), k3("a2-int8"), k3("b1-bf16"), k3("untrained-int8"), k3("untrained-bf16")
    if b1 is None:
        print("b1-int8 is not read: no reading.")
    else:
        if b1 >= 1.0e-2:
            verdict = "IN THE WEIGHTS (1.0e-2 or more): a fresh engine disagrees with the trainer on B1's weights as the training engine did at the end"
        elif b1 <= 7e-3:
            verdict = "IN THE LONG-RUNNING ENGINE (7e-3 or less): a fresh engine doesn't reproduce the large mismatch"
        else:
            verdict = "UNCLEAR (between 7e-3 and 1.0e-2)"
        print("K3 of B1's weights with the 8-bit cache: %.3e -> %s" % (b1, verdict))
        print("   in training, B1's steps 43 and 44 measured 2.02e-2 and 2.11e-2; our guess was 1.5e-2 to 3e-2: %s"
              % ("inside" if 1.5e-2 <= b1 <= 3e-2 else "OUTSIDE"))
        if u8:
            print("   untrained weights with the 8-bit cache: %.3e; B1's weights give %.2f times that" % (u8, b1 / u8))
    if b1b is not None:
        print("K3 of B1's weights under BF16 on the same backend: %.3e -> %s; our guess was 4e-4 to 7e-4: %s"
              % (b1b, "near 5e-4, clears the backend" if b1b < 1e-3 else "above 1e-3: the backend, or weights fragile under any rounding",
                 "inside" if 4e-4 <= b1b <= 7e-4 else "OUTSIDE"))
        if ub:
            print("   untrained weights under BF16 on the same backend: %.3e; B1's weights give %.2f times that" % (ub, b1b / ub))
    if a2 is not None:
        if a2 >= 1.0e-2:
            what = "1e-2 or more: any trained weights disagree more with the 8-bit cache"
        elif a2 <= 7e-3:
            what = "near the untrained value: it is B1's weights in particular that disagree more"
        else:
            what = "between: A2's weights disagree somewhat more than untrained ones"
        print("K3 of A2's weights with the 8-bit cache: %.3e -> %s; our guess was 4e-3 to 8e-3: %s"
              % (a2, what, "inside" if 4e-3 <= a2 <= 8e-3 else "OUTSIDE"))
        if b1:
            print("   B1's weights give %.2f times A2's under the same 8-bit cache" % (b1 / a2))

    if a.rejection:
        print()
        print("=== part 6: the analysis job's own per-answer numbers (predict_rejection.py on the cluster; a second script on the same scored files)")
        print("%-22s %5s %9s   %-44s %12s %12s   %s" % ("config", "seqs", "tokens", "K3 of each answer: mean / median / 90th / 99th", "outside 2x", "above the K3", "mean length rejected / kept (2x rule)"))
        for c in json.load(open(a.rejection))["configs"]:
            m = c["c3"]["mean_k3"]
            print("%-22s %5d %9d   %-44s %11.1f%% %11.1f%%   %.0f / %.0f"
                  % (c["config_id"], c["sequences"], c["tokens_finite"],
                     "%.2e / %.2e / %.2e / %.2e" % (m["mean"], m["p50"], m["p90"], m["p99"]),
                     100 * c["c2"]["rejection_rate"], 100 * c["c3"]["rejection_rate"],
                     c["c2"]["mean_length_rejected"], c["c2"]["mean_length_kept"]))
        print("   'outside 2x': answers whose whole-sequence ratio is outside a factor of 2. 'above the K3': answers the job's K3 rule would reject.")


def pct(sorted_values, q):
    """The value at quantile q of an ascending list (nearest rank below)."""
    return sorted_values[int(q * (len(sorted_values) - 1))]


def g_max(r):
    return int(r["gen"].get("max_tokens") or 4096)


if __name__ == "__main__":
    main()
