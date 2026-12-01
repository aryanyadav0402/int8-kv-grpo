#!/usr/bin/env python3
"""TK-51, our closer look after the reading (27 Oct 2026): post hoc, descriptions only.

D21's reading of arm C (the int8 KV cache with token-level TIS at cap 2) is in
`notes/readings_2026-10-13_c1b/read_tk51_output.txt`; nothing here changes it. This closer look was added
after seeing the reading, so every part below was chosen after the data.

  0. Identity checks: C's evaluation jobs loaded C's step-44 folders with the intended caps and a BF16
     evaluator; the test answers agree with the scores; the counting code gives v1's published counts on B1
     and B3; A's and B's training files give the paper's K3 table.
  1. C's importance weights over training (verl's `rollout_corr/rollout_is_*` metrics, pinned verl 6093e007:
     `compute_is_metrics`; "low" is a raw weight below 1/2, "high" above the cap of 2).
  2. Training K3 per quarter of each run (the paper's slope table), with C.
  3. Per run: cut-off, length, thinking-style answers and the </think> tag (the paper's per-run table), with C.
  4. The probe by token position under the int8 cache (the paper's position table), with C.
  5. Alpha by layer (every fourth layer, and layer 14), A, B and C.
  6. (Added for the paper's number check, 27 Oct) C's numbers in the formats the paper prints, and alpha by layer per model.

Standard library only (Python 3.9). Nothing here is run by any job.

    python3 -I read_tk51_deep.py --v1 ~/Projects/mismatch-lab-results/v1/results --v2 ~/Projects/mismatch-lab-results/v2/results
"""
import argparse
import json
import math
import os
import statistics as st

LEFT_OUT = 4656  # the one training problem inside the MATH test file
CKPT = "/disk/scratch/USER/mismatch-lab/ckpt/S2C1-s1-b8192-cmp-rs%d/global_step_44/actor/huggingface"

# C's folders, by the job table in TK-51.
C_RUN = {1: "run-arm-S2C1-s1-b8192-cmp-rs1-3688056", 2: "run-arm-S2C1-s1-b8192-cmp-rs2-3688074", 3: "run-arm-S2C1-s1-b8192-cmp-rs3-3688092"}
C_E4 = {1: "baseline-S2C1-cmp-rs1-math5000-3688058", 2: "baseline-S2C1-cmp-rs2-math5000-3688076", 3: "baseline-S2C1-cmp-rs3-math5000-3688094"}
C_P4 = {1: "pass-rate-p-S2C1-cmp-rs1-3688060", 2: "pass-rate-p-S2C1-cmp-rs2-3688078", 3: "pass-rate-p-S2C1-cmp-rs3-3688096"}
C_E8 = {1: "baseline-cap8k-C1-math5000-3688062", 2: "baseline-cap8k-C2-math5000-3688080", 3: "baseline-cap8k-C3-math5000-3688098"}
C_P8 = {1: "pass-rate-p8k-C1-3688064", 2: "pass-rate-p8k-C2-3688082", 3: "pass-rate-p8k-C3-3688100"}
C_F8 = {1: "phase1/p1t-c1-int8kv-3688066", 2: "phase1/p1t-c2-int8kv-3688084", 3: "phase1/p1t-c3-int8kv-3688102"}
C_F16 = {1: "phase1/p1t-c1-bf16-triton-3688068", 2: "phase1/p1t-c2-bf16-triton-3688086", 3: "phase1/p1t-c3-bf16-triton-3688104"}
UNTRAINED_F8, UNTRAINED_F16 = 4.511e-3, 4.748e-4  # read_tk46_output.txt, line 46 (as read_tk51.py)

# v1's training files (A from the cluster's results folders, copied 27 Oct; B from the copies made for TK-51's test).
V1_RUN = {"A1": "run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889", "A2": "run-arm-S0C0-s1-b8192-cmp-rs2-3676626",
          "A3": "run-arm-S0C0-s1-b8192-cmp-rs3-3677321", "B1": "run-arm-S2C0-s1-b8192-cmp-rs1-3677310",
          "B2": "run-arm-S2C0-s1-b8192-cmp-rs2-3677464", "B3": "run-arm-S2C0-s1-b8192-cmp-rs3-3677475"}
B_E4 = {"B1": "baseline-S2C0-cmp-rs1-math5000-3677312", "B3": "baseline-S2C0-cmp-rs3-math5000-3677477"}
B1_F8 = "phase1/p1t-b1-int8kv-3677491"

# What the paper prints for v1 (main.tex, tables tab:k3slopes and tab:perrun, and the text of Sec. 3.2), used as checks.
PAPER_K3 = {"A1": (4.62e-4, (-0.000, -0.023, -0.005, +0.026)), "A2": (4.71e-4, (-0.013, +0.015, -0.006, +0.019)),
            "A3": (4.66e-4, (-0.012, -0.004, +0.006, +0.040)), "B1": (4.02e-3, (+0.049, +0.049, +0.145, +0.443)),
            "B2": (4.10e-3, (+0.012, +0.058, +0.156, +0.414)), "B3": (4.00e-3, (+0.007, +0.003, +0.117, +0.244))}
PAPER_STYLE = {"B1": (966, 620), "B3": (19, 18)}  # thinking-style of the 4,999 scored; </think> of the 5,000
PAPER_B1_POSITION = (0.0987, 0.0551, 0.0508, 0.0469)
PAPER_B1_ROW = dict(cut4=14.3, len4=1528)
QUARTERS = ((1, 11), (12, 22), (23, 33), (34, 44))
BUCKETS = ("0-64", "64-256", "256-1024", "1024-4096")
LAYERS = (4, 8, 12, 14, 16, 20, 24, 28)

FAILED = []


def check(ok, what):
    print("   [%s] %s" % ("ok" if ok else "FAILED", what))
    if not ok:
        FAILED.append(what)


def metrics(path):
    f = [x for x in os.listdir(path) if x.startswith("metrics-") and x.endswith(".jsonl")]
    if len(f) != 1:
        raise SystemExit("%s: %d metrics files" % (path, len(f)))
    rows = {}
    for line in open(os.path.join(path, f[0])):
        if line.strip():
            r = json.loads(line)
            if "rollout_corr/k3_kl" in r["data"]:  # the step-0 record holds validation only
                rows[int(r["step"])] = r["data"]
    if sorted(rows) != list(range(1, 45)):
        raise SystemExit("%s: steps %s" % (path, sorted(rows)))
    return rows


def slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    resid = [y - (my + b * (x - mx)) for x, y in zip(xs, ys)]
    return b, math.sqrt(sum(r * r for r in resid) / (n - 2) / sxx)


def k3_row(rows):
    ks = [rows[s]["rollout_corr/k3_kl"] for s in range(1, 45)]
    sl = [slope(list(range(a, b + 1)), [math.log10(v) for v in ks[a - 1:b]]) for a, b in QUARTERS]
    return ks, [(10 * b, 10 * se) for b, se in sl]


def scores(path):
    rows = []
    for n, line in enumerate(open(os.path.join(path, "scores.tsv"))):
        i, s, c, length, fin = line.rstrip("\n").split("\t")
        assert int(i) == n and s in ("0.0", "1.0") and c in ("true", "false"), (path, n)
        rows.append((int(float(s)), c == "true", int(length)))
    assert len(rows) == 5000, path
    return rows


def preds(path):
    out = {}
    for line in open(os.path.join(path, "predictions.jsonl")):
        r = json.loads(line)
        out[r["index"]] = r
    return out


def think_style(text):
    """read_b1_extra.py's test: opens with "Okay", or carries a think tag."""
    return text.lstrip().startswith("Okay") or "<think>" in text or "</think>" in text


def style_counts(p):
    keep = [i for i in range(5000) if i != LEFT_OUT]
    out_all = [p[i]["output"] for i in range(5000)]
    pos = sorted(o.index("</think>") / len(o) for o in out_all if "</think>" in o)
    return dict(think=sum(think_style(p[i]["output"]) for i in keep),
                okay=sum(p[i]["output"].lstrip().startswith("Okay") for i in keep),
                close=sum("</think>" in o for o in out_all),
                open_close=sum(o.lstrip().startswith("</think>") for o in out_all),
                open_tag=sum("<think>" in o for o in out_all),
                median_pos=st.median(pos) if pos else None)


def cut_and_len(rows):
    keep = [i for i in range(5000) if i != LEFT_OUT]
    return 100 * sum(rows[i][1] for i in keep) / len(keep), sum(r[2] for r in rows) / len(rows)


def layer_alpha(path, name):
    rows = json.load(open(os.path.join(path, "alpha_layers.json")))["models"][name]
    return {r["hidden_state_index"]: r["alpha"] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True)
    ap.add_argument("--v2", required=True)
    a = ap.parse_args()
    v1, v2 = os.path.expanduser(a.v1), os.path.expanduser(a.v2)

    print("=== part 0: identity checks")
    home = {}
    for n in (1, 2, 3):
        lines = open(os.path.join(os.path.dirname(v2), "models", "tk51-C%d.sha256" % n)).read().split("\n")
        home[n] = [l.split()[0] for l in lines if l.endswith("/model.safetensors")][0]
    val_sha = set()
    for n in (1, 2, 3):
        for label, folder, cap, ctx in (("E 4k", C_E4[n], 4096, 6144), ("E 8k", C_E8[n], 8192, 10240)):
            m = json.load(open(os.path.join(v2, folder, "manifest.json")))
            log = open(os.path.join(v2, folder, "run.log"), errors="replace").read()
            val_sha.add(m["dataset_files"]["val"]["sha256"])
            check(m["model"] == CKPT % n and m["vllm_config"]["model"] == CKPT % n and m["count"] == 5000
                  and m["max_response_length"] == cap and m["max_model_len"] == ctx and m["sampling"] == "greedy"
                  and m["chat_template_kwargs"] == {"enable_thinking": False}
                  and m["model_files_sha256"]["model.safetensors"] == home[n]
                  and "Using FLASH_ATTN attention backend" in log and "data type to store kv cache" not in log
                  and os.path.exists(os.path.join(v2, folder, "end_time.txt")),
                  "C%d %s: C%d's step-44 folder (weights %s = the home copy), cap %d, context %d, greedy, no-think, "
                  "FlashAttention, no 8-bit cache, ended" % (n, label, n, home[n][:12], cap, ctx))
        sel = None
        for label, folder, cap, ctx in (("P 4k", C_P4[n], 4096, 6144), ("P 8k", C_P8[n], 8192, 10240)):
            m = json.load(open(os.path.join(v2, folder, "manifest.json")))
            log = open(os.path.join(v2, folder, "run.log"), errors="replace").read()
            ra = m["resolved_args"]
            sel = sel or m["selected_indices"]
            check(ra["model"] == CKPT % n and m["resolved_submission_environment"]["MODEL_PATH"] == CKPT % n
                  and ra["max_tokens"] == cap and ra["max_model_len"] == ctx and ra["n_prompts"] == 256 and ra["samples"] == 8
                  and ra["temperature"] == 1.0 and ra["seed"] == 42 and ra["no_thinking"] is True
                  and ra["kv_cache_dtype"] is None and ra["quantization"] is None and m["exit_status"] == 0
                  and m["scored_samples"] == 2048 and m["selected_indices"] == sel
                  and "data type to store kv cache" not in log and os.path.exists(os.path.join(v2, folder, "end_time.txt")),
                  "C%d %s: C%d's step-44 folder, %d tokens, context %d, 256 x 8 at temperature 1, seed 42, no-think, "
                  "no 8-bit cache, the same 256 prompts at both caps, ended" % (n, label, n, cap, ctx))
    b1m = json.load(open(os.path.join(v1, B_E4["B1"], "manifest.json")))
    check(val_sha == {b1m["dataset_files"]["val"]["sha256"]}, "all six of C's greedy evaluations used B1's test file (%s)" % sorted(val_sha)[0][:12])

    P = {}
    for n in (1, 2, 3):
        p = preds(os.path.join(v2, C_E4[n]))
        s = scores(os.path.join(v2, C_E4[n]))
        check(sorted(p) == list(range(5000)) and all(int(p[i]["score"]) == s[i][0] and bool(p[i]["clipped"]) == s[i][1]
                                                       and p[i]["response_length"] == s[i][2] for i in range(5000)),
              "C%d: the 5,000 test answers agree with scores.tsv (score, cut-off, length)" % n)
        P[n] = p
    for b, (think, close) in PAPER_STYLE.items():
        c = style_counts(preds(os.path.join(v1, B_E4[b])))
        check((c["think"], c["close"]) == (think, close),
              "the counting code on %s: %d thinking-style of 4,999, %d with </think> of 5,000 (the paper: %d, %d)"
              % (b, c["think"], c["close"], think, close))
    b1 = scores(os.path.join(v1, B_E4["B1"]))
    cut4, len4 = cut_and_len(b1)
    check(round(cut4, 1) == PAPER_B1_ROW["cut4"] and round(len4) == PAPER_B1_ROW["len4"],
          "the per-run code on B1: greedy cut-off at 4k %.1f%%, mean length %.0f (the paper: 14.3%%, 1,528)" % (cut4, len4))
    pos = json.load(open(os.path.join(v1, B1_F8, "analysis", "summary.json")))
    st_b1 = pos["configs"][0]["stats"][pos["configs"][0]["primary"]]["position_abs_diff_mean"]
    check(tuple(round(st_b1[k], 4) for k in BUCKETS) == PAPER_B1_POSITION,
          "the position code on B1: %s (the paper: %s)" % (" ".join("%.4f" % st_b1[k] for k in BUCKETS), PAPER_B1_POSITION))

    R = {name: metrics(os.path.join(v1, folder)) for name, folder in V1_RUN.items()}
    R.update({"C%d" % n: metrics(os.path.join(v2, C_RUN[n])) for n in (1, 2, 3)})
    for name, (k1, sl) in PAPER_K3.items():
        ks, mine = k3_row(R[name])
        check(float("%.2e" % ks[0]) == k1 and all(abs(round(b, 3) - want) < 1e-9 for (b, _), want in zip(mine, sl)),
              "%s's training file gives the paper's K3 row: step 1 %.2e, slopes %s" % (name, ks[0], " ".join("%+.3f" % b for b, _ in mine)))

    print("\n=== part 1: C's importance weights over training (token level; the cap is 2, 'low' is a raw weight below 1/2)")
    keys = (("mean", "rollout_corr/rollout_is_mean", "%.4f"), ("std", "rollout_corr/rollout_is_std", "%.4f"),
            ("low", "rollout_corr/rollout_is_ratio_fraction_low", "%.5f"), ("high", "rollout_corr/rollout_is_ratio_fraction_high", "%.5f"),
            ("ESS", "rollout_corr/rollout_is_eff_sample_size", "%.4f"), ("min", "rollout_corr/rollout_is_min", "%.1e"))
    allv = {k: [] for k, _, _ in keys}
    ratios = []
    for n in (1, 2, 3):
        rows = R["C%d" % n]
        print("   C%d   step   " % n + "   ".join("%-8s" % k for k, _, _ in keys))
        for s in (1, 11, 22, 33, 44):
            print("          %2d    " % s + "   ".join("%-8s" % (f % rows[s][m]) for _, m, f in keys))
        for s in range(1, 45):
            for k, m, _ in keys:
                allv[k].append(rows[s][m])
            ratios.append(rows[s]["rollout_corr/rollout_is_ratio_fraction_low"] / rows[s]["rollout_corr/rollout_is_ratio_fraction_high"])
        print("          std step 44 / step 1: %.3f" % (rows[44]["rollout_corr/rollout_is_std"] / rows[1]["rollout_corr/rollout_is_std"]))
    print("   all 132 run-steps: mean %.4f to %.4f (the cap removes %.2f%% to %.2f%% of the weight); std %.4f to %.4f;"
          % (min(allv["mean"]), max(allv["mean"]), 100 * (1 - max(allv["mean"])), 100 * (1 - min(allv["mean"])), min(allv["std"]), max(allv["std"])))
    print("   below 1/2: %.3f%% to %.3f%% of tokens; above the cap: %.3f%% to %.3f%%; low/high %.1f to %.1f (median %.1f); ESS %.4f to %.4f"
          % (100 * min(allv["low"]), 100 * max(allv["low"]), 100 * min(allv["high"]), 100 * max(allv["high"]),
             min(ratios), max(ratios), st.median(ratios), min(allv["ESS"]), max(allv["ESS"])))
    print("   (verl reports no per-token weights, so which tokens are down-weighted is not visible here)")

    print("\n=== part 2: training K3 per run: step 1, step 44, steps 40-44 over 1-5, and the slope of log10 K3 per 10 steps by quarter (+- 1 SE)")
    for name in ("A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"):
        ks, sl = k3_row(R[name])
        print("   %s  %.2e  %.2e  %.2fx  |  %s" % (name, ks[0], ks[-1], (sum(ks[39:44]) / 5) / (sum(ks[0:5]) / 5),
                                              "  ".join("%+.3f+-%.3f" % b for b in sl)))

    print("\n=== part 3: per run (greedy cut-off and thinking style on the 4,999 scored test answers; length and </think> on all 5,000)")
    print("   run  E-cut 4k  E-cut 8k  P-cut 4k  P-cut 8k  len 4k  len 8k  thinking-style  opens 'Okay'  </think>  opens with it  <think>  median position")
    for n in (1, 2, 3):
        c4, l4 = cut_and_len(scores(os.path.join(v2, C_E4[n])))
        c8, l8 = cut_and_len(scores(os.path.join(v2, C_E8[n])))
        p4 = json.load(open(os.path.join(v2, C_P4[n], "summary.json")))
        p8 = json.load(open(os.path.join(v2, C_P8[n], "summary.json")))
        c = style_counts(P[n])
        print("   C%d   %5.1f%%    %5.1f%%    %5.1f%%    %5.1f%%    %5.0f   %5.0f   %6d          %6d        %5d     %5d       %5d    %s"
              % (n, c4, c8, 100 * p4["n_clipped"] / 2048, 100 * p8["n_clipped"] / 2048, l4, l8, c["think"], c["okay"], c["close"],
                 c["open_close"], c["open_tag"], "%.2f" % c["median_pos"] if c["median_pos"] is not None else "-"))
    print("   (v1, the paper: thinking-style B1 966, B2 576, B3 19, A 0; </think> B1 620, B2 283, B3 18, A 0)")

    print("\n=== part 4: the probe under the int8 cache by token position: mean |log-prob difference| of the sampled token")
    print("   model   " + "  ".join("%-9s" % b for b in BUCKETS))
    for n in (1, 2, 3):
        j = json.load(open(os.path.join(v2, C_F8[n], "analysis", "summary.json")))
        stt = j["configs"][0]["stats"][j["configs"][0]["primary"]]
        print("   C%d      " % n + "  ".join("%-9.4f" % stt["position_abs_diff_mean"][b] for b in BUCKETS))
    print("   (the paper: untrained 0.0325 0.0327 0.0256 0.0221; A1-A3 0.0330-0.0360 0.0343-0.0379 0.0286-0.0312 0.0262-0.0275;"
          " B3, the lowest of B, 0.0428 0.0428 0.0343 0.0328)")

    print("\n=== part 5: alpha by layer (hidden_states index; 14 is D21's primary), each model against the untrained model")
    tk49 = os.path.join(v1, "tk49-think-direction-3678514")
    tk51 = os.path.join(v2, "tk51-alpha-3688120")
    al = {k: layer_alpha(tk49, k) for k in ("A1", "A2", "A3", "B1", "B2", "B3")}
    al.update({k: layer_alpha(tk51, k) for k in ("C1", "C2", "C3")})
    p49 = json.load(open(os.path.join(tk49, "alpha.json")))["models"]
    p51 = json.load(open(os.path.join(tk51, "alpha.json")))["models"]
    prim = {k: (p49 if k[0] in "AB" else p51)[k]["alpha"] for k in al}
    check(all(abs(al[k][14] - prim[k]) < 1e-12 for k in al), "layer 14 in alpha_layers.json equals alpha.json for all nine models")
    unt = [layer_alpha(tk49, "untrained"), layer_alpha(tk51, "untrained")]
    check(all(u[L] == 0 for u in unt for L in LAYERS), "the untrained model's alpha is 0 at every layer read, in both files")
    print("   layer   A1-A3 (mean)            B1-B3 (mean)            C1-C3 (mean)            C's three inside A's range / B's range")
    for L in LAYERS:
        g = {arm: [al[arm + str(i)][L] for i in (1, 2, 3)] for arm in "ABC"}
        inside = lambda xs, ref: sum(min(ref) <= x <= max(ref) for x in xs)
        print("   %2d      %s" % (L, "    ".join("%.3f to %.3f (%.3f)" % (min(g[a]), max(g[a]), st.mean(g[a])) for a in "ABC"))
              + "    %d / %d" % (inside(g["C"], g["A"]), inside(g["C"], g["B"])))

    print("   every layer (added 27 Oct for the paper's layer statements): A range | B range | C1 C2 C3 | B above all A? | C inside A / inside B")
    for L in range(1, 29):
        g = {arm: [layer_alpha(tk49 if arm in "AB" else tk51, arm + str(i))[L] for i in (1, 2, 3)] for arm in "ABC"}
        inside = lambda xs, ref: sum(min(ref) <= x <= max(ref) for x in xs)
        print("   %2d  %+.3f to %+.3f | %+.3f to %+.3f | %+.3f %+.3f %+.3f | %-3s | %d / %d"
              % (L, min(g["A"]), max(g["A"]), min(g["B"]), max(g["B"]), g["C"][0], g["C"][1], g["C"][2],
                 "yes" if min(g["B"]) > max(g["A"]) else "no", inside(g["C"], g["A"]), inside(g["C"], g["B"])))

    print("\n=== part 6: C's numbers in the formats the paper prints (added 27 Oct for the paper's number check; no new analysis)")
    print("   model  E 4k    E 8k    P 4k    P 8k    F8        x     F16       x     alpha (95% interval)")
    for n in (1, 2, 3):
        s4, s8 = scores(os.path.join(v2, C_E4[n])), scores(os.path.join(v2, C_E8[n]))
        keep = [i for i in range(5000) if i != LEFT_OUT]
        e4, e8 = (sum(s[i][0] for i in keep) / len(keep) for s in (s4, s8))
        p4, p8 = (json.load(open(os.path.join(v2, f[n], "summary.json")))["correct"] / 2048 for f in (C_P4, C_P8))
        f8 = json.load(open(os.path.join(v2, C_F8[n], "analysis", "summary.json")))
        f16 = json.load(open(os.path.join(v2, C_F16[n], "analysis", "summary.json")))
        k8 = f8["configs"][0]["stats"][f8["configs"][0]["primary"]]["k3"]
        k16 = f16["configs"][0]["stats"][f16["configs"][0]["primary"]]["k3"]
        assert f16["configs"][0]["generation"]["kv_cache_dtype"] is None and f16["configs"][0]["generation"]["attention_backend"] == "TRITON_ATTN"
        ci = p51["C%d" % n]["ci95"]
        print("   C%d     %.4f  %.4f  %.4f  %.4f  %.3e  %.2f  %.3e  %.2f  %.3f (%.3f to %.3f)"
              % (n, e4, e8, p4, p8, k8, k8 / UNTRAINED_F8, k16, k16 / UNTRAINED_F16, p51["C%d" % n]["alpha"], ci[0], ci[1]))
    print("   (ratios to the untrained weights' F8 %.3e and F16 %.3e, read_tk46_output.txt)" % (UNTRAINED_F8, UNTRAINED_F16))
    print("   alpha by layer, every model:  " + "  ".join("%7d" % L for L in LAYERS))
    for k in ("A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"):
        print("   %s                          " % k + "  ".join("%+7.3f" % al[k][L] for L in LAYERS))

    print("\n=== part 7 (added 27 Oct after a separate review): C against A and B recomputed from the raw files")
    print("   (read_tk51.py took A's and B's per-run values as printed in the first draft, rounded; here every input is read")
    print("    at full precision: counts for E and P, probe summaries for F8, alpha.json, scores.tsv for length, metrics for K3)")
    V1E4 = {"A1": "baseline-a1-math5000-3676531", "A2": "baseline-S0C0-cmp-rs2-math5000-3676628", "A3": "baseline-S0C0-cmp-rs3-math5000-3677323",
            "B1": "baseline-S2C0-cmp-rs1-math5000-3677312", "B2": "baseline-S2C0-cmp-rs2-math5000-3677466", "B3": "baseline-S2C0-cmp-rs3-math5000-3677477"}
    V1E8 = {k: "baseline-cap8k-%s-math5000-%s" % (k, j) for k, j in
            (("A1", "3678457"), ("A2", "3678461"), ("A3", "3678465"), ("B1", "3678458"), ("B2", "3678462"), ("B3", "3678466"))}
    V1P4 = {"A1": "pass-rate-p-a1-3676535", "A2": "pass-rate-p-S0C0-cmp-rs2-3676629", "A3": "pass-rate-p-S0C0-cmp-rs3-3677324",
            "B1": "pass-rate-p-S2C0-cmp-rs1-3677313", "B2": "pass-rate-p-S2C0-cmp-rs2-3677467", "B3": "pass-rate-p-S2C0-cmp-rs3-3677478"}
    V1P8 = {k: "pass-rate-p8k-%s-%s" % (k, j) for k, j in
            (("A1", "3678459"), ("A2", "3678463"), ("A3", "3678467"), ("B1", "3678460"), ("B2", "3678464"), ("B3", "3678468"))}
    V1F8 = {"A1": "phase1/p1t-a1-int8kv-3677673", "A2": "phase1/p1t-a2-int8kv-3677492", "A3": "phase1/p1t-a3-int8kv-3677675",
            "B1": "phase1/p1t-b1-int8kv-3677491", "B2": "phase1/p1t-b2-int8kv-3677677", "B3": "phase1/p1t-b3-int8kv-3677679"}
    PAPER_T1 = {"A1": (0.7522, 0.7678, 0.5752, 0.6753), "A2": (0.7560, 0.7696, 0.5947, 0.6572), "A3": (0.7564, 0.7660, 0.5640, 0.6357),
                "B1": (0.7431, 0.7822, 0.5034, 0.6099), "B2": (0.7481, 0.7936, 0.5190, 0.6489), "B3": (0.7487, 0.7728, 0.5166, 0.6396)}
    keep = [i for i in range(5000) if i != LEFT_OUT]
    run = {}
    for k in ("A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"):
        n = int(k[1])
        e4f = os.path.join(v1, V1E4[k]) if k[0] != "C" else os.path.join(v2, C_E4[n])
        e8f = os.path.join(v1, V1E8[k]) if k[0] != "C" else os.path.join(v2, C_E8[n])
        p4f = os.path.join(v1, V1P4[k]) if k[0] != "C" else os.path.join(v2, C_P4[n])
        p8f = os.path.join(v1, V1P8[k]) if k[0] != "C" else os.path.join(v2, C_P8[n])
        f8f = os.path.join(v1, V1F8[k]) if k[0] != "C" else os.path.join(v2, C_F8[n])
        s4, s8 = scores(e4f), scores(e8f)
        sp4, sp8 = (json.load(open(os.path.join(f, "summary.json"))) for f in (p4f, p8f))
        f8j = json.load(open(os.path.join(f8f, "analysis", "summary.json")))
        assert f8j["configs"][0]["generation"]["kv_cache_dtype"] == "int8_per_token_head"
        a_src = p49 if k[0] in "AB" else p51
        ks = [R[k][s]["rollout_corr/k3_kl"] for s in range(34, 45)]
        run[k] = dict(E4=sum(s4[i][0] for i in keep), E8=sum(s8[i][0] for i in keep), P4=sp4["correct"], P8=sp8["correct"],
                      F8=f8j["configs"][0]["stats"][f8j["configs"][0]["primary"]]["k3"], alpha=a_src[k]["alpha"],
                      len8=sum(r[2] for r in s8) / 5000, slope=10 * slope(list(range(34, 45)), [math.log10(v) for v in ks])[0])
        if k in PAPER_T1:
            got = (run[k]["E4"] / 4999, run[k]["E8"] / 4999, run[k]["P4"] / 2048, run[k]["P8"] / 2048)
            check(all(round(g, 4) == w for g, w in zip(got, PAPER_T1[k])), "%s's raw files give Table 1's row (%s)" % (k, " ".join("%.4f" % g for g in got)))
    def pooled(c, ref):
        mc, mr = sum(c) / 3, sum(ref) / 3
        se = math.sqrt((sum((x - mc) ** 2 for x in c) / 2 + sum((x - mr) ** 2 for x in ref) / 2) / 2) * math.sqrt(2 / 3)
        return mc - mr, mc - mr - 2.776 * se, mc - mr + 2.776 * se, sum(x > y for x in c for y in ref)
    arm = lambda a, key, f=lambda x: x: [f(run[a + str(i)][key]) for i in (1, 2, 3)]
    print("   accuracy, pp (count-based; the paper's B-A row is count-based too):")
    for key, den in (("E4", 4999), ("E8", 4999), ("P4", 2048), ("P8", 2048)):
        f = lambda x, den=den: 100 * x / den
        for lab, c, r in (("B-A", "B", "A"), ("C-A", "C", "A"), ("C-B", "C", "B")):
            d, lo, hi, n_above = pooled(arm(c, key, f), arm(r, key, f))
            print("   %s %s %+.2f pp (%+.2f to %+.2f); %s above in %d of 9" % (key, lab, d, lo, hi, c, n_above))
    print("   the four measures of the second rule, full-precision inputs:")
    for key, f, fmt in (("F8", math.log10, "%+.3f"), ("alpha", lambda x: x, "%+.3f"), ("len8", lambda x: x, "%+.0f"), ("slope", lambda x: x, "%+.4f")):
        out = []
        for lab, r in (("C-A", "A"), ("C-B", "B")):
            d, lo, hi, _ = pooled(arm("C", key, f), arm(r, key, f))
            out.append(("%s " + fmt + " (" + fmt + " to " + fmt + ")") % (lab, d, lo, hi))
        _, ca_lo, ca_hi, _ = pooled(arm("C", key, f), arm("A", key, f))
        _, cb_lo, cb_hi, _ = pooled(arm("C", key, f), arm("B", key, f))
        side = "A's side" if (cb_hi < 0 and ca_lo <= 0 <= ca_hi) else "NOT A's side"
        print("   %-6s %s; %s -> %s" % (key, out[0], out[1], side))
    # read_tk51.py's own inputs for A and B (its lines 36 and 38: v1's per-run values as printed), with C at full precision as there
    SCRIPT = dict(A=dict(F8=[4.747e-3, 4.726e-3, 5.026e-3], alpha=[0.5428, 0.3586, 0.2666], len8=[1525, 1494, 1496], slope=[0.026, 0.019, 0.040]),
                  B=dict(F8=[2.781e-2, 2.639e-2, 1.126e-2], alpha=[0.8733, 0.8342, 1.0632], len8=[1941, 1923, 1692], slope=[0.443, 0.414, 0.244]))
    worst = {}
    for key, f in (("F8", math.log10), ("alpha", lambda x: x), ("len8", lambda x: x), ("slope", lambda x: x)):
        diffs = []
        for r in ("A", "B"):
            exact = pooled(arm("C", key, f), arm(r, key, f))[:3]
            script = pooled(arm("C", key, f), [f(x) for x in SCRIPT[r][key]])[:3]
            diffs += [abs(x - y) for x, y in zip(exact, script)]
        worst[key] = max(diffs)
    print("   the reading script's inputs for A and B were rounded; its estimates and limits differ from these by at most:"
          " log10 F8 %.4f, alpha %.4f, length %.2f tokens, slope %.4f" % (worst["F8"], worst["alpha"], worst["len8"], worst["slope"]))
    print("   per-run values: " + "; ".join("%s F8 %.4e alpha %.4f len8 %.1f slope %.4f" % (k, run[k]["F8"], run[k]["alpha"], run[k]["len8"], run[k]["slope"])
                                           for k in ("A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3")))
    print("   the cap and the spread: verl's chi2_token (E[r^2] - 1 over the uncapped ratios) against the capped weights' variance (std^2)")
    ratios = sorted(R["C%d" % n][s]["rollout_corr/chi2_token"] / R["C%d" % n][s]["rollout_corr/rollout_is_std"] ** 2
                    for n in (1, 2, 3) for s in range(1, 45))
    print("   over the 132 run-steps: %.1f to %.1f times (median %.1f); above 2 at %d run-steps; mean capped weight %.4f to %.4f"
          % (ratios[0], ratios[-1], st.median(ratios), sum(x > 2 for x in ratios),
             min(R["C%d" % n][s]["rollout_corr/rollout_is_mean"] for n in (1, 2, 3) for s in range(1, 45)),
             max(R["C%d" % n][s]["rollout_corr/rollout_is_mean"] for n in (1, 2, 3) for s in range(1, 45))))

    stds = [R["C%d" % n][s]["rollout_corr/rollout_is_std"] for n in (1, 2, 3) for s in range(1, 45)]
    print("   the weight moved by the correction: weights after the cap lie in [0, 2], so |w - 1| >= (w - 1)^2 and the mean |w - 1|")
    print("   is at least the variance; the smallest variance over the 132 run-steps is %.4f, so at least %.2f%% of the total weight"
          % (min(stds) ** 2, 100 * min(stds) ** 2))
    print("   is moved (all tokens), against 1 minus the mean weight after the cap (the weight the cap removes if the uncapped weights average 1)")
    below = min(R["C%d" % n][s]["rollout_corr/rollout_is_std"] ** 2 + (R["C%d" % n][s]["rollout_corr/rollout_is_mean"] - 1) ** 2
                - R["C%d" % n][s]["rollout_corr/rollout_is_ratio_fraction_high"] for n in (1, 2, 3) for s in range(1, 45))
    print("   on tokens below the cap alone (each capped token adds exactly 1 to (w - 1)^2): at least %.2f%% of the total weight is moved"
          % (100 * below))
    print("   step-0 validation (verl's val-core acc/mean@1 on 500 problems, the same untrained weights in every run):")
    def step0(path):
        f = [x for x in os.listdir(path) if x.startswith("metrics-") and x.endswith(".jsonl")][0]
        for line in open(os.path.join(path, f)):
            r = json.loads(line)
            if int(r["step"]) == 0:
                return [v for k, v in r["data"].items() if k.startswith("val-core") and k.endswith("acc/mean@1")][0]
    s0 = {k: step0(os.path.join(v1, V1_RUN[k])) for k in ("A1", "A2", "A3", "B1", "B2", "B3")}
    s0.update({"C%d" % n: step0(os.path.join(v2, C_RUN[n])) for n in (1, 2, 3)})
    s0["rehearsal"] = step0(os.path.join(os.path.dirname(v2), "run-arm-S2C1-s1-b8192-rehearse-tis-3688011"))
    print("   " + "  ".join("%s %.3f" % kv for kv in s0.items()))
    six = [s0[k] for k in ("A1", "A2", "A3", "B1", "B2", "B3")]
    print("   the six runs of arms A and B: %.3f to %.3f; arm B: %.3f to %.3f; arm C: %.3f to %.3f; the rehearsal %.3f"
          % (min(six), max(six), min(six[3:]), max(six[3:]), min(s0["C%d" % n] for n in (1, 2, 3)), max(s0["C%d" % n] for n in (1, 2, 3)), s0["rehearsal"]))

    print("\nIDENTITY CHECKS: %s" % ("ALL PASSED" if not FAILED else "%d FAILED: %s" % (len(FAILED), "; ".join(FAILED))))


if __name__ == "__main__":
    main()
