"""Summarize Phase 1 scored parquets and save F1-F4 figures.

Example: python phase1/analyze_phase1.py --in results/phase1/*/scored/scored.parquet \
  --out results/phase1/analysis
"""
import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path


BUCKETS = [(0, 64), (64, 256), (256, 1024), (1024, 4096)]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="inputs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--labels", help="comma-separated display labels, one per input")
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def summarize(rows, field):
    import torch
    from mismatch_ref import mismatch_stats, seq_is_ess

    diffs, ratios, seq_ratios, k1, k3 = [], [], [], [], []
    omitted = 0
    total = 0
    position_buckets = {f"{lo}-{hi}": [] for lo, hi in BUCKETS}
    lengths = []
    for row in rows:
        reference = row[field]
        if reference is None:
            omitted += len(row["response_token_ids"])
            total += len(row["response_token_ids"])
            continue
        rollout = row["rollout_logprobs"]
        if len(rollout) != len(reference):
            raise ValueError(f"length mismatch in {row['config_id']} prompt {row['prompt_id']}")
        total += len(rollout)
        valid = [i for i, (a, b) in enumerate(zip(rollout, reference))
                 if math.isfinite(a) and math.isfinite(b)]
        omitted += len(rollout) - len(valid)
        if not valid:
            continue
        r = torch.tensor([rollout[i] for i in valid], dtype=torch.float64)
        t = torch.tensor([reference[i] for i in valid], dtype=torch.float64)
        stats = mismatch_stats(r, t)
        delta = (t - r).tolist()
        diffs.extend(abs(x) for x in delta)
        ratios.extend(delta)
        k1.append(stats["k1"] * len(valid))
        k3.append(stats["k3"] * len(valid))
        if len(valid) == len(rollout):
            seq_ratios.append(stats["seq_log_ratio"])
            lengths.append(len(rollout))
        for original_position, d in zip(valid, delta):
            for lo, hi in BUCKETS:
                if lo <= original_position < hi:
                    position_buckets[f"{lo}-{hi}"].append(abs(d))
                    break
    n = len(diffs)
    seq = torch.tensor(seq_ratios, dtype=torch.float64)
    return {
        "tokens_total": total, "tokens_finite": n, "tokens_omitted_nonfinite": omitted,
        "sequences_finite": len(seq_ratios), "abs_diff_mean": sum(diffs) / n if n else None,
        "abs_diff_p99": percentile(diffs, .99), "abs_diff_max": max(diffs, default=None),
        "k1": sum(k1) / n if n else None, "k3": sum(k3) / n if n else None,
        "token_tis_trunc_frac_C2": sum(x > math.log(2) for x in ratios) / n if n else None,
        "seq_log_ratio": {"mean": sum(seq_ratios) / len(seq_ratios),
                          "p01": percentile(seq_ratios, .01), "median": percentile(seq_ratios, .5),
                          "p99": percentile(seq_ratios, .99)} if seq_ratios else None,
        "seq_ess_raw": seq_is_ess(seq) if len(seq) else None,
        "seq_ess_C2": seq_is_ess(seq, 2) if len(seq) else None,
        "seq_ess_C4": seq_is_ess(seq, 4) if len(seq) else None,
        "position_abs_diff_mean": {key: sum(xs) / len(xs) if xs else None
                                   for key, xs in position_buckets.items()},
        "seq_log_ratio_values": seq_ratios, "sequence_lengths": lengths,
    }


def determinism(configs):
    pairs = []
    for left, right in combinations(configs, 2):
        a, b = left["generation"], right["generation"]
        if a["config_id"] == b["config_id"]:
            continue  # Two trainer settings on one rollout are not repeat generations.
        matched = all(a.get(key) == b.get(key) for key in
                      ("model", "dtype", "batch_invariant", "seed", "n_prompts", "samples",
                       "max_tokens", "temperature", "top_p", "top_k", "logprobs_mode"))
        if not matched:
            continue
        left_tokens = {(r["prompt_id"], r["sample_id"]): r["response_token_ids"] for r in left["rows"]}
        right_tokens = {(r["prompt_id"], r["sample_id"]): r["response_token_ids"] for r in right["rows"]}
        common = left_tokens.keys() & right_tokens.keys()
        if not common:
            continue
        pairs.append({"left": left["id"], "right": right["id"],
                      "batch_invariant": a["batch_invariant"],
                      "max_num_seqs_pair": [a["max_num_seqs"], b["max_num_seqs"]],
                      "same_tokens": sum(left_tokens[k] == right_tokens[k] for k in common),
                      "total": len(common),
                      "identical_fraction": sum(left_tokens[k] == right_tokens[k] for k in common) / len(common)})
    return pairs


def figures(configs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bucket_keys = [f"{lo}-{hi}" for lo, hi in BUCKETS]
    xlabels = ["0–64", "64–256", "256–1k", "1k–4k"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for c in configs:
        values = c["stats"][c["primary"]]["position_abs_diff_mean"]
        y = [values[key] for key in bucket_keys]
        ax.plot(range(len(xlabels)), y, marker="o", label=c["label"])
        for i, (lo, _) in enumerate(BUCKETS):
            if y[i] is not None:
                n = sum(len(row["response_token_ids"]) > lo for row in c["rows"])
                ax.annotate(f"n={n}", (i, y[i]), xytext=(0, 6),
                            textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set(xlabel="Response token position", ylabel="Mean absolute log-prob difference", title="F1: mismatch by position")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "F1_position.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    pooled = [min(3, max(-5, value)) for c in configs
              for value in c["stats"][c["primary"]]["seq_log_ratio_values"]]
    import numpy as np
    edges = np.histogram_bin_edges(pooled, bins=59, range=(-5, 3))  # 60 shared edges
    dtypes = sorted({c["generation"]["dtype"] for c in configs})
    if pooled:
        for c in configs:
            vals = [min(3, max(-5, value)) for value in
                    c["stats"][c["primary"]]["seq_log_ratio_values"]]
            if vals:
                ax.hist(vals, bins=edges, histtype="step", label=c["label"])
    ax.set(xlabel="Sequence log ratio (clipped to [-5, 3])", ylabel="Count",
           title=f"F2: sequence ratios ({', '.join(dtypes)})")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "F2_seq_ratio.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for c in configs:
        stat = c["stats"][c["primary"]]
        lengths = stat["sequence_lengths"]
        ratios = stat["seq_log_ratio_values"]
        bins = [0, 64, 256, 1024, 2048, 4096]
        labels = ["0–64", "64–256", "256–1k", "1k–2k", "2k–4k"]
        x, y = [], []
        for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
            subset = [value for length, value in zip(lengths, ratios) if lo <= length < hi]
            if len(subset) >= 20:
                import torch
                from mismatch_ref import seq_is_ess
                ess = seq_is_ess(torch.tensor(subset))
                x.append(i)
                y.append(ess)
                ax.annotate(f"n={len(subset)}", (i, ess), xytext=(0, 6),
                            textcoords="offset points", ha="center", fontsize=7)
        if x:
            ax.plot(x, y, marker="o", label=c["label"])
    ax.set_xticks(range(len(labels)), labels)
    ax.set(xlabel="Response length bucket", ylabel="Sequence ESS fraction", ylim=(0, 1.05),
           title="F3: sequence ESS by length")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "F3_ess_length.png", dpi=180); plt.close(fig)

    if any(c["generation"]["top_p"] < 1 for c in configs):
        fig, ax = plt.subplots(figsize=(9, 5))
        names, values = [], []
        for c in configs:
            if c["generation"]["top_p"] >= 1:
                continue
            for key in ("full", "recomputed", "recorded"):
                mean = c["stats"][key]["abs_diff_mean"]
                if mean is not None:
                    names.append(f"{c['label']}\n{key}")
                    values.append(mean)
        ax.bar(range(len(values)), values)
        ax.set_xticks(range(len(values)), names, rotation=45, ha="right")
        ax.set(ylabel="Mean absolute log-prob difference", title="F4: trainer support comparison at top-p < 1")
        fig.tight_layout(); fig.savefig(out / "F4_support.png", dpi=180); plt.close(fig)


def checks(configs, pairs):
    checks = {}
    dtype_pairs = []
    for left, right in combinations(configs, 2):
        g, h = left["generation"], right["generation"]
        same = all(g.get(k) == h.get(k) for k in
                   ("model", "batch_invariant", "max_num_seqs", "seed", "n_prompts", "samples",
                    "max_tokens", "temperature", "top_p", "top_k", "logprobs_mode"))
        if same and {g["dtype"], h["dtype"]} == {"bfloat16", "float16"}:
            bf, fp = (left, right) if g["dtype"] == "bfloat16" else (right, left)
            b = bf["stats"][bf["primary"]]["abs_diff_mean"]
            f = fp["stats"][fp["primary"]]["abs_diff_mean"]
            if b is not None and f is not None:
                dtype_pairs.append(f < b)
    if dtype_pairs:
        checks["P1-A_fp16_below_bf16"] = all(dtype_pairs)
    invariant = [p for p in pairs if p["batch_invariant"] == 1]
    if invariant:
        checks["P1-B_batch_invariant_identical"] = all(p["identical_fraction"] == 1 for p in invariant)
    p1c = [c for c in configs if c["generation"]["top_p"] < 1
           and c["generation"]["logprobs_mode"] == "processed_logprobs"]
    if p1c:
        checks["P1-C_recorded_below_full"] = all(
            c["stats"]["recorded"]["abs_diff_mean"] is not None
            and c["stats"]["full"]["abs_diff_mean"] is not None
            and c["stats"]["recorded"]["abs_diff_mean"] < c["stats"]["full"]["abs_diff_mean"]
            for c in p1c)
    long_pairs = []
    for left, right in combinations(configs, 2):
        g, h = left["generation"], right["generation"]
        if ("R1-Distill" in g["model"] and g["model"] == h["model"]
                and {g["max_tokens"], h["max_tokens"]} == {1024, 4096}):
            short, long = (left, right) if g["max_tokens"] == 1024 else (right, left)
            short_ess = short["stats"][short["primary"]]["seq_ess_raw"]
            long_ess = long["stats"][long["primary"]]["seq_ess_raw"]
            if short_ess is not None and long_ess is not None:
                long_pairs.append(long_ess < short_ess)
    if long_pairs:
        checks["P1-E_longer_lowers_ESS"] = all(long_pairs)
    return checks


def main():
    a = parser().parse_args()
    labels = a.labels.split(",") if a.labels is not None else None
    if labels is not None and len(labels) != len(a.inputs):
        parser().error("--labels count must equal the number of --in files")
    import pyarrow.parquet as pq
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    configs = []
    for i, name in enumerate(a.inputs):
        path = Path(name).resolve()
        meta = json.loads((path.parent / "config.json").read_text())
        if sha256(path) != meta["scored_sha256"]:
            raise ValueError(f"scored SHA-256 mismatch: {path}")
        gen = meta["source_config"]
        rows = pq.read_table(path).to_pylist()
        if not rows:
            raise ValueError(f"empty parquet: {path}")
        stats = {key: summarize(rows, field) for key, field in
                 (("full", "trainer_logprobs_full"),
                  ("recomputed", "trainer_logprobs_recomputed"),
                  ("recorded", "trainer_logprobs_recorded"))}
        primary = "full" if gen["logprobs_mode"] == "raw_logprobs" else "recorded"
        if primary == "recorded" and stats[primary]["tokens_finite"] == 0:
            primary = "recomputed"
        config_id = meta.get("run_id", rows[0]["config_id"])
        configs.append({"id": config_id, "label": labels[i] if labels is not None else config_id,
                        "path": str(path), "generation": gen,
                        "rows": rows, "stats": stats, "primary": primary})
    pairs = determinism(configs)
    result = {"configs": [{key: value for key, value in c.items() if key not in ("rows", "label")}
                          for c in configs], "determinism_pairs": pairs,
              "acceptance_checks": checks(configs, pairs),
              "method_limit": "HF forward pass differs from verl FSDP varlen and batching path."}
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out / "manifest.json").write_text(json.dumps({
        "inputs": [{"path": c["path"], "sha256": sha256(c["path"]),
                    "dataset_files_sha256": c["generation"].get("dataset_files_sha256")}
                   for c in configs], "exit_status": 0,
    }, indent=2) + "\n")
    lines = ["| Config | Dtype | Rollout mode | Primary comparison | Mean |Δ| | p99 | Seq ESS C2 | Nonfinite |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for c in configs:
        s = c["stats"][c["primary"]]
        fmt = lambda x: "n/a" if x is None else f"{x:.5g}"
        lines.append(f"| {c['label']} | {c['generation']['dtype']} | {c['generation']['logprobs_mode']} "
                     f"| {c['primary']} | {fmt(s['abs_diff_mean'])} | {fmt(s['abs_diff_p99'])} "
                     f"| {fmt(s['seq_ess_C2'])} | {s['tokens_omitted_nonfinite']} |")
    (out / "summary.md").write_text("# Phase 1 summary\n\n" + "\n".join(lines) + "\n\n"
                                     + "Acceptance checks: " + json.dumps(result["acceptance_checks"]) + "\n")
    figures(configs, out)
    print(json.dumps({"configs": len(configs), "determinism_pairs": len(pairs),
                      "checks": result["acceptance_checks"], "out": str(out)}))


if __name__ == "__main__":
    main()
