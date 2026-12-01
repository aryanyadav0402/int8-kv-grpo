"""Predict C2 and C3 rejection from existing Phase 1 scored parquets."""

import argparse
import hashlib
import json
import math
from pathlib import Path


LENGTH_EDGES = (0, 64, 256, 1024, 2048, 4096, 8192)
LOG_TWO = math.log(2.0)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def prediction(row):
    tokens = row["response_token_ids"]
    rollout = row["rollout_logprobs"]
    trainer = row["trainer_logprobs_recorded"]
    if trainer is None or len(tokens) != len(rollout) or len(tokens) != len(trainer):
        raise ValueError("missing recorded log-probs or response/log-prob length mismatch")
    ratios = [b - a for a, b in zip(rollout, trainer)
              if math.isfinite(a) and math.isfinite(b)]
    if not ratios:
        raise ValueError("sequence has no finite recorded log-prob pairs")
    sum_k1 = math.fsum(-ratio for ratio in ratios)
    log_sequence_ratio = -sum_k1
    k3_terms = []
    for ratio in ratios:
        try:
            k3_terms.append(math.expm1(ratio) - ratio)
        except OverflowError:
            k3_terms.append(float("inf"))
    mean_k3 = math.fsum(k3_terms) / len(ratios)
    return {
        "length": len(tokens),
        "tokens_finite": len(ratios),
        "tokens_nonfinite": len(tokens) - len(ratios),
        "sum_k1": sum_k1,
        "mean_k3": mean_k3,
        "token_tis_clip_fraction": sum(ratio > LOG_TWO for ratio in ratios) / len(ratios),
        "c2_rejected": log_sequence_ratio < -LOG_TWO or log_sequence_ratio > LOG_TWO,
        "c3_rejected": mean_k3 > 0.001,
    }


def summarize(rows):
    results = [prediction(row) for row in rows]
    if not results:
        raise ValueError("empty scored parquet")
    output = {
        "sequences": len(results),
        "tokens_nonfinite": sum(item["tokens_nonfinite"] for item in results),
        "tokens_finite": sum(item["tokens_finite"] for item in results),
        "token_tis_clip_fraction_mean": math.fsum(
            item["token_tis_clip_fraction"] for item in results) / len(results),
    }
    for name in ("c2", "c3"):
        rejected = [item for item in results if item[f"{name}_rejected"]]
        kept = [item for item in results if not item[f"{name}_rejected"]]
        output[name] = {
            "rejected": len(rejected),
            "rejection_rate": len(rejected) / len(results),
            "mean_length_rejected": (
                math.fsum(item["length"] for item in rejected) / len(rejected)
                if rejected else None),
            "mean_length_kept": (
                math.fsum(item["length"] for item in kept) / len(kept)
                if kept else None),
        }
    output["length_buckets"] = []
    for lower, upper in zip(LENGTH_EDGES[:-1], LENGTH_EDGES[1:]):
        subset = [item for item in results if lower <= item["length"] < upper]
        output["length_buckets"].append({
            "range": f"{lower}-{upper}",
            "n": len(subset),
            "c2_rejection_rate": (sum(item["c2_rejected"] for item in subset) / len(subset)
                                  if subset else None),
            "c3_rejection_rate": (sum(item["c3_rejected"] for item in subset) / len(subset)
                                  if subset else None),
        })
    k3 = [item["mean_k3"] for item in results]
    output["c3"]["mean_k3"] = {
        "mean": math.fsum(k3) / len(k3),
        "p50": percentile(k3, 0.50),
        "p90": percentile(k3, 0.90),
        "p99": percentile(k3, 0.99),
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    import pyarrow.parquet as pq

    blocks = []
    for name in args.inputs:
        path = Path(name).resolve()
        config = json.loads((path.parent / "config.json").read_text())
        actual_sha = sha256(path)
        if actual_sha != config["scored_sha256"]:
            raise ValueError(f"scored SHA-256 mismatch: {path}")
        rows = pq.read_table(path, columns=[
            "response_token_ids", "rollout_logprobs", "trainer_logprobs_recorded"
        ]).to_pylist()
        blocks.append({"path": str(path), "sha256": actual_sha,
                       "config_id": config["source_config"]["config_id"],
                       **summarize(rows)})
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"configs": blocks}, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"configs": len(blocks), "out": str(out)}))


if __name__ == "__main__":
    main()
