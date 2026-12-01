"""Print and save the first five scored responses from a one-step gate."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metric(line: str, key: str) -> float:
    match = re.search(re.escape(key) + r":([-+\d.eE]+)", line)
    if not match:
        raise ValueError(f"Missing {key} in step-one log")
    return float(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--max-response", type=int, required=True)
    parser.add_argument("--no-thinking", choices=("0", "1"), required=True)
    args = parser.parse_args()
    lines = (args.run / "train.log").read_text(errors="replace").splitlines()
    step = next(line for line in lines if "training/global_step:1" in line)
    samples = [json.loads(line) for line in (args.run / "rollouts/1.jsonl").read_text().splitlines()]
    assert len(samples) == 8, len(samples)
    registry_path = args.dataset / "dataset_manifest.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else None
    data_files = {}
    for split in ("train", "test"):
        path = args.dataset / f"{split}.parquet"
        file_hash = hash_file(path)
        if registry:
            assert file_hash == registry["files"][split]["sha256"]
        data_files[split] = {"path": str(path), "sha256": file_hash}
    mean_reward = metric(step, "critic/rewards/mean")
    clip_ratio = metric(step, "response_length/clip_ratio")
    result = {
        "run_type": "one_step_reward_gate", "model": args.model,
        "max_response_length": args.max_response,
        "chat_template_kwargs": {"enable_thinking": False} if args.no_thinking == "1" else {},
        "mean_reward": mean_reward, "response_length/clip_ratio": clip_ratio,
        "response_length/mean": metric(step, "response_length/mean"),
        "seconds_per_step": metric(step, "perf/time_per_step"),
        "pass": mean_reward > 0 and clip_ratio < 0.10,
        "gate_rule": "mean_reward > 0 and clip_ratio < 0.10",
        "vllm_use_flashinfer_sampler": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
        "sample_count": len(samples), "first_five": samples[:5],
        "dataset_files": data_files,
        "dataset_manifest_sha256": hash_file(registry_path) if registry else None,
        "gpu": (args.run / "gpu.txt").read_text().strip(),
        "start_time_utc": (args.run / "start_time.txt").read_text().strip(),
        "end_time_utc": (args.run / "end_time.txt").read_text().strip(),
    }
    (args.run / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.run / "first_five.txt").open("w") as stream:
        for index, sample in enumerate(samples[:5], 1):
            stream.write(f"=== response {index}; score={sample['score']} ===\n")
            stream.write(sample["output"] + "\n\n")
    print(json.dumps({key: result[key] for key in (
        "model", "mean_reward", "response_length/clip_ratio",
        "seconds_per_step", "pass")}, indent=2), flush=True)
    print((args.run / "first_five.txt").read_text(), flush=True)


if __name__ == "__main__":
    main()
