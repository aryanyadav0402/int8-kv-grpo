"""Measure sampled per-prompt pass rates using the baseline prompt and scorer."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import statistics
import time
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--n-prompts", type=int, default=256)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset-seed", type=int, default=0)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quantization")
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--attention-backend")
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if min(args.n_prompts, args.samples, args.max_tokens, args.max_model_len) <= 0:
        parser.error("prompt/sample counts and token limits must be positive")
    return args


def verify_data(args):
    registry = json.loads(args.dataset_manifest.read_text())
    actual = digest(args.data_file)
    expected = registry["files"][args.data_file.stem]["sha256"]
    if actual != expected:
        raise ValueError(f"Data SHA-256 mismatch: {actual} != {expected}")
    return actual


def main():
    args = parse_args()
    data_sha = verify_data(args)
    args.out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import pyarrow.parquet as pq
    from vllm import LLM, SamplingParams
    from verl.utils.reward_score import default_compute_score

    rows = pq.read_table(args.data_file).to_pylist()
    indices = sorted(int(i) for i in np.random.default_rng(args.subset_seed).choice(
        len(rows), args.n_prompts, replace=False))
    selected = [rows[i] for i in indices]
    chat_kwargs = {"enable_thinking": False} if args.no_thinking else {}
    manifest = json.loads((args.out / "submission_manifest.json").read_text())
    for name, expected in manifest["staged_code_sha256"].items():
        assert digest(Path(__file__).parent / name) == expected, name
    assert data_sha == manifest["data_files"]["train"]["sha256"]
    llm_config = dict(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
                      max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                      gpu_memory_utilization=args.gpu_memory_utilization,
                      enforce_eager=args.enforce_eager, trust_remote_code=True)
    if args.quantization is not None:
        llm_config["quantization"] = args.quantization
    if args.kv_cache_dtype is not None:
        llm_config["kv_cache_dtype"] = args.kv_cache_dtype
    if args.attention_backend is not None:
        llm_config["attention_config"] = {"backend": args.attention_backend}
    manifest.update({
        "data_sha256": data_sha,
        "dataset_manifest_sha256": digest(args.dataset_manifest),
        "script_sha256": digest(Path(__file__)),
        "selected_indices": indices,
        "versions": {name: importlib.metadata.version(name)
                     for name in ("numpy", "pyarrow", "torch", "vllm", "transformers")},
        "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
        "chat_template_kwargs": chat_kwargs,
        "resolved_args": {k: str(v) if isinstance(v, Path) else v
                          for k, v in vars(args).items()},
        "vllm_config": {**llm_config, "quantization": args.quantization,
                        "kv_cache_dtype": args.kv_cache_dtype,
                        "attention_backend": args.attention_backend,
                        "VLLM_DISABLED_KERNELS": os.environ.get("VLLM_DISABLED_KERNELS")},
    })
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    load_started = time.monotonic()
    llm = LLM(**llm_config)
    load_seconds = time.monotonic() - load_started
    tokenizer = llm.get_tokenizer()
    prompts = []
    max_prompt_tokens = 0
    for row in selected:
        rendered = tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True, **chat_kwargs
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if not all(isinstance(token, int) for token in ids):
            raise TypeError("Chat template did not encode to integer token IDs")
        max_prompt_tokens = max(max_prompt_tokens, len(ids))
        if len(ids) + args.max_tokens > args.max_model_len:
            raise ValueError(f"Prompt plus response cap exceeds context: {len(ids)}")
        prompts.append({"prompt_token_ids": ids})
    manifest["max_prompt_tokens"] = max_prompt_tokens
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    params = SamplingParams(n=args.samples, temperature=args.temperature,
                            top_p=args.top_p, top_k=args.top_k,
                            max_tokens=args.max_tokens, seed=args.seed)
    started = time.monotonic()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    seconds = time.monotonic() - started
    correct = clipped = 0
    lengths = []
    histogram = {k: 0 for k in range(args.samples + 1)}
    with (args.out / "per_prompt.jsonl").open("w") as stream:
        for index, row, request in zip(indices, selected, outputs, strict=True):
            if len(request.outputs) != args.samples:
                raise ValueError(f"Row {index}: expected {args.samples} completions")
            k_correct = n_clipped = 0
            prompt_lengths = []
            for completion in request.outputs:
                score = default_compute_score(
                    row["data_source"], completion.text, row["reward_model"]["ground_truth"]
                )
                if isinstance(score, dict):
                    score = score.get("score", score.get("acc"))
                score = float(score)
                token_count = len(completion.token_ids)
                hit_cap = completion.finish_reason == "length" or token_count >= args.max_tokens
                k_correct += score > 0
                n_clipped += hit_cap
                prompt_lengths.append(token_count)
            correct += k_correct
            clipped += n_clipped
            lengths.extend(prompt_lengths)
            histogram[k_correct] += 1
            stream.write(json.dumps({"row_index": index, "k_correct": k_correct,
                                     "n_clipped": n_clipped,
                                     "mean_response_length": statistics.mean(prompt_lengths)}) + "\n")
    count = len(lengths)
    assert count == args.n_prompts * args.samples
    summary = {
        "n_prompts": args.n_prompts, "samples_per_prompt": args.samples,
        "scored_samples": count, "correct": correct,
        "mean_pass_rate": correct / count, "k_histogram": histogram,
        "all_wrong_fraction": histogram[0] / args.n_prompts,
        "all_correct_fraction": histogram[args.samples] / args.n_prompts,
        "mixed_fraction": sum(histogram[k] for k in range(1, args.samples)) / args.n_prompts,
        "clip_ratio": clipped / count, "n_clipped": clipped,
        "mean_response_length": statistics.mean(lengths),
        "median_response_length": statistics.median(lengths),
        "load_seconds": load_seconds, "generated_tokens": sum(lengths), "generation_seconds": seconds,
        "generated_tokens_per_second": sum(lengths) / seconds,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest["scored_samples"] = count
    manifest["exit_status"] = 0
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
