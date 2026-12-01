"""Full validation-set, no-training baseline using pinned verl reward functions."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import pyarrow.parquet as pq


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--val-file", type=Path, required=True)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # Imports happen in the allocated compute job, after its scratch environment is set.
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from verl.utils.reward_score import default_compute_score

    rows = pq.read_table(args.val_file).to_pylist()
    if not rows:
        raise ValueError("Empty validation set")
    llm_config = dict(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size if args.max_num_seqs is None else args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
    )
    llm = LLM(**llm_config)
    tokenizer = llm.get_tokenizer()
    decoded_tokenizer = AutoTokenizer.from_pretrained(args.model)
    chat_kwargs = {"enable_thinking": False} if args.no_thinking else {}
    prompts = []
    max_prompt_tokens = 0
    for row in rows:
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
    params = SamplingParams(n=1, temperature=0.0, max_tokens=args.max_tokens, seed=42)
    started = time.monotonic()
    correct = clipped = generated_tokens = 0
    correct_decoded = 0
    with (args.out / "predictions.jsonl").open("w") as stream:
        for offset in range(0, len(rows), args.batch_size):
            batch_rows = rows[offset : offset + args.batch_size]
            outputs = llm.generate(prompts[offset : offset + args.batch_size], params, use_tqdm=False)
            for index, (row, request) in enumerate(zip(batch_rows, outputs, strict=True), offset):
                completion = request.outputs[0]
                score = default_compute_score(
                    row["data_source"], completion.text, row["reward_model"]["ground_truth"]
                )
                if isinstance(score, dict):
                    score = score.get("score", score.get("acc"))
                score = float(score)
                output_decoded = decoded_tokenizer.decode(completion.token_ids, skip_special_tokens=True)
                score_decoded = default_compute_score(
                    row["data_source"], output_decoded, row["reward_model"]["ground_truth"]
                )
                if isinstance(score_decoded, dict):
                    score_decoded = score_decoded.get("score", score_decoded.get("acc"))
                score_decoded = float(score_decoded)
                correct_decoded += score_decoded > 0
                token_count = len(completion.token_ids)
                hit_cap = completion.finish_reason == "length" or token_count >= args.max_tokens
                correct += score > 0
                clipped += hit_cap
                generated_tokens += token_count
                stream.write(json.dumps({
                    "index": index, "data_source": row["data_source"],
                    "ground_truth": row["reward_model"]["ground_truth"],
                    "output": completion.text, "score": score,
                    "output_decoded": output_decoded, "score_decoded": score_decoded,
                    "response_length": token_count, "finish_reason": completion.finish_reason,
                    "clipped": hit_cap,
                }, ensure_ascii=False) + "\n")
            stream.flush()
    seconds = time.monotonic() - started
    files = {"val": {"path": str(args.val_file), "sha256": digest(args.val_file)}}
    if args.train_file:
        files["train"] = {"path": str(args.train_file), "sha256": digest(args.train_file)}
    if args.dataset_manifest:
        registry = json.loads(args.dataset_manifest.read_text())
        for split in ("train", "val"):
            registry_split = "test" if split == "val" else split
            if split in files:
                assert files[split]["sha256"] == registry["files"][registry_split]["sha256"]
    summary = {
        "run_type": "full_validation_baseline_no_training",
        "model": args.model, "count": len(rows), "correct": correct,
        "correct_decoded": correct_decoded, "vllm_config": llm_config,
        "batch_size": args.batch_size,
        "accuracy": correct / len(rows), "response_length/clip_ratio": clipped / len(rows),
        "clipped": clipped, "generated_tokens": generated_tokens,
        "generation_seconds": seconds, "seconds_per_example": seconds / len(rows),
        "max_response_length": args.max_tokens, "max_model_len": args.max_model_len,
        "max_prompt_tokens": max_prompt_tokens,
        "sampling": "greedy", "chat_template_kwargs": chat_kwargs,
        "vllm_use_flashinfer_sampler": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
        "dataset_files": files,
        "dataset_manifest": str(args.dataset_manifest) if args.dataset_manifest else None,
        "dataset_manifest_sha256": digest(args.dataset_manifest) if args.dataset_manifest else None,
    }
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
