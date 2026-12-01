"""Phase 1 rollout generation. Run on an allocated GPU compute node.

Example: python phase1/gen_vllm.py --model Qwen/Qwen3-1.7B \
  --prompts /disk/scratch/USER/mismatch-lab/gsm8k_strict/test.parquet \
  --chat_template_kwargs '{"enable_thinking":false}' --out results/phase1/base
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", help="verl-style parquet; defaults to dataset manifest test file")
    p.add_argument("--dataset_manifest", help="Canonical dataset_manifest.json; verifies the test SHA-256")
    p.add_argument("--prompt_key", default="prompt")
    p.add_argument("--chat_template_kwargs", default="{}", help="JSON object, e.g. Qwen no-thinking")
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--batch_invariant", type=int, choices=[0, 1], default=0)
    p.add_argument("--max_num_seqs", type=int, default=256)
    p.add_argument("--max_model_len", type=int, default=1536)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.65)
    p.add_argument("--prefix_caching", type=int, choices=[0, 1], default=1)
    p.add_argument("--logprobs_mode", choices=["processed_logprobs", "raw_logprobs"], default="processed_logprobs")
    p.add_argument("--n_prompts", type=int, default=256)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--return_sampling_mask", type=int, choices=[0, 1], default=0,
                   help="Required for P1-C processed top-p/top-k comparison")
    p.add_argument("--quantization")
    p.add_argument("--kv_cache_dtype")
    p.add_argument("--attention_backend")
    p.add_argument("--out", required=True, help="Output directory")
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    a = args_parser().parse_args()
    if a.temperature <= 0 or not 0 < a.top_p <= 1 or a.samples < 1 or a.n_prompts < 1:
        raise ValueError("temperature > 0, top_p in (0,1], samples and n_prompts >= 1 required")
    if a.max_model_len < a.max_tokens + 1:
        raise ValueError("max_model_len must exceed max_tokens")
    if a.return_sampling_mask and (a.top_k <= 0 or a.logprobs_mode != "processed_logprobs"):
        raise ValueError("vLLM sampling masks require top_k > 0 and processed_logprobs")
    template_kwargs = json.loads(a.chat_template_kwargs)
    if not isinstance(template_kwargs, dict):
        raise ValueError("chat_template_kwargs must be a JSON object")
    os.environ["VLLM_BATCH_INVARIANT"] = str(a.batch_invariant)  # before importing vLLM
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"  # node has no nvcc for FlashInfer JIT
    if a.return_sampling_mask:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"  # required by vLLM mask replay
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset = None
    if a.dataset_manifest:
        dataset = json.loads(Path(a.dataset_manifest).read_text())
        for name in ("train", "test"):
            entry = dataset["files"][name]
            if sha256(entry["path"]) != entry["sha256"]:
                raise ValueError(f"canonical {name} parquet SHA-256 mismatch")
        test_file = dataset["files"]["test"]
        source = Path(a.prompts or test_file["path"]).resolve()
        if source != Path(test_file["path"]).resolve() or sha256(source) != test_file["sha256"]:
            raise ValueError("prompt parquet does not match canonical test file and SHA-256")
    elif a.prompts:
        source = Path(a.prompts).resolve()
    else:
        raise ValueError("specify --dataset_manifest or --prompts")
    frame = pq.read_table(source, columns=[a.prompt_key]).slice(0, a.n_prompts)
    if frame.num_rows != a.n_prompts:
        raise ValueError(f"requested {a.n_prompts} prompts but found {frame.num_rows}")
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    prompt_ids = []
    for value in frame.column(a.prompt_key).to_pylist():
        messages = value if isinstance(value, list) else [{"role": "user", "content": str(value)}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=True, **template_kwargs)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if not all(isinstance(token, int) for token in ids):
            raise TypeError("Chat template did not encode to integer token IDs")
        prompt_ids.append(list(ids))
    started = datetime.now(timezone.utc).isoformat()
    if max(map(len, prompt_ids)) + a.max_tokens > a.max_model_len:
        raise ValueError("Some prompt plus response cap exceeds max_model_len")
    writer_options = {}
    if a.quantization is not None:
        writer_options["quantization"] = a.quantization
    if a.kv_cache_dtype is not None:
        writer_options["kv_cache_dtype"] = a.kv_cache_dtype
    if a.attention_backend is not None:
        writer_options["attention_config"] = {"backend": a.attention_backend}
    llm = LLM(model=a.model, dtype=a.dtype, seed=a.seed, max_num_seqs=a.max_num_seqs,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization,
              enable_prefix_caching=bool(a.prefix_caching), logprobs_mode=a.logprobs_mode,
              return_sampling_mask=bool(a.return_sampling_mask), **writer_options)
    sampling = SamplingParams(n=a.samples, temperature=a.temperature, top_p=a.top_p,
                              top_k=a.top_k, max_tokens=a.max_tokens, seed=a.seed, logprobs=0)
    t0 = time.monotonic()
    outputs = llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], sampling)
    seconds = time.monotonic() - t0
    config_id = out.name
    rows = []
    for prompt_id, request in enumerate(outputs):
        if len(request.outputs) != a.samples:
            raise RuntimeError(f"prompt {prompt_id}: expected {a.samples} samples")
        for completion in request.outputs:
            tokens = list(completion.token_ids)
            if completion.logprobs is None or len(completion.logprobs) != len(tokens):
                raise RuntimeError(f"missing token logprobs for prompt {prompt_id}")
            logps = []
            for token, token_logprobs in zip(tokens, completion.logprobs):
                item = token_logprobs.get(token)
                if item is None:
                    raise RuntimeError(f"chosen token {token} absent from vLLM logprobs")
                logps.append(float(item.logprob))
            mask = completion.sampling_mask
            support = None if mask is None else [list(x) for x in mask.token_ids]
            if a.return_sampling_mask and (support is None or len(support) != len(tokens)):
                raise RuntimeError("requested sampling mask missing or misaligned")
            rows.append(dict(config_id=config_id, prompt_id=prompt_id, sample_id=completion.index,
                             prompt_token_ids=prompt_ids[prompt_id], response_token_ids=tokens,
                             rollout_logprobs=logps, sampling_support_token_ids=support,
                             finish_reason=completion.finish_reason))
    data = out / "rollouts.parquet"
    pq.write_table(pa.Table.from_pylist(rows), data, compression="zstd")
    token_count = sum(len(x["response_token_ids"]) for x in rows)
    manifest = vars(a) | {
        "config_id": config_id, "prompt_path": str(source), "prompt_sha256": sha256(source),
        "dataset_files_sha256": None if dataset is None else {
            name: entry["sha256"] for name, entry in dataset["files"].items()},
        "dataset_prompt_suffix_sha256": None if dataset is None else dataset.get("prompt_suffix_sha256"),
        "dataset_deviation_from_brief": None if dataset is None else dataset.get("deviation_from_brief"),
        "rollout_sha256": sha256(data),
        "chat_template_kwargs_parsed": template_kwargs, "started_utc": started,
        "vllm_use_flashinfer_sampler": os.environ["VLLM_USE_FLASHINFER_SAMPLER"],
        "vllm_disabled_kernels": os.environ.get("VLLM_DISABLED_KERNELS"),
        "finished_utc": datetime.now(timezone.utc).isoformat(), "generation_seconds": seconds,
        "generated_tokens": token_count, "generated_tokens_per_second": token_count / seconds,
        "rows": len(rows), "torch_version": torch.__version__, "vllm_version": vllm.__version__,
        "transformers_version": transformers.__version__,
        "repo_git_sha": git_sha(Path(__file__).resolve().parents[1]),
        "verl_git_sha": git_sha(Path(os.environ.get("VERL_ROOT", "verl"))),
        "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "vllm_use_v2_model_runner": os.environ.get("VLLM_USE_V2_MODEL_RUNNER"),
        "exit_status": 0,
    }
    serialized = json.dumps(manifest, indent=2) + "\n"
    (out / "config.json").write_text(serialized)
    (out / "manifest.json").write_text(serialized)
    print(json.dumps({"rows": len(rows), "tokens": token_count, "seconds": seconds,
                      "tokens_per_second": token_count / seconds, "out": str(data)}))


if __name__ == "__main__":
    main()
