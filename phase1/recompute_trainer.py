"""Score Phase 1 rollout tokens with a plain Hugging Face forward pass.

Run in a separate process from gen_vllm.py, on the same GPU type. The recorded
support column uses vLLM's actual per-position sampling mask when available.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--attn_impl", choices=["sdpa", "flash_attention_2"], default="sdpa")
    p.add_argument("--micro_batch", type=int, default=1)
    p.add_argument("--logits_fp32", type=int, choices=[0, 1], default=1)
    p.add_argument("--in", dest="input", required=True, help="gen_vllm rollouts.parquet")
    p.add_argument("--out", required=True, help="Output directory")
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def recorded_logprobs(logits, tokens, supports, temperature):
    """Normalize trainer logits only over vLLM's recorded support at each step."""
    import torch
    scaled = logits / temperature
    result = []
    misses = 0
    for t, (token, support) in enumerate(zip(tokens.tolist(), supports)):
        if not support or token not in support:
            result.append(float("-inf"))
            misses += 1
            continue
        kept = scaled[t, support]
        result.append((scaled[t, token] - torch.logsumexp(kept, dim=0)).item())
    return result, misses


def main():
    a = parser().parse_args()
    if a.micro_batch < 1:
        raise ValueError("micro_batch must be >= 1")
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mismatch_ref import trainer_token_logprobs

    source = Path(a.input).resolve()
    config = json.loads((source.parent / "config.json").read_text())
    if sha256(source) != config["rollout_sha256"]:
        raise ValueError("rollout parquet SHA-256 differs from generation config")
    if config["model"] != a.model:
        raise ValueError("trainer model differs from rollout model")
    rows = pq.read_table(source).to_pylist()
    if not rows:
        raise ValueError("empty rollout parquet")
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 1 recompute requires an allocated GPU")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[a.dtype]
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer has no pad or EOS token")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype,
                                                attn_implementation=a.attn_impl).cuda().eval()
    output_rows = []
    out_of_recomputed = 0
    out_of_recorded = 0
    seconds_start = time.monotonic()
    for offset in range(0, len(rows), a.micro_batch):
        batch = rows[offset:offset + a.micro_batch]
        sequences = [r["prompt_token_ids"] + r["response_token_ids"] for r in batch]
        if any(len(r["prompt_token_ids"]) < 1 or len(r["response_token_ids"]) < 1 for r in batch):
            raise ValueError("empty prompt/response cannot be scored")
        width = max(map(len, sequences))
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long, device="cuda")
        attention_mask = torch.zeros_like(input_ids)
        for i, seq in enumerate(sequences):
            input_ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
            attention_mask[i, :len(seq)] = 1
        with torch.inference_mode():
            logits_batch = model(input_ids=input_ids, attention_mask=attention_mask).logits
        for i, r in enumerate(batch):
            start = len(r["prompt_token_ids"]) - 1
            count = len(r["response_token_ids"])
            logits = logits_batch[i, start:start + count]
            if a.logits_fp32:
                logits = logits.float()
            tokens = torch.tensor(r["response_token_ids"], dtype=torch.long, device="cuda")
            full, recomputed = trainer_token_logprobs(
                logits, tokens, temperature=config["temperature"],
                top_k=config["top_k"], top_p=config["top_p"])
            # The reference function always uses FP32 to match the base config.
            # For the logits_fp32=0 contrast, calculate in model dtype explicitly.
            if not a.logits_fp32:
                scaled = logits / config["temperature"]
                from mismatch_ref import truncate_logits_like_vllm
                full = torch.log_softmax(scaled, dim=-1).gather(-1, tokens[:, None]).squeeze(-1)
                masked = truncate_logits_like_vllm(scaled, config["top_k"], config["top_p"])
                recomputed = torch.log_softmax(masked, dim=-1).gather(-1, tokens[:, None]).squeeze(-1)
            full_list = full.tolist()
            recomputed_list = recomputed.tolist()
            out_of_recomputed += sum(not math.isfinite(x) for x in recomputed_list)
            supports = r["sampling_support_token_ids"]
            if supports is not None:
                if len(supports) != count:
                    raise ValueError("recorded support length does not match response")
                recorded, missed = recorded_logprobs(
                    logits.float() if a.logits_fp32 else logits, tokens, supports,
                    config["temperature"])
                out_of_recorded += missed
                support_source = "vllm_recorded"
            elif config["top_p"] == 1 and config["top_k"] in (-1, 0):
                recorded = full_list
                support_source = "full_vocabulary"
            else:
                recorded = None
                support_source = "unavailable"
            output_rows.append(r | {
                "trainer_logprobs_full": full_list,
                "trainer_logprobs_recomputed": recomputed_list,
                "trainer_logprobs_recorded": recorded,
                "recorded_support_source": support_source,
            })
        del logits_batch, input_ids, attention_mask
    seconds = time.monotonic() - seconds_start
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / "scored.parquet"
    pq.write_table(pa.Table.from_pylist(output_rows), target, compression="zstd")
    summary = {
        "run_id": f"{config['config_id']}/{out.name}",
        "args": vars(a), "source_config": config, "source_sha256": sha256(source),
        "dataset_files_sha256": config.get("dataset_files_sha256"),
        "scored_sha256": sha256(target), "rows": len(output_rows),
        "recomputed_support_outside_tokens": out_of_recomputed,
        "recorded_support_outside_tokens": out_of_recorded,
        "seconds": seconds, "gpu_name": torch.cuda.get_device_name(),
        "method_limit": "Plain HF forward; verl FSDP/varlen path differs.",
        "exit_status": 0,
    }
    serialized = json.dumps(summary, indent=2) + "\n"
    (out / "config.json").write_text(serialized)
    (out / "manifest.json").write_text(serialized)
    print(json.dumps({"rows": len(output_rows), "seconds": seconds,
                      "recomputed_outside": out_of_recomputed,
                      "recorded_outside": out_of_recorded, "out": str(target)}))


if __name__ == "__main__":
    main()
