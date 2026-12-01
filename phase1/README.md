# Phase 1 offline mismatch runs

Use an allocated RTX A6000 compute node. Run generation and recomputation in
separate processes. Set `PYTHONPATH` to the repository root and use the pinned
verl environment (vLLM 0.29.0, torch 2.13.0, transformers 5.12.1). Each run
writes a manifest. `--dataset_manifest` verifies both canonical strict GSM8K
parquet hashes and takes its test parquet as the prompt source.
`run_phase1_base.sh` is the A6000 Slurm entry point for the first T3–T5 run.
It sets a 1536-token model context for the 1024-token GSM8K cap and runs
generation, trainer recomputation, and analysis as separate processes.

```sh
python phase1/gen_vllm.py \
  --model Qwen/Qwen3-1.7B \
  --dataset_manifest /home/USER/mismatch-lab/data/gsm8k_strict/v1/dataset_manifest.json \
  --chat_template_kwargs '{"enable_thinking":false}' \
  --out /home/USER/mismatch-lab/results/phase1/base

python phase1/recompute_trainer.py \
  --model Qwen/Qwen3-1.7B \
  --in /home/USER/mismatch-lab/results/phase1/base/rollouts.parquet \
  --out /home/USER/mismatch-lab/results/phase1/base/scored

python phase1/analyze_phase1.py \
  --in /home/USER/mismatch-lab/results/phase1/base/scored/scored.parquet \
  --out /home/USER/mismatch-lab/results/phase1/analysis
```

The base uses 256 test prompts, four samples, temperature 1, top-p 1, top-k
-1, 1024 max response tokens, BF16, batch invariance off, 256 maximum vLLM
sequences, prefix caching on, and a trainer SDPA forward pass with micro-batch
one and FP32 log-softmax. Use a distinct output directory for each contrast.

| Contrast | Generation changes | Recompute changes |
|---|---|---|
| P1-A | `--dtype float16` | `--dtype float16` |
| P1-B | `--batch_invariant 0/1 --max_num_seqs 1/256`; repeat each with the same seed | Same as base |
| P1-C | `--top_p 0.9 --top_k 20 --logprobs_mode processed_logprobs --return_sampling_mask 1`; repeat with `raw_logprobs` and mask off | Same as base; emits full, trainer-recomputed, and vLLM-recorded support scores |
| P1-D | Base rollouts | `--attn_impl sdpa/flash_attention_2 --micro_batch 1/8` |
| P1-E | R1-Distill-1.5B, sanity prompts, `--max_tokens 1024/4096` | Match model, BF16 |
| P1-F | OLMo-2-1B repeats of P1-A and P1-B | Match model and dtype |

For P1-C, vLLM 0.29.0 requires `top_k > 0`, `temperature > 0`, and processed
log-probs to return the actual sampling mask; the script enables Model Runner V2
for those runs. Raw-logprob runs have no recorded
support; their full-vocabulary trainer score is the primary comparison. The
analysis marks missing recorded support and makes the P1-C check fail.

The HF recomputation is an attribution probe. Its attention kernels, padding,
and batching differ from verl's FSDP training path. Validate T4's numerical
gap and zero `-inf` at top-p 1 on the actual A6000 result before interpreting
the larger matrix.
