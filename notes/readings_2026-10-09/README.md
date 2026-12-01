# Our own checks for the chain of 9 Oct 2026

The chain of 19 jobs was queued on 9 Oct and ran into the early hours of 10 Oct.

Scripts written to recount results from the raw files, separately from the scripts that ran on the cluster. Kept for the record.

Nothing here is run by any job. It records how the results were verified.

| File | What it is |
|---|---|
| `recount_validation.py` | Recount of the validation check (TK-32, TK-36, TK-37; D18) |
| `recount_validation_output.txt` | Its output on 9 Oct |
| `read_speed.py` | Reading of the six speed runs (TK-33; D18) |
| `read_speed_output.txt` | Its output on 10 Oct |
| `read_mismatch.py` | Reading of the five mismatch runs (TK-34; D18) |
| `read_mismatch_output.txt` | Its output on 10 Oct |
| `read_cores.py` | Reading of the 4-core calibration (TK-35; D18) |
| `read_cores_output.txt` | Its output on 10 Oct |

## recount_validation.py

It shares no code with `phase2/compare_validation.py`, and needs no tokenizer and no scorer. From the five answer files it recounts:

- rows and accuracy per file;
- that all five files hold the same 500 problems in the same order (by ground truth);
- that the two verl dumps have the same 500 prompts;
- identical answers, the 2×2 table and the exact McNemar test for every pair of files;
- V, S and S0, the numbers the D18 rule uses.

**What it doesn't check.** Whether verl's prompt text equals the standalone path's (that needs the tokenizer), and re-scoring the answers (that needs verl's scorer). Both are in the job's own output, `results/tk37-compare-3673877/comparison.json`.

**Two typed-in values.** 0.702 and 0.712 are the step-0 accuracies of the calibration (`3672956`) and the pilot (`3672960`), taken from those runs' metrics files.

## Running it again

The answer files aren't in the repo (about 8 MB; they stay on the cluster). Copy them, read-only:

```bash
mkdir -p /tmp/val_recount && ssh <login-host> 'cd ~/mismatch-lab/results && tar cf - baseline-qwen3-val500-4k-3672954/predictions.jsonl baseline-qwen3-val500-4k-verlset-a-3673869/predictions.jsonl baseline-qwen3-val500-4k-verlset-b-3673871/predictions.jsonl run-arm-S0C0-s1-b8192-valdump-a-3673873/valdump/0.jsonl run-arm-S0C0-s1-b8192-valdump-b-3673875/valdump/0.jsonl' | tar xf - -C /tmp/val_recount
```

```bash
python3 notes/readings_2026-10-09/recount_validation.py /tmp/val_recount
```

## SHA-256 of the inputs used on 9 Oct

| File | SHA-256 |
|---|---|
| `baseline-qwen3-val500-4k-3672954/predictions.jsonl` | `37823fea7e0fe2cb1ed14656f2c7f3cdf6f9b39fd997fdb0b8f982773aea37a9` |
| `baseline-qwen3-val500-4k-verlset-a-3673869/predictions.jsonl` | `c4eadef8d4e09741b4681d068997e5fa2a9914d43bc5e259900ca61f21006ef0` |
| `baseline-qwen3-val500-4k-verlset-b-3673871/predictions.jsonl` | `c4eadef8d4e09741b4681d068997e5fa2a9914d43bc5e259900ca61f21006ef0` |
| `run-arm-S0C0-s1-b8192-valdump-a-3673873/valdump/0.jsonl` | `4479659e46f0af61e6c627a5dead1852ef7f03801f33942eb673321936ad302f` |
| `run-arm-S0C0-s1-b8192-valdump-b-3673875/valdump/0.jsonl` | `73e7d76e789c27e8fdf55915c4e80c5d4839425310b508cb51a621d9fe8ad0cc` |

The two `verlset` files have the same hash because the two runs produced identical files.

## read_speed.py

From each run's `summary.json`, `manifest.json` and `per_prompt.jsonl` it computes:

- x, each run's tokens per second against the mean of the two default BF16 runs, and the projected saving per training step;
- the two conditions D18 puts on x (pass rate within 5 pp, mean answer length within 10%);
- each integer-cache run against BF16 on the same attention backend;
- the per-prompt paired difference in pass rate with a bootstrap interval over the 256 prompts;
- sequences finished per second, which doesn't reward longer answers.

It also asserts that each summary is consistent with itself and with its per-prompt file.

```bash
mkdir -p /tmp/speed_read && ssh <login-host> 'cd ~/mismatch-lab/results && tar cf - pass-rate-speed2-*/summary.json pass-rate-speed2-*/manifest.json pass-rate-speed2-*/per_prompt.jsonl' | tar xf - -C /tmp/speed_read
```

```bash
python3 notes/readings_2026-10-09/read_speed.py /tmp/speed_read
```

SHA-256 of the six `summary.json` files used on 10 Oct:

| Run | SHA-256 |
|---|---|
| `pass-rate-speed2-bf16-a-3673879` | `6981335d20771f07cc46a2c4711eef41a0b751b49d0eaaf8fb8a5876823e31eb` |
| `pass-rate-speed2-bf16-mem09-3673881` | `a61cc618fdb75d7b77f169d602cafb1860cea8978e8165afaeb024301d09306d` |
| `pass-rate-speed2-bf16-triton-3673883` | `c82c73ac180d01f34b67e383dcf68ad8912282cc30f3681377ff6d3990d68605` |
| `pass-rate-speed2-int8kv-triton-3673885` | `42a0aa5a10a8005fa23fc2e1647c3263eb23de04d975294605657bf247c0cecb` |
| `pass-rate-speed2-int4kv-triton-3673887` | `815a41029656d4ac8b20ddfd65507752e420be9df237fd1175fd9037610debff` |
| `pass-rate-speed2-bf16-b-3673889` | `079942a27c79a763e5a6932b103d2568ebb4a491a849265f4719dac1871c2426` |

## read_mismatch.py

From each run's `analysis/summary.json` it prints the job's own numbers, then:

- recomputes K1, the three sequence-level ESS values and the share of sequences outside a 2× ratio from the raw per-sequence lists, and checks them against the job's values;
- computes the sequence-level ESS by answer length;
- gives each writer's K3 as a multiple of the fresh BF16 run's, applies condition 1 of D18's yardstick, and scores our written guess;
- prints the rejection summary (the two presets, overall and by length).

**What it doesn't check.** K3 and the per-token differences themselves. Those need the per-token log-probs in each run's `scored/scored.parquet` (about 18 MB each), and the Mac has no parquet reader. They come from `phase1/analyze_phase1.py`, cross-checked here only through K1 and the sequence-level quantities.

**One thing to know when reading its output.** For the 4-bit cache the ESS by length shows 1.000 in most buckets. That is an artefact: nearly every sequence ratio hits the −20 safety bound, and equal clamped weights give an ESS of 1.

```bash
mkdir -p /tmp/mismatch_read && ssh <login-host> 'cd ~/mismatch-lab/results/phase1 && tar cf - p1h-sail-*/analysis/summary.json rejection-prediction-3673901' | tar xf - -C /tmp/mismatch_read
```

```bash
python3 notes/readings_2026-10-09/read_mismatch.py /tmp/mismatch_read
```

SHA-256 of the inputs used on 10 Oct:

| File | SHA-256 |
|---|---|
| `p1h-sail-bf16-3673891/analysis/summary.json` | `87c763022ad984ad256cfcf81d99d2a288dab6af59654e3880156f20f3611d2d` |
| `p1h-sail-bf16-triton-3673893/analysis/summary.json` | `6f39961a8166b0e03244aef2e30047922c7de80c22154397e906c22ed4090759` |
| `p1h-sail-fp8w-marlin-3673895/analysis/summary.json` | `298995a6c72870b98d87c24fa248f6e88c6e44659c5f73dd4a5690ce68a2f346` |
| `p1h-sail-int8kv-3673897/analysis/summary.json` | `6147652f577684453dd19d4a3b40ea41bde61c3c98a15822e94a6eff7cb6796b` |
| `p1h-sail-int4kv-3673899/analysis/summary.json` | `9867b7d622acc86837217022650e37cf089c7425b1eb8ba18484ebba54c607f3` |
| `rejection-prediction-3673901` | `fa0d5d10204f5d21f63d1ec4bf5585fadae86e1bba5eb6301fa2ecd9081363b8` |

## read_cores.py

It refits the generation line on the 8-core pilot's 44 steps (to check the coefficients D18 fixed), then compares the 4-core calibration with the two 8-core runs at steps 1 and 2:

- actor update and old-log-prob time per token, as a percentage above the 8-core mean;
- generation time per token as a residual against the line, in points above the 8-core mean residual;
- whether all three runs saw the same prompts;
- D18's rule applied to each measure.

```bash
mkdir -p /tmp/cores_read && ssh <login-host> 'cd ~/mismatch-lab/results && tar cf - run-arm-S0C0-s1-b8192-calib-sail-4k-3672956/metrics-3672956.jsonl run-arm-S0C0-s1-b8192-pilot-sail-4k-3672960/metrics-3672960.jsonl run-arm-S0C0-s1-b8192-calib-sail-4k-c4-3673903/metrics-3673903.jsonl' | tar xf - -C /tmp/cores_read
```

```bash
python3 notes/readings_2026-10-09/read_cores.py /tmp/cores_read
```

SHA-256 of the inputs used on 10 Oct:

| File | SHA-256 |
|---|---|
| `…calib-sail-4k-3672956/metrics-3672956.jsonl` | `497e46dfe5507f39a92cd9ea0f7c5401ad61f69e6ee4c77fe431a68b1198d389` |
| `…pilot-sail-4k-3672960/metrics-3672960.jsonl` | `7bab4416095b0671acc0bd67de68e73ab6ba9f45257c8a2fa2dc9ee43f42afe1` |
| `…calib-sail-4k-c4-3673903/metrics-3673903.jsonl` | `95b344761e204ebb486362070e3e606ea5e4ccb5d58765118029e1c266441a33` |
