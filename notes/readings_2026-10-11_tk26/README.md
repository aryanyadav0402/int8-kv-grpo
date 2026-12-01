# Our own checks for the lr 3e-6 pilot (TK-26), 11 Oct 2026

Scripts written to read the pilot's gate from the raw files, separately from the scripts that ran on the cluster. Nothing here is run by any job.

| File | What it is |
|---|---|
| `read_pilot.py` | The gate reading: each of the four criteria as fixed before the run, the cost attribution, the collapse rule, and a recount of the paired test |
| `read_pilot_output.txt` | Its output on 11 Oct |
| `health_by_step.py` | A step-by-step table of this pilot beside the lr 1e-6 pilot (reward, answer length, clip ratio, step time, gradient norm, K3, entropy) |
| `health_by_step_output.txt` | Its output for all 44 steps |

## read_pilot.py

- **Recount of the paired test.** It reads `groups.tsv`, which has one line per prompt group (step, a 16-character hash of the prompt, rows, sum of scores) and was written by `phase2/dump_groups.py` in the analysis job. From it the script rebuilds every prompt's visits, the pairs and mean d, and runs its own bootstrap with Python's `random`. It shares no code with `phase2/paired_progress.py`.
- **Cross-checks.** The per-step reward from `groups.tsv` against `critic/score/mean` in the metrics file, and the all-right and all-wrong fractions against `zero_advantage.json`.
- **Cost attribution.** Median answer length, and per-token stage times against the lr 1e-6 pilot (run `3672960`).
- **Collapse rule,** as D18 fixed it before the run.

**What it can't check.** The rollout files themselves are on the node's local disk. `groups.tsv` is a summary of them made on the cluster; `paired.json` holds the SHA-256 of each rollout file.

```bash
mkdir -p /tmp/tk26_read && ssh <login-host> 'cd ~/mismatch-lab/results && tar cf - tk26-analysis-3675891 run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889/metrics-3675889.jsonl run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889/memstat.tsv run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889/manifest.json run-arm-S0C0-s1-b8192-pilot-sail-4k-3672960/metrics-3672960.jsonl tk31-3673586/paired.json' | tar xf - -C /tmp/tk26_read
```

```bash
python3 notes/readings_2026-10-11_tk26/read_pilot.py /tmp/tk26_read /tmp/tk26_read/run-arm-S0C0-s1-b8192-pilot-sail-4k-3672960/metrics-3672960.jsonl /tmp/tk26_read/tk31-3673586/paired.json
```

SHA-256 of the inputs used on 11 Oct:

| File | SHA-256 |
|---|---|
| `…pilot-sail-4k-lr3e6-3675889/metrics-3675889.jsonl` | `741811aa935d84ed51fd4e16332af27849798375a90210be8ad97392194f97b3` |
| `tk26-analysis-3675891/paired.json` | `458203bbd26b356da6b7b74917808d4f173a6e80a5c4b1f5f85d9456ed79ad81` |
| `tk26-analysis-3675891/groups.tsv` | `91a187788e2f6e6118dd601829c4f246600e2390c73c8f3cd1a2850fe0667a70` |
| `tk26-analysis-3675891/zero_advantage.json` | `f79ec6d8e6463e0001be33c3c3a73283442e2d3fc36990638241c5218f8aa01c` |
| `…pilot-sail-4k-3672960/metrics-3672960.jsonl` (the lr 1e-6 pilot) | `7bab4416095b0671acc0bd67de68e73ab6ba9f45257c8a2fa2dc9ee43f42afe1` |
