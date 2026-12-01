# Our own checks for stage C0's evaluations (TK-40), 12 Oct 2026

The script written to read TK-40 from the raw files, separately from the scripts that ran on the cluster. Nothing here is run by any job.

| File | What it is |
|---|---|
| `read_c0_evals.py` | The reading: E on the test set for the three models we already had, G and T as D19 fixed them, paired tables, clipping, the val500 check, and P on the 256 training prompts |
| `read_c0_evals_output.txt` | Its output on 12 Oct |

## read_c0_evals.py

- **Recount, not a copy.** Every accuracy is counted from `scores.tsv` (one line per problem) and every pass rate from `per_prompt.jsonl` (one line per prompt). The script then asserts that its counts equal what each job wrote in its own `manifest.json` or `summary.json`.
- **E leaves out test row 4656,** the one training problem that `overlap.json` finds in the MATH test file. So E is on 4,999 problems.
- **G and T.** G = E(lr 3e-6 pilot) − E(untrained), T = G/3, and D19's rule: stop if G is under 4 pp.
- **Paired tables** between the three models, with a normal-approximation interval, a bootstrap over problems (10,000 draws, Python's `random`, fixed seed) and an exact sign test on the problems where two models differ.
- **Clipping.** How many answers reach the 4,096-token cap, what the untrained model scored on the problems a trained model clipped, and E on the problems no model clipped.
- **Checks D19 fixed:** E orders the models; the lr 3e-6 model on val500 is within 3 pp of its in-training 0.756; the two val500 runs give the same score file; the weights an evaluation loaded are the ones the merge wrote; `max_prompt_tokens` is the same for the hub model and the merged folders.
- **P.** P0 is the mean of TK-33's two untrained BF16 runs. The script checks that all four runs used the same 256 prompts in the same order, then gives each model's gain with a bootstrap over prompts.

**What it can't check.**
- The model folders and the saved checkpoints are on the node's local disk. The script sees only the hashes the jobs recorded.
- `predictions.jsonl` (the answers themselves, 23 to 33 MB each) stays on the cluster. Its SHA-256 was taken there (`sha256sum` on the five named files).
- Which val500 problem is which test problem. So it can't say how many answers differ between the val500 run and the 5,000-problem run of the same model.

```bash
mkdir -p /tmp/c0_read && ssh <login-host> 'cd ~/mismatch-lab/results && tar cf - tk40-overlap-3676527/overlap.json merge-3676528 merge-3676529 $(for d in baseline-e0-math5000-3676530 baseline-a1-math5000-3676531 baseline-a1-val500-a-3676532 baseline-a1-val500-b-3676533 baseline-lr1e6-math5000-3676534; do echo $d/manifest.json $d/scores.tsv; done) $(for d in pass-rate-speed2-bf16-a-3673879 pass-rate-speed2-bf16-b-3673889 pass-rate-p-a1-3676535 pass-rate-p-lr1e6-3676536; do echo $d/manifest.json $d/summary.json $d/per_prompt.jsonl; done)' | tar xf - -C /tmp/c0_read
```

```bash
python3 notes/readings_2026-10-12_c0/read_c0_evals.py /tmp/c0_read
```

SHA-256 of the inputs used on 12 Oct:

| File | SHA-256 |
|---|---|
| `tk40-overlap-3676527/overlap.json` | `473f621165370fdd46f2e62d53f33bfa8a820c55da01f90910b6b4c3c2ae930f` |
| `baseline-e0-math5000-3676530/scores.tsv` | `941832ecb442ba46f0e8e6ccc132a974043bba620c10ef8d6d0bd9e7f5b0555a` |
| `baseline-lr1e6-math5000-3676534/scores.tsv` | `647764c98bace957e4e4b84ac0a3393f88f4ed233d0e00f2698382ab0172e9f5` |
| `baseline-a1-math5000-3676531/scores.tsv` | `952406e6f75b3458a9915335f0445f4f03d639875c8d2bf11007fb7e99f7a063` |
| `baseline-a1-val500-a-3676532/scores.tsv` and `…-b-3676533/scores.tsv` | `794ca195195c050e5e92c1317c2b7a04dc832072aa2672e8cd2669bac10bc13f` (both) |
| `pass-rate-speed2-bf16-a-3673879/per_prompt.jsonl` | `b264dbb3f917780234f3d58cdc57c5203c4a2775a2ad78836eea3f3b72e7edd5` |
| `pass-rate-speed2-bf16-b-3673889/per_prompt.jsonl` | `baf7a3a503de912ba2de6ed19c68b120216d085462ecc87b5200853ef56bf44a` |
| `pass-rate-p-lr1e6-3676536/per_prompt.jsonl` | `1ab96d15c2512c4505d2c0215480b303d161c65e52b7339bc2899a749b58db95` |
| `pass-rate-p-a1-3676535/per_prompt.jsonl` | `c039c12a75bccd678917c50f4d6bb3f919f22c4355ef6dc3e2064180b2a3f7d6` |

SHA-256 of the answer files on the cluster (taken with `sha256sum`):

| File | SHA-256 |
|---|---|
| `baseline-e0-math5000-3676530/predictions.jsonl` | `6bfde3e436c6de37993229bce303ae9dc73d5b7933875fa3d0dbc06d67167046` |
| `baseline-a1-math5000-3676531/predictions.jsonl` | `6f064fc7b3c53f448821ae8d7480782957297a6342b1d4550c9f4f47fb627352` |
| `baseline-lr1e6-math5000-3676534/predictions.jsonl` | `4a2f3c3edfb7177346b362809908e9f98a10756cf46071099db29bb3696aa0cc` |
| `baseline-a1-val500-a-3676532/predictions.jsonl` and `…-b-3676533/predictions.jsonl` | `ed1c9b4dc79985b3d4a64d82199311c31babf003d7d48f1091a4a77cc7c2ccb3` (both) |
