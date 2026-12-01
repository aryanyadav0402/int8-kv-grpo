# Our own checks for stage C1a (TK-42), 12 Oct 2026

The script written to read stage C1a from the raw files, separately from the scripts that ran on the cluster. Nothing here is run by any job.

| File | What it is |
|---|---|
| `read_c1a.py` | The stage's reading in five parts: the repeat evaluation, the run beside the pilot, the paired test, E with D19's rule, and P |
| `read_c1a_early_output.txt` | Its output on 12 Oct at 14:31, with only the repeat evaluation available |
| `read_c1a_full_output.txt` | Its output on 12 Oct at 23:59, written automatically when the chain had ended (all five parts) |

## read_c1a.py

- **A part whose folder isn't there is skipped and says so.** So the same script gave the early reading and gives the full one.
- **Part 1, the repeat evaluation.** The pilot's model evaluated a second time on the test set. It compares the two `scores.tsv` files row by row, by batch and by answer length, and gives the size of the evaluator's own noise.
- **Part 2, the run.** The manifest's checks, the metrics beside the pilot's (windows and every step), validation, memory, and counts of the required log lines.
- **Part 3, the paired test.** The job's result, our recount from `groups.tsv`, and the reward of the two runs compared prompt group by prompt group (they see the same prompts at the same steps).
- **Part 4, E and the rule.** E on the 4,999 test problems, paired tables, and |E(A1) − E(A2)| against T.
- **Part 5, P.** The sampled pass rate on the 256 training prompts, against the pilot's and the untrained model's.

It was tested before the chain ended on stand-in data: the pilot's files as "the run" and the lr 1e-6 model's evaluations as "the new model".

**What it can't check.** The answers themselves (`predictions.jsonl`) and the model folders stay on the cluster; their SHA-256 values are taken there.

```bash
python3 notes/readings_2026-10-12_c1a/read_c1a.py --dir <copies of this stage's folders> --ref <copies of stage C0's folders> --pilot <copies of the pilot's folders> --repeat baseline-a1-math5000-b-3676625
```

SHA-256 of the inputs of the early reading:

| File | SHA-256 |
|---|---|
| `baseline-a1-math5000-b-3676625/scores.tsv` | `d0bf118164f6cbc266872ece46fe739c079167b83351949477cb9ec9edcb9c95` |
| `baseline-a1-math5000-b-3676625/manifest.json` | `08f7e15b6c060844a2cab2826662ee802beade8ffd6c7edd581058bdc7e70866` |
| `baseline-a1-math5000-3676531/scores.tsv` (the first evaluation) | `952406e6f75b3458a9915335f0445f4f03d639875c8d2bf11007fb7e99f7a063` |
| `baseline-a1-math5000-b-3676625/predictions.jsonl` (on the cluster) | `d343f0a9dafcb895dde9d501e99c28d7b2b7603f10cc3a8f2a5af0aba1039019` |

SHA-256 of the inputs of the full reading:

| File | SHA-256 |
|---|---|
| `run-arm-S0C0-s1-b8192-cmp-rs2-3676626/metrics-3676626.jsonl` | `df35b033017d67aea727be44fe52fdfe071fb85c1c806f0291ab2080d8bb786f` |
| `analysis-S0C0-s1-b8192-cmp-rs2-3676627/paired.json` | `1acb2892dba26fb463a4753905d0a5ea1b3b08ac61b5805474d93e4b694aabf9` |
| `analysis-S0C0-s1-b8192-cmp-rs2-3676627/groups.tsv` | `19f60064b3462ab9559220b3e7d12ca66551c97c9392fac71eb16d166f921e68` |
| `baseline-S0C0-cmp-rs2-math5000-3676628/scores.tsv` | `772d8232a64450a3ffafe9e40e99808671d8417a641bd7e83cf86c501c42c7c0` |
| `pass-rate-p-S0C0-cmp-rs2-3676629/per_prompt.jsonl` | `34e40bc434ba0c838034b6b1949cd00e35d8b0b8edfdcc696135efcc9a1efc8e` |
| `tk42-listing-3676630.out` | `533e52503a1f387c6f66b9afd0eb5fa2167c2ef9498b0bca3a47c244be68ca32` |
| `baseline-S0C0-cmp-rs2-math5000-3676628/predictions.jsonl` (on the cluster) | `c9fdbcf57619921d2e064f4a9c92f97e34260d51f459031d9895765d73cd51ec` |

One correction after the first run of the script on this stage: two manifest checks ("no requeue", "native sampler") printed NOT because the submission manifest of this chain lacks two fields the rehearsal's had. They now print "n/a" or use the launcher's own field. The saved outputs are from the corrected script.
