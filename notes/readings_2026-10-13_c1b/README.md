# Our own checks for the later runs of the comparison (TK-43), from 13 Oct 2026

The script written to read each later run of D19's comparison beside the runs before it, and to apply D19's three-against-three rule at the end. Nothing here is run by any job.

| File | What it is |
|---|---|
| `read_run.py` | One run in detail (its checks, its training beside the pilot's, its paired test), then E and P for every run named, the arm means, and with `--verdict` D19's rule once both arms have three evaluated runs |

| `read_a2_repeat_output.txt` | A2's model evaluated a second time (job `3677326`) against its first evaluation, written by `notes/readings_2026-10-12_c1a/read_c1a.py` (its part 1) on 13 Oct at 00:34. One label in it is wrong for this use: "the pilot merged model: False" only says the weights aren't A1's |
| `read_b1_output.txt` | `read_run.py` on B1 beside A1 and A2. First written automatically on 13 Oct at 09:53; this copy is the re-run after three cosmetic fixes to the script (a label, column widths, a stray header word), with the same numbers |
| `read_a3_output.txt` | `read_run.py` on A3 beside A1, A2 and B1, written automatically on 13 Oct at 17:03. Arm A's three runs are in its parts 3 and 4 |
| `read_a3_extra_output.txt` | `read_b1_extra.py` with A3 as the run read and A1 and A2 as references, 13 Oct at 17:05. With two references the lines "outside the references' range" say little: a third run of the same kind falls outside two others at two steps in three by chance. A3's test answers were copied separately (`predictions.jsonl` `2bd786e1…`, the hash the cluster recorded) |
| `read_b2_output.txt` | `read_run.py` on B2 beside A1, A2, B1 and A3, written automatically on 14 Oct at 02:36 |
| `read_b2_extra_output.txt` | `read_b1_extra.py` with B2 as the run read, A1, A2 and A3 as references, and B1's test answers beside it, 14 Oct at 02:37 |
| `read_b1_extra.py` | A closer look at one arm-B run, written after B1's K3 left its pre-set band: the per-step course of what drifted, the test-set result split by cut-off answers, what the answers look like, and the pass rate beside the cut-off samples |
| `read_b1_extra_output.txt` | Its output for B1, 13 Oct (with part 3b, added after a review) |
| `read_rollouts.py` | When the thinking style appeared in training (TK-45): per run and step, the thinking-style answers among the 512 sampled answers, how they scored against the other answers of the same prompt, the openings, and how the wording drifted. It reads local copies of the runs' rollout files |
| `read_rollouts_output.txt` | Its output for B1, A1 and A2, and for the 2-step rehearsal, 13 Oct at 12:29. The copies are the four archives of job `3677453`; each has the SHA-256 the job printed |
| `read_tk44.py` | The offline probe of trained weights (TK-44): checks first that each run loaded the weights it was meant to (the model folder in `config_env.txt` and the weight file's hash), then prints the job's numbers, our recomputation of K1 and ESS from the raw per-sequence lists, the mismatch by token position and answer length, and TK-44's reading. Parts 3b (per-answer spread) and 6 (the cluster's rejection summary) were added after seeing the three results |
| `read_tk44_after_job1.txt` | Its output after the first job alone (B1's weights with the 8-bit cache), 13 Oct at 13:21, kept because it was committed before the other two jobs had results |
| `read_tk44_output.txt` | Its output for all three jobs beside TK-34's two untrained runs, 13 Oct at 14:07. Parts 1 to 5 are what was printed automatically at 14:03 |
| `read_rollouts_a3_output.txt` | `read_rollouts.py` with A3 added beside B1, A1 and A2, 13 Oct at 17:56, from TK-47's first archive (job `3677656`; SHA-256 `ed983e7a…`, equal on our copy) |
| `read_tk46.py` | The reading of TK-46 (the offline probe on every final model): checks that each run loaded its model and used its engine, prints the job's numbers with our recount, then F8 and F16 per model against TK-44's lines, the one case in which a statement about the arms is made, B1 on the default backend, and our guesses. Tested on 13 Oct on the five runs that existed (it gives TK-44's numbers for them and reports the rest as not there yet) |
| `read_tk46_after_job6.txt` | `read_tk46.py` after the first six probe jobs (A1, A2, A3, and B1 on the default backend), written automatically on 13 Oct at 20:23 and committed before B2's run had ended |
| `make_figure_k3.py` | The one figure of D20, 14 Oct at 15:48: K3 at each training step for the six runs, and K3 of each final model in a fresh engine with the 8-bit cache (TK-46's numbers). Standard library only; writes an SVG. `--paper` (15 Oct) draws the paper's cropped version, turned into `paper/figures/k3_training_and_probe.pdf` by headless Chrome's print-to-PDF (an HTML page of 1200 × 405 px holding the SVG). `C1= C2= C3=` (27 Oct) add arm C of D21 in a third colour; without them the output is byte for byte the old one |
| `png_top_crop.py` | Keeps the top rows of a PNG (QuickLook's thumbnail is square) |
| `read_tk48_output.txt` | `read_tk48.py` on TK-48's twelve 8k jobs, run separately at 05:24 on 15 Oct (the accounting service was down, so the automatic run never started) |
| `read_tk48.py` | TK-48's reading (written 14 Oct, before any 8k result): per model 4k against 8k on E and P, the arms at 8k with the pooled-SD interval and TK-48's words, our guesses scored. Dry-run on the 4k results gives back D19's numbers |
| `read_tk46_output.txt` | `read_tk46.py` after TK-46's analysis `3677681`, 14 Oct at 12:16 (read at 15:36): all sixteen probe runs, F8 and F16 for every final model, the arm statement on F8 (made) and on F16 (not made), our guesses scored |
| `read_b3_output.txt` | `read_run.py` for B3 with `--verdict`, 14 Oct at 11:58: B3's checks and D19's six-run reading on E and P (mixed) |
| `read_b3_extra_output.txt` | `read_b1_extra.py --run B3`, 14 Oct at 12:02: B3's course beside arm A, cut-off answers, wording and thinking style in the test answers, P beside the cut-off samples |
| `read_rollouts_b3_output.txt` | `read_rollouts.py` with B3 beside B2, B1, A1, A2 and A3, 14 Oct at 10:49, from TK-47's third archive (job `3677658`; SHA-256 `ad96b1f9…`, equal on our copy) |
| `read_rollouts_b2_output.txt` | `read_rollouts.py` with B2 beside B1, A1, A2 and A3, 14 Oct at 01:13, from TK-47's second archive (job `3677657`; SHA-256 `d7b87aa5…`, equal on our copy) |
| `read_tk46_after_job8.txt` | `read_tk46.py` after B2's two probe jobs, written automatically on 14 Oct at 03:18 |
| `read_review_8k.py`, `read_review_8k_output.txt` | Our check of a review of the TK-48 reading, 15 Oct at 06:00 (post hoc): E on the problems all six models finish, P on the prompts none cuts off, B's extra gain from the larger cap, and each run's K3 slope by quarter. Reads local copies; standard library only |
| `read_tk49.py`, `read_tk49_output.txt` | Our reading of TK-49 by its fixed rule, written before the data (06:31) and run automatically when job `3678514` ended (06:57), on local copies |
| `read_tk50.py`, `read_tk50_output.txt` | Our reading of TK-50 by its fixed rule, written before the data (07:19) and run automatically when job `3678522` ended (07:32); re-run on the same files after fixing a variable clash that garbled the guesses line |

Outputs of `read_run.py` are added as the runs end.

## read_b1_extra.py

- **Not part of D19's reading.** Every part of it was chosen after seeing B1, so what it shows is description.
- **Part 1** prints, step by step, K3, entropy, gradient norm, the correlation of the rollout's and the trainer's token probabilities, both log-perplexities, reward, answer length and clip ratio for the run and the references, and the first step from which the run stays outside the range the references span.
- **Part 2** splits E by cut-off answers: each model's complete answers, the problems neither of two models cut off, and the problems no trained model cut off. Problems are selected by the outcome there, so it is not a test.
- **Part 3** measures repetition in the answers themselves (the share of an answer's word 8-grams that already occurred earlier in it, and a zlib compression ratio) and counts a few phrases.
- **Part 3b** counts Qwen3's thinking style in the answers (an answer that opens with "Okay" or carries a think tag), lists each model's most common first two words, and splits the run's result into its thinking-style answers and the rest. A review found this; it was recounted here.
- **Part 4** puts each model's pass rate beside its number of cut-off samples. The files give counts per prompt, so "correct over the samples not cut off" is an upper bound.
- **Inputs it needs that are not copied automatically:** each greedy evaluation's `predictions.jsonl` (23 to 43 MB). On 13 Oct the four files were copied by `ssh <login-host> 'cat …/predictions.jsonl'`; each copy has the SHA-256 the cluster recorded for it (E0 `6bfde3e4…`, A1 `6f064fc7…`, A2 `c9fdbcf5…`, B1 `0f105c57…`).

```bash
python3 -I notes/readings_2026-10-13_c1b/read_b1_extra.py --run B1 --metrics B1=<B1's metrics file> A1=<A1's> A2=<A2's> --preds E0=<E0's predictions.jsonl> A1=<A1's> A2=<A2's> B1=<B1's> --pass-rate A1=<A1's pass-rate folder> A2=<A2's> B1=<B1's>
```

## read_run.py

- **Runs are named on the command line,** one `--run-spec` each: name, arm, and the four result folders (run, analysis, greedy evaluation, pass rate). The first must be A1 (the pilot); the last is the run being read.
- **Arm B's own checks:** the two 8-bit overrides in the manifest, the 8-bit cache and Triton backend lines in the log, and K3 inside D19's band (2e-3 to 1e-2) at every step. The evaluators must be BF16 with FlashAttention for both arms.
- **E and P** are recounted from `scores.tsv` and `per_prompt.jsonl`, as in the earlier scripts. E leaves out test row 4656.
- **The rule.** "Hurts" needs all three B below all three A and a difference of the arm means of at least T; "helps" is the mirror image; otherwise "no difference shown", with the 95% interval from the pooled spread of the runs (4 degrees of freedom, t = 2.776).

**Tested on 13 Oct before any arm-B result existed:**
- With A1 and A2 it reproduces the numbers of the stage C1a reading.
- The rule was tried on two made-up arms built from files we already have: the lr 1e-6 model three times as "arm B" gives "hurts"; the three arm-A evaluations again as "arm B" gives "no difference shown".

```bash
python3 notes/readings_2026-10-13_c1b/read_run.py --search <folders with the copies> --run-spec A1,S0C0,run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889,tk26-analysis-3675891,baseline-a1-math5000-3676531,pass-rate-p-a1-3676535 --run-spec A2,S0C0,run-arm-S0C0-s1-b8192-cmp-rs2-3676626,analysis-S0C0-s1-b8192-cmp-rs2-3676627,baseline-S0C0-cmp-rs2-math5000-3676628,pass-rate-p-S0C0-cmp-rs2-3676629
```
