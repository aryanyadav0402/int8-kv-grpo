# Grader check: does our grader treat thinking-style answers differently?

Written on 21 Nov 2026 at 07:29 GMT, before reading any answer for it.

## Why

"When Grading Is Not Mode-Invariant" finds that answer extractors can flip the gap between thinking and non-thinking answers. Our E and P scores use verl's MATH grader. It grades the last `\boxed{...}` anywhere in an answer, including inside reasoning, including in an answer cut off at the cap, and after a stray `</think>`. B writes thinking-style answers and A doesn't, so the grader could treat the arms differently.

This is an exploratory check of a measurement, post hoc on v1 and C data. The rules below are fixed before any answer is read.

## Data

**E:** greedy answers to the 5,000 MATH test problems, from `predictions.jsonl` (fields `output`, `score`, `ground_truth`, `finish_reason`).

| Stage | Runs | Where |
|---|---|---|
| 1, on the Mac now | B1, B3, C1, C2, C3 at the 4k cap | `~/Projects/mismatch-lab-results/v*/results/baseline-*/predictions.jsonl` |
| 2, needs copies from the cluster | A1, A2, A3 and B2 at 4k; all nine runs at 8k | home `results/` on the cluster, if their `predictions.jsonl` files exist |

**P cannot be re-graded.** `phase2/sampled_pass_rate.py` saved only the number of correct samples per prompt, not the texts. The paper's 4k P result and "gains more from the 8k cap" both rest on P, so a grader effect there is checkable only by regenerating samples with their texts saved. That is a GPU job.

## Rules

**Grader.** `math_reward_verl_6093e007.py` is verl's `verl/utils/reward_score/math_reward.py` at the pinned commit 6093e007, copied unchanged (SHA-256 `085eb670…`). `default_compute_score` sends `DigitalLearningGmbH/MATH-lighteval` to it.

**Identity check.** R0 must reproduce the recorded `score` on every answer. If it doesn't, nothing else is read.

**Thinking-style** is the test of `notes/readings_2026-10-13_c1b/read_rollouts.py`: the answer opens with "Okay", or contains `<think>` or `</think>`.

**Rules for grading each answer** (all use the same equivalence test, `is_equiv`, on the extracted string):

| Rule | What it grades | Kind |
|---|---|---|
| R0 | the last `\boxed` in the whole answer: the recorded grader | recorded |
| R1 | the last `\boxed` after the last `</think>`, if there is one; otherwise the whole answer | plausible alternative |
| R2 | as R0, but an answer cut off at the cap (`finish_reason` ≠ `stop`) scores 0 | plausible alternative |
| R3 | the first `\boxed` instead of the last | bound |
| R4 | right if any `\boxed` in the answer matches | bound |

**Counts per run, for all answers and for thinking-style ones:**
- n;
- accuracy under R0 to R4;
- answers with no `\boxed`;
- answers with two or more distinct `\boxed` contents;
- answers with a think tag;
- answers cut off at the cap, and how many of those R0 credits.

**What counts as mattering for the paper**, fixed now:
- The check matters if, under R1 or R2, an arm's mean E moves by 1.0 pp or more, or a difference between arm means (B − A, B − C, C − A) moves by 1.0 pp or more.
- R3 and R4 are bounds: reported, not judged.
- Until stage 2's A files are in, only B and C can be compared. B − A is then not read.

## Files

- `read_grader.py`: standard library only. `python3 -I read_grader.py LABEL=PATH ...`.
- `read_grader_output_stage1.txt`: stage 1's output.

## Stage 1 result (read 21 Nov 2026, 07:31 GMT)

Output: `read_grader_output_stage1.txt`. Runs: B1, B3, C1, C2 and C3 at the 4k cap.

- **Identity check passed.** R0 reproduces all 25,000 recorded scores.
- **Nothing matters by the rule above.** Nothing moves by 1.0 pp or more under R1 or R2.
  - B's arm mean moves −0.30 pp (R1) and −0.35 pp (R2). C's moves 0.00 and −0.04.
  - B − C goes from −0.95 to −1.25 pp, a change of −0.30.
- **Where it comes from:** B1. It has 966 thinking-style answers of 5,000 (19%), 620 of them with a think tag.
  - Its accuracy moves −0.56 pp under R1 and −0.66 pp under R2.
  - The grader credits 33 of its 716 cut-off answers, 30 of them thinking-style, from a boxed answer inside reasoning the cap cut short.
  - On thinking-style answers alone, B1 is 72.57% under R0 and 69.67% under R1.
  - B3 has only 19 thinking-style answers, and moves −0.04 pp.
- **Direction.** The recorded grader slightly favours B. If anything, B's E deficit is understated, by about 0.3 pp on the arm mean at 4k.
- **Not read yet:** B − A and C − A (A's files), B2, and 8k. These are stage 2.
- **P** stays unchecked, because its texts were not saved.
  - A direction argument (inferred, not measured): R0's credit for cut-off answers falls mostly at the smaller cap, and in B more than in A (on E at 4k, B1 33, A1 5, A2 0). Removing it would lower B's 4k P more than its 8k P. That would widen, not narrow, "B gains more from the 8k cap".

**Stage 2 needs** the `predictions.jsonl` of A1 (`baseline-a1-math5000-3676531`), A2 (`…-3676628`), A3 (`…-3677323`) and B2 (`…-3677466`) at 4k, and of the nine 8k runs. They would be copied read-only from home `results/` on the cluster: about 35 to 40 MB each, roughly 500 MB in all, if those files exist.

## Stage 2 result (read 21 Nov 2026, 07:44 GMT)

**Inputs.** The 13 remaining `predictions.jsonl` files were copied read-only into `~/Projects/mismatch-lab-results/`, each SHA-256 equal to the cluster's. Output: `read_grader_output_stage2.txt`, for all 18 E runs (A, B and C at 4k and 8k).

- **Identity check passed.** R0 reproduces all 90,000 recorded scores.
- **README's rule: nothing matters.** Nothing moves by 1.0 pp or more under R1 or R2.
  - At 4k, B's arm mean moves −0.45 pp (R1) and −0.51 pp (R2); A's moves 0.00 and −0.04. B − A goes from −0.81 to −1.26 / −1.28 pp.
  - At 8k, B − A goes from +1.51 to +1.36 / +1.38.
  - B2 moves most of any run: −0.74 / −0.82 pp. It has 576 thinking-style answers, and the grader credits 41 of its cut-off answers.
- **Direction.** The recorded grader favours B at 4k. It makes B's 4k deficit look smaller, and B's extra gain from the 8k cap look smaller by about 0.3 pp.

**Added after reading stage 2 (post hoc): the paper's own E sentences under R1 and R2.** README's rule judged arm means only, but under R1 and R2 B's runs also spread more. `read_grader_verdicts.py` applies D19's rule exactly as `read_run.py` does: 4,999 problems without row 4656, pooled spread, 4 df, T = 1.77 pp. Output: `read_grader_verdicts_output.txt`.
- **Identity:** R0 reproduces the paper, −0.81 pp (−1.43 to −0.20), and the earlier Welch interval for the gain, −0.18 to +4.82 against −0.17 to +4.83.
- **E at 4k:** the verdict stays "no difference shown" under R1 and R2. But the interval becomes −2.22 to −0.30 (R1) and −2.34 to −0.22 (R2), so **"the interval excludes a loss as large as T" (paper, Results) holds only under the recorded grader.** v1.1 must qualify it.
- **E at 8k:** no change.
- **E gain from the 8k cap:** B − A becomes +2.62 (R1) and +2.66 (R2). The intervals still include 0, so "gains more from 8k" on E stays unsupported, as found earlier.
- **P stays unchecked,** because its texts were not saved.
