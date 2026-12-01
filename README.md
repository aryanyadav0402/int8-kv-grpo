# Code and saved outputs: int8 KV-cache rollouts in GRPO

This folder holds the code and the saved outputs behind the paper in `paper/main.pdf` (LaTeX source: `paper/main.tex`). The study compares GRPO training of Qwen3-1.7B on rollouts from vLLM's int8 KV cache with training on BF16 rollouts. Read the paper for the results and their limits.

## What is here

| Path | Contents |
|---|---|
| `phase1/`, `phase2/` | the Slurm job scripts and their helpers |
| `mismatch_ref.py` | the reference math for the mismatch between rollout and trainer |
| `notes/readings_*/` | the reading scripts and their saved outputs. `notes/readings_v2/tk56_manifest.json` is the manifest of the replication's reading, which the paper cites for each model's step-44 weight hash |
| `paper/` | the paper's PDF, its LaTeX source, the bibliography and the figures |
| `tools/` | the study's own tools: run checks, archiving and the readings' manifests |
| `tests/` | CPU tests |
| `requirements-ci.txt` | what the tests need on Linux (CPU-only torch) |
| `LICENSE` | the code's licence |
| `MANIFEST.sha256` | the SHA-256 of every other file here |

Not included: project-management notes, model weights and checkpoints, the raw run folders, and the table that traces the paper's numbers to their sources.

## Running things

- Check the copy from this folder: `shasum -a 256 -c MANIFEST.sha256` (macOS) or `sha256sum -c MANIFEST.sha256` (Linux).
- The job scripts and many saved outputs hold absolute paths from the cluster the study ran on, with the account name written as `USER`, and placeholders such as `<account>` and `<node>` for its Slurm account, QOS, partition and host names. Change them to your own.
- The reading scripts' `--self-test` modes need only the Python standard library.
- Tests, on Linux: `pip install pytest -r requirements-ci.txt`, then `python -m pytest tests`.
- The tools in `tools/` were written for the study's own cluster; they need your own.

## Provenance

Made from commit `0ffb1d140323fe16b0a6373800aa74659a41e92c` (2026-12-01) of the study's source repository: 212 files, plus this README, `LICENSE` and `MANIFEST.sha256`. The files are byte-for-byte copies, except for these changes:

- Project-management notes and machine-specific details are not included; cluster paths, account and host names are written as placeholders, some comments, messages and folder names are reworded, and the few parts of files that only served left-out files are removed. The paper's files are exact copies.
- The author's cluster account name is written as `USER`, so cluster paths read `/home/USER/...`, and its numeric ID as `99999`. This changed 69 files.
- With a recorded hash of a file that held that name, anyone could find the name by trying every possible one. So each such hash (a SHA-256 or a git object ID, or its first digits) is replaced by the hash of the file as it is here, or by `withheld` when this copy has no matching file, as for an older version. Hashes of the files edited for this copy are replaced the same way, so the records here match the files here.
- The hashes of the configs that jobs resolved on the cluster are `withheld` too. Those configs hold the same account paths, and their hashes could not match anyone else's paths anyway. A script that checks one, such as a block job script, refuses until you put in your own.

The hash changes touched 17 files, some of them also counted above. Where the frozen-files test, a submission record or a saved output gives the hash of a file, it is of the file here; the file that ran on the cluster differs from it only in the ways listed here.

## Licence

- The code is under the MIT licence: see `LICENSE`.
- The paper, in `paper/`, is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
