#!/usr/bin/env python3
"""GPU-hours of the second study (D25, v3), from Slurm's accounting, for the paper's compute appendix. Written
on 26 Nov 2026. For every job ID below (the study's own jobs, from the decision log), sacct's allocation-level
record (-X): GPUs allocated (AllocTRES gres/gpu) times elapsed time. Job groups:
  training   run 1 (3690747) and the three block jobs (3743529 to 3743531; each also ran its four CPU copies)
  follow-ups run 1's E4k, P4k, F8 and F16 (3690749 to 3690752), P4k's rerun 3743903, and blocks 1 to 3's twenty each
             (3691649 to 3691703: E4k, P4k, F8, F16 and a listing per run)
  alpha      3691704
  scoring    the 24 v3 scoring jobs (3743852, 3743876, 3743879 to 3743900) and D24's four descriptive ones (3743877,
             3743878, 3743901, 3743902), with any still running counted to now
Usage (on the cluster's head node; standard library only): python3 -I v3_gpu_hours.py
"""
import re
import subprocess

GROUPS = {
    "training": [3690747, 3743529, 3743530, 3743531],
    "follow-ups": [3690749, 3690750, 3690751, 3690752, 3743903] + list(range(3691649, 3691704)),
    "alpha": [3691704],
    "scoring, v3 (24 jobs)": [3743852, 3743876] + list(range(3743879, 3743901)),
    "scoring, D24 descriptive (4 jobs)": [3743877, 3743878, 3743901, 3743902],
}


def hours(elapsed):
    d = 0
    if "-" in elapsed:
        d, elapsed = elapsed.split("-")
    parts = [int(x) for x in elapsed.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(d) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600


total = 0.0
reading = 0.0  # everything the confirmatory reading used: all groups but D24's descriptive scorings
for name, ids in GROUPS.items():
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(map(str, ids)), "-o",
                          "JobID,State,Elapsed,AllocTRES"], capture_output=True, text=True).stdout
    gh, n, states = 0.0, 0, {}
    for line in out.splitlines():
        jid, state, el, tres = line.split("|")
        if int(jid.split("_")[0]) not in ids:
            continue
        gpus = int(re.search(r"gres/gpu=(\d+)", tres).group(1)) if "gres/gpu=" in tres else 0
        gh += gpus * hours(el)
        n += 1
        states[state.split()[0]] = states.get(state.split()[0], 0) + 1
    total += gh
    if not name.startswith("scoring, D24"):
        reading += gh
    print("%-36s %3d jobs (%s): %.1f GPU-hours" % (name, n, ", ".join("%s %d" % kv for kv in sorted(states.items())), gh))
print("%-36s %.1f GPU-hours" % ("the reading's jobs (all but D24's)", reading))
print("%-36s %.1f GPU-hours" % ("all", total))
