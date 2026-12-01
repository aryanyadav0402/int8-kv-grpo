#!/usr/bin/env python3
"""A closer look at one arm-B run beside the arm-A runs (our check, 13 Oct 2026).

read_run.py gives the reading D19 fixed. This script adds what was looked at after B1's
K3 left its pre-set band: the per-step course of the quantities that drifted, the test-set
result split by cut-off answers, what the answers themselves look like (repetition, phrases,
and Qwen3's thinking style appearing in the answer although thinking is switched off; the
last was found by a separate review on 13 Oct and recounted here), and the pass rate
beside the number of cut-off samples. Standard library only (Python 3.9). Nothing here is run
by any job.

    python3 -I read_b1_extra.py \
        --metrics B1=PATH A1=PATH A2=PATH \
        --preds E0=PATH A1=PATH A2=PATH B1=PATH \
        --pass-rate A1=DIR A2=DIR B1=DIR \
        --run B1

--metrics: a run's metrics-<job>.jsonl. --preds: a greedy evaluation's predictions.jsonl
(it stays on the cluster; copy it first). --pass-rate: a pass-rate job's folder.
--run names the run being read; every other name is a reference.
"""
import argparse
import collections
import json
import os
import re
import statistics as st
import zlib

LEFT_OUT = 4656  # the one training problem inside the MATH test file (TK-40's overlap check)

COURSE = [
    ("rollout_corr/k3_kl", "K3", "%.2e"),
    ("actor/entropy", "entropy", "%.3f"),
    ("actor/grad_norm", "gradient norm", "%.3f"),
    ("training/rollout_actor_probs_pearson_corr", "corr. of rollout and trainer probs", "%.4f"),
    ("rollout_corr/rollout_log_ppl", "rollout log-ppl", "%.4f"),
    ("rollout_corr/training_log_ppl", "trainer log-ppl", "%.4f"),
    ("critic/score/mean", "reward", "%.4f"),
    ("response_length/mean", "answer length", "%.0f"),
    ("response_length/clip_ratio", "clip ratio", "%.4f"),
]

PHRASES = [
    ("let me / let's", r"(?i)\blet me\b|\blet's\b"),
    ("verify / check / confirm", r"(?i)\b(verify|verif\w*|check|double-check|confirm)"),
    ("wait", r"(?i)\bwait\b"),
    ("alternativ", r"(?i)alternativ"),
    ("step", r"(?i)\bstep\b"),
    ("\\boxed", r"\\boxed"),
]


def pairs(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit("expected NAME=PATH, got %r" % it)
        out[k] = v
    return out


def load_metrics(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["step"]] = r["data"]
    return out


def quantile(values, p):
    v = sorted(values)
    return v[int(p * (len(v) - 1))]


def compression(text):
    b = text.encode("utf-8")
    return len(zlib.compress(b, 9)) / max(1, len(b))


def repeated_8grams(text):
    """Share of word 8-grams that already occurred earlier in the same answer."""
    w = text.split()
    if len(w) < 9:
        return 0.0
    seen, rep = set(), 0
    total = len(w) - 7
    for i in range(total):
        g = tuple(w[i:i + 8])
        if g in seen:
            rep += 1
        else:
            seen.add(g)
    return rep / total


def part_course(metrics, run):
    refs = [k for k in metrics if k != run]
    print("=== part 1: the course of %s beside %s" % (run, ", ".join(refs)))
    steps = [s for s in sorted(metrics[run]) if s >= 1]
    for key, name, fmt in COURSE:
        print("-- %s (step: %s | %s)" % (name, run, " | ".join(refs)))
        cells = []
        for s in steps:
            vals = [metrics[k].get(s, {}).get(key) for k in [run] + refs]
            cells.append("%2d: " % s + " | ".join((fmt % v) if v is not None else "-" for v in vals))
        for i in range(0, len(cells), 4):
            print("   " + "    ".join(cells[i:i + 4]))
        # first step from which the run stays outside the range the references span
        outside = []
        for s in steps:
            v = metrics[run][s].get(key)
            rv = [metrics[k][s].get(key) for k in refs if s in metrics[k] and metrics[k][s].get(key) is not None]
            outside.append(v is not None and len(rv) == len(refs) and (v < min(rv) or v > max(rv)))
        first = None
        for i in range(len(steps)):
            if all(outside[i:]):
                first = steps[i]
                break
        print("   outside the references' range at %d of %d steps; stays outside from step %s to the end"
              % (sum(outside), len(steps), first))
    print()


def load_preds(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["index"]] = r
    return out


def part_test(preds, run):
    names = list(preds)
    idx = [i for i in sorted(preds[run]) if i != LEFT_OUT]
    print("=== part 2: the greedy test-set result split by cut-off answers (%d problems)" % len(idx))
    for k in names:
        p = preds[k]
        length = [p[i]["response_length"] for i in idx]
        own = [i for i in idx if not p[i]["clipped"]]
        cut = [i for i in idx if p[i]["clipped"]]
        print("%s: E %.4f | cut off %d (%.2f%%) | length mean %.0f, median %d, 75th pct %d"
              % (k, sum(p[i]["score"] for i in idx) / len(idx), len(cut), 100 * len(cut) / len(idx),
                 st.mean(length), quantile(length, .5), quantile(length, .75)))
        print("    its complete answers: n %d, length mean %.0f median %d, accuracy %.4f | cut off but scored right: %d"
              % (len(own), st.mean(p[i]["response_length"] for i in own),
                 quantile([p[i]["response_length"] for i in own], .5),
                 sum(p[i]["score"] for i in own) / len(own), sum(1 for i in cut if p[i]["score"] == 1.0)))
    for a in names:
        if a == run or a == "E0":
            continue
        pa, pb = preds[a], preds[run]
        only_a = [i for i in idx if pa[i]["score"] == 1 and pb[i]["score"] == 0]
        only_b = [i for i in idx if pa[i]["score"] == 0 and pb[i]["score"] == 1]
        neither = [i for i in idx if not pa[i]["clipped"] and not pb[i]["clipped"]]
        ca = set(i for i in idx if pa[i]["clipped"])
        cb = set(i for i in idx if pb[i]["clipped"])
        print("%s against %s: only %s right %d (%s cut off in %d of them); only %s right %d (%s cut off in %d of them)"
              % (a, run, a, len(only_a), run, sum(pb[i]["clipped"] for i in only_a),
                 run, len(only_b), a, sum(pa[i]["clipped"] for i in only_b)))
        print("    neither cut off (%d problems): %s %.4f, %s %.4f, difference %+.2f pp"
              % (len(neither), a, sum(pa[i]["score"] for i in neither) / len(neither),
                 run, sum(pb[i]["score"] for i in neither) / len(neither),
                 100 * (sum(pb[i]["score"] for i in neither) - sum(pa[i]["score"] for i in neither)) / len(neither)))
        print("    cut off: %s %d, %s %d, both %d, only %s %d, only %s %d"
              % (a, len(ca), run, len(cb), len(ca & cb), a, len(ca - cb), run, len(cb - ca)))
        only_cb = cb - ca
        if only_cb and "E0" in preds:
            print("    on the %d problems only %s cut off: %s scored %.3f and the untrained model %.3f"
                  % (len(only_cb), run, a, sum(pa[i]["score"] for i in only_cb) / len(only_cb),
                     sum(preds["E0"][i]["score"] for i in only_cb) / len(only_cb)))
    trained = [k for k in names if k != "E0"]
    common = [i for i in idx if not any(preds[k][i]["clipped"] for k in trained)]
    print("on the %d problems no trained model cut off: " % len(common)
          + "; ".join("%s accuracy %.4f, mean length %.0f"
                      % (k, sum(preds[k][i]["score"] for i in common) / len(common),
                         st.mean(preds[k][i]["response_length"] for i in common)) for k in names))
    print("   (problems are selected by the outcome here, so this is a description, not a test)")
    print()
    return idx, common


def part_text(preds, idx, common):
    names = list(preds)
    print("=== part 3: what the answers look like")
    print("repeated: share of an answer's word 8-grams that already occurred earlier in it; "
          "compression: zlib size over text size (lower is more repetitive)")
    for label, pick in (("all answers", lambda p, i: True),
                        ("cut-off answers", lambda p, i: p[i]["clipped"]),
                        ("complete answers", lambda p, i: not p[i]["clipped"])):
        print("-- %s" % label)
        for k in names:
            p = preds[k]
            ids = [i for i in idx if pick(p, i)]
            rep = [repeated_8grams(p[i]["output"]) for i in ids]
            comp = [compression(p[i]["output"]) for i in ids]
            print("   %s n %d | repeated mean %.3f median %.3f | more than half repeated: %d (%.1f%%) | "
                  "under a tenth repeated: %d (%.1f%%) | compression median %.3f"
                  % (k, len(ids), st.mean(rep), quantile(rep, .5), sum(1 for x in rep if x > .5),
                     100 * sum(1 for x in rep if x > .5) / len(ids), sum(1 for x in rep if x < .1),
                     100 * sum(1 for x in rep if x < .1) / len(ids), quantile(comp, .5)))
    print("-- mean count per answer, on the %d problems no trained model cut off" % len(common))
    for name, pattern in PHRASES:
        rx = re.compile(pattern)
        print("   %-26s " % name + "  ".join(
            "%s %.2f" % (k, st.mean(len(rx.findall(preds[k][i]["output"])) for i in common)) for k in names))
    print("   %-26s " % "tokens" + "  ".join(
        "%s %.0f" % (k, st.mean(preds[k][i]["response_length"] for i in common)) for k in names))
    print()


def think_style(text):
    """Qwen3's thinking style in the answer channel: opens with "Okay", or carries a think tag."""
    return text.lstrip().startswith("Okay") or "<think>" in text or "</think>" in text


def part_style(preds, idx, run):
    names = list(preds)
    print("=== part 3b: thinking style in the answer (thinking is switched off in every run)")
    for k in names:
        p = preds[k]
        out = [p[i]["output"] for i in idx]
        opener = collections.Counter(" ".join(o.lstrip().split()[:2]) for o in out)
        print("%s: opens with 'Okay' %d | has '</think>' %d | opens with '</think>' %d | has '<think>' %d | "
              "any of these %d (%.1f%%)"
              % (k, sum(o.lstrip().startswith("Okay") for o in out), sum("</think>" in o for o in out),
                 sum(o.lstrip().startswith("</think>") for o in out), sum("<think>" in o for o in out),
                 sum(think_style(o) for o in out), 100 * sum(think_style(o) for o in out) / len(out)))
        print("    most common first two words: " + "; ".join("%r %d" % kv for kv in opener.most_common(5)))
    mine = preds[run]
    groups = (("thinking-style answers of %s" % run, [i for i in idx if think_style(mine[i]["output"])]),
              ("its other answers", [i for i in idx if not think_style(mine[i]["output"])]))
    for label, ids in groups:
        if not ids:
            continue
        print("-- %s: %d problems" % (label, len(ids)))
        for k in [run] + [n for n in names if n != run]:
            p = preds[k]
            done = [i for i in ids if not p[i]["clipped"]]
            print("   %s on these problems: accuracy %.4f | cut off %.1f%% | mean length %.0f | accuracy of its complete answers %.4f"
                  % (k, sum(p[i]["score"] for i in ids) / len(ids), 100 * sum(p[i]["clipped"] for i in ids) / len(ids),
                     st.mean(p[i]["response_length"] for i in ids), sum(p[i]["score"] for i in done) / len(done)))
    print("   (the two groups are chosen by what %s wrote, so the comparison inside a group is a description)" % run)
    print()


def part_pass(dirs):
    print("=== part 4: the sampled pass rate beside the number of cut-off samples")
    for k, d in dirs.items():
        s = json.load(open(os.path.join(d, "summary.json")))
        n, c, cut = s["scored_samples"], s["correct"], s["n_clipped"]
        rows = [json.loads(l) for l in open(os.path.join(d, "per_prompt.jsonl"))]
        assert sum(r["k_correct"] for r in rows) == c and sum(r["n_clipped"] for r in rows) == cut
        print("%s: P %.4f (%d of %d) | cut off %d (%.1f%%) | correct over the samples not cut off: %.4f "
              "| mean length %.0f, median %.0f"
              % (k, c / n, c, n, cut, 100 * cut / n, c / (n - cut), s["mean_response_length"],
                 s["median_response_length"]))
    print("   (the files give counts per prompt, not per sample: 'correct over the samples not cut off' "
          "counts a cut-off sample that scored right in the numerator, so it is an upper bound)")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+")
    ap.add_argument("--preds", nargs="+")
    ap.add_argument("--pass-rate", nargs="+", dest="pass_rate")
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    if a.metrics:
        part_course({k: load_metrics(v) for k, v in pairs(a.metrics).items()}, a.run)
    if a.preds:
        preds = {k: load_preds(v) for k, v in pairs(a.preds).items()}
        idx, common = part_test(preds, a.run)
        part_text(preds, idx, common)
        part_style(preds, idx, a.run)
    if a.pass_rate:
        part_pass(pairs(a.pass_rate))


if __name__ == "__main__":
    main()
