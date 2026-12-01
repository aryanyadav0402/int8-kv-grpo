#!/usr/bin/env python3
"""Our reading of the retraining (D25, fixed at 12:18 GMT on 27 Oct 2026 and amended after a review,
before any new run). Written before any new run's data; standard library only.

Twelve runs: arms A (BF16, FlashAttention), AT (BF16, Triton), B (int8, Triton), C (int8, Triton, token-level TIS cap 2)
in three seed blocks. Every contrast is paired by block: three within-block differences d_b, and the 95% interval
mean(d) +- 4.303 * sd(d) / sqrt(3) (2 df). With three blocks, three agreeing signs have a one-sided sign-test p of 0.125.

Amended on 28 Oct 2026, before any new run (D25 amended after the scorer diagnostic, job 3689849): under the int8
cache, fixed-text K3 is dominated by one or a few tokens per scoring whose replayed engine log-prob falls far below
the trainer's (one token at l of about 11 to 18 multiplied K3 by 14 to 17,000), while k2 and the mean |l| repeat.
So the fixed-text statistic is k2_fix = mean of l^2 / 2 (l = log pi_trainer - log pi_engine), with the mean |l| beside
it as the pre-registered robustness check; K3_fix is a description only.

P1 (primary): step-44 log k2_fix under int8 on the common corpus (7 sources x 1,024 answers, each source weighted
    equally, token means within a source), B - AT. "Int8-cache training increased the fixed-text engine-trainer
    discrepancy" if all three d_b > 0 and the paired interval excludes 0. Reported beside it: the same contrast on
    log mean |l|; the cache-specific difference [log k2_fix(int8) - log k2_fix(BF16)] of B minus that of AT; B - A
    (the replication contrast).
R1: alpha at layer 14, B - AT: "cache-specific drift along the thinking direction" if all three d_b > 0 and the paired
    interval is above 0; B - A reported separately.
R2: AT - A on alpha, log k2_fix (int8) and log F8: an interval containing 0 is "backend effect unresolved".
R5: C - B on alpha and log k2_fix (int8): a paired interval below 0 is "TIS reduced the drift / the discrepancy within
    44 steps"; C - AT and C - A reported; no equivalence claim.
Secondary (descriptions): own-sample F8 and F16 by v1's lines; E and P at 4k; entropy over steps 34-44; step 22;
    K3_fix and its extreme tokens.
Snapshot (3 Nov 2026 12:00 GMT): with fewer than three complete blocks, only provisional descriptions. The
    confirmatory reading is done once, when all 12 runs and their step-44 scoring are complete.
Checks (D25 as amended on 28 Oct, after a review): a made P1, R2 or R5 statement is "protocol-dependent"
    (broader claim withheld) if, rescored by forced decoding (V2, key "int8_decode") or with the alternative batching
    and order (V3, key "int8_alt"), any block's difference changes sign or the paired mean moves by more than 25% of
    its primary value. Concentration (descriptions): leave-one-source-out and leave-one-prompt-out sensitivity of P1's
    contrast, and each source's tails when the scorer records them (an envelope field "tails").
Gate (D25 as amended: "If V1 fails for a model, or any G2 or G5 check does, that model's scores are not used, the
    statements that need them are not read"; added on 21 Nov 2026 after a review of TK-57, before the confirmatory
    reading; no statistic, rule or threshold changed). Before any per_prompt.json of a TK-57 scoring job is loaded,
    its run folder needs: exit_code.txt equal to 0; corpus.json with completed true, no error and smoke false; at step
    44, V1 passed for all seven sources in both caches and G2 checked and passed (step 22 is scored main only, so it
    has neither); G5 recorded as zero for every score set read; and every per_prompt.json read with the SHA-256 that
    corpus.json lists. Paths are built from the run folder, the score set and the source, never globbed
    (<set>_repeat/<source>/ carries the same texts name). A job that fails is reported, its scores are never loaded,
    and every statement that needs them prints "not read (check failed: ...)".

Input: a manifest JSON, built from the chain's folders after the runs:
{"alpha_json": PATH, "models": {"<arm>-b<block>": {"arm": "A"|"AT"|"B"|"C", "block": 1|2|3, "alpha_key": NAME,
   "fixed_text": {"44": RUN, "22": RUN}, "f8": DIR, "f16": DIR, "e4k": DIR, "p4k": DIR, "metrics": PATH}}}
where RUN is the model's TK-57 scoring job folder at that step (tk57-<name>-<job id>, with exit_code.txt, corpus.json
and <set>/<source>/per_prompt.json for the score sets int8 and bf16, and at step 44 int8_decode and int8_alt too).
Usage: python3 -I notes/readings_v2/read_tk56.py MANIFEST.json
       python3 -I notes/readings_v2/read_tk56.py --self-test DIR
"""
import hashlib
import json
import math
import os
import random
import sys

ARMS = ["A", "AT", "B", "C"]
BLOCKS = [1, 2, 3]
SOURCES = ["untrained_int8", "A1", "A2", "A3", "B1", "B2", "B3"]
T2 = 4.302652729911275  # t(0.975, 2 df)
LEFT_OUT = 4656  # the test problem that is also a training problem, left out as in v1 (read_tk51.py)


def paired(ds):
    m = sum(ds) / len(ds)
    sd = math.sqrt(sum((d - m) ** 2 for d in ds) / (len(ds) - 1))
    h = T2 * sd / math.sqrt(len(ds))
    return m, m - h, m + h


# per_prompt rows are [n, sum K3, sum |l|, sum l^2] per position bucket: (index of the sum, divisor per token)
STATS = {"k3": (1, 1.0), "mabs": (2, 1.0), "k2": (3, 2.0)}


def fix_stat(paths, stat, equal_prompt=False, drop_source=None, drop_prompt=None):
    """Equal weight per source; within a source, the token-weighted (or equal-prompt) mean of K3, |l| or l^2 / 2.
    drop_source / drop_prompt leave one source or one prompt id out (the concentration descriptions)."""
    i, div = STATS[stat]
    per_source = {}
    for path in paths:
        d = _load(path)
        src = d["texts"]
        assert src not in per_source, ("duplicate source", src, path)
        rows = {p: row for p, row in d["per_prompt"].items() if p != drop_prompt}
        if equal_prompt:
            vals = []
            for p, row in rows.items():
                n = sum(row[b][0] for b in row)
                if n:
                    vals.append(sum(row[b][i] for b in row) / (div * n))
            per_source[src] = sum(vals) / len(vals)
        else:
            n = sum(row[b][0] for row in rows.values() for b in row)
            s = sum(row[b][i] for row in rows.values() for b in row)
            per_source[src] = s / (div * n)
    assert sorted(per_source) == sorted(SOURCES), ("sources", sorted(per_source))
    kept = {s: v for s, v in per_source.items() if s != drop_source}
    return sum(kept.values()) / len(kept), per_source


_CACHE = {}


def _load(path):
    if path not in _CACHE:
        _CACHE[path] = json.load(open(path))
    return _CACHE[path]


FIXED_KEYS = ("int8", "bf16", "int8_decode", "int8_alt")  # the score sets read; int8 and bf16 are every job's main


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gate(run, step):
    """D25's checks on one TK-57 scoring job (see the docstring), before any of its scores is loaded.
    Returns (reasons, paths): the job passes if reasons is empty; paths maps each score set read to its seven
    per_prompt.json files in SOURCES order."""
    assert isinstance(run, str), ("fixed_text must map each step to its scoring job's run folder", run)
    reasons = []
    try:
        with open(os.path.join(run, "exit_code.txt")) as f:
            code = f.read().strip()
    except (IOError, OSError):
        code = None
    if code != "0":
        reasons.append("exit_code.txt is %s" % ("missing" if code is None else repr(code)))
    try:
        with open(os.path.join(run, "corpus.json")) as f:
            index = json.load(f)
    except (IOError, OSError, ValueError) as e:
        return reasons + ["corpus.json unreadable (%s)" % e.__class__.__name__], {}
    if index.get("completed") is not True:
        reasons.append("corpus.json completed is %r" % index.get("completed"))
    if "error" in index:
        reasons.append("corpus.json error: %s" % index["error"])
    if index.get("smoke") is not False:
        reasons.append("corpus.json smoke is %r" % index.get("smoke"))
    if step == "44":
        v1 = index.get("V1") or {}
        bad = ["%s/%s" % (c, s) for c in ("int8", "bf16") for s in SOURCES
               if ((v1.get(c) or {}).get(s) or {}).get("passed") is not True]
        if bad:
            reasons.append("V1 not passed for %s" % ", ".join(bad))
        g2 = index.get("G2") or {}
        if not (g2.get("status") == "checked" and g2.get("passed") is True):
            reasons.append("G2 status %r, passed %r" % (g2.get("status"), g2.get("passed")))
    files, g5, paths = index.get("files") or {}, index.get("G5") or {}, {}
    for key in FIXED_KEYS:
        if key not in ("int8", "bf16") and key not in (index.get("outputs") or {}):
            continue  # V2 and V3 exist at step 44 only; the reading says so where they are needed
        paths[key] = []
        for src in SOURCES:
            rel = "/".join((key, src, "per_prompt.json"))  # corpus.json's file keys, relative to the run folder
            path = os.path.join(run, key, src, "per_prompt.json")
            if rel not in files:
                reasons.append("%s not listed in corpus.json" % rel)
            elif not os.path.isfile(path):
                reasons.append("%s missing" % rel)
            elif _sha256(path) != files[rel]:
                reasons.append("%s SHA-256 differs from corpus.json" % rel)
            record = (g5.get(key) or {}).get(src)
            if not record or any(v != 0 for v in record.values()):
                reasons.append("G5 %s/%s is %r" % (key, src, record))
            paths[key].append(path)
    return reasons, paths


class NotRead(object):
    """What a contrast gets when a model it needs failed the gate: empty, so it is never 'made'."""

    def __init__(self, models):
        self.models = models

    def __len__(self):
        return 0

    def __str__(self):
        return "not read (check failed: %s)" % ", ".join(self.models)


def probe_k3(path, want_model=None, want_sha=None):
    """K3 of a probe folder, with read_tk51.py's identity checks on the model folder and weight hash."""
    j = json.load(open(os.path.join(path, "analysis", "summary.json")))
    assert len(j["configs"]) == 1
    c = j["configs"][0]
    gen = c["generation"]
    if want_model is not None:
        assert gen.get("model") == want_model, ("probe model", path, gen.get("model"), want_model)
    if want_sha is not None:
        sha = open(os.path.join(path, "model_sha256.txt")).read().split()[0]
        assert sha == want_sha, ("probe weight hash", path, sha, want_sha)
    return c["stats"][c["primary"]]["k3"]


def prompt_signature(path):
    """Per-step (prompt_length mean, min, max) from a run's metrics: the fingerprint of its prompt order."""
    sig = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            d = r.get("data", r)
            if "prompt_length/mean" in d:
                sig[int(r["step"])] = (d["prompt_length/mean"], d["prompt_length/min"], d["prompt_length/max"])
    assert sorted(sig) == list(range(1, 45)), ("prompt-length records", path, len(sig))
    return [sig[s] for s in range(1, 45)]


def scores(path):
    rows = []
    for n, line in enumerate(open(os.path.join(path, "scores.tsv"))):
        i, s, c, length, fin = line.rstrip("\n").split("\t")
        assert int(i) == n
        rows.append(int(float(s)))
    return rows


def prate(path):
    s = json.load(open(os.path.join(path, "summary.json")))
    assert s["n_prompts"] == 256 and s["samples_per_prompt"] == 8 and s["scored_samples"] == 2048
    return s["correct"] / 2048


def entropy_late(path):
    vals = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            d = r.get("data", r)
            if "actor/entropy" in d:
                vals[int(r["step"])] = d["actor/entropy"]
    assert sorted(vals) == list(range(1, 45)), "entropy steps"
    return sum(vals[s] for s in range(34, 45)) / 11


def statement(ds, rule):
    m, lo, hi = paired(ds)
    if rule == "positive":
        made = all(d > 0 for d in ds) and lo > 0
    elif rule == "negative":
        made = hi < 0
    else:
        made = None
    return m, lo, hi, made


def verdict(ds, rule):
    m, lo, hi = paired(ds)
    if rule == "positive":
        return all(d > 0 for d in ds) and lo > 0
    if rule == "negative":
        return hi < 0
    return lo > 0 or hi < 0  # R2: the interval excludes 0 in either direction


def protocol_check(contrast, x, y, rule, made, diffs, provisional):
    """D25 as amended: a made statement is protocol-dependent if V2 (forced decode) or V3 (alternative batching and
    order) flips any block's sign or moves the paired mean by more than 25% of its primary value."""
    prim = diffs(x, y, ("k2fix", "44", "int8"), True)
    if isinstance(prim, NotRead):
        print("   %s protocol check: %s" % (contrast, prim))
        return prim
    if prim is None or len(prim) < 3:
        print("   %s protocol check: not available" % contrast)
        return None
    made = verdict(prim, rule if rule else None)
    mp = sum(prim) / len(prim)
    dependent = False
    for name, key in (("V2 forced decode", "int8_decode"), ("V3 alternative batching and order", "int8_alt")):
        alt = diffs(x, y, ("k2fix", "44", key), True)
        if alt is None:
            print("   %s %s - %s under %s: NOT AVAILABLE (the check is required before the confirmatory reading)" % (contrast, x, y, name))
            dependent = None if dependent is False else dependent
            continue
        ma = sum(alt) / len(alt)
        flips = [b for b, (p, a) in enumerate(zip(prim, alt), 1) if (p > 0) != (a > 0)]
        moved = abs(ma - mp) > 0.25 * abs(mp)
        print("   %s %s - %s under %s: per block %s; mean %+.4f against %+.4f; sign flips in blocks %s; moved > 25%%: %s" % (
            contrast, x, y, name, ", ".join("%+.4f" % d for d in alt), ma, mp, flips or "none", moved))
        if made and (flips or moved) and dependent is not None:
            dependent = True
    if made and not provisional:
        if dependent is None:
            print("   -> %s: the checks are incomplete; the statement is not read until they are done" % contrast)
        else:
            print("   -> %s: %s" % (contrast, "PROTOCOL-DEPENDENT: the broader claim is withheld" if dependent
                                    else "stable under V2 and V3"))
    return dependent


def concentration(gated, complete, excluded):
    """Descriptions: leave-one-source-out and leave-one-prompt-out sensitivity of P1's contrast; tails if recorded."""
    keys = [("B-b%d" % b, "AT-b%d" % b) for b in complete]
    bad = [k for pair in keys for k in pair if (k, "44") in excluded]
    if bad:
        print("   concentration: %s" % NotRead(bad))
        return
    paths = {}
    for kb, ka in keys:
        for k in (kb, ka):
            ft = gated.get(k, {}).get("44", {})
            if "int8" not in ft:
                print("   concentration: %s has no step-44 int8 scores" % k)
                return
            paths[k] = ft["int8"]
    if len(keys) < 2:
        return

    def mean_contrast(**kw):
        ds = [math.log(fix_stat(paths[kb], "k2", **kw)[0]) - math.log(fix_stat(paths[ka], "k2", **kw)[0]) for kb, ka in keys]
        return sum(ds) / len(ds), ds

    base, _ = mean_contrast()
    print("   concentration (descriptions), P1's B - AT on log k2, mean over blocks %+.4f:" % base)
    for src in SOURCES:
        m, ds = mean_contrast(drop_source=src)
        print("     without %-15s %+.4f (blocks: %s)" % (src, m, ", ".join("%+.3f" % d for d in ds)))
    prompts = sorted(_load(paths[keys[0][0]][0])["per_prompt"])
    loo = [(mean_contrast(drop_prompt=p)[0], p) for p in prompts]
    lo, hi = min(loo), max(loo)
    print("     leaving one prompt out (all sources): the mean ranges from %+.4f (without %s) to %+.4f (without %s)" % (
        lo[0], lo[1], hi[0], hi[1]))
    for k in sorted(paths):
        for path in paths[k]:
            d = _load(path)
            t = d.get("tails")
            if t:
                total = sum(row[b][3] for row in d["per_prompt"].values() for b in row)
                print("     %-6s %-15s l>5: %d, l<-5: %d, min %.2f, max %.2f, share of the k2 sum from |l|>5: %.4f" % (
                    k, d["texts"], t["n_gt5"], t["n_lt_minus5"], t["min_l"], t["max_l"], t["sum_l2_abs_gt5"] / total))


def read(man):
    models = man["models"]
    complete = [b for b in BLOCKS if all("%s-b%d" % (a, b) in models for a in ARMS)]
    print("=== blocks complete: %s of 3" % complete)
    provisional = len(complete) < 3
    if provisional:
        print("   FEWER THAN THREE COMPLETE BLOCKS: provisional descriptive results only (D25's snapshot rule); no statement is read.")
    print("\n=== gate: D25's checks on each scoring job, before any of its scores is loaded")
    gated, excluded = {}, {}
    for b in BLOCKS:
        for a in ARMS:
            key = "%s-b%d" % (a, b)
            for step, run in sorted(models.get(key, {}).get("fixed_text", {}).items()):
                reasons, paths = gate(run, step)
                if reasons:
                    excluded[key, step] = reasons
                    print("   %s step %s: FAILED, its scores are not used: %s" % (key, step, "; ".join(reasons)))
                else:
                    gated.setdefault(key, {})[step] = paths
                    print("   %s step %s: passed (%s)" % (key, step, ", ".join(paths)))
    alpha = json.load(open(man["alpha_json"]))["models"] if man.get("alpha_json") else {}
    val = {}
    for key, m in models.items():
        v = {}
        ft = gated.get(key, {})
        for step in ("44", "22"):
            for cache in ("int8", "bf16", "int8_decode", "int8_alt"):
                if step in ft and cache in ft[step]:
                    for stat in STATS:
                        v[stat + "fix", step, cache], v[stat + "src", step, cache] = fix_stat(ft[step][cache], stat)
                    v["k2fix_eq", step, cache], _ = fix_stat(ft[step][cache], "k2", equal_prompt=True)
        if m.get("alpha_key") and m["alpha_key"] in alpha:
            v["alpha"] = alpha[m["alpha_key"]]["alpha"]
        for name, field in (("F8", "f8"), ("F16", "f16")):
            if m.get(field):
                v[name] = probe_k3(m[field], m.get("expect_model"), m.get("expect_sha"))
        if m.get("p4k"):
            v["P"] = prate(m["p4k"])
        if m.get("metrics"):
            v["ent"] = entropy_late(m["metrics"])
            v["sig"] = prompt_signature(m["metrics"])
        if m.get("e4k"):
            rows = scores(m["e4k"])
            assert len(rows) == 5000
            keep = [i for i in range(len(rows)) if i != LEFT_OUT]
            v["E"] = sum(rows[i] for i in keep) / len(keep)
        val[key] = v
    print("\n=== identity: prompt order (per-step prompt-length mean, min, max from the training logs)")
    for b in BLOCKS:
        sigs = {a: val.get("%s-b%d" % (a, b), {}).get("sig") for a in ARMS}
        have = [a for a in ARMS if sigs[a] is not None]
        same = all(sigs[a] == sigs[have[0]] for a in have) if have else None
        print("   block %d: arms with logs %s; identical prompt order within the block: %s" % (b, have, same))
        assert same in (True, None), ("prompt order differs within block", b)
    firsts = {b: next((val["%s-b%d" % (a, b)]["sig"] for a in ARMS if val.get("%s-b%d" % (a, b), {}).get("sig")), None) for b in BLOCKS}
    pairs = [(x, y) for x in BLOCKS for y in BLOCKS if x < y and firsts[x] and firsts[y]]
    for x, y in pairs:
        differ = firsts[x] != firsts[y]
        print("   blocks %d and %d differ in prompt order: %s" % (x, y, differ))
        assert differ, ("two blocks share a prompt order", x, y)

    print("\n=== per model")
    for b in BLOCKS:
        for a in ARMS:
            key = "%s-b%d" % (a, b)
            if key not in val:
                print("   %-6s missing" % key)
                continue
            v = val[key]
            print("   %-6s k2fix44 int8 %s bf16 %s | mean|l| int8 %s | K3fix int8 %s | alpha %s | F8 %s | E %s P %s | entropy %s%s" % (
                key, fmt(v.get(("k2fix", "44", "int8")), "%.4e"), fmt(v.get(("k2fix", "44", "bf16")), "%.4e"),
                fmt(v.get(("mabsfix", "44", "int8")), "%.5f"), fmt(v.get(("k3fix", "44", "int8")), "%.4e"),
                fmt(v.get("alpha"), "%.3f"), fmt(v.get("F8"), "%.3e"), fmt(v.get("E"), "%.4f"), fmt(v.get("P"), "%.4f"),
                fmt(v.get("ent"), "%.3f"),
                "".join(" | step-%s scores EXCLUDED (check failed)" % s for s in ("44", "22") if (key, s) in excluded)))

    def failed(arms, quantity):
        """The models of the complete blocks whose scores this quantity needs and that failed the gate."""
        if not isinstance(quantity, tuple):
            return []  # alpha, F8, F16, E, P and entropy do not come from the scorer
        return ["%s-b%d" % (a, b) for a in arms for b in complete if ("%s-b%d" % (a, b), quantity[1]) in excluded]

    def diffs(x, y, quantity, logit=False):
        bad = failed((x, y), quantity)
        if bad:
            return NotRead(bad)
        out = []
        for b in complete:
            vx, vy = val["%s-b%d" % (x, b)].get(quantity), val["%s-b%d" % (y, b)].get(quantity)
            if vx is None or vy is None:
                return None
            out.append(math.log(vx) - math.log(vy) if logit else vx - vy)
        return out

    def show(label, ds, rule=None):
        if isinstance(ds, NotRead):
            print("   %-62s %s" % (label, ds))
            return ds
        if ds is None or len(ds) < 2:
            print("   %-62s not available" % label)
            return None
        m, lo, hi, made = statement(ds, rule) if len(ds) == 3 else (sum(ds) / len(ds), float("nan"), float("nan"), None)
        print("   %-62s per block %s; mean %+.4f (95%%, 2 df: %+.4f to %+.4f)%s" % (
            label, ", ".join("%+.4f" % d for d in ds), m, lo, hi,
            "" if rule is None or provisional else ("  -> MADE" if made else "  -> not made")))
        return made

    print("\n=== P1 (primary): step-44 log k2_fix under int8 on the common corpus")
    p1 = show("B - AT", diffs("B", "AT", ("k2fix", "44", "int8"), True), "positive")
    if not provisional:
        print("   P1 by the primary scoring: %s (the reading follows the checks below)" % (
            p1 if isinstance(p1, NotRead) else "made" if p1 else "not made"))
    rob = show("robustness: B - AT on log mean |l|", diffs("B", "AT", ("mabsfix", "44", "int8"), True), "positive")
    if not provisional and isinstance(rob, bool) and isinstance(p1, bool) and rob != p1:
        print("   NOTE: the robustness check gives the other verdict; the paper says so next to P1.")
    cs = None
    if failed(("B", "AT"), ("k2fix", "44", "int8")):
        cs = NotRead(failed(("B", "AT"), ("k2fix", "44", "int8")))
    elif all(val.get("%s-b%d" % (a, b), {}).get(("k2fix", "44", c)) for a in ("B", "AT") for b in complete for c in ("int8", "bf16")):
        cs = [(math.log(val["B-b%d" % b][("k2fix", "44", "int8")]) - math.log(val["B-b%d" % b][("k2fix", "44", "bf16")]))
              - (math.log(val["AT-b%d" % b][("k2fix", "44", "int8")]) - math.log(val["AT-b%d" % b][("k2fix", "44", "bf16")]))
              for b in complete]
    show("cache-specific: [int8 - BF16] of B minus that of AT (log k2)", cs)
    show("B - A (replication contrast)", diffs("B", "A", ("k2fix", "44", "int8"), True))
    show("B - AT, equal-prompt version", diffs("B", "AT", ("k2fix_eq", "44", "int8"), True))
    show("B - AT on log K3_fix (a description; tail-dominated)", diffs("B", "AT", ("k3fix", "44", "int8"), True))
    print("   per source, B - AT (log k2), mean over blocks:")
    bad = failed(("B", "AT"), ("k2src", "44", "int8"))
    if bad:
        print("     %s" % NotRead(bad))
    for src in (() if bad else SOURCES):
        ds = []
        for b in complete:
            sb, sat = val["B-b%d" % b].get(("k2src", "44", "int8")), val["AT-b%d" % b].get(("k2src", "44", "int8"))
            if sb and sat:
                ds.append(math.log(sb[src]) - math.log(sat[src]))
        if ds:
            print("     %-15s %+.4f (blocks: %s)" % (src, sum(ds) / len(ds), ", ".join("%+.3f" % d for d in ds)))
    concentration(gated, complete, excluded)
    print("\n=== the checks of D25 as amended: V2 (forced decode) and V3 (alternative batching and order)")
    dep = {}
    for contrast, (x, y), rule, made in (("P1", ("B", "AT"), "positive", p1), ("R2", ("AT", "A"), None, None),
                                         ("R5", ("C", "B"), "negative", None)):
        dep[contrast] = protocol_check(contrast, x, y, rule, made, diffs, provisional)
    if not provisional:
        if isinstance(p1, NotRead):
            final = str(p1)
        elif not p1:
            final = "not made"
        elif dep["P1"] is None:
            final = "made by the primary scoring, but V2 or V3 is missing: not read until both are done"
        elif dep["P1"]:
            final = "made by the primary scoring but PROTOCOL-DEPENDENT under V2 or V3: the broader claim is withheld"
        else:
            final = ("int8-cache training increased the fixed-corpus, prefill-scored squared discrepancy under the "
                     "specified protocol (B over AT, paired by block; stable under V2 and V3)")
        print("   READING P1: %s" % final)

    print("\n=== R1: alpha at layer 14")
    r1 = show("B - AT", diffs("B", "AT", "alpha"), "positive")
    if not provisional:
        print("   READING R1: %s" % ("cache-specific drift along the thinking direction" if r1 else "not made"))
    show("B - A (replication of v1)", diffs("B", "A", "alpha"))
    print("\n=== R2: the backend, AT - A (an interval containing 0: 'backend effect unresolved')")
    for q, lg in (("alpha", False), (("k2fix", "44", "int8"), True), ("F8", True)):
        ds = diffs("AT", "A", q, lg)
        show("AT - A, %s" % (q if isinstance(q, str) else "log k2_fix int8"), ds)
        if isinstance(ds, list) and len(ds) == 3 and not provisional:
            m, lo, hi = paired(ds)
            print("     -> %s" % ("backend effect unresolved" if lo <= 0 <= hi else ("AT above A" if lo > 0 else "AT below A")))
    print("\n=== R5: the correction")
    for q, lg in (("alpha", False), (("k2fix", "44", "int8"), True)):
        name = q if isinstance(q, str) else "log k2_fix int8"
        made = show("C - B, %s" % name, diffs("C", "B", q, lg), "negative")
        if not provisional:
            print("     -> %s" % (made if isinstance(made, NotRead) else "TIS reduced it within 44 steps" if made else "not made"))
        show("C - AT, %s" % name, diffs("C", "AT", q, lg))
        show("C - A, %s" % name, diffs("C", "A", q, lg))
    show("robustness: C - B on log mean |l|", diffs("C", "B", ("mabsfix", "44", "int8"), True))
    print("\n=== secondary (descriptions)")
    for a in ARMS:
        ks = ["%s-b%d" % (a, b) for b in complete]
        def rng(q, f):
            if failed((a,), q):
                return str(NotRead(failed((a,), q)))
            xs = [val[k][q] for k in ks if val[k].get(q) is not None]
            return (f % min(xs)) + " to " + (f % max(xs)) if xs else "n/a"
        print("   arm %-2s F8 %s | F16 %s | E %s | P %s | entropy %s | k2fix22 int8 %s" % (
            a, rng("F8", "%.3e"), rng("F16", "%.3e"), rng("E", "%.4f"), rng("P", "%.4f"), rng("ent", "%.3f"),
            rng(("k2fix", "22", "int8"), "%.4e")))
    print("   F8 lines (v1): >= 1.0e-2 'more disturbed', <= 7e-3 'as untrained'")
    print("   note: with three blocks, three agreeing signs have a one-sided sign-test p of 0.125; t intervals with 2 df assume normal differences.")


def fmt(x, f):
    return "n/a" if x is None else f % x


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        return self_test(sys.argv[2])
    read(json.load(open(sys.argv[1])))
    return 0


def self_test(out_dir):
    import io
    import contextlib
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(11)

    def write_job(run, step, sets):
        """A TK-57 scoring job's run folder as the scorer and the wrapper leave it when every check passed."""
        files, outputs, g5 = {}, {}, {}
        for cache, by_source in sets.items():
            for src, envelope in by_source.items():
                rel = "/".join((cache, src, "per_prompt.json"))
                path = os.path.join(run, cache, src, "per_prompt.json")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    json.dump(envelope, f)
                files[rel] = _sha256(path)
                outputs.setdefault(cache, {})[src] = {"per_prompt.json": rel}
                g5.setdefault(cache, {})[src] = {"differences": 0, "missing": 0, "nonfinite": 0}
        full = step == "44"
        index = dict(part="corpus", smoke=False, checks_requested="v123" if full else "none", outputs=outputs,
                     V1=dict((c, dict((s, {"passed": True}) for s in SOURCES)) for c in ("int8", "bf16")) if full else {},
                     G2={"status": "checked", "passed": True} if full else {"status": "not_requested"},
                     G5=g5, files=files, completed=True)
        with open(os.path.join(run, "corpus.json"), "w") as f:
            json.dump(index, f)
        with open(os.path.join(run, "exit_code.txt"), "w") as f:
            f.write("0\n")
        return run

    def make(case, effect, tail_in=(), alt_flip=None, with_checks=True):
        models = {}
        alpha = {}
        n = 200000  # tokens per prompt: about 1.6 million per source, as in the real corpus
        for b in BLOCKS:
            for a in ARMS:
                key = "%s-b%d" % (a, b)
                base = {"A": 0.005, "AT": 0.005, "B": 0.005 * effect, "C": 0.005}[a]
                ft = {}
                for step in ("44", "22"):
                    sets = {}
                    caches = ("int8", "bf16") + (("int8_decode", "int8_alt") if step == "44" and with_checks else ())
                    for cache in caches:
                        sets[cache] = {}
                        for src in SOURCES:
                            lvl = base * (0.1 if cache == "bf16" else 1) * math.exp(rng.gauss(0, 0.05))
                            if cache == "int8_alt" and alt_flip == key:
                                lvl = 0.005 * 0.8 * math.exp(rng.gauss(0, 0.05))  # B below AT in this block only
                            # [n, sum K3, sum |l|, sum l^2], with K3 about k2 for small l
                            pp = {"p%03d" % i: {"0": [n, lvl * n, 0.3 * math.sqrt(2 * lvl) * n, 2 * lvl * n]} for i in range(8)}
                            if key in tail_in and src == "B1" and cache == "int8":
                                # one replayed token at l = 18, as in the diagnostic's forced decode
                                pp["p000"]["0"] = [n, lvl * n + math.exp(18) - 19, 0.3 * math.sqrt(2 * lvl) * n + 18, 2 * lvl * n + 324]
                            sets[cache][src] = dict(scorer=key, texts=src, cache=cache, mode="prefill", per_prompt=pp, recorded=pp)
                    if step == "44":
                        # V1's repeat passes: the same texts names, and scores far off, so reading one would show
                        for cache in ("int8_repeat", "bf16_repeat"):
                            sets[cache] = dict((src, dict(scorer=key, texts=src, cache=cache[:4], mode="prefill", subset="validation",
                                                          per_prompt={"p000": {"0": [n, n, n, 2.0 * n]}}, recorded={}))
                                               for src in SOURCES)
                    ft[step] = write_job(os.path.join(out_dir, "%s_%s_s%s" % (case, key, step)), step, sets)
                alpha[key] = {"alpha": {"A": 0.39, "AT": 0.40, "B": 0.39 + 0.5 * (effect > 1), "C": 0.36}[a] + rng.gauss(0, 0.03)}
                mpath = os.path.join(out_dir, "%s_%s_metrics.jsonl" % (case, key))
                with open(mpath, "w") as f:
                    for step in range(1, 45):
                        plen = 100 + b * 7 + (step * 13 % 17)  # the same within a block, different across blocks
                        f.write(json.dumps({"step": step, "data": {"actor/entropy": 0.25, "prompt_length/mean": plen,
                                                                   "prompt_length/min": plen - 50, "prompt_length/max": plen + 80}}) + "\n")
                models[key] = dict(arm=a, block=b, alpha_key=key, fixed_text=ft, metrics=mpath)
        apath = os.path.join(out_dir, "%s_alpha.json" % case)
        json.dump({"models": alpha}, open(apath, "w"))
        return dict(alpha_json=apath, models=models)

    ok = True
    tails = ("B-b1", "B-b2", "B-b3")
    for case, effect, tail_in, want in (("effect", 3.0, (), True), ("null", 1.0, (), False),
                                        ("null_with_B_tail_tokens", 1.0, tails, False)):
        man = make(case, effect, tail_in)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            read(man)
        out = buf.getvalue()
        line = [l for l in out.splitlines() if "READING P1" in l][0]
        got = "increased" in line
        print("self-test %s: %s" % (case, line.strip()))
        ok &= got == want
        if tail_in:
            k3line = [l for l in out.splitlines() if "log K3_fix (a description" in l][0]
            k3_all_up = all(float(x) > 1 for x in k3line.split("per block ")[1].split(";")[0].split(", "))
            print("   the K3 description moves by more than 1 log unit in every block: %s" % k3_all_up)
            ok &= k3_all_up
    for case, kw, want_text in (("protocol_dependent", dict(alt_flip="B-b2"), "PROTOCOL-DEPENDENT"),
                                ("checks_missing", dict(with_checks=False), "not read until both are done")):
        man = make(case, 3.0, **kw)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            read(man)
        line = [l for l in buf.getvalue().splitlines() if "READING P1" in l][0]
        got = want_text in line and "increased" not in line
        print("self-test %s: %s" % (case, line.strip()))
        ok &= got
    man = make("partial", 3.0)
    for a in ARMS:
        man["models"].pop("%s-b3" % a)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        read(man)
    prov = "provisional" in buf.getvalue() and "READING P1" not in buf.getvalue()
    print("self-test partial (two blocks): provisional only: %s" % prov)
    ok &= prov
    man = make("mixedorder", 1.0)
    bad = man["models"]["B-b2"]["metrics"]
    lines = open(bad).read().splitlines()
    lines[0], lines[1] = lines[1].replace('"step": 2', '"step": 1'), lines[0].replace('"step": 1', '"step": 2')
    open(bad, "w").write("\n".join(lines) + "\n")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            read(man)
        caught = False
    except AssertionError:
        caught = True
    print("self-test prompt order differing within a block: caught: %s" % caught)
    ok &= caught

    # The gate. A pass first: explicit paths only, step 22 without V1 or G2, the repeat folders never opened.
    def reading(man):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            read(man)
        return buf.getvalue().splitlines()

    def loaded(run):
        return [p for p in _CACHE if p.startswith(run + os.sep)]
    man = make("gate_pass", 3.0)
    run, run22 = man["models"]["B-b1"]["fixed_text"]["44"], man["models"]["B-b1"]["fixed_text"]["22"]
    want = dict((k, [os.path.join(run, k, s, "per_prompt.json") for s in SOURCES]) for k in FIXED_KEYS)
    reasons, paths = gate(run, "44")
    reasons22, paths22 = gate(run22, "22")
    line = [l for l in reading(man) if "READING P1" in l][0]
    repeats = [p for p in _CACHE if "_repeat" + os.sep in p]
    got = (not reasons and paths == want and not reasons22 and sorted(paths22) == ["bf16", "int8"]
           and "increased" in line and loaded(run) and not repeats)
    print("self-test gate_pass: step 44 reads %s, step 22 reads %s, repeat folders opened: %d; %s" % (
        ", ".join(paths), ", ".join(paths22), len(repeats), line.strip()))
    ok &= bool(got)
    with open(os.path.join(run22, "corpus.json")) as f:
        index = json.load(f)
    index.update(error="CUDA out of memory", smoke=True)
    with open(os.path.join(run22, "corpus.json"), "w") as f:
        json.dump(index, f)
    reasons22 = "; ".join(gate(run22, "22")[0])
    got = "corpus.json error: CUDA out of memory" in reasons22 and "corpus.json smoke is True" in reasons22
    print("self-test gate_error_and_smoke: refused: %s" % got)
    ok &= got

    # Then one broken step-44 job per case: it is excluded and never loaded, every statement that needs it says
    # "not read (check failed)", and R1 (alpha, not a scorer output) is still read.
    def edit_index(run, change):
        with open(os.path.join(run, "corpus.json")) as f:
            index = json.load(f)
        change(index)
        with open(os.path.join(run, "corpus.json"), "w") as f:
            json.dump(index, f)

    def v1_failure(run):  # completed is left true, so the gate's own V1 check is what catches it
        edit_index(run, lambda index: index["V1"]["bf16"]["A2"].update(passed=False))

    def g2_missing(run):
        edit_index(run, lambda index: index.update(G2={"status": "not_requested", "reason": "not requested"}))

    def hash_mismatch(run):
        path = os.path.join(run, "int8", "B1", "per_prompt.json")
        with open(path) as f:
            envelope = json.load(f)
        envelope["per_prompt"]["p000"]["0"][3] *= 2
        with open(path, "w") as f:
            json.dump(envelope, f)

    def incomplete(run):  # killed after the main int8 pass: the trap wrote 143, and corpus.json was never completed
        def cut(index):
            index.update(completed=False, V1={}, files=dict((k, v) for k, v in index["files"].items() if k.startswith("int8/")),
                         outputs={"int8": index["outputs"]["int8"]}, G5={"int8": index["G5"]["int8"]})
        edit_index(run, cut)
        with open(os.path.join(run, "exit_code.txt"), "w") as f:
            f.write("143\n")
    for case, key, breaker, expect in (
            ("gate_v1_failure", "B-b2", v1_failure, ("V1 not passed for bf16/A2",)),
            ("gate_missing_g2", "AT-b1", g2_missing, ("G2 status 'not_requested'",)),
            ("gate_hash_mismatch", "B-b3", hash_mismatch, ("int8/B1/per_prompt.json SHA-256 differs",)),
            ("gate_incomplete", "B-b1", incomplete, ("exit_code.txt is '143'", "corpus.json completed is False",
                                                     "V1 not passed for int8/untrained_int8",
                                                     "bf16/untrained_int8/per_prompt.json not listed"))):
        man = make(case, 3.0)
        run = man["models"][key]["fixed_text"]["44"]
        breaker(run)
        lines = reading(man)
        gate_line = [l for l in lines if l.strip().startswith("%s step 44:" % key)][0]
        p1 = [l for l in lines if "READING P1" in l][0]
        r1 = [l for l in lines if "READING R1" in l][0]
        i = [n for n, l in enumerate(lines) if "C - B, log k2_fix int8" in l][0]
        r5 = lines[i] + lines[i + 1]  # R5's contrast and its "->" verdict
        needed = "not read (check failed: %s)" % key
        r5_ok = r5.count(needed) == 2 if key.startswith("B-") else "not read" not in r5  # C - B needs B, not AT
        got = ("FAILED" in gate_line and all(w in gate_line for w in expect) and needed in p1 and "not read" not in r1
               and r5_ok and not loaded(run))
        print('self-test %s: %s excluded for "%s", files loaded: %d; %s' % (case, key, '", "'.join(expect), len(loaded(run)), p1.strip()))
        ok &= got

    # A failed step-22 job excludes only the step-22 description; P1 is still read.
    man = make("gate_step22", 3.0)
    run = man["models"]["C-b1"]["fixed_text"]["22"]
    with open(os.path.join(run, "exit_code.txt"), "w") as f:
        f.write("1\n")
    lines = reading(man)
    p1 = [l for l in lines if "READING P1" in l][0]
    arm_c = [l for l in lines if l.strip().startswith("arm C ")][0]
    got = "increased" in p1 and "k2fix22 int8 not read (check failed: C-b1)" in arm_c and not loaded(run)
    print("self-test gate_step22: P1 still read: %s; arm C step 22: %s" % ("increased" in p1, arm_c.split("|")[-1].strip()))
    ok &= got
    print("SELF_TEST_PASSED" if ok else "SELF_TEST_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
