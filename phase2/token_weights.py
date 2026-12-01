#!/usr/bin/env python3
"""TK-53: which sampled tokens get small token-level TIS weights under the int8 KV cache (no GPU).

Reads probe folders written by phase1/gen_vllm.py, recompute_trainer.py and analyze_phase1.py
(`analysis/summary.json`, `scored/scored.parquet`, `scored/config.json`) and writes one JSON with, per probe:
  identity: config id, model folder, KV-cache dtype, attention backend, the generation settings that must agree across
            probes, the parquet's SHA-256 against scored/config.json's, rows, tokens, the trainer field used (the summary's
            primary), and K3 recomputed here against the summary's;
  cells:    per prompt x class x stratum (rollout-probability bin, position bucket): n, sum l, sum l^2, n(r < 1/2),
            n(r > 2), sum max(0, 1 - w), sum max(0, w - 1);
  strings:  the same sums per raw decoded token string, split into position 0 ("0|") and later ("1|"), for strings seen at
            least MIN_STRING times and for every string whose key is a marker, a connective or "let";
and, once, a scan of the tokenizer's vocabulary for every token whose key is (or contains) a marker word.

Definitions (D22 as amended at 04:41 GMT on 27 Oct, before the data):
  l = trainer log-prob minus rollout log-prob of the sampled token (float64); r = exp(l);
  w = min(exp(clamp(l, -20, 20)), 2), the weight verl's token-level TIS gives the token at cap 2;
  a token's key is its decoded string with whitespace, then surrounding .,:;!?*"'() stripped, lower-cased;
  classes, in this order of priority: FIRST = position 0; THINK = key in THINK_WORDS; LETME = key "let" followed by a token
  whose key is in LET_NEXT; PLACEBO = key in PLACEBO_WORDS (sentence-opening connectives); OTHER = every other token;
  strata: bins of the rollout probability p = exp(rollout log-prob), [0, .05), [.05, .2), [.2, .5), [.5, .8), [.8, 1],
  crossed with position buckets [0, 64), [64, 256), [256, 1024), [1024, 4096) (analyze_phase1's BUCKETS).

Usage:
  python token_weights.py --tokenizer DIR --out OUT.json --probe NAME=FOLDER [--probe NAME=FOLDER ...]
  python token_weights.py --tokenizer DIR --vocab-scan-only
  python token_weights.py --self-test        (no pyarrow, no tokenizer: checks the sums against a brute force)
"""
import argparse
import hashlib
import json
import math
import os
import sys

THINK_WORDS = {"wait", "hmm", "hmmm", "hm", "alternatively", "actually", "okay", "alright", "oh", "oops", "<think>", "</think>"}
PLACEBO_WORDS = {"so", "now", "but", "then", "first", "next", "therefore", "thus", "since", "note"}
LET_NEXT = {"me", "s", "us"}
CLASSES = ("FIRST", "THINK", "LETME", "PLACEBO", "OTHER")
STRIP = ".,:;!?*\"'()"
BIN_EDGES = (0.05, 0.2, 0.5, 0.8)
POS_EDGES = (64, 256, 1024)
CAP = 2.0
SAFETY = 20.0
MIN_STRING = 20
FIELD = {"full": "trainer_logprobs_full", "recomputed": "trainer_logprobs_recomputed", "recorded": "trainer_logprobs_recorded"}
SUMS = ("n", "sum_l", "sum_l2", "n_low", "n_high", "down", "up")
GEN_KEYS = ("prompt_sha256", "prompt_path", "n_prompts", "samples", "seed", "temperature", "top_p", "top_k", "max_tokens",
            "logprobs_mode", "chat_template_kwargs")


def key_of(text):
    return text.strip().strip(STRIP).lower()


def edge_index(x, edges):
    for i, edge in enumerate(edges):
        if x < edge:
            return i
    return len(edges)


def classify(pos, key, next_key):
    if pos == 0:
        return "FIRST"
    if key in THINK_WORDS:
        return "THINK"
    if key == "let" and next_key in LET_NEXT:
        return "LETME"
    if key in PLACEBO_WORDS:
        return "PLACEBO"
    return "OTHER"


def new_sums():
    return [0, 0.0, 0.0, 0, 0, 0.0, 0.0]


def add(acc, l):
    w = min(math.exp(max(-SAFETY, min(SAFETY, l))), CAP)
    r = math.exp(l)
    acc[0] += 1
    acc[1] += l
    acc[2] += l * l
    acc[3] += r < 0.5
    acc[4] += r > CAP
    acc[5] += max(0.0, 1.0 - w)
    acc[6] += max(0.0, w - 1.0)


def keep_string(text):
    k = key_of(text)
    return k in THINK_WORDS or k in PLACEBO_WORDS or k == "let"


def process(rows, field, decode):
    """rows: dicts with prompt_id, response_token_ids, rollout_logprobs and `field`. decode: token id -> text."""
    cells, strings, texts = {}, {}, {}
    k3_sum, finite, omitted, tokens = 0.0, 0, 0, 0
    for row in rows:
        toks, roll, train = row["response_token_ids"], row["rollout_logprobs"], row[field]
        tokens += len(toks)
        if train is None:
            omitted += len(toks)
            continue
        if not (len(toks) == len(roll) == len(train)):
            raise ValueError("length mismatch in prompt %s" % row["prompt_id"])
        for tid in toks:
            if tid not in texts:
                texts[tid] = decode(tid)
        keys = [key_of(texts[t]) for t in toks]
        pid = str(row["prompt_id"])
        for pos, (tid, a, b) in enumerate(zip(toks, roll, train)):
            if not (math.isfinite(a) and math.isfinite(b)):
                omitted += 1
                continue
            cls = classify(pos, keys[pos], keys[pos + 1] if pos + 1 < len(keys) else None)
            l = b - a
            k3_sum += math.exp(l) - 1.0 - l
            finite += 1
            stratum = "%d,%d" % (edge_index(math.exp(a), BIN_EDGES), edge_index(pos, POS_EDGES))
            add(cells.setdefault(pid, {}).setdefault(cls, {}).setdefault(stratum, new_sums()), l)
            add(strings.setdefault(("0|" if pos == 0 else "1|") + texts[tid], new_sums()), l)
    kept = {k: v for k, v in strings.items() if v[0] >= MIN_STRING or keep_string(k[2:])}
    return dict(cells=cells, strings=kept, tokens=tokens, finite=finite, omitted=omitted,
                k3=k3_sum / finite if finite else None, distinct_strings=len(strings))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def probe(name, folder, decode):
    import pyarrow.parquet as pq
    j = json.load(open(os.path.join(folder, "analysis", "summary.json")))
    if len(j["configs"]) != 1:
        raise ValueError("%s: %d configs in the summary" % (name, len(j["configs"])))
    c = j["configs"][0]
    gen, primary = c["generation"], c["primary"]
    field = FIELD[primary]
    path = os.path.join(folder, "scored", "scored.parquet")
    meta_path = os.path.join(folder, "scored", "config.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    rows = pq.read_table(path, columns=["prompt_id", "sample_id", "response_token_ids", "rollout_logprobs", field]).to_pylist()
    out = process(rows, field, decode)
    want = c["stats"][primary]
    digest = sha256(path)
    out["identity"] = dict(
        name=name, folder=folder, config_id=gen.get("config_id"), model=gen.get("model"), kv_cache_dtype=gen.get("kv_cache_dtype"),
        attention_backend=gen.get("attention_backend"), generation={k: gen.get(k) for k in GEN_KEYS},
        parquet_sha256=digest, scored_sha256_recorded=meta.get("scored_sha256"), parquet_matches_record=meta.get("scored_sha256") == digest,
        rows=len(rows), primary=primary, field=field, summary_k3=want["k3"], summary_tokens_finite=want["tokens_finite"],
        summary_omitted=want["tokens_omitted_nonfinite"], k3_matches=abs(out["k3"] - want["k3"]) <= 1e-6 * abs(want["k3"]),
        tokens_match=out["finite"] == want["tokens_finite"] and out["omitted"] == want["tokens_omitted_nonfinite"])
    return out


def vocab_scan(tok):
    """Every token whose key is a marker, a connective, or a let-me piece, or whose key contains a long marker word."""
    long_markers = [w for w in THINK_WORDS if len(w) >= 4]
    found = []
    for tid in range(len(tok)):
        text = tok.decode([tid])
        k = key_of(text)
        if (k in THINK_WORDS or k in PLACEBO_WORDS or k in LET_NEXT or k == "let"
                or (len(k) <= 24 and any(m in k for m in long_markers))):
            found.append([tid, text, k])
    return found


def self_test():
    import random
    rnd = random.Random(53)
    vocab = {0: " Okay", 1: " Wait", 2: "</think>", 3: " the", 4: " 2", 5: ",", 6: " Hmm.", 7: " x", 8: " Let", 9: " me",
             10: "'s", 11: " So", 12: " (Wait", 13: " let"}
    rows = []
    for pid in range(5):
        for sid in range(3):
            n = rnd.randint(1, 300)
            toks = [rnd.randrange(14) for _ in range(n)]
            roll = [math.log(rnd.uniform(0.001, 1.0)) for _ in range(n)]
            train = [a + rnd.gauss(0, 0.8) for a in roll]
            rows.append(dict(prompt_id=pid, sample_id=sid, response_token_ids=toks, rollout_logprobs=roll, trainer_logprobs_recorded=train))
    rows.append(dict(prompt_id=9, sample_id=0, response_token_ids=[3, 4], rollout_logprobs=[-1.0, float("nan")],
                     trainer_logprobs_recorded=[-1.2, -0.5]))
    out = process(rows, "trainer_logprobs_recorded", vocab.get)
    think = {"okay", "wait", "</think>", "hmm"}
    flat = []
    for r in rows:
        ks = [vocab[t].strip().strip(STRIP).lower() for t in r["response_token_ids"]]
        for pos, (t, a, b) in enumerate(zip(r["response_token_ids"], r["rollout_logprobs"], r["trainer_logprobs_recorded"])):
            if not (math.isfinite(a) and math.isfinite(b)):
                continue
            nk = ks[pos + 1] if pos + 1 < len(ks) else None
            cls = ("FIRST" if pos == 0 else "THINK" if ks[pos] in think else "LETME" if ks[pos] == "let" and nk in ("me", "s")
                   else "PLACEBO" if ks[pos] == "so" else "OTHER")
            p = math.exp(a)
            pb = 0 if p < .05 else 1 if p < .2 else 2 if p < .5 else 3 if p < .8 else 4
            qb = 0 if pos < 64 else 1 if pos < 256 else 2 if pos < 1024 else 3
            flat.append((str(r["prompt_id"]), cls, "%d,%d" % (pb, qb), ("0|" if pos == 0 else "1|") + vocab[t], b - a))
    assert out["finite"] == len(flat) and out["omitted"] == 1, (out["finite"], len(flat), out["omitted"])
    for (pid, cls, st) in {x[:3] for x in flat}:
        ls = [x[4] for x in flat if x[:3] == (pid, cls, st)]
        w = [min(math.exp(max(-20, min(20, l))), 2.0) for l in ls]
        expect = [len(ls), sum(ls), sum(l * l for l in ls), sum(math.exp(l) < .5 for l in ls), sum(math.exp(l) > 2 for l in ls),
                  sum(max(0, 1 - x) for x in w), sum(max(0, x - 1) for x in w)]
        cell = out["cells"][pid][cls][st]
        assert all(abs(u - v) < 1e-9 for u, v in zip(cell, expect)), (pid, cls, st, cell, expect)
    assert {x[1] for x in flat} == set(CLASSES), {x[1] for x in flat}
    for skey in out["strings"]:
        ls = [x[4] for x in flat if x[3] == skey]
        assert out["strings"][skey][0] == len(ls) and abs(out["strings"][skey][1] - sum(ls)) < 1e-9, skey
    k3 = sum(math.exp(x[4]) - 1 - x[4] for x in flat) / len(flat)
    assert abs(out["k3"] - k3) < 1e-12
    print("SELF_TEST_PASSED: %d tokens, %d cells, %d strings, K3 %.6f" % (
        out["finite"], sum(len(s) for c in out["cells"].values() for s in c.values()), len(out["strings"]), k3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer")
    ap.add_argument("--out")
    ap.add_argument("--probe", action="append", default=[])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--vocab-scan-only", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.tokenizer:
        ap.error("--tokenizer is required")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    scan = vocab_scan(tok)
    print("vocabulary scan: %d tokens of %d; markers, connectives and let-me pieces:" % (len(scan), len(tok)))
    for tid, text, k in scan:
        if k in THINK_WORDS or k in PLACEBO_WORDS or k == "let" or k in LET_NEXT:
            print("   %7d %-20r -> %r" % (tid, text, k))
    print("   (plus %d tokens whose key only contains a long marker word)" % sum(
        1 for _, _, k in scan if not (k in THINK_WORDS or k in PLACEBO_WORDS or k == "let" or k in LET_NEXT)), flush=True)
    if a.vocab_scan_only:
        return
    if not (a.out and a.probe):
        ap.error("--out and at least one --probe are required")
    if os.path.exists(a.out):
        sys.exit("refusing to overwrite %s" % a.out)
    decode = lambda tid: tok.decode([tid])
    result = dict(definitions=dict(think_words=sorted(THINK_WORDS), placebo_words=sorted(PLACEBO_WORDS), let_next=sorted(LET_NEXT),
                                   classes=CLASSES, strip=STRIP, bin_edges=BIN_EDGES, pos_edges=POS_EDGES, cap=CAP, safety=SAFETY,
                                   min_string=MIN_STRING, sums=SUMS, tokenizer=a.tokenizer, vocab_size=len(tok)),
                  vocab_scan=scan, probes={})
    for spec in a.probe:
        name, folder = spec.split("=", 1)
        out = probe(name, folder, decode)
        ident = out["identity"]
        print("%s: %s | %s %s | rows %d, tokens %d (finite %d, omitted %d) | K3 %.6e vs summary %.6e: %s | tokens match: %s | parquet %s: %s"
              % (name, ident["model"], ident["kv_cache_dtype"], ident["attention_backend"], ident["rows"], out["tokens"], out["finite"],
                 out["omitted"], out["k3"], ident["summary_k3"], "OK" if ident["k3_matches"] else "MISMATCH",
                 "OK" if ident["tokens_match"] else "MISMATCH", ident["parquet_sha256"][:12],
                 "matches its record" if ident["parquet_matches_record"] else "DOES NOT MATCH its record"), flush=True)
        result["probes"][name] = out
    with open(a.out, "w") as f:
        json.dump(result, f)
    ok = all(p["identity"]["k3_matches"] and p["identity"]["tokens_match"] and p["identity"]["parquet_matches_record"]
             for p in result["probes"].values())
    print("wrote %s (%d probes); identity %s" % (a.out, len(result["probes"]), "ALL OK" if ok else "FAILED"))
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
