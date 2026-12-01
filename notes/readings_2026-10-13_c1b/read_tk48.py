"""TK-48: the six final models of D19 at an 8k cap, beside their 4k evaluations. Reading fixed in TK-48.

Usage: python3 -I read_tk48.py --search DIR [DIR ...] --model NAME,ARM,E4K,P4K,E8K,P8K,SHA12 (six times, A1 first)

E is greedy accuracy on the 4,999 MATH test problems that aren't training problems (row 4656 left out, as
read_run.py does); P is the sampled pass rate on the 256 training prompts x 8. A description: D19's verdict,
made at the 4k cap, is not changed by it. Standard library only.
"""
import argparse
import json
import math
import os
import re

LEFT_OUT = 4656
T_E, T_P = 0.0177, 0.0473  # D19's thresholds (read_run.py: T = 1.77 pp on E, 4.73 pp on P)
T_CRIT_4DF = 2.776
REPEAT_LOAD_NOTE = "at the same 4k cap a later load moved E by +0.52 pp (A1) and +0.22 pp (A2)"

ap = argparse.ArgumentParser()
ap.add_argument("--search", nargs="+", required=True)
ap.add_argument("--model", action="append", required=True)
A = ap.parse_args()


def find(folder, *files):
    for d in A.search:
        path = os.path.join(d, folder)
        if os.path.isdir(path) and all(os.path.exists(os.path.join(path, f)) for f in files):
            return path
    return None


def scores(path):
    rows = []
    for n, line in enumerate(open(os.path.join(path, "scores.tsv"))):
        i, s, c, length, fin = line.rstrip("\n").split("\t")
        assert int(i) == n and s in ("0.0", "1.0") and c in ("true", "false"), (path, n)
        rows.append((int(float(s)), c == "true", int(length)))
    m = json.load(open(os.path.join(path, "manifest.json")))
    assert len(rows) == m["count"] == 5000 and sum(r[0] for r in rows) == m["correct"] == m["correct_decoded"], path
    assert sum(r[1] for r in rows) == m["clipped"] and sum(r[2] for r in rows) == m["generated_tokens"], path
    return rows, m


def prates(path):
    rows = [json.loads(l) for l in open(os.path.join(path, "per_prompt.jsonl")) if l.strip()]
    s = json.load(open(os.path.join(path, "summary.json")))
    m = json.load(open(os.path.join(path, "manifest.json")))
    assert len(rows) == s["n_prompts"] == 256 and s["samples_per_prompt"] == 8 and s["scored_samples"] == 2048, path
    assert sum(r["k_correct"] for r in rows) == s["correct"] and sum(r["n_clipped"] for r in rows) == s["n_clipped"], path
    assert [r["row_index"] for r in rows] == m["selected_indices"] and m["scored_samples"] == 2048 and m["exit_status"] == 0, path
    return rows, s, m


def engine(path):
    t = open(os.path.join(path, "run.log"), errors="replace").read()
    f = lambda pat: (re.search(pat, t).group(1) if re.search(pat, t) else "?")
    return dict(cache=f(r"GPU KV cache size: ([0-9,]+) tokens"), compile=f(r"torch.compile took ([0-9.]+) s in total"),
                flash="Using FLASH_ATTN attention backend" in t, kv8="data type to store kv cache" in t,
                tracebacks=t.count("Traceback"))


def pooled(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    sd = math.sqrt((va + vb) / 2)
    half = T_CRIT_4DF * sd * math.sqrt(1 / len(a) + 1 / len(b))
    d = mb - ma
    return d, d - half, d + half, sd


def words(d8, lo8, hi8, d4):
    if abs(d8) <= abs(d4) / 2 and lo8 <= 0 <= hi8:
        return "at 8k the gap mostly goes away"
    if (d8 * d4 > 0) and abs(d8) >= abs(d4) / 2 and not (lo8 <= 0 <= hi8):
        return "at 8k the gap remains"
    return "the gap shrinks to %+.2f pp (%+.2f to %+.2f)" % (100 * d8, 100 * lo8, 100 * hi8)


def rule(a, b, T):
    d = sum(b) / 3 - sum(a) / 3
    if max(b) < min(a) and d <= -T:
        return "THE 8-BIT ROLLOUT HURTS"
    if min(b) > max(a) and d >= T:
        return "THE 8-BIT ROLLOUT HELPS"
    return "NO DIFFERENCE SHOWN"


models = []
for spec in A.model:
    name, arm, e4, p4, e8, p8, sha12 = spec.split(",")
    models.append(dict(name=name, arm=arm, e4=find(e4, "scores.tsv", "manifest.json", "run.log"),
                       p4=find(p4, "per_prompt.jsonl", "summary.json", "manifest.json"),
                       e8=find(e8, "scores.tsv", "manifest.json", "run.log"),
                       p8=find(p8, "per_prompt.jsonl", "summary.json", "manifest.json", "run.log"), sha12=sha12,
                       folders=(e4, p4, e8, p8)))
assert [m["name"] for m in models][:1] == ["A1"] and len(models) == 6

print("=== part 1: was each 8k job the intended one?")
ok_all = True
for m in models:
    miss = [f for f, d in zip(m["folders"], (m["e4"], m["p4"], m["e8"], m["p8"])) if d is None]
    if miss:
        print("%s: NOT READ, missing %s" % (m["name"], miss))
        ok_all = False
        continue
    S8, M8 = scores(m["e8"])
    S4, M4 = scores(m["e4"])
    R8, s8, pm8 = prates(m["p8"])
    R4, s4, pm4 = prates(m["p4"])
    eng = engine(m["e8"])
    peng = engine(m["p8"])
    w = (M8.get("model_files_sha256") or {}).get("model.safetensors", "")
    checks = {
        "weights %s" % m["sha12"]: w.startswith(m["sha12"]),
        "same weights as at 4k": w == (M4.get("model_files_sha256") or {}).get("model.safetensors", "-"),
        "E cap 8192, context 10240": M8.get("max_response_length") == 8192 and M8.get("max_model_len") == 10240,
        "E max_prompt_tokens 1363": M8.get("max_prompt_tokens") == 1363,
        "E same test file": M8.get("dataset_files", {}).get("val", {}).get("sha256") == M4.get("dataset_files", {}).get("val", {}).get("sha256"),
        "E BF16 FlashAttention, no 8-bit cache": eng["flash"] and not eng["kv8"],
        "P cap 8192, context 10240": (pm8.get("resolved_args") or {}).get("max_tokens") == 8192 and (pm8.get("vllm_config") or {}).get("max_model_len") == 10240,
        "P same 256 prompts in order": pm8["selected_indices"] == pm4["selected_indices"],
        "P same model folder as E": (pm8.get("resolved_submission_environment") or {}).get("MODEL_PATH") == M8.get("model"),
        "P no 8-bit cache": not peng["kv8"],
    }
    bad = [k for k, v in checks.items() if not v]
    ok_all &= not bad
    m.update(S8=S8, S4=S4, R8=R8, R4=R4, s8=s8, s4=s4, M8=M8)
    print("%s (%s): %s | E8k cache %s tokens, compile %s s, tracebacks %d | P8k cache %s" % (
        m["name"], m["arm"], "all checks pass" if not bad else "FAILED: " + "; ".join(bad), eng["cache"], eng["compile"],
        eng["tracebacks"], peng["cache"]))
if not ok_all:
    print("\nNot every model passed part 1; the parts below use only the models that did.")
models = [m for m in models if "S8" in m]

keep = [i for i in range(5000) if i != LEFT_OUT]
acc = lambda rows: sum(rows[i][0] for i in keep) / len(keep)
clip = lambda rows: sum(rows[i][1] for i in keep) / len(keep)  # on the 4,999, as D19's tables
done_acc = lambda rows: (lambda c: sum(rows[i][0] for i in c) / len(c))([i for i in keep if not rows[i][1]])
mean_len = lambda rows: sum(r[2] for r in rows) / len(rows)

print("\n=== part 2: per model, 4k against 8k")
print("model arm   E 4k    E 8k   change   greedy cut off 4k / 8k   complete answers right 4k / 8k   mean length 4k / 8k   |   P 4k    P 8k   change   sampled cut off 4k / 8k")
for m in models:
    e4, e8 = acc(m["S4"]), acc(m["S8"])
    p4, p8 = m["s4"]["correct"] / 2048, m["s8"]["correct"] / 2048
    m.update(E4=e4, E8=e8, P4=p4, P8=p8, cut8=m["s8"]["n_clipped"] / 2048)
    print("%-5s %-4s  %.4f  %.4f  %+.2f pp   %5.1f%% / %5.1f%%            %.4f / %.4f                 %6.0f / %6.0f        |   %.4f  %.4f  %+.2f pp   %5.1f%% / %5.1f%%" % (
        m["name"], m["arm"], e4, e8, 100 * (e8 - e4), 100 * clip(m["S4"]), 100 * clip(m["S8"]), done_acc(m["S4"]), done_acc(m["S8"]),
        mean_len(m["S4"]), mean_len(m["S8"]), p4, p8, 100 * (p8 - p4), 100 * m["s4"]["n_clipped"] / 2048, 100 * m["cut8"]))
print("   (" + REPEAT_LOAD_NOTE + "; every 8k job is a later load, the 4k greedy evaluations were first loads, so a per-model change on E under about 0.5 pp is not read)")

a = [m for m in models if m["arm"] == "S0C0"]
b = [m for m in models if m["arm"] == "S2C0"]
print("\n=== part 3: the arms (B minus A), with the pooled-SD 95% interval (t = 2.776, 4 df)")
if len(a) == 3 and len(b) == 3:
    results = {}
    for key, T, label in (("E", T_E, "E, greedy accuracy on 4,999 test problems"), ("P", T_P, "P, sampled pass rate on 256 training prompts x 8")):
        d4 = pooled([m[key + "4"] for m in a], [m[key + "4"] for m in b])
        d8 = pooled([m[key + "8"] for m in a], [m[key + "8"] for m in b])
        w = words(d8[0], d8[1], d8[2], d4[0])
        results[key] = w
        print(label)
        print("   4k: A %s, B %s; difference %+.2f pp (%+.2f to %+.2f); D19's rule: %s" % (
            ", ".join("%.4f" % m[key + "4"] for m in a), ", ".join("%.4f" % m[key + "4"] for m in b), 100 * d4[0], 100 * d4[1], 100 * d4[2],
            rule([m[key + "4"] for m in a], [m[key + "4"] for m in b], T)))
        print("   8k: A %s, B %s; difference %+.2f pp (%+.2f to %+.2f); pooled SD %.2f pp; D19's rule at 8k (description only): %s" % (
            ", ".join("%.4f" % m[key + "8"] for m in a), ", ".join("%.4f" % m[key + "8"] for m in b), 100 * d8[0], 100 * d8[1], 100 * d8[2], 100 * d8[3],
            rule([m[key + "8"] for m in a], [m[key + "8"] for m in b], T)))
        print("   TK-48's words: %s" % w)
    cut_b = sum(m["cut8"] for m in b) / 3
    cut_a = sum(m["cut8"] for m in a) / 3
    print("\nsampled cut-off share at 8k: A %s (mean %.1f%%); B %s (mean %.1f%%)" % (
        ", ".join("%.1f%%" % (100 * m["cut8"]) for m in a), 100 * cut_a, ", ".join("%.1f%%" % (100 * m["cut8"]) for m in b), 100 * cut_b))
    print("\n=== part 4: our guesses (TK-48), scored")
    print("   B's sampled cut-off share at 8k is 10%% or less (60%%): %s (mean %.1f%%)" % ("YES" if cut_b <= 0.10 else "NO", 100 * cut_b))
    print("   P: 'mostly goes away' 45%%, 'remains' 30%%, 'shrinks' 25%% -> %s" % results["P"])
    print("   E: 'mostly goes away' 60%% -> %s" % results["E"])
else:
    print("not all six models were read; no arm comparison")
