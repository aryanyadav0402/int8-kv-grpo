#!/usr/bin/env python3
"""Compares D24's same-path reading (read_d24_same_path_output.txt) with our independent recomputation of its point
values (verify_d24_reading_output.txt), both beside this file. Written on 26 Nov 2026 after both had run.

Every value the reading prints as a point value that the recomputation also gives is compared at the reading's printed
precision: the 16 ratios T (k2 and mean |l|, four scorers, int8 and bf16; four decimals) and the 96 per-set values (k2 to
four significant digits, mean |l| to four decimals; four scorers, two caches, six text sets). A value agrees when the
recomputation, rounded as the reading prints it, gives the same string. A recomputed value that ends in 5 at the cut
(at its own printed precision) is listed, since its rounding cannot be decided from the printed digits; it agrees if
either rounding matches. The intervals, the buckets and the equal-prompt values are not recomputed.
Usage (standard library only, from the repo root): python3 -I notes/readings_v2/compare_d24_verify.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCORERS = ["untrained", "C1", "C2", "C3"]
SETS = ["A1", "A2", "A3", "B1", "B2", "B3"]


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


def reading_values(text):
    t, per = {}, {}
    sections = re.split(r"^=== ", text, flags=re.M)
    for sec in sections:
        m = re.match(r"T = (k2|mean \|l\|)\(s on B1 to B3 pooled\) / (?:k2|mean \|l\|)\(s on A1 to A3 pooled\), (int8|bf16)", sec)
        if m:
            stat = "k2" if m.group(1) == "k2" else "mabs"
            for line in sec.splitlines()[1:]:
                mm = re.match(r"\s+(untrained|C1|C2|C3)\s+T (\d+\.\d+) \(", line)
                if mm:
                    t[(mm.group(1), m.group(2), stat)] = mm.group(2)
    cache = None
    for line in text.splitlines():
        m = re.match(r"\s+k2 / mean \|l\| per scorer and text set, (int8|bf16):", line)
        if m:
            cache = m.group(1)
            continue
        m = re.match(r"\s+(untrained|C1|C2|C3)\s+(A1 .*)$", line)
        if m and cache:
            for item in m.group(2).split("; "):
                s, val = item.split(" ")
                k2, mabs = val.split("/")
                per[(m.group(1), cache, s)] = (k2, mabs)
    return t, per


def verify_values(text):
    t, per = {}, {}
    scorer = cache = None
    for line in text.splitlines():
        m = re.match(r"(untrained|C1|C2|C3)\s+(int8|bf16) pooled .*T_k2 (\S+) T_mabs (\S+)$", line)
        if m:
            scorer, cache = m.group(1), m.group(2)
            t[(scorer, cache, "k2")] = float(m.group(3))
            t[(scorer, cache, "mabs")] = float(m.group(4))
            continue
        m = re.match(r"\s+per set: (.*)$", line)
        if m:
            for item in m.group(1).split("; "):
                mm = re.match(r"(\S+) k2 (\S+) \|l\| (\S+)$", item)
                per[(scorer, cache, mm.group(1))] = (float(mm.group(2)), float(mm.group(3)), mm.group(2), mm.group(3))
    return t, per


def five_at_cut(printed, keep_decimals):
    """True when the printed recomputed value has a 5 right after the digits the reading keeps."""
    mant = printed.split("e")[0]
    digits = mant.split(".")[1] if "." in mant else ""
    return len(digits) > keep_decimals and digits[keep_decimals] == "5" and set(digits[keep_decimals + 1:]) <= {"0"}


def main():
    rt, rp = reading_values(read("read_d24_same_path_output.txt"))
    vt, vp = verify_values(read("verify_d24_reading_output.txt"))
    assert len(rt) == 16 and len(vt) == 16, (len(rt), len(vt))
    assert len(rp) == 48 and len(vp) == 48, (len(rp), len(vp))
    agree = total = 0
    notes = []
    for key in sorted(rt):
        total += 1
        if "%.4f" % vt[key] == rt[key]:
            agree += 1
        else:
            notes.append("T %s: reading %s, recomputed %.6f" % (key, rt[key], vt[key]))
    for key in sorted(rp):
        k2_r, mabs_r = rp[key]
        k2_v, mabs_v, k2_vs, mabs_vs = vp[key]
        for label, printed_r, value, printed_v, fmt, keep in (("k2", k2_r, k2_v, k2_vs, "%.3e", 3),
                                                              ("mean |l|", mabs_r, mabs_v, mabs_vs, "%.4f", 4)):
            total += 1
            if fmt % value == printed_r:
                agree += 1
            elif five_at_cut(printed_v, keep):
                agree += 1
                notes.append("%s %s: 5 at the cut (recomputed %s, reading %s); either rounding" % (label, key, printed_v, printed_r))
            else:
                notes.append("%s %s: reading %s, recomputed %s" % (label, key, printed_r, printed_v))
    for line in notes:
        print("  " + line)
    print("%d of %d values agree (16 ratios T, 96 per-set values)" % (agree, total))
    return 0 if agree == total else 1


if __name__ == "__main__":
    sys.exit(main())
