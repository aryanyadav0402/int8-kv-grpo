#!/usr/bin/env python3
"""Numbers derived for the paper's section on the second study (D25, v3), written on 26 Nov 2026 after
the confirmatory reading. It reads only the saved outputs beside it, so every derived number in the paper has a
source: read_tk56_output.txt (the reading), verify_tk56_reading_output.txt (the recomputation, for the post hoc
BF16-cache contrast) and describe_v3_probes_output.txt. Descriptions and post hoc arithmetic only; no statement.

It prints: the contrasts as ratios (exp of a difference in log); how far the checks V2 and V3 moved each made
statement; the largest C minus A and C minus AT each interval allows, as a share of B minus A and B minus AT (as the
paper's Table 4 does for the first study; post hoc); B minus AT under BF16 as a share of the same under int8, in
log terms (post hoc); the per-block differences in E and P, in pp, and which arm is lowest in each block; and the
ranges of the per-model values. Usage (standard library only, from the repo root):
    python3 -I notes/readings_v2/paper_v3_numbers.py
"""
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["A", "AT", "B", "C"]


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


def contrast(text, label):
    """(per block, mean, lo, hi) of the first line that starts with label and has 'per block'."""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(label) and "per block" in s:
            nums = [float(x) for x in re.findall(r"[-+]\d+\.\d+", s.split("per block", 1)[1])]
            return nums[:3], nums[3], nums[4], nums[5]
    raise KeyError(label)


def main():
    rd, vf = read("read_tk56_output.txt"), read("verify_tk56_reading_output.txt")
    c = {
        "P1": contrast(rd, "B - AT          "),
        "P1 mean|l|": contrast(rd, "robustness: B - AT on log mean |l|"),
        "cache-specific": contrast(rd, "cache-specific:"),
        "B - A, log k2": contrast(rd, "B - A (replication contrast)"),
        "R1 B - AT, alpha": contrast(rd.split("=== R1")[1], "B - AT"),
        "R1 B - A, alpha": contrast(rd.split("=== R1")[1], "B - A (replication of v1)"),
        "R5 C - B, alpha": contrast(rd, "C - B, alpha"),
        "R5 C - B, log k2": contrast(rd, "C - B, log k2_fix int8"),
        "C - AT, alpha": contrast(rd, "C - AT, alpha"),
        "C - A, alpha": contrast(rd, "C - A, alpha"),
        "C - AT, log k2": contrast(rd, "C - AT, log k2_fix int8"),
        "C - A, log k2": contrast(rd, "C - A, log k2_fix int8"),
        "B - AT, log k2 bf16 (post hoc)": contrast(vf, "B - AT, log k2_fix bf16"),
    }
    print("== ratios: exp of each log contrast, mean (95% interval)")
    for k in ("P1", "P1 mean|l|", "cache-specific", "B - A, log k2", "R5 C - B, log k2", "C - AT, log k2",
              "C - A, log k2", "B - AT, log k2 bf16 (post hoc)"):
        _, m, lo, hi = c[k]
        two = lambda x: ("%#.2g" % x).rstrip(".")  # two significant digits, as the paper rounds the large ratios
        print("  %-32s %.3g (%.3g to %.3g); to two digits %s (%s to %s)" % (
            k, math.exp(m), math.exp(lo), math.exp(hi), two(math.exp(m)), two(math.exp(lo)), two(math.exp(hi))))

    print("== Table 5's rows, rounded to two decimals as the paper prints them (per block; mean (95% interval))")
    rows = [("P1", "B - AT, Y int8", "P1"), ("", "B - AT, mean |l| int8", "P1 mean|l|"),
            ("", "cache-specific", "cache-specific"), ("", "B - A, Y int8", "B - A, log k2"),
            ("R1", "B - AT, alpha", "R1 B - AT, alpha"), ("", "B - A, alpha", "R1 B - A, alpha"),
            ("R5", "C - B, alpha", "R5 C - B, alpha"), ("", "C - B, Y int8", "R5 C - B, log k2"),
            ("", "C - AT, alpha", "C - AT, alpha"), ("", "C - A, alpha", "C - A, alpha"),
            ("", "C - AT, Y int8", "C - AT, log k2"), ("", "C - A, Y int8", "C - A, log k2")]
    r2 = rd.split("=== R2")[1]
    for label, field in (("AT - A, alpha", "AT - A, alpha"), ("AT - A, Y int8", "AT - A, log k2_fix int8"),
                         ("AT - A, F8 (log)", "AT - A, F8")):
        c["R2 " + label] = contrast(r2, field)
        rows.insert(6 + len([r for r in rows if r[0] == "R2" or r[2].startswith("R2 ")]), ("R2", label, "R2 " + label))
    for tag, label, key in rows:
        ds, m, lo, hi = c[key]
        print("  table 5 row: %-3s %-22s %s & %+.2f (%+.2f to %+.2f)" % (
            tag, label, " & ".join("%+.2f" % d for d in ds), m, lo, hi))

    print("== how far V2 and V3 moved each made statement on k2 (percent of the primary mean)")
    for label, key in (("P1 B - AT", "P1"), ("R5 C - B", "R5 C - B, log k2")):
        primary = c[key][1]
        for line in rd.splitlines():
            if line.strip().startswith(label + " under"):
                moved = float(re.search(r"mean ([-+]\d+\.\d+) against", line).group(1))
                print("  %-10s %-48s %+.4f: moved %.2f%%" % (label, line.strip().split(":")[0], moved,
                                                              100 * abs(moved - primary) / abs(primary)))

    print("== the largest C minus BF16 each interval allows, as a share of B minus that arm (post hoc)")
    for name, cb, bb in (("alpha, against A", "C - A, alpha", "R1 B - A, alpha"),
                         ("alpha, against AT", "C - AT, alpha", "R1 B - AT, alpha"),
                         ("log k2, against A", "C - A, log k2", "B - A, log k2"),
                         ("log k2, against AT", "C - AT, log k2", "P1")):
        hi, gap = c[cb][3], c[bb][1]
        print("  %-20s upper %+.4f / gap %+.4f = %.1f%%" % (name, hi, gap, 100 * hi / gap))

    bf, i8 = c["B - AT, log k2 bf16 (post hoc)"][1], c["P1"][1]
    print("== B - AT under BF16 as a share of B - AT under int8, in log terms (post hoc): %.4f / %.4f = %.1f%%"
          % (bf, i8, 100 * bf / i8))
    print("   B - AT under BF16, per block: %s" % ", ".join("%+.2f" % d for d in c["B - AT, log k2 bf16 (post hoc)"][0]))

    per = {}
    for line in rd.split("=== per model")[1].split("===")[0].splitlines():
        m = re.match(r"\s+(A|AT|B|C)-b(\d)\s+k2fix44 int8 (\S+) bf16 (\S+) \| mean\|l\| int8 (\S+) \| K3fix int8 (\S+) "
                     r"\| alpha (\S+) \| F8 (\S+) \| E (\S+) P (\S+) \| entropy (\S+)", line)
        if m:
            arm, b = m.group(1), int(m.group(2))
            per[(arm, b)] = dict(zip(("k2i", "k2b", "mabs", "k3", "alpha", "F8", "E", "P", "ent"),
                                     (float(x) for x in m.groups()[2:])))
    assert len(per) == 12, len(per)
    print("== E and P at 4k, per block (pp; descriptions)")
    for stat in ("E", "P"):
        for x, y in (("B", "AT"), ("B", "A"), ("C", "B"), ("C", "AT"), ("C", "A")):
            d = [100 * (per[(x, b)][stat] - per[(y, b)][stat]) for b in (1, 2, 3)]
            print("  %s %s - %s: %s; mean %+.2f" % (stat, x, y, ", ".join("%+.2f" % v for v in d), sum(d) / 3))
        print("  %s lowest arm in each block: %s" % (stat, [min(ARMS, key=lambda a: per[(a, b)][stat]) for b in (1, 2, 3)]))
    print("== ranges by arm over the three blocks (descriptions)")
    for arm in ARMS:
        vals = [per[(arm, b)] for b in (1, 2, 3)]
        print("  %-2s k2 int8 %.3e to %.3e | k2 bf16 %.3e to %.3e | mean|l| %.4f to %.4f | K3 %.2e to %.2e | alpha %.3f to %.3f"
              " | E %.4f to %.4f | P %.4f to %.4f | entropy %.3f to %.3f" % (
                  arm, min(v["k2i"] for v in vals), max(v["k2i"] for v in vals), min(v["k2b"] for v in vals),
                  max(v["k2b"] for v in vals), min(v["mabs"] for v in vals), max(v["mabs"] for v in vals),
                  min(v["k3"] for v in vals), max(v["k3"] for v in vals), min(v["alpha"] for v in vals),
                  max(v["alpha"] for v in vals), min(v["E"] for v in vals), max(v["E"] for v in vals),
                  min(v["P"] for v in vals), max(v["P"] for v in vals), min(v["ent"] for v in vals),
                  max(v["ent"] for v in vals)))
    others = [per[(a, b)] for a in ("A", "AT", "C") for b in (1, 2, 3)]
    print("  the nine others: alpha %.3f to %.3f | entropy %.3f to %.3f | K3 %.2e to %.2e" % (
        min(v["alpha"] for v in others), max(v["alpha"] for v in others), min(v["ent"] for v in others),
        max(v["ent"] for v in others), min(v["k3"] for v in others), max(v["k3"] for v in others)))
    print("  B over AT in k2 int8 per block: %s" % ", ".join("%.1f" % (per[("B", b)]["k2i"] / per[("AT", b)]["k2i"])
                                                          for b in (1, 2, 3)))

    # The appendix's per-model tables, rows as the paper prints them (values from the reading's per-model lines and,
    # for F16 and alpha's interval, from describe_v3_probes_output.txt).
    desc = {}
    for line in read("describe_v3_probes_output.txt").splitlines():
        m = re.match(r"(A|AT|B|C)-b(\d)\s+F8 (\S+) .*\| F16 (\S+) .*\| alpha (\S+) \((\S+) to (\S+)\)", line)
        if m:
            desc[(m.group(1), int(m.group(2)))] = [float(x) for x in m.groups()[2:]]
    assert len(desc) == 12, len(desc)

    def e(x, sig):
        mant, ex = ("%.*e" % (sig - 1, x)).split("e")
        return "%se%d" % (mant, int(ex))

    print("== the appendix's tables, as printed in the paper")
    for b in (1, 2, 3):
        for arm in ARMS:
            v = per[(arm, b)]
            print("  fixed-text row: %s & %d & %s & %s & %.4f & %s \\\\" % (
                arm, b, e(v["k2i"], 3), e(v["k2b"], 3), v["mabs"], e(v["k3"], 3)))
    for b in (1, 2, 3):
        for arm in ARMS:
            v, d = per[(arm, b)], desc[(arm, b)]
            assert abs(d[0] - v["F8"]) / v["F8"] < 5e-4, (arm, b, d[0], v["F8"])  # 5 vs 4 significant digits
            assert abs(d[2] - v["alpha"]) < 5e-4, (arm, b, d[2], v["alpha"])
            print("  other row: %s & %d & %.3f (%.3f to %.3f) & %s & %s & %.4f & %.4f & %.3f \\\\" % (
                arm, b, d[2], d[3], d[4], e(d[0], 4), e(d[1], 4), v["E"], v["P"], v["ent"]))
    return 0


if __name__ == "__main__":
    main()
