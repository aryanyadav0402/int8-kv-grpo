#!/usr/bin/env python3
"""The restructured paper's two new figures (26 Nov 2026; v1.4).

Figure 1, fig_alpha.svg: alpha at layer 14, cross-fitted, with its 95% bootstrap interval over the 200 texts, for every
final model: (a) the first study (A1 to A3, B1 to B3, C1 to C3), from read_tk49_output.txt and read_tk51_deep_output.txt;
(b) the replication (A, AT, B, C in three seed blocks), from describe_v3_probes_output.txt. Alpha is compared within a study,
so the two are separate panels.
Figure 3 (fig:k2; the K3 figure is Figure 2), fig_k2.svg: the replication's k2 on the fixed corpus under the int8 cache at step 44 (the quantity in P1's Y), per
model, on a log scale, from table8_precise_v3_output.txt (full precision), with the untrained model's value as a dashed line,
computed here from D24's archived scoring of the untrained model (the same seven sets, the same path; a description).

Colour encodes the KV cache the rollouts used (slots 1 to 3 of a reference palette, all pairs checked for colour-vision deficiency:
BF16 blue, int8 orange, int8 with token-level TIS aqua); the arm is read from its position and label. Every value drawn is
printed to stdout, which is saved beside this file, as are the untrained model's seven per-set values. The type is
sized to print at 7 pt or more at the paper's text width (v1.4, after a review). Standard library only.
Usage (from the repo root): python3 -I notes/readings_v2/make_figures_v14.py paper/figures
"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
D24_UNTRAINED = os.path.expanduser("~/Projects/mismatch-lab-results/tk57/d24-desc/results/tk57-desc-untrained-3743877")
SETS = ["untrained_int8", "A1", "A2", "A3", "B1", "B2", "B3"]

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CACHE = {"BF16": "#2a78d6", "int8": "#eb6834", "int8+TIS": "#1baf7a"}
ARM_CACHE = {"A": "BF16", "AT": "BF16", "B": "int8", "C": "int8+TIS"}
ARM_LABEL = {"A": ("A", "BF16 cache"), "AT": ("AT", "BF16, Triton"), "B": ("B", "int8 cache"),
             "C": ("C", "int8 + TIS")}
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def read(rel):
    with open(os.path.join(HERE, rel)) as f:
        return f.read()


def alpha_v1():
    out = {}
    for m in re.finditer(r"^\s+(A[123]|B[123])\s+\+(\d\.\d{4}) \(\+(\d\.\d{4}) to \+(\d\.\d{4})\)", read(
            "../readings_2026-10-13_c1b/read_tk49_output.txt"), re.M):
        out.setdefault(m.group(1), tuple(float(x) for x in m.groups()[1:]))
    for m in re.finditer(r"^\s+(C[123])\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+\S+\s+\S+\s+\S+\s+\S+\s+(\d\.\d{3}) \((\d\.\d{3}) to (\d\.\d{3})\)",
                         read("read_tk51_deep_output.txt"), re.M):
        out.setdefault(m.group(1), tuple(float(x) for x in m.groups()[1:]))
    assert sorted(out) == ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"], sorted(out)
    return out


def alpha_v3():
    out = {}
    for m in re.finditer(r"^(A|AT|B|C)-b(\d)\s+F8 .*\| alpha (\d\.\d{3}) \((\d\.\d{3}) to (\d\.\d{3})\)", read(
            "describe_v3_probes_output.txt"), re.M):
        out[(m.group(1), int(m.group(2)))] = tuple(float(x) for x in m.groups()[2:])
    assert len(out) == 12, len(out)
    return out


def k2_v3():
    out = {}
    for m in re.finditer(r"^(A|AT|B|C)-b(\d)\s+k2 int8 (\S+)\s", read("table8_precise_v3_output.txt"), re.M):
        out[(m.group(1), int(m.group(2)))] = float(m.group(3))
    assert len(out) == 12, len(out)
    return out


def k2_untrained():
    """The untrained model's k2 on the fixed corpus under int8: the mean over the seven sets of each set's
    sum l^2 / (2 n), as Y is defined (D24's scoring of the untrained model, the same protocol)."""
    vals = []
    for s in SETS:
        with open(os.path.join(D24_UNTRAINED, "int8", s, "per_prompt.json")) as f:
            d = json.load(f)
        assert d["texts"] == s and d["cache"] == "int8" and d["mode"] == "prefill"
        n = l2 = 0.0
        for row in d["per_prompt"].values():
            for r in row.values():
                n += r[0]
                l2 += r[3]
        vals.append(l2 / (2.0 * n))
    return sum(vals) / len(vals), dict(zip(SETS, vals))


def text(x, y, s, size=15, fill=INK2, anchor="middle", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>' + "".join(body) + "</svg>\n")


def legend(x, y):
    body, cx = [], x
    for name, label in (("BF16", "BF16 KV cache"), ("int8", "int8 KV cache"), ("int8+TIS", "int8 KV cache + token-level TIS")):
        body.append(f'<circle cx="{cx:.1f}" cy="{y - 5:.1f}" r="6" fill="{CACHE[name]}" stroke="{SURFACE}" stroke-width="2"/>')
        body.append(text(cx + 13, y, label, size=20, anchor="start", fill=INK2))
        cx += 40 + 10.8 * len(label)
    return body


def fig_alpha(v1, v3):
    W, H, TOP, BOT = 1200, 540, 92, 400
    ymin, ymax = -0.05, 1.15
    y = lambda v: BOT - (v - ymin) / (ymax - ymin) * (BOT - TOP)
    body = legend(90, 30)
    panels = [((90, 520), "(a) First study: one prompt order", ["A", "B", "C"]),
              ((640, 1160), "(b) Replication: three seed blocks", ["A", "AT", "B", "C"])]
    for (x0, x1), title, arms in panels:
        body.append(text(x0, TOP - 24, title, size=22, anchor="start", fill=INK, weight="600"))
        for t in (0, 0.25, 0.5, 0.75, 1.0):
            body.append(f'<line x1="{x0}" x2="{x1}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
            body.append(text(x0 - 9, y(t) + 7, f"{t:g}", size=19, anchor="end", fill=MUTED))
        body.append(f'<line x1="{x0}" x2="{x1}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{AXIS}" stroke-width="1.5" stroke-dasharray="5 4"/>')
        body.append(text(x1, y(0) - 8, "untrained model = 0", size=18, anchor="end", fill=MUTED))
        step = (x1 - x0) / len(arms)
        cx = {a: x0 + step * (i + 0.5) for i, a in enumerate(arms)}
        for a in arms:
            short, desc = ARM_LABEL[a]
            body.append(text(cx[a], BOT + 34, short, size=23, fill=INK, weight="600"))
            body.append(text(cx[a], BOT + 60, desc, size=19, fill=MUTED))
        if len(arms) == 3:
            for a in arms:
                for i, run in enumerate((1, 2, 3)):
                    a_, lo, hi = v1[f"{a}{run}"]
                    px = cx[a] + (i - 1) * 26
                    body.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{y(lo):.1f}" y2="{y(hi):.1f}" stroke="{INK2}" stroke-width="2"/>')
                    body.append(f'<circle cx="{px:.1f}" cy="{y(a_):.1f}" r="6.5" fill="{CACHE[ARM_CACHE[a]]}" stroke="{SURFACE}" stroke-width="2"/>')
        else:
            for b in (1, 2, 3):
                pts = [(cx[a] + (b - 2) * 22, v3[(a, b)][0]) for a in arms]
                body.append('<polyline fill="none" stroke="%s" stroke-width="1.5" points="%s"/>' % (
                    AXIS, " ".join(f"{px:.1f},{y(v):.1f}" for px, v in pts)))
            for a in arms:
                for b in (1, 2, 3):
                    a_, lo, hi = v3[(a, b)]
                    px = cx[a] + (b - 2) * 22
                    body.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{y(lo):.1f}" y2="{y(hi):.1f}" stroke="{INK2}" stroke-width="2"/>')
                    body.append(f'<circle cx="{px:.1f}" cy="{y(a_):.1f}" r="6.5" fill="{CACHE[ARM_CACHE[a]]}" stroke="{SURFACE}" stroke-width="2"/>')
            body.append(text(x1, BOT + 94, "grey lines join the four models of a seed block", size=18, anchor="end", fill=MUTED))
    body.append(f'<text transform="translate(26,{(TOP + BOT) / 2:.0f}) rotate(-90)" font-family="{FONT}" font-size="20" '
                f'fill="{INK2}" text-anchor="middle">α at layer 14 (thinking direction)</text>')
    return svg(W, H, body)


def fig_k2(v3, untrained):
    W, H, TOP, BOT, X0, X1 = 1200, 510, 80, 380, 170, 1120
    lmin, lmax = math.log10(4e-3), math.log10(3e-1)
    y = lambda v: BOT - (math.log10(v) - lmin) / (lmax - lmin) * (BOT - TOP)
    body = legend(150, 30)
    for t, lab in ((5e-3, "0.005"), (1e-2, "0.01"), (2e-2, "0.02"), (5e-2, "0.05"), (1e-1, "0.1"), (2e-1, "0.2")):
        body.append(f'<line x1="{X0}" x2="{X1}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(text(X0 - 9, y(t) + 7, lab, size=19, anchor="end", fill=MUTED))
    body.append(f'<line x1="{X0}" x2="{X1}" y1="{y(untrained):.1f}" y2="{y(untrained):.1f}" stroke="{AXIS}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    # between the dashed line and the 0.005 gridline, about 21 px below it (v1.4, after a further review)
    body.append(text(X1, y(untrained) + 17, "untrained model", size=18, anchor="end", fill=MUTED))
    arms = ["A", "AT", "B", "C"]
    step = (X1 - X0) / len(arms)
    cx = {a: X0 + step * (i + 0.5) for i, a in enumerate(arms)}
    for a in arms:
        short, desc = ARM_LABEL[a]
        body.append(text(cx[a], BOT + 34, short, size=23, fill=INK, weight="600"))
        body.append(text(cx[a], BOT + 60, desc, size=19, fill=MUTED))
    for b in (1, 2, 3):
        pts = [(cx[a] + (b - 2) * 24, v3[(a, b)]) for a in arms]
        body.append('<polyline fill="none" stroke="%s" stroke-width="1.5" points="%s"/>' % (
            AXIS, " ".join(f"{px:.1f},{y(v):.1f}" for px, v in pts)))
    for a in arms:
        for b in (1, 2, 3):
            px = cx[a] + (b - 2) * 24
            body.append(f'<circle cx="{px:.1f}" cy="{y(v3[(a, b)]):.1f}" r="7" fill="{CACHE[ARM_CACHE[a]]}" stroke="{SURFACE}" stroke-width="2"/>')
    body.append(text(X1, BOT + 94, "grey lines join the four models of a seed block (blocks 1, 2, 3 from left to right)", size=18,
                     anchor="end", fill=MUTED))
    body.append(f'<text transform="translate(34,{(TOP + BOT) / 2:.0f}) rotate(-90)" font-family="{FONT}" font-size="20" '
                f'fill="{INK2}" text-anchor="middle">k₂, fixed corpus, int8 cache (log)</text>')
    return svg(W, H, body)


def main():
    outdir = sys.argv[1]
    v1, v3, k2 = alpha_v1(), alpha_v3(), k2_v3()
    unt, unt_sets = k2_untrained()
    with open(os.path.join(outdir, "fig_alpha.svg"), "w") as f:
        f.write(fig_alpha(v1, v3))
    with open(os.path.join(outdir, "fig_k2.svg"), "w") as f:
        f.write(fig_k2(k2, unt))
    print("== Figure 1, alpha (point, interval)")
    for k in sorted(v1):
        print("  first study %-3s %.4f (%.4f to %.4f)" % ((k,) + v1[k]))
    for k in sorted(v3, key=lambda t: (t[1], ["A", "AT", "B", "C"].index(t[0]))):
        print("  replication %-2s block %d  %.3f (%.3f to %.3f)" % ((k[0], k[1]) + v3[k]))
    print("== Figure 3 (fig:k2), k2 on the fixed corpus under int8 (replication, step 44)")
    for k in sorted(k2, key=lambda t: (t[1], ["A", "AT", "B", "C"].index(t[0]))):
        print("  %-2s block %d  %.4e" % (k[0], k[1], k2[k]))
    print("  untrained model (D24's scoring, the same seven sets and path; a description): %.4e" % unt)
    for k in SETS:
        print("    untrained model, set %-14s k2 %.4e" % (k, unt_sets[k]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
