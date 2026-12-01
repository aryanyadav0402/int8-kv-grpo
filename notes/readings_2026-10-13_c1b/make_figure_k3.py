"""One figure of D20: K3 during training for the six runs of D19,
and K3 of each final model in a fresh engine with the 8-bit cache (TK-44 and TK-46).

Usage: python3 -I make_figure_k3.py OUT.svg A1=metrics.jsonl A2=... A3=... B1=... B2=... B3=... [C1=... C2=... C3=...] [--display-width 800] [--paper]

--paper (added 15 Oct for the paper): no headline, subtitles or footer (the caption carries them); the drawing
is cropped to the legend, the panels and their axis labels (y from 95 to 500).

--large-type (added 26 Nov for paper v1.5, with --paper and C): type about 1.5 times larger, so that it prints at about
7 pt or more at the paper's text width; the legend in two rows, the panels re-spaced, and the right panel titled
"Final models in a fresh int8 engine" (the old title, "Final weights", read as a claim about the weights). The data and
the scales are unchanged. Without --large-type every output is unchanged, byte for byte.

C1=... C2=... C3=... (added 27 Oct for the paper's version 2 of the draft): arm C of D21 (the 8-bit cache with
token-level TIS at cap 2) in a third colour, slot 3 of the reference palette (#1baf7a; all pairs pass the
checks for colour-vision deficiency, worst Delta E 9.2; its contrast on the surface is
2.74, so every C mark has a text label). Without C the output is unchanged, byte for byte.

The drawing is 1200 x 560 units; --display-width sets the width the SVG asks for (QuickLook draws
an 800-pixel window, so 800 makes `qlmanage -t` render the whole figure).

Standard library only. The F8 values are the ones in read_tk46_output.txt (part 3).
"""
import json
import math
import sys

# F8: K3 with the 8-bit cache, per final model (read_tk46_output.txt, part 3; C: read_tk51_output.txt, part 0).
F8 = [("untrained", None, 4.511e-3), ("A1", "A", 4.747e-3), ("A2", "A", 4.726e-3), ("A3", "A", 5.026e-3),
      ("B1", "B", 2.781e-2), ("B2", "B", 2.639e-2), ("B3", "B", 1.126e-2)]
F8_C = [("C1", "C", 3.943e-3), ("C2", "C", 5.036e-3), ("C3", "C", 5.052e-3)]

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", None: MUTED}  # categorical slots 1, 2 and 3 of the reference palette
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

W, H = 1200, 560
TOP, BOTTOM = 170, 450
LEFT = (90, 640)
RIGHT = (790, 1120)
YMIN, YMAX = 3e-4, 4e-2


def y(v):
    f = (math.log10(v) - math.log10(YMIN)) / (math.log10(YMAX) - math.log10(YMIN))
    return BOTTOM - f * (BOTTOM - TOP)


def x_step(s):
    return LEFT[0] + (s - 1) / 43.0 * (LEFT[1] - LEFT[0])


SIZE = {}  # --large-type maps the default type sizes to larger ones


def text(x, yy, s, size=12, fill=MUTED, anchor="start", weight="400"):
    size = SIZE.get(size, size)
    return ('<text x="%.1f" y="%.1f" font-family="%s" font-size="%s" font-weight="%s" fill="%s" text-anchor="%s">%s</text>'
            % (x, yy, FONT, size, weight, fill, anchor, s))


def load(path):
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if "rollout_corr/k3_kl" in r["data"]:  # the step-0 record holds validation only
                rows[int(r["step"])] = r["data"]["rollout_corr/k3_kl"]
    return [rows[s] for s in range(1, 45)]


def main():
    out = sys.argv[1]
    args = sys.argv[2:]
    dw = W
    paper = "--paper" in args
    if paper:
        args.remove("--paper")
    large = "--large-type" in args
    if large:
        args.remove("--large-type")
    if "--display-width" in args:
        i = args.index("--display-width")
        dw = int(args[i + 1])
        del args[i:i + 2]
    runs = dict(a.split("=", 1) for a in args)
    k3 = {name: load(path) for name, path in runs.items()}
    withc = any(name.startswith("C") for name in k3)
    assert sorted(k3) == ["A1", "A2", "A3", "B1", "B2", "B3"] + (["C1", "C2", "C3"] if withc else []), sorted(k3)
    global LEFT, RIGHT, TOP, BOTTOM
    if withc:  # the right panel needs room for three more points
        LEFT, RIGHT = (90, 610), (740, 1150)
    if large:
        assert paper and withc, "--large-type is for the paper's figure with C"
        LEFT, RIGHT, TOP, BOTTOM = (80, 540), (680, 1170), 205, 470
        SIZE.update({11: 16, 12: 18, 13: 19, 14: 21})
    lab1, lab2 = (26, 56) if large else (20, 42)  # the axis labels below each panel
    f8 = F8 + (F8_C if withc else [])
    y0, h = ((95, 445) if large else (95, 405)) if paper else (0, H)
    e = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 %d %d %d">' % (dw, round(dw * h / W), y0, W, h),
         '<rect y="%d" width="%d" height="%d" fill="%s"/>' % (y0, W, h, SURFACE)]
    head = []
    head.append(text(40, 44, "With an 8-bit KV cache in rollouts, the mismatch grows in training and stays in the final weights",
                  size=19, fill=INK, weight="600"))
    head.append(text(40, 68, "Qwen3-1.7B (thinking off), GRPO in verl on MATH, 44 steps, three runs per arm; "
                     + ("A and B uncorrected, C with token-level TIS." if withc else "no correction in either arm."),
                  size=13, fill=INK2))
    head.append(text(40, 86, "K3: estimated KL between the rollout engine's and the trainer's token probabilities on the sampled tokens.",
                  size=13, fill=INK2))
    if not paper:
        e.extend(head)
    # legend
    if withc:
        legend = ((40, "A", "BF16 rollouts (A1&#8211;A3)"), (250, "B", "8-bit KV cache, no correction (B1&#8211;B3)"),
                  (545, "C", "8-bit KV cache and token-level TIS (C1&#8211;C3)"))
        dot = 895
    else:
        legend = ((40, "B", "8-bit KV cache in rollouts (B1&#8211;B3)"), (330, "A", "BF16 rollouts (A1&#8211;A3)"))
        dot = 536
    rows = {}
    if large:  # two rows: A and B, then C and the untrained model
        legend = ((40, "A", "BF16 rollouts (A1&#8211;A3)", 112), (560, "B", "int8 KV cache, no correction (B1&#8211;B3)", 112),
                  (40, "C", "int8 KV cache and token-level TIS (C1&#8211;C3)", 144))
        dot, rows = 560, {"dot": 144}
    for item in legend:
        lx, key, label = item[:3]
        ly = item[3] if len(item) > 3 else 112
        e.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2" stroke-linecap="round"/>' % (lx, ly, lx + 22, ly, COLOR[key]))
        e.append(text(lx + 30, ly + 4 + (2 if large else 0), label, size=13, fill=INK2))
    dy = rows.get("dot", 112)
    e.append('<circle cx="%d" cy="%d" r="5" fill="%s" stroke="%s" stroke-width="2"/>' % (dot, dy, MUTED, SURFACE))
    e.append(text(dot + 12, dy + 4 + (2 if large else 0), "untrained model (right panel)", size=13, fill=INK2))
    # panel titles
    ty = 184 if large else 148
    e.append(text(LEFT[0], ty, "During training: K3 at each step", size=14, fill=INK, weight="600"))
    e.append(text(RIGHT[0], ty, "Final models in a fresh int8 engine" if large else "Final weights, fresh engine with the 8-bit cache",
                  size=14, fill=INK, weight="600"))
    ticks = [(5e-4, "5e-4"), (1e-3, "1e-3"), (2e-3, "2e-3"), (5e-3, "5e-3"), (1e-2, "1e-2"), (2e-2, "2e-2")]
    for x0, x1 in (LEFT, RIGHT):
        for v, lab in ticks:
            e.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="1"/>' % (x0, y(v), x1, y(v), GRID))
            e.append(text(x0 - (9 if large else 8), y(v) + (6 if large else 4), lab, anchor="end"))
        e.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="1"/>' % (x0, BOTTOM, x1, BOTTOM, AXIS))
    if not paper:  # in the paper the caption explains the line: the upper edge of D19's K3 band (2e-3 to 1e-2), fixed before the runs
        e.append(text(LEFT[0] + 6, y(1e-2) - 6, "1e-2: line fixed before the runs", size=11))
    # left panel: x ticks and lines
    for s in (1, 10, 20, 30, 44):
        e.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1"/>' % (x_step(s), BOTTOM, x_step(s), BOTTOM + 5, AXIS))
        e.append(text(x_step(s), BOTTOM + lab1, str(s), anchor="middle"))
    e.append(text((LEFT[0] + LEFT[1]) / 2, BOTTOM + lab2, "training step", anchor="middle", fill=INK2))
    for name in ("A1", "A2", "A3", "B1", "B2", "B3") + (("C1", "C2", "C3") if withc else ()):
        pts = " ".join("%.1f,%.1f" % (x_step(s), y(v)) for s, v in zip(range(1, 45), k3[name]))
        if name[0] == "C":  # C runs over B's early steps: a surface halo keeps both visible where they meet
            e.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>'
                     % (pts, SURFACE))
        e.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
                 % (pts, COLOR[name[0]]))
    ey = 6 if large else 4
    e.append(text(LEFT[1] + 8, y((k3["B1"][-1] + k3["B2"][-1]) / 2) + ey, "B1, B2", fill=INK2))
    e.append(text(LEFT[1] + 8, y(k3["B3"][-1]) + ey, "B3", fill=INK2))
    e.append(text(LEFT[1] + 8, y(sum(k3[n][-1] for n in ("A1", "A2", "A3")) / 3) + ey, "A1&#8211;A3", fill=INK2))
    if withc:
        e.append(text(LEFT[1] + 8, y(sum(k3[n][-1] for n in ("C1", "C2", "C3")) / 3) + ey, "C1&#8211;C3", fill=INK2))
    # right panel: one dot per final model
    if large:
        xs = {"untrained": 712, "A1": 768, "A2": 812, "A3": 856, "B1": 912, "B2": 956, "B3": 1000, "C1": 1056, "C2": 1100, "C3": 1144}
    elif withc:
        xs = {"untrained": 763, "A1": 815, "A2": 851, "A3": 887, "B1": 939, "B2": 975, "B3": 1011, "C1": 1063, "C2": 1099, "C3": 1135}
    else:
        xs = {"untrained": 815, "A1": 880, "A2": 922, "A3": 964, "B1": 1020, "B2": 1062, "B3": 1104}
    for name, arm, v in f8:
        e.append('<circle cx="%d" cy="%.1f" r="6" fill="%s" stroke="%s" stroke-width="2"/>' % (xs[name], y(v), COLOR[arm], SURFACE))
        e.append(text(xs[name], BOTTOM + lab1, name, anchor="middle"))
        if arm == "B":
            e.append(text(xs[name], y(v) - (17 if large else 14), "&#215;%.1f" % (v / F8[0][2]), anchor="middle", fill=INK2))
    a_top = min(y(v) for _, arm, v in F8 if arm == "A")
    e.append(text(xs["A2"], a_top - (17 if large else 14), "&#215;1.05&#8211;1.11", anchor="middle", fill=INK2))
    if withc:
        c_top = min(y(v) for _, arm, v in F8_C)
        lo, hi = min(v for _, _, v in F8_C) / F8[0][2], max(v for _, _, v in F8_C) / F8[0][2]
        e.append(text(xs["C2"], c_top - (17 if large else 14), "&#215;%.2f&#8211;%.2f" % (lo, hi), anchor="middle", fill=INK2))
    e.append(text((RIGHT[0] + RIGHT[1]) / 2, BOTTOM + lab2, "final model (&#215;: relative to the untrained model)", anchor="middle", fill=INK2))
    if not paper:
        e.append(text(40, 530, "Right: K3 of each final model on 1,024 fresh samples (256 training prompts &#215; 4) in a new vLLM engine with the "
                      "8-bit cache, against the trainer's BF16 log-probs. Same scale as the left panel.", size=12))
    e.append("</svg>")
    open(out, "w").write("\n".join(e) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
