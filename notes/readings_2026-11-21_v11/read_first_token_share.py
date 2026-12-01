#!/usr/bin/env python3
"""Where the engine-trainer disagreement sits in the TK-53 probe files: the first answer token's share.

A description, post hoc (paper v1.1, Section 3.6, "Where the int8 errors sit"). Written on 21 Nov 2026
for paper v1.1, after the B1 shares had been computed separately.

Input: TK-53's token_weights.json (job 3689623), copied read-only to the Mac:
  ~/Projects/mismatch-lab-results/v2/results/tk53-token-weights-3689623/token_weights.json
Each probe in it holds two views of the same per-token sums (n, sum_l, sum_l2, ...), with
l = log p_trainer - log p_engine for every sampled response token:
  - "cells": prompt -> class -> stratum, covering every token; the class FIRST is the answer's first token;
  - "strings": "<0 first | 1 later>|<decoded string>" -> sums, a table that leaves out rare strings.
For each probe this prints, in both views, the total sum of l^2, the first token's sum of l^2 and its
share, and the first token's mean l^2 per token against the mean over all tokens.

Usage (standard library only, Python 3.9):
  python3 -I read_first_token_share.py [PATH]   # default PATH as above
  python3 -I read_first_token_share.py --self-test
"""
import hashlib
import json
import os
import sys

DEFAULT = os.path.expanduser(
    "~/Projects/mismatch-lab-results/v2/results/tk53-token-weights-3689623/token_weights.json")
PROBES = ["untrained_int8", "untrained_bf16", "A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"]


def views(probe, sums):
    """Return (cells, table): each a dict with total and first-token sums of n and l^2, and the table's
    per-string rows."""
    i_n, i_l, i_l2 = sums.index("n"), sums.index("sum_l"), sums.index("sum_l2")
    cells = {"n": 0, "l2": 0.0, "first_n": 0, "first_l": 0.0, "first_l2": 0.0}
    for classes in probe["cells"].values():
        for cls, strata in classes.items():
            for v in strata.values():
                cells["n"] += v[i_n]
                cells["l2"] += v[i_l2]
                if cls == "FIRST":
                    cells["first_n"] += v[i_n]
                    cells["first_l"] += v[i_l]
                    cells["first_l2"] += v[i_l2]
    table = {"n": 0, "l2": 0.0, "first_n": 0, "first_l": 0.0, "first_l2": 0.0, "rows": {}}
    for key, v in probe["strings"].items():
        table["n"] += v[i_n]
        table["l2"] += v[i_l2]
        table["rows"][key] = (v[i_n], v[i_l], v[i_l2])
        if key.startswith("0|"):
            table["first_n"] += v[i_n]
            table["first_l"] += v[i_l]
            table["first_l2"] += v[i_l2]
    return cells, table


def line(name, view):
    share = 100.0 * view["first_l2"] / view["l2"] if view["l2"] else float("nan")
    per_first = view["first_l2"] / view["first_n"] if view["first_n"] else float("nan")
    per_token = view["l2"] / view["n"] if view["n"] else float("nan")
    ratio = per_first / per_token if per_token else float("nan")
    return ("%-6s total sum l^2 %12.4f over %8d tokens | first token: sum l^2 %11.4f over %5d tokens, "
            "share %6.3f%% | mean l^2: first %9.5f, all %8.5f, ratio %8.2f" % (
                name, view["l2"], view["n"], view["first_l2"], view["first_n"], share, per_first,
                per_token, ratio))


def report(d, out):
    sums = d["definitions"]["sums"]
    out.append("min_string (strings with fewer tokens are left out of the table): %s"
               % d["definitions"].get("min_string"))
    res = {}
    for name in PROBES:
        p = d["probes"][name]
        cells, table = views(p, sums)
        res[name] = (cells, table)
        ok = "yes" if cells["n"] == p["tokens"] else "NO"
        out.append("== %s (tokens %d; cells cover every token: %s; first tokens in cells %d)"
                   % (name, p["tokens"], ok, cells["first_n"]))
        out.append("   " + line("cells", cells))
        out.append("   " + line("table", table))
    out.append("")
    ui, ub = res["untrained_int8"], res["untrained_bf16"]
    out.append("untrained, int8 over BF16, total sum l^2: cells %.1f / %.1f = %.2f; table %.1f / %.1f = %.2f"
               % (ui[0]["l2"], ub[0]["l2"], ui[0]["l2"] / ub[0]["l2"], ui[1]["l2"], ub[1]["l2"],
                  ui[1]["l2"] / ub[1]["l2"]))
    rows = ui[1]["rows"]
    top = sorted(rows.items(), key=lambda kv: -kv[1][2])[:8]
    out.append("untrained int8, largest strings by sum l^2 (share of the table's total; of all cells):")
    for key, (n, sl, sl2) in top:
        out.append("   %-14r n %6d  sum l^2 %8.1f  %5.1f%%  %5.1f%%" % (
            key, n, sl2, 100 * sl2 / ui[1]["l2"], 100 * sl2 / ui[0]["l2"]))
    b1 = res["B1"][1]["rows"]
    out.append("B1, first-token strings: " + "; ".join(
        "%r n %d mean l %.3f sum l^2 %.1f" % (k, b1[k][0], b1[k][1] / b1[k][0], b1[k][2])
        for k in ("0|We", "0|Let", "0|Okay") if k in b1))
    for name in ("A1", "B1", "C1"):
        c, t = res[name]
        out.append("%s first-token sum l^2: cells %.4f, table %.4f" % (name, c["first_l2"], t["first_l2"]))
    c, t = res["B1"]
    out.append("")
    out.append("roundings for the paper (B1): over all tokens, the first token holds {:,.0f} of {:,.0f} ({:.1f}%), "
               "and per token its mean l^2 is about {:.0f} times the mean over all tokens; in the table, "
               "{:,.0f} of {:,.0f} ({:.1f}%), about {:.0f} times".format(
                   c["first_l2"], c["l2"], 100 * c["first_l2"] / c["l2"],
                   (c["first_l2"] / c["first_n"]) / (c["l2"] / c["n"]),
                   t["first_l2"], t["l2"], 100 * t["first_l2"] / t["l2"],
                   (t["first_l2"] / t["first_n"]) / (t["l2"] / t["n"])))
    return res


def self_test():
    d = {"definitions": {"sums": ["n", "sum_l", "sum_l2"], "min_string": 2},
         "probes": {}}
    for name in PROBES:
        d["probes"][name] = {
            "tokens": 10,
            "cells": {"0": {"FIRST": {"4,0": [2, -2.0, 8.0]}, "OTHER": {"4,1": [8, 0.0, 2.0]}}},
            "strings": {"0|We": [2, -2.0, 8.0], "1|x": [6, 0.0, 1.5]},
        }
    out = []
    res = report(d, out)
    cells, table = res["B1"]
    assert cells["n"] == 10 and abs(cells["l2"] - 10.0) < 1e-12 and abs(cells["first_l2"] - 8.0) < 1e-12
    assert table["n"] == 8 and abs(table["l2"] - 9.5) < 1e-12
    # cells: first mean 4.0, all-token mean 1.0, ratio 4; table: 4.0 against 9.5 / 8
    assert "ratio     4.00" in line("cells", cells), line("cells", cells)
    print("self-test passed")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    raw = open(path, "rb").read()
    out = ["input: %s" % path, "sha256: %s" % hashlib.sha256(raw).hexdigest()]
    report(json.loads(raw), out)
    print("\n".join(out))


if __name__ == "__main__":
    main()
