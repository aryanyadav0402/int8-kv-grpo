#!/usr/bin/env python3
"""D23's tier-2 checks from saved data (post hoc, 27 Oct 2026). The rules were fixed at 11:04 GMT and amended at
11:10 GMT after a review, before any of these numbers was computed.

(a) Is B's larger alpha specific to the thinking direction? At layer 14, each model's shift delta_k against the
    untrained model on the 200 fixed texts: its norm N, its cosine with v, the parallel and orthogonal parts, full-sample
    and cross-fitted, with TK-49's bootstrap draws; random directions as a geometric reference; a decomposition against
    A's mean shift.
(d) Fixed-text evidence: each model's emulated-int8 perturbation of its own layer-14 states on the same texts,
    e_k = h_k(int8) - h_k(BF16), and its norm P.
(b) Entropy in training: verl's actor/entropy per run and arm, and against log10 F8 across the nine final models.
(c) The probe's k2 = mean l^2/2 on each model's own outputs, standardised to the untrained int8 probe's mix of
    rollout-probability bins and position buckets, with k1 = -mean l and the stored K3 as cross-checks.

Inputs are our local copies in ~/Projects/mismatch-lab-results, checked against their SHA-256 first.
Standard library only: a .pt file is read as a zip of float32 storages, with an unpickler that accepts only the three
globals these files use. Pairs of per-text vectors are reduced to Gram matrices, so the bootstrap needs no vectors.
Usage: python3 -I notes/readings_v2/tier2_saved_data_checks.py
"""
import array
import collections
import hashlib
import io
import json
import math
import operator
import os
import pickle
import random
import sys
import zipfile

ROOT = os.path.expanduser("~/Projects/mismatch-lab-results")
TK49 = ROOT + "/v1/results/tk49-think-direction-3678514"
TK51 = ROOT + "/v2/results/tk51-alpha-3688120"
TK53 = ROOT + "/v2/results/tk53-token-weights-3689623/token_weights.json"
METRICS = {
    "A1": "/v1/results/run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889/metrics-3675889.jsonl",
    "A2": "/v1/results/run-arm-S0C0-s1-b8192-cmp-rs2-3676626/metrics-3676626.jsonl",
    "A3": "/v1/results/run-arm-S0C0-s1-b8192-cmp-rs3-3677321/metrics-3677321.jsonl",
    "B1": "/v1/results/run-arm-S2C0-s1-b8192-cmp-rs1-3677310/metrics-3677310.jsonl",
    "B2": "/v1/results/run-arm-S2C0-s1-b8192-cmp-rs2-3677464/metrics-3677464.jsonl",
    "B3": "/v1/results/run-arm-S2C0-s1-b8192-cmp-rs3-3677475/metrics-3677475.jsonl",
    "C1": "/v2/results/run-arm-S2C1-s1-b8192-cmp-rs1-3688056/metrics-3688056.jsonl",
    "C2": "/v2/results/run-arm-S2C1-s1-b8192-cmp-rs2-3688074/metrics-3688074.jsonl",
    "C3": "/v2/results/run-arm-S2C1-s1-b8192-cmp-rs3-3688092/metrics-3688092.jsonl",
}
SHA = {
    TK49 + "/per_text.pt": "2008490c515fdc31592c1a3d4489c15b2fd1f7bbdcf471ca7c5fb10c0d96b135",
    TK51 + "/per_text.pt": "c462ab728e900c1e95cc3a26433297bdece7f7815c8e14362803d3229bb9cde1",
    TK53: "ebf5bc77a493b06ca052db2a921e0f0b4f4a32cee7f4fad068bfd48cd89dcd77",
    ROOT + METRICS["A1"]: "741811aa935d84ed51fd4e16332af27849798375a90210be8ad97392194f97b3",
    ROOT + METRICS["A2"]: "df35b033017d67aea727be44fe52fdfe071fb85c1c806f0291ab2080d8bb786f",
    ROOT + METRICS["A3"]: "c5a77101dfecc9fa8b6a34ad3cb813873e5f4d5f7065b6332911f461961fd7d7",
    ROOT + METRICS["B1"]: "0d73932f03087109bdfc026976048ba90321769a8d34a380be1dec3878ad2cc5",
    ROOT + METRICS["B2"]: "9f00aa84bbaf2140370eb267da897a42af5d102659622a76eb97298391428fc4",
    ROOT + METRICS["B3"]: "da526c3713bf497c2d71ce1360bcc7787090820e3856bc53f4c865fb7943702c",
    ROOT + METRICS["C1"]: "a88756ae382317dc07cf060917dc9684a197d1f76ae9636b9e11db0e90655304",
    ROOT + METRICS["C2"]: "64c93ce088d6c466a9daf403c08ba9b439497ed8678e1e62717c55813af36d44",
    ROOT + METRICS["C3"]: "28bc53a9d780e28a7eb257ce5f53e0fd82e36499077fb2509aa16bfd316e86b3",
}
A, B, C = ["A1", "A2", "A3"], ["B1", "B2", "B3"], ["C1", "C2", "C3"]
TRAINED = A + B + C
TEXT_SEED = 20261015  # TK-49's bootstrap draws of the texts
SEED = 20261027       # random directions and the prompt bootstrap
NRES = 1000
MUL = operator.mul


# ----------------------------------------------------------------------------------------------- reading the files
class View:
    __slots__ = ("data", "offset", "size", "stride")


def load_pt(path):
    """torch.save'd dict of float32 tensors -> the same structure with View objects, without torch."""
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith("/data.pkl")]
    assert len(pkl) == 1, pkl
    prefix = pkl[0][: -len("data.pkl")]
    assert z.read(prefix + "byteorder").decode().strip() == "little" and sys.byteorder == "little"
    cache = {}

    def storage(key):
        if key not in cache:
            a = array.array("f")
            a.frombytes(z.read(prefix + "data/" + key))
            cache[key] = a
        return cache[key]

    def rebuild(st, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
        v = View()
        v.data, v.offset, v.size, v.stride = st, offset, tuple(size), tuple(stride)
        return v

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return rebuild
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (module, name) == ("torch", "FloatStorage"):
                return "float32"
            raise pickle.UnpicklingError("refused global %s.%s" % (module, name))

        def persistent_load(self, pid):
            kind, stype, key, _location, _numel = pid
            assert kind == "storage" and stype == "float32", pid
            return storage(key)

    return Unpickler(io.BytesIO(z.read(pkl[0]))).load()


def rows(v):
    n, d = v.size
    s0, s1 = v.stride
    assert s1 == 1
    return [list(v.data[v.offset + i * s0: v.offset + i * s0 + d]) for i in range(n)]


def vector(v):
    (n,) = v.size
    return [v.data[v.offset + i * v.stride[0]] for i in range(n)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- small numerics
def dot(x, y):
    return sum(map(MUL, x, y))


def sub(x, y):
    return list(map(operator.sub, x, y))


def scale(x, c):
    return [c * a for a in x]


def gram(X, Y=None):
    """G[i][j] = <X_i, Y_j>; symmetric when Y is None."""
    n = len(X)
    if Y is None:
        G = [[0.0] * n for _ in range(n)]
        for i in range(n):
            xi = X[i]
            for j in range(i, n):
                G[i][j] = G[j][i] = dot(xi, X[j])
        return G
    return [[dot(x, y) for y in Y] for x in X]


def qform(G, m1, nz1, m2):
    """sum_i sum_j m1[i] m2[j] G[i][j], over the nonzero entries nz1 of m1."""
    return sum(m1[i] * dot(G[i], m2) for i in nz1)


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None and not math.isnan(x))
    if not xs:
        return float("nan")
    i = q * (len(xs) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def ci(xs):
    return pct(xs, 0.025), pct(xs, 0.975)


def betacf(a, b, x):
    """Continued fraction of the incomplete beta function (Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def t_cdf(t, df):
    x = df / (df + t * t)
    lbeta = math.lgamma(df / 2) + math.lgamma(0.5) - math.lgamma(df / 2 + 0.5)
    front = math.exp(math.log(x) * df / 2 + math.log(1 - x) * 0.5 - lbeta)
    if x < (df / 2 + 1) / (df / 2 + 0.5 + 2):
        ib = front * betacf(df / 2, 0.5, x) / (df / 2)
    else:
        ib = 1 - front * betacf(0.5, df / 2, 1 - x) / 0.5
    return 1 - 0.5 * ib if t > 0 else 0.5 * ib


def t_quantile(p, df):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mean(xs):
    return sum(xs) / len(xs)


def var(xs):
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def contrast(x, y):
    """mean(x) - mean(y) with the pooled 4-df 95% interval and a Welch interval."""
    d = mean(x) - mean(y)
    sp = math.sqrt(((len(x) - 1) * var(x) + (len(y) - 1) * var(y)) / (len(x) + len(y) - 2))
    se = sp * math.sqrt(1 / len(x) + 1 / len(y))
    tp = t_quantile(0.975, len(x) + len(y) - 2)
    vx, vy = var(x) / len(x), var(y) / len(y)
    sw = math.sqrt(vx + vy)
    dfw = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    tw = t_quantile(0.975, dfw)
    return d, (d - tp * se, d + tp * se), (d - tw * sw, d + tw * sw), dfw


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def fmt(x, nd=4):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else ("%+." + str(nd) + "f") % x


# ----------------------------------------------------------------------------------------------- part 0: identity
def check_hashes():
    print("=== part 0: identity")
    for path, want in SHA.items():
        got = sha256(path)
        assert got == want, (path, got)
        print("   sha256 ok  %s  %s..." % (path.replace(ROOT, "~results"), got[:12]))


def tk49_draws(n):
    rng = random.Random(TEXT_SEED)
    even, odd = list(range(0, n, 2)), list(range(1, n, 2))
    return [([even[rng.randrange(len(even))] for _ in even], [odd[rng.randrange(len(odd))] for _ in odd])
            for _ in range(NRES)]


def multiplicities(n, idx):
    m = [0] * n
    for i in idx:
        m[i] += 1
    return m


def main():
    check_hashes()
    p49, p51 = load_pt(TK49 + "/per_text.pt"), load_pt(TK51 + "/per_text.pt")
    a49 = json.load(open(TK49 + "/alpha.json"))["models"]
    a51 = json.load(open(TK51 + "/alpha.json"))["models"]
    for p in (p49, p51):
        assert p["hidden_state_index"] == 14
    assert p49["indices"] == p51["indices"], "the two jobs used different texts"
    counts = vector(p49["token_counts"])
    assert counts == vector(p51["token_counts"])
    n = len(counts)
    assert n == 200
    print("   texts: %d, response tokens %d; same indices and counts in both jobs" % (n, sum(counts)))
    m49, m51 = p49["models"], p51["models"]
    print("   models: TK-49 %s; TK-51 %s" % (sorted(m49), sorted(m51)))
    u49_no, u49_th, u49_q = rows(m49["untrained"]["no_think_bf16_hidden_sum"]), rows(m49["untrained"]["think_bf16_hidden_sum"]), rows(m49["untrained"]["no_think_int8_hidden_sum"])
    u51_no, u51_th = rows(m51["untrained"]["no_think_bf16_hidden_sum"]), rows(m51["untrained"]["think_bf16_hidden_sum"])
    dim = len(u49_no[0])
    assert dim == 2048
    worst = 0.0
    for X, Y in ((u49_no, u51_no), (u49_th, u51_th)):
        px, py = [sum(col) for col in zip(*X)], [sum(col) for col in zip(*Y)]
        worst = max(worst, math.sqrt(dot(sub(px, py), sub(px, py))) / math.sqrt(dot(px, px)))
    assert worst <= 1e-5, worst
    print("   the two jobs' untrained pooled sums agree: largest relative difference %.2e (limit 1e-5)" % worst)

    # per-text vectors: w (think - no-think, untrained), d_k (model - untrained), e_k (int8 - BF16, same model)
    W = [sub(t, s) for t, s in zip(u49_th, u49_no)]
    D, E = {}, {}
    for k in TRAINED:
        src, base = (m49, u49_no) if k in A + B else (m51, u51_no)
        s = rows(src[k]["no_think_bf16_hidden_sum"])
        q = rows(src[k]["no_think_int8_hidden_sum"])
        D[k] = [sub(x, y) for x, y in zip(s, base)]
        E[k] = [sub(x, y) for x, y in zip(q, s)]
    E["untrained"] = [sub(x, y) for x, y in zip(u49_q, u49_no)]
    H = {k: [sum(col) for col in zip(*rows((m49 if k in A + B else m51)[k]["no_think_bf16_hidden_sum"]))] for k in TRAINED}
    H["untrained"] = [sum(col) for col in zip(*u49_no)]
    del p49, p51, m49, m51

    print("   Gram matrices (pure Python; a few minutes)...", flush=True)
    G = {"ww": gram(W)}
    for k in TRAINED:
        G["dd", k], G["dw", k] = gram(D[k]), gram(D[k], W)
    for k in TRAINED + ["untrained"]:
        G["ee", k], G["ew", k] = gram(E[k]), gram(E[k], W)

    even = [1 if i % 2 == 0 else 0 for i in range(n)]
    odd = [1 - x for x in even]
    full = [1] * n

    def stats(mE, mO):
        m = [a + b for a, b in zip(mE, mO)]
        nzE, nzO, nz = ([i for i, x in enumerate(v) if x] for v in (mE, mO, m))
        cE, cO, cA = dot(mE, counts), dot(mO, counts), dot(m, counts)
        out = {}
        vv = qform(G["ww"], m, nz, m) / cA ** 2
        vE, vO = qform(G["ww"], mE, nzE, mE) / cE ** 2, qform(G["ww"], mO, nzO, mO) / cO ** 2
        v2cf = qform(G["ww"], mE, nzE, mO) / (cE * cO)
        out["V"], out["Vcf2"] = math.sqrt(vv), v2cf
        for k in TRAINED:
            dd = qform(G["dd", k], m, nz, m) / cA ** 2
            dw = qform(G["dw", k], m, nz, m) / cA ** 2
            N = math.sqrt(dd)
            par = dw / math.sqrt(vv)
            n2cf = qform(G["dd", k], mE, nzE, mO) / (cE * cO)
            xEO = qform(G["dw", k], mE, nzE, mO) / (cE * cO)  # <delta^E, v^O>
            xOE = qform(G["dw", k], mO, nzO, mE) / (cE * cO)  # <delta^O, v^E>
            xcf = (xEO + xOE) / 2
            ok = n2cf > 0 and v2cf > 0
            parcf = xcf / math.sqrt(v2cf) if v2cf > 0 else None
            out[k] = dict(
                N=N, cos=dw / (N * math.sqrt(vv)), alpha_full=dw / vv, par=par,
                orth=math.sqrt(max(0.0, dd - par * par)),
                alpha_cf=(xOE / vE + xEO / vO) / 2,
                Ncf=math.sqrt(n2cf) if n2cf > 0 else None, N2cf=n2cf,
                coscf=xcf / math.sqrt(n2cf * v2cf) if ok else None,
                parcf=parcf,
                orthcf=math.sqrt(n2cf - parcf * parcf) if (parcf is not None and n2cf - parcf * parcf > 0) else None)
        for k in TRAINED + ["untrained"]:
            ee = qform(G["ee", k], m, nz, m) / cA ** 2
            ew = qform(G["ew", k], m, nz, m) / cA ** 2
            p2cf = qform(G["ee", k], mE, nzE, mO) / (cE * cO)
            eEO = qform(G["ew", k], mE, nzE, mO) / (cE * cO)
            eOE = qform(G["ew", k], mO, nzO, mE) / (cE * cO)
            out.setdefault(k, {}).update(
                P=math.sqrt(ee), Pcf=math.sqrt(p2cf) if p2cf > 0 else None, P2cf=p2cf,
                cos_e=ew / (math.sqrt(ee) * math.sqrt(vv)), alpha_e_cf=(eOE / vE + eEO / vO) / 2)
        return out

    point = stats(even, odd)
    draws = tk49_draws(n)
    boot = []
    for e_idx, o_idx in draws:
        boot.append(stats(multiplicities(n, e_idx), multiplicities(n, o_idx)))

    # identity: cross-fitted alpha and its interval, and the int8 push's alpha, against the jobs' alpha.json
    worst_a = worst_ci = worst_e = 0.0
    for k in TRAINED:
        ref = (a49 if k in A + B else a51)
        worst_a = max(worst_a, abs(point[k]["alpha_cf"] - ref[k]["alpha"]))
        lo, hi = ci([b[k]["alpha_cf"] for b in boot])
        worst_ci = max(worst_ci, abs(lo - ref[k]["ci95"][0]), abs(hi - ref[k]["ci95"][1]))
        worst_e = max(worst_e, abs(point[k]["alpha_e_cf"] - ref[k + "_int8_paired"]["alpha"]))
    worst_e = max(worst_e, abs(point["untrained"]["alpha_e_cf"] - a49["untrained_int8_paired"]["alpha"]))
    assert worst_a <= 1e-5 and worst_ci <= 1e-5 and worst_e <= 1e-5, (worst_a, worst_ci, worst_e)
    print("   alpha recomputed from per_text.pt equals alpha.json for all nine models: largest difference %.1e;"
          " its bootstrap interval %.1e (so the draws are TK-49's); the int8 push's alpha %.1e (limit 1e-5)"
          % (worst_a, worst_ci, worst_e))

    def interval(key, k):
        return ci([b[k][key] for b in boot])

    # ------------------------------------------------------------------------------------------- part (a)
    print("\n=== part (a): the thinking direction, layer 14 (post hoc; S1, S2 fixed before these numbers)")
    print("   ||v|| = %.4f on all 200 texts; cross-fitted <v^E, v^O> = %.4f" % (point["V"], point["Vcf2"]))
    print("   %-4s %8s %8s | %7s %7s | %8s %8s | %8s %8s | %8s %8s" % (
        "", "alpha", "alphaAll", "N", "Ncf", "cos", "coscf", "par", "parcf", "orth", "orthcf"))
    for k in TRAINED:
        r = point[k]
        print("   %-4s %8.4f %8.4f | %7.4f %7s | %8.4f %8s | %8.4f %8s | %8.4f %8s" % (
            k, r["alpha_cf"], r["alpha_full"], r["N"], "%.4f" % r["Ncf"] if r["Ncf"] else "undef",
            r["cos"], "%.4f" % r["coscf"] if r["coscf"] is not None else "undef", r["par"],
            "%.4f" % r["parcf"] if r["parcf"] is not None else "undef", r["orth"],
            "%.4f" % r["orthcf"] if r["orthcf"] is not None else "undef"))
    print("   95% intervals (TK-49's 1,000 draws of the texts; conditional on the trained models):")
    for k in TRAINED:
        print("   %-4s N %.4f to %.4f; cos %.4f to %.4f; Ncf %.4f to %.4f; coscf %.4f to %.4f; orth %.4f to %.4f" % (
            (k,) + interval("N", k) + interval("cos", k) + interval("Ncf", k) + interval("coscf", k) + interval("orth", k)))

    def ordering(key, src=point):
        b = [src[k][key] for k in B]
        a = [src[k][key] for k in A]
        if any(x is None for x in a + b):
            return None
        return min(b) > max(a)

    s1 = (ordering("cos"), ordering("coscf"))
    s2 = (ordering("N"), ordering("Ncf"))
    print("   S1 (all three B have a larger cos than all three A): full %s, cross-fitted %s -> %s" % (
        s1[0], s1[1], "made" if all(s1) else ("not resolved (the versions disagree)" if s1[0] != s1[1] else "not made")))
    print("   S2 (all three B have a larger N than all three A):   full %s, cross-fitted %s -> %s" % (
        s2[0], s2[1], "made" if all(s2) else ("not resolved (the versions disagree)" if s2[0] != s2[1] else "not made")))
    for key in ("N", "Ncf", "cos", "coscf", "par", "orth"):
        diff = mean([point[k][key] for k in B]) - mean([point[k][key] for k in A])
        sep = min(point[k][key] for k in B) - max(point[k][key] for k in A)
        bd = [mean([b[k][key] for k in B]) - mean([b[k][key] for k in A]) for b in boot
              if all(b[k][key] is not None for k in A + B)]
        bs = [min(b[k][key] for k in B) - max(b[k][key] for k in A) for b in boot
              if all(b[k][key] is not None for k in A + B)]
        print("   %-5s B - A of arm means %+.4f (%+.4f to %+.4f); smallest B minus largest A %+.4f (%+.4f to %+.4f); %d draws" % (
            (key, diff) + ci(bd) + (sep,) + ci(bs) + (len(bd),)))
    for arm, ks in (("A", A), ("B", B), ("C", C)):
        print("   arm %s means: N %.4f, cos %.4f, par %.4f, orth %.4f, alpha %.4f" % (
            arm, mean([point[k]["N"] for k in ks]), mean([point[k]["cos"] for k in ks]),
            mean([point[k]["par"] for k in ks]), mean([point[k]["orth"] for k in ks]),
            mean([point[k]["alpha_cf"] for k in ks])))
    ratio_alpha = mean([point[k]["alpha_full"] for k in B]) / mean([point[k]["alpha_full"] for k in A])
    ratio_N = mean([point[k]["N"] for k in B]) / mean([point[k]["N"] for k in A])
    ratio_cos = mean([point[k]["cos"] for k in B]) / mean([point[k]["cos"] for k in A])
    print("   ratios of arm means, B over A: alpha (all texts) %.3f; N %.3f; cos %.3f (alpha = N cos / ||v||, per model)" % (
        ratio_alpha, ratio_N, ratio_cos))

    # random directions: a geometric reference only
    rng = random.Random(SEED)
    full_vec = {}
    tot = sum(counts)
    full_vec["v"] = scale([sum(col) for col in zip(*W)], 1 / tot)
    for k in TRAINED:
        full_vec[k] = scale([sum(col) for col in zip(*D[k])], 1 / tot)
    vnorm = math.sqrt(dot(full_vec["v"], full_vec["v"]))
    dirs = []
    for _ in range(1000):
        u = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        un = math.sqrt(dot(u, u))
        dirs.append([x / un for x in u])
    print("   random directions (1,000, uniform on the sphere, scaled to ||v||; a geometric reference only):")
    for k in TRAINED:
        al = [abs(dot(full_vec[k], u)) / vnorm for u in dirs]
        print("   %-4s alpha along v %.4f; |alpha| along random directions: mean %.4f, 99th percentile %.4f" % (
            k, point[k]["alpha_full"], mean(al), pct(al, 0.99)))

    # decomposition against A's mean shift (description; leave-one-run-out for A's own models)
    print("   decomposition against A's mean shift (description):")
    for k in TRAINED:
        refs = [j for j in A if j != k]
        dbar = [sum(xs) / len(refs) for xs in zip(*[full_vec[j] for j in refs])]
        nb2 = dot(dbar, dbar)
        beta = dot(full_vec[k], dbar) / nb2
        a_bar = dot(dbar, full_vec["v"]) / vnorm ** 2
        part = beta * a_bar
        rem = sub(full_vec[k], scale(dbar, beta))
        rn = math.sqrt(dot(rem, rem))
        print("   %-4s against %s: cos(delta, A mean) %.4f; beta %.3f; alpha %.4f = %.4f (beta x A mean's %.4f) + %.4f (remainder);"
              " remainder's norm %.4f, its cos with v %+.4f" % (
                  k, "+".join(refs), dot(full_vec[k], dbar) / (math.sqrt(dot(full_vec[k], full_vec[k])) * math.sqrt(nb2)),
                  beta, point[k]["alpha_full"], part, a_bar, point[k]["alpha_full"] - part, rn,
                  dot(rem, full_vec["v"]) / (rn * vnorm)))

    # ------------------------------------------------------------------------------------------- part (d)
    print("\n=== part (d): each model's emulated-int8 perturbation on the same 200 texts, layer 14 (post hoc; S3 fixed before)")
    print("   seen before (TK-49 and TK-51 readings): the alpha of each model's int8 push (alpha_e below); not seen: P")
    hn = {k: math.sqrt(dot(H[k], H[k])) / tot for k in H}
    eq = {}
    for k in TRAINED + ["untrained"]:
        mvec = [sum(col) / n for col in zip(*[scale(e, 1 / c) for e, c in zip(E[k], counts)])]
        eq[k] = math.sqrt(dot(mvec, mvec))
    pu, pucf, equ = point["untrained"]["P"], point["untrained"]["Pcf"], eq["untrained"]
    for k in ["untrained"] + TRAINED:
        r = point[k]
        lo, hi = interval("P", k)
        print("   %-9s P %.5f (%.5f to %.5f), x%.3f of untrained; Pcf %s, x%s; equal-text P %.5f, x%.3f; P / ||h|| %.2e;"
              " alpha_e %+.4f; cos(e, v) %+.4f" % (
                  k, r["P"], lo, hi, r["P"] / pu, "%.5f" % r["Pcf"] if r["Pcf"] else "undef",
                  "%.3f" % (r["Pcf"] / pucf) if (r["Pcf"] and pucf) else "undef", eq[k], eq[k] / equ,
                  r["P"] / hn[k], r["alpha_e_cf"], r["cos_e"]))
    s3 = (ordering("P"), ordering("Pcf"))
    print("   S3 (all three B have a larger P than all three A): full %s, cross-fitted %s -> %s" % (
        s3[0], s3[1], "made" if all(s3) else ("not resolved (the versions disagree)" if s3[0] != s3[1] else "not made")))
    for key in ("P", "Pcf"):
        bd = [mean([b[k][key] for k in B]) - mean([b[k][key] for k in A]) for b in boot
              if all(b[k][key] is not None for k in A + B)]
        bs = [min(b[k][key] for k in B) - max(b[k][key] for k in A) for b in boot
              if all(b[k][key] is not None for k in A + B)]
        diff = mean([point[k][key] for k in B]) - mean([point[k][key] for k in A])
        sep = min(point[k][key] for k in B) - max(point[k][key] for k in A)
        print("   %-4s B - A of arm means %+.5f (%+.5f to %+.5f); smallest B minus largest A %+.5f (%+.5f to %+.5f)" % (
            (key, diff) + ci(bd) + (sep,) + ci(bs)))
    for arm, ks in (("A", A), ("B", B), ("C", C)):
        print("   arm %s: P x%.3f to x%.3f of untrained" % (arm, min(point[k]["P"] for k in ks) / pu, max(point[k]["P"] for k in ks) / pu))

    # ------------------------------------------------------------------------------------------- part (b)
    print("\n=== part (b): entropy in training (verl's actor/entropy; a description)")
    ent, k3first = {}, {}
    for k in TRAINED:
        by_step = {}
        for line in open(ROOT + METRICS[k]):
            r = json.loads(line)
            if "actor/entropy" in r["data"]:
                assert r["step"] not in by_step, (k, r["step"])
                by_step[r["step"]] = (r["data"]["actor/entropy"], r["data"].get("rollout_corr/k3_kl"))
        assert sorted(by_step) == list(range(1, 45)), (k, sorted(by_step)[:3], len(by_step))
        ent[k] = [by_step[s][0] for s in range(1, 45)]
        k3first[k] = by_step[1][1]
    print("   identity: K3 at step 1 per run: " + ", ".join("%s %.2e" % (k, k3first[k]) for k in TRAINED))
    quarters = [(1, 11), (12, 22), (23, 33), (34, 44)]
    for k in TRAINED:
        print("   %s  steps 1-11 %.4f | 12-22 %.4f | 23-33 %.4f | 34-44 %.4f" % (
            (k,) + tuple(mean(ent[k][a - 1:b]) for a, b in quarters)))
    late = {k: mean(ent[k][33:44]) for k in TRAINED}
    early = {k: mean(ent[k][0:11]) for k in TRAINED}
    for name, x, y in (("B - A", B, A), ("C - A", C, A), ("C - B", C, B)):
        d, pooled, welch, dfw = contrast([late[k] for k in x], [late[k] for k in y])
        print("   %s, steps 34-44: %+.4f; pooled 4-df 95%% %+.4f to %+.4f; Welch (df %.1f) %+.4f to %+.4f" % (
            (name, d) + pooled + (dfw,) + welch))
    for name, x, y in (("B - A", B, A), ("C - A", C, A), ("C - B", C, B)):
        d, pooled, welch, dfw = contrast([early[k] for k in x], [early[k] for k in y])
        print("   %s, steps 1-11:  %+.4f; pooled 4-df 95%% %+.4f to %+.4f; Welch (df %.1f) %+.4f to %+.4f" % (
            (name, d) + pooled + (dfw,) + welch))
    probes = json.load(open(TK53))["probes"]
    f8 = {k: probes[k]["k3"] for k in TRAINED}
    lf8 = {k: math.log10(f8[k]) for k in TRAINED}
    rho = spearman([late[k] for k in TRAINED], [lf8[k] for k in TRAINED])
    loo = [spearman([late[k] for k in TRAINED if k != j], [lf8[k] for k in TRAINED if k != j]) for j in TRAINED]
    print("   Spearman, nine final models, entropy (steps 34-44) vs log10 F8: %+.3f; leaving one run out: %+.3f to %+.3f" % (
        rho, min(loo), max(loo)))
    for arm, ks in (("A", A), ("B", B), ("C", C)):
        print("   arm %s, by entropy (low to high): %s; by F8: %s" % (
            arm, " < ".join(sorted(ks, key=lambda k: late[k])), " < ".join(sorted(ks, key=lambda k: f8[k]))))

    # ------------------------------------------------------------------------------------------- part (c)
    print("\n=== part (c): the probe's k2 on each model's own outputs, standardised (post hoc; statement fixed before)")
    names = ["untrained_int8", "untrained_bf16"] + TRAINED
    prompts = sorted(probes["untrained_int8"]["cells"])
    for p in names:
        assert sorted(probes[p]["cells"]) == prompts, p
    strata = ["%d,%d" % (b, q) for b in range(5) for q in range(4)]
    agg = {}
    for p in names:
        Nm = {s: [0] * len(prompts) for s in strata}
        Lm = {s: [0.0] * len(prompts) for s in strata}
        L2 = {s: [0.0] * len(prompts) for s in strata}
        lo_t = hi_t = 0
        for i, pid in enumerate(prompts):
            for cls, by in probes[p]["cells"][pid].items():
                for st, c in by.items():
                    assert st in Nm, st
                    Nm[st][i] += c[0]
                    Lm[st][i] += c[1]
                    L2[st][i] += c[2]
                    lo_t += c[3]
                    hi_t += c[4]
        agg[p] = (Nm, Lm, L2, lo_t, hi_t)
    tot_n = {p: sum(sum(agg[p][0][s]) for s in strata) for p in names}
    for p in names:
        assert tot_n[p] == probes[p]["finite"], (p, tot_n[p], probes[p]["finite"])
    support = [s for s in strata if all(sum(agg[p][0][s]) >= 50 for p in names)]
    ref = "untrained_int8"
    ref_n = {s: sum(agg[ref][0][s]) for s in strata}
    excluded = sum(ref_n[s] for s in strata if s not in support) / tot_n[ref]
    print("   strata: %d of %d in the common support (>= 50 tokens in every probe); reference mass excluded %.4f%%" % (
        len(support), len(strata), 100 * excluded))
    for s in strata:
        if s not in support:
            print("     excluded stratum %s: tokens per probe %s" % (s, [sum(agg[p][0][s]) for p in names]))
    pi = {s: ref_n[s] / sum(ref_n[t] for t in support) for s in support}
    print("   tokens per probe: " + ", ".join("%s %d" % (p, tot_n[p]) for p in names))

    def measures(p, m=None):
        Nm, Lm, L2 = agg[p][0], agg[p][1], agg[p][2]
        if m is None:
            ns = {s: sum(Nm[s]) for s in strata}
            ls = {s: sum(Lm[s]) for s in strata}
            l2 = {s: sum(L2[s]) for s in strata}
        else:
            ns = {s: dot(m, Nm[s]) for s in strata}
            ls = {s: dot(m, Lm[s]) for s in strata}
            l2 = {s: dot(m, L2[s]) for s in strata}
        if any(ns[s] == 0 for s in support):
            return None
        tn = sum(ns.values())
        return dict(k2=sum(l2.values()) / (2 * tn), k1=-sum(ls.values()) / tn,
                    k2s=sum(pi[s] * l2[s] / (2 * ns[s]) for s in support),
                    k1s=sum(pi[s] * -ls[s] / ns[s] for s in support))

    pt = {p: measures(p) for p in names}
    # equal-prompt version: each token weighted by 1 / (its prompt's token count in that probe)
    eqp = {}
    for p in names:
        Nm, L2 = agg[p][0], agg[p][2]
        npr = [sum(Nm[s][i] for s in strata) for i in range(len(prompts))]
        val = 0.0
        for s in support:
            num = sum(L2[s][i] / (2 * npr[i]) for i in range(len(prompts)) if npr[i])
            den = sum(Nm[s][i] / npr[i] for i in range(len(prompts)) if npr[i])
            val += pi[s] * num / den
        eqp[p] = val
    rng = random.Random(SEED)
    bpt = []
    undefined = collections.Counter()
    for _ in range(NRES):
        m = [0] * len(prompts)
        for _ in prompts:
            m[rng.randrange(len(prompts))] += 1
        row = {}
        for p in names:
            r = measures(p, m)
            if r is None:
                undefined[p] += 1
            row[p] = r
        bpt.append(row)
    print("   bootstrap draws undefined for a probe (an empty support stratum): %s" % (dict(undefined) or "none"))
    u = pt[ref]
    print("   %-15s %9s %9s %9s %9s %9s | %7s %7s %7s %7s | %8s | %7s %7s" % (
        "probe", "K3", "k2", "k2*", "k1", "k1*", "R(K3)", "R(k2)", "R*(k2)", "R*(k1)", "R*eqprm", "r<1/2", "r>2"))
    for p in names:
        r = pt[p]
        print("   %-15s %9.3e %9.3e %9.3e %9.3e %9.3e | %7.3f %7.3f %7.3f %7.3f | %8.3f | %6.3f%% %6.4f%%" % (
            p, probes[p]["k3"], r["k2"], r["k2s"], r["k1"], r["k1s"], probes[p]["k3"] / probes[ref]["k3"],
            r["k2"] / u["k2"], r["k2s"] / u["k2s"], r["k1s"] / u["k1s"], eqp[p] / eqp[ref],
            100 * agg[p][3] / tot_n[p], 100 * agg[p][4] / tot_n[p]))
    print("   95% intervals of R*(k2) (1,000 draws of the 256 prompts, the same draw for every probe; pi held fixed):")
    for p in names[1:]:
        vals = [b[p]["k2s"] / b[ref]["k2s"] for b in bpt if b[p] and b[ref]]
        print("   %-15s R*(k2) %.3f (%.3f to %.3f)" % ((p, pt[p]["k2s"] / u["k2s"]) + ci(vals)))
    s4 = min(pt[k]["k2s"] for k in B) > max([pt[k]["k2s"] for k in A] + [u["k2s"]])
    print("   statement (all three B have a larger k2* than all three A and the untrained model) -> %s" % (
        "made: on their own outputs, B's excess remains at matched token probability and position" if s4 else
        "not made (inconclusive)"))
    sep = [min(b[k]["k2s"] for k in B) - max(b[k]["k2s"] for k in A) for b in bpt if all(b[k] for k in A + B)]
    print("   smallest B minus largest A in k2*: %.3e (%.3e to %.3e)" % (
        (min(pt[k]["k2s"] for k in B) - max(pt[k]["k2s"] for k in A),) + ci(sep)))
    for k in B:
        R, Rs = pt[k]["k2"] / u["k2"], pt[k]["k2s"] / u["k2s"]
        print("   %s attenuation ratio (R* - 1)/(R - 1), k2: %s" % (k, "%.3f" % ((Rs - 1) / (R - 1)) if R - 1 > 0.5 else "not reported (R - 1 <= 0.5)"))
    for label, key in (("K3 (stored)", None), ("k2", "k2"), ("k2*", "k2s"), ("k1", "k1"), ("k1*", "k1s")):
        val = {k: (probes[k]["k3"] if key is None else pt[k][key]) for k in TRAINED}
        print("   ranking by %-11s (low to high): %s" % (label, " < ".join(sorted(TRAINED, key=lambda k: val[k]))))
    print("   share of tokens in each rollout-probability bin [0,.05) [.05,.2) [.2,.5) [.5,.8) [.8,1]:")
    for p in names:
        sh = [sum(sum(agg[p][0]["%d,%d" % (b, q)]) for q in range(4)) / tot_n[p] for b in range(5)]
        print("   %-15s %s" % (p, " ".join("%6.2f%%" % (100 * x) for x in sh)))
    print("   per stratum, each arm's mean l^2/2 (its three models pooled) over the untrained int8 probe's (bins x buckets):")
    for arm, ks in (("A", A), ("B", B), ("C", C)):
        for b in range(5):
            cells = []
            for q in range(4):
                s = "%d,%d" % (b, q)
                num = sum(sum(agg[k][2][s]) for k in ks) / 2
                den = sum(sum(agg[k][0][s]) for k in ks)
                rn, rd = sum(agg[ref][2][s]) / 2, sum(agg[ref][0][s])
                cells.append("%6.2f" % ((num / den) / (rn / rd)) if den and rd else "   n/a")
            print("   arm %s, bin %d: %s" % (arm, b, " ".join(cells)))

    # ------------------------------------------------------------------------------------------- the paper's roundings
    # Added at 11:24 GMT, after the reading, for the paper's number check; the lines above are unchanged.
    print("\n=== numbers as rounded in the paper")

    def rng_(vals, f):
        return (f % min(vals)) + " to " + (f % max(vals))

    def r3(x):
        return "%.1f" % x if x >= 10 else "%.2f" % x

    print("   N: B %s; A %s; C %s" % (rng_([point[k]["N"] for k in B], "%.2f"), rng_([point[k]["N"] for k in A], "%.2f"),
                                     rng_([point[k]["N"] for k in C], "%.2f")))
    print("   cos: B %s; A %s; C %s" % (rng_([point[k]["cos"] for k in B], "%.3f"), rng_([point[k]["cos"] for k in A], "%.3f"),
                                       rng_([point[k]["cos"] for k in C], "%.3f")))
    print("   orth: B %s; A %s" % (rng_([point[k]["orth"] for k in B], "%.2f"), rng_([point[k]["orth"] for k in A], "%.2f")))
    print("   arm means B over A: alpha %.2f, N %.2f (%.1f times), cos %.2f" % (ratio_alpha, ratio_N, ratio_N, ratio_cos))
    lo, hi = ci([min(b[k]["cos"] for k in B) - max(b[k]["cos"] for k in A) for b in boot])
    print("   cos, smallest B minus largest A: %.3f (%.3f to %.3f)" % (
        min(point[k]["cos"] for k in B) - max(point[k]["cos"] for k in A), lo, hi))
    rand_means = []
    for k in B:
        rand_means.append(mean([abs(dot(full_vec[k], u)) / vnorm for u in dirs]))
    print("   random directions, mean |alpha| for B: %s" % rng_(rand_means, "%.3f"))
    print("   P over untrained: B %s; A %s; C %s" % (
        rng_([point[k]["P"] / pu for k in B], "%.2f"), rng_([point[k]["P"] / pu for k in A], "%.2f"),
        rng_([point[k]["P"] / pu for k in C], "%.2f")))
    bd = [mean([b[k]["P"] for k in B]) - mean([b[k]["P"] for k in A]) for b in boot]
    print("   P, B - A of arm means: %.3f (%.3f to %.3f)" % (
        (mean([point[k]["P"] for k in B]) - mean([point[k]["P"] for k in A]),) + ci(bd)))
    print("   entropy, steps 1-11, all nine: %s; steps 34-44: B %s; A %s; C %s" % (
        rng_([early[k] for k in TRAINED], "%.3f"), rng_([late[k] for k in B], "%.3f"),
        rng_([late[k] for k in A], "%.3f"), rng_([late[k] for k in C], "%.3f")))
    d, pooled, welch, dfw = contrast([late[k] for k in B], [late[k] for k in A])
    print("   entropy, steps 34-44, B - A: %.3f (%.3f to %.3f)" % ((d,) + pooled))
    print("   Spearman, entropy vs log10 F8: %.2f" % rho)
    top = {p: sum(sum(agg[p][0]["4,%d" % q]) for q in range(4)) / tot_n[p] for p in names}
    print("   top probability bin: B %s%%; A %s%%; untrained int8 %.1f%%" % (
        rng_([100 * top[k] for k in B], "%.1f"), rng_([100 * top[k] for k in A], "%.1f"), 100 * top[ref]))
    for k in B:
        vals = [b[k]["k2s"] / b[ref]["k2s"] for b in bpt if b[k] and b[ref]]
        lo, hi = ci(vals)
        R, Rs = pt[k]["k2"] / u["k2"], pt[k]["k2s"] / u["k2s"]
        print("   %s: weighted k2 ratio %s (%s to %s); unweighted %.1f; K3 ratio %.2f" % (
            k, r3(Rs), r3(lo), r3(hi), R, probes[k]["k3"] / probes[ref]["k3"]))
    print("   weighted k2 ratio: A %s; C %s" % (
        rng_([pt[k]["k2s"] / u["k2s"] for k in A], "%.2f"), rng_([pt[k]["k2s"] / u["k2s"] for k in C], "%.2f")))
    print("   P in the state's units: B %s; A %s; untrained %.3f" % (
        rng_([point[k]["P"] for k in B], "%.3f"), rng_([point[k]["P"] for k in A], "%.3f"), pu))
    print("   entropy, steps 34-44, B - A, Welch interval: %.3f to %.3f" % welch)
    # Added after a review (27 Oct): run-level contrasts of the shift, the int8 push along v, the decomposition.
    for key, label in (("N", "N"), ("cos", "cos"), ("alpha_cf", "alpha")):
        d, pooled, welch_, dfw_ = contrast([point[k][key] for k in B], [point[k][key] for k in A])
        print("   run-level B - A, %s: %+.3f (%+.3f to %+.3f); Welch %+.3f to %+.3f" % ((label, d) + pooled + welch_))
    print("   int8 push along v (alpha of e_k, cross-fitted): B %s; A %+.3f to %+.3f; C %+.3f to %+.3f; untrained %+.3f" % (
        ", ".join("%+.3f" % point[k]["alpha_e_cf"] for k in B), min(point[k]["alpha_e_cf"] for k in A),
        max(point[k]["alpha_e_cf"] for k in A), min(point[k]["alpha_e_cf"] for k in C), max(point[k]["alpha_e_cf"] for k in C),
        point["untrained"]["alpha_e_cf"]))
    dec = {}
    for k in TRAINED:
        refs = [j for j in A if j != k]
        dbar = [sum(xs) / len(refs) for xs in zip(*[full_vec[j] for j in refs])]
        nb2 = dot(dbar, dbar)
        beta = dot(full_vec[k], dbar) / nb2
        rem = sub(full_vec[k], scale(dbar, beta))
        dec[k] = (beta, dot(full_vec[k], dbar) / (math.sqrt(dot(full_vec[k], full_vec[k])) * math.sqrt(nb2)),
                  dot(rem, full_vec["v"]) / (math.sqrt(dot(rem, rem)) * vnorm))
    print("   decomposition: B beta %.2f to %.2f, cos with A's mean shift %.2f to %.2f, remainder's cos with v %+.2f to %+.2f;"
          " A's own (leave one out) remainder cos %+.2f to %+.2f" % (
              min(dec[k][0] for k in B), max(dec[k][0] for k in B), min(dec[k][1] for k in B), max(dec[k][1] for k in B),
              min(dec[k][2] for k in B), max(dec[k][2] for k in B), min(dec[k][2] for k in A), max(dec[k][2] for k in A)))
    d, pooled, welch_, dfw_ = contrast([point[k]["P"] for k in B], [point[k]["P"] for k in A])
    print("   run-level B - A, ||e|| in the state's units: %+.3f (%+.3f to %+.3f); Welch %+.3f to %+.3f" % ((d,) + pooled + welch_))
    print("   table rows: model, alpha, N, cos, P over untrained, entropy 34-44, F8 over untrained, weighted k2 over untrained")
    for k in TRAINED:
        print("   row %s & %.3f & %.2f & %.3f & %.3f & %.3f & %.2f & %s" % (
            k, point[k]["alpha_cf"], point[k]["N"], point[k]["cos"], point[k]["P"] / pu, late[k],
            probes[k]["k3"] / probes[ref]["k3"], r3(pt[k]["k2s"] / u["k2s"])))


if __name__ == "__main__":
    main()
