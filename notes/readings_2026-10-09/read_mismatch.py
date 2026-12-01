"""Our own reading of the TK-34 mismatch runs (D18).

Usage: python3 read_mismatch.py [DIR]
DIR holds the run folders copied from the cluster's results/phase1/:
  p1h-sail-<mode>-<jobid>/analysis/summary.json   (one per run that finished)
  rejection-prediction-<jobid>                    (a JSON file; optional)

From each run's summary it prints the job's own numbers, recomputes what can be
recomputed from the raw per-sequence lists (k1, the three ESS values, the share
of sequences a 2x sequence-ratio rule would reject) and compares, then computes
ESS by answer length, the ratios to the fresh BF16 run, and D18's yardstick.
"""
import glob, json, math, os, re, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
MODES = ['bf16', 'bf16-triton', 'fp8w-marlin', 'int8kv', 'int4kv']
EDGES = (0, 64, 256, 1024, 2048, 4096, 8192)
LOG2 = math.log(2.0)


def ess(logr, cap=None):
    w = [math.exp(max(-20.0, min(20.0, x))) for x in logr]
    if cap is not None:
        w = [min(x, cap) for x in w]
    s, s2 = math.fsum(w), math.fsum(x * x for x in w)
    return s * s / (len(w) * s2)


def find(mode):
    hits = [d for d in glob.glob(os.path.join(ROOT, f'p1h-sail-{mode}-*'))
            if re.fullmatch(rf'p1h-sail-{re.escape(mode)}-\d+', os.path.basename(d))]
    return hits[0] if len(hits) == 1 else None


runs = {}
for mode in MODES:
    d = find(mode)
    p = d and os.path.join(d, 'analysis', 'summary.json')
    if not p or not os.path.exists(p):
        print(f'{mode}: no analysis/summary.json (run missing or failed)')
        continue
    j = json.load(open(p))
    assert len(j['configs']) == 1, mode
    c = j['configs'][0]
    runs[mode] = dict(dir=os.path.basename(d), gen=c['generation'], st=c['stats'][c['primary']], primary=c['primary'], all=c['stats'])

print('--- generation settings and volume')
for mode, r in runs.items():
    g = r['gen']
    keys = ['dtype', 'quantization', 'kv_cache_dtype', 'attention_backend', 'max_num_seqs', 'gpu_memory_utilization', 'max_tokens', 'max_model_len',
            'n_prompts', 'samples', 'temperature', 'top_p', 'top_k', 'seed', 'logprobs_mode', 'rows', 'generated_tokens', 'vllm_disabled_kernels']
    print(f"{mode:12s} " + ' '.join(f"{k}={g.get(k)}" for k in keys))
    print(f"{'':12s} tokens/s={g.get('generated_tokens_per_second'):.1f} gen_s={g.get('generation_seconds'):.1f} prompt_sha={str(g.get('prompt_sha256'))[:12]} primary={r['primary']}")

print('\n--- the job\'s numbers (primary comparison)')
print(f"{'mode':12s} {'seqs':>5s} {'tokens':>9s} {'nonfin':>6s} {'mean|d|':>9s} {'p99|d|':>8s} {'max|d|':>8s} {'k1':>10s} {'k3':>10s} {'tok>2x':>9s} {'ESSraw':>7s} {'ESS C2':>7s} {'ESS C4':>7s} {'mean len':>8s}")
for mode, r in runs.items():
    s = r['st']
    L = s['sequence_lengths']
    print(f"{mode:12s} {s['sequences_finite']:5d} {s['tokens_total']:9d} {s['tokens_omitted_nonfinite']:6d} {s['abs_diff_mean']:9.5f} {s['abs_diff_p99']:8.4f} {s['abs_diff_max']:8.3f} "
          f"{s['k1']:10.3e} {s['k3']:10.3e} {s['token_tis_trunc_frac_C2']:9.2e} {s['seq_ess_raw']:7.4f} {s['seq_ess_C2']:7.4f} {s['seq_ess_C4']:7.4f} {sum(L)/len(L):8.1f}")

print('\n--- recomputed from the raw per-sequence lists, against the job\'s values')
for mode, r in runs.items():
    s = r['st']
    v, L = s['seq_log_ratio_values'], s['sequence_lengths']
    assert len(v) == len(L) == s['sequences_finite'], mode
    e0, e2, e4 = ess(v), ess(v, 2), ess(v, 4)
    ok_ess = all(abs(a - b) < 1e-9 for a, b in [(e0, s['seq_ess_raw']), (e2, s['seq_ess_C2']), (e4, s['seq_ess_C4'])])
    k1 = -math.fsum(v) / sum(L) if s['tokens_omitted_nonfinite'] == 0 else None
    ok_k1 = (k1 is not None) and abs(k1 - s['k1']) < 1e-9 * max(1.0, abs(s['k1'])) + 1e-12
    rej = sum(1 for x in v if x < -LOG2 or x > LOG2) / len(v)
    print(f"{mode:12s} ESS raw/C2/C4 {e0:.4f}/{e2:.4f}/{e4:.4f} equal to the job's: {ok_ess};  k1 from sequence sums {k1 if k1 is None else format(k1, '.4e')} equal: {ok_k1};  "
          f"sequences outside a 2x ratio: {rej*100:.2f}%;  sum of lengths {sum(L)} vs tokens_total {s['tokens_total']}")

print('\n--- mean |d| by token position (the job\'s buckets)')
for mode, r in runs.items():
    print(f"{mode:12s} " + '  '.join(f"{k}: {v:.5f}" if v is not None else f"{k}: -" for k, v in r['st']['position_abs_diff_mean'].items()))

print('\n--- sequence-level ESS by answer length (weights = exp(sequence log ratio), +/-20 bound as in verl)')
hdr = f"{'mode':12s} " + ' '.join(f"{f'{lo}-{hi}':>22s}" for lo, hi in zip(EDGES, EDGES[1:]))
print(hdr + '   (n, ESS raw, ESS C2, share outside 2x)')
for mode, r in runs.items():
    s = r['st']
    v, L = s['seq_log_ratio_values'], s['sequence_lengths']
    cells = []
    for lo, hi in zip(EDGES, EDGES[1:]):
        sel = [x for x, n in zip(v, L) if lo <= n < hi]
        if not sel:
            cells.append(f"{'n=0':>22s}")
            continue
        rej = sum(1 for x in sel if abs(x) > LOG2) / len(sel)
        cells.append(f"{f'{len(sel)} {ess(sel):.3f} {ess(sel, 2):.3f} {rej*100:.0f}%':>22s}")
    print(f"{mode:12s} " + ' '.join(cells))

if 'bf16' in runs:
    b = runs['bf16']['st']
    print('\n--- against the fresh BF16 run, and D18\'s yardstick (k3 > 1e-3 and at least 5 times BF16\'s)')
    guess = {'bf16-triton': (0.5, 2.0), 'int8kv': (1.5, 10.0), 'fp8w-marlin': (30.0, float('inf')), 'int4kv': (30.0, float('inf'))}
    for mode, r in runs.items():
        s = r['st']
        ratio = s['k3'] / b['k3']
        line = (f"{mode:12s} k3 {s['k3']:.3e} = {ratio:8.2f} x BF16;  mean|d| {s['abs_diff_mean']/b['abs_diff_mean']:7.2f} x;  p99|d| {s['abs_diff_p99']/b['abs_diff_p99']:7.2f} x;  "
                f"k3 > 1e-3: {s['k3'] > 1e-3};  >= 5x: {ratio >= 5};  condition 1 met: {s['k3'] > 1e-3 and ratio >= 5}")
        if mode in guess:
            lo, hi = guess[mode]
            line += f";  our guess {lo}x to {hi}x: {'inside' if lo <= ratio <= hi else 'OUTSIDE'}"
        print(line)

rj = [p for p in glob.glob(os.path.join(ROOT, 'rejection-prediction-*')) if os.path.isfile(p)] + glob.glob(os.path.join(ROOT, 'rejection-prediction-*', 'summary.json'))
for p in rj:
    j = json.load(open(p))
    print(f"\n--- rejection prediction ({os.path.relpath(p, ROOT)}): the two presets, overall and by length")
    for c in j['configs']:
        print(f"{c['config_id']:24s} seqs {c['sequences']}  tokens {c['tokens_finite']} (non-finite {c['tokens_nonfinite']})  token-TIS clip fraction {c['token_tis_clip_fraction_mean']:.2e}")
        c2, c3 = c['c2'], c['c3']
        fm = lambda x: '-' if x is None else f'{x:.1f}'
        print(f"{'':24s} C2 (sequence ratio outside 2x): rejects {c2['rejected']} = {c2['rejection_rate']*100:.2f}%  mean length kept {fm(c2['mean_length_kept'])} / rejected {fm(c2['mean_length_rejected'])}")
        print(f"{'':24s} C3 (mean K3 > 1e-3):            rejects {c3['rejected']} = {c3['rejection_rate']*100:.2f}%  mean length kept {fm(c3['mean_length_kept'])} / rejected {fm(c3['mean_length_rejected'])}"
              f"  per-sequence mean K3: mean {c3['mean_k3']['mean']:.2e} p50 {c3['mean_k3']['p50']:.2e} p90 {c3['mean_k3']['p90']:.2e} p99 {c3['mean_k3']['p99']:.2e}")
        print(f"{'':24s} by length: " + '  '.join(f"{b['range']}: n={b['n']} C2 {b['c2_rejection_rate']*100:.0f}% C3 {b['c3_rejection_rate']*100:.0f}%" if b['n'] else f"{b['range']}: n=0" for b in c['length_buckets']))
