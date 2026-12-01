"""Our own reading of the TK-35 4-core calibration (D18).

Usage: python3 read_cores.py [DIR]
DIR holds, copied from the cluster's results/:
  run-arm-S0C0-s1-b8192-calib-sail-4k-3672956/metrics-3672956.jsonl      (8 cores, 2 steps)
  run-arm-S0C0-s1-b8192-pilot-sail-4k-3672960/metrics-3672960.jsonl      (8 cores, 44 steps)
  run-arm-S0C0-s1-b8192-calib-sail-4k-c4-3673903/metrics-3673903.jsonl   (4 cores, 2 steps)

It refits the generation line on the pilot's 44 steps, then compares the 4-core
run with the two 8-core runs at steps 1 and 2 (same seed, so the same prompts).
"""
import glob, json, math, os, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'


def load(pattern):
    hits = glob.glob(os.path.join(ROOT, pattern))
    if len(hits) != 1:
        return None
    return {r['step']: r['data'] for r in (json.loads(l) for l in open(hits[0]) if l.strip())}


calib8 = load('run-arm-S0C0-s1-b8192-calib-sail-4k-3672956/metrics-*.jsonl')
pilot8 = load('run-arm-S0C0-s1-b8192-pilot-sail-4k-3672960/metrics-*.jsonl')
calib4 = load('run-arm-S0C0-s1-b8192-calib-sail-4k-c4-3673903/metrics-*.jsonl')

# 1. the generation line, refitted on the pilot's training steps
steps = [s for s in sorted(pilot8) if s >= 1 and 'timing_per_token_ms/gen' in pilot8[s]]
x = [pilot8[s]['response_length/mean'] for s in steps]
y = [pilot8[s]['timing_per_token_ms/gen'] for s in steps]
n = len(x)
mx, my = sum(x) / n, sum(y) / n
b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x)
a0 = my - b * mx
res = [(c / (a0 + b * a) - 1) * 100 for a, c in zip(x, y)]
sd = math.sqrt(sum(r * r for r in res) / (n - 2))
print(f"--- generation line refitted on the pilot's {n} steps: ms per response token = {a0:.4f} + {b:.4e} x mean answer length;  residual SD {sd:.2f}%")
print(f"    D18 wrote: 0.1352 + 1.079e-4 x length, residual SD 2.7%")
A0, B = 0.1352, 1.079e-4          # the line as fixed in D18 before this run


def row(name, m, step):
    d = m[step]
    L = d['response_length/mean']
    gen = d['timing_per_token_ms/gen']
    pred = A0 + B * L
    return dict(name=name, step=step, L=L, clip=d['response_length/clip_ratio'], prompt=d['prompt_length/mean'], tokens=d['perf/total_num_tokens'],
                gen=gen, resid=(gen / pred - 1) * 100, upd=d['timing_per_token_ms/update_actor'],
                olp=d['timing_s/old_log_prob'] / d['perf/total_num_tokens'] * 1000,
                t_gen=d['timing_s/gen'], t_olp=d['timing_s/old_log_prob'], t_upd=d['timing_s/update_actor'], t_step=d['timing_s/step'],
                slowest=d.get('timing_s/agent_loop/slowest/generate_sequences'), score=d.get('critic/score/mean'))


runs = [('calibration, 8 cores', calib8), ('pilot, 8 cores', pilot8)] + ([('calibration, 4 cores', calib4)] if calib4 else [])
print('\n--- steps 1 and 2 of each run')
print(f"{'run':22s} {'step':>4s} {'prompt len':>10s} {'answer len':>10s} {'clip':>6s} {'tokens':>8s} {'gen ms/tok':>10s} {'resid':>7s} {'update ms/tok':>13s} {'old-logp ms/tok':>15s} | {'gen s':>7s} {'olp s':>6s} {'upd s':>6s} {'step s':>7s}")
R = {}
for name, m in runs:
    for step in (1, 2):
        if step not in m:
            print(f"{name:22s} {step:4d}  missing")
            continue
        r = row(name, m, step)
        R[(name, step)] = r
        print(f"{name:22s} {step:4d} {r['prompt']:10.4f} {r['L']:10.1f} {r['clip']:6.4f} {r['tokens']:8d} {r['gen']:10.4f} {r['resid']:+6.2f}% {r['upd']:13.4f} {r['olp']:15.5f} | {r['t_gen']:7.1f} {r['t_olp']:6.1f} {r['t_upd']:6.1f} {r['t_step']:7.1f}")

print('\n--- the two 8-core runs against each other (D18: update and old-log-prob agree within 0.3%; residuals differ by 0.8 and 1.6 pp)')
for step in (1, 2):
    c, p = R[('calibration, 8 cores', step)], R[('pilot, 8 cores', step)]
    print(f"step {step}: update {abs(c['upd']/p['upd']-1)*100:.2f}% apart;  old-log-prob {abs(c['olp']/p['olp']-1)*100:.2f}% apart;  generation residuals {c['resid']:+.2f} and {p['resid']:+.2f} pp, {abs(c['resid']-p['resid']):.2f} pp apart;  same prompts (prompt length equal): {c['prompt'] == p['prompt']}")

if calib4:
    print('\n--- the 4-core run against the 8-core mean (D18: no slowdown if at most +5% / +5 pp at both steps; clear slowdown above +10)')
    verdicts = {}
    for step in (1, 2):
        c, p, f = R[('calibration, 8 cores', step)], R[('pilot, 8 cores', step)], R[('calibration, 4 cores', step)]
        upd = (f['upd'] / ((c['upd'] + p['upd']) / 2) - 1) * 100
        olp = (f['olp'] / ((c['olp'] + p['olp']) / 2) - 1) * 100
        gen = f['resid'] - (c['resid'] + p['resid']) / 2
        verdicts[step] = (upd, olp, gen)
        print(f"step {step}: actor update {upd:+.2f}%;  old-log-prob {olp:+.2f}%;  generation residual {f['resid']:+.2f} pp vs 8-core mean {(c['resid']+p['resid'])/2:+.2f} pp = {gen:+.2f} pp;  same prompts as the 8-core runs: {f['prompt'] == c['prompt'] == p['prompt']}")
    def verdict(vals):
        return 'no slowdown' if all(v <= 5 for v in vals) else ('clear slowdown' if any(v > 10 for v in vals) else 'inconclusive')
    for i, label in enumerate(['actor update', 'old-log-prob', 'generation']):
        print(f"{label:13s}: {verdict([verdicts[1][i], verdicts[2][i]])}")
    c1, p1, f1 = (R[(k, 1)] for k in ['calibration, 8 cores', 'pilot, 8 cores', 'calibration, 4 cores'])
    c2, p2, f2 = (R[(k, 2)] for k in ['calibration, 8 cores', 'pilot, 8 cores', 'calibration, 4 cores'])
    print(f"\nwhole step, seconds: 4 cores {f1['t_step']:.1f} and {f2['t_step']:.1f};  8-core calibration {c1['t_step']:.1f} and {c2['t_step']:.1f};  8-core pilot {p1['t_step']:.1f} and {p2['t_step']:.1f}")
    if 0 in calib4:
        v = [k for k in calib4[0] if k.startswith('val-core')]
        print('step-0 validation of the 4-core run:', {k: calib4[0][k] for k in v}, ' (8-core calibration: %s, pilot: %s)' % tuple([m[0][k] for k in v][0] for m in (calib8, pilot8)))
