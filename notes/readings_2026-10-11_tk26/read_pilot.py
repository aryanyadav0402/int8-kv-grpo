"""Our own reading of the lr 3e-6 pilot (TK-26) against gate G1'' as fixed in D17/D18.

Usage: python3 read_pilot.py NEW_DIR OLD_METRICS [OLD_PAIRED_JSON]
NEW_DIR holds, copied from the cluster's results/:
  run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889/{metrics-3675889.jsonl,memstat.tsv,manifest.json}
  tk26-analysis-3675891/{paired.json,zero_advantage.json,groups.tsv}
OLD_METRICS is the lr 1e-6 pilot's metrics file (run 3672960), the reference for cost attribution.

It recounts the paired test from groups.tsv (one line per prompt group), which shares no code
with phase2/paired_progress.py, and applies each criterion as written before the run.
"""
import collections, hashlib, json, math, os, random, statistics, sys

NEW, OLDM = sys.argv[1], sys.argv[2]
OLDP = sys.argv[3] if len(sys.argv) > 3 else None
RUN = os.path.join(NEW, 'run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889')
ANA = os.path.join(NEW, 'tk26-analysis-3675891')
VAL = 'val-core/DigitalLearningGmbH/MATH-lighteval/acc/mean@1'
V = 0.7025                                    # D18: mean of verl's four step-0 values


def load(path):
    return {r['step']: r['data'] for r in (json.loads(l) for l in open(path) if l.strip())}


new, old = load(os.path.join(RUN, 'metrics-3675889.jsonl')), load(OLDM)
steps = [s for s in sorted(new) if s >= 1]
assert steps == list(range(1, 45)), steps
assert sorted(new) == list(range(0, 45))

print('=== inputs')
mh = hashlib.sha256(open(os.path.join(RUN, 'metrics-3675889.jsonl'), 'rb').read()).hexdigest()
paired = json.load(open(os.path.join(ANA, 'paired.json')))
print('metrics records:', len(new), ' sha256', mh[:16], ' equal to the hash paired.json recorded:', mh == paired['metrics_sha256'])
print('learning rate the optimiser reported:', sorted(set(new[s]['actor/lr'] for s in steps)))

print('\n=== criterion 1, memory: no out-of-memory error and memstat peak (anon + shmem) <= 80 GiB')
rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(RUN, 'memstat.tsv')) if not l.startswith('#')]
rows = [r for r in rows if len(r) == 5]
G = 2 ** 30
peak = max(int(r[2]) + int(r[4]) for r in rows) / G
print(f"samples {len(rows)}; peak anon+shmem {peak:.2f} GiB; peak total {max(int(r[1]) for r in rows)/G:.2f} GiB; 'unavailable' lines: {sum('unavailable' in l for l in open(os.path.join(RUN, 'memstat.tsv')))}")
print(f"GPU peak allocated {max(new[s]['actor/perf/max_memory_allocated_gb'] for s in steps):.2f} GiB, reserved {max(new[s]['actor/perf/max_memory_reserved_gb'] for s in steps):.2f} GiB")
print('criterion 1:', 'PASS' if peak <= 80 else 'FAIL', '(the log is checked for out-of-memory messages separately)')

print('\n=== criterion 2, cost: median perf/time_per_step over steps 3-44 <= 9.0 min')
t = [new[s]['perf/time_per_step'] for s in steps]
to = [old[s]['perf/time_per_step'] for s in steps]
med, medo = statistics.median(t[2:]), statistics.median(to[2:])
print(f"median step {med:.1f} s = {med/60:.2f} min (lr 1e-6 pilot: {medo:.1f} s = {medo/60:.2f} min); limit 540 s")
print(f"steps over 540 s: {sum(x > 540 for x in t[2:])} of 42; sum of all 44 steps {sum(t)/3600:.2f} h (old {sum(to)/3600:.2f} h)")
print('criterion 2:', 'PASS' if med <= 540 else 'FAIL')
print('--- attribution (fixed before the run): answer length, and per-token stage times against the lr 1e-6 pilot')
L, Lo = [new[s]['response_length/mean'] for s in steps], [old[s]['response_length/mean'] for s in steps]
print(f"median answer length, steps 3-44: {statistics.median(L[2:]):.0f} tokens (old {statistics.median(Lo[2:]):.0f}); the old pilot's fit reaches 540 s at 1,661 tokens")
A0, B = -96.5, 0.3832
print(f"old pilot's fit applied to this run's median length: {A0 + B*statistics.median(L[2:]):.0f} s; observed median {med:.0f} s")
upd = statistics.median(new[s]['timing_per_token_ms/update_actor'] for s in steps[2:]); updo = statistics.median(old[s]['timing_per_token_ms/update_actor'] for s in steps[2:])
olp = lambda d, s: d[s]['timing_s/old_log_prob'] / d[s]['perf/total_num_tokens'] * 1000
o1 = statistics.median(olp(new, s) for s in steps[2:]); o0 = statistics.median(olp(old, s) for s in steps[2:])
res = lambda d, s: (d[s]['timing_per_token_ms/gen'] / (0.1352 + 1.079e-4 * d[s]['response_length/mean']) - 1) * 100
r1 = statistics.mean(res(new, s) for s in steps[2:]); r0 = statistics.mean(res(old, s) for s in steps[2:])
print(f"actor update ms/token, median: {upd:.4f} vs {updo:.4f} ({(upd/updo-1)*100:+.2f}%)")
print(f"old-log-prob ms/token, median: {o1:.5f} vs {o0:.5f} ({(o1/o0-1)*100:+.2f}%)")
print(f"generation residual against the lr 1e-6 line, mean: {r1:+.2f} pp vs {r0:+.2f} pp ({r1-r0:+.2f} pp)")
within = abs(upd/updo-1) <= 0.05 and abs(o1/o0-1) <= 0.05 and abs(r1-r0) <= 5
print('per-token times within 5% (5 pp for generation) of the old pilot:', within, '-> the extra time comes from longer answers' if within else '')
hi = [res(new, s) for s in steps[2:] if new[s]['response_length/mean'] >= 2000]
print(f"generation residual on the {len(hi)} steps with mean length >= 2,000 tokens: {statistics.mean(hi):+.2f} pp" if hi else '')
gen = statistics.median(new[s]['timing_s/gen'] for s in steps[2:]); u = statistics.median(new[s]['timing_s/update_actor'] for s in steps[2:]); ol = statistics.median(new[s]['timing_s/old_log_prob'] for s in steps[2:])
print(f"stage medians, steps 3-44: generation {gen:.1f} s, actor update {u:.1f} s, old log-probs {ol:.1f} s")

print('\n=== criterion 3, learning: mean d >= +3 pp, CI lower bound > 0, no collapse')
print(f"job's paired test: kept {paired['kept_prompts']} prompts; mean d {paired['mean_d']*100:+.3f} pp; 95% bootstrap CI [{paired['bootstrap_ci95'][0]*100:+.3f}, {paired['bootstrap_ci95'][1]*100:+.3f}] pp; counts {paired['counts']}; distinct {paired['distinct_prompts']}")
# independent recount from groups.tsv
vis = collections.defaultdict(dict); per_step = collections.Counter(); bad_rows = 0
lines = open(os.path.join(ANA, 'groups.tsv')).read().split('\n')
assert lines[0] == 'step\tinput_sha256_16\trows\tscore_sum'
for l in lines[1:]:
    if not l:
        continue
    st, key, n, tot = l.split('\t'); st, n, tot = int(st), int(n), float(tot)
    assert st not in vis[key], 'a prompt appears twice within a step'
    vis[key][st] = (n, tot); per_step[st] += 1; bad_rows += n != 8
print(f"groups.tsv: {sum(per_step.values())} groups; steps {min(per_step)}-{max(per_step)}; groups per step all 64: {set(per_step.values()) == {64}}; groups without 8 rows: {bad_rows}")
seen = collections.Counter(len(v) for v in vis.values())
d = []
for v in vis.values():
    if len(v) == 2 and all(n == 8 for n, _ in v.values()):
        a, b = sorted(v)
        d.append(v[b][1] / 8 - v[a][1] / 8)
md = sum(d) / len(d)
rng = random.Random(0); n = len(d)
boot = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
lo, hi_ = boot[249], boot[9749]
print(f"our recount: distinct prompts {len(vis)}; seen once {seen[1]}, twice {seen[2]}, more {sum(c for k, c in seen.items() if k > 2)}; pairs {len(d)}")
print(f"our recount: mean d {md*100:+.3f} pp (job {paired['mean_d']*100:+.3f}); equal to 1e-12: {abs(md - paired['mean_d']) < 1e-12}")
print(f"our own bootstrap (Python random, 10,000 resamples): 95% CI [{lo*100:+.3f}, {hi_*100:+.3f}] pp; SE of mean d {statistics.stdev(d)/math.sqrt(n)*100:.3f} pp")
print(f"share of prompts that improved / unchanged / got worse: {sum(x > 0 for x in d)/n:.3f} / {sum(x == 0 for x in d)/n:.3f} / {sum(x < 0 for x in d)/n:.3f}")
# unpaired epoch means from the same file and from the metrics
e1 = [tot / 8 for v in vis.values() for st, (_, tot) in v.items() if st <= 22]; e2 = [tot / 8 for v in vis.values() for st, (_, tot) in v.items() if st > 22]
print(f"unpaired reward, steps 1-22: {statistics.mean(e1):.4f}; steps 23-44: {statistics.mean(e2):.4f}; difference {(statistics.mean(e2)-statistics.mean(e1))*100:+.2f} pp")
sc = [new[s]['critic/score/mean'] for s in steps]
grp = {st: sum(tot for v in vis.values() for s2, (_, tot) in v.items() if s2 == st) / 512 for st in steps}
print('per-step reward from groups.tsv equals critic/score/mean in the metrics at every step:', all(abs(grp[s] - new[s]['critic/score/mean']) < 1e-9 for s in steps))
# collapse rule (D18, fixed before the run)
ma = {tt: sum(sc[tt-10:tt]) / 10 for tt in range(10, 45)}
runmax, collapse = -1.0, None
below = []
for tt in range(10, 45):
    runmax = max(runmax, ma[tt])
    below.append((tt, ma[tt] <= 0.5 * runmax, runmax))
last_below = [tt for tt, b, _ in below if b]
if last_below:
    tt0 = last_below[0]
    recovered = any(ma[u] > 0.5 * max(ma[k] for k in range(10, u + 1)) for u in range(tt0 + 1, 45))
    collapse = None if recovered and not below[-1][1] else tt0
print(f"10-step moving average of reward: step 10 {ma[10]:.4f}, step 44 {ma[44]:.4f}, max {max(ma.values()):.4f} at step {max(ma, key=ma.get)}; lowest ratio to its running max {min(ma[tt]/max(ma[k] for k in range(10, tt+1)) for tt in range(10, 45)):.3f}")
nonfin = [s for s in steps if not (math.isfinite(new[s]['actor/pg_loss']) and math.isfinite(new[s]['actor/grad_norm']))]
print('steps with NaN or infinite loss or gradient norm:', nonfin, '; gradient norm range', round(min(new[s]['actor/grad_norm'] for s in steps), 3), 'to', round(max(new[s]['actor/grad_norm'] for s in steps), 3))
no_collapse = collapse is None and not nonfin
c3 = paired['mean_d'] >= 0.03 and paired['bootstrap_ci95'][0] > 0 and no_collapse
print('collapse:', 'none' if no_collapse else f'at step {collapse} or non-finite steps {nonfin}')
print('criterion 3:', 'PASS' if c3 else 'FAIL')

print('\n=== criterion 4, sanity: step-0 val500 within +/-3 pp of V = 0.7025 (337 to 366 correct)')
v0 = new[0][VAL]
print(f"step-0 validation {v0:.3f} = {round(v0*500)} correct; difference from V {(v0-V)*100:+.2f} pp")
print('criterion 4:', 'PASS' if abs(v0 - V) <= 0.03 + 1e-12 else 'FAIL')

print('\n=== reported, not gating')
vals = {s: new[s][VAL] for s in sorted(new) if VAL in new[s]}
valo = {s: old[s][VAL] for s in sorted(old) if VAL in old[s]}
print('validation by step:', vals); print('  lr 1e-6 pilot:   ', valo)
print(f"windowed reward: steps 1-10 {paired['windowed_means']['1-10']['mean_score']:.4f} -> steps 35-44 {paired['windowed_means']['35-44']['mean_score']:.4f}; clip-adjusted {paired['windowed_means']['1-10']['mean_clip_adjusted_score']:.4f} -> {paired['windowed_means']['35-44']['mean_clip_adjusted_score']:.4f}")
w = lambda d, k, a, b: statistics.mean(d[s][k] for s in range(a, b + 1))
for k, name in [('response_length/mean', 'mean answer length'), ('response_length/clip_ratio', 'clip ratio'), ('rollout_corr/k3_kl', 'K3'), ('actor/entropy', 'entropy'), ('actor/grad_norm', 'gradient norm'), ('critic/score/mean', 'reward')]:
    print(f"{name:20s} steps 1-10: {w(new,k,1,10):.5g} (old {w(old,k,1,10):.5g});  steps 35-44: {w(new,k,35,44):.5g} (old {w(old,k,35,44):.5g});  steps 1-22: {w(new,k,1,22):.5g};  steps 23-44: {w(new,k,23,44):.5g}")
print(f"K3 range over the run: {min(new[s]['rollout_corr/k3_kl'] for s in steps):.2e} to {max(new[s]['rollout_corr/k3_kl'] for s in steps):.2e}")
z = json.load(open(os.path.join(ANA, 'zero_advantage.json')))['steps']
assert len(z) == 44 and all(x['groups'] == 64 and not x['non_size_eight_groups'] for x in z)
aw = lambda a, b, k: statistics.mean(z[i][k] for i in range(a - 1, b))
print(f"groups with all-equal rewards: steps 1-10 {aw(1,10,'all_correct_fraction')+aw(1,10,'all_wrong_fraction'):.3f} (all right {aw(1,10,'all_correct_fraction'):.3f}, all wrong {aw(1,10,'all_wrong_fraction'):.3f}); steps 35-44 {aw(35,44,'all_correct_fraction')+aw(35,44,'all_wrong_fraction'):.3f} (all right {aw(35,44,'all_correct_fraction'):.3f}, all wrong {aw(35,44,'all_wrong_fraction'):.3f}); all 44: {aw(1,44,'all_correct_fraction')+aw(1,44,'all_wrong_fraction'):.3f}")
# the same fractions recounted from groups.tsv
ac = {st: sum(1 for v in vis.values() if st in v and v[st][1] == 8) / 64 for st in steps}
awr = {st: sum(1 for v in vis.values() if st in v and v[st][1] == 0) / 64 for st in steps}
print('all-right and all-wrong fractions recounted from groups.tsv equal zero_advantage.json at every step:', all(abs(ac[s] - z[s-1]['all_correct_fraction']) < 1e-12 and abs(awr[s] - z[s-1]['all_wrong_fraction']) < 1e-12 for s in steps))
if OLDP:
    op = json.load(open(OLDP))
    print(f"for comparison, the lr 1e-6 pilot: mean d {op['mean_d']*100:+.2f} pp, CI [{op['bootstrap_ci95'][0]*100:+.2f}, {op['bootstrap_ci95'][1]*100:+.2f}]")

print('\n=== gate G1\'\' for TK-26')
c1, c2, c4 = peak <= 80, med <= 540, abs(v0 - V) <= 0.03 + 1e-12
for i, (name, ok) in enumerate([('memory', c1), ('cost', c2), ('learning', c3), ('sanity', c4)], 1):
    print(f"criterion {i} ({name}): {'PASS' if ok else 'FAIL'}")
print('all four pass:', all([c1, c2, c3, c4]))
