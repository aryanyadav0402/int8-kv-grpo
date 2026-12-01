"""Our own reading of TK-40 (D19, stage C0): the evaluator on the models we already have.

Usage: python3 read_c0_evals.py DIR
DIR holds, copied from the cluster's results/:
  tk40-overlap-3676527/overlap.json
  merge-3676528/weight_sha256.json, merge-3676529/weight_sha256.json
  baseline-{e0,a1,lr1e6}-math5000-<jobid>/{manifest.json,scores.tsv}
  baseline-a1-val500-{a,b}-<jobid>/{manifest.json,scores.tsv}
  pass-rate-speed2-bf16-{a,b}-<jobid>/{manifest.json,summary.json,per_prompt.jsonl}   (TK-33, untrained)
  pass-rate-p-{a1,lr1e6}-<jobid>/{manifest.json,summary.json,per_prompt.jsonl}        (skipped if absent)

It recounts every number from scores.tsv and per_prompt.jsonl (one line per problem or prompt),
not from the summaries the jobs wrote, and applies D19's rules as fixed before the data:
G = E(A1) - E0 on the test problems that aren't training problems, T = G/3, stop if G < 4 pp.
"""
import hashlib, json, math, os, random, sys

D = sys.argv[1]
E_RUNS = [('E0', 'untrained (hub)', 'baseline-e0-math5000-3676530'),
          ('LR1', 'lr 1e-6 pilot', 'baseline-lr1e6-math5000-3676534'),
          ('A1', 'lr 3e-6 pilot', 'baseline-a1-math5000-3676531')]
VAL_RUNS = ['baseline-a1-val500-a-3676532', 'baseline-a1-val500-b-3676533']
P_REF = ['pass-rate-speed2-bf16-a-3673879', 'pass-rate-speed2-bf16-b-3673889']
P_RUNS = [('LR1', 'lr 1e-6 pilot', 'pass-rate-p-lr1e6-3676536'), ('A1', 'lr 3e-6 pilot', 'pass-rate-p-a1-3676535')]
G_FLOOR = 4.0                                  # pp, D19
VAL_STEP44 = 378                               # 0.756 of 500, the pilot's in-training validation
BOOT, SEED = 10000, 20261012
pp = lambda x: 100.0 * x


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def scores(folder):
    """scores.tsv -> list of (score, clipped, length, finish), checked against the job's own manifest."""
    rows = []
    for n, line in enumerate(open(os.path.join(D, folder, 'scores.tsv'))):
        i, s, c, length, fin = line.rstrip('\n').split('\t')
        assert int(i) == n, (folder, n, i)
        assert s in ('0.0', '1.0'), (folder, n, s)
        assert c in ('true', 'false'), (folder, n, c)
        rows.append((int(float(s)), c == 'true', int(length), fin))
    m = json.load(open(os.path.join(D, folder, 'manifest.json')))
    assert len(rows) == m['count'], folder
    assert sum(r[0] for r in rows) == m['correct'] == m['correct_decoded'], folder
    assert sum(r[1] for r in rows) == m['clipped'], folder
    assert sum(r[2] for r in rows) == m['generated_tokens'], folder
    return rows, m


def binom_two_sided(b, c):
    """Exact two-sided sign test on the discordant pairs (McNemar's exact test)."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def paired(x, y, keep, rng):
    """y minus x on the kept problems: table, difference, normal and bootstrap 95% intervals."""
    both = sum(x[i] and y[i] for i in keep)
    only_x = sum(x[i] and not y[i] for i in keep)
    only_y = sum(y[i] and not x[i] for i in keep)
    none = len(keep) - both - only_x - only_y
    n = len(keep)
    diff = (only_y - only_x) / n
    se = math.sqrt((only_x + only_y) - (only_y - only_x) ** 2 / n) / n
    d = [y[i] - x[i] for i in keep]
    boots = sorted(sum(rng.choices(d, k=n)) / n for _ in range(BOOT))
    lo, hi = boots[int(0.025 * BOOT)], boots[int(0.975 * BOOT) - 1]
    return dict(n=n, both=both, only_x=only_x, only_y=only_y, none=none, diff=diff, se=se,
                lo=diff - 1.96 * se, hi=diff + 1.96 * se, blo=lo, bhi=hi, p=binom_two_sided(only_x, only_y))


print('=== inputs (SHA-256, first 16)')
ov = json.load(open(os.path.join(D, 'tk40-overlap-3676527', 'overlap.json')))
drop = ov['sanity_math_test_union_indices']
print('overlap.json', sha(os.path.join(D, 'tk40-overlap-3676527', 'overlap.json'))[:16],
      '| controls passed:', {k: v['passed'] for k, v in ov['controls'].items()},
      '| training problems found in the test file, 0-based rows:', drop)
assert drop == [4656] and all(v['passed'] for v in ov['controls'].values())
test_hash = ov['inputs']['math_test']['sha256']

S, M = {}, {}
for key, name, folder in E_RUNS:
    S[key], M[key] = scores(folder)
    m = M[key]
    print(f"{folder}: scores.tsv {sha(os.path.join(D, folder, 'scores.tsv'))[:16]}  rows {len(S[key])}  "
          f"test file {m['dataset_files']['val']['sha256'][:16]}  sampler flag {m['vllm_use_flashinfer_sampler']}  "
          f"thinking {m['chat_template_kwargs']}  engine {m['vllm_config']['max_num_seqs']}/{m['vllm_config']['gpu_memory_utilization']}/eager={m['vllm_config']['enforce_eager']}")
    assert m['dataset_files']['val']['sha256'] == test_hash, 'not the file the overlap check read'
    assert m['sampling'] == 'greedy' and m['max_response_length'] == 4096 and m['max_model_len'] == 6144
    assert m['vllm_config']['dtype'] == 'bfloat16'
N = len(S['E0'])
assert all(len(S[k]) == N == 5000 for k in S)
keep = [i for i in range(N) if i not in drop]
print('recounts equal the manifests (count, correct, correct_decoded, clipped, generated tokens): yes, asserted for all three')

print('\n=== the models are the ones the merges wrote')
w = {'A1': json.load(open(os.path.join(D, 'merge-3676528', 'weight_sha256.json'))),
     'LR1': json.load(open(os.path.join(D, 'merge-3676529', 'weight_sha256.json')))}
for key in ('A1', 'LR1'):
    got = M[key]['model_files_sha256']['model.safetensors']
    print(f"{key}: merge wrote {w[key]['model.safetensors'][:16]}, the evaluation loaded {got[:16]}, equal: {got == w[key]['model.safetensors']}; folder {M[key]['model']}")
    assert got == w[key]['model.safetensors']
assert w['A1'] != w['LR1']
print('the two merged models differ from each other: yes; the untrained run names the hub model:', M['E0']['model'])
print('max_prompt_tokens on the test file:', {k: M[k]['max_prompt_tokens'] for k in M},
      '-> equal:', len({M[k]['max_prompt_tokens'] for k in M}) == 1)

print('\n=== E, greedy accuracy on the MATH test file')
print(f"{'model':<18}{'all 5,000':>18}{'without row 4656':>22}{'clipped':>9}{'clip %':>8}{'clipped+right':>15}{'mean len':>10}{'median len':>12}")
E = {}
for key, name, folder in E_RUNS:
    r = S[key]
    c_all, c_keep = sum(x[0] for x in r), sum(r[i][0] for i in keep)
    E[key] = c_keep / len(keep)
    lens = sorted(x[2] for x in r)
    print(f"{name:<18}{c_all:>7,}  = {c_all / N:.4f}{c_keep:>11,}  = {E[key]:.4f}{sum(x[1] for x in r):>9}{pp(sum(x[1] for x in r) / N):>7.2f}%"
          f"{sum(x[0] and x[1] for x in r):>15}{sum(lens) / N:>10.1f}{(lens[N // 2 - 1] + lens[N // 2]) / 2:>12.1f}")
print('row 4656 (the one training problem in the test file), score per model:', {k: S[k][4656][0] for k in S})
print('finish reasons:', {k: {f: sum(x[3] == f for x in S[k]) for f in sorted({x[3] for x in S[k]})} for k in S})

G = E['A1'] - E['E0']
T = G / 3
print(f"\nG = E(A1) - E0 = {pp(G):.2f} pp on {len(keep):,} problems;  T = G/3 = {pp(T):.2f} pp")
print(f"D19's rule: stop if G < {G_FLOOR} pp ->", 'STOP' if pp(G) < G_FLOOR else 'no stop, E can carry the contrast')
print('check that must hold, E(A1) above E0:', 'PASS' if E['A1'] > E['E0'] else 'FAIL')
print(f"our guess before the data, G on E 3 to 6 pp: {'inside' if 3 <= pp(G) <= 6 else 'outside'}")
print(f"for scale: one problem is {pp(1 / len(keep)):.3f} pp; T is {T * len(keep):.0f} problems")

print('\n=== paired tables on the 4,999 problems (second minus first)')
rng = random.Random(SEED)
right = {k: [x[0] for x in S[k]] for k in S}
names = {k: n for k, n, _ in E_RUNS}
PAIRS = {}
for a, b in (('E0', 'A1'), ('E0', 'LR1'), ('LR1', 'A1')):
    t = PAIRS[(a, b)] = paired(right[a], right[b], keep, rng)
    print(f"{names[a]} -> {names[b]}: both right {t['both']:,}; only first {t['only_x']}; only second {t['only_y']}; both wrong {t['none']:,}")
    print(f"    difference {pp(t['diff']):+.2f} pp, SE {pp(t['se']):.2f}; 95% interval {pp(t['lo']):+.2f} to {pp(t['hi']):+.2f} (normal), "
          f"{pp(t['blo']):+.2f} to {pp(t['bhi']):+.2f} (bootstrap over problems, {BOOT:,} draws); exact sign test p = {t['p']:.2g}")
g = PAIRS[('E0', 'A1')]
print(f"so G is known to about +-{pp(1.96 * g['se']):.1f} pp from the size of the test set, and T = G/3 to about +-{pp(1.96 * g['se'] / 3):.1f} pp")
print(f"is the lower end of G's interval above the {G_FLOOR} pp floor? normal {pp(g['lo']):.2f}, bootstrap {pp(g['blo']):.2f} ->",
      'yes' if pp(min(g['lo'], g['blo'])) >= G_FLOOR else 'NO: the point value clears the floor, its interval does not')

print('\n=== clipping (an answer that reaches the 4,096-token cap), and E where no model was cut off')
clip = {k: [x[1] for x in S[k]] for k in S}
for key, name, _ in E_RUNS:
    cl = [i for i in keep if clip[key][i]]
    print(f"{name:<16} clipped {len(cl):>4} of {len(keep):,}; of those the untrained model got right {sum(right['E0'][i] for i in cl):>3}, "
          f"this model got right {sum(right[key][i] for i in cl)}")
never = [i for i in keep if not any(clip[k][i] for k in S)]
print(f"problems no model clipped: {len(never):,} of {len(keep):,}")
for key, name, _ in E_RUNS:
    print(f"    {name:<16} E on those {sum(right[key][i] for i in never) / len(never):.4f}")
gn = paired(right['E0'], right['A1'], never, rng)
print(f"    gain of the lr 3e-6 model on those: {pp(gn['diff']):+.2f} pp (95% {pp(gn['lo']):+.2f} to {pp(gn['hi']):+.2f}); on all 4,999: {pp(G):+.2f} pp")
a1_only = [i for i in keep if clip['A1'][i] and not clip['E0'][i]]
e0_only = [i for i in keep if clip['E0'][i] and not clip['A1'][i]]
print(f"clipped by the lr 3e-6 model and not by the untrained one: {len(a1_only)}; the untrained model had {sum(right['E0'][i] for i in a1_only)} of them right, "
      f"the lr 3e-6 model {sum(right['A1'][i] for i in a1_only)}")
print(f"clipped by the untrained model and not by the lr 3e-6 one: {len(e0_only)}; the untrained model had {sum(right['E0'][i] for i in e0_only)} right, "
      f"the lr 3e-6 model {sum(right['A1'][i] for i in e0_only)}")
print(f"net of the two rows above, in pp of the test set: {pp((sum(right['A1'][i] for i in a1_only + e0_only) - sum(right['E0'][i] for i in a1_only + e0_only)) / len(keep)):+.2f}")

print('\n=== the lr 3e-6 model on val500, twice (check: within 3 pp of the in-training 0.756, and not the untrained answers)')
V = [scores(f) for f in VAL_RUNS]
for f, (r, m) in zip(VAL_RUNS, V):
    print(f"{f}: {sum(x[0] for x in r)} of {len(r)} = {sum(x[0] for x in r) / len(r):.4f}; clipped {sum(x[1] for x in r)}; tokens {m['generated_tokens']:,}; "
          f"max_prompt_tokens {m['max_prompt_tokens']}; weights {m['model_files_sha256']['model.safetensors'][:16]}; scores.tsv {sha(os.path.join(D, f, 'scores.tsv'))[:16]}")
    assert m['model_files_sha256']['model.safetensors'] == w['A1']['model.safetensors']
c = sum(x[0] for x in V[0][0])
print(f"in-training step-44 validation {VAL_STEP44} of 500; allowed {VAL_STEP44 - 15} to {VAL_STEP44 + 15}; measured {c} ({pp((c - VAL_STEP44) / 500):+.1f} pp) ->",
      'PASS' if abs(c - VAL_STEP44) <= 15 else 'FAIL')
print('the two runs give the same score file:', V[0][0] == V[1][0], '(reported, not a stop)')

have_p = all(os.path.exists(os.path.join(D, f, 'per_prompt.jsonl')) for _, _, f in P_RUNS)
print('\n=== P, sampled pass rate on the 256 training prompts, 8 samples each, BF16 engine')
if not have_p:
    print('the two pass-rate runs are not in DIR yet; this part is skipped')
    sys.exit(0)


def prates(folder):
    rows = [json.loads(l) for l in open(os.path.join(D, folder, 'per_prompt.jsonl')) if l.strip()]
    s = json.load(open(os.path.join(D, folder, 'summary.json')))
    m = json.load(open(os.path.join(D, folder, 'manifest.json')))
    assert len(rows) == s['n_prompts'] == 256 and s['samples_per_prompt'] == 8 and s['scored_samples'] == 2048, folder
    assert sum(r['k_correct'] for r in rows) == s['correct'], folder
    assert sum(r['n_clipped'] for r in rows) == s['n_clipped'], folder
    assert [r['row_index'] for r in rows] == m['selected_indices'], folder
    assert m['scored_samples'] == 2048 and m['exit_status'] == 0, folder
    return rows, s, m


R = {f: prates(f) for f in P_REF + [f for _, _, f in P_RUNS]}
idx = [r['row_index'] for r in R[P_REF[0]][0]]
same = all([r['row_index'] for r in R[f][0]] == idx for f in R)
print('same 256 prompts, in the same order, in all four runs:', same)
assert same
print('data file hash equal in all four:', len({R[f][2]['data_sha256'] for f in R}) == 1, '| model per run:',
      {f: R[f][2]['resolved_args']['model'] for f in R})
print(f"{'run':<36}{'correct':>8}{'P':>9}{'clip %':>8}{'mean len':>10}{'all right':>11}{'all wrong':>11}{'mixed':>8}")
for f in R:
    s = R[f][1]
    print(f"{f:<36}{s['correct']:>8}{s['correct'] / 2048:>9.4f}{pp(s['clip_ratio']):>7.2f}%{s['mean_response_length']:>10.1f}"
          f"{s['all_correct_fraction']:>11.3f}{s['all_wrong_fraction']:>11.3f}{s['mixed_fraction']:>8.3f}")
k0 = [(a['k_correct'] + b['k_correct']) / 16 for a, b in zip(R[P_REF[0]][0], R[P_REF[1]][0])]
P0 = sum(k0) / 256
print(f"P0 = mean of the two untrained runs = {P0:.4f}; they differ by {pp(abs(R[P_REF[0]][1]['correct'] - R[P_REF[1]][1]['correct']) / 2048):.2f} pp")
noise = math.sqrt(sum(p * (1 - p) / 8 for p in k0)) / 256
print(f"sampling noise of one run's P from 8 samples a prompt (weights fixed), 1 SD: about {pp(noise):.2f} pp")
clip0 = [a['n_clipped'] + b['n_clipped'] for a, b in zip(R[P_REF[0]][0], R[P_REF[1]][0])]
GP = {}
for key, name, f in P_RUNS:
    k = [r['k_correct'] / 8 for r in R[f][0]]
    d = [x - y for x, y in zip(k, k0)]
    mean = sum(d) / 256
    boots = sorted(sum(rng.choices(d, k=256)) / 256 for _ in range(BOOT))
    GP[key] = mean
    up, down = sum(x > 0 for x in d), sum(x < 0 for x in d)
    print(f"{name}: P = {sum(k) / 256:.4f}; minus P0 = {pp(mean):+.2f} pp, 95% {pp(boots[int(0.025 * BOOT)]):+.2f} to {pp(boots[int(0.975 * BOOT) - 1]):+.2f} "
          f"(bootstrap over prompts); prompts up {up}, down {down}, equal {256 - up - down}")
    noclip = [i for i in range(256) if clip0[i] == 0 and R[f][0][i]['n_clipped'] == 0]
    print(f"    on the {len(noclip)} prompts with no clipped sample in this run or the untrained runs: "
          f"{sum(k[i] for i in noclip) / len(noclip):.4f} against {sum(k0[i] for i in noclip) / len(noclip):.4f} untrained "
          f"({pp(sum(d[i] for i in noclip) / len(noclip)):+.2f} pp)")
print(f"\nG on P = P(A1) - P0 = {pp(GP['A1']):.2f} pp;  T on P = {pp(GP['A1'] / 3):.2f} pp")
print(f"our guess before the data, G on P 9 to 14 pp: {'inside' if 9 <= pp(GP['A1']) <= 14 else 'outside'}")
print(f"ratio of the two gains, P over E: {GP['A1'] / G:.2f}")
