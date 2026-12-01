"""Our own reading of one run of D19's comparison beside the runs before it, and of the comparison itself.

Usage:
  python3 read_run.py --search DIR [DIR ...] --run-spec SPEC [--run-spec SPEC ...] [--verdict]

Each SPEC is NAME,ARM,RUN,ANALYSIS,EVAL,PASS[,EXPECTED_CONFIG_HASH], six folder names as they are in the
cluster's results/ (a folder is looked for in each --search directory in turn; "-" for a part that doesn't exist):
  RUN       run-arm-<arm>-s1-b8192-<tag>-<jobid>     {metrics-<jobid>.jsonl, manifest.json, memstat.tsv, train.log}
  ANALYSIS  analysis-<arm>-s1-b8192-<tag>-<jobid>    {paired.json, zero_advantage.json, groups.tsv, exit_codes.txt}
  EVAL      baseline-<...>-math5000-<jobid>          {manifest.json, scores.tsv, run.log}
  PASS      pass-rate-p-<...>-<jobid>                {manifest.json, summary.json, per_prompt.jsonl, run.log}
The FIRST spec must be A1 (the lr 3e-6 pilot); the LAST spec is the run being read and gets the detailed checks.
The --search directories must also hold stage C0's copies: baseline-e0-math5000-3676530, tk40-overlap-3676527,
pass-rate-speed2-bf16-a-3673879 and pass-rate-speed2-bf16-b-3673889.

Everything is recounted from the per-problem, per-prompt and per-group files. D19's rules, fixed before the data:
  E on the 4,999 test problems that aren't training problems; G = E(A1) - E0; T = G/3 (1.77 pp). The same for P.
  With three runs per arm: "the 8-bit rollout hurts" if all three B are below all three A and the difference of the
  arm means is <= -T; "helps" is the mirror image; otherwise "no difference shown", with the 95% interval from the
  pooled spread of the runs (4 degrees of freedom), and "no loss as large as T" only if the whole interval is above -T.
  Arm B's K3 must be between 2e-3 and 1e-2 at every step.
"""
import argparse, collections, hashlib, json, math, os, random, re, statistics, sys

ap = argparse.ArgumentParser()
ap.add_argument('--search', nargs='+', required=True)
ap.add_argument('--run-spec', action='append', required=True)
ap.add_argument('--verdict', action='store_true', help='apply the 3-against-3 rule if both arms have three evaluated runs')
A = ap.parse_args()
BOOT, SEED = 10000, 20261013
VAL = 'val-core/DigitalLearningGmbH/MATH-lighteval/acc/mean@1'
V0 = 0.7025
LAUNCHER = {'run_arm.sh': 'withheld',
            'arms.yaml': 'd9fddd097d60bd592adfb991db3d59f9009bbaf05155c2dd61fe069ac72c1012'}
T_CRIT_4DF = 2.776
pp = lambda x: 100.0 * x
rng = random.Random(SEED)


def find(folder, *files):
    if not folder or folder == '-':
        return None
    for d in A.search:
        path = os.path.join(d, folder)
        if os.path.isdir(path) and all(os.path.exists(os.path.join(path, f)) for f in files):
            return path
    return None


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def scores(path):
    rows = []
    for n, line in enumerate(open(os.path.join(path, 'scores.tsv'))):
        i, s, c, length, fin = line.rstrip('\n').split('\t')
        assert int(i) == n and s in ('0.0', '1.0') and c in ('true', 'false'), (path, n, line)
        rows.append((int(float(s)), c == 'true', int(length), fin))
    m = json.load(open(os.path.join(path, 'manifest.json')))
    assert len(rows) == m['count'] and sum(r[0] for r in rows) == m['correct'] == m['correct_decoded'], path
    assert sum(r[1] for r in rows) == m['clipped'] and sum(r[2] for r in rows) == m['generated_tokens'], path
    return rows, m


def engine(path):
    log = os.path.join(path, 'run.log')
    if not os.path.exists(log):
        return {}
    t = open(log, errors='replace').read()
    f = lambda pat: (re.search(pat, t).group(1) if re.search(pat, t) else '?')
    return dict(cache=f(r'GPU KV cache size: ([0-9,]+) tokens'), compile=f(r'torch.compile took ([0-9.]+) s in total'),
                flash='Using FLASH_ATTN attention backend' in t, native='sampling disabled via VLLM_USE_FLASHINFER_SAMPLER=0' in t,
                tracebacks=t.count('Traceback'), deep_gemm=t.count('deep_gemm was found but failed to import'),
                kv_dtype='data type to store kv cache' in t)


def prates(path):
    rows = [json.loads(l) for l in open(os.path.join(path, 'per_prompt.jsonl')) if l.strip()]
    s = json.load(open(os.path.join(path, 'summary.json'))); m = json.load(open(os.path.join(path, 'manifest.json')))
    assert len(rows) == s['n_prompts'] == 256 and s['samples_per_prompt'] == 8 and s['scored_samples'] == 2048, path
    assert sum(r['k_correct'] for r in rows) == s['correct'] and sum(r['n_clipped'] for r in rows) == s['n_clipped'], path
    assert [r['row_index'] for r in rows] == m['selected_indices'] and m['scored_samples'] == 2048 and m['exit_status'] == 0, path
    return rows, s, m


def metrics(path):
    return {r['step']: r['data'] for r in (json.loads(l) for l in open(path) if l.strip())}


def groups(path):
    vis = collections.defaultdict(dict)
    lines = open(path).read().split('\n')
    assert lines[0] == 'step\tinput_sha256_16\trows\tscore_sum', lines[0]
    for l in lines[1:]:
        if l:
            st, key, n, tot = l.split('\t')
            assert int(st) not in vis[key]
            vis[key][int(st)] = (int(n), float(tot))
    return vis


def paired_d(vis):
    d = []
    for v in vis.values():
        if len(v) == 2 and all(n == 8 for n, _ in v.values()):
            a, b = sorted(v)
            d.append(v[b][1] / 8 - v[a][1] / 8)
    return d


def binom_two_sided(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def paired(x, y, keep):
    only_x = sum(x[i] and not y[i] for i in keep); only_y = sum(y[i] and not x[i] for i in keep)
    n = len(keep); diff = (only_y - only_x) / n
    se = math.sqrt((only_x + only_y) - (only_y - only_x) ** 2 / n) / n
    return dict(only_x=only_x, only_y=only_y, diff=diff, se=se, lo=diff - 1.96 * se, hi=diff + 1.96 * se, p=binom_two_sided(only_x, only_y))


class Run:
    def __init__(self, spec):
        parts = spec.split(',')
        assert len(parts) in (6, 7), spec
        self.name, self.arm = parts[0], parts[1]
        assert self.arm in ('S0C0', 'S2C0'), spec
        self.expect = parts[6] if len(parts) == 7 else None
        self.run_dir = find(parts[2], 'manifest.json'); self.ana_dir = find(parts[3], 'paired.json', 'groups.tsv')
        self.eval_dir = find(parts[4], 'manifest.json', 'scores.tsv'); self.pass_dir = find(parts[5], 'manifest.json', 'summary.json', 'per_prompt.jsonl')
        self.folders = parts[2:6]
        self.man = json.load(open(os.path.join(self.run_dir, 'manifest.json'))) if self.run_dir else None
        self.met = None
        if self.man:
            mp = os.path.join(self.run_dir, f"metrics-{self.man['job_id']}.jsonl")
            self.met = metrics(mp) if os.path.exists(mp) else None
        self.pj = json.load(open(os.path.join(self.ana_dir, 'paired.json'))) if self.ana_dir else None
        self.grp = groups(os.path.join(self.ana_dir, 'groups.tsv')) if self.ana_dir else None
        self.S, self.M = scores(self.eval_dir) if self.eval_dir else (None, None)
        self.P = prates(self.pass_dir) if self.pass_dir else None


RUNS = [Run(s) for s in A.run_spec]
A1, NEW = RUNS[0], RUNS[-1]
assert A1.name == 'A1' and A1.arm == 'S0C0', 'the first spec must be A1'

# ---------------------------------------------------------------- the yardstick
ov = json.load(open(os.path.join(find('tk40-overlap-3676527', 'overlap.json'), 'overlap.json')))
drop = ov['sanity_math_test_union_indices']
assert drop == [4656]
S0, M0 = scores(find('baseline-e0-math5000-3676530', 'scores.tsv', 'manifest.json'))
N = len(S0); keep = [i for i in range(N) if i not in drop]
acc = lambda rows: sum(rows[i][0] for i in keep) / len(keep)
E0, E1 = acc(S0), acc(A1.S)
G, T = E1 - E0, (E1 - E0) / 3
Ra, Rb = prates(find('pass-rate-speed2-bf16-a-3673879', 'per_prompt.jsonl', 'summary.json', 'manifest.json')), prates(find('pass-rate-speed2-bf16-b-3673889', 'per_prompt.jsonl', 'summary.json', 'manifest.json'))
k0 = [(a['k_correct'] + b['k_correct']) / 16 for a, b in zip(Ra[0], Rb[0])]
P0 = sum(k0) / 256
kof = lambda r: [x['k_correct'] / 8 for x in r.P[0]]
GP = sum(kof(A1)) / 256 - P0
TP = GP / 3
print('=== the yardstick (D19; fixed by stage C0)')
print(f"E0 = {E0:.4f}, E(A1) = {E1:.4f}; G = {pp(G):.2f} pp; T = {pp(T):.2f} pp.  P0 = {P0:.4f}, P(A1) = {P0 + GP:.4f}; G on P = {pp(GP):.2f} pp; T on P = {pp(TP):.2f} pp")
print('runs in this reading:', ', '.join(f"{r.name} ({r.arm})" for r in RUNS), '| the run being read:', NEW.name)

# ---------------------------------------------------------------- part 1, the run being read
print(f"\n=== part 1: the run {NEW.name} ({NEW.arm}), beside A1")
old = A1.met
if NEW.man:
    man, pman = NEW.man, A1.man
    env = man.get('resolved_submission_environment', {})
    print(f"job {man['job_id']}: state {man.get('job_state')} {man.get('exit_code')}; arm {man['arm']}; lr {man['lr']}; steps {man['steps']}; data seed {man['seed']}; "
          f"rollout seed {man.get('rollout_seed')}; save mode {man.get('save_mode')}; tag {man['run_tag']}")
    print(f"submission environment: {sorted(env.items())}")
    ov_txt = ' '.join(man.get('overrides', []))
    checks = [
        ('arm is the spec\'s', man['arm'] == NEW.arm),
        ('normalised config hash is the expected one', None if NEW.expect is None else man.get('resolved_config_norm_sha256') == NEW.expect),
        ('no checkpoint folder at start', man.get('checkpoint_dir_existed_at_start') is False),
        ('no resume', man.get('resume_happened') is False),
        ('no requeue (field present only when the submission wrote it)', None if man.get('no_requeue') is None else man.get('no_requeue') is True),
        ('4 CPUs, 96G requested in the manifest', man.get('resources', {}).get('cpus') == 4 and man.get('mem_request') == '96G'),
        ('verl source tree equals the pilot\'s', man.get('verl_runtime_tree_sha256') == pman.get('verl_runtime_tree_sha256')),
        ('verl commit equals the pilot\'s', man.get('verl_git_sha') == pman.get('verl_git_sha')),
        ('data files equal the pilot\'s', man.get('data_files_sha256_runtime') == pman.get('data_files_sha256_runtime')),
        ('native sampler (the launcher\'s own check)', man.get('sampler') == 'native pytorch'),
        ('staged launcher and arms file equal the reviewed ones', all(man.get('staged_code_sha256_runtime', {}).get(k) == v for k, v in LAUNCHER.items())),
        ('8-bit overrides present exactly when the arm is S2C0', ('kv_cache_dtype=int8_per_token_head' in ov_txt and 'attention_backend=TRITON_ATTN' in ov_txt) == (NEW.arm == 'S2C0')),
        ('no correction in either arm (rollout_is and rollout_rs null)', 'rollout_correction.rollout_is=null' in ov_txt and 'rollout_correction.rollout_rs=null' in ov_txt),
    ]
    for name, ok in checks:
        print(f"  {'n/a ' if ok is None else ('ok  ' if ok else 'NOT ')} {name}")
    fb = man.get('free_bytes_at_start')
    print(f"  free at start: {fb / 1e9:.2f} GB" if fb else '  free at start: not recorded', '| git at submission', str(man.get('project_git_sha_at_submission'))[:12],
          '| peak GPU memory', man.get('peak_gpu_memory_allocated_gb'), '| MaxRSS', (str(man.get('maxrss')).split() or ['?'])[-1])
new = NEW.met
if new:
    steps = [s for s in sorted(new) if s >= 1]
    print(f"metric records: {len(new)} (steps {min(new)} to {max(new)}); complete 0..44: {sorted(new) == list(range(45))}")
    if steps:
        last = max(steps)
        print('learning rate the optimiser reported:', sorted(set(new[s]['actor/lr'] for s in steps)))
        bad = [s for s in steps if not all(math.isfinite(new[s][k]) for k in ('actor/pg_loss', 'actor/grad_norm', 'critic/score/mean', 'rollout_corr/k3_kl'))]
        print('steps with a NaN or infinite loss, gradient norm, reward or K3:', bad or 'none')
        k3 = [new[s]['rollout_corr/k3_kl'] for s in steps]
        if NEW.arm == 'S2C0':
            out = [s for s in steps if not 2e-3 <= new[s]['rollout_corr/k3_kl'] <= 1e-2]
            print(f"K3 over the run: {min(k3):.3e} to {max(k3):.3e}; TK-43's acceptance band for arm B is 2e-3 to 1e-2 (D19 set it for the 2-step run); steps outside it: {out or 'none'} ->", 'PASS' if not out else 'FAIL')
        else:
            print(f"K3 over the run: {min(k3):.3e} to {max(k3):.3e} (A1: {min(old[s]['rollout_corr/k3_kl'] for s in steps if s in old):.3e} to {max(old[s]['rollout_corr/k3_kl'] for s in steps if s in old):.3e})")
        vals = {s: new[s][VAL] for s in sorted(new) if VAL in new[s]}
        print(f"validation by step, {NEW.name}:", vals)
        for r in RUNS[:-1]:
            if r.met:
                print(f"                    {r.name}:", {s: r.met[s][VAL] for s in sorted(r.met) if VAL in r.met[s]})
        if 0 in vals:
            note = ' (for arm B this is the 8-bit engine on untrained weights)' if NEW.arm == 'S2C0' else ''
            print(f"step-0 validation {vals[0]:.3f}; within 3 pp of V = {V0}: {abs(vals[0] - V0) <= 0.03 + 1e-12}{note}")
        if 1 in new:
            print(f"step-1 reward {new[1]['critic/score/mean']:.4f} (BF16 runs on the same prompts:", ', '.join(f"{r.name} {r.met[1]['critic/score/mean']:.4f}" for r in RUNS[:-1] if r.met and 1 in r.met), ')')
        same = all(all(abs(new[s][k] - old[s][k]) < 1e-9 for k in ('prompt_length/mean', 'prompt_length/max', 'prompt_length/min')) for s in steps if s in old)
        print('prompt-length statistics equal the pilot\'s at every step (same prompts in the same order):', same)
        w = lambda d, k, a, b: statistics.mean(d[s][k] for s in range(a, b + 1) if s in d)
        if last >= 44:
            others = [r for r in RUNS[:-1] if r.met and max(r.met) >= 44]
            print(f"{'':16s}{'steps 1-10':>42s}{'steps 35-44':>42s}{'steps 1-44':>42s}   ({' / '.join([NEW.name] + [r.name for r in others])})")
            for k, name in [('critic/score/mean', 'reward'), ('response_length/mean', 'answer length'), ('response_length/clip_ratio', 'clip ratio'),
                            ('rollout_corr/k3_kl', 'K3'), ('rollout_corr/chi2_token', 'chi2_token'), ('rollout_corr/chi2_seq', 'chi2_seq'),
                            ('actor/entropy', 'entropy'), ('actor/grad_norm', 'gradient norm'), ('perf/time_per_step', 'step seconds'),
                            ('timing_per_token_ms/gen', 'gen ms/token'), ('timing_per_token_ms/update_actor', 'update ms/token')]:
                print(f"{name:16s}" + ''.join(f"{' / '.join(f'{w(d, k, a, b):.5g}' for d in [new] + [r.met for r in others]):>42s}" for a, b in ((1, 10), (35, 44), (1, 44))))
            print("   (chi2_seq is dominated by single sequences and reads -1.00 when every sequence weight underflows, so its means are not interpretable)")
        t = [new[s]['perf/time_per_step'] for s in steps]
        if len(t) > 2:
            print(f"median step, steps 3-{last}: {statistics.median(t[2:]):.1f} s; sum of all steps {sum(t) / 3600:.2f} h")
        print(f"\nstep  reward {NEW.name}/A1      length {NEW.name}/A1     clip {NEW.name}/A1        K3        chi2_seq   step s")
        for s in steps:
            o = old.get(s, {})
            print(f"{s:>4}  {new[s]['critic/score/mean']:.4f}/{o.get('critic/score/mean', float('nan')):.4f}  {new[s]['response_length/mean']:>7.1f}/{o.get('response_length/mean', float('nan')):>7.1f}  "
                  f"{new[s]['response_length/clip_ratio']:.4f}/{o.get('response_length/clip_ratio', float('nan')):.4f}  {new[s]['rollout_corr/k3_kl']:.3e}  {new[s]['rollout_corr/chi2_seq']:>10.2f}  {new[s]['perf/time_per_step']:>8.1f}")
if NEW.run_dir:
    mem = os.path.join(NEW.run_dir, 'memstat.tsv')
    if os.path.exists(mem):
        rows = [l.rstrip('\n').split('\t') for l in open(mem) if not l.startswith('#')]
        rows = [r for r in rows if len(r) == 5]
        if rows:
            print(f"memstat: {len(rows)} samples; peak anon+shmem {max(int(r[2]) + int(r[4]) for r in rows) / 2 ** 30:.2f} GiB; peak total {max(int(r[1]) for r in rows) / 2 ** 30:.2f} GiB; "
                  f"'unavailable' lines: {sum('unavailable' in l for l in open(mem))}")
    tl = os.path.join(NEW.run_dir, 'train.log')
    if os.path.exists(tl):
        t = open(tl, errors='replace').read()
        cnt = lambda s: t.count(s)
        kv = re.search(r'GPU KV cache size: ([0-9,]+) tokens', t)
        print(f"train.log: engine lines {cnt('Initializing a V1 LLM engine')} (bfloat16 in it: {'dtype=torch.bfloat16' in t}); FlashAttention line {cnt('Using FLASH_ATTN attention backend')}; "
              f"Triton backend line {cnt('Using AttentionBackendEnum.TRITON_ATTN backend')}; 8-bit cache line {cnt('Using int8_per_token_head data type to store kv cache')}; "
              f"kv_cache_dtype=int8_per_token_head in the engine line: {'kv_cache_dtype=int8_per_token_head' in t}; native-sampler line {cnt('sampling disabled via VLLM_USE_FLASHINFER_SAMPLER=0')}; "
              f"training KV cache {kv.group(1) if kv else '?'} tokens (BF16 183,552; 8-bit rehearsal 356,016); greedy generation lines {cnt(chr(39) + 'do_sample' + chr(39) + ': False')} (A1: 7); "
              f"rollout dumps {cnt('Dumped generations to')}; tracebacks {cnt('Traceback')} (A1: 3); 'out of memory' {cnt('out of memory') + cnt('OutOfMemory')}")
        want = (cnt('Using AttentionBackendEnum.TRITON_ATTN backend') >= 1 and cnt('Using int8_per_token_head data type to store kv cache') >= 1 and cnt('Using FLASH_ATTN attention backend') == 0) if NEW.arm == 'S2C0' \
            else (cnt('Using FLASH_ATTN attention backend') >= 1 and cnt('Using int8_per_token_head data type to store kv cache') == 0)
        print(f"the log's backend and cache lines are the arm's ({NEW.arm}):", want, '(the log is written out in full only when the run has ended)')
        sv = re.findall(r'local_global_step_folder: (\S+)', t)
        print('saved step folder named in the log:', sv[-1] if sv else 'none')
if not NEW.man:
    print('run folder not found (yet); skipped')

# ---------------------------------------------------------------- part 2, the paired test
print(f"\n=== part 2: the paired test of {NEW.name} on its own training reward, and its reward beside the other runs")
if NEW.pj and NEW.grp:
    pj = NEW.pj
    ec = os.path.join(NEW.ana_dir, 'exit_codes.txt')
    print('exit codes of the three scripts:', open(ec).read().split() if os.path.exists(ec) else 'missing')
    print(f"the job read: {pj['input_dir']} | {pj['metrics_file']}")
    print(f"steps read {pj['steps_read']}; rows {pj['total_rows']:,}; rows per step all 512: {set(pj['rows_per_step'].values()) == {512}}; distinct prompts {pj['distinct_prompts']}; kept {pj['kept_prompts']}")
    if NEW.man:
        tagname = os.path.basename(NEW.run_dir).replace('run-arm-', '').rsplit('-', 1)[0]
        print('paired.json names this run\'s rollout folder and metrics file:', pj['input_dir'].rstrip('/').endswith('rollouts/' + tagname), 'and',
              os.path.basename(pj['metrics_file']) == f"metrics-{NEW.man['job_id']}.jsonl")
    d = paired_d(NEW.grp); md = sum(d) / len(d); n = len(d)
    r2 = random.Random(0); boot = sorted(sum(d[r2.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    print(f"job's test: mean d {pp(pj['mean_d']):+.2f} pp, 95% [{pp(pj['bootstrap_ci95'][0]):+.2f}, {pp(pj['bootstrap_ci95'][1]):+.2f}]; our recount: {pp(md):+.2f} pp on {n} pairs, "
          f"own bootstrap [{pp(boot[249]):+.2f}, {pp(boot[9749]):+.2f}]; equal to 1e-12: {abs(md - pj['mean_d']) < 1e-12}")
    if NEW.arm == 'S2C0':
        print('    (in arm B the training reward is sampled by the 8-bit engine, so d mixes the policy and the sampler)')
    for r in RUNS[:-1]:
        if r.pj:
            print(f"    {r.name}: mean d {pp(r.pj['mean_d']):+.2f} pp, 95% [{pp(r.pj['bootstrap_ci95'][0]):+.2f}, {pp(r.pj['bootstrap_ci95'][1]):+.2f}]")
    for r in RUNS[:-1]:
        if r.grp:
            common = [(k, st) for k in NEW.grp for st in NEW.grp[k] if k in r.grp and st in r.grp[k]]
            line = f"    reward {NEW.name} minus {r.name}, same prompt and step ({len(common):,} groups):"
            for a, b in ((1, 10), (11, 34), (35, 44), (1, 44)):
                g = [(NEW.grp[k][st][1] - r.grp[k][st][1]) / 8 for k, st in common if a <= st <= b]
                if g:
                    bs = sorted(sum(rng.choices(g, k=len(g))) / len(g) for _ in range(2000))
                    line += f" steps {a}-{b} {pp(sum(g) / len(g)):+.2f} pp ({pp(bs[49]):+.2f} to {pp(bs[1949]):+.2f});"
            print(line)
    za = os.path.join(NEW.ana_dir, 'zero_advantage.json')
    if os.path.exists(za):
        z = json.load(open(za))['steps']
        aw = lambda a, b, k: statistics.mean(z[i][k] for i in range(a - 1, min(b, len(z))))
        print(f"groups with all-equal rewards: steps 1-10 {aw(1, 10, 'all_correct_fraction') + aw(1, 10, 'all_wrong_fraction'):.3f}; steps 35-44 {aw(35, 44, 'all_correct_fraction') + aw(35, 44, 'all_wrong_fraction'):.3f}")
else:
    print('analysis folder not found (yet); skipped')

# ---------------------------------------------------------------- part 3, E for every run
print('\n=== part 3: E, greedy accuracy of each final model on the 4,999 test problems')
ev = [r for r in RUNS if r.S]
print(f"{'run':<6}{'arm':<6}{'correct':>8}{'E':>9}{'gain':>9}{'clip %':>8}{'mean len':>10}{'cache tokens':>14}{'compile s':>11}  weights")
print(f"{'E0':<6}{'':<6}{sum(S0[i][0] for i in keep):>8,}{E0:>9.4f}{'':>9}{pp(sum(S0[i][1] for i in keep) / len(keep)):>7.2f}%{sum(S0[i][2] for i in keep) / len(keep):>10.1f}")
for r in ev:
    e = engine(r.eval_dir)
    print(f"{r.name:<6}{r.arm:<6}{sum(r.S[i][0] for i in keep):>8,}{acc(r.S):>9.4f}{pp(acc(r.S) - E0):>+8.2f} {pp(sum(r.S[i][1] for i in keep) / len(keep)):>7.2f}%{sum(r.S[i][2] for i in keep) / len(keep):>10.1f}"
          f"{e.get('cache', '?'):>14}{e.get('compile', '?'):>11}  {r.M.get('model_files_sha256', {}).get('model.safetensors', 'hub')[:12]}")
if NEW.S:
    e = engine(NEW.eval_dir)
    print(f"{NEW.name}'s evaluation: test file equals C0's: {NEW.M['dataset_files'] == M0['dataset_files']}; engine block equal to E0's apart from the model path: "
          f"{dict(NEW.M['vllm_config'], model=None) == dict(M0['vllm_config'], model=None)}; BF16 FlashAttention evaluator: {e.get('flash')}; no 8-bit cache line in the evaluator: {not e.get('kv_dtype')}; "
          f"native-sampler line: {e.get('native')}; max_prompt_tokens {NEW.M['max_prompt_tokens']} (E0: {M0['max_prompt_tokens']}); weights differ from every earlier run's: "
          f"{all(NEW.M.get('model_files_sha256') != r.M.get('model_files_sha256') for r in ev if r is not NEW)}")
    rn = [x[0] for x in NEW.S]
    for r in ev:
        if r is not NEW:
            t = paired([x[0] for x in r.S], rn, keep)
            print(f"    {r.name} -> {NEW.name}: only {r.name} right {t['only_x']}; only {NEW.name} right {t['only_y']}; difference {pp(t['diff']):+.2f} pp (95% {pp(t['lo']):+.2f} to {pp(t['hi']):+.2f} from the test set's size); sign test p = {t['p']:.2g}")
    never = [i for i in keep if not S0[i][1] and not any(r.S[i][1] for r in ev)]
    print(f"on the {len(never):,} problems no model here cut off: E0 {sum(S0[i][0] for i in never) / len(never):.4f}; " + '; '.join(f"{r.name} {sum(r.S[i][0] for i in never) / len(never):.4f}" for r in ev))


def arm_summary(vals_by_run, thr, label):
    a = [v for r, v in vals_by_run if r.arm == 'S0C0']; b = [v for r, v in vals_by_run if r.arm == 'S2C0']
    print(f"{label}: arm A {[round(v, 4) for v in a]} mean {statistics.mean(a):.4f}" + (f", SD {pp(statistics.stdev(a)):.2f} pp" if len(a) > 1 else '') +
          (f"; arm B {[round(v, 4) for v in b]} mean {statistics.mean(b):.4f}" + (f", SD {pp(statistics.stdev(b)):.2f} pp" if len(b) > 1 else '') if b else '; arm B: none yet'))
    if not b:
        return
    delta = statistics.mean(b) - statistics.mean(a)
    print(f"    difference of the arm means (B minus A): {pp(delta):+.2f} pp; threshold T = {pp(thr):.2f} pp")
    if len(a) == 3 and len(b) == 3 and A.verdict:
        sp = math.sqrt((2 * statistics.variance(a) + 2 * statistics.variance(b)) / 4)
        half = T_CRIT_4DF * sp * math.sqrt(2 / 3)
        lo, hi = delta - half, delta + half
        if max(b) < min(a) and delta <= -thr:
            v = 'THE 8-BIT ROLLOUT HURTS (all three B below all three A, and the difference is at least T)'
        elif min(b) > max(a) and delta >= thr:
            v = 'THE 8-BIT ROLLOUT HELPS (all three B above all three A, and the difference is at least T)'
        else:
            v = 'NO DIFFERENCE SHOWN' + ('; no loss as large as T (the whole interval is above -T)' if lo > -thr else '; a loss as large as T is not excluded')
        print(f"    pooled SD of the runs {pp(sp):.2f} pp (4 df); 95% interval for the difference {pp(lo):+.2f} to {pp(hi):+.2f} pp; largest loss the interval allows {pp(-lo):.2f} pp")
        print(f"    D19's verdict on {label.split(',')[0]}: {v}")
    elif len(a) >= 1 and len(b) >= 1:
        print(f"    (the rule needs three evaluated runs per arm; so far {len(a)} and {len(b)}. With one arm-B run this is a description only.)")


if ev:
    arm_summary([(r, acc(r.S)) for r in ev], T, 'E, first-load evaluations')

# ---------------------------------------------------------------- part 4, P for every run
print('\n=== part 4: P, sampled pass rate of each final model on the 256 training prompts (BF16 evaluator)')
pv = [r for r in RUNS if r.P]
idx = [x['row_index'] for x in Ra[0]]
print(f"{'run':<6}{'arm':<6}{'correct':>8}{'P':>9}{'gain':>9}{'clip %':>8}{'mean len':>10}{'cache tokens':>14}")
print(f"{'P0':<6}{'':<6}{'':>8}{P0:>9.4f}")
for r in pv:
    s = r.P[1]; e = engine(r.pass_dir)
    print(f"{r.name:<6}{r.arm:<6}{s['correct']:>8}{s['correct'] / 2048:>9.4f}{pp(s['correct'] / 2048 - P0):>+8.2f} {pp(s['clip_ratio']):>7.2f}%{s['mean_response_length']:>10.1f}{e.get('cache', '?'):>14}")
if NEW.P:
    e = engine(NEW.pass_dir)
    print(f"{NEW.name}'s pass-rate job: same 256 prompts in the same order as the untrained runs: {[x['row_index'] for x in NEW.P[0]] == idx}; data file equal: {NEW.P[2]['data_sha256'] == Ra[2]['data_sha256']}; "
          f"script equal: {NEW.P[2]['script_sha256'] == Ra[2]['script_sha256']}; BF16 FlashAttention evaluator: {e.get('flash')}; no 8-bit cache line: {not e.get('kv_dtype')}; model {NEW.P[2]['resolved_args']['model']}")
    kn = kof(NEW)
    for r in pv:
        if r is not NEW:
            d = [b - a for a, b in zip(kof(r), kn)]
            bs = sorted(sum(rng.choices(d, k=256)) / 256 for _ in range(BOOT))
            print(f"    {NEW.name} minus {r.name}: {pp(sum(d) / 256):+.2f} pp (95% {pp(bs[int(0.025 * BOOT)]):+.2f} to {pp(bs[int(0.975 * BOOT) - 1]):+.2f}, bootstrap over prompts); prompts up {sum(v > 0 for v in d)}, down {sum(v < 0 for v in d)}")
    noise = math.sqrt(2 * sum(p * (1 - p) / 8 for p in kn)) / 256
    print(f"    sampling noise of a difference of two P values with the weights fixed (1 SD): about {pp(noise):.2f} pp")
if pv:
    arm_summary([(r, r.P[1]['correct'] / 2048) for r in pv], TP, 'P, sampled pass rate')
