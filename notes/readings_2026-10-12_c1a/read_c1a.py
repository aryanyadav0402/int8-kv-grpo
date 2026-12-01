"""Our own reading of stage C1a (TK-42), by D19's rules as fixed before the data.

Usage:
  python3 read_c1a.py --dir DIR --ref REF --pilot PILOT
        [--repeat FOLDER] [--run FOLDER] [--analysis FOLDER] [--eval FOLDER] [--pass FOLDER]

DIR holds copies of this stage's result folders from the cluster's results/. Each FOLDER is a name inside DIR:
  --repeat    baseline-a1-math5000-b-<jobid>             {manifest.json, scores.tsv, run.log}
  --run       run-arm-S0C0-s1-b8192-cmp-rs2-<jobid>      {metrics-<jobid>.jsonl, manifest.json, memstat.tsv, train.log}
  --analysis  analysis-S0C0-s1-b8192-cmp-rs2-<jobid>     {paired.json, zero_advantage.json, groups.tsv, exit_codes.txt}
  --eval      baseline-S0C0-cmp-rs2-math5000-<jobid>     {manifest.json, scores.tsv, run.log}
  --pass      pass-rate-p-S0C0-cmp-rs2-<jobid>           {manifest.json, summary.json, per_prompt.jsonl, run.log}
REF holds stage C0's copies: baseline-e0-math5000-3676530, baseline-a1-math5000-3676531 (with run.log),
  tk40-overlap-3676527, pass-rate-speed2-bf16-a-3673879, pass-rate-speed2-bf16-b-3673889, pass-rate-p-a1-3676535.
PILOT holds the lr 3e-6 pilot (A1): run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889/{metrics-3675889.jsonl,
  manifest.json} and tk26-analysis-3675891/{paired.json, groups.tsv}.

A part whose folder isn't given or isn't there is skipped and says so, so the same script serves the early
reading (the repeat evaluation alone) and the full one. Every number is recounted from the per-problem,
per-prompt and per-group files; the summaries the jobs wrote are only compared with the recount.

The rule this stage is read by (D19): T = G/3 with G = E(A1) - E0 on the 4,999 test problems that aren't
training problems. If |E(A1) - E(A2)| is larger than T, work stops until a new plan is proposed.
"""
import argparse, collections, hashlib, json, math, os, random, re, statistics, sys

ap = argparse.ArgumentParser()
ap.add_argument('--dir', required=True); ap.add_argument('--ref', required=True); ap.add_argument('--pilot', required=True)
for name in ('repeat', 'run', 'analysis', 'eval', 'pass'):
    ap.add_argument('--' + name)
ap.add_argument('--repeat-ref', default='baseline-a1-math5000-3676531', help='the first evaluation the repeat is compared with (in REF)')
A = ap.parse_args()
D, REF, PIL = A.dir, A.ref, A.pilot
BOOT, SEED = 10000, 20261012
EXPECT_NORM = 'withheld'
A1_WEIGHTS = 'aa0c56d1cb6c800f6122e7a2251c3121dff6579ce7c7a720bfed0205e773934d'
VAL = 'val-core/DigitalLearningGmbH/MATH-lighteval/acc/mean@1'
V0 = 0.7025                                   # D18: mean of verl's four step-0 values
PILOT_RUN = os.path.join(PIL, 'run-arm-S0C0-s1-b8192-pilot-sail-4k-lr3e6-3675889')
PILOT_ANA = os.path.join(PIL, 'tk26-analysis-3675891')
pp = lambda x: 100.0 * x
rng = random.Random(SEED)


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def have(base, folder, *files):
    return bool(folder) and all(os.path.exists(os.path.join(base, folder, f)) for f in files)


def scores(base, folder):
    """scores.tsv -> list of (score, clipped, length, finish), checked against the job's own manifest."""
    rows = []
    for n, line in enumerate(open(os.path.join(base, folder, 'scores.tsv'))):
        i, s, c, length, fin = line.rstrip('\n').split('\t')
        assert int(i) == n and s in ('0.0', '1.0') and c in ('true', 'false'), (folder, n, line)
        rows.append((int(float(s)), c == 'true', int(length), fin))
    m = json.load(open(os.path.join(base, folder, 'manifest.json')))
    assert len(rows) == m['count'], folder
    assert sum(r[0] for r in rows) == m['correct'] == m['correct_decoded'], folder
    assert sum(r[1] for r in rows) == m['clipped'] and sum(r[2] for r in rows) == m['generated_tokens'], folder
    return rows, m


def engine(base, folder):
    """The evaluator's cache size and compile time from run.log, if the log was copied."""
    path = os.path.join(base, folder, 'run.log')
    if not os.path.exists(path):
        return 'run.log not copied'
    t = open(path, errors='replace').read()
    f = lambda pat: (re.search(pat, t).group(1) if re.search(pat, t) else '?')
    return (f"KV cache {f(r'GPU KV cache size: ([0-9,]+) tokens')} tokens ({f(r'Available KV cache memory: ([0-9.]+) GiB')} GiB); "
            f"torch.compile {f(r'torch.compile took ([0-9.]+) s in total')} s; peak activation {f(r'([0-9.]+) GiB for peak activation')} GiB; "
            f"backend {'FLASH_ATTN' if 'Using FLASH_ATTN attention backend' in t else '?'}; native-sampler line {'yes' if 'sampling disabled via VLLM_USE_FLASHINFER_SAMPLER=0' in t else 'NO'}; "
            f"tracebacks {t.count('Traceback')} (deep_gemm import warnings {t.count('deep_gemm was found but failed to import')})")


def binom_two_sided(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def paired(x, y, keep):
    """y minus x on the kept problems."""
    only_x = sum(x[i] and not y[i] for i in keep); only_y = sum(y[i] and not x[i] for i in keep)
    both = sum(x[i] and y[i] for i in keep); n = len(keep)
    diff = (only_y - only_x) / n
    se = math.sqrt((only_x + only_y) - (only_y - only_x) ** 2 / n) / n
    d = [y[i] - x[i] for i in keep]
    boots = sorted(sum(rng.choices(d, k=n)) / n for _ in range(BOOT))
    return dict(n=n, both=both, only_x=only_x, only_y=only_y, none=n - both - only_x - only_y, diff=diff, se=se,
                lo=diff - 1.96 * se, hi=diff + 1.96 * se, blo=boots[int(0.025 * BOOT)], bhi=boots[int(0.975 * BOOT) - 1],
                p=binom_two_sided(only_x, only_y))


def show_pair(name, t):
    print(f"{name}: both right {t['both']:,}; only first {t['only_x']}; only second {t['only_y']}; both wrong {t['none']:,}")
    print(f"    difference {pp(t['diff']):+.2f} pp, SE {pp(t['se']):.2f}; 95% {pp(t['lo']):+.2f} to {pp(t['hi']):+.2f} (normal), "
          f"{pp(t['blo']):+.2f} to {pp(t['bhi']):+.2f} (bootstrap over problems); exact sign test p = {t['p']:.2g}")


def metrics(path):
    return {r['step']: r['data'] for r in (json.loads(l) for l in open(path) if l.strip())}


def groups(path):
    """groups.tsv -> {prompt hash: {step: (rows, score sum)}}."""
    vis = collections.defaultdict(dict)
    lines = open(path).read().split('\n')
    assert lines[0] == 'step\tinput_sha256_16\trows\tscore_sum', lines[0]
    for l in lines[1:]:
        if l:
            st, key, n, tot = l.split('\t')
            assert int(st) not in vis[key], 'a prompt appears twice within a step'
            vis[key][int(st)] = (int(n), float(tot))
    return vis


def paired_d(vis):
    d = []
    for v in vis.values():
        if len(v) == 2 and all(n == 8 for n, _ in v.values()):
            a, b = sorted(v)
            d.append(v[b][1] / 8 - v[a][1] / 8)
    return d


# ---------------------------------------------------------------- the yardstick, from stage C0's files
ov = json.load(open(os.path.join(REF, 'tk40-overlap-3676527', 'overlap.json')))
drop = ov['sanity_math_test_union_indices']
assert drop == [4656]
S0, M0 = scores(REF, 'baseline-e0-math5000-3676530')
S1, M1 = scores(REF, 'baseline-a1-math5000-3676531')
N = len(S0); keep = [i for i in range(N) if i not in drop]
r0, r1 = [x[0] for x in S0], [x[0] for x in S1]
E0, E1 = sum(r0[i] for i in keep) / len(keep), sum(r1[i] for i in keep) / len(keep)
G, T = E1 - E0, (E1 - E0) / 3
print('=== the yardstick, fixed by stage C0 (D19, "the evaluator checks read")')
print(f"E0 = {E0:.4f}, E(A1) = {E1:.4f} on {len(keep):,} problems; G = {pp(G):.2f} pp; T = G/3 = {pp(T):.2f} pp = {T * len(keep):.1f} problems")
print('A1 first evaluation:', engine(REF, 'baseline-a1-math5000-3676531'))

# ---------------------------------------------------------------- part 1, the repeat evaluation
print('\n=== part 1: the lr 3e-6 model evaluated on the test set a second time (does the cache size change any answer?)')
SB = None
if have(D, A.repeat, 'manifest.json', 'scores.tsv'):
    ref_rows, ref_m = (S1, M1) if A.repeat_ref == 'baseline-a1-math5000-3676531' else scores(REF, A.repeat_ref)
    SB, MB = scores(D, A.repeat)
    print('first :', A.repeat_ref, '|', engine(REF, A.repeat_ref))
    print('repeat:', A.repeat, '|', engine(D, A.repeat))
    same_w = MB.get('model_files_sha256') == ref_m.get('model_files_sha256')
    print('same weights in both (hash recorded by each job):', same_w, '| the pilot merged model:', MB.get('model_files_sha256', {}).get('model.safetensors') == A1_WEIGHTS)
    keys = ['count', 'max_response_length', 'max_model_len', 'sampling', 'chat_template_kwargs', 'vllm_use_flashinfer_sampler', 'batch_size', 'max_prompt_tokens']
    print('same settings (', ', '.join(keys), '+ engine block and test file):',
          all(MB.get(k) == ref_m.get(k) for k in keys) and MB['vllm_config'] == ref_m['vllm_config'] and MB['dataset_files'] == ref_m['dataset_files'])
    assert len(SB) == len(ref_rows)
    n = len(SB)
    ident = sum(a == b for a, b in zip(ref_rows, SB))
    dlen = [i for i in range(n) if ref_rows[i][2] != SB[i][2]]
    up = [i for i in range(n) if ref_rows[i][0] == 0 and SB[i][0] == 1]; down = [i for i in range(n) if ref_rows[i][0] == 1 and SB[i][0] == 0]
    dclip = sum(ref_rows[i][1] != SB[i][1] for i in range(n))
    print(f"score files byte-identical: {sha(os.path.join(REF, A.repeat_ref, 'scores.tsv')) == sha(os.path.join(D, A.repeat, 'scores.tsv'))}")
    print(f"rows identical in all four fields: {ident:,} of {n:,}; answers of a different length: {len(dlen)}; clip status changed: {dclip}")
    print(f"scores changed: {len(up) + len(down)} (wrong to right {len(up)}, right to wrong {len(down)}); of those with a different length: {sum(i in set(dlen) for i in up + down)}")
    k2 = [i for i in range(n) if i not in drop] if n == N else list(range(n))
    ea, eb = sum(ref_rows[i][0] for i in k2) / len(k2), sum(SB[i][0] for i in k2) / len(k2)
    print(f"accuracy: first {ea:.4f}, repeat {eb:.4f}; difference {pp(eb - ea):+.2f} pp on {len(k2):,} problems (T is {pp(T):.2f} pp)")
    print(f"correct {sum(x[0] for x in ref_rows):,} -> {sum(x[0] for x in SB):,}; clipped {sum(x[1] for x in ref_rows)} -> {sum(x[1] for x in SB)}; tokens {sum(x[2] for x in ref_rows):,} -> {sum(x[2] for x in SB):,}")
    if up or down:
        ks = set(k2)
        u2, d2 = sum(i in ks for i in up), sum(i in ks for i in down)
        print(f"on the {len(k2):,} problems: {u2 + d2} scores changed, net {u2 - d2:+d}; if each change were a fair coin the net would have an SD of {math.sqrt(u2 + d2):.1f} problems; "
              f"exact sign test p = {binom_two_sided(u2, d2):.3f} (a small p would mean the later load is systematically better or worse)")
        print(f"so one evaluation's E carries about {pp(math.sqrt(u2 + d2) / len(k2) / math.sqrt(2)):.2f} pp of noise (1 SD) from the evaluator alone, "
              f"and the difference of two evaluations about {pp(math.sqrt(u2 + d2) / len(k2)):.2f} pp")
        print(f"clip status: both clipped {sum(ref_rows[i][1] and SB[i][1] for i in k2)}; only the first {sum(ref_rows[i][1] and not SB[i][1] for i in k2)}; only the repeat {sum(SB[i][1] and not ref_rows[i][1] for i in k2)}")
        bsz = MB.get('batch_size', 500)
        print(f"by batch (the evaluator sends {bsz} problems at a time):")
        print('  batch  identical rows  different length  wrong to right  right to wrong  first differing row')
        for b0 in range(0, n, bsz):
            idx = range(b0, min(n, b0 + bsz))
            print(f"  {b0 // bsz:>5}  {sum(ref_rows[i] == SB[i] for i in idx):>14}  {sum(ref_rows[i][2] != SB[i][2] for i in idx):>16}  "
                  f"{sum(ref_rows[i][0] == 0 and SB[i][0] == 1 for i in idx):>14}  {sum(ref_rows[i][0] == 1 and SB[i][0] == 0 for i in idx):>14}  {next((i for i in idx if ref_rows[i] != SB[i]), 'none')}")
        print("by the length of the first evaluation's answer:")
        for lo, hi in ((0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4096), (4096, 10 ** 9)):
            rows_ = [i for i in range(n) if lo <= ref_rows[i][2] < hi]
            if rows_:
                print(f"  {(str(lo) + ' to ' + str(hi) + ' tokens') if hi <= 4096 else 'at the 4,096 cap':<20}: {len(rows_):>4} answers; a different length in the repeat {sum(ref_rows[i][2] != SB[i][2] for i in rows_) / len(rows_):.1%}; "
                      f"score changed {sum(ref_rows[i][0] != SB[i][0] for i in rows_) / len(rows_):.1%}")
        print(f"G with the first evaluation {pp(ea - E0):.2f} pp, with the repeat {pp(eb - E0):.2f} pp (T was fixed from the first: {pp(T):.2f} pp)" if n == N else '')
        print('first changed rows (index: first -> repeat as score/clipped/length/finish):', [(i, ref_rows[i], SB[i]) for i in (up + down)[:6]])
    else:
        print('no score changed: the cache size makes no difference to E here')
else:
    print('not in DIR (yet); skipped')

# ---------------------------------------------------------------- part 2, the run
print('\n=== part 2: the run (A2), beside the pilot (A1)')
new = None
old = metrics(os.path.join(PILOT_RUN, 'metrics-3675889.jsonl'))
if have(D, A.run, 'manifest.json'):
    RUN = os.path.join(D, A.run)
    man = json.load(open(os.path.join(RUN, 'manifest.json')))
    pman = json.load(open(os.path.join(PILOT_RUN, 'manifest.json')))
    job = man['job_id']
    env = man.get('resolved_submission_environment', {})
    print(f"job {job} ({man.get('job_name')}): state {man.get('job_state')} {man.get('exit_code')}; arm {man['arm']}; lr {man['lr']}; steps {man['steps']}; data seed {man['seed']}; "
          f"rollout seed {man.get('rollout_seed')}; save mode {man.get('save_mode')}; tag {man['run_tag']}")
    print(f"submission environment: {sorted(env.items())}")
    checks = [
        ('normalised config hash is preflight (c)\'s', man.get('resolved_config_norm_sha256') == EXPECT_NORM),
        ('no checkpoint folder at start', man.get('checkpoint_dir_existed_at_start') is False),
        ('no resume', man.get('resume_happened') is False),
        ('no requeue (the manifest has the field only when the submission wrote it; the scheduler\'s Requeue=0 was checked at submission)', None if man.get('no_requeue') is None else man.get('no_requeue') is True),
        ('4 CPUs, 96G', man.get('resources', {}).get('cpus') == 4 and man.get('mem_request') == '96G'),
        ('verl source tree equals the pilot\'s', man.get('verl_runtime_tree_sha256') == pman.get('verl_runtime_tree_sha256')),
        ('verl commit equals the pilot\'s', man.get('verl_git_sha') == pman.get('verl_git_sha')),
        ('data files equal the pilot\'s', man.get('data_files_sha256_runtime') == pman.get('data_files_sha256_runtime')),
        ('native sampler (the launcher\'s own check; the log line is counted below)', man.get('sampler') == 'native pytorch'),
        ('staged launcher equals the reviewed one', man.get('staged_code_sha256_runtime', {}).get('run_arm.sh') == 'withheld'
         and man.get('staged_code_sha256_runtime', {}).get('arms.yaml') == 'd9fddd097d60bd592adfb991db3d59f9009bbaf05155c2dd61fe069ac72c1012'),
    ]
    for name, ok in checks:
        print(f"  {'n/a ' if ok is None else ('ok  ' if ok else 'NOT ')} {name}")
    fb = man.get('free_bytes_at_start')
    print(f"  free at start: {fb / 1e9:.2f} GB" if fb else '  free at start: not recorded', '| git at submission', str(man.get('project_git_sha_at_submission'))[:12],
          '| peak GPU memory', man.get('peak_gpu_memory_allocated_gb'), '| MaxRSS', str(man.get('maxrss')).replace('\n', ' '))
    mpath = os.path.join(RUN, f'metrics-{job}.jsonl')
    if os.path.exists(mpath):
        new = metrics(mpath)
        steps = [s for s in sorted(new) if s >= 1]
        print(f"metric records: {len(new)} (steps {min(new)} to {max(new)}); complete 0..44: {sorted(new) == list(range(45))}; metrics sha256 {sha(mpath)[:16]}")
        if steps:
            last = max(steps)
            print('learning rate the optimiser reported:', sorted(set(new[s]['actor/lr'] for s in steps)))
            bad = [s for s in steps if not all(math.isfinite(new[s][k]) for k in ('actor/pg_loss', 'actor/grad_norm', 'critic/score/mean', 'rollout_corr/k3_kl'))]
            print('steps with a NaN or infinite loss, gradient norm, reward or K3:', bad or 'none')
            vals = {s: new[s][VAL] for s in sorted(new) if VAL in new[s]}; valo = {s: old[s][VAL] for s in sorted(old) if VAL in old[s]}
            print('validation by step, A2:', vals); print('                    A1:', valo)
            if 0 in vals:
                print(f"step-0 validation {vals[0]:.3f}; within 3 pp of V = {V0}: {abs(vals[0] - V0) <= 0.03 + 1e-12}")
            same_prompts = all(all(abs(new[s][k] - old[s][k]) < 1e-9 for k in ('prompt_length/mean', 'prompt_length/max', 'prompt_length/min')) for s in steps if s in old)
            print('prompt-length statistics equal the pilot\'s at every step (same prompts in the same order):', same_prompts)
            w = lambda d, k, a, b: statistics.mean(d[s][k] for s in range(a, b + 1) if s in d)
            print(f"{'':22s}{'steps 1-10':>24s}{'steps 35-44':>24s}{'steps 1-22':>24s}{'steps 23-44':>24s}   (A2 / A1)")
            for k, name in [('critic/score/mean', 'reward'), ('response_length/mean', 'answer length'), ('response_length/clip_ratio', 'clip ratio'),
                            ('rollout_corr/k3_kl', 'K3'), ('rollout_corr/chi2_token', 'chi2_token'), ('rollout_corr/chi2_seq', 'chi2_seq'),
                            ('actor/entropy', 'entropy'), ('actor/grad_norm', 'gradient norm'), ('perf/time_per_step', 'step seconds')]:
                if last >= 44:
                    print(f"{name:22s}" + ''.join(f"{w(new, k, a, b):>12.5g} /{w(old, k, a, b):>10.5g}" for a, b in ((1, 10), (35, 44), (1, 22), (23, 44))))
            t = [new[s]['perf/time_per_step'] for s in steps]; to = [old[s]['perf/time_per_step'] for s in sorted(old) if s >= 1]
            if len(t) > 2:
                print(f"median step, steps 3-{last}: {statistics.median(t[2:]):.1f} s (A1 {statistics.median(to[2:]):.1f}); sum of all steps {sum(t) / 3600:.2f} h (A1 {sum(to) / 3600:.2f} h)")
            print('\nstep  reward A2/A1      length A2/A1     clip A2/A1        K3 A2     chi2_seq A2  step s A2')
            for s in steps:
                o = old.get(s, {})
                print(f"{s:>4}  {new[s]['critic/score/mean']:.4f}/{o.get('critic/score/mean', float('nan')):.4f}  {new[s]['response_length/mean']:>7.1f}/{o.get('response_length/mean', float('nan')):>7.1f}  "
                      f"{new[s]['response_length/clip_ratio']:.4f}/{o.get('response_length/clip_ratio', float('nan')):.4f}  {new[s]['rollout_corr/k3_kl']:.3e}  {new[s]['rollout_corr/chi2_seq']:>10.2f}  {new[s]['perf/time_per_step']:>8.1f}")
    else:
        print('metrics file not in the folder')
    mem = os.path.join(RUN, 'memstat.tsv')
    if os.path.exists(mem):
        rows = [l.rstrip('\n').split('\t') for l in open(mem) if not l.startswith('#')]
        rows = [r for r in rows if len(r) == 5]
        print(f"memstat: {len(rows)} samples; peak anon+shmem {max(int(r[2]) + int(r[4]) for r in rows) / 2 ** 30:.2f} GiB; peak total {max(int(r[1]) for r in rows) / 2 ** 30:.2f} GiB; "
              f"'unavailable' lines: {sum('unavailable' in l for l in open(mem))}")
    tl = os.path.join(RUN, 'train.log')
    if os.path.exists(tl):
        t = open(tl, errors='replace').read()
        cnt = lambda s: t.count(s)
        kv = re.search(r'GPU KV cache size: ([0-9,]+) tokens', t)
        print(f"train.log: engine lines {cnt('Initializing a V1 LLM engine')} (bfloat16 in it: {'dtype=torch.bfloat16' in t}); FlashAttention line {cnt('Using FLASH_ATTN attention backend')}; "
              f"native-sampler line {cnt('sampling disabled via VLLM_USE_FLASHINFER_SAMPLER=0')}; training KV cache {kv.group(1) if kv else '?'} tokens; "
              f"greedy generation lines {cnt(chr(39) + 'do_sample' + chr(39) + ': False')} (pilot: 7); rollout dumps {cnt('Dumped generations to')}; "
              f"tracebacks {cnt('Traceback')} (pilot: 3); 'out of memory' {cnt('out of memory') + cnt('OutOfMemory')}")
        sv = re.findall(r'local_global_step_folder: (\S+)', t)
        print('saved step folder named in the log:', sv[-1] if sv else 'none')
else:
    print('not in DIR (yet); skipped')

# ---------------------------------------------------------------- part 3, the paired test
print('\n=== part 3: the paired test on training reward (same prompt, first epoch against second)')
if have(D, A.analysis, 'paired.json', 'groups.tsv'):
    ANA = os.path.join(D, A.analysis)
    pj = json.load(open(os.path.join(ANA, 'paired.json'))); pp_old = json.load(open(os.path.join(PILOT_ANA, 'paired.json')))
    ec = open(os.path.join(ANA, 'exit_codes.txt')).read().split() if os.path.exists(os.path.join(ANA, 'exit_codes.txt')) else ['missing']
    print('exit codes of the three scripts:', ec)
    print(f"the job read: {pj['input_dir']} | {pj['metrics_file']}")
    print(f"steps read {pj['steps_read']}; rows {pj['total_rows']:,}; rows per step all 512: {set(pj['rows_per_step'].values()) == {512}}; distinct prompts {pj['distinct_prompts']}; kept {pj['kept_prompts']}")
    if new is not None and A.run:
        print('paired.json names this run\'s rollout folder and metrics file:', pj['input_dir'].rstrip('/').endswith('rollouts/' + A.run.replace('run-arm-', '').rsplit('-', 1)[0]),
              'and', os.path.basename(pj['metrics_file']) == f"metrics-{A.run.rsplit('-', 1)[1]}.jsonl",
              '| metrics hash equal:', pj.get('metrics_sha256') == sha(os.path.join(D, A.run, os.path.basename(pj['metrics_file']))))
    vis = groups(os.path.join(ANA, 'groups.tsv'))
    d = paired_d(vis); md = sum(d) / len(d); n = len(d)
    r2 = random.Random(0)
    boot = sorted(sum(d[r2.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    print(f"job's test: mean d {pp(pj['mean_d']):+.2f} pp, 95% [{pp(pj['bootstrap_ci95'][0]):+.2f}, {pp(pj['bootstrap_ci95'][1]):+.2f}]; "
          f"our recount from groups.tsv: {pp(md):+.2f} pp on {n} pairs, own bootstrap [{pp(boot[249]):+.2f}, {pp(boot[9749]):+.2f}]; equal to 1e-12: {abs(md - pj['mean_d']) < 1e-12}")
    print(f"the pilot (A1): mean d {pp(pp_old['mean_d']):+.2f} pp, 95% [{pp(pp_old['bootstrap_ci95'][0]):+.2f}, {pp(pp_old['bootstrap_ci95'][1]):+.2f}]")
    wm, wo = pj['windowed_means'], pp_old['windowed_means']
    print(f"windowed reward 1-10 -> 35-44: A2 {wm['1-10']['mean_score']:.4f} -> {wm['35-44']['mean_score']:.4f}; A1 {wo['1-10']['mean_score']:.4f} -> {wo['35-44']['mean_score']:.4f}")
    print(f"clip-adjusted:                 A2 {wm['1-10']['mean_clip_adjusted_score']:.4f} -> {wm['35-44']['mean_clip_adjusted_score']:.4f}; A1 {wo['1-10']['mean_clip_adjusted_score']:.4f} -> {wo['35-44']['mean_clip_adjusted_score']:.4f}")
    # the two runs saw the same prompts at the same steps: compare group by group
    vo = groups(os.path.join(PILOT_ANA, 'groups.tsv'))
    common = [(k, st) for k in vis for st in vis[k] if k in vo and st in vo[k]]
    print(f"prompt groups present at the same step in both runs: {len(common):,} of {sum(len(v) for v in vis.values()):,}")
    for a, b in ((1, 10), (11, 34), (35, 44), (1, 44)):
        g = [(vis[k][st][1] - vo[k][st][1]) / 8 for k, st in common if a <= st <= b]
        if g:
            bs = sorted(sum(rng.choices(g, k=len(g))) / len(g) for _ in range(2000))
            print(f"    reward A2 minus A1, same prompt and step, steps {a}-{b}: {pp(sum(g) / len(g)):+.2f} pp (95% {pp(bs[49]):+.2f} to {pp(bs[1949]):+.2f}; {len(g)} groups)")
    za = os.path.join(ANA, 'zero_advantage.json')
    if os.path.exists(za):
        z = json.load(open(za))['steps']
        aw = lambda a, b, k: statistics.mean(z[i][k] for i in range(a - 1, min(b, len(z))))
        print(f"groups with all-equal rewards: steps 1-10 {aw(1, 10, 'all_correct_fraction') + aw(1, 10, 'all_wrong_fraction'):.3f}; steps 35-44 {aw(35, 44, 'all_correct_fraction') + aw(35, 44, 'all_wrong_fraction'):.3f} "
              f"(all right {aw(35, 44, 'all_correct_fraction'):.3f}, all wrong {aw(35, 44, 'all_wrong_fraction'):.3f})")
else:
    print('not in DIR (yet); skipped')

# ---------------------------------------------------------------- part 4, E and the rule
print('\n=== part 4: E, greedy accuracy of the final model on the test set, and the rule')
E2 = None
if have(D, A.eval, 'manifest.json', 'scores.tsv'):
    S2, M2 = scores(D, A.eval)
    assert len(S2) == N
    print(A.eval, '|', engine(D, A.eval))
    w2 = M2.get('model_files_sha256', {}).get('model.safetensors', 'missing')
    print(f"model {M2['model']}; weights {w2[:16]}; differs from the pilot's merged model: {w2 != A1_WEIGHTS}; test file equals C0's: {M2['dataset_files'] == M1['dataset_files']}; "
          f"engine block equal apart from the model path: {dict(M2['vllm_config'], model=None) == dict(M1['vllm_config'], model=None)}; max_prompt_tokens {M2['max_prompt_tokens']} (C0: {M1['max_prompt_tokens']})")
    r2_ = [x[0] for x in S2]
    E2 = sum(r2_[i] for i in keep) / len(keep)
    cl = {'untrained': [x[1] for x in S0], 'A1': [x[1] for x in S1], 'A2': [x[1] for x in S2]}
    rr = {'untrained': r0, 'A1': r1, 'A2': r2_}
    print(f"{'model':<11}{'correct':>9}{'E':>9}{'clipped':>9}{'clip %':>8}{'mean len':>10}")
    for name, rows in (('untrained', S0), ('A1', S1), ('A2', S2)):
        print(f"{name:<11}{sum(rows[i][0] for i in keep):>9,}{sum(rows[i][0] for i in keep) / len(keep):>9.4f}{sum(rows[i][1] for i in keep):>9}{pp(sum(rows[i][1] for i in keep) / len(keep)):>7.2f}%{sum(rows[i][2] for i in keep) / len(keep):>10.1f}")
    show_pair('untrained -> A2', paired(r0, r2_, keep))
    t12 = paired(r1, r2_, keep)
    show_pair('A1 -> A2', t12)
    never = [i for i in keep if not any(cl[k][i] for k in cl)]
    print(f"on the {len(never):,} problems none of the three cut off: untrained {sum(r0[i] for i in never) / len(never):.4f}, A1 {sum(r1[i] for i in never) / len(never):.4f}, A2 {sum(r2_[i] for i in never) / len(never):.4f}")
    gap = abs(E1 - E2)
    print(f"\n|E(A1) - E(A2)| = {pp(gap):.2f} pp; T = {pp(T):.2f} pp")
    print('D19\'s rule after A2:', 'STOP and propose a new plan (the two runs differ by more than T)' if gap > T else 'no stop; three runs per arm stand')
    print(f"our guess before the data (under 1 pp 70%, 1 pp to T 22%, over T 8%): {'under 1 pp' if pp(gap) < 1 else ('between 1 pp and T' if gap <= T else 'over T')}")
    print(f"gain of A2 over the untrained model: {pp(E2 - E0):.2f} pp (A1: {pp(G):.2f} pp)")
    if SB is not None and len(SB) == N:
        Eb = sum(SB[i][0] for i in keep) / len(keep)
        print(f"for information, against A1's repeat evaluation: |{Eb:.4f} - {E2:.4f}| = {pp(abs(Eb - E2)):.2f} pp")
else:
    print('not in DIR (yet); skipped')

# ---------------------------------------------------------------- part 5, P
print('\n=== part 5: P, sampled pass rate of the final model on the 256 training prompts')


def prates(base, folder):
    rows = [json.loads(l) for l in open(os.path.join(base, folder, 'per_prompt.jsonl')) if l.strip()]
    s = json.load(open(os.path.join(base, folder, 'summary.json'))); m = json.load(open(os.path.join(base, folder, 'manifest.json')))
    assert len(rows) == s['n_prompts'] == 256 and s['samples_per_prompt'] == 8 and s['scored_samples'] == 2048, folder
    assert sum(r['k_correct'] for r in rows) == s['correct'] and sum(r['n_clipped'] for r in rows) == s['n_clipped'], folder
    assert [r['row_index'] for r in rows] == m['selected_indices'] and m['scored_samples'] == 2048 and m['exit_status'] == 0, folder
    return rows, s, m


if have(D, A.__dict__['pass'], 'manifest.json', 'summary.json', 'per_prompt.jsonl'):
    P = A.__dict__['pass']
    Ra, Rb = prates(REF, 'pass-rate-speed2-bf16-a-3673879'), prates(REF, 'pass-rate-speed2-bf16-b-3673889')
    R1, R2 = prates(REF, 'pass-rate-p-a1-3676535'), prates(D, P)
    print(P, '|', engine(D, P))
    idx = [r['row_index'] for r in Ra[0]]
    print('same 256 prompts in the same order as the untrained runs and A1\'s:', all([r['row_index'] for r in R[0]] == idx for R in (Rb, R1, R2)),
          '| data file equal:', len({R[2]['data_sha256'] for R in (Ra, Rb, R1, R2)}) == 1, '| script equal:', len({R[2]['script_sha256'] for R in (Ra, Rb, R1, R2)}) == 1,
          '| model', R2[2]['resolved_args']['model'])
    k0 = [(a['k_correct'] + b['k_correct']) / 16 for a, b in zip(Ra[0], Rb[0])]
    k1, k2 = [r['k_correct'] / 8 for r in R1[0]], [r['k_correct'] / 8 for r in R2[0]]
    P0, P1, P2 = sum(k0) / 256, sum(k1) / 256, sum(k2) / 256
    GP = P1 - P0
    print(f"{'model':<11}{'correct':>9}{'P':>9}{'clip %':>8}{'mean len':>10}{'all right':>11}{'all wrong':>11}")
    for name, R in (('A1', R1), ('A2', R2)):
        s = R[1]
        print(f"{name:<11}{s['correct']:>9}{s['correct'] / 2048:>9.4f}{pp(s['clip_ratio']):>7.2f}%{s['mean_response_length']:>10.1f}{s['all_correct_fraction']:>11.3f}{s['all_wrong_fraction']:>11.3f}")
    print(f"P0 = {P0:.4f}; G on P = {pp(GP):.2f} pp; T on P = {pp(GP / 3):.2f} pp")
    for name, x, y in (('A2 minus untrained', k0, k2), ('A2 minus A1', k1, k2)):
        d = [b - a for a, b in zip(x, y)]
        bs = sorted(sum(rng.choices(d, k=256)) / 256 for _ in range(BOOT))
        print(f"{name}: {pp(sum(d) / 256):+.2f} pp, 95% {pp(bs[int(0.025 * BOOT)]):+.2f} to {pp(bs[int(0.975 * BOOT) - 1]):+.2f} (bootstrap over prompts); prompts up {sum(v > 0 for v in d)}, down {sum(v < 0 for v in d)}")
    noise = math.sqrt(sum(p * (1 - p) / 8 for p in k1) + sum(p * (1 - p) / 8 for p in k2)) / 256
    print(f"sampling noise of the difference of two runs' P with the weights fixed (1 SD): about {pp(noise):.2f} pp")
    print(f"|P(A1) - P(A2)| = {pp(abs(P1 - P2)):.2f} pp; T on P = {pp(GP / 3):.2f} pp (reported; D19 puts no stop on P after A2); "
          f"our guess, under 3 pp 80%: {'under 3 pp' if pp(abs(P1 - P2)) < 3 else '3 pp or more'}")
else:
    print('not in DIR (yet); skipped')
