"""Our own recount of the TK-37 inputs (validation check, D18).

Independent of phase2/compare_validation.py: it shares no code with it and needs
no tokenizer and no scorer. It reads the five answer files and recounts accuracy,
identical answers, the paired 2x2 tables with the exact McNemar test, and the
numbers the D18 rule uses (V, S, S0).

Usage:  python3 recount_validation.py [DIR]
DIR (default: the current directory) holds the five files under the same
relative paths as on the cluster's results/ folder. See README.md for how to
copy them and for their SHA-256 values.
"""
import json, itertools, math, os, statistics, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
files = {
 'standalone':'baseline-qwen3-val500-4k-3672954/predictions.jsonl',
 'verlset-a':'baseline-qwen3-val500-4k-verlset-a-3673869/predictions.jsonl',
 'verlset-b':'baseline-qwen3-val500-4k-verlset-b-3673871/predictions.jsonl',
 'valdump-a':'run-arm-S0C0-s1-b8192-valdump-a-3673873/valdump/0.jsonl',
 'valdump-b':'run-arm-S0C0-s1-b8192-valdump-b-3673875/valdump/0.jsonl',
}
def load(p):
    return [json.loads(l) for l in open(os.path.join(ROOT, p), encoding='utf-8', newline='\n') if l.strip()]
D = {n: load(p) for n, p in files.items()}
def out(n, r):   # text that was scored
    return r['output']
def gt(n, r):
    return r['gts'] if 'gts' in r else r['ground_truth']
print('--- per file')
for n, rows in D.items():
    sc = [r['score'] for r in rows]
    extra = ''
    if 'index' in rows[0]:
        extra += ' index_in_order=%s' % ([r['index'] for r in rows] == list(range(len(rows))))
    if 'clipped' in rows[0]:
        extra += ' clipped=%d' % sum(r['clipped'] for r in rows)
        extra += ' mean_len=%.3f' % statistics.mean(r['response_length'] for r in rows)
        extra += ' finish=%s' % {k: sum(1 for r in rows if r['finish_reason']==k) for k in sorted(set(r['finish_reason'] for r in rows))}
    if 'output_decoded' in rows[0]:
        extra += ' output_decoded_differs=%d score_decoded_differs=%d' % (
            sum(r['output'] != r['output_decoded'] for r in rows), sum(r['score'] != r['score_decoded'] for r in rows))
    if 'reward' in rows[0]:
        extra += ' reward!=score=%d acc!=score=%d steps=%s' % (
            sum(r['reward'] != r['score'] for r in rows), sum(r['acc'] != r['score'] for r in rows), sorted(set(r['step'] for r in rows)))
    print(f'{n:11s} rows={len(rows)} score_values={sorted(set(sc))} correct={sum(1 for s in sc if s==1.0)} acc={sum(sc)/len(sc):.4f}{extra}')
print('--- same problems in the same order? (ground truth, row by row)')
base = [gt('standalone', r) for r in D['standalone']]
for n, rows in D.items():
    print(f'{n:11s} gt equal to standalone in order: {sum(gt(n,r)==b for r,b in zip(rows,base))}/500')
print('--- dump inputs')
ia = [r['input'] for r in D['valdump-a']]; ib = [r['input'] for r in D['valdump-b']]
print('valdump-a input == valdump-b input, row by row:', sum(x==y for x,y in zip(ia,ib)), '/ 500')
print('distinct inputs in valdump-a:', len(set(ia)))
print('inputs starting with "user\\n":', sum(x.startswith('user\n') for x in ia), ' ending with "assistant\\n":', sum(x.endswith('assistant\n') for x in ia))
print('example input, full:'); print(repr(ia[0]))
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
print('--- pairs (file order)')
for a, b in itertools.combinations(D, 2):
    ra, rb = D[a], D[b]
    same = sum(out(a, x) == out(b, y) for x, y in zip(ra, rb))
    cc = sum(x['score']==1 and y['score']==1 for x, y in zip(ra, rb))
    ci = sum(x['score']==1 and y['score']!=1 for x, y in zip(ra, rb))
    ic = sum(x['score']!=1 and y['score']==1 for x, y in zip(ra, rb))
    ii = sum(x['score']!=1 and y['score']!=1 for x, y in zip(ra, rb))
    # among identical outputs, do the saved scores ever differ?
    same_out_diff_score = sum(out(a, x) == out(b, y) and x['score'] != y['score'] for x, y in zip(ra, rb))
    print(f'{a:11s} vs {b:11s} identical={same:3d}  2x2=({cc},{ci},{ic},{ii})  McNemar p={mcnemar(ci,ic):.4f}  identical-output-but-different-score={same_out_diff_score}')
print('--- verl step-0 values and the D18 numbers')
v = [0.702, 0.712, sum(r['score'] for r in D['valdump-a'])/500, sum(r['score'] for r in D['valdump-b'])/500]
s = [sum(r['score'] for r in D['verlset-a'])/500, sum(r['score'] for r in D['verlset-b'])/500]
V = statistics.mean(v); S = statistics.mean(s); S0 = sum(r['score'] for r in D['standalone'])/500
print('verl step-0 values:', v, ' V=%.4f  SD=%.4f  range=%.3f' % (V, statistics.stdev(v), max(v)-min(v)))
print('standalone at verl settings:', s, ' S=%.4f' % S, ' S0=%.4f' % S0)
print('|S-V| = %.2f pp   V-S = %.2f pp   |S-S0| = %.2f pp   V-S0 = %.2f pp' % (abs(S-V)*100, (V-S)*100, abs(S-S0)*100, (V-S0)*100))
print('criterion-4 band for later runs, V +/- 3 pp: %.4f to %.4f' % (V-0.03, V+0.03))
# how many problems are answered correctly by all five / by none / mixed
allc = sum(all(D[n][i]['score']==1 for n in D) for i in range(500))
none = sum(all(D[n][i]['score']!=1 for n in D) for i in range(500))
print('correct in all five files:', allc, ' wrong in all five:', none, ' mixed:', 500-allc-none)
four = ['standalone','verlset-a','valdump-a','valdump-b']
allc4 = sum(all(D[n][i]['score']==1 for n in four) for i in range(500)); none4 = sum(all(D[n][i]['score']!=1 for n in four) for i in range(500))
print('over the four distinct generations: all correct', allc4, ' all wrong', none4, ' mixed', 500-allc4-none4)
