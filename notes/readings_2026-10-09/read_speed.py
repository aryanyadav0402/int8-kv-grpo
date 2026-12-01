"""Our own reading of the TK-33 speed runs (D18).

Usage: python3 read_speed.py [DIR]
DIR holds the six pass-rate-speed2-* folders copied from the cluster's results/.
It needs summary.json, manifest.json and per_prompt.jsonl in each.
"""
import json, math, os, statistics, sys, glob

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
ORDER = ['bf16-a', 'bf16-mem09', 'bf16-triton', 'int8kv-triton', 'int4kv-triton', 'bf16-b']
G, T = 233.7, 483.4          # pilot's median generation and step time, seconds (D17/D18)
BAR = 1.45                   # x needed for a 15% saving

runs = {}
for tag in ORDER:
    (d,) = glob.glob(os.path.join(ROOT, f'pass-rate-speed2-{tag}-*'))
    s = json.load(open(os.path.join(d, 'summary.json')))
    m = json.load(open(os.path.join(d, 'manifest.json')))
    pp = [json.loads(l) for l in open(os.path.join(d, 'per_prompt.jsonl')) if l.strip()]
    runs[tag] = dict(dir=os.path.basename(d), s=s, m=m, pp=pp)

print('--- per run')
hdr = f"{'run':15s} {'tok/s':>9s} {'gen s':>8s} {'tokens':>9s} {'load s':>7s} {'pass':>7s} {'mixed':>6s} {'allC':>6s} {'allW':>6s} {'clip':>6s} {'mean len':>9s} {'median':>7s}"
print(hdr)
for tag in ORDER:
    s = runs[tag]['s']
    assert s['scored_samples'] == 2048 and s['n_prompts'] == 256 and s['samples_per_prompt'] == 8, tag
    # internal consistency of the summary
    assert abs(s['generated_tokens'] / s['generation_seconds'] - s['generated_tokens_per_second']) < 1e-6, tag
    assert abs(s['correct'] / 2048 - s['mean_pass_rate']) < 1e-12, tag
    print(f"{tag:15s} {s['generated_tokens_per_second']:9.2f} {s['generation_seconds']:8.1f} {s['generated_tokens']:9d} {s['load_seconds']:7.1f} "
          f"{s['mean_pass_rate']:7.4f} {s['mixed_fraction']:6.3f} {s['all_correct_fraction']:6.3f} {s['all_wrong_fraction']:6.3f} {s['clip_ratio']:6.4f} "
          f"{s['mean_response_length']:9.2f} {s['median_response_length']:7.1f}")

a, b = runs['bf16-a']['s'], runs['bf16-b']['s']
ref = (a['generated_tokens_per_second'] + b['generated_tokens_per_second']) / 2
ref_pass = (a['mean_pass_rate'] + b['mean_pass_rate']) / 2
ref_len = (a['mean_response_length'] + b['mean_response_length']) / 2
noise = abs(a['generated_tokens_per_second'] - b['generated_tokens_per_second']) / ref
print(f"\n--- bracket: BF16 a {a['generated_tokens_per_second']:.2f}, b {b['generated_tokens_per_second']:.2f}; mean {ref:.2f} tok/s; a-b spread {noise*100:.2f}% of the mean")
print(f"    BF16 mean pass rate {ref_pass:.4f}; mean answer length {ref_len:.2f} tokens")
print(f"    bar: x >= {BAR}  (s = (G - G/x)/T with G={G}, T={T}; s at the bar = {(G - G/BAR)/T*100:.2f}%)")

print('\n--- x and the D18 conditions (against the mean of the two default BF16 runs)')
print(f"{'run':15s} {'x':>7s} {'saving s':>9s} {'pass diff':>10s} {'len diff':>9s}  counts?")
for tag in ['bf16-mem09', 'bf16-triton', 'int8kv-triton', 'int4kv-triton']:
    s = runs[tag]['s']
    x = s['generated_tokens_per_second'] / ref
    sv = (G - G / x) / T
    dp = (s['mean_pass_rate'] - ref_pass) * 100
    dl = (s['mean_response_length'] / ref_len - 1) * 100
    ok = abs(dp) <= 5 and abs(dl) <= 10
    print(f"{tag:15s} {x:7.4f} {sv*100:8.2f}% {dp:+9.2f}pp {dl:+8.2f}%  pass within 5 pp and length within 10%: {ok};  x >= bar: {x >= BAR};  within 5% of the bar: {abs(x/BAR-1) <= 0.05}")

print('\n--- each KV mode against BF16 on the same (Triton) backend')
tri = runs['bf16-triton']['s']
for tag in ['int8kv-triton', 'int4kv-triton']:
    s = runs[tag]['s']
    print(f"{tag:15s} tok/s ratio to bf16-triton {s['generated_tokens_per_second']/tri['generated_tokens_per_second']:.4f};  pass diff {(s['mean_pass_rate']-tri['mean_pass_rate'])*100:+.2f} pp;  length ratio {s['mean_response_length']/tri['mean_response_length']:.4f}")
print(f"bf16-mem09      tok/s ratio to the BF16 mean {runs['bf16-mem09']['s']['generated_tokens_per_second']/ref:.4f}")

# per-prompt paired comparison of pass rates (same 256 prompts, 8 samples each)
import random
def kmap(tag):
    return {r['row_index']: r for r in runs[tag]['pp']}
K = {tag: kmap(tag) for tag in ORDER}
idx = sorted(K['bf16-a'])
print('\n--- same 256 prompts in every run:', all(sorted(K[t]) == idx for t in ORDER), ' n =', len(idx))
for tag in ORDER:
    tot = sum(K[tag][i]['k_correct'] for i in idx)
    assert tot == runs[tag]['s']['correct'], (tag, tot)
print('    per-prompt k_correct sums equal each summary\'s "correct": True')

def paired(tag, refs, B=10000, seed=0):
    d = [K[tag][i]['k_correct'] / 8 - sum(K[r][i]['k_correct'] for r in refs) / (8 * len(refs)) for i in idx]
    m = sum(d) / len(d)
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return m, boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
print('\n--- per-prompt paired difference in pass rate, bootstrap over the 256 prompts (10,000 resamples)')
for tag, refs in [('bf16-b', ['bf16-a']), ('bf16-mem09', ['bf16-a', 'bf16-b']), ('bf16-triton', ['bf16-a', 'bf16-b']),
                  ('int8kv-triton', ['bf16-a', 'bf16-b']), ('int8kv-triton', ['bf16-triton']),
                  ('int8kv-triton', ['bf16-a', 'bf16-b', 'bf16-mem09', 'bf16-triton']),
                  ('int4kv-triton', ['bf16-a', 'bf16-b']), ('int4kv-triton', ['bf16-triton'])]:
    m, lo, hi = paired(tag, refs)
    print(f"{tag:15s} minus mean of {'+'.join(refs):45s}: {m*100:+6.2f} pp   95% CI [{lo*100:+.2f}, {hi*100:+.2f}]")
bf = [runs[t]['s']['mean_pass_rate'] for t in ['bf16-a', 'bf16-b', 'bf16-mem09', 'bf16-triton']]
print(f"\n--- the four BF16 runs' pass rates: {[round(v,4) for v in bf]}  mean {statistics.mean(bf):.4f}  SD {statistics.stdev(bf)*100:.2f} pp  range {(max(bf)-min(bf))*100:.2f} pp")
ln = [runs[t]['s']['mean_response_length'] for t in ['bf16-a', 'bf16-b', 'bf16-mem09', 'bf16-triton']]
print(f"    their mean lengths: {[round(v,1) for v in ln]}  SD {statistics.stdev(ln):.1f} tokens")
# tokens/s depends on length: show tokens/s and length side by side, and sequences per second
print('\n--- sequences finished per second (2,048 / generation seconds), which does not reward longer answers')
for tag in ORDER:
    s = runs[tag]['s']
    print(f"{tag:15s} {2048/s['generation_seconds']:.4f} seq/s   ratio to BF16 mean {(2048/s['generation_seconds'])/((2048/a['generation_seconds']+2048/b['generation_seconds'])/2):.4f}")
