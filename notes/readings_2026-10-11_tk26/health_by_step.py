"""Side-by-side health read of the lr 3e-6 pilot against the lr 1e-6 pilot, step by step."""
import json, math, statistics, sys
new = {r['step']: r['data'] for r in (json.loads(l) for l in open(sys.argv[1]) if l.strip())}
old = {r['step']: r['data'] for r in (json.loads(l) for l in open(sys.argv[2]) if l.strip())}
A0, B = -96.5, 0.3832            # lr 1e-6 pilot: step seconds = A0 + B x mean answer length (steps 1-43)
steps = [s for s in sorted(new) if s >= 1 and 'perf/time_per_step' in new[s]]
print(f"steps done: {len(steps)} (last {steps[-1] if steps else None});  step-0 val: new {new[0].get('val-core/DigitalLearningGmbH/MATH-lighteval/acc/mean@1')}  old {old[0].get('val-core/DigitalLearningGmbH/MATH-lighteval/acc/mean@1')}")
print(f"{'step':>4s} | {'score new':>9s} {'old':>6s} | {'len new':>7s} {'old':>6s} | {'clip new':>8s} {'old':>6s} | {'step s new':>10s} {'old':>6s} {'fit':>6s} | {'gradnorm':>8s} {'old':>6s} | {'pg_loss':>9s} | {'k3 new':>8s} {'old':>8s} | {'entropy':>7s} {'old':>6s} | {'ppo_kl':>9s} {'old':>9s}")
for s in steps:
    n, o = new[s], old.get(s, {})
    g = lambda d, k: d.get(k, float('nan'))
    print(f"{s:4d} | {g(n,'critic/score/mean'):9.4f} {g(o,'critic/score/mean'):6.4f} | {g(n,'response_length/mean'):7.0f} {g(o,'response_length/mean'):6.0f} | {g(n,'response_length/clip_ratio'):8.4f} {g(o,'response_length/clip_ratio'):6.4f} | "
          f"{g(n,'perf/time_per_step'):10.1f} {g(o,'perf/time_per_step'):6.1f} {A0+B*g(n,'response_length/mean'):6.1f} | {g(n,'actor/grad_norm'):8.3f} {g(o,'actor/grad_norm'):6.3f} | {g(n,'actor/pg_loss'):9.4f} | "
          f"{g(n,'rollout_corr/k3_kl'):8.2e} {g(o,'rollout_corr/k3_kl'):8.2e} | {g(n,'actor/entropy'):7.4f} {g(o,'actor/entropy'):6.4f} | {g(n,'actor/ppo_kl'):9.2e} {g(o,'actor/ppo_kl'):9.2e}")
bad = [s for s in steps if not (math.isfinite(new[s].get('actor/pg_loss', float('nan'))) and math.isfinite(new[s].get('actor/grad_norm', float('nan'))))]
print('non-finite loss or grad norm at steps:', bad)
print('actor/lr values:', sorted(set(new[s].get('actor/lr') for s in steps)), ' (old pilot:', sorted(set(old[s].get('actor/lr') for s in old if s >= 1)), ')')
if len(steps) >= 3:
    t = [new[s]['perf/time_per_step'] for s in steps if s >= 3]
    print(f"median step so far (steps 3+): {statistics.median(t):.1f} s = {statistics.median(t)/60:.2f} min (limit 9.00);  old pilot same steps: {statistics.median([old[s]['perf/time_per_step'] for s in steps if s >= 3]):.1f} s")
L = [new[s]['response_length/mean'] for s in steps]; Lo = [old[s]['response_length/mean'] for s in steps]
print(f"mean answer length over these steps: new {statistics.mean(L):.0f}, old {statistics.mean(Lo):.0f} ({(statistics.mean(L)/statistics.mean(Lo)-1)*100:+.1f}%);  mean score: new {statistics.mean(new[s]['critic/score/mean'] for s in steps):.4f}, old {statistics.mean(old[s]['critic/score/mean'] for s in steps):.4f}")
vals = {s: new[s].get('val-core/DigitalLearningGmbH/MATH-lighteval/acc/mean@1') for s in sorted(new) if 'val-core/DigitalLearningGmbH/MATH-lighteval/acc/mean@1' in new[s]}
print('validation so far:', vals)
