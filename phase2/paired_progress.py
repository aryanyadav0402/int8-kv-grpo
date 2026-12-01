"""Measure paired prompt progress and windowed scores from completed rollouts."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--in', dest='input_dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=44)
    parser.add_argument('--rows-per-step', type=int, default=512)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.rows_per_step < 1:
        parser.error('steps and rows-per-step must be positive')
    return args


def analyze(input_dir, steps, rows_per_step, metrics_path):
    import numpy as np

    visits = defaultdict(lambda: defaultdict(list))
    row_counts = {}
    hashes = {}
    for step in range(1, steps + 1):
        path = input_dir / f'{step}.jsonl'
        rows = 0
        with path.open(encoding='utf-8') as stream:
            for line_number, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row['input'], str) or row['step'] != step:
                    raise ValueError(f'{path}:{line_number}: invalid input or step')
                score = float(row['score'])
                if not math.isfinite(score):
                    raise ValueError(f'{path}:{line_number}: non-finite score')
                visits[row['input']][step].append(score)
                rows += 1
        if rows != rows_per_step:
            raise ValueError(f'{path}: {rows} rows, expected {rows_per_step}')
        row_counts[str(step)] = rows
        hashes[str(step)] = hashlib.sha256(path.read_bytes()).hexdigest()
    seen = Counter(len(prompt_visits) for prompt_visits in visits.values())
    gaps = Counter()
    differences = []
    anomalous_visits = anomalous_prompts = 0
    for prompt_visits in visits.values():
        bad = sum(len(scores) != 8 for scores in prompt_visits.values())
        anomalous_visits += bad
        anomalous_prompts += bad > 0
        if len(prompt_visits) == 2 and bad == 0:
            earlier, later = sorted(prompt_visits)
            differences.append(float(np.mean(prompt_visits[later]) - np.mean(prompt_visits[earlier])))
            gaps[later - earlier] += 1
    if not differences:
        raise ValueError('No prompts with exactly two size-8 visits')
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(0)
    bootstrap = np.empty(10000)
    for start in range(0, 10000, 1000):
        sampled = rng.choice(values, size=(1000, len(values)), replace=True)
        bootstrap[start:start + 1000] = sampled.mean(axis=1)
    metrics = {}
    for line in metrics_path.read_text().splitlines():
        record = json.loads(line)
        step = int(record['step'])
        if step in metrics:
            raise ValueError(f'Duplicate metrics step {step}')
        metrics[step] = record['data']
    windows = {}
    for first, last in [(1, 10), (35, 44)]:
        scores = []
        adjusted = []
        for step in range(first, last + 1):
            data = metrics[step]
            score = float(data['critic/score/mean'])
            clip = float(data['response_length/clip_ratio'])
            if clip == 1:
                raise ValueError(f'Step {step}: clip-adjusted score undefined')
            scores.append(score)
            adjusted.append(score / (1 - clip))
        windows[f'{first}-{last}'] = {
            'mean_score': float(np.mean(scores)),
            'mean_clip_adjusted_score': float(np.mean(adjusted)),
        }
    counts = {'seen_once': seen[1], 'seen_twice': seen[2],
              'seen_three_or_more': sum(n for k, n in seen.items() if k >= 3),
              'visits_without_eight_rows': anomalous_visits,
              'prompts_with_visit_without_eight_rows': anomalous_prompts}
    assert counts['seen_once'] + counts['seen_twice'] + counts['seen_three_or_more'] == len(visits)
    return {
        'input_dir': str(input_dir.resolve()), 'metrics_file': str(metrics_path.resolve()),
        'steps_read': steps, 'total_rows': sum(row_counts.values()),
        'rows_per_step': row_counts, 'rollout_sha256': hashes,
        'metrics_sha256': hashlib.sha256(metrics_path.read_bytes()).hexdigest(),
        'distinct_prompts': len(visits), 'kept_prompts': len(values),
        'mean_d': float(values.mean()),
        'bootstrap_ci95': [float(v) for v in np.percentile(bootstrap, [2.5, 97.5])],
        'bootstrap_resamples': 10000, 'bootstrap_seed': 0,
        'gap_histogram': dict(sorted(gaps.items())), 'counts': counts, 'windowed_means': windows,
    }


def main():
    args = parse_args()
    result = analyze(args.input_dir, args.steps, args.rows_per_step, args.metrics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
