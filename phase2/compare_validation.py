"""Compare saved validation answers without starting an inference engine."""

import argparse
import hashlib
import json
import math
import statistics
import tempfile
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path


def finite_score(value):
    if isinstance(value, dict):
        value = value.get('score', value.get('acc'))
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Non-finite score')
    return value


def require(row, fields):
    missing = set(fields) - row.keys()
    if missing:
        raise ValueError('Missing fields: ' + ', '.join(sorted(missing)))


def reference_inputs(rows, tokenizer):
    result = []
    for row in rows:
        require(row, ['prompt', 'data_source', 'reward_model'])
        require(row['reward_model'], ['ground_truth'])
        rendered = tokenizer.apply_chat_template(
            row['prompt'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        result.append(tokenizer.decode(ids, skip_special_tokens=True))
    return result


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right)) if left != right else None


def prefix_fraction(left, right):
    denominator = min(len(left), len(right))
    if denominator == 0:
        return None
    difference = first_difference(left, right)
    return (denominator if difference is None else difference) / denominator


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def exact_mcnemar(b, c):
    if b < 0 or c < 0 or int(b) != b or int(c) != c:
        raise ValueError('Discordant counts must be nonnegative integers')
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n))


def differing_prompt_example(reference, dump, position):
    index = first_difference(reference, dump)
    start, stop = max(0, index - 200), index + 201
    return dict(dump_index=position, validation_index=position,
                reference_input=reference[:400], dump_input=dump[:400],
                first_differing_character=index,
                reference_input_length=len(reference), dump_input_length=len(dump),
                reference_input_window=reference[start:stop], dump_input_window=dump[start:stop])


def match_dump(rows, references, validation):
    if len(rows) != len(validation):
        raise ValueError('Dump has %d rows; expected %d' % (len(rows), len(validation)))
    available = defaultdict(deque)
    for i, text in enumerate(references):
        available[text].append(i)
    shared_reference_rows = sum(len(indices) for indices in available.values() if len(indices) > 1)
    matched, routes, pending = {}, [], []
    for position, row in enumerate(rows):
        require(row, ['input', 'output', 'gts', 'score', 'step'])
        if not isinstance(row['input'], str) or not isinstance(row['output'], str):
            raise ValueError('Dump input/output must be text')
        finite_score(row['score'])
        if available[row['input']]:
            index = available[row['input']].popleft()
            matched[index] = row
            routes.append(dict(dump_index=position, validation_index=index, route='exact'))
        else:
            pending.append((position, row))
    differing, unmatched = [], []
    for position, row in pending:
        if position not in matched and row['gts'] == validation[position]['reward_model']['ground_truth']:
            matched[position] = row
            routes.append(dict(dump_index=position, validation_index=position, route='position'))
            if len(differing) < 3:
                differing.append(differing_prompt_example(references[position], row['input'], position))
        else:
            unmatched.append(dict(dump_index=position, input=row['input'], gts=row['gts']))
    report = dict(rows=len(rows), matched_exact=sum(r['route'] == 'exact' for r in routes),
                  matched_by_position_prompt_differs=sum(r['route'] == 'position' for r in routes),
                  matching_routes=routes, differing_prompt_examples=differing,
                  validation_rows_sharing_reference_input=shared_reference_rows,
                  matched_in_file_order=(all(r['dump_index'] == r['validation_index'] for r in routes)
                                         if not unmatched else None),
                  unmatched_dump_rows=unmatched,
                  unmatched_validation_indices=sorted(set(range(len(validation))) - matched.keys()))
    return matched, report


def match_baseline(rows, count):
    matched = {}
    for row in rows:
        require(row, ['index', 'output', 'score', 'response_length', 'clipped'])
        index = row['index']
        if type(index) is not int or index < 0 or index >= count or index in matched:
            raise ValueError('Baseline indices must be exactly 0..N-1 once each')
        if not isinstance(row['output'], str) or type(row['clipped']) is not bool:
            raise ValueError('Baseline output must be text and clipped must be boolean')
        if type(row['response_length']) is not int or row['response_length'] < 0:
            raise ValueError('Baseline response_length must be a nonnegative integer')
        finite_score(row['score'])
        if 'score_decoded' in row:
            finite_score(row['score_decoded'])
        matched[index] = row
    if set(matched) != set(range(count)):
        raise ValueError('Baseline indices must be exactly 0..N-1 once each')
    return matched


def source_summary(matched, validation, tokenizer, scorer, baseline=False):
    lengths, correct, disagreements, decoded_disagreements, decoded_rows = [], 0, 0, 0, 0
    for index, row in sorted(matched.items()):
        truth = validation[index]['reward_model']['ground_truth']
        saved = finite_score(row['score'])
        recomputed = finite_score(scorer(validation[index]['data_source'], row['output'], truth))
        correct += saved > 0
        disagreements += (saved > 0) != (recomputed > 0)
        lengths.append(len(tokenizer.encode(row['output'], add_special_tokens=False)))
        if baseline and 'score_decoded' in row:
            decoded_rows += 1
            decoded_disagreements += finite_score(row['score_decoded']) != saved
    result = dict(rows=len(matched), correct=correct, accuracy=correct / len(matched),
                  recomputed_score_disagreements=disagreements,
                  retokenized_length_mean=statistics.mean(lengths),
                  retokenized_length_median=statistics.median(lengths),
                  retokenized_length_at_least_4000=sum(n >= 4000 for n in lengths))
    if baseline:
        result.update(saved_clipped_count=sum(r['clipped'] for r in matched.values()),
                      max_absolute_response_length_difference=max(
                          abs(matched[i]['response_length'] - n) for i, n in zip(sorted(matched), lengths)),
                      rows_with_score_decoded=decoded_rows,
                      score_decoded_disagreements=decoded_disagreements if decoded_rows else None)
    return result


def pair_summary(left, right):
    if set(left) != set(right):
        raise ValueError('Pair has different validation indices')
    cells = {'left_correct_right_correct': 0, 'left_correct_right_incorrect': 0,
             'left_incorrect_right_correct': 0, 'left_incorrect_right_incorrect': 0}
    identical, fractions, undefined = 0, [], 0
    for index in sorted(left):
        a, b = left[index], right[index]
        key = 'left_%s_right_%s' % ('correct' if finite_score(a['score']) > 0 else 'incorrect',
                                  'correct' if finite_score(b['score']) > 0 else 'incorrect')
        cells[key] += 1
        if a['output'] == b['output']:
            identical += 1
        else:
            fraction = prefix_fraction(a['output'], b['output'])
            if fraction is None:
                undefined += 1
            else:
                fractions.append(fraction)
    return dict(rows=len(left), identical_outputs=identical, different_outputs=len(left) - identical,
                saved_score_table=cells,
                mcnemar_exact_two_sided_p=exact_mcnemar(cells['left_correct_right_incorrect'],
                                                      cells['left_incorrect_right_correct']),
                differing_output_prefix=dict(defined_fractions=len(fractions),
                    undefined_empty_shorter_output=undefined,
                    quartiles={name: percentile(fractions, q) for name, q in [('q25', .25), ('q50', .5), ('q75', .75)]},
                    differs_within_first_10_percent=sum(f <= .1 for f in fractions)))


def compare_sources(validation, baselines, dumps, tokenizer, scorer):
    if set(baselines) & set(dumps):
        raise ValueError('Source NAME used more than once')
    references = reference_inputs(validation, tokenizer)
    matching, sources, aligned = {}, {}, {}
    for name, rows in dumps.items():
        matched, matching[name] = match_dump(rows, references, validation)
        aligned[name] = matched
    if any(x['unmatched_dump_rows'] for x in matching.values()):
        return dict(complete=False, matching=matching, sources={}, pairs=[])
    for name, rows in baselines.items():
        aligned[name] = match_baseline(rows, len(validation))
    for name, matched in aligned.items():
        sources[name] = source_summary(matched, validation, tokenizer, scorer, name in baselines)
    pairs = [dict(left=a, right=b, **pair_summary(aligned[a], aligned[b]))
             for a, b in combinations(aligned, 2)]
    return dict(complete=True, matching=matching, sources=sources, pairs=pairs)


def fixture_check(tokenizer, scorer):
    validation = [dict(prompt=[dict(role='user', content='Fixture question %d: what is 1+1?' % i)],
                       data_source='DigitalLearningGmbH/MATH-lighteval', reward_model=dict(ground_truth='2'))
                  for i in range(3)]
    references = reference_inputs(validation, tokenizer)
    left_outputs = [r'\boxed{2}', r'work A \boxed{2}', r'\boxed{2}']
    right_outputs = [r'\boxed{2}', r'work B \boxed{2}', r'\boxed{3}']
    baseline = [dict(index=i, output=text, score=1.0, clipped=False,
                     response_length=len(tokenizer.encode(text, add_special_tokens=False)))
                for i, text in enumerate(left_outputs)]
    dump = [dict(input=references[i], output=text, gts='2', score=float(i != 2), step=0)
            for i, text in enumerate(right_outputs)]
    dump.reverse()
    result = compare_sources(validation, {'baseline': baseline}, {'dump': dump}, tokenizer, scorer)
    assert result['complete'] and result['matching']['dump']['matched_exact'] == 3
    assert result['matching']['dump']['matched_by_position_prompt_differs'] == 0
    assert not result['matching']['dump']['unmatched_dump_rows']
    assert not result['matching']['dump']['unmatched_validation_indices']
    assert result['matching']['dump']['validation_rows_sharing_reference_input'] == 0
    assert result['matching']['dump']['matched_in_file_order'] is False
    _, ordered = match_dump(list(reversed(dump)), references, validation)
    assert ordered['matched_in_file_order'] is True
    for name, correct in [('baseline', 3), ('dump', 2)]:
        summary = result['sources'][name]
        expected_lengths = [len(tokenizer.encode(r['output'], add_special_tokens=False))
                            for r in (baseline if name == 'baseline' else dump)]
        assert summary['rows'] == 3 and summary['correct'] == correct and summary['accuracy'] == correct / 3
        assert summary['recomputed_score_disagreements'] == 0
        assert summary['retokenized_length_mean'] == statistics.mean(expected_lengths)
        assert summary['retokenized_length_median'] == statistics.median(expected_lengths)
        assert summary['retokenized_length_at_least_4000'] == sum(n >= 4000 for n in expected_lengths)
    assert result['sources']['baseline']['saved_clipped_count'] == 0
    assert result['sources']['baseline']['max_absolute_response_length_difference'] == 0
    assert result['sources']['baseline']['rows_with_score_decoded'] == 0
    assert result['sources']['baseline']['score_decoded_disagreements'] is None
    assert len(result['pairs']) == 1
    pair = result['pairs'][0]
    assert pair['left'] == 'dump' and pair['right'] == 'baseline'
    assert [r['validation_index'] for r in result['matching']['dump']['matching_routes']] == [2, 1, 0]
    assert pair['rows'] == 3 and pair['identical_outputs'] == 1 and pair['different_outputs'] == 2
    assert pair['saved_score_table'] == dict(left_correct_right_correct=2, left_correct_right_incorrect=0,
                                           left_incorrect_right_correct=1, left_incorrect_right_incorrect=0)
    assert pair['mcnemar_exact_two_sided_p'] == 1.0
    fractions = [5 / len(left_outputs[1]), 7 / len(left_outputs[2])]
    prefix = pair['differing_output_prefix']
    assert prefix['defined_fractions'] == 2 and prefix['undefined_empty_shorter_output'] == 0
    assert prefix['quartiles'] == {n: percentile(fractions, q) for n, q in [('q25', .25), ('q50', .5), ('q75', .75)]}
    assert prefix['differs_within_first_10_percent'] == 0
    helper_cases = {'0,0': 1.0, '1,5': .21875, '0,6': .03125}
    for key, expected in helper_cases.items():
        b, c = map(int, key.split(','))
        assert exact_mcnemar(b, c) == expected
    assert prefix_fraction('abcX', 'abcY') == .75 and prefix_fraction('', 'a') is None
    assert first_difference('abc', 'abcd') == 3
    no_difference = pair_summary({0: dict(output='', score=0)}, {0: dict(output='', score=0)})
    assert no_difference['differing_output_prefix']['quartiles'] == dict(q25=None, q50=None, q75=None)
    empty = pair_summary({0: dict(output='', score=0)}, {0: dict(output='x', score=1)})
    assert empty['differing_output_prefix']['undefined_empty_shorter_output'] == 1
    boundary = pair_summary({0: dict(output='a123456789', score=0)}, {0: dict(output='a987654321', score=0)})
    assert boundary['differing_output_prefix']['differs_within_first_10_percent'] == 1
    # Explicit matching cases independent of model-tokenizer formatting.
    refs = ['same', 'same', 'last']
    route_rows = [dict(input=text, output='', gts='2', score=0, step=0) for text in ['same', 'same', 'changed']]
    matched, routes = match_dump(route_rows, refs, validation)
    assert sorted(matched) == [0, 1, 2]
    assert [r['validation_index'] for r in routes['matching_routes']] == [0, 1, 2]
    assert routes['matched_exact'] == 2 and routes['matched_by_position_prompt_differs'] == 1
    assert routes['differing_prompt_examples'][0]['first_differing_character'] == 0
    assert routes['validation_rows_sharing_reference_input'] == 2
    assert routes['matched_in_file_order'] is True
    route_rows[2]['gts'] = 'unmatched'
    matched, partial = match_dump(route_rows, refs, validation)
    assert sorted(matched) == [0, 1] and partial['unmatched_validation_indices'] == [2]
    assert len(partial['unmatched_dump_rows']) == 1
    assert partial['matched_in_file_order'] is None
    prompt_cases = [
        ('a' * 500 + 'R' + 'b' * 200, 'a' * 500 + 'D' + 'b' * 200,
         500, 701, 701, 'a' * 200 + 'R' + 'b' * 200, 'a' * 200 + 'D' + 'b' * 200),
        ('abcXtail', 'abcYtail', 3, 8, 8, 'abcXtail', 'abcYtail'),
        ('abc', 'abcdef', 3, 3, 6, 'abc', 'abcdef')]
    prompt_examples = []
    for reference, text, index, reference_length, dump_length, reference_window, dump_window in prompt_cases:
        example = differing_prompt_example(reference, text, 0)
        assert example == dict(dump_index=0, validation_index=0,
            reference_input=reference[:400], dump_input=text[:400], first_differing_character=index,
            reference_input_length=reference_length, dump_input_length=dump_length,
            reference_input_window=reference_window, dump_input_window=dump_window)
        prompt_examples.append(example)
    assert prompt_examples[0]['reference_input'] == prompt_examples[0]['dump_input']
    assert prompt_examples[0]['reference_input_window'] != prompt_examples[0]['dump_input_window']
    unicode_record = dict(output='before\u2028middle\u2029more\u0085after')
    with tempfile.TemporaryDirectory(prefix='validation-jsonl-fixture-') as directory:
        path = Path(directory) / 'unicode.jsonl'
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(unicode_record, ensure_ascii=False) + '\n')
        assert read_jsonl(path) == [unicode_record]
    # Measure length with the injected tokenizer, rather than assume a token/character ratio.
    repetitions = 4096
    for attempt in range(20):
        long_wrong = 'x ' * repetitions + r'\boxed{3}'
        long_length = len(tokenizer.encode(long_wrong, add_special_tokens=False))
        if long_length >= 4000:
            break
        repetitions *= 2
    else:
        raise AssertionError('Fixture could not construct a >=4000-token output')
    nonzero_row = dict(output=long_wrong, score=1.0, score_decoded=0.0,
                       clipped=True, response_length=long_length + 7)
    nonzero = source_summary({0: nonzero_row}, validation, tokenizer, scorer, baseline=True)
    expected_nonzero = dict(recomputed_score_disagreements=1, score_decoded_disagreements=1,
                            saved_clipped_count=1, max_absolute_response_length_difference=7,
                            retokenized_length_at_least_4000=1)
    assert {key: nonzero[key] for key in expected_nonzero} == expected_nonzero
    assert nonzero['rows_with_score_decoded'] == 1
    result['helper_checks'] = dict(mcnemar=helper_cases, common_prefix_abcX_abcY=.75,
        empty_shorter_output=None, duplicate_reference_indices=[0, 1],
        position_fallback_count=1, unmatched_dump_count=1,
        no_differing_rows_quartiles=dict(q25=None, q50=None, q75=None),
        empty_shorter_output_count=1, exact_10_percent_count=1,
        unicode_jsonl_roundtrip=True, reversed_dump_validation_indices=[2, 1, 0],
        nonzero_counters=expected_nonzero, long_output_tokens=long_length,
        differing_prompt_examples=prompt_examples,
        validation_rows_sharing_reference_input=dict(three_row_fixture=0, duplicate_fixture=2),
        matched_in_file_order=dict(reversed=False, ordered=True, unmatched=None))
    result['passed'] = True
    return result


def named_path(value):
    if '=' not in value:
        raise argparse.ArgumentTypeError('Expected NAME=PATH')
    name, path = value.split('=', 1)
    if not name or not path:
        raise argparse.ArgumentTypeError('NAME and PATH must be nonempty')
    return name, Path(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with path.open(encoding='utf-8', newline='\n') as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val-file', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--baseline', type=named_path, action='append', default=[])
    parser.add_argument('--dump', type=named_path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    entries = args.baseline + args.dump
    names = [name for name, _ in entries]
    if len(set(names)) != len(names):
        parser.error('Source NAME used more than once')
    from transformers import AutoTokenizer
    from verl.utils.reward_score import default_compute_score
    import pyarrow.parquet as pq

    provenance = dict(model=args.model, script_sha256=digest(Path(__file__)),
        validation_file=dict(path=str(args.val_file), sha256=digest(args.val_file)),
        input_files={name: dict(path=str(path), sha256=digest(path)) for name, path in entries})
    output = dict(provenance=provenance, conventions=dict(
        mcnemar='exact two-sided binomial, doubled smaller tail capped at 1; no discordance gives 1',
        prefix_quartiles='linear interpolation over defined fractions for differing outputs; empty set gives null',
        empty_shorter_output='undefined fraction (null), excluded from quartiles and first-10-percent count',
        first_10_percent='prefix fraction <= 0.10; only defined fractions counted',
        score_decoded_disagreement='numeric score inequality; null when no decoded scores exist',
        differing_prompt_window='text[max(0, i-200):i+201], where i is the first differing character: 200 before, the character, and 200 after; slicing clips at either end; for a prefix pair i is the shorter length, so its window ends at its end and the longer window includes the first extra character',
        validation_rows_sharing_reference_input='number of validation rows whose reference input occurs more than once, counting all rows in each duplicate group',
        matched_in_file_order='all matched rows have dump_index == validation_index; null when any dump row is unmatched',
        special_token_limit='Text decoded with skip_special_tokens=True cannot show differences in special tokens'))
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        output['fixture'] = fixture_check(tokenizer, default_compute_score)
        validation = pq.read_table(args.val_file).to_pylist()
        if len(validation) != 500:
            raise ValueError('Validation file must contain 500 rows')
        baselines = {name: read_jsonl(path) for name, path in args.baseline}
        dumps = {name: read_jsonl(path) for name, path in args.dump}
        output['comparison'] = compare_sources(validation, baselines, dumps, tokenizer, default_compute_score)
        if not output['comparison']['complete']:
            output['error'] = 'Dump could not be fully matched'
    except Exception as exc:
        output['error'] = '%s: %s' % (type(exc).__name__, exc)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
        raise
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    if 'error' in output:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
