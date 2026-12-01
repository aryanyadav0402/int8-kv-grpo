#!/usr/bin/env python3
"""TK-54 replay and TK-57 frozen-corpus scoring. Gates are never fitted to results.

GPU stages run in separate processes, so each vLLM pass has a fresh engine and
HF never competes with its KV allocation. The self-test uses only the stdlib.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

BASE = Path('/home/USER/mismatch-lab')
SCRATCH = Path('/disk/scratch/USER/mismatch-lab')
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
SNAPSHOT = SCRATCH / 'hf/hub/models--Qwen--Qwen3-1.7B/snapshots' / REVISION
PROJECT_SHA = 'b39fc4adecfe82b4eef1ca13c76311ad188db003'
PROBES = dict(untrained_int8='p1h-sail-int8kv-3673897', untrained_bf16='p1h-sail-bf16-triton-3673893',
              A1='p1t-a1-int8kv-3677673', A2='p1t-a2-int8kv-3677492', A3='p1t-a3-int8kv-3677675',
              B1='p1t-b1-int8kv-3677491', B2='p1t-b2-int8kv-3677677', B3='p1t-b3-int8kv-3677679',
              C1='p1t-c1-int8kv-3688066', C2='p1t-c2-int8kv-3688084', C3='p1t-c3-int8kv-3688102')
WEIGHTS = {
    'untrained': {'model-00001-of-00002.safetensors': '169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5',
                  'model-00002-of-00002.safetensors': '912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9'},
    'C1': {'model.safetensors': 'dc5eac1757c5db0b681538ca8ecc72f9fa4de24a0c368dcf66762dc69d2ad4c4'},
    'C2': {'model.safetensors': '60e176509f4e8ad0f69c97843d46a9b6e5278b261f2b94d8800e968bd689750a'},
    'C3': {'model.safetensors': '1c27b0e44d7b959105946a04709717ee0b8323b1f1df42d316cc3f76278b1194'}}
EDGES = (64, 256, 1024, 4096)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def offsets(prompt, response):
    assert prompt and response
    return list(range(len(prompt), len(prompt) + len(response)))


def trainer_slice(prompt, response):
    """HF logits rows [start, stop) score the response: row j has seen tokens 0..j and predicts token j + 1."""
    assert prompt and response
    start = len(prompt) - 1
    return start, start + len(response)


def sums(rows, engine_key, trainer_key):
    result = {}
    for row in rows:
        buckets = result.setdefault(str(row['prompt_id']), {str(i): [0, 0, 0, 0] for i in range(4)})
        e, t = row[engine_key], row[trainer_key]
        assert len(e) == len(t) == len(row['response_token_ids'])
        for pos, (a, b) in enumerate(zip(e, t)):
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError('G5: non-finite score')
            if pos >= 4096:
                raise ValueError('response beyond fixed buckets')
            bucket = next(i for i, end in enumerate(EDGES) if pos < end)
            l = float(b) - float(a)
            v = buckets[str(bucket)]
            v[0] += 1
            v[1] += math.expm1(l) - l
            v[2] += abs(l)
            v[3] += l * l
    return result


def totals(per_prompt):
    out = [0, 0., 0., 0.]
    for bs in per_prompt.values():
        for v in bs.values():
            out = [x + y for x, y in zip(out, v)]
    return out


def means(per_prompt, legacy=False):
    n, k3, ab, l2 = totals(per_prompt)
    assert n
    result = {'tokens': n, 'k3_fix': k3 / n, 'mean_abs_l': ab / n, 'k2': l2 / n}
    if not legacy:
        result.update(mean_l2=l2 / n, k2=l2 / (2 * n))
    return result


def __getattr__(name):
    # Lazy import keeps --self-test pure Python. vLLM imports this FQCN in its worker.
    if name != 'ForceSavedTokens':
        raise AttributeError(name)
    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

    class ForceSavedTokens(AdapterLogitsProcessor):
        def is_argmax_invariant(self):
            return False

        def new_req_logits_processor(self, params):
            saved = params.extra_args['tk54_saved_tokens']

            def force(output_ids, logits):
                pos = len(output_ids)
                assert output_ids == saved[:pos], 'G5: decode prefix differs'
                token = saved[pos]
                # Sampler.forward computed raw_logprobs from the unconstrained
                # logits BEFORE applying this processor (pinned vLLM 0.29.0).
                logits.fill_(float('-inf'))
                logits[token] = 0
                return logits
            return force
    ForceSavedTokens.__module__ = __name__
    globals()[name] = ForceSavedTokens
    return ForceSavedTokens


def load_source(a):
    import pyarrow.parquet as pq
    text_name, folder = a.texts.split('=', 1)
    folder = Path(folder)
    meta = json.loads((folder / 'scored/config.json').read_text())
    source = folder / 'scored/scored.parquet'
    assert sha(source) == meta['scored_sha256'], 'source parquet hash mismatch'
    rows = pq.read_table(source).to_pylist()
    primary = json.loads((folder / 'analysis/summary.json').read_text())['configs'][0]['primary']
    field = {'full': 'trainer_logprobs_full', 'recorded': 'trainer_logprobs_recorded',
             'recomputed': 'trainer_logprobs_recomputed'}[primary]
    if getattr(a, 'corpus_mode', False):
        assert sha(source) == CORPUS_SHA256[text_name], 'TK-53 corpus hash mismatch'
    if a.first_prompts:
        ids = (list(dict.fromkeys(r['prompt_id'] for r in rows)) if getattr(a, 'corpus_mode', False)
               else sorted({r['prompt_id'] for r in rows}))[:a.first_prompts]
        rows = [r for r in rows if r['prompt_id'] in ids]
    if a.subset:
        members = set(tuple(x) for x in json.loads(Path(a.subset).read_text()))
        rows = [r for r in rows if (r['prompt_id'], r['sample_id']) in members]
        assert len(rows) == len(members), 'subset rows missing or duplicated'
    assert rows
    gen = meta['source_config']
    assert gen['temperature'] == 1 and gen['top_p'] == 1 and gen['top_k'] in (-1, 0)
    assert gen['max_num_seqs'] == 256 and gen['max_model_len'] == 6144 and gen['gpu_memory_utilization'] == .65
    for r in rows:
        assert len(r['response_token_ids']) == len(r['rollout_logprobs']) == len(r[field])
        assert r['prompt_token_ids'] and r['response_token_ids']
        r['recorded_trainer'] = r[field]
        r['score_offsets'] = offsets(r['prompt_token_ids'], r['response_token_ids'])
    return text_name, ordered_rows(rows, getattr(a, 'order', 'parquet')), meta, field


def provenance(a):
    name, model = a.scorer.split('=', 1)
    model = Path(model)
    expected = json.loads(a.expected_weights) if a.expected_weights else WEIGHTS[name]
    actual = {p.name: sha(p) for p in sorted(model.glob('*.safetensors'))}
    assert actual == expected, 'scorer weight SHA-256 mismatch'
    return {'scorer': name, 'folder': str(model), 'weights_sha256': actual,
            'tokenizer_config_sha256': {p.name: sha(p) for p in sorted(model.iterdir())
                                       if p.is_file() and (p.name.startswith('tokenizer') or p.name in
                                                           ('config.json', 'generation_config.json', 'chat_template.jinja'))}}


def engine(a):
    from vllm import LLM, SamplingParams
    import vllm
    assert vllm.__version__ == '0.29.0'
    _, rows, meta, _ = load_source(a)
    prov = provenance(a)
    gen = meta['source_config']
    if getattr(a, 'engine_input', None):
        import pyarrow.parquet as pq
        rows = ordered_rows(pq.read_table(a.engine_input).to_pylist(), a.order)
    kw = dict(model=prov['folder'], dtype='bfloat16', seed=gen['seed'],
              max_num_seqs=getattr(a, 'max_num_seqs', 256), max_model_len=6144, gpu_memory_utilization=.65,
              enable_prefix_caching=False, enable_chunked_prefill=True,
              max_num_batched_tokens=getattr(a, 'max_num_batched_tokens', 16384), attention_config={'backend': 'TRITON_ATTN'},
              kv_cache_dtype='int8_per_token_head' if a.cache == 'int8' else 'auto',
              logprobs_mode='raw_logprobs')
    if a.mode == 'decode':
        kw['logits_processors'] = ['score_fixed_text:ForceSavedTokens']
    llm = LLM(**kw)
    config = llm.llm_engine.vllm_config
    actual = {'attention_config': str(config.attention_config), 'kv_cache_dtype': config.cache_config.cache_dtype,
              'scheduler_config': str(config.scheduler_config)}
    print('ACTUAL_ENGINE', json.dumps(actual), flush=True)
    assert 'TRITON_ATTN' in str(config.attention_config.backend)
    assert config.cache_config.cache_dtype == kw['kv_cache_dtype']
    params, inputs = [], []
    for r in rows:
        p, t = r['prompt_token_ids'], r['response_token_ids']
        if a.mode == 'prefill':
            inputs.append({'prompt_token_ids': p + t})
            params.append(SamplingParams(temperature=1, top_p=1, top_k=-1, prompt_logprobs=0,
                                         max_tokens=1, detokenize=False))
        else:
            inputs.append({'prompt_token_ids': p})
            params.append(SamplingParams(temperature=0, logprobs=0, max_tokens=len(t),
                                         ignore_eos=True, detokenize=False,
                                         extra_args={'tk54_saved_tokens': t}))
    outputs = llm.generate(inputs, params)
    assert len(outputs) == len(rows), 'G5: missing request'
    for r, req in zip(rows, outputs):
        p, t = r['prompt_token_ids'], r['response_token_ids']
        assert list(req.prompt_token_ids) == (p + t if a.mode == 'prefill' else p), 'G5: prompt alignment'
        if a.mode == 'prefill':
            lps = req.prompt_logprobs
            assert len(lps) == len(p + t)
            vals = [float(lps[i][token].logprob) for i, token in zip(r['score_offsets'], t)]
        else:
            completion = req.outputs[0]
            assert list(completion.token_ids) == t, 'G5: response alignment'
            assert len(completion.logprobs) == len(t)
            vals = [float(lp[token].logprob) for lp, token in zip(completion.logprobs, t)]
        assert len(vals) == len(t) and all(math.isfinite(x) for x in vals)
        r['engine_logprobs'] = [f32(x) for x in vals]
        r['score_mask'] = [1] * len(t)
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist(rows), Path(a.out) / 'engine.parquet', compression='zstd')
    write(Path(a.out) / 'engine_config.json', {'arguments': kw, 'actual': actual, 'scorer_provenance': prov,
                                             'generator_provenance': meta, 'decode_method':
                                             'raw_logprobs before custom forcing processor; one saved token per decode step'})


def trainer(a):
    import torch
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM
    prov = provenance(a)
    rows = pq.read_table(a.trainer_input if getattr(a, 'trainer_input', None)
                         else Path(a.out) / 'engine.parquet').to_pylist()
    model = AutoModelForCausalLM.from_pretrained(prov['folder'], dtype=torch.bfloat16,
                                               attn_implementation='sdpa', local_files_only=True).cuda().eval()
    for r in rows:
        seq = r['prompt_token_ids'] + r['response_token_ids']
        ids = torch.tensor([seq], dtype=torch.long, device='cuda')
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            start, stop = trainer_slice(r['prompt_token_ids'], r['response_token_ids'])
            lp = logits[0, start:stop].float().log_softmax(-1)
            toks = torch.tensor(r['response_token_ids'], device='cuda')
            r['trainer_logprobs'] = lp.gather(-1, toks[:, None]).squeeze(-1).tolist()
        del logits, lp, ids
    pq.write_table(pa.Table.from_pylist(rows), Path(a.out) / 'scores.parquet', compression='zstd')


def finalize_alignment(rows, original):
    """G5: the scored rows match the source rows one for one, in the order the scoring used (parquet or reverse)."""
    assert len(rows) == len(original)
    alignment = ('prompt_id', 'sample_id', 'prompt_token_ids', 'response_token_ids', 'score_offsets')
    for r, src in zip(rows, original):
        assert all(r[k] == src[k] for k in alignment), 'G5: row or offsets differ'
        assert r['score_mask'] == [1] * len(src['response_token_ids']), 'G5: mask differs'


def finalize(a):
    import pyarrow.parquet as pq
    name, original, meta, field = load_source(a)
    rows = pq.read_table(Path(a.out) / 'scores.parquet').to_pylist()
    finalize_alignment(rows, original)
    pp = sums(rows, 'engine_logprobs', 'trainer_logprobs')
    recorded = sums(rows, 'rollout_logprobs', 'recorded_trainer')
    envelope = dict(scorer=a.scorer.split('=')[0], texts=name, cache=a.cache, mode=a.mode,
                    subset='g6' if a.subset else None, per_prompt=pp, recorded=recorded)
    envelope['pass'] = a.pass_number
    legacy = getattr(a, 'legacy_statistics', False)
    if not legacy:
        envelope['tails'] = tails(rows)
    write(Path(a.out) / 'per_prompt.json', envelope)
    average = lambda values: means(values, legacy=legacy)
    stats = average(pp)
    stats['position_buckets'] = {str(i): average({k: {str(i): v[str(i)]} for k, v in pp.items()})
                                 for i in range(4) if sum(v[str(i)][0] for v in pp.values())}
    stats['equal_prompt'] = {k: sum(average({p: b})[k] for p, b in pp.items()) / len(pp)
                             for k in (('k3_fix', 'mean_abs_l', 'k2') if legacy else
                                       ('k3_fix', 'mean_abs_l', 'mean_l2', 'k2'))}
    diffs, td, kd, tn = [], [], [], []
    for r in rows:
        for e, t, er, tr in zip(r['engine_logprobs'], r['trainer_logprobs'], r['rollout_logprobs'], r['recorded_trainer']):
            diffs.append(abs(e - er)); td.append(abs(t - tr))
            kd.append(abs((math.expm1(t - e) - (t - e)) - (math.expm1(tr - er) - (tr - er))))
            tn.append(math.expm1(t - er) - (t - er))
    stats.update(recorded=average(recorded), engine_mae=sum(diffs) / len(diffs), trainer_mae=sum(td) / len(td),
                 k3_contribution_mae=sum(kd) / len(kd), trainer_replayed_k3=sum(tn) / len(tn),
                 g5={'differences': 0, 'missing': 0, 'nonfinite': 0}, rows=len(rows),
                 trainer_field=field, input_parquet_sha256=meta['scored_sha256'],
                 outputs_sha256={p.name: sha(p) for p in Path(a.out).iterdir() if p.is_file()})
    write(Path(a.out) / 'summary.json', stats)
    print('SCORE_SUMMARY', json.dumps(stats), flush=True)


def self_test():
    row = dict(prompt_id=5, prompt_token_ids=[9, 8], response_token_ids=[1, 2, 3],
               e=[-1., -2., -3.], t=[-1.1, -1.7, -3.])
    assert offsets(row['prompt_token_ids'], row['response_token_ids']) == [2, 3, 4]
    shifted = [None, 0, -1, -2, -3]
    assert [shifted[i] for i in offsets([9, 8], [1, 2, 3])] == row['e']
    pp = sums([row], 'e', 't')
    expect = sum(math.expm1(l) - l for l in (-.1, .3, 0))
    assert abs(totals(pp)[1] - expect) < 1e-14
    assert pp['5']['1'] == [0, 0, 0, 0]
    long = dict(row, response_token_ids=[1] * 4096, e=[0.] * 4096, t=[.5] * 4096)
    assert [v[0] for v in sums([long], 'e', 't')['5'].values()] == [64, 192, 768, 3072]
    for bad in (float('nan'), float('inf')):
        try:
            sums([dict(row, e=[bad, 0, 0])], 'e', 't')
        except ValueError:
            pass
        else:
            raise AssertionError('nonfinite accepted')
    corpus_self_test()
    print('SELF_TEST_PASSED: float64 stable K3, response offsets, four buckets, zero buckets, nonfinite refusal')


def run_score(a):
    out = Path(a.out)
    out.mkdir(exist_ok=False, parents=True)
    common = [sys.executable, str(Path(__file__).resolve()), '--scorer', a.scorer, '--texts', a.texts,
              '--cache', a.cache, '--mode', a.mode, '--out', str(out), '--pass-number', str(a.pass_number)]
    for key in ('subset', 'expected_weights', 'first_prompts', 'order', 'max_num_seqs',
                'max_num_batched_tokens'):
        val = getattr(a, key, None)
        if val:
            common += ['--' + key.replace('_', '-'), str(val)]
    if getattr(a, 'legacy_statistics', False):
        common += ['--legacy-statistics']
    for stage in ('engine', 'trainer', 'finalize'):
        subprocess.run(common + ['--stage', stage], check=True)


def check_gate(checks, key, quantity, tolerance, passed):
    checks[key] = dict(quantity=quantity, tolerance=tolerance, passed=bool(passed))
    if not passed:
        raise RuntimeError('D24 gate failed: ' + key)


def replay_checks(checks, tag, out, bf16=False):
    stats = json.loads((out / 'summary.json').read_text())
    pp = json.loads((out / 'per_prompt.json').read_text())
    ref = stats['recorded']
    if not bf16:
        check_gate(checks, tag + '/G1_overall', stats['k3_fix'], {'reference': ref['k3_fix'], 'relative': .05},
                   abs(stats['k3_fix'] - ref['k3_fix']) <= .05 * ref['k3_fix'])
        for i in range(4):
            n = sum(b[str(i)][0] for b in pp['recorded'].values())
            if not n:
                continue
            new = sum(b[str(i)][1] for b in pp['per_prompt'].values()) / n
            old = sum(b[str(i)][1] for b in pp['recorded'].values()) / n
            check_gate(checks, tag + '/G1_bucket_' + str(i), new, {'reference': old, 'relative': .1}, abs(new - old) <= .1 * old)
    check_gate(checks, tag + '/G1_engine_mae', stats['engine_mae'], .1 * ref['mean_abs_l'], stats['engine_mae'] < .1 * ref['mean_abs_l'])
    check_gate(checks, tag + '/G1_token_k3_mae', stats['k3_contribution_mae'], .1 * ref['k3_fix'], stats['k3_contribution_mae'] <= .1 * ref['k3_fix'])
    check_gate(checks, tag + '/G2_trainer_mae', stats['trainer_mae'], 1e-4, stats['trainer_mae'] < 1e-4)
    check_gate(checks, tag + '/G2_k3', stats['trainer_replayed_k3'], {'reference': ref['k3_fix'], 'relative': .01},
               abs(stats['trainer_replayed_k3'] - ref['k3_fix']) <= .01 * ref['k3_fix'])
    if bf16:
        check_gate(checks, tag + '/G3', stats['k3_fix'], {'reference': 4.748e-4, 'relative': .1}, abs(stats['k3_fix'] - 4.748e-4) <= .1 * 4.748e-4)


def compare_modes(checks, tag, left, right):
    import pyarrow.parquet as pq
    a = json.loads((left / 'per_prompt.json').read_text())['per_prompt']
    b = json.loads((right / 'per_prompt.json').read_text())['per_prompt']
    av, bv = means(a), means(b)
    check_gate(checks, tag + '/G6_overall', av['k3_fix'], {'decode_reference': bv['k3_fix'], 'relative': .05},
               abs(av['k3_fix'] - bv['k3_fix']) <= .05 * bv['k3_fix'])
    for i in range(4):
        n = sum(v[str(i)][0] for v in b.values())
        old = sum(v[str(i)][1] for v in b.values()) / n if n else 0
        new = sum(v[str(i)][1] for v in a.values()) / n if n else 0
        check_gate(checks, tag + '/G6_bucket_' + str(i), {'tokens': n, 'prefill_k3': new, 'decode_k3': old},
                   {'coverage': '>0', 'relative': .1}, n > 0 and abs(new - old) <= .1 * old)
    lrows = pq.read_table(left / 'scores.parquet').to_pylist()
    rrows = pq.read_table(right / 'scores.parquet').to_pylist()
    assert len(lrows) == len(rrows)
    diff = []
    for l, r in zip(lrows, rrows):
        assert (l['prompt_id'], l['sample_id'], l['response_token_ids']) == (r['prompt_id'], r['sample_id'], r['response_token_ids'])
        diff.extend(abs(x - y) for x, y in zip(l['engine_logprobs'], r['engine_logprobs']))
    mae = sum(diff) / len(diff)
    check_gate(checks, tag + '/G6_mae', mae, .1 * bv['mean_abs_l'], mae < .1 * bv['mean_abs_l'])


def protocol(a):
    root = Path(a.out)
    root.mkdir(exist_ok=True, parents=True)
    checks = {}
    report = {'checks': checks, 'part': a.part, 'project_git_sha': PROJECT_SHA}

    def score(scorer, texts, cache='int8', mode='prefill', pass_number=1, subset=None):
        model = SNAPSHOT if scorer == 'untrained' else BASE / 'models' / ('tk51-' + scorer)
        label = f'{scorer}-{texts}-{cache}-{mode}-pass{pass_number}' + ('-g6' if subset else '')
        folder = root / label
        args = argparse.Namespace(scorer=scorer + '=' + str(model), texts=texts + '=' + str(BASE / 'results/phase1' / PROBES[texts]),
                                  cache=cache, mode=mode, out=str(folder), pass_number=pass_number,
                                  subset=str(subset) if subset else None, expected_weights=None,
                                  first_prompts=16 if a.part == 'smoke' else 0)
        run_score(args)
        stats = json.loads((folder / 'summary.json').read_text())
        check_gate(checks, label + '/G5', stats['g5'], 'all zero', all(v == 0 for v in stats['g5'].values()))
        write(root / 'gates.json', report)
        return folder

    try:
        scorers = ['untrained'] if a.part == 'smoke' else ['untrained', 'C1', 'C2', 'C3']
        for scorer in scorers:
            own = 'untrained_int8' if scorer == 'untrained' else scorer
            first = score(scorer, own)
            replay_checks(checks, scorer, first)
            bf = score(scorer, own, cache='bf16')
            if a.part == 'smoke':
                for cache, pf in [('int8', first), ('bf16', bf)]:
                    de = score(scorer, own, cache=cache, mode='decode')
                    compare_modes(checks, scorer + '/' + cache, pf, de)
            else:
                for cache, pf in [('int8', first), ('bf16', bf)]:
                    second = score(scorer, own, cache=cache, pass_number=2)
                    k = json.loads((pf / 'summary.json').read_text())['k3_fix']
                    k2 = json.loads((second / 'summary.json').read_text())['k3_fix']
                    check_gate(checks, scorer + '/' + cache + '/G4', k2, {'reference': k, 'relative': .02}, abs(k2 - k) <= .02 * k)
        if a.part == 'gates':
            bf = score('untrained', 'untrained_bf16', cache='bf16')
            replay_checks(checks, 'untrained_bf16', bf, bf16=True)
            for text in ['A1', 'A2', 'A3', 'B1', 'B2', 'B3']:
                import pyarrow.parquet as pq
                rows = pq.read_table(BASE / 'results/phase1' / PROBES[text] / 'scored/scored.parquet', columns=['prompt_id', 'sample_id']).to_pylist()
                chosen = sorted(rows, key=lambda r: hashlib.sha256(f"{text}|{r['prompt_id']}|{r['sample_id']}".encode()).digest())[:64]
                subset = root / (text + '-g6-subset.json')
                write(subset, [[r['prompt_id'], r['sample_id']] for r in chosen])
                for scorer in scorers:
                    pf = score(scorer, text, subset=subset)
                    de = score(scorer, text, mode='decode', subset=subset)
                    compare_modes(checks, scorer + '/' + text, pf, de)
        report['passed'] = all(c['passed'] for c in checks.values())
        write(root / 'gates.json', report)
        print('GATES', json.dumps(report), flush=True)
        if not report['passed']:
            raise RuntimeError('D24 gate failed; no tolerance changed')
    except Exception as exc:
        report['passed'] = False
        report['error'] = str(exc)
        write(root / 'gates.json', report)
        raise


def diagnostic_buckets(rows):
    result = {}
    for bucket in range(4):
        lo = 0 if bucket == 0 else EDGES[bucket - 1]
        hi = EDGES[bucket]
        n, sk3, sab, sl2, recorded_k3, engine_error, contribution_error = 0, 0., 0., 0., 0., 0., 0.
        for row in rows:
            for e, t, er, tr in zip(row['engine_logprobs'][lo:hi], row['trainer_logprobs'][lo:hi],
                                    row['rollout_logprobs'][lo:hi], row['recorded_trainer'][lo:hi]):
                l, lr = float(t) - float(e), float(tr) - float(er)
                k, kr = math.expm1(l) - l, math.expm1(lr) - lr
                n += 1
                sk3 += k
                sab += abs(l)
                sl2 += l * l
                recorded_k3 += kr
                engine_error += abs(float(e) - float(er))
                contribution_error += abs(k - kr)
        result[str(bucket)] = dict(tokens=n, k3_fix=sk3 / n if n else None,
                                   mean_abs_l=sab / n if n else None, k2=sl2 / n if n else None,
                                   recorded_k3=recorded_k3 / n if n else None,
                                   engine_mae=engine_error / n if n else None,
                                   k3_contribution_mae=contribution_error / n if n else None)
    return result


def diagnose(a):
    """D24 diagnostic: own texts only; quantities are descriptive, with no gates."""
    import pyarrow.parquet as pq
    root = Path(a.out)
    root.mkdir(exist_ok=True, parents=True)
    report = {'part': 'diagnose', 'gating': False, 'scorings': {}, 'pairs': {}}
    specs = [
        ('a', 'untrained', 'untrained_int8', 'int8', 'prefill', 1),
        ('b', 'untrained', 'untrained_int8', 'int8', 'prefill', 2),
        ('c', 'untrained', 'untrained_int8', 'int8', 'decode', 1),
        ('d', 'untrained', 'untrained_bf16', 'bf16', 'prefill', 1),
        ('e', 'untrained', 'untrained_bf16', 'bf16', 'decode', 1),
        ('f', 'C1', 'C1', 'int8', 'prefill', 1),
        ('g', 'C1', 'C1', 'int8', 'decode', 1),
    ]
    folders = {}
    try:
        for label, scorer, texts, cache, mode, pass_number in specs:
            model = SNAPSHOT if scorer == 'untrained' else BASE / 'models' / ('tk51-' + scorer)
            folder = root / f'{label}-{scorer}-{texts}-{cache}-{mode}-pass{pass_number}'
            args = argparse.Namespace(scorer=scorer + '=' + str(model),
                                      texts=texts + '=' + str(BASE / 'results/phase1' / PROBES[texts]),
                                      cache=cache, mode=mode, out=str(folder), pass_number=pass_number,
                                      subset=None, expected_weights=None, first_prompts=0, legacy_statistics=True)
            _, rows, _, _ = load_source(args)
            assert len(rows) == 1024 and len({r['prompt_id'] for r in rows}) == 256
            run_score(args)  # each engine stage is a new process, including pass b
            summary = json.loads((folder / 'summary.json').read_text())
            summary['diagnostic_buckets'] = diagnostic_buckets(pq.read_table(folder / 'scores.parquet').to_pylist())
            report['scorings'][label] = dict(scorer=scorer, texts=texts, cache=cache, mode=mode,
                                              pass_number=pass_number, prompts=256, rows=1024,
                                              folder=str(folder), summary=summary)
            folders[label] = folder
            write(root / 'diagnose.json', report)
            print('DIAGNOSE_SCORING', label, json.dumps(report['scorings'][label]), flush=True)
        for left, right in [('a', 'b'), ('a', 'c'), ('d', 'e'), ('f', 'g')]:
            lrows = pq.read_table(folders[left] / 'scores.parquet').to_pylist()
            rrows = pq.read_table(folders[right] / 'scores.parquet').to_pylist()
            assert len(lrows) == len(rrows)
            total, n = 0.0, 0
            for lrow, rrow in zip(lrows, rrows):
                for key in ('prompt_id', 'sample_id', 'prompt_token_ids', 'response_token_ids',
                            'score_offsets', 'score_mask'):
                    assert lrow[key] == rrow[key], 'diagnostic pair alignment differs'
                lp, rp = lrow['engine_logprobs'], rrow['engine_logprobs']
                assert len(lp) == len(rp)
                total += sum(abs(float(x) - float(y)) for x, y in zip(lp, rp))
                n += len(lp)
            lk = report['scorings'][left]['summary']['k3_fix']
            rk = report['scorings'][right]['summary']['k3_fix']
            pair = dict(left=left, right=right, tokens=n, engine_logprob_mae=total / n,
                        left_k3_fix=lk, right_k3_fix=rk, ratio_left_over_right=lk / rk if rk else None)
            report['pairs'][left + ',' + right] = pair
            write(root / 'diagnose.json', report)
            print('DIAGNOSE_PAIR', json.dumps(pair), flush=True)
        report['completed'] = True
        write(root / 'diagnose.json', report)
    except Exception as exc:
        report['error'] = str(exc)
        write(root / 'diagnose.json', report)
        raise


# TK-53's recorded parquets; the source order is part of D25's protocol.
CORPUS = ('untrained_int8', 'A1', 'A2', 'A3', 'B1', 'B2', 'B3')
CORPUS_SHA256 = {
    'untrained_int8': 'c875376f3efed58d57a0dca4cc1ba03f4765decc72510df214c26ceec492a422',
    'A1': 'ebe483b41da2de55edf63665e70c6f071b570c6aace04434bd7b90458d97757b',
    'A2': '530a07d986d03fa41910253619e95eef01117dded86acd2804119c20e5152245',
    'A3': '69b1a540362f8885e5b0346e8ca9d1fcb462267cef8240759739751d15b7cf1a',
    'B1': '3b9a013d0516d3181749aa8fe7af507f750c5c94602353c57357fa87b7a11bbb',
    'B2': 'eb9c6064061f6a723c93933cb67e5a22c3db5144d56b88a4769c9c3e70052bc8',
    'B3': 'bfd1e2c0366d7e2d77409295b832327b442bd30186f53b20ebca16aeea58e933'}


def ordered_rows(rows, order):
    assert order in ('parquet', 'reverse')
    return list(rows) if order == 'parquet' else list(reversed(rows))


def tails(rows):
    values = [float(t) - float(e) for r in rows
              for t, e in zip(r['trainer_logprobs'], r['engine_logprobs'])]
    assert values and all(math.isfinite(x) for x in values), 'G5: nonfinite tails'
    return dict(n_gt5=sum(x > 5 for x in values), n_lt_minus5=sum(x < -5 for x in values),
                min_l=min(values), max_l=max(values), sum_l2_abs_gt5=sum(x * x for x in values if abs(x) > 5))


def validation_members(source, rows, count=64):
    keys = [(r['prompt_id'], r['sample_id']) for r in rows]
    assert len(keys) == len(set(keys)) and len(keys) >= count
    return sorted(keys, key=lambda key: hashlib.sha256(f'{source}|{key[0]}|{key[1]}'.encode()).digest())[:count]


def choose_rows(rows, members):
    members = set(map(tuple, members))
    selected = [r for r in rows if (r['prompt_id'], r['sample_id']) in members]
    assert len(selected) == len(members), 'G5: subset missing/duplicate rows'
    return selected  # keep parquet order, NOT hash rank


def bucket_coverage(rows):
    return {str(i): sum(max(0, min(len(r['response_token_ids']), hi) - lo) for r in rows)
            for i, (lo, hi) in enumerate(zip((0,) + EDGES[:-1], EDGES))}


def compare_repetition(primary, repeated):
    """V1: same answer/token alignment; exact engine repetition OR mean |l| within 1%."""
    keyed = lambda rows: {(r['prompt_id'], r['sample_id']): r for r in rows}
    left, right = keyed(primary), keyed(repeated)
    assert len(left) == len(primary) and len(right) == len(repeated) and left.keys() == right.keys(), 'G5: V1 keys'
    identical, error, n = True, 0., 0
    for key, r in right.items():
        l = left[key]
        for field in ('prompt_token_ids', 'response_token_ids', 'score_offsets', 'score_mask', 'trainer_logprobs'):
            assert l[field] == r[field], 'G5: V1 alignment/trainer differs'
        assert len(l['engine_logprobs']) == len(r['engine_logprobs']) == len(r['response_token_ids'])
        identical &= l['engine_logprobs'] == r['engine_logprobs']
        error += sum(abs(float(x) - float(y)) for x, y in zip(l['engine_logprobs'], r['engine_logprobs']))
        n += len(r['response_token_ids'])
    a = means(sums(primary, 'engine_logprobs', 'trainer_logprobs'))
    b = means(sums(repeated, 'engine_logprobs', 'trainer_logprobs'))
    within = abs(b['mean_abs_l'] - a['mean_abs_l']) <= .01 * a['mean_abs_l']
    return dict(identical_token_by_token=identical, engine_logprob_mae=error / n,
                primary=a, repeat=b, mean_abs_l_ratio=b['mean_abs_l'] / a['mean_abs_l'] if a['mean_abs_l'] else None,
                tolerance_relative=.01, passed=bool(identical or within))


def require_g2_choice(a):
    """G2 is never skipped silently: a full --checks v123 job names its F8 probe or says --no-own-probe."""
    assert not (a.own_probe and a.no_own_probe), '--own-probe and --no-own-probe exclude each other'
    assert a.checks != 'v123' or a.corpus_smoke or a.own_probe or a.no_own_probe, \
        'G2: --checks v123 needs --own-probe DIR, or --no-own-probe to skip G2 explicitly'


def corpus_self_test():
    row = dict(prompt_id=0, sample_id=0, response_token_ids=list(range(5)),
               engine_logprobs=[-10.] * 5, trainer_logprobs=[-16., -15., -10., -5., -4.])
    assert tails([row]) == dict(n_gt5=1, n_lt_minus5=1, min_l=-6., max_l=6., sum_l2_abs_gt5=72.)
    stats = means(sums([row], 'engine_logprobs', 'trainer_logprobs'))
    assert stats['mean_l2'] == 122 / 5 and stats['k2'] == 122 / 10
    assert means(sums([row], 'engine_logprobs', 'trainer_logprobs'), legacy=True)['k2'] == 122 / 5
    fixture = [dict(prompt_id=i, sample_id=0) for i in range(10)]
    expected = [(4, 0), (5, 0), (0, 0)]
    # Literal fixture is checked against the SHA-256 ranking, not prompt order.
    assert validation_members('fixture', fixture, 3) == expected
    assert validation_members('fixture', fixture[::-1], 3) == expected
    assert [r['prompt_id'] for r in choose_rows(fixture, expected)] == [0, 4, 5]
    assert ordered_rows([1, 2, 3], 'reverse') == [3, 2, 1]
    assert ordered_rows([1, 2, 3], 'parquet') == [1, 2, 3]
    aligned = dict(row, prompt_token_ids=[7], score_offsets=[1, 2, 3, 4, 5], score_mask=[1] * 5)
    assert compare_repetition([aligned], [dict(aligned)])['passed']
    bad = dict(aligned, engine_logprobs=[-20.] * 5)
    assert not compare_repetition([aligned], [bad])['passed']
    # V1's second branch: not identical, but the mean |l| within 1% (21.99/5 against 22/5); 21.7/5 is 1.4% off.
    near = compare_repetition([aligned], [dict(aligned, engine_logprobs=[-10.01] + [-10.] * 4)])
    assert near['passed'] and not near['identical_token_by_token']
    assert abs(near['mean_abs_l_ratio'] - 21.99 / 22) < 1e-12
    off = compare_repetition([aligned], [dict(aligned, engine_logprobs=[-10.3] + [-10.] * 4)])
    assert not off['passed'] and not off['identical_token_by_token']
    # Position-bucket coverage, literally and against the token counts sums() puts in each bucket.
    covered = [dict(prompt_id=i, response_token_ids=[0] * n, e=[0.] * n, t=[0.] * n)
               for i, n in enumerate((10, 300, 4096))]
    assert bucket_coverage(covered) == {'0': 138, '1': 384, '2': 812, '3': 3072}
    counts = sums(covered, 'e', 't')
    assert bucket_coverage(covered) == {str(i): sum(v[str(i)][0] for v in counts.values()) for i in range(4)}
    # Trainer slice: a causal LM's logits row j depends on tokens 0..j only (here a bigram table) and predicts j + 1.
    prompt, response = [9, 8], [1, 2, 3]
    bigram = {9: 8, 8: 1, 1: 2, 2: 3, 3: 0}
    logits = [[0. if t == bigram[s] else -50. for t in range(10)] for s in prompt + response]
    start, stop = trainer_slice(prompt, response)
    assert (start, stop) == (1, 4)
    assert [logits[j][t] for j, t in zip(range(start, stop), response)] == [0.] * 3
    assert [logits[j][t] for j, t in zip(range(start + 1, stop + 1), response)] != [0.] * 3  # one row late
    assert [j + 1 for j in range(start, stop)] == offsets(prompt, response)  # the engine's prompt_logprobs rows

    # Finalize under V3's reverse order: the engine scores the whole corpus reversed, so each source's rows must
    # match load_source(order='reverse'); matched against the parquet order they are refused.
    def source_rows(name, prompts):
        return [dict(prompt_id=p, sample_id=s, prompt_token_ids=[7, p], response_token_ids=[p, s, 5],
                     score_offsets=offsets([7, p], [p, s, 5]), corpus_source=name)
                for p in range(prompts) for s in range(2)]
    sources = {'S1': source_rows('S1', 3), 'S2': source_rows('S2', 2)}
    engine_rows = [dict(r, score_mask=[1] * 3) for r in ordered_rows(sources['S1'] + sources['S2'], 'reverse')]
    for name in ('S2', 'S1'):
        scored = [r for r in engine_rows if r['corpus_source'] == name]
        finalize_alignment(scored, ordered_rows(sources[name], 'reverse'))
        try:
            finalize_alignment(scored, ordered_rows(sources[name], 'parquet'))
        except AssertionError as exc:
            assert str(exc) == 'G5: row or offsets differ'
        else:
            raise AssertionError('reversed rows accepted against the parquet order')
    # G2 is never skipped silently: corpus() refuses a full v123 job with neither --own-probe nor --no-own-probe,
    # before it imports, creates or scores anything.
    import tempfile

    def job(**kw):
        values = dict(checks='v123', corpus_smoke=False, own_probe=None, no_own_probe=False)
        values.update(kw)
        return argparse.Namespace(**values)
    for fine in (job(own_probe='/f8'), job(no_own_probe=True), job(corpus_smoke=True), job(checks='none')):
        require_g2_choice(fine)
    for refused in (job(), job(own_probe='/f8', no_own_probe=True)):
        try:
            require_g2_choice(refused)
        except AssertionError:
            pass
        else:
            raise AssertionError('G2 choice not enforced')
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'run'
        try:
            corpus(job(out=str(out)))
        except AssertionError as exc:
            assert str(exc).startswith('G2:')
        else:
            raise AssertionError('corpus() accepted a v123 job without a G2 choice')
        assert not out.exists()
    print('CORPUS_SELF_TEST_PASSED: strict tails, mean_l2/2, legacy k2, SHA subset, parquet/reverse order, '
          'V1 exact/within 1%/failure, bucket coverage, trainer slice, reverse-order finalize alignment, G2 choice required')


def corpus(a):
    """One HF trainer pass per source; fresh engine per main/validation/path/batching pass."""
    require_g2_choice(a)  # before any import, file or scoring
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = Path(a.out)
    root.mkdir(exist_ok=True, parents=True)
    assert not (root / 'corpus.json').exists(), 'corpus index already exists; no resume'
    assert a.order == 'parquet' and a.max_num_seqs == 256 and a.max_num_batched_tokens == 16384, 'main must use frozen defaults'
    provenance_record = provenance(a)
    report = dict(part='corpus', scorer=a.scorer, project_git_sha=os.environ.get('PROJECT_GIT_SHA'),
                  scorer_provenance=provenance_record, source_order=list(CORPUS),
                  smoke=a.corpus_smoke, checks_requested=a.checks, outputs={}, V1={}, G5={},
                  G2=dict(status='not_requested', reason=a.own_probe_note, no_own_probe=a.no_own_probe),
                  validation={}, files={}, completed=False)
    source_args, source_meta, source_rows, subsets = {}, {}, {}, {}
    script = str(Path(__file__).resolve())

    def save_index():
        # Only scorer-owned files are immutable here. The wrapper's live log,
        # end_time, exit_code and index sidecar finish after this process exits.
        owned_dirs = ('trainer', 'engine_passes') + tuple(report['outputs'])
        paths = [root / name for name in ('corpus_input.parquet', 'validation_input.parquet')]
        for name in owned_dirs:
            directory = root / name
            if directory.exists():
                paths.extend(p for p in directory.rglob('*') if p.is_file())
        report['files'] = {str(p.relative_to(root)): sha(p) for p in sorted(set(paths)) if p.is_file()}
        report['file_index_scope'] = 'every scorer-owned file except corpus.json itself; wrapper metadata/logs excluded'
        write(root / 'corpus.json', report)

    def clean(row, source):
        fields = ('prompt_id', 'sample_id', 'prompt_token_ids', 'response_token_ids',
                  'rollout_logprobs', 'recorded_trainer', 'score_offsets')
        result = {k: row[k] for k in fields}
        result['corpus_source'] = source
        assert all(math.isfinite(x) for k in ('rollout_logprobs', 'recorded_trainer') for x in result[k]), 'G5: source nonfinite'
        return result

    try:
        for source in CORPUS:
            args = argparse.Namespace(texts=source + '=' + str(BASE / 'results/phase1' / PROBES[source]),
                                      first_prompts=16 if a.corpus_smoke else 0, subset=None,
                                      order='parquet', corpus_mode=True)
            _, rows, meta, _ = load_source(args)
            assert meta['source_config']['seed'] == 42
            source_args[source], source_meta[source] = args, meta
            source_rows[source] = [clean(r, source) for r in rows]
            subsets[source] = validation_members(source, rows, 8 if a.corpus_smoke else 64)
            report['validation'][source] = dict(members=subsets[source],
                candidate_prompts=len({r['prompt_id'] for r in rows}),
                coverage=bucket_coverage(choose_rows(rows, subsets[source])),
                parquet_sha256=meta['scored_sha256'])
        trainer_dir = root / 'trainer'
        trainer_dir.mkdir()
        inputs = [r for source in CORPUS for r in source_rows[source]]
        if a.own_probe:
            own_args = argparse.Namespace(texts=provenance_record['scorer'] + '=' + a.own_probe,
                                          first_prompts=0, subset=None, order='parquet')
            _, own_rows, own_meta, _ = load_source(own_args)
            own_members = validation_members(provenance_record['scorer'], own_rows)
            own_rows = choose_rows(own_rows, own_members)
            inputs += [clean(r, '__own_probe') for r in own_rows]
            report['G2'] = dict(status='pending', folder=a.own_probe, members=own_members,
                                coverage=bucket_coverage(own_rows), parquet_sha256=own_meta['scored_sha256'])
        trainer_input = trainer_dir / 'input.parquet'
        pq.write_table(pa.Table.from_pylist(inputs), trainer_input, compression='zstd')
        # Trainer side once for each selected source, reused byte for byte for all caches/passes.
        subprocess.run([sys.executable, script, '--stage', 'trainer', '--scorer', a.scorer,
                        '--expected-weights', a.expected_weights, '--trainer-input', str(trainer_input),
                        '--out', str(trainer_dir)], check=True)
        trained = pq.read_table(trainer_dir / 'scores.parquet').to_pylist()
        assert len(trained) == len(inputs), 'G5: trainer row count'
        for r, src in zip(trained, inputs):
            assert all(r[k] == src[k] for k in src), 'G5: trainer alignment'
            assert len(r['trainer_logprobs']) == len(r['response_token_ids'])
            assert all(math.isfinite(x) for x in r['trainer_logprobs']), 'G5: trainer nonfinite'
        if a.own_probe:
            own = [r for r in trained if r['corpus_source'] == '__own_probe']
            error = sum(abs(float(t) - float(ref)) for r in own
                        for t, ref in zip(r['trainer_logprobs'], r['recorded_trainer']))
            count = sum(len(r['response_token_ids']) for r in own)
            mae = error / count
            report['G2'].update(status='checked', tokens=count, trainer_mae=mae,
                                tolerance=1e-4, passed=mae < 1e-4)
            print('G2', json.dumps(report['G2']), flush=True)
            save_index()
            assert report['G2']['passed'], 'G2: trainer MAE not below 1e-4'
        else:
            print('G2', json.dumps(report['G2']), flush=True)
        trained = [r for r in trained if r['corpus_source'] != '__own_probe']
        grouped = {source: [r for r in trained if r['corpus_source'] == source] for source in CORPUS}
        all_input = root / 'corpus_input.parquet'
        subset_input = root / 'validation_input.parquet'
        pq.write_table(pa.Table.from_pylist(trained), all_input, compression='zstd')
        selected = [r for source in CORPUS for r in choose_rows(grouped[source], subsets[source])]
        pq.write_table(pa.Table.from_pylist(selected), subset_input, compression='zstd')
        passes = root / 'engine_passes'
        passes.mkdir()

        def score(key, cache, mode='prefill', validation=False, repeat=False, reverse=False):
            folder = passes / key
            folder.mkdir()
            engine_input = subset_input if validation else all_input
            source = CORPUS[0]
            common = [sys.executable, script, '--scorer', a.scorer, '--expected-weights', a.expected_weights,
                      '--texts', source_args[source].texts, '--out', str(folder), '--cache', cache,
                      '--mode', mode, '--engine-input', str(engine_input), '--order', 'reverse' if reverse else 'parquet',
                      '--max-num-seqs', '128' if reverse else '256',
                      '--max-num-batched-tokens', '8192' if reverse else '16384']
            subprocess.run(common + ['--stage', 'engine'], check=True)
            scored = pq.read_table(folder / 'engine.parquet').to_pylist()
            intended = ordered_rows(selected if validation else trained, 'reverse' if reverse else 'parquet')
            assert len(scored) == len(intended), 'G5: corpus row count'
            for r, src in zip(scored, intended):
                assert all(r[k] == src[k] for k in src), 'G5: corpus engine alignment'
                assert r['score_mask'] == [1] * len(r['response_token_ids']), 'G5: corpus mask'
            report['outputs'][key] = {}
            engine_config = json.loads((folder / 'engine_config.json').read_text())
            report['G5'][key] = {}
            for source in (reversed(CORPUS) if reverse else CORPUS):
                rows = [r for r in scored if r['corpus_source'] == source]
                out = root / key / source
                out.mkdir(parents=True)
                pq.write_table(pa.Table.from_pylist(rows), out / 'scores.parquet', compression='zstd')
                write(out / 'engine_config.json', dict(engine_config, generator_provenance=source_meta[source],
                                                      corpus_source=source, order='reverse' if reverse else 'parquet'))
                subset = None
                if validation:
                    subset = out / 'subset.json'
                    write(subset, subsets[source])
                finalize_args = argparse.Namespace(texts=source_args[source].texts,
                    first_prompts=16 if a.corpus_smoke else 0, subset=str(subset) if subset else None,
                    order='reverse' if reverse else 'parquet', corpus_mode=True, scorer=a.scorer,
                    cache=cache, mode=mode, pass_number=2 if repeat else 1, out=str(out))
                finalize(finalize_args)
                # TK-57's validation subset is not TK-54's g6 subset.
                envelope_path = out / 'per_prompt.json'
                envelope = json.loads(envelope_path.read_text())
                envelope['subset'] = 'validation' if validation else None
                write(envelope_path, envelope)
                stats_path = out / 'summary.json'
                stats = json.loads(stats_path.read_text())
                stats['outputs_sha256']['per_prompt.json'] = sha(envelope_path)
                write(stats_path, stats)
                report['outputs'][key][source] = {name: str((out / name).relative_to(root))
                    for name in ('per_prompt.json', 'summary.json', 'engine_config.json', 'scores.parquet')}
                report['G5'][key][source] = stats['g5']
                assert all(value == 0 for value in stats['g5'].values()), 'G5 failed'
                print('CORPUS_SCORE', key, source, json.dumps(stats), flush=True)
            save_index()
            return scored

        caches = ('int8',) if a.corpus_smoke else ('int8', 'bf16')
        main = {cache: score(cache, cache) for cache in caches}
        if a.checks == 'v123' or a.corpus_smoke:
            v1_failed = []
            for cache in caches:
                second = score(cache + '_repeat', cache, validation=True, repeat=True)
                report['V1'][cache] = {}
                for source in CORPUS:
                    primary = choose_rows([r for r in main[cache] if r['corpus_source'] == source], subsets[source])
                    repeated = [r for r in second if r['corpus_source'] == source]
                    result = compare_repetition(primary, repeated)
                    report['V1'][cache][source] = result
                    print('V1', cache, source, json.dumps(result), flush=True)
                    save_index()
                    if not result['passed']:
                        v1_failed.append(cache + '/' + source)
            # D25 reports every quantity: all sources in every cache are recorded before a V1 failure stops the job.
            assert not v1_failed, 'V1 failed: ' + ', '.join(v1_failed)
            if not a.corpus_smoke:
                score('int8_decode', 'int8', mode='decode')
                score('bf16_decode', 'bf16', mode='decode', validation=True)
                score('int8_alt', 'int8', reverse=True)
        report['completed'] = True
        save_index()
        print('CORPUS_COMPLETED', str(root / 'corpus.json'), flush=True)
    except Exception as exc:
        report['error'] = str(exc)
        save_index()
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--part', choices=['smoke', 'gates', 'diagnose', 'corpus'])
    p.add_argument('--scorer', help='NAME=MODEL_DIR')
    p.add_argument('--expected-weights', help='JSON mapping weight filenames to expected SHA-256')
    p.add_argument('--texts', help='NAME=PROBE_FOLDER')
    p.add_argument('--cache', choices=['int8', 'bf16'], default='int8')
    p.add_argument('--mode', choices=['prefill', 'decode'], default='prefill')
    p.add_argument('--subset')
    p.add_argument('--first-prompts', type=int, default=0)
    p.add_argument('--pass-number', type=int, choices=[1, 2], default=1)
    p.add_argument('--order', choices=['parquet', 'reverse'], default='parquet')
    p.add_argument('--max-num-seqs', type=int, default=256)
    p.add_argument('--max-num-batched-tokens', type=int, default=16384)
    p.add_argument('--checks', choices=['none', 'v123'], default='none')
    p.add_argument('--own-probe')
    p.add_argument('--no-own-probe', action='store_true', help='skip G2 explicitly (a full --checks v123 job needs this or --own-probe)')
    p.add_argument('--own-probe-note', default='not requested')
    p.add_argument('--corpus-smoke', action='store_true')
    p.add_argument('--corpus-mode', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--legacy-statistics', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--trainer-input', help=argparse.SUPPRESS)
    p.add_argument('--engine-input', help=argparse.SUPPRESS)
    p.add_argument('--out')
    p.add_argument('--stage', choices=['engine', 'trainer', 'finalize'])
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.part == 'corpus':
        if not (a.scorer and a.expected_weights and a.out):
            p.error('corpus requires --scorer, --expected-weights and --out')
        corpus(a)
    elif a.part == 'diagnose':
        diagnose(a)
    elif a.part:
        protocol(a)
    elif a.stage:
        {'engine': engine, 'trainer': trainer, 'finalize': finalize}[a.stage](a)
    else:
        if not (a.scorer and a.texts and a.out):
            p.error('--scorer, --texts, --out are required')
        run_score(a)


if __name__ == '__main__':
    main()
