#!/usr/bin/env python3
"""TK-49 fixed-text thinking-direction and per-token/head int8 KV probe.

Teacher forcing only, no training. Writer follows vLLM 0.29.0 exactly.
Both caches use FP32 scores from BF16 operands and FP32 softmax. For int8,
integer codes stay unscaled BF16 operands: K scales multiply FP32 scores;
V scales multiply probabilities before their BF16 cast for the value product.
Residual sums use FP32 and pool by response-token count. Bootstrap: 1,000
resamples of problems, stratified by cross-fit half (seed 20261015). Head
masses average response positions within a text, then average texts equally.
No scientific verdict is evaluated. hidden_states[28] is after final RMSNorm,
not the raw last-layer residual stream. See outputs for provenance/conventions.
"""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

SEED = 20261015
BASE = Path('/home/USER/mismatch-lab')
SCRATCH = Path('/disk/scratch/USER/mismatch-lab')
PINNED_SNAPSHOT_COMMIT = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
NAMED_HEADS = [('L19H13', 19, 13), ('L16H9', 16, 9), ('L20H15', 20, 15)]

EXPECTED_INPUTS = {
    'predictions': '6bfde3e436c6de37993229bce303ae9dc73d5b7933875fa3d0dbc06d67167046',
    'validation': '11e460185dcd46c44f4bae54b0f4573bd9056142c1659aeca1ddbaecbfbb52cb',
}
EXPECTED_WEIGHTS = {
    'A1': 'aa0c56d1cb6c800f6122e7a2251c3121dff6579ce7c7a720bfed0205e773934d',
    'A2': '3b0005a6bb445d1cf76cb7788b4cb6d730a2ca99bd45edd9f9f61867b1eb4901',
    'A3': '9d6dbf570a1dbc0edea3970d1aa40ef4577b06d96e6e951a25e3293f7a21f48d',
    'B1': 'd8a5b086f0fcd0e0c09b1181956764d1840f2b59f2dc6b3498e4ec71dcc20205',
    'B2': 'e8f7da7a006f2c639a921b580efc398a5db28f27fe0e0f40765f764c470961cc',
    'B3': '3a270dd6879a35f9b9f07732ae48357565483302c87c9b03bcbe3bbd173f8258',
}
CONVENTIONS = ('hidden_states[0] embeddings; [14] primary decoder output; '
               'hidden_states[28] after final RMSNorm; FP32 response-token sums; '
               'even-v/odd-delta and swapped; 1,000 resamples of problems, '
               'stratified by cross-fit half; zero direction gives null; '
               'head mass averaged over response positions then equally over texts')
ARITHMETIC_NOTE = ('vLLM read order: FP32 scores from BF16 operands, K scale '
                   'on scores, FP32 softmax, V scale on P before BF16 cast; '
                   'normalised P is rounded here, unnormalised P is rounded '
                   'and divided by L in vLLM; FP32 summation order may differ.')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def quantize_dequantize(x):
    """Input [batch, KV-head, token, dim]; independent scale on last axis.

    Writer: FP32 max(abs(x))/127, floor 1e-6, reciprocal multiply,
    add +/-0.5, clamp [-128,127], int8 conversion truncates toward zero.
    Scales remain FP32. Return explicit dequantized operands in input dtype.
    """
    import torch
    f = x.float()
    scale = (f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6)
    scaled = f * scale.reciprocal()
    q = torch.where(scaled >= 0, scaled + 0.5, scaled - 0.5)
    q = q.clamp(-128, 127).to(torch.int8)
    return (q.float() * scale).to(x.dtype), q, scale


def attention_forward(module, query, key, value, attention_mask, scaling,
                      dropout=0.0, **kwargs):
    """vLLM read order for BF16 and int8; writer untouched; FP32 head mass."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv
    context = module._tk49_context
    assert not module.training and dropout == 0.0
    assert query.shape[-2] == key.shape[-2], 'teacher forcing only; no past cache'
    groups = module.num_key_value_groups
    k_col = v_col = None
    if context['int8']:
        _, k_int, k_scale = quantize_dequantize(key)
        _, v_int, v_scale = quantize_dequantize(value)
        key, value = k_int.to(query.dtype), v_int.to(query.dtype)
        k_col = repeat_kv(k_scale, groups).transpose(2, 3)
        v_col = repeat_kv(v_scale, groups).transpose(2, 3)
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    scores = torch.matmul(query.float(), key.float().transpose(2, 3))
    scores = scores * (scaling * k_col) if k_col is not None else scores * scaling
    if attention_mask is not None:
        assert attention_mask.dtype != torch.bool, 'expected additive eager mask'
        scores = scores + attention_mask.float()
    else:
        length = query.shape[-2]
        forbidden = torch.ones(length, length, device=query.device,
                               dtype=torch.bool).triu(1)
        scores = scores.masked_fill(forbidden, float('-inf'))
    probs = torch.softmax(scores, dim=-1)
    if context.get('capture_probabilities', False):
        context['probabilities'] = probs.detach().cpu()
    positions = context['block_positions']
    if positions:
        mass = probs[0, :, context['response_start']:, :].index_select(
            -1, torch.tensor(positions, device=probs.device))
        context['head_mass'][module.layer_idx] = mass.sum(-1).mean(-1).cpu()
    if v_col is not None:
        probs = probs * v_col
    result = torch.matmul(probs.to(query.dtype), value).transpose(1, 2).contiguous()
    return result, None


def prepare_text(tokenizer, prompt, response, index, response_length=None):
    no = tokenizer.apply_chat_template(prompt, tokenize=False,
                                      add_generation_prompt=True,
                                      enable_thinking=False)
    think = tokenizer.apply_chat_template(prompt, tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=True) + '<think>\n'
    no_ids = tokenizer.encode(no, add_special_tokens=False)
    think_ids = tokenizer.encode(think, add_special_tokens=False)
    block_ids = tokenizer.encode('<think>\n\n</think>\n\n', add_special_tokens=False)
    assert len(block_ids) == 4, ('empty block must be four tokens', block_ids)
    assert no_ids[-4:] == block_ids, 'no-think prefix must end in exact empty block'
    assert think_ids == no_ids[:-4] + tokenizer.encode(
        '<think>\n', add_special_tokens=False), 'prefixes differ before thinking suffix'
    positions = list(range(len(no_ids) - 4, len(no_ids)))
    assert len(positions) == 4
    full_response_ids = tokenizer.encode(response, add_special_tokens=False)
    response_ids = full_response_ids[:2048]
    assert response_ids, 'empty response'
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
    checks = {}
    for name, prefix in [('no_think', no_ids), ('think', think_ids)]:
        prefix_decoded = decode(prefix)
        appended = decode(prefix + full_response_ids)
        checks[name] = appended.startswith(prefix_decoded) and (
            appended[len(prefix_decoded):] == response)
    capped = decode(response_ids)
    capped_checks = {}
    for name, prefix in [('no_think', no_ids), ('think', think_ids)]:
        prefix_decoded = decode(prefix)
        appended = decode(prefix + response_ids)
        capped_checks[name] = appended.startswith(prefix_decoded) and (
            appended[len(prefix_decoded):] == capped)
    return dict(index=index, no_ids=no_ids, think_ids=think_ids,
                response_ids=response_ids, block_positions=positions,
                response_tokens_before_cap=len(full_response_ids),
                prediction_response_length=response_length,
                round_trip=checks, capped_round_trip=capped_checks,
                no_think_last60=no[-60:], think_last60=think[-60:])


def load_texts(tokenizer, predictions, validation, smoke):
    if smoke:
        pairs = [(0, [{'role': 'user', 'content': 'What is 2 + 3?'}],
                  'The answer is 5.', None),
                 (1, [{'role': 'user', 'content': 'What is 7 minus 2?'}],
                  'Subtracting gives 5.', None)]
    else:
        import pyarrow.parquet as pq
        with Path(predictions).open(encoding='utf-8', newline='\n') as stream:
            rows = [json.loads(line) for line in stream]
        assert all(isinstance(r['index'], int) and not isinstance(r['index'], bool)
                   and isinstance(r['clipped'], bool) for r in rows)
        by_index = {r['index']: r for r in rows}
        assert len(by_index) == len(rows), 'duplicate prediction index'
        eligible = sorted(r['index'] for r in rows if not r['clipped'] and r['index'] != 4656)
        indices = sorted(random.Random(SEED).sample(eligible, 200))
        validation_rows = pq.read_table(validation, columns=['prompt']).to_pylist()
        pairs = [(i, validation_rows[i]['prompt'], by_index[i]['output'],
                  by_index[i]['response_length']) for i in indices]
    texts = [prepare_text(tokenizer, prompt, answer, i, length)
             for i, prompt, answer, length in pairs]
    print('NO_THINK_LAST60', repr(texts[0]['no_think_last60']), flush=True)
    print('THINK_LAST60', repr(texts[0]['think_last60']), flush=True)
    return texts, {'eligible_count': len(pairs) if smoke else len(eligible)}


def run_mode(model, texts, prefix, int8, keep_logprobs=False):
    import torch
    import transformers.models.qwen3.modeling_qwen3 as modeling
    original = modeling.eager_attention_forward
    modeling.eager_attention_forward = attention_forward
    sums, heads, logprobs = [], [], []
    try:
        for text in texts:
            ids = text['no_ids'] if prefix == 'no_think' else text['think_ids']
            response = text['response_ids']
            start = len(ids)
            context = dict(int8=int8, response_start=start,
                           block_positions=text['block_positions'] if prefix == 'no_think' else [],
                           head_mass={})
            for layer in model.model.layers:
                layer.self_attn._tk49_context = context
            device = next(model.parameters()).device
            inputs = torch.tensor([ids + response], device=device)
            predicted_positions = torch.arange(start - 1, start + len(response) - 1,
                                               device=device)
            with torch.inference_mode():
                out = model(input_ids=inputs, use_cache=False,
                            output_hidden_states=True, return_dict=True,
                            logits_to_keep=predicted_positions if keep_logprobs else 1)
                assert len(out.hidden_states) == model.config.num_hidden_layers + 1
                sums.append(torch.stack([h[0, start:, :].sum(0, dtype=torch.float32).cpu()
                                         for h in out.hidden_states]))
                if prefix == 'no_think':
                    assert len(context['head_mass']) == model.config.num_hidden_layers
                    heads.append(torch.stack([context['head_mass'][i]
                                              for i in range(model.config.num_hidden_layers)]))
                if keep_logprobs:
                    target = torch.tensor(response, device=device)
                    selected = []
                    for begin in range(0, len(response), 32):
                        logits = out.logits[0, begin:begin+32].float()
                        lp = torch.log_softmax(logits, -1).gather(
                            -1, target[begin:begin+32, None]).squeeze(-1)
                        selected.append(lp.cpu())
                    logprobs.append(torch.cat(selected))
                del out
    finally:
        modeling.eager_attention_forward = original
        for layer in model.model.layers:
            if hasattr(layer.self_attn, '_tk49_context'):
                del layer.self_attn._tk49_context
    return dict(sums=torch.stack(sums), heads=torch.stack(heads) if heads else None,
                logprobs=logprobs)


def bootstrap_indices(n):
    """1,000 resamples of problems, stratified by fixed cross-fit half."""
    rng = random.Random(SEED)
    even, odd = list(range(0, n, 2)), list(range(1, n, 2))
    assert even and odd
    return [([even[rng.randrange(len(even))] for _ in even],
             [odd[rng.randrange(len(odd))] for _ in odd]) for _ in range(1000)]


def pooled(sums, counts, indices):
    import torch
    index = torch.tensor(indices, dtype=torch.long)
    return sums.index_select(0, index).sum(0, dtype=torch.float32) / counts[index].sum()


def alpha_statistics(base_no, base_think, target, counts, draws, reference=None):
    """Return all layers; undefined zero-direction projections are explicit null."""
    import torch
    if reference is None:
        reference = base_no
    def compute(even, odd):
        halves = []
        norms = []
        for fit, test in [(even, odd), (odd, even)]:
            v = pooled(base_think, counts, fit) - pooled(base_no, counts, fit)
            delta = pooled(target, counts, test) - pooled(reference, counts, test)
            norm2 = v.square().sum(-1)
            a = (delta * v).sum(-1) / norm2
            a = torch.where(norm2 > 0, a, torch.full_like(a, float('nan')))
            halves.append(a)
            norms.append(norm2.sqrt())
        return torch.stack(halves).mean(0), halves, norms
    n = len(counts)
    point, halves, norms = compute(list(range(0, n, 2)), list(range(1, n, 2)))
    boot = torch.stack([compute(e, o)[0] for e, o in draws])
    result = []
    for layer in range(point.numel()):
        finite = boot[:, layer][torch.isfinite(boot[:, layer])]
        def scalar(x):
            return float(x) if torch.isfinite(x) else None
        ci = torch.quantile(finite, torch.tensor([0.025, 0.975])).tolist() if finite.numel() else [None, None]
        result.append(dict(hidden_state_index=layer, alpha=scalar(point[layer]),
                           even_v_odd_delta=scalar(halves[0][layer]),
                           odd_v_even_delta=scalar(halves[1][layer]),
                           v_norm_even=float(norms[0][layer]), v_norm_odd=float(norms[1][layer]),
                           ci95=ci, valid_bootstrap_resamples=int(finite.numel()),
                           undefined_reason='zero thinking direction' if not torch.isfinite(point[layer]) else None))
    return result


def mass_statistics(values, draws):
    import torch
    boot = torch.stack([values[e + o].mean(0) for e, o in draws])
    return values.mean(0), torch.quantile(boot, torch.tensor([0.025, 0.975]), dim=0)


def named_head_statistics(bf16, int8, draws, named_heads=NAMED_HEADS):
    records = []
    for name, layer, head in named_heads:
        for reading, l, h in [('zero_based_module_primary', layer, head),
                              ('one_based', layer - 1, head - 1)]:
            entry = dict(name=name, reading=reading, layer0=l, head=h)
            if l >= bf16.shape[1] or h >= bf16.shape[2]:
                entry['unavailable'] = 'outside tiny smoke model'
            else:
                delta = int8[:, l, h] - bf16[:, l, h]
                mean, ci = mass_statistics(delta, draws)
                entry.update(bf16=float(bf16[:, l, h].mean()),
                             int8=float(int8[:, l, h].mean()),
                             int8_minus_bf16=float(mean), difference_ci95=ci.tolist())
            records.append(entry)
    return records


def model_paths():
    return {'untrained': 'Qwen/Qwen3-1.7B',
            'A1': str(SCRATCH / 'models/A1-lr3e6'),
            **{arm + str(seed): str(SCRATCH / ('ckpt/' + code + '-s1-b8192-cmp-rs' + str(seed)
                                               + '/global_step_44/actor/huggingface'))
               for arm, code, seeds in [('A', 'S0C0', [2, 3]), ('B', 'S2C0', [1, 2, 3])]
               for seed in seeds}}


def weight_hashes(path):
    path = Path(path)
    weights = sorted(path.glob('*.safetensors'))
    assert weights, ('no weight files', str(path))
    return {p.name: digest(p) for p in weights}


def smoke_quantization_check():
    import torch
    x = torch.tensor([0.0, 0.5, -0.5, 126.5, -126.5, 127.0,
                      -127.0, 1.25], dtype=torch.float32).reshape(1, 1, 1, -1)
    restored, q, scale = quantize_dequantize(x)
    assert q.flatten().tolist()[:7] == [0, 1, -1, 127, -127, 127, -127]
    torch.manual_seed(SEED)
    random_x = torch.randn(2, 2, 9, 16, dtype=torch.bfloat16)
    restored_random, _, random_scale = quantize_dequantize(random_x)
    assert torch.all((restored_random.float() - random_x.float()).abs() <= random_scale)
    zero, qzero, szero = quantize_dequantize(torch.zeros_like(random_x))
    assert not zero.any() and not qzero.any() and torch.all(szero == 1e-6)
    return dict(round_half_away_from_zero=True, within_one_step=True,
                scale_dtype=str(scale.dtype), zero_scale_floor=True)


def smoke_attention_checks():
    """Small random Q/K/V checks; errors normalised by max reference magnitude."""
    import torch
    from types import SimpleNamespace
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv, eager_attention_forward
    gen = torch.Generator().manual_seed(SEED)
    q = torch.randn(1, 4, 7, 16, generator=gen).to(torch.bfloat16)
    k = torch.randn(1, 2, 7, 16, generator=gen).to(torch.bfloat16)
    v = torch.randn(1, 2, 7, 16, generator=gen).to(torch.bfloat16)
    mask = torch.zeros(1, 1, 7, 7).masked_fill(torch.ones(7, 7, dtype=torch.bool).triu(1), float('-inf'))
    module = SimpleNamespace(training=False, num_key_value_groups=2, layer_idx=0)
    scale = 16 ** -0.5
    results = {}
    for mode in [False, True]:
        context = dict(int8=mode, response_start=0, block_positions=[], head_mass={},
                       capture_probabilities=True)
        module._tk49_context = context
        result = attention_forward(module, q, k, v, mask, scale)[0]
        causal_error = float(context['probabilities'].triu(1).abs().max())
        assert causal_error == 0.0
        results['int8_causal_max' if mode else 'bf16_causal_max'] = causal_error
        if not mode:
            ref = eager_attention_forward(module, q, k, v, mask, scale)[0]
            error = float((result.float() - ref.float()).abs().max())
            relative = error / max(float(ref.float().abs().max()), 1e-30)
            assert relative <= 2 * torch.finfo(torch.bfloat16).eps
            results.update(bf16_vs_stock_max_abs=error, bf16_vs_stock_max_relative=relative,
                           bf16_vs_stock_relative_tolerance=2 * torch.finfo(torch.bfloat16).eps)
        else:
            _, ki, ks = quantize_dequantize(k)
            _, vi, vs = quantize_dequantize(v)
            kd = repeat_kv(ki.double() * ks.double(), 2)
            vd = repeat_kv(vi.double() * vs.double(), 2)
            probs = torch.softmax((q.double() @ kd.transpose(2, 3)) * scale + mask.double(), -1)
            reference = (probs @ vd).transpose(1, 2)
            error = float((result.double() - reference).abs().max())
            relative = error / max(float(reference.abs().max()), 1e-30)
            # A few 1e-3: includes the mandated BF16 cast of P*scale and output.
            assert relative <= 0.004
            results.update(int8_vs_float64_max_abs=error, int8_vs_float64_max_relative=relative,
                           int8_vs_float64_relative_tolerance=0.004)
    print('ATTENTION_SMOKE_CHECKS', json.dumps(results), flush=True)
    return results


def paired_kl(model, texts):
    """Back-to-back BF16/int8/BF16 teacher-forced passes; last is noise floor.

    Token-pooled full-vocabulary KL, plus selected-text-token K3/log-p change.
    First two logits buffers implement the review's paired_kl; the third BF16
    buffer compares to the same first BF16 pass as a descriptive noise floor.
    """
    import torch
    import transformers.models.qwen3.modeling_qwen3 as modeling
    original = modeling.eager_attention_forward
    modeling.eager_attention_forward = attention_forward
    records = []
    paired_logprobs = {'bf16': [], 'int8': [], 'bf16_repeat': []}
    try:
        device = next(model.parameters()).device
        for text in texts:
            ids, response = text['no_ids'], text['response_ids']
            start = len(ids)
            inputs = torch.tensor([ids + response], device=device)
            keep = torch.arange(start - 1, start + len(response) - 1, device=device)
            logits = []
            for int8 in [False, True, False]:
                context = dict(int8=int8, response_start=start, block_positions=[], head_mass={})
                for layer in model.model.layers:
                    layer.self_attn._tk49_context = context
                with torch.inference_mode():
                    logits.append(model(input_ids=inputs, use_cache=False,
                                        logits_to_keep=keep).logits[0])
            rev = fwd = noise_rev = noise_fwd = 0.0
            selected = [[], [], []]
            targets = torch.tensor(response, device=device)
            with torch.inference_mode():
                for begin in range(0, len(response), 32):
                    lps = [torch.log_softmax(x[begin:begin + 32].float(), -1) for x in logits]
                    lp, lq, lr = lps
                    rev += float((lq.exp() * (lq - lp)).sum())
                    fwd += float((lp.exp() * (lp - lq)).sum())
                    noise_rev += float((lr.exp() * (lr - lp)).sum())
                    noise_fwd += float((lp.exp() * (lp - lr)).sum())
                    for i, logp in enumerate(lps):
                        selected[i].append(logp.gather(-1, targets[begin:begin + 32, None]).squeeze(-1).cpu())
            for name, values in zip(paired_logprobs, selected):
                paired_logprobs[name].append(torch.cat(values))
            records.append(dict(index=text['index'], tokens=len(response),
                                kl_int8_bf16_sum=rev, kl_bf16_int8_sum=fwd,
                                noise_kl_repeat_first_sum=noise_rev,
                                noise_kl_first_repeat_sum=noise_fwd))
            del logits
    finally:
        modeling.eager_attention_forward = original
        for layer in model.model.layers:
            layer.self_attn.__dict__.pop('_tk49_context', None)
    total = sum(x['tokens'] for x in records)
    noise_d = torch.cat([r.double() - b.double() for r, b in zip(
        paired_logprobs['bf16_repeat'], paired_logprobs['bf16'])])
    summary = dict(gate_quantity='kl_int8_bf16_token_mean', gate_band=[0.001, 0.02],
                   kl_int8_bf16_token_mean=sum(x['kl_int8_bf16_sum'] for x in records) / total,
                   kl_bf16_int8_token_mean=sum(x['kl_bf16_int8_sum'] for x in records) / total,
                   noise_floor=dict(kl_repeat_first_token_mean=sum(x['noise_kl_repeat_first_sum'] for x in records) / total,
                                    kl_first_repeat_token_mean=sum(x['noise_kl_first_repeat_sum'] for x in records) / total,
                                    greedy_k3_token_mean=float((torch.expm1(noise_d) - noise_d).mean()),
                                    mean_absolute_logprob_difference=float(noise_d.abs().mean())))
    return summary, records, paired_logprobs


def pinned_snapshot():
    """Resolve only the pinned offline snapshot; require its loadable files."""
    hub = SCRATCH / 'hf/hub/models--Qwen--Qwen3-1.7B'
    assert (hub / 'refs/main').read_text().rstrip('\n') == PINNED_SNAPSHOT_COMMIT
    folder = hub / 'snapshots' / PINNED_SNAPSHOT_COMMIT
    assert folder.is_dir(), ('missing pinned snapshot', str(folder))
    for name in ['config.json', 'generation_config.json', 'tokenizer.json',
                 'tokenizer_config.json']:
        assert (folder / name).is_file(), ('missing snapshot file', name)
    if (folder / 'model.safetensors').is_file():
        weights = [folder / 'model.safetensors']
    else:
        index = folder / 'model.safetensors.index.json'
        assert index.is_file(), 'missing snapshot weight index'
        names = sorted(set(json.loads(index.read_text())['weight_map'].values()))
        assert names, 'empty snapshot weight map'
        weights = [folder / name for name in names]
    assert all(path.is_file() for path in weights), ('missing snapshot weight shard', weights)
    return str(folder)


def validate_inputs_and_tokenizers(tokenizer, args):
    """No model weights loaded. Hash inputs and check all seven tokenizations."""
    from transformers import AutoTokenizer
    hashes = {'predictions': digest(args.predictions), 'validation': digest(args.validation)}
    assert hashes == EXPECTED_INPUTS, ('input hashes differ', hashes)
    texts, selection = load_texts(tokenizer, args.predictions, args.validation, False)
    provenance = {}
    for name, path in model_paths().items():
        actual = pinned_snapshot() if name == 'untrained' else path
        tok = AutoTokenizer.from_pretrained(actual, local_files_only=True)
        model_texts, _ = load_texts(tok, args.predictions, args.validation, False)
        assert len(model_texts) == len(texts)
        for ref, current in zip(texts, model_texts):
            for field in ['index', 'no_ids', 'think_ids', 'response_ids', 'block_positions']:
                assert current[field] == ref[field], ('tokenizer differs', name, field)
        provenance[name] = dict(path=path, resolved_path=actual, tokenizer_identical=True,
                               round_trip_differing_texts=sum(not all(t['round_trip'].values()) for t in model_texts))
        if name == 'untrained':
            provenance[name].update(snapshot_folder=actual,
                                    snapshot_commit=PINNED_SNAPSHOT_COMMIT,
                                    weight_sha256=weight_hashes(actual))
    selection.update(input_sha256=hashes, input_hash_asserts_passed=True,
                     tokenizers_identical=True, tokenizers_checked=list(provenance))
    return texts, selection, provenance


def persist_outputs(out, primary, alpha, layers, head_rows, emulation, provenance, per_text):
    import torch
    write_json(out / 'alpha.json', dict(primary_hidden_state=primary, models=alpha,
                                       provenance=provenance, bootstrap_seed=SEED,
                                       bootstrap_resamples=1000, conventions=CONVENTIONS))
    write_json(out / 'alpha_layers.json', dict(models=layers, conventions=CONVENTIONS))
    with (out / 'heads.tsv').open('w') as stream:
        stream.write('model\tcache\tlayer0\thead\tmass\tci_low\tci_high\n')
        for row in head_rows:
            stream.write('\t'.join(map(str, row)) + '\n')
    write_json(out / 'emulation_check.json', emulation)
    torch.save(per_text, out / 'per_text.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cpu-smoke', action='store_true')
    mode.add_argument('--texts-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--predictions', type=Path,
                        default=BASE / 'results/baseline-e0-math5000-3676530/predictions.jsonl')
    parser.add_argument('--validation', type=Path, default=BASE / 'data/math_lighteval/v1/test.parquet')
    args = parser.parse_args()
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(2 if args.cpu_smoke or args.texts_only else 4)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(pinned_snapshot(), local_files_only=True)
    if args.cpu_smoke:
        texts, selection = load_texts(tokenizer, args.predictions, args.validation, True)
        provenance = {}
    else:
        texts, selection, provenance = validate_inputs_and_tokenizers(tokenizer, args)
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = dict(indices=[t['index'] for t in texts], seed=SEED,
                    response_token_cap=2048, bootstrap_resamples=1000, selection=selection,
                    texts=[{k: v for k, v in t.items() if k not in ['no_ids', 'think_ids', 'response_ids']}
                           | {'response_tokens_used': len(t['response_ids'])} for t in texts],
                    round_trip_differing_texts=sum(not all(t['round_trip'].values()) for t in texts),
                    capped_round_trip_differing_texts=sum(not all(t['capped_round_trip'].values()) for t in texts),
                    script_sha256=digest(__file__), tokenizer_provenance=provenance,
                    environment=dict(torch=torch.__version__, transformers=transformers.__version__,
                                     gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                                     cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32))
    used = [len(t['response_ids']) for t in texts]
    metadata.update(mean_response_tokens_after_cap=sum(used) / len(used),
                    max_response_tokens_after_cap=max(used))
    write_json(args.out / 'texts.json', metadata)
    print('ROUND_TRIP', metadata['round_trip_differing_texts'], metadata['capped_round_trip_differing_texts'], flush=True)
    if args.texts_only:
        print('TEXTS_ONLY_PASSED', json.dumps(dict(eligible_count=selection['eligible_count'],
              count=len(texts), first_ten_indices=metadata['indices'][:10],
              last_five_indices=metadata['indices'][-5:],
              input_sha256=selection['input_sha256'], input_hash_asserts_passed=True,
              seven_tokenizers_identical=selection['tokenizers_identical'],
              mean_response_tokens_after_cap=metadata['mean_response_tokens_after_cap'],
              max_response_tokens_after_cap=metadata['max_response_tokens_after_cap'],
              round_trip_differing_texts=metadata['round_trip_differing_texts'],
              real_weights_loaded=False)), flush=True)
        return
    draws = bootstrap_indices(len(texts))
    assert all(not (set(e) & set(o)) and all(i % 2 == 0 for i in e)
               and all(i % 2 == 1 for i in o) for e, o in draws)
    counts = torch.tensor(used, dtype=torch.float32)
    tiny = None
    if args.cpu_smoke:
        quant_check = smoke_quantization_check()
        attention_check = smoke_attention_checks()
        config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=16, max_position_embeddings=4096, attention_dropout=0.0,
                            bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id)
        config._attn_implementation = 'eager'
        tiny = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).eval()
        paths = {'untrained': 'tiny_random', 'tiny_final': 'tiny_random_perturbed'}
    else:
        quant_check = attention_check = None
        paths = model_paths()
        # All tokenizers AND all weight assertions complete before any forward.
        for name in paths:
            hashes = weight_hashes(provenance[name]['resolved_path'])
            if name != 'untrained':
                assert hashes.get('model.safetensors') == EXPECTED_WEIGHTS[name], ('weight hash differs', name, hashes)
            provenance[name]['weight_sha256'] = hashes
        metadata['tokenizer_provenance'] = provenance
        write_json(args.out / 'texts.json', metadata)
        assert torch.cuda.is_available()
    primary = 2 if args.cpu_smoke else 14
    alpha, alpha_layers, head_differences = {}, {}, {}
    baseline = thinking = baseline_lp = None
    head_rows = []
    emulation = dict(named_heads=head_differences, quantization_smoke=quant_check,
                     attention_smoke=attention_check, arithmetic_note=ARITHMETIC_NOTE,
                     gate_quantity='kl_int8_bf16_token_mean', gate_band=[0.001, 0.02],
                     kernel_source='vllm 0.29.0 triton_reshape_and_cache_flash.py:199-267; triton_unified_attention.py:535-582')
    per_text = dict(indices=metadata['indices'], token_counts=counts,
                    hidden_state_index=primary, models={}, untrained_logprobs={})
    for name, path in paths.items():
        if args.cpu_smoke:
            model = copy.deepcopy(tiny)
            if name != 'untrained':
                with torch.no_grad():
                    model.model.layers[0].mlp.down_proj.weight.add_(0.001)
            provenance[name] = {'random_config': config.to_dict(), 'weight_sha256': None,
                                'real_weights_loaded': False}
        else:
            actual = provenance[name]['resolved_path']
            model = AutoModelForCausalLM.from_pretrained(actual, dtype=torch.bfloat16,
                         attn_implementation='eager', local_files_only=True).to('cuda').eval()
        no = run_mode(model, texts, 'no_think', False, keep_logprobs=name == 'untrained')
        if name == 'untrained':
            thinking = run_mode(model, texts, 'think', False)['sums']
            baseline = no['sums']
            baseline_lp = no['logprobs']
        rows = alpha_statistics(baseline, thinking, no['sums'], counts, draws)
        alpha_layers[name], alpha[name] = rows, rows[primary]
        print('ALPHA', name, json.dumps(rows[primary]), flush=True)
        quant = run_mode(model, texts, 'no_think', True, keep_logprobs=name == 'untrained')
        for key, reference in [(name + '_int8', None), (name + '_int8_paired', no['sums'])]:
            rows = alpha_statistics(baseline, thinking, quant['sums'], counts, draws, reference=reference)
            alpha_layers[key], alpha[key] = rows, rows[primary]
            print('ALPHA', key, json.dumps(rows[primary]), flush=True)
        per_text['models'][name] = dict(no_think_bf16_hidden_sum=no['sums'][:, primary].clone(),
                                       no_think_int8_hidden_sum=quant['sums'][:, primary].clone(),
                                       head_mass_bf16=no['heads'], head_mass_int8=quant['heads'])
        if name == 'untrained':
            per_text['models'][name]['think_bf16_hidden_sum'] = thinking[:, primary].clone()
            per_text['untrained_logprobs'] = {'bf16': baseline_lp, 'int8': quant['logprobs']}
            differences = torch.cat([q.double() - b.double() for q, b in zip(quant['logprobs'], baseline_lp)])
            k3 = torch.expm1(differences) - differences
            assert torch.isfinite(k3).all()
            emulation.update(tokens=int(differences.numel()), k3=float(k3.mean()),
                             mean_absolute_logprob_difference=float(differences.abs().mean()))
            full_kl, kl_records, paired_lps = paired_kl(model, texts)
            emulation.update(full_kl)
            per_text['paired_kl'] = kl_records
            per_text['paired_kl_logprobs'] = paired_lps
            print('EMULATION_CHECK', json.dumps({k: v for k, v in emulation.items()
                  if k not in ['named_heads', 'quantization_smoke', 'attention_smoke']}), flush=True)
        for cache, result in [('bf16', no), ('int8', quant)]:
            mean, ci = mass_statistics(result['heads'], draws)
            assert mean.shape == (model.config.num_hidden_layers, model.config.num_attention_heads)
            for layer in range(mean.shape[0]):
                for head in range(mean.shape[1]):
                    head_rows.append([name, cache, layer, head, float(mean[layer, head]),
                                      float(ci[0, layer, head]), float(ci[1, layer, head])])
        head_differences[name] = named_head_statistics(
            no['heads'], quant['heads'], draws,
            NAMED_HEADS + ([('SMOKE_L1H1', 1, 1)] if args.cpu_smoke else []))
        for item in head_differences[name]:
            print('NAMED_HEAD', name, json.dumps(item), flush=True)
        persist_outputs(args.out, primary, alpha, alpha_layers, head_rows, emulation, provenance, per_text)
        del model, no, quant
        if not args.cpu_smoke:
            torch.cuda.empty_cache()
    if args.cpu_smoke:
        assert len(texts) == 2 and len(head_rows) == 2 * 2 * 2 * 4
        assert alpha['untrained']['alpha'] == 0.0
        sums = torch.zeros(2, 3, 4)
        ones = torch.ones_like(sums)
        known = alpha_statistics(sums, ones, 2 * ones, torch.ones(2), draws)
        assert all(x['alpha'] == 2.0 and x['ci95'] == [2.0, 2.0] for x in known)
        paired = alpha_statistics(sums, ones, 2 * ones, torch.ones(2), draws, reference=ones)
        assert all(x['alpha'] == 1.0 for x in paired)
        assert metadata['round_trip_differing_texts'] == 0
        assert metadata['capped_round_trip_differing_texts'] == 0
        print('CPU_SMOKE_PASSED', json.dumps(dict(texts=2, layers=2, kv_heads=2,
              query_heads=4, hidden_size=64, head_rows=len(head_rows),
              real_weights_loaded=False, bootstrap_stratified=True,
              quantization=quant_check, attention_checks=attention_check)), flush=True)


if __name__ == '__main__':
    main()
