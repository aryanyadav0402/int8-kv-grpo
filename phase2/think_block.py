#!/usr/bin/env python3
"""TK-50: selective KV quantization of the empty thinking block.

Imports the pinned staged TK-49 implementation; never modifies its file.
One no-think condition pass and a BF16 think-prefix pass provide hidden sums
and head masses. Additional back-to-back C0/condition passes measure full KL.
All validity checks are recorded, including failures; no scientific verdict.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

BASE = Path('/home/USER/mismatch-lab')
DIRECTION_PATH = BASE / 'code/think_direction.py'
DIRECTION_SHA256 = 'cd552e67120fe7fe0aacfccbdc07d09165660fbdfaec7d9387ef774e1ec0628a'
REFERENCE_RUN = BASE / 'results/tk49-think-direction-3678514'
PAPER_HEADS = {18: [12], 15: [8], 19: [14]}
CONDITIONS = ['C0', 'C1', 'C2', 'C3', 'C4']
TD = None
BASE_ATTENTION = None


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_direction():
    global TD, BASE_ATTENTION
    assert digest(DIRECTION_PATH) == DIRECTION_SHA256, 'TK-49 staged code hash differs'
    spec = importlib.util.spec_from_file_location('tk49_pinned_direction', DIRECTION_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    TD, BASE_ATTENTION = module, module.attention_forward
    return module


def condition_mask(condition, length, block_positions, device):
    import torch
    assert condition in CONDITIONS
    assert len(set(block_positions)) == len(block_positions)
    mask = torch.full((length,), condition in ['C1', 'C2', 'C4'], dtype=torch.bool, device=device)
    if condition == 'C2':
        mask[block_positions] = False
    elif condition == 'C3':
        mask[block_positions] = True
    return mask


def selective_attention(module, query, key, value, attention_mask, scaling,
                        dropout=0.0, **kwargs):
    """Mixed positions use TK-49's exact writer and operand/read order.

    Homogeneous paths delegate to the pinned implementation, ensuring C0/C1
    equality. Exempt query heads are replaced with the C0 output/probabilities
    from the SAME q/k/v inputs (not from a separate model-state trajectory).
    """
    import torch
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv
    context = module._tk49_context
    mask = context['quantize_mask']
    assert mask.dtype == torch.bool and mask.ndim == 1 and mask.numel() == key.shape[-2]
    assert query.shape[-2] == key.shape[-2] and not module.training and dropout == 0.0
    exempt = context['bf16_heads'].get(module.layer_idx, [])
    assert len(exempt) == len(set(exempt))
    assert all(0 <= h < query.shape[1] for h in exempt)

    def homogeneous(int8):
        local = dict(context, int8=int8, head_mass={})
        module._tk49_context = local
        try:
            result, _ = BASE_ATTENTION(module, query, key, value, attention_mask,
                                       scaling, dropout=dropout, **kwargs)
        finally:
            module._tk49_context = context
        return result, local

    if not bool(mask.any()):
        output, used = homogeneous(False)
    elif bool(mask.all()):
        output, used = homogeneous(True)
    else:
        groups = module.num_key_value_groups
        _, ki, ks = TD.quantize_dequantize(key)
        _, vi, vs = TD.quantize_dequantize(value)
        select = mask.reshape(1, 1, -1, 1)
        mixed_k = torch.where(select, ki.to(query.dtype), key)
        mixed_v = torch.where(select, vi.to(query.dtype), value)
        k_scale = torch.where(select, ks, torch.ones_like(ks))
        v_scale = torch.where(select, vs, torch.ones_like(vs))
        operands_k = repeat_kv(mixed_k, groups)
        operands_v = repeat_kv(mixed_v, groups)
        k_col = repeat_kv(k_scale, groups).transpose(2, 3)
        v_col = repeat_kv(v_scale, groups).transpose(2, 3)
        scores = torch.matmul(query.float(), operands_k.float().transpose(2, 3))
        scores = scores * (scaling * k_col)
        if attention_mask is not None:
            assert attention_mask.dtype != torch.bool
            scores = scores + attention_mask.float()
        else:
            forbidden = torch.ones(query.shape[-2], key.shape[-2], device=query.device,
                                   dtype=torch.bool).triu(1)
            scores = scores.masked_fill(forbidden, float('-inf'))
        probs = torch.softmax(scores, dim=-1)
        output = torch.matmul((probs * v_col).to(query.dtype), operands_v).transpose(1, 2).contiguous()
        used = dict(head_mass={})
        if context.get('capture_probabilities', False):
            used['probabilities'] = probs.detach().cpu()
        if context['block_positions']:
            mass = probs[0, :, context['response_start']:, :].index_select(
                -1, torch.tensor(context['block_positions'], device=probs.device))
            used['head_mass'][module.layer_idx] = mass.sum(-1).mean(-1).cpu()
    if exempt:
        bf16_output, bf16_used = homogeneous(False)
        output = output.clone()
        output[:, :, exempt, :] = bf16_output[:, :, exempt, :]
        if module.layer_idx in used['head_mass']:
            used['head_mass'][module.layer_idx] = used['head_mass'][module.layer_idx].clone()
            used['head_mass'][module.layer_idx][exempt] = bf16_used['head_mass'][module.layer_idx][exempt]
        if 'probabilities' in used:
            used['probabilities'] = used['probabilities'].clone()
            used['probabilities'][:, exempt] = bf16_used['probabilities'][:, exempt]
    context['head_mass'].update(used['head_mass'])
    if 'probabilities' in used:
        context['probabilities'] = used['probabilities']
    return output, None


def interface(condition, exempt_heads):
    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        context = module._tk49_context
        context['quantize_mask'] = condition_mask(condition, key.shape[-2],
                                                  context['block_positions'], key.device)
        context['bf16_heads'] = exempt_heads if condition == 'C4' else {}
        return selective_attention(module, query, key, value, attention_mask, scaling,
                                   dropout=dropout, **kwargs)
    return forward


def run_condition(model, texts, condition, exempt_heads, prefix='no_think'):
    original = TD.attention_forward
    TD.attention_forward = interface(condition, exempt_heads)
    try:
        return TD.run_mode(model, texts, prefix, False, keep_logprobs=False)
    finally:
        TD.attention_forward = original


def paired_kl(model, texts, condition, exempt_heads):
    """Full-vocabulary KL(condition || C0), back-to-back per text."""
    import torch
    import transformers.models.qwen3.modeling_qwen3 as modeling
    original = modeling.eager_attention_forward
    records = []
    try:
        device = next(model.parameters()).device
        for text in texts:
            ids, response = text['no_ids'], text['response_ids']
            start = len(ids)
            inputs = torch.tensor([ids + response], device=device)
            keep = torch.arange(start - 1, start + len(response) - 1, device=device)
            logits = []
            for name in ['C0', condition]:
                modeling.eager_attention_forward = interface(name, exempt_heads)
                context = dict(response_start=start, block_positions=text['block_positions'], head_mass={})
                for layer in model.model.layers:
                    layer.self_attn._tk49_context = context
                with torch.inference_mode():
                    logits.append(model(input_ids=inputs, use_cache=False,
                                        logits_to_keep=keep).logits[0])
            total = 0.0
            with torch.inference_mode():
                for begin in range(0, len(response), 32):
                    lp = torch.log_softmax(logits[0][begin:begin + 32].float(), -1)
                    lq = torch.log_softmax(logits[1][begin:begin + 32].float(), -1)
                    total += float((lq.exp() * (lq - lp)).sum())
            records.append(dict(index=text['index'], tokens=len(response), kl_sum=total))
            del logits
    finally:
        modeling.eager_attention_forward = original
        for layer in model.model.layers:
            layer.self_attn.__dict__.pop('_tk49_context', None)
    return dict(kl_condition_C0_token_mean=sum(x['kl_sum'] for x in records) /
                sum(x['tokens'] for x in records), per_text=records)


def paired_alpha_difference(base, thinking, left, right, counts, draws):
    # Same direction and same fixed-half draws; linearity cancels the C0 term.
    return TD.alpha_statistics(base, thinking, left, counts, draws, reference=right)


def select_readers(c0_heads, smoke):
    import torch
    mean = c0_heads.mean(0)
    flat = mean.flatten()
    indices = torch.topk(flat, min(10, flat.numel())).indices.tolist()
    strongest = [(i // mean.shape[1], i % mean.shape[1]) for i in indices]
    named = [(0, 1), (1, 2)] if smoke else [(18, 12), (15, 8), (19, 14)]
    selected = list(dict.fromkeys(named + strongest))
    return strongest, named, selected


def head_summary(c0, current, selected, draws):
    entries = []
    for layer, head in selected:
        values = current[:, layer, head]
        mean, ci = TD.mass_statistics(values, draws)
        delta, delta_ci = TD.mass_statistics(values - c0[:, layer, head], draws)
        entries.append(dict(layer0=layer, head=head, mass=float(mean), ci95=ci.tolist(),
                            condition_minus_C0=float(delta), difference_ci95=delta_ci.tolist()))
    return entries


def smoke_attention_checks():
    import torch
    from types import SimpleNamespace
    gen = torch.Generator().manual_seed(TD.SEED)
    q = torch.randn(1, 4, 9, 16, generator=gen).to(torch.bfloat16)
    k = torch.randn(1, 2, 9, 16, generator=gen).to(torch.bfloat16)
    v = torch.randn(1, 2, 9, 16, generator=gen).to(torch.bfloat16)
    mask = torch.zeros(1, 1, 9, 9).masked_fill(torch.ones(9, 9, dtype=torch.bool).triu(1), float('-inf'))
    block = [2, 3, 4, 5]
    module = SimpleNamespace(training=False, num_key_value_groups=2, layer_idx=0)
    baseline = {}
    for mode in [False, True]:
        context = dict(int8=mode, response_start=6, block_positions=block,
                       head_mass={}, capture_probabilities=True)
        module._tk49_context = context
        baseline[mode] = (BASE_ATTENTION(module, q, k, v, mask, 0.25)[0], context)
    checks = {}
    for condition, mode in [('C0', False), ('C1', True)]:
        context = dict(quantize_mask=condition_mask(condition, 9, block, q.device),
                       bf16_heads={}, response_start=6, block_positions=block,
                       head_mass={}, capture_probabilities=True)
        module._tk49_context = context
        result = selective_attention(module, q, k, v, mask, 0.25)[0]
        assert torch.equal(result, baseline[mode][0])
        assert torch.equal(context['probabilities'], baseline[mode][1]['probabilities'])
        checks[condition + '_equals_TK49_bitwise'] = True
    context = dict(quantize_mask=torch.ones(9, dtype=torch.bool), bf16_heads={0: [1, 3]},
                   response_start=6, block_positions=block, head_mass={}, capture_probabilities=True)
    module._tk49_context = context
    result = selective_attention(module, q, k, v, mask, 0.25)[0]
    for h in [1, 3]:
        assert torch.equal(result[:, :, h], baseline[False][0][:, :, h])
        assert torch.equal(context['probabilities'][:, h], baseline[False][1]['probabilities'][:, h])
        assert context['head_mass'][0][h] == baseline[False][1]['head_mass'][0][h]
    checks['every_exempt_head_equals_BF16_bitwise'] = True
    for c in ['C2', 'C3']:
        m = condition_mask(c, 9, block, q.device)
        chosen = ((~m) if c == 'C2' else m).nonzero().flatten().tolist()
        assert chosen == block
        context = dict(quantize_mask=m, bf16_heads={}, response_start=6, block_positions=block,
                       head_mass={}, capture_probabilities=True)
        module._tk49_context = context
        result = selective_attention(module, q, k, v, mask, 0.25)[0]
        assert torch.isfinite(result).all() and not context['probabilities'].triu(1).any()
        checks[c + '_selects_exact_four_block_positions'] = chosen
    print('ATTENTION_SMOKE_CHECKS', json.dumps(checks), flush=True)
    return checks


def validity_checks(c0, alpha, reference, primary):
    import torch
    baseline_equal = torch.equal(c0['sums'][:, primary], reference['hidden_sums'])
    current = alpha.get('C1')
    target = reference['alpha']
    norms = dict(current_even=alpha['C0']['v_norm_even'], current_odd=alpha['C0']['v_norm_odd'],
                 TK49_even=target['v_norm_even'], TK49_odd=target['v_norm_odd'])
    norms['even_equal'] = norms['current_even'] == norms['TK49_even']
    norms['odd_equal'] = norms['current_odd'] == norms['TK49_odd']
    match = None if current is None else abs(current['alpha'] - target['alpha']) <= 1e-5
    return dict(C0_hidden_sums_equal_TK49=baseline_equal,
                C1_alpha=None if current is None else current['alpha'],
                TK49_untrained_int8_alpha=target['alpha'], C1_alpha_within_1e_minus5=match,
                v_norms=norms, all_valid=None if match is None else bool(
                    match and baseline_equal and norms['even_equal'] and norms['odd_equal']))


def save_outputs(out, primary, alpha, layers, diffs, kl, heads, validity, texts_record, per_text):
    import torch
    TD.write_json(out / 'alpha.json', dict(primary_hidden_state=primary, conditions=alpha,
                                           paired_differences=diffs, provenance=texts_record['provenance']))
    TD.write_json(out / 'alpha_layers.json', dict(conditions=layers, conventions=TD.CONVENTIONS))
    TD.write_json(out / 'kl.json', kl)
    TD.write_json(out / 'heads.json', heads)
    TD.write_json(out / 'validity.json', validity)
    TD.write_json(out / 'texts.json', texts_record)
    torch.save(per_text, out / 'per_text.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-smoke', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    td = load_direction()
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(2 if args.cpu_smoke else 4)
    torch.manual_seed(td.SEED)
    tok = AutoTokenizer.from_pretrained(td.pinned_snapshot(), local_files_only=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cpu_smoke:
        texts, selection = td.load_texts(tok, None, None, True)
        checks = smoke_attention_checks()
        config = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=16, max_position_embeddings=4096, attention_dropout=0.0,
                            bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
        config._attn_implementation = 'eager'
        model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).eval()
        primary = 2
        exempt = {0: [1], 1: [2]}
        provenance = dict(cpu_smoke=True, real_weights_loaded=False, random_config=config.to_dict())
        reference = None
    else:
        inputs = argparse.Namespace(predictions=BASE / 'results/baseline-e0-math5000-3676530/predictions.jsonl',
                                   validation=BASE / 'data/math_lighteval/v1/test.parquet')
        texts, selection, tokenizers = td.validate_inputs_and_tokenizers(tok, inputs)
        reference_texts = json.loads((REFERENCE_RUN / 'texts.json').read_text())
        assert [t['index'] for t in texts] == reference_texts['indices'], 'TK-49 text indices differ'
        source_alpha = json.loads((REFERENCE_RUN / 'alpha.json').read_text())
        reference_pt = torch.load(REFERENCE_RUN / 'per_text.pt', map_location='cpu', weights_only=True)
        assert reference_pt['indices'] == [t['index'] for t in texts]
        assert reference_pt['hidden_state_index'] == 14
        reference = dict(alpha=source_alpha['models']['untrained_int8'],
                         hidden_sums=reference_pt['models']['untrained']['no_think_bf16_hidden_sum'])
        provenance = dict(tokenizers=tokenizers, snapshot_commit=td.PINNED_SNAPSHOT_COMMIT,
                          weight_sha256=td.weight_hashes(td.pinned_snapshot()),
                          reference_sha256={n: digest(REFERENCE_RUN / n)
                                            for n in ['texts.json', 'alpha.json', 'per_text.pt']})
        model = AutoModelForCausalLM.from_pretrained(td.pinned_snapshot(), dtype=torch.bfloat16,
                      attn_implementation='eager', local_files_only=True).to('cuda').eval()
        primary = 14
        exempt = PAPER_HEADS
        checks = None
    provenance.update(script_sha256=digest(__file__), direction_path=str(DIRECTION_PATH),
                      direction_sha256=DIRECTION_SHA256,
                      environment=dict(torch=torch.__version__, transformers=transformers.__version__,
                                       gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                                       cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32))
    texts_record = dict(indices=[t['index'] for t in texts], selection=selection, provenance=provenance,
                        texts=[{k: v for k, v in t.items() if k not in ['no_ids', 'think_ids', 'response_ids']}
                               | {'response_tokens_used': len(t['response_ids'])} for t in texts])
    counts = torch.tensor([len(t['response_ids']) for t in texts], dtype=torch.float32)
    draws = td.bootstrap_indices(len(texts))
    thinking = run_condition(model, texts, 'C0', exempt, prefix='think')['sums']
    results = {}
    alpha, layers, diffs, kl = {}, {}, {}, {}
    heads = {}
    per_text = dict(indices=texts_record['indices'], token_counts=counts, hidden_state_index=primary,
                    think_bf16_hidden_sum=thinking[:, primary].clone(), conditions={})
    for condition in CONDITIONS:
        current = run_condition(model, texts, condition, exempt)
        results[condition] = current
        if condition == 'C0':
            strongest, named, selected = select_readers(current['heads'], args.cpu_smoke)
            heads.update(strongest_C0=[dict(layer0=l, head=h) for l, h in strongest],
                         paper_heads=[dict(layer0=l, head=h) for l, h in named], conditions={})
        c0 = results['C0']
        layer_rows = td.alpha_statistics(c0['sums'], thinking, current['sums'], counts, draws,
                                        reference=c0['sums'])
        layers[condition], alpha[condition] = layer_rows, layer_rows[primary]
        print('ALPHA', condition, json.dumps(alpha[condition]), flush=True)
        if condition != 'C0':
            kl[condition] = paired_kl(model, texts, condition, exempt)
            print('KL', condition, json.dumps(kl[condition]), flush=True)
        heads['conditions'][condition] = head_summary(c0['heads'], current['heads'], selected, draws)
        for head in heads['conditions'][condition]:
            print('HEAD', condition, json.dumps(head), flush=True)
        per_text['conditions'][condition] = dict(hidden_sum=current['sums'][:, primary].clone(),
                                                block_mass=current['heads'],
                                                kl_records=kl.get(condition, {}).get('per_text', []))
        if condition in ['C2', 'C4']:
            name = 'C1_minus_' + condition
            rows = paired_alpha_difference(c0['sums'], thinking, results['C1']['sums'],
                                           current['sums'], counts, draws)
            layers[name] = rows
            diffs[name] = rows[primary]
            print('DIFF', name, json.dumps(diffs[name]), flush=True)
        if args.cpu_smoke and 'C1' in alpha:
            reference = dict(alpha=alpha['C1'], hidden_sums=c0['sums'][:, primary].clone())
        elif args.cpu_smoke:
            reference = dict(alpha=alpha['C0'], hidden_sums=c0['sums'][:, primary].clone())
        validity = validity_checks(c0, alpha, reference, primary)
        print('VALIDITY', json.dumps(validity), flush=True)
        save_outputs(args.out, primary, alpha, layers, diffs, kl, heads, validity, texts_record, per_text)
    if args.cpu_smoke:
        assert len(alpha) == 5 and set(diffs) == {'C1_minus_C2', 'C1_minus_C4'}
        assert all(diffs[n]['ci95'][0] is not None for n in diffs)
        assert all(torch.isfinite(results[c]['sums']).all() for c in CONDITIONS)
        fixture = torch.zeros(2, 3, 4)
        one = torch.ones_like(fixture)
        known = paired_alpha_difference(fixture, one, 2 * one, one,
                                        torch.ones(2), draws)
        assert all(x['alpha'] == 1.0 and x['ci95'] == [1.0, 1.0] for x in known)
        checks.update(five_conditions=True, paired_differences_and_intervals=True,
                      two_texts=True, real_weights_loaded=False)
        print('CPU_SMOKE_PASSED', json.dumps(checks), flush=True)


if __name__ == '__main__':
    main()
