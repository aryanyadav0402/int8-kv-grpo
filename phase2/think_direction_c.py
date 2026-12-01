#!/usr/bin/env python3
"""TK-51 C-model adapter to the immutable, staged TK-49 implementation.

Only the model catalog and expected weight hashes are replaced. Output-writer
observers check text identity and record validity; no numerical routine is
replaced. Missing C folders/hash files are recorded and skipped. A malformed
hash record or a weight mismatch fails before TK-49's first model forward.
CPU smoke uses TK-49's own tiny random model and retains its temporary fixtures.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import re
import tempfile
from pathlib import Path

BASE = Path('/home/USER/mismatch-lab')
SCRATCH = Path('/disk/scratch/USER/mismatch-lab')
DIRECTION_PATH = BASE / 'code/think_direction.py'
DIRECTION_SHA256 = 'cd552e67120fe7fe0aacfccbdc07d09165660fbdfaec7d9387ef774e1ec0628a'
SNAPSHOT_COMMIT = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
SNAPSHOT = SCRATCH / 'hf/hub/models--Qwen--Qwen3-1.7B/snapshots' / SNAPSHOT_COMMIT
REFERENCE_TEXTS = BASE / 'results/tk49-think-direction-3678514/texts.json'
EXPECTED_NORMS = (6.186508655548096, 6.280399322509766)
NORM_TOLERANCE = 1e-6


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_direction():
    assert digest(DIRECTION_PATH) == DIRECTION_SHA256, 'staged TK-49 hash differs'
    spec = importlib.util.spec_from_file_location('tk49_direction_for_c', DIRECTION_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_weight_hash(hash_file, model_dir):
    """Read exactly one model.safetensors record, for this copied model."""
    matches = []
    for number, line in enumerate(Path(hash_file).read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not re.fullmatch(r'[0-9a-fA-F]{64}', parts[0]):
            raise ValueError(f'invalid SHA-256 record: {hash_file}:{number}')
        recorded = Path(parts[1].removeprefix('*'))
        if recorded.name != 'model.safetensors':
            continue
        actual_path = recorded if recorded.is_absolute() else Path(model_dir) / recorded
        if actual_path.resolve() != (Path(model_dir) / 'model.safetensors').resolve():
            raise ValueError(f'weight record names another model: {hash_file}:{number}')
        matches.append(parts[0].lower())
    if len(matches) != 1:
        raise ValueError(f'expected one model.safetensors record: {hash_file}')
    return matches[0]


def model_overrides(base=BASE):
    """Select available C copies, keeping the original pinned untrained model."""
    paths = {'untrained': str(SNAPSHOT)}
    hashes, skipped, hash_files = {}, {}, {}
    for number in (1, 2, 3):
        name = f'C{number}'
        folder = Path(base) / 'models' / f'tk51-{name}'
        hash_file = folder.with_name(folder.name + '.sha256')
        reasons = []
        if not folder.is_dir():
            reasons.append(f'missing model folder: {folder}')
        if not hash_file.is_file():
            reasons.append(f'missing hash file: {hash_file}')
        if reasons:
            skipped[name] = reasons
            continue
        hashes[name] = expected_weight_hash(hash_file, folder)
        paths[name] = str(folder)
        hash_files[name] = {'path': str(hash_file), 'sha256': digest(hash_file)}
    return paths, hashes, skipped, hash_files


def configure_models(module, base=BASE):
    paths, hashes, skipped, hash_files = model_overrides(base)
    module.model_paths = lambda: dict(paths)
    module.EXPECTED_WEIGHTS = dict(hashes)
    return dict(selected_models=paths, expected_weight_sha256=hashes,
                skipped_models=skipped, weight_hash_files=hash_files)


def override_smoke(module):
    """Exercise installed overrides using fake weights, without deleting fixtures."""
    root = Path(tempfile.mkdtemp(prefix='tk51-alpha-overrides-', dir=SCRATCH / 'tmp'))
    scientific = {name: getattr(module, name) for name in
                  ('load_texts', 'run_mode', 'alpha_statistics', 'bootstrap_indices',
                   'attention_forward', 'quantize_dequantize', 'paired_kl')}

    def fake(base, number, with_hash=True):
        folder = base / 'models' / f'tk51-C{number}'
        folder.mkdir(parents=True)
        weight = folder / 'model.safetensors'
        weight.write_bytes(f'fake C{number} weight; not a real model'.encode())
        if with_hash:
            # Include another file so selecting the weight line is exercised.
            text = '0' * 64 + '  ' + str(folder / 'config.json') + '\n'
            text += digest(weight) + '  ' + str(weight) + '\n'
            folder.with_name(folder.name + '.sha256').write_text(text)
        return folder

    first = root / 'two_present'
    c1, c2 = fake(first, 1), fake(first, 2)
    state = configure_models(module, first)
    assert list(module.model_paths()) == ['untrained', 'C1', 'C2']
    assert module.model_paths()['untrained'] == str(SNAPSHOT)
    for name, folder in [('C1', c1), ('C2', c2)]:
        assert module.model_paths()[name] == str(folder)
        assert module.EXPECTED_WEIGHTS[name] == digest(folder / 'model.safetensors')
        assert module.weight_hashes(folder)['model.safetensors'] == module.EXPECTED_WEIGHTS[name]
    assert set(state['skipped_models']) == {'C3'}
    assert any('missing model folder' in reason for reason in state['skipped_models']['C3'])

    second = root / 'missing_hash'
    fake(second, 1)
    fake(second, 2, with_hash=False)
    state = configure_models(module, second)
    assert list(module.model_paths()) == ['untrained', 'C1']
    assert set(module.EXPECTED_WEIGHTS) == {'C1'}
    assert set(state['skipped_models']) == {'C2', 'C3'}
    assert any('missing hash file' in reason for reason in state['skipped_models']['C2'])
    assert all(getattr(module, name) is function for name, function in scientific.items())
    result = dict(model_paths=True, expected_hashes=True, missing_folder_skipped=True,
                  missing_hash_file_skipped=True, scientific_functions_unchanged=True,
                  real_model_weights_loaded=False, fixture_root=str(root))
    print('OVERRIDE_SMOKE_PASSED', json.dumps(result), flush=True)
    return result


def install_output_observers(module, args, inventory, smoke_result):
    """Leave TK-49 output contents unchanged; write a separate validity record."""
    original_write = module.write_json
    original_persist = module.persist_outputs
    reference = None if args.cpu_smoke else json.loads(REFERENCE_TEXTS.read_text())['indices']
    state = dict(indices_equal=None, untrained=None, error=None)

    def record(final=False):
        result = state['untrained']
        norms = None if result is None else [result['v_norm_even'], result['v_norm_odd']]
        zero = None if result is None else result['alpha'] == 0.0
        norm_checks = None if args.cpu_smoke or norms is None else [
            math.isfinite(value) and abs(value - expected) <= NORM_TOLERANCE
            for value, expected in zip(norms, EXPECTED_NORMS)]
        passed = (zero is True and
                  (args.cpu_smoke or state['indices_equal'] is True and all(norm_checks or [False])))
        value = dict(cpu_smoke=args.cpu_smoke, final=final, passed=passed,
                     untrained_alpha=None if result is None else result['alpha'],
                     untrained_alpha_zero=zero, v_half_norms=norms,
                     expected_v_half_norms=list(EXPECTED_NORMS),
                     norm_absolute_tolerance=NORM_TOLERANCE, v_half_norms_match=norm_checks,
                     text_indices_equal_tk49=state['indices_equal'],
                     reference_texts_path=str(REFERENCE_TEXTS),
                     reference_texts_sha256=None if args.cpu_smoke else digest(REFERENCE_TEXTS),
                     real_reference_checks_applicable=not args.cpu_smoke,
                     direction_path=str(DIRECTION_PATH), direction_sha256=DIRECTION_SHA256,
                     wrapper_sha256=digest(__file__), override_smoke=smoke_result,
                     error=state['error'], **inventory)
        original_write(args.out / 'validity.json', value)
        print('VALIDITY', json.dumps(value), flush=True)
        return value

    def write_json(path, value):
        if Path(path).name == 'texts.json' and not args.cpu_smoke:
            state['indices_equal'] = value['indices'] == reference
            if not state['indices_equal']:
                record()
                raise AssertionError('text indices differ from TK-49 texts.json')
        original_write(path, value)

    def persist_outputs(out, primary, alpha, layers, head_rows, emulation, provenance, per_text):
        original_persist(out, primary, alpha, layers, head_rows, emulation, provenance, per_text)
        state['untrained'] = dict(alpha['untrained'])
        record()

    module.write_json = write_json
    module.persist_outputs = persist_outputs
    return state, record


def main():
    # Parse before importing the staged module, so local --help is dependency-free.
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--cpu-smoke', action='store_true')
    modes.add_argument('--texts-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--predictions', type=Path,
                        default=BASE / 'results/baseline-e0-math5000-3676530/predictions.jsonl')
    parser.add_argument('--validation', type=Path, default=BASE / 'data/math_lighteval/v1/test.parquet')
    args = parser.parse_args()
    module = load_direction()
    args.out.mkdir(parents=True, exist_ok=True)
    smoke_result = override_smoke(module) if args.cpu_smoke else None
    inventory = configure_models(module)
    for name, reasons in inventory['skipped_models'].items():
        print('SKIP_MODEL', name, '; '.join(reasons), flush=True)
    state, record = install_output_observers(module, args, inventory, smoke_result)
    record()
    try:
        module.main()
    except Exception as error:
        state['error'] = f'{type(error).__name__}: {error}'
        record(final=True)
        raise
    validity = record(final=True)
    if not args.texts_only:
        assert validity['passed'], 'alpha/text/v-norm validity checks failed; see validity.json'
    if args.cpu_smoke:
        print('CPU_SMOKE_PASSED', json.dumps(dict(tk49_smoke=True, overrides=smoke_result,
              untrained_alpha_zero=validity['untrained_alpha_zero'],
              real_model_weights_loaded=False)), flush=True)


if __name__ == '__main__':
    main()
