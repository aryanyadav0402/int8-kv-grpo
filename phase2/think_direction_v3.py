#!/usr/bin/env python3
"""TK-56 model catalog adapter; all TK-49 numerical code is reused unchanged."""
import argparse
import hashlib
import importlib.util
import re
from pathlib import Path

BASE = Path('/home/USER/mismatch-lab')
ADAPTER = BASE / 'code/tk51-alpha/think_direction_c.py'
ADAPTER_SHA = '2476d47cbd5b2990e2e7cac5b9e767ed4b4d4bc0a9cfdb3857cea0c22baaee1c'
SNAPSHOT = Path('/disk/scratch/USER/mismatch-lab/hf/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')

def catalog(base=BASE):
    return {'untrained': str(SNAPSHOT), **{
        f'{arm}_s{seed}': str(Path(base) / 'models' / f'v3-{arm}-s{seed}-step44')
        for seed in (11, 12, 13) for arm in ('S0C0', 'S0T0', 'S2C0', 'S2C1')}}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-paths-only', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.validate_paths_only:
        paths = catalog()
        assert len(paths) == 13 and len(set(paths.values())) == 13
        for name, folder in paths.items():
            if name != 'untrained':
                assert re.fullmatch(r'/home/USER/mismatch-lab/models/v3-(S0C0|S0T0|S2C0|S2C1)-s(11|12|13)-step44', folder)
            print('MODEL_PATH_ACCEPTED', name, folder)
        return
    if args.out is None:
        parser.error('--out is required')
    assert hashlib.sha256(ADAPTER.read_bytes()).hexdigest() == ADAPTER_SHA
    spec = importlib.util.spec_from_file_location('tk51_adapter_for_v3', ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def overrides(base=BASE):
        paths = catalog(base)
        hashes, hash_files = {}, {}
        for name, folder in paths.items():
            if name == 'untrained':
                continue
            folder = Path(folder)
            sidecar = Path(str(folder) + '.sha256')
            assert folder.is_dir() and sidecar.is_file(), f'missing copied model or sidecar: {folder}'
            hashes[name] = module.expected_weight_hash(sidecar, folder)
            hash_files[name] = dict(path=str(sidecar), sha256=module.digest(sidecar))
        return paths, hashes, {}, hash_files
    module.model_overrides = overrides
    module.main()

if __name__ == '__main__':
    main()
