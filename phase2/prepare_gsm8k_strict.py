"""Keep verl's GSM8K rows but make the required reward format explicit.

Run on an allocated compute node. The original parquets remain untouched.
"""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


OLD = 'Let\'s think step by step and output the final answer after "####".'
NEW = (
    'Work out the answer, then end with exactly one line of the form #### 42, '
    'replacing 42 with the numerical answer. Do not put words or a currency '
    'symbol between #### and the number.'
)
NEW_V2 = (
    'Work out the answer, then end with exactly one final line that starts with #### '
    'followed by a space and the numerical answer, written with digits only. '
    'Do not put words or a currency symbol between #### and the number.'
)
SUFFIXES = {'v1': NEW, 'v2': NEW_V2}


def rewrite(source: Path, target: Path, version: str = 'v1') -> int:
    suffix = SUFFIXES[version]
    table = pq.read_table(source)
    prompts = table['prompt'].to_pylist()
    for messages in prompts:
        assert len(messages) == 1 and messages[0]['role'] == 'user'
        content = messages[0]['content']
        assert content.endswith(OLD), content[-200:]
        messages[0]['content'] = content[: -len(OLD)] + suffix
    index = table.schema.get_field_index('prompt')
    column = pa.array(prompts, type=table.schema.field('prompt').type)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.set_column(index, 'prompt', column), target)
    check = pq.read_table(target)
    assert check.num_rows == table.num_rows
    assert check['prompt'][0].as_py()[0]['content'].endswith(suffix)
    return table.num_rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--version', choices=SUFFIXES, default='v1')
    args = parser.parse_args()
    print(f'{args.target}: {rewrite(args.source, args.target, args.version)} rows')
