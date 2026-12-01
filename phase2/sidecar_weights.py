#!/usr/bin/env python3
"""TK-57: the weight-file SHA-256s that a model folder's sidecar records, printed as the JSON EXPECTED_WEIGHTS that
phase2/run_score_corpus.sh and phase2/score_fixed_text.py take.

Why: v3's checkpoints of runs 2 to 12 do not exist when their scoring jobs are submitted, so their weight hashes can
only be read at run time; phase2/run_score_corpus_sidecar.sh calls this inside the scoring job. The copy steps
(copy_run_checkpoints_block.sh, and copy_run_checkpoints_cpu.sh for run 1) verify the home copy against the training
checkpoint file by file, then write FOLDER.sha256 with one line per file, "<sha256>  FOLDER/<name>". The scorer
hashes the weight files again and refuses a mismatch, so this only has to read the sidecar faithfully.

Refused: a missing or empty sidecar; a line that is not "<64 lower-case hex>  <absolute path>"; a path outside
FOLDER; a weight file in a subfolder; a weight file listed twice; a sidecar with no weight file; weight files that
differ from FOLDER's top-level *.safetensors. Standard library only.

Usage: python3 -I sidecar_weights.py FOLDER      prints {"<name>.safetensors": "<sha256>", ...}
       python3 -I sidecar_weights.py --self-test
"""
import json
import re
import sys
import tempfile
from pathlib import Path

LINE = re.compile(r"([0-9a-f]{64})  (/\S.*)")


def expected_weights(folder):
    """{weight file name: SHA-256} from FOLDER.sha256, checked against FOLDER's top-level *.safetensors."""
    folder = Path(folder)
    sidecar = Path(str(folder) + ".sha256")
    lines = sidecar.read_text().splitlines()
    if not lines:
        raise ValueError("%s is empty" % sidecar)
    found = {}
    for number, line in enumerate(lines, 1):
        match = LINE.fullmatch(line)
        if not match:
            raise ValueError('%s line %d is not "<sha256>  <absolute path>": %r' % (sidecar, number, line))
        digest, path = match.group(1), Path(match.group(2))
        if folder not in path.parents:
            raise ValueError("%s line %d: %s is not inside %s" % (sidecar, number, path, folder))
        if not path.name.endswith(".safetensors"):
            continue
        if path.parent != folder:
            raise ValueError("%s line %d: weight file %s is in a subfolder" % (sidecar, number, path))
        if path.name in found:
            raise ValueError("%s line %d: %s is listed twice" % (sidecar, number, path.name))
        found[path.name] = digest
    if not found:
        raise ValueError("%s lists no weight file" % sidecar)
    on_disk = sorted(p.name for p in folder.glob("*.safetensors"))
    if sorted(found) != on_disk:
        raise ValueError("%s lists %s, but %s holds %s" % (sidecar, sorted(found), folder, on_disk))
    return dict(sorted(found.items()))


def self_test():
    failures = []
    cases = 0

    def write(folder, entries):
        """A sidecar in the copy steps' format: f'{digest}  {target / name}' per line."""
        Path(str(folder) + ".sha256").write_text("".join("%s  %s\n" % (d, folder / n) for n, d in entries))

    def refused(name, folder, words, error_type=ValueError):
        nonlocal cases
        cases += 1
        try:
            expected_weights(folder)
        except error_type as error:
            if words not in str(error):
                failures.append("%s: refused with the wrong reason: %s" % (name, error))
            return
        failures.append("%s: not refused" % name)

    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp) / "models"
        one = models / "v3-S2C0-s11-step44"
        one.mkdir(parents=True)
        for name in ("chat_template.jinja", "config.json", "model.safetensors", "tokenizer.json"):
            (one / name).write_text(name)
        good = [("chat_template.jinja", "a" * 64), ("config.json", "b" * 64), ("model.safetensors", "c" * 64),
                ("tokenizer.json", "d" * 64)]
        write(one, good)
        cases += 1
        got = expected_weights(one)
        if got != {"model.safetensors": "c" * 64}:
            failures.append("single weight file: got %r" % got)
        cases += 1
        if json.loads(json.dumps(got, sort_keys=True)) != got:
            failures.append("single weight file: JSON round trip")

        two = models / "untrained"
        two.mkdir()
        for name in ("config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            (two / name).write_text(name)
        write(two, [("model-00002-of-00002.safetensors", "2" * 64), ("config.json", "0" * 64),
                    ("model-00001-of-00002.safetensors", "1" * 64)])
        cases += 1
        got = expected_weights(two)
        if list(got.items()) != [("model-00001-of-00002.safetensors", "1" * 64),
                                 ("model-00002-of-00002.safetensors", "2" * 64)]:
            failures.append("two shards, sorted: got %r" % got)

        missing = models / "never-copied"
        missing.mkdir()
        refused("missing sidecar", missing, "", error_type=FileNotFoundError)

        Path(str(one) + ".sha256").write_text("")
        refused("empty sidecar", one, "is empty")
        Path(str(one) + ".sha256").write_text("%s %s\n" % ("c" * 64, one / "model.safetensors"))
        refused("one space", one, "is not")
        Path(str(one) + ".sha256").write_text("%s  %s\n" % ("C" * 64, one / "model.safetensors"))
        refused("upper-case hex", one, "is not")
        Path(str(one) + ".sha256").write_text("%s  %s\n" % ("c" * 63, one / "model.safetensors"))
        refused("63 hex digits", one, "is not")
        Path(str(one) + ".sha256").write_text("%s  model.safetensors\n" % ("c" * 64))
        refused("relative path", one, "is not")
        Path(str(one) + ".sha256").write_text("%s  %s\n\n" % ("c" * 64, one / "model.safetensors"))
        refused("blank line", one, "is not")
        write(one, good + [("../v3-S2C0-s12-step44/model.safetensors", "e" * 64)])
        refused("weight file of another folder via ..", one, "subfolder")
        Path(str(one) + ".sha256").write_text("%s  %s\n" % ("c" * 64, models / "v3-S0C0-s11-step44" / "model.safetensors"))
        refused("path outside the folder", one, "not inside")
        write(one, good + [("sub/model.safetensors", "e" * 64)])
        refused("weight file in a subfolder", one, "subfolder")
        write(one, good + [("model.safetensors", "e" * 64)])
        refused("weight file listed twice", one, "listed twice")
        write(one, [n for n in good if not n[0].endswith(".safetensors")])
        refused("no weight file listed", one, "lists no weight file")
        write(one, good + [("extra.safetensors", "e" * 64)])
        refused("listed weight file not on disk", one, "but")
        write(one, good)
        (one / "extra.safetensors").write_text("extra")
        refused("weight file on disk not listed", one, "but")

    if failures:
        for failure in failures:
            print("SELF_TEST_FAILED sidecar_weights: %s" % failure)
        return 1
    print("SELF_TEST_PASSED sidecar_weights: %d cases" % cases)
    return 0


def main(argv):
    if argv[1:] == ["--self-test"]:
        return self_test()
    if len(argv) != 2 or argv[1].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        weights = expected_weights(argv[1])
    except (OSError, ValueError) as error:
        print("sidecar_weights: %s" % error, file=sys.stderr)
        return 1
    print(json.dumps(weights, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
