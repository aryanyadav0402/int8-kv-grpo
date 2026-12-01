"""The self-tests of every reading or staged script that has one. Standard library only.

Each script runs with `sys.executable -I` from the repo root, as on the Mac (`python3 -I`). A test passes on exit
code 0 and the script's pass line, with no SELF_TEST_FAILED line: token_weights.py exits 0 whatever happens, so
the pass line is what counts there. test_every_self_test_runs_here fails when a script gains a self-test that this
file doesn't run, so CI keeps covering all of them. None of these self-tests needs a data file.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Every script found by `grep -rln -E 'SELF_TEST_PASSED|--self-test' --include='*.py' .` outside tests/.
COVERED = {
    "phase2/score_fixed_text.py",
    "phase2/token_weights.py",
    "phase2/sidecar_weights.py",
    "notes/readings_v2/read_tk54.py",
    "notes/readings_v2/read_tk56.py",
    "notes/readings_v2/read_d24_same_path.py",
    "notes/readings_v2/check_tk54_gates.py",
    "notes/readings_2026-11-21_v11/read_first_token_share.py",
    "notes/readings_2026-11-21_v11/speed_gain.py",
}


def run(*args):
    result = subprocess.run([sys.executable, "-I", *args], cwd=ROOT, capture_output=True, text=True, timeout=300)
    return result, result.stdout.splitlines()


def check(script, *args, pass_line="SELF_TEST_PASSED"):
    """Run `script --self-test [args]`; whole-line prefixes, since one pass line can sit inside another."""
    result, lines = run(script, "--self-test", *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert any(line.startswith(pass_line) for line in lines), result.stdout
    assert not any(line.startswith("SELF_TEST_FAILED") for line in lines), result.stdout


def test_score_fixed_text_self_test():
    result, lines = run("phase2/score_fixed_text.py", "--self-test")
    assert result.returncode == 0, result.stdout + result.stderr
    # Whole-line prefixes: "SELF_TEST_PASSED" is also a substring of "CORPUS_SELF_TEST_PASSED".
    assert any(line.startswith("CORPUS_SELF_TEST_PASSED") for line in lines), result.stdout
    assert any(line.startswith("SELF_TEST_PASSED") for line in lines), result.stdout


def test_read_tk56_self_test(tmp_path):
    result, lines = run("notes/readings_v2/read_tk56.py", "--self-test", str(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SELF_TEST_PASSED" in lines and "SELF_TEST_FAILED" not in lines, result.stdout


def test_read_d24_same_path_self_test(tmp_path):
    """D24's same-path reading on synthetic TK-57 run folders: T, the gate, identity checks."""
    check("notes/readings_v2/read_d24_same_path.py", str(tmp_path))


def test_token_weights_self_test():
    check("phase2/token_weights.py")


def test_sidecar_weights_self_test():
    """The TK-57 launcher's sidecar parser: 17 cases on synthetic folders."""
    check("phase2/sidecar_weights.py")


def test_read_tk54_self_test(tmp_path):
    check("notes/readings_v2/read_tk54.py", str(tmp_path))


def test_check_tk54_gates_self_test(tmp_path):
    check("notes/readings_v2/check_tk54_gates.py", str(tmp_path))


def test_read_first_token_share_self_test():
    check("notes/readings_2026-11-21_v11/read_first_token_share.py", pass_line="self-test passed")


def test_speed_gain_self_test():
    check("notes/readings_2026-11-21_v11/speed_gain.py", pass_line="self-test passed")


def test_check_run_self_test():
    """tools/check_run's reader and report on synthetic files: offline, no ssh."""
    check("tools/check_run")


def test_archive_run_self_test():
    """tools/archive_run against a stub ssh and sacct, a fake cluster tree and the real rsync: offline."""
    check("tools/archive_run")


def test_build_tk56_manifest_self_test(tmp_path):
    """tools/build_tk56_manifest on a fake base built from the real TK-56/57 records: offline, v3 never opened."""
    check("tools/build_tk56_manifest", str(tmp_path))


def test_every_self_test_runs_here():
    found = set()
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for name in files:
            path = Path(folder, name)
            rel = path.relative_to(ROOT).as_posix()
            if name.endswith(".py") and not rel.startswith("tests/"):
                text = path.read_text(encoding="utf-8", errors="replace")
                if "SELF_TEST_PASSED" in text or "--self-test" in text:
                    found.add(rel)
    assert found - COVERED == set(), "add a test for the self-test of: %s" % sorted(found - COVERED)
    assert COVERED <= found, "listed but no longer found: %s" % sorted(COVERED - found)
