"""Exercise the graupel runner's outcome and timeout gates without worktrees."""
import os
import shlex
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts/cluster/icon_physics/mutants_graupel_review.sbatch"


def _shell(body, *args):
    # Load definitions only: never execute the runner's worktree operations.
    definitions = RUNNER.read_text().split('if [ -n "${CTRL:-}" ]; then', 1)[0]
    return subprocess.run(["bash", "-c", definitions + "\nPY=" + shlex.quote(sys.executable) + "\n" + body, "runner", *map(str, args)],
                          env=dict(os.environ, EXPECT_SHA="test", PY=sys.executable),
                          capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize(("rc", "log", "outcome"), [
    (1, "E   assert 1 == 2\n1 failed in 0.1s\n", "KILLED"),
    (1, "E   Failed: DID NOT RAISE <class 'ValueError'>\n1 failed in 0.1s\n", "KILLED"),
    (1, "E   AssertionError\n1 failed, 1 error in 0.1s\n", "ERROR"),
    (1, "E   assert False\nE   RuntimeError: broken\n2 failed in 0.1s\n", "ERROR"),
    (1, "E   RuntimeError: broken\n1 failed in 0.1s\n", "ERROR"),
    (1, "E   assert False\nE   SystemExit: 2\n2 failed in 0.1s\n", "ERROR"),
    (1, "E   assert False\nE   Oops: custom\n2 failed in 0.1s\n", "ERROR"),
    (1, "E   assert False\nE   RuntimeError\n2 failed in 0.1s\n", "ERROR"),
    (1, "E   assert False\nE   Oops\n2 failed in 0.1s\n", "ERROR"),
    (0, "1 passed in 0.1s\n", "SURVIVED"),
    (124, "", "TIMEOUT"),
    (139, "Fatal Python error: Segmentation fault\n", "ERROR"),
])
def test_mutant_outcome(tmp_path, rc, log, outcome):
    path = tmp_path / "pytest.log"
    path.write_text(log)
    result = _shell('mutant_outcome "$1" "$2"', rc, path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == outcome


@pytest.mark.parametrize("kind", ["assertion", "numpy"])
def test_runner_positive_control(tmp_path, kind):
    path = tmp_path / "test_control.py"
    body = ("assert False" if kind == "assertion"
            else "import numpy as np; np.testing.assert_array_equal([1], [2])")
    path.write_text(f"def test_assertion():\n    {body}\n")
    log = tmp_path / "control.log"
    result = _shell('run_tests "$1" assertion > "$2" 2>&1; mutant_outcome "$?" "$2"', path, log)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "KILLED", log.read_text()


def test_runner_timeout(tmp_path):
    path = tmp_path / "test_control.py"
    path.write_text("import time\ndef test_wait():\n    time.sleep(30)\n")
    log = tmp_path / "timeout.log"
    result = _shell('MUTANT_TIMEOUT=1; run_tests "$1" wait > "$2" 2>&1; mutant_outcome "$?" "$2"', path, log)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "TIMEOUT", log.read_text()


@pytest.mark.parametrize("round_flag", ["", "R2", "R3", "R4"])
def test_mutant_anchors(round_flag):
    """Apply every edit in memory, including multi-edit mutants; never write source."""
    validate = """
import pathlib, sys, types
buffers = {}
class MemoryPath:
    def __init__(self, path):
        self.path = path
    def read_text(self):
        return buffers.setdefault(self.path, pathlib.Path(self.path).read_text())
    def write_text(self, text):
        buffers[self.path] = text
exec(sys.argv[1].replace('import pathlib;', ''),
     {'pathlib': types.SimpleNamespace(Path=MemoryPath)})
"""
    definitions, rest = RUNNER.read_text().split('if [ -n "${CTRL:-}" ]; then', 1)
    body = ("\nPY=" + shlex.quote(sys.executable) + "\nVALIDATE=" + shlex.quote(validate)
            + '\nmutant() { "$PY" -c "$VALIDATE" "$4" || BAD=$((BAD+1)); }\n'
            + 'if [ -n "${CTRL:-}" ]; then' + rest)
    env = dict(os.environ, EXPECT_SHA="test", CTRL="", R2="", R3="", R4="", ONLY_M="")
    if round_flag:
        env[round_flag] = "1"
    result = subprocess.run(["bash", "-c", definitions + body], env=env, cwd=ROOT,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("rc", "log", "outcome", "bad"), [
    (1, "E   assert False\n1 failed in 0.1s\n", "KILLED", 0),
    (1, "E   assert False\n1 failed, 1 error in 0.1s\n", "ERROR", 1),
    (124, "", "TIMEOUT", 1),
    (0, "1 passed in 0.1s\n", "SURVIVED", 1),
])
def test_mutant_accounts_for_outcome(tmp_path, rc, log, outcome, bad):
    # Stub only worktree creation and pytest: execute the real mutant orchestration,
    # edit subprocess, baseline gate, classification, and BAD accounting.
    body = r'''
B=$1
WT=$1
git() {
  if [ "$4" = add ]; then mkdir -p "$7/packages/stub"; fi
}
TEST_RC=$2
TEST_LOG=$3
run_tests() {
  if [ ! -e edited ]; then echo "1 passed in 0.1s"; return 0; fi
  printf '%s' "$TEST_LOG"
  return "$TEST_RC"
}
mutant control unused unused 'open("edited", "w").close()'
echo "ACCOUNT $BAD $LAST_OUTCOME"
'''
    result = _shell(body, tmp_path, rc, log)
    assert result.returncode == 0, result.stderr
    assert f"ACCOUNT {bad} {outcome}" in result.stdout, result.stdout


def test_mutant_outcome_reads_entire_log(tmp_path):
    # More than a pipe buffer: an early grep -q exit must not let pipefail/SIGPIPE
    # hide the unexpected exception behind later assertion failures.
    log = "E   RuntimeError: broken\n" + "E   AssertionError\n" * 10_000 + "2 failed in 0.1s\n"
    test_mutant_outcome(tmp_path, 1, log, "ERROR")
