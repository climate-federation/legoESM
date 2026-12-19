"""Exercise the configured two-device CI shell step with planted pytest outcomes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


@pytest.mark.parametrize("outcome,accepted", [
    ("pass", True),
    ("skip", False),
    ("empty", False),
    ("missing", False),
    ("failure", False),
])
def test_two_device_workflow_rejects_incomplete_runs(tmp_path, outcome, accepted):
    workflow = yaml.safe_load((Path(__file__).resolve().parents[2]
                               / ".github/workflows/dycore-gate.yml").read_text())
    step = next(s for s in workflow["jobs"]["dycore-gate"]["steps"]
                if s.get("name") == "Two-device driver regressions (no skips)")
    assert not step.get("if"), "two-device coverage must not be conditional"
    assert not step.get("continue-on-error", False), "regressions must fail CI"
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    # Replace only pytest: run the workflow's actual report validator with the
    # real interpreter. A successful pytest exit with skips must still fail CI.
    python.write_text(f"#!{sys.executable}\n" + '''
import json
import os
from pathlib import Path
import sys

if sys.argv[1:3] != ["-m", "pytest"]:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
Path("invocation.json").write_text(json.dumps({
    "args": sys.argv[1:],
    "env": {k: os.environ.get(k) for k in
            ("JAX_ENABLE_X64", "JAX_PLATFORMS", "XLA_FLAGS")},
}))
outcome = os.environ["PLANTED_PYTEST_OUTCOME"]
if outcome == "failure":
    sys.exit(1)
if outcome != "missing":
    report = Path(next(a.split("=", 1)[1] for a in sys.argv
                       if a.startswith("--junitxml=")))
    report.parent.mkdir(parents=True, exist_ok=True)
    case = '<testcase name="passed"/>'
    if outcome == "skip":
        case += '<testcase name="skipped"><skipped/></testcase>'
    elif outcome == "empty":
        case = ""
    report.write_text('<testsuites><testsuite>' + case
                      + '</testsuite></testsuites>')
''')
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]], cwd=tmp_path,
        env={**os.environ, **step["env"], "PLANTED_PYTEST_OUTCOME": outcome},
        capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) is accepted, result.stdout + result.stderr
    invocation = json.loads((tmp_path / "invocation.json").read_text())
    assert invocation["env"] == {
        "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    assert {a for a in invocation["args"] if a.endswith(".py")} == {
        "tests/parallel/test_latlon_spmd_moisture.py",
        "tests/parallel/test_latlon_dry_default_digests.py",
        "tests/parallel/test_icon_nh_spmd_parity.py",
    }
