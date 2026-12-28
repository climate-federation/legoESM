"""Exercise the configured two-device CI shell step with planted pytest outcomes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

#: no setting of the repository decides which tests count
_ALL_TESTS = ["-o", "addopts=", "-o", "python_functions=test", "-o", "python_classes=Test",
              "-o", "empty_parameter_set_mark=fail_at_collect", "-o", "junit_logging=no"]


def _jobs():
    return yaml.safe_load((Path(__file__).resolve().parents[2]
                           / ".github/workflows/dycore-gate.yml").read_text())["jobs"]


def test_the_parts_run_every_file_of_the_gate_once():
    """Named parts plus ``rest`` cover the folder: no file twice, none left out."""
    parts = _jobs()["dycore-gate-part"]["strategy"]["matrix"]["include"]
    named = [f for p in parts for f in p["files"].split()]
    rest, = (p for p in parts if not p["files"])
    here = Path(__file__).parent
    folder = {str(p.relative_to(here)) for p in here.rglob("test_*.py")}
    assert not list(here.rglob("*_test.py")), "`rest` lists test_*.py"
    assert len(named) == len(set(named)) and set(named) < folder
    assert sorted(rest["ignore"].split()) == sorted(named)


def _legs(job):
    """The names of a matrix job's legs; each must hand on its own output."""
    matrix = job["strategy"]["matrix"]
    legs = matrix.get("grid") or [p["part"] for p in matrix["include"]]
    step = next(s for s in job["steps"] if "GITHUB_OUTPUT" in s.get("run", ""))
    assert job["outputs"] == {
        n: "${{ steps.%s.outputs.%s }}" % (step["id"], n) for n in legs}
    assert not step.get("if") and not step.get("continue-on-error")
    assert not job.get("continue-on-error")
    return legs


def _always_judges(job):
    """The one step of a verdict job, which nothing may skip or forgive."""
    step, = job["steps"]
    assert job["if"] == "always()" and not job.get("continue-on-error")
    assert not step.get("if") and not step.get("continue-on-error")
    return step


@pytest.mark.parametrize("parts,devices,missing,green", [
    ("success", "success", None, True), ("failure", "success", None, False),
    ("success", "cancelled", None, False), ("skipped", "skipped", None, False),
    ("success", "success", "momentum", False)])
def test_the_gate_is_green_only_if_every_part_is(parts, devices, missing, green):
    """``missing``: a leg no runner picked up, in a job reported as success."""
    jobs = _jobs()
    job = jobs["dycore-gate"]
    assert set(job["needs"]) == {"dycore-gate-part", "dycore-gate-two-device"}
    assert not jobs["dycore-gate-two-device"].get("if")
    step = _always_judges(job)
    assert step["env"] == {"NEEDS": "${{ toJSON(needs) }}"} and step["shell"] == "python"
    needs = {"dycore-gate-part": {"result": parts, "outputs": {
                 n: "passed" for n in _legs(jobs["dycore-gate-part"]) if n != missing}},
             "dycore-gate-two-device": {"result": devices, "outputs": {}}}
    result = subprocess.run([sys.executable, "-c", step["run"]], timeout=30, text=True,
                            env={**os.environ, "NEEDS": json.dumps(needs)}, capture_output=True)
    assert (result.returncode == 0) is green, result.stdout + result.stderr


@pytest.mark.parametrize("classifier,run,matrix,missing,green", [
    ("success", "true", "success", None, True), ("success", "false", "skipped", None, True),
    ("success", "true", "success", "icon", False), ("success", "true", "failure", None, False),
    ("success", "true", "skipped", None, False), ("failure", "", "skipped", None, False)])
def test_the_matrix_verdict_needs_every_grid(classifier, run, matrix, missing, green):
    jobs = _jobs()
    job = jobs["dycore-gate-matrix-verdict"]
    step = _always_judges(job)
    script = (step["run"].replace("${{ needs.classify.result }}", classifier)
              .replace("${{ needs.classify.outputs.run }}", run)
              .replace("${{ needs.dycore-gate-matrix.result }}", matrix))
    assert "${{" not in script
    assert step["env"] == {"GRIDS": "${{ toJSON(needs.dycore-gate-matrix.outputs) }}"}
    grids = {n: "passed" for n in _legs(jobs["dycore-gate-matrix"]) if n != missing}
    result = subprocess.run(["bash", "-e", "-o", "pipefail", "-c", script], timeout=30, text=True,
                            env={**os.environ, "GRIDS": json.dumps(grids, indent=2)},
                            capture_output=True)
    assert (result.returncode == 0) is green, result.stdout + result.stderr


def _run_with_planted_pytest(step, env, outcome, tmp_path):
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
            ("JAX_ENABLE_X64", "JAX_PLATFORMS", "XLA_FLAGS", "PYTEST_ADDOPTS")},
}))
outcome = os.environ["PLANTED_PYTEST_OUTCOME"]
if outcome == "failure":
    sys.exit(1)
if outcome != "missing":
    report = Path(next(a.split("=", 1)[1] for a in sys.argv
                       if a.startswith("--junitxml=")))
    report.parent.mkdir(parents=True, exist_ok=True)
    files = [a[:-3].replace("/", ".") for a in sys.argv if a.endswith(".py")]
    case = "".join(f'<testcase classname="{f}" name="passed"/>'
                   for f in files[outcome == "one missing":])
    for file, key, module, test in json.loads(os.environ.get("PLANTED_COMMITTED", "[]")):
        if f"tests.dycore_gate.{module}" in files[outcome == "one missing":]:
            runs = [n for n in json.loads(Path("tests/dycore_gate", file).read_text())[key]
                    if module != "test_momentum_precision" or not n.endswith(".fp64")]
            case += "".join(
                f'<testcase classname="tests.dycore_gate.{module}" name="{test}[{n}]"/>'
                for n in runs[outcome == "renamed":])
    # what a passed case may carry besides its verdict
    case = case.replace('"/>', '"><properties/><system-out/></testcase>')
    if outcome.startswith(("skip", "xfail")):
        kind, _, outcome = outcome.partition(" ")
        name, _, message = outcome.partition("|")
        module, _, name = name.rpartition("::")
        case += (f'<testcase classname="tests.dycore_gate.{module}" name="{name}">'
                 f'<skipped type="pytest.{kind}" '
                 f'message="{message}"/></testcase>')
    elif outcome == "empty":
        case = ""
    report.write_text('<testsuites><testsuite>' + case
                      + '</testsuite></testsuites>')
print("7 passed" + ", 1 deselected" * (outcome == "deselected") + " in 0.01s")
print("Cleanup checks passed; 0 deselected by the filter")  # what else a log may say
''')
    python.chmod(0o755)
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]], cwd=tmp_path,
        env={**os.environ, "PYTEST_ADDOPTS": "-k none", **env,
             "PLANTED_PYTEST_OUTCOME": outcome},
        capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("part", _jobs()["dycore-gate-part"]["strategy"]["matrix"]["include"],
                         ids=lambda p: p["part"])
@pytest.mark.parametrize("outcome,accepted", [
    ("pass", True), ("skip", False), ("skip test_x::test_probe|no GPU", False),
    ("skip test_ratchet::test_no_loosening_against_base[budgets.json]"
     "|budgets.json not on abc yet (introducing commit)", True),
    ("skip test_moist_buoyancy::test_moist_pending_only_shrinks_against_base"
     "|moist_pending.json not on abc yet (introducing commit)", True),
    # another base, another file, another module, another test
    ("skip test_ratchet::test_no_loosening_against_base[budgets.json]"
     "|budgets.json not on xyz yet (introducing commit)", False),
    ("skip test_ratchet::test_no_loosening_against_base[budgets.json]"
     "|other.json not on abc yet (introducing commit)", False),
    ("skip test_x::test_no_loosening_against_base[budgets.json]"
     "|budgets.json not on abc yet (introducing commit)", False),
    ("skip test_x::test_probe|None not on abc yet (introducing commit)", False),
    # only the listed moist cases may fail as expected
    ("xfail test_moist_buoyancy::test_moist_probe[pe_x]|MOIST_PENDING", True),
    ("xfail test_moist_buoyancy::test_other|known", False),
    ("xfail test_ratchet::test_no_loosening_against_base[budgets.json]"
     "|budgets.json not on abc yet (introducing commit)", False),
    ("xfail test_x::test_moist_probe[pe_x]|known energy drift", False),
    ("empty", False), ("missing", False), ("failure", False), ("one missing", False),
    ("deselected", False), ("renamed", None)])
def test_a_gate_part_accepts_no_skipped_probe(tmp_path, part, outcome, accepted):
    step = _jobs()["dycore-gate-part"]["steps"][-1]
    env = {"PART": part["part"], "FILES": part["files"], "IGNORE": part.get("ignore", ""),
           "DYCORE_GATE_BASE_REF": "abc"}
    assert set(env) < set(step["env"])
    if outcome == "renamed":    # the first committed run of a file is not there
        accepted = part["part"] not in ("conservation", "momentum")
    folder = tmp_path / "tests/dycore_gate"
    folder.mkdir(parents=True)
    here = sorted(p.name for p in Path(__file__).parent.glob("test_*.py"))
    if not part["files"]:       # `rest` finds a file in a new sub-folder
        (folder / "new one").mkdir()
        here = sorted([*here, "new one/test_planted.py"])
    for name in here:
        (folder / name).touch()
    for name in ("budgets.json", "momentum_budgets.json"):
        shutil.copy(Path(__file__).with_name(name), folder)
    env["PLANTED_COMMITTED"] = json.dumps([
        ["budgets.json", "probes", "test_conservation_budgets", "test_probe_within_budget"],
        ["momentum_budgets.json", "runs", "test_momentum_precision",
         "test_drift_within_limits"]])
    env["GITHUB_OUTPUT"] = str(tmp_path / "outputs")
    result = _run_with_planted_pytest(step, env, outcome, tmp_path)
    assert (result.returncode == 0) is accepted, result.stdout + result.stderr
    said = Path(env["GITHUB_OUTPUT"])
    assert (said.exists() and said.read_text()) == (accepted and f"{part['part']}=passed\n")
    invocation = json.loads((tmp_path / "invocation.json").read_text())
    ran = invocation["args"]
    assert invocation["env"]["PYTEST_ADDOPTS"] == ""
    files = part["files"].split() or [n for n in here if n not in part["ignore"].split()]
    assert [a for a in ran if "tests/" in a] == [f"tests/dycore_gate/{f}" for f in files]
    # no selection, neither here nor from the repository's options
    assert ran[:12] == ["-m", "pytest", *_ALL_TESTS]
    assert not [a for a in ran[1:] if a.startswith(("-k", "-m", "--deselect"))]


def test_the_option_really_drops_the_repositorys_selection(tmp_path):
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\naddopts = -k 'not probe'\npython_functions = test_o\n")
    (tmp_path / "test_planted.py").write_text(
        "def test_probe(): pass\ndef test_other(): pass\n")
    for options, passed in (([], 1), (_ALL_TESTS, 2)):
        out = subprocess.run([sys.executable, "-m", "pytest", *options, str(tmp_path)],
                             cwd=tmp_path, capture_output=True, text=True, timeout=60).stdout
        assert f"{passed} passed" in out, out


def test_the_option_refuses_an_empty_list_of_cases(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\nempty_parameter_set_mark = xfail\n")
    (tmp_path / "test_planted.py").write_text(
        "import pytest\ndef test_other(): pass\n"
        "@pytest.mark.parametrize('name', [])\ndef test_probe(name): pass\n")
    for options, status in (([], 0), (_ALL_TESTS, 2)):
        assert subprocess.run([sys.executable, "-m", "pytest", *options, str(tmp_path)],
                              cwd=tmp_path, capture_output=True, timeout=60).returncode == status


def test_the_last_line_counts_what_a_hook_left_out(tmp_path):
    """Options cleared, a ``conftest.py`` can still drop a probe: exit status 0
    and a report that does not mention it."""
    (tmp_path / "conftest.py").write_text(
        "def pytest_collection_modifyitems(config, items):\n"
        "    dropped = [i for i in items if 'probe' in i.name]\n"
        "    items[:] = [i for i in items if i not in dropped]\n"
        "    config.hook.pytest_deselected(items=dropped)\n")
    (tmp_path / "test_planted.py").write_text(
        "def test_probe(): pass\ndef test_other(): pass\n")
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "--junitxml=r.xml", "."],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "test_probe" not in (tmp_path / "r.xml").read_text()
    assert " passed" in (last := out.stdout.splitlines()[-1]) and " deselected" in last


@pytest.mark.parametrize("outcome,accepted", [
    ("pass", True),
    ("skip", False),
    ("empty", False),
    ("missing", False),
    ("failure", False),
    ("one missing", False),
    ("deselected", False),
])
def test_two_device_workflow_rejects_incomplete_runs(tmp_path, outcome, accepted):
    step = next(s for s in _jobs()["dycore-gate-two-device"]["steps"]
                if s.get("name") == "Two-device driver regressions (no skips)")
    assert not step.get("if"), "two-device coverage must not be conditional"
    assert not step.get("continue-on-error", False), "regressions must fail CI"
    result = _run_with_planted_pytest(step, step["env"], outcome, tmp_path)
    assert (result.returncode == 0) is accepted, result.stdout + result.stderr
    invocation = json.loads((tmp_path / "invocation.json").read_text())
    assert invocation["env"] == {
        "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "PYTEST_ADDOPTS": "",
    }
    assert invocation["args"][:12] == ["-m", "pytest", *_ALL_TESTS]
    assert {a for a in invocation["args"] if a.endswith(".py")} == {
        "tests/parallel/test_latlon_spmd_moisture.py",
        "tests/parallel/test_latlon_dry_default_digests.py",
        "tests/parallel/test_icon_nh_spmd_parity.py",
    }


@pytest.mark.parametrize("changed, needed", [("docs/a.md", "false"), ("packages/x.py", "true")])
def test_a_pull_request_is_compared_with_the_main_it_is_merged_into(tmp_path, changed, needed):
    """Main moved on after the PR's last event: its commits are not the PR's."""
    jobs, repo = _jobs(), tmp_path / "repo"
    tier1 = jobs["dycore-gate-part"]["steps"][-1]["env"]["DYCORE_GATE_BASE_REF"]
    assert tier1.startswith("${{ github.event_name == 'pull_request' && 'HEAD^1' || ")
    git = lambda *a: subprocess.run(  # noqa: E731
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
         *a], cwd=repo, check=True, capture_output=True)

    def commit(name, text="x"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
        git("add", name)
        git("commit", "-qm", name)

    repo.mkdir()
    git("init", "-qb", "main")
    rule = "scripts/matrix/dycore_gate.py"
    commit(rule, (Path(__file__).resolve().parents[2] / rule).read_text())
    git("tag", "opened")
    git("checkout", "-qb", "pr")
    commit(changed)
    git("checkout", "-q", "main")
    commit("packages/of_main.py")
    git("merge", "-q", "--no-ff", "-m", "merge", "pr")
    script = (jobs["classify"]["steps"][-1]["run"]
              .replace("${{ github.event_name }}", "pull_request")
              .replace("${{ github.event.pull_request.base.sha }}", "opened"))
    assert "${{" not in script
    (tmp_path / "bin").mkdir()          # the step's `python` (setup-python's)
    (tmp_path / "bin/python").symlink_to(sys.executable)
    out = tmp_path / "out"
    subprocess.run(["bash", "-c", script], cwd=repo, check=True, capture_output=True,
                   env={**os.environ, "GITHUB_OUTPUT": str(out), "RUNNER_TEMP": str(tmp_path),
                        "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})
    assert out.read_text() == f"run={needed}\n"
