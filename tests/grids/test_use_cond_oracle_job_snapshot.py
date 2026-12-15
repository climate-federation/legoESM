"""The -DUSE_COND oracle job runs its body from a pristine export.

scripts/cluster/fv3_native/run_use_cond_oracle.sh: a prologue exports
`git archive` of the recorded commit and re-execs the script FROM that
export; the body refuses inherited markers that point at an edited,
stale or non-fresh export (codex r7/r8).  Exercised on a throwaway git
repo holding only the script, with dummy site paths: a body that is
reached stops at "PINNED TREE MISSING" (rc 1), a refused one at rc 2.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[2]
          / "scripts/cluster/fv3_native/run_use_cond_oracle.sh")
REL = "scripts/cluster/fv3_native/run_use_cond_oracle.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs git + bash")


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True,
                   capture_output=True)


@pytest.fixture()
def site(tmp_path):
    repo = tmp_path / "repo"
    (repo / REL).parent.mkdir(parents=True)
    shutil.copy(SCRIPT, repo / REL)
    (repo / "harness.py").write_text("print('recorded')\n")
    (repo / "packages/core").mkdir(parents=True)
    (repo / "packages/core/mod.py").write_text("")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit",
         "-qm", "c")
    for d in ("src", "drv", "inc", "pin", "out"):
        (tmp_path / d).mkdir()
    (tmp_path / "lib.a").write_text("")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("USE_COND_ORACLE_", "ORACLE_"))}
    env["ORACLE_REPO_SHA"] = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
        capture_output=True, text=True).stdout.strip()
    env.update(FV3_SRC="src", FV3_DRV="drv", FMS_LIB="lib.a", FMS_INC="inc",
               FMS_SRC_INC="inc", NETCDF_FORTRAN="inc", NETCDF_C="inc",
               FV3_ORACLE_ROOT="pin", REPO="repo", PY="python3",
               OUT_DIR="out")
    return tmp_path, repo, env


def _run(cwd, script, env):
    return subprocess.run(["bash", str(script)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=120)


def _first_run(site):
    tmp, repo, env = site
    r = _run(tmp, repo / REL, env)
    # relative inputs were made absolute, the body ran from the export
    assert r.returncode == 1, r.stdout + r.stderr
    assert f"PINNED TREE MISSING ({tmp / 'src'})" in r.stdout
    (rundir,) = (tmp / "out").iterdir()
    (snap,) = rundir.iterdir()
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                         check=True, capture_output=True,
                         text=True).stdout.strip()
    assert snap.name == f"legoesm_{sha}"
    return rundir, snap, sha


def _markers(env, rundir, snap, sha):
    return {**env, "OUT_DIR": str(rundir), "USE_COND_ORACLE_SNAP": str(snap),
            "USE_COND_ORACLE_SHA": sha}


def test_prologue_reexecs_from_the_export(site):
    _first_run(site)


def test_inherited_markers_on_an_edited_export_are_refused(site):
    tmp, repo, env = site
    rundir, snap, sha = _first_run(site)
    # control: the untouched export with its markers still reaches the body
    r = _run(tmp, snap / REL, _markers(env, rundir, snap, sha))
    assert r.returncode == 1, r.stdout + r.stderr
    (snap / "harness.py").write_text("print('edited')\n")
    r = _run(tmp, snap / REL, _markers(env, rundir, snap, sha))
    assert r.returncode == 2 and "differs from git archive" in r.stdout, r.stdout


def test_added_file_and_stale_run_directory_are_refused(site):
    tmp, repo, env = site
    rundir, snap, sha = _first_run(site)
    (snap / "extra.py").write_text("")
    r = _run(tmp, snap / REL, _markers(env, rundir, snap, sha))
    assert r.returncode == 2 and "differs from git archive" in r.stdout, r.stdout
    (snap / "extra.py").unlink()
    (rundir / "old_report.json").write_text("{}")
    r = _run(tmp, snap / REL, _markers(env, rundir, snap, sha))
    assert r.returncode == 2 and "not fresh" in r.stdout, r.stdout


def test_commit_must_be_pinned_at_submission(site):
    tmp, repo, env = site
    r = _run(tmp, repo / REL, {k: v for k, v in env.items()
                               if k != "ORACLE_REPO_SHA"})
    assert r.returncode == 2 and "set at submission" in r.stdout, r.stdout
    assert not any((tmp / "out").iterdir())


def test_body_outside_the_export_is_refused(site):
    tmp, repo, env = site
    rundir, snap, sha = _first_run(site)
    r = _run(tmp, repo / REL, _markers(env, rundir, snap, sha))
    assert r.returncode == 2 and "must run from the snapshot" in r.stdout, r.stdout


def test_relative_py_keeps_the_venv_symlink(site, tmp_path):
    tmp, repo, env = site
    real = Path(shutil.which("python3")).resolve()
    (tmp / "venv/bin").mkdir(parents=True)
    os.symlink(real, tmp / "venv/bin/python")
    probe = tmp / "probe.sh"
    # the prologue's PY block, run in isolation on a relative venv path
    block = SCRIPT.read_text().split("# PY: absolute", 1)[1]
    block = 'case "$PY" in' + block.split('case "$PY" in', 1)[1].split(
        "export OUT_DIR PY", 1)[0]
    for first in ("PY=venv/bin/python",
                  # bare name, RELATIVE PATH entry: resolved once, here
                  "PATH=venv/bin:$PATH; PY=python"):
        probe.write_text(first + "\n" + block + 'echo "$PY"\n')
        r = subprocess.run(["bash", str(probe)], cwd=tmp,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert r.stdout.strip().splitlines()[-1] == str(
            tmp / "venv/bin/python"), first
