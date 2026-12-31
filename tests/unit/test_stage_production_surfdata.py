"""scripts/data/stage_production_surfdata.sh without a network: what it does with a bad download and when the file is there."""
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/data/stage_production_surfdata.sh"


def _run(tmp_path, curl, *args):
    """The command with ``curl`` replaced by a shell script of that body ($1 = the file it has to write)."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "curl").write_text('#!/bin/bash\nwhile [[ "$1" != -o ]]; do shift; done; shift\n' + curl + "\n")
    (bin_ / "curl").chmod(0o755)
    return subprocess.run(["bash", str(SCRIPT), str(tmp_path / "in"), *args], capture_output=True, text=True,
                          env={**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"})


def test_a_failed_or_wrong_download_stops_with_the_name_of_the_file(tmp_path):
    for curl, why in (('echo part > "$1"; exit 22', "download of"), ('echo error page > "$1"', "not the expected file")):
        r = _run(tmp_path, curl)
        assert r.returncode == 4 and why in r.stderr and "legoesm_surfdata_c260716.nc" in r.stderr
        assert [p for p in (tmp_path / "in").rglob("*") if p.is_file()] == []       # nothing left that looks like data


def test_a_file_that_is_there_is_kept_or_refused_but_never_overwritten(tmp_path):
    (tmp_path / "in").mkdir()
    old = tmp_path / "in" / "legoesm_surfdata_c260716.nc"
    old.write_text("something else")
    r = _run(tmp_path, "exit 99", "--download-only")
    assert r.returncode == 4 and "move it away" in r.stderr and old.read_text() == "something else"
    out = tmp_path / "in" / "legoesm_surfdata_c261231.nc"
    out.write_text("made before")
    r = _run(tmp_path, "exit 99")
    assert r.returncode == 0 and out.read_text() == "made before" and not (tmp_path / "in" / "hwsd2" / "HWSD2.sqlite").exists()
