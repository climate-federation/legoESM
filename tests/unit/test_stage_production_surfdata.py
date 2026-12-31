"""scripts/data/stage_production_surfdata.sh without a network: what it does with a bad download and when the file is there."""
import os
import re
import signal
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/data/stage_production_surfdata.sh"


def _run(tmp_path, curl, *args, wait=True):
    """The command with ``curl`` replaced by a shell script of that body ($1 = the file it has to write)."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    body = '#!/bin/bash\nwhile [[ "$1" != -o ]]; do shift; done; shift\n' + curl + "\n"
    if not (bin_ / "curl").exists() or (bin_ / "curl").read_text() != body:
        (bin_ / "curl").write_text(body)
    (bin_ / "curl").chmod(0o755)
    command = ["bash", str(SCRIPT), str(tmp_path / "in"), *args]
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"}
    if not wait:
        return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True, env=env)
    return subprocess.run(command, capture_output=True, text=True, env=env)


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


def test_two_runs_in_one_folder_keep_their_downloads_private(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    # Validate small local payloads in place of the public datasets, keeping the
    # production script (including its checksum constants) unchanged.
    sources = re.findall(r"^fetch ([0-9a-f]{64}) \\\n\s+(\S+)", SCRIPT.read_text(), re.MULTILINE)
    assert len(sources) == 3
    cases = "\n".join(f'{digest}) expected="{url.rsplit("/", 1)[1]}" ;;' for digest, url in sources)
    (bin_ / "sha256sum").write_text(
        '#!/bin/bash\nread -r digest file\ncase "$digest" in\n' + cases
        + '\n*) exit 1 ;;\nesac\n[[ "$(cat "$file")" == "$expected" ]]\n'
    )
    (bin_ / "sha256sum").chmod(0o755)
    # Exercise concurrent builds too, without importing Python, JAX or the model.
    (bin_ / "builder").write_text(
        '#!/bin/bash\n[[ "$1" == -m ]] && exit 0\n'
        'while [[ "$1" != --out ]]; do shift; done\nprintf built > "$2"\n'
    )
    (bin_ / "builder").chmod(0o755)
    monkeypatch.setenv("PY", str(bin_ / "builder"))
    barrier = tmp_path / "ready"
    barrier.mkdir()
    monkeypatch.setenv("STAGE_TEST_BARRIER", str(barrier))
    curl = '''printf '%s' "${2##*/}" > "$1"
if [[ "$2" == */legoesm_surfdata_c260716.nc ]]; then
    touch "$STAGE_TEST_BARRIER/$$"
    for ((i=0; i<1000; i++)); do
        ready=("$STAGE_TEST_BARRIER"/*)
        [[ ${#ready[@]} == 2 ]] && exit 0
        sleep 0.01
    done
    exit 98
fi'''
    runs = []
    try:
        runs.append(_run(tmp_path, curl, wait=False))
        runs.append(_run(tmp_path, curl, wait=False))
        results = [(run.communicate(timeout=20), run.returncode) for run in runs]
        assert [code for _, code in results] == [0, 0], results
    finally:
        for run in runs:
            if run.poll() is None:
                os.killpg(run.pid, signal.SIGKILL)
                run.communicate()
    expected = {url.rsplit("/", 1)[1]: url.rsplit("/", 1)[1] for _, url in sources}
    expected["legoesm_surfdata_c261231.nc"] = "built"
    assert {p.name: p.read_text() for p in (tmp_path / "in").rglob("*") if p.is_file()} == expected
