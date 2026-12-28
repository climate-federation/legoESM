"""Direct tests of the strict TRENDY acceptance boundaries."""

import json

import numpy as np
import pytest

from scripts.validate import trendy_spinup_acceptance as mod
from scripts.validate.land_carbon_flux_closure import FLUXES, POOLS
from scripts.validate.trendy_spinup_acceptance import accepts_cycle


@pytest.mark.parametrize("mean,drift", [(0.0, 0.0), (0.099, -0.049), (-0.099, 0.049)])
def test_accepts_inside_both_thresholds(mean, drift):
    assert accepts_cycle(mean, drift)


@pytest.mark.parametrize("mean,drift", [
    (0.10, 0.0), (-0.10, 0.0), (0.0, 0.05), (0.0, -0.05),
    (0.11, 0.0), (0.0, -0.06), (np.nan, 0.0), (0.0, np.inf),
])
def test_each_violation_independently_refuses(mean, drift):
    assert not accepts_cycle(mean, drift)


@pytest.fixture
def cycle(tmp_path):
    import xarray as xr
    import yaml

    from legoesm.grids.latlon import create_latlon_grid

    grid = create_latlon_grid(4)
    shape = np.asarray(grid.area).shape
    seed = tmp_path / "seed.npz"
    pools = {f"carbon_{p}": np.full(shape[0] * shape[1], 10.0) for p in POOLS}
    np.savez(seed, **pools, metadata_json=json.dumps({"year": 1916}), t_end_s=5 * 365 * 86400)        # 1921: the end of a cycle
    for year in range(1901, 1921):
        segment_start = 1901 + (year - 1901) // 5 * 5
        seg = tmp_path / f"seg{segment_start}"
        seg.mkdir(exist_ok=True)
        if year == segment_start:
            (seg / "config.yaml").write_text(yaml.safe_dump({"restart": {"from": str(seed)}}))
        fields = {}
        for key in FLUXES + ("c_fire", "NBP"):
            value = {"c_gpp": 1.0, "c_r_auto": 0.75, "c_fire": 0.25, "NBP": 0.01}.get(key, 0.0)
            fields[key] = (("time", "lat", "lon"), np.full((1,) + shape, value))
        ds = xr.Dataset(fields | {"land_fraction": (("lat", "lon"), np.ones(shape)), "n_steps": ("time", [8760.0])},
                        coords={"time": [0], "lat": np.rad2deg(np.asarray(grid.lat2d)[:, 0]),
                                "lon": np.rad2deg(np.asarray(grid.lon2d)[0])},
                        attrs={"tape_freq": "annual", "tape_average": "mean", "year_label": str(year), "dt": 3600.0})
        ds.to_netcdf(seg / f"lmip_biophys.annual.{year}.nc")
        seed = seg / f"restart_{year + 1}_d000h00.npz"
        np.savez(seed, **pools, metadata_json=json.dumps({"year": segment_start}),
                 t_end_s=(year - segment_start + 1) * 365 * 86400)
    return tmp_path


def test_full_cycle_closes_across_reset_segment_clocks(cycle):
    from legoesm import constants

    values, paths = mod.checked_annual_nbp(cycle)
    np.testing.assert_allclose(values, 0.01 * 365 * 4 * np.pi * constants.R_earth ** 2 / 1e15, rtol=1e-6)
    assert len(paths) == 20


def test_planted_stock_leak_fails_independent_closure(cycle):
    path = cycle / "seg1906/restart_1907_d000h00.npz"
    with np.load(path) as source:
        data = dict(source)
    data["carbon_C_wood"][3] += 1.0
    np.savez(path, **data)
    with pytest.raises(ValueError, match="FAIL carbon closure"):
        mod.checked_annual_nbp(cycle)


def test_missing_year_cannot_pass(cycle):
    (cycle / "seg1916/lmip_biophys.annual.1920.nc").unlink()
    with pytest.raises(ValueError, match="exactly the 20"):
        mod.checked_annual_nbp(cycle)


@pytest.mark.parametrize("change, message", [
    ({"year_label": "1908"}, "do not bound"), ({"tape_average": "inst"}, "whole year"), ({"dt": 1800.0}, "whole year")])
def test_a_tape_of_another_or_part_of_a_year_cannot_pass(cycle, change, message):
    """Its fluxes would close all the same."""
    import xarray as xr

    path = cycle / "seg1906/lmip_biophys.annual.1907.nc"
    with xr.open_dataset(path, decode_times=False) as ds:
        ds.load().assign_attrs(change).to_netcdf(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    with pytest.raises(ValueError, match=message):
        mod.checked_annual_nbp(cycle)


def test_a_start_without_carbon_is_named(cycle):
    np.savez(cycle / "seed.npz", metadata_json=json.dumps({"year": 1916}), t_end_s=5 * 365 * 86400)
    with pytest.raises(ValueError, match="seed.npz: no carbon pools"):
        mod.checked_annual_nbp(cycle)


def test_broken_segment_chain_cannot_pass(cycle):
    import yaml

    (cycle / "seg1906/config.yaml").write_text(
        yaml.safe_dump({"restart": {"from": str(cycle / "seed.npz")}}))
    with pytest.raises(ValueError, match="does not chain"):
        mod.checked_annual_nbp(cycle)


def test_cycle_mean_drift_and_unknown_previous_cycle():
    _, drift = mod.cycle_metrics(np.full(20, 0.02), previous_mean=0.01)
    assert drift == pytest.approx(0.05)
    _, unknown = mod.cycle_metrics(np.zeros(20))
    assert not accepts_cycle(0.0, unknown)
    # The rejected estimator is no longer reachable through the helper or CLI.
    with pytest.raises(ValueError, match="unknown drift"):
        mod.cycle_metrics(np.zeros(20), drift_method="annual-trend")


def test_csv_replaces_retry_row_and_retains_reset_ledger(tmp_path):
    path = tmp_path / "ledger.csv"
    mod.record_cycle(path, 3, 0.2, 0.3, "cycle-means", -8.0, False)
    mod.record_cycle(path, 4, 0.01, 0.02, "cycle-means", 0.0, True)
    mod.record_cycle(path, 3, 0.21, 0.31, "cycle-means", -9.0, False)
    rows = mod.read_records(path)
    assert sorted(rows) == [3, 4]
    assert float(rows[3]["analytic_reset_PgC"]) == -9.0
    assert rows[4]["accepted"] == "True"


@pytest.fixture
def loop(tmp_path, monkeypatch):
    """Use actual configured cross-cycle paths; mock only physical tape scoring."""
    import yaml

    values = {}
    calls = []

    def add(number, mean, kind="free"):
        directory = tmp_path / f"cycle{number}"
        (directory / "seg1901").mkdir(parents=True, exist_ok=True)
        previous = tmp_path / f"cycle{number - 1}"
        restart = (mod.physical_restart(previous) if kind == "free" else
                   previous / f"reset_after_cycle{number - 1}.npz")
        (directory / "seg1901/config.yaml").write_text(
            yaml.safe_dump({"restart": {"from": str(restart)}}))
        mod.physical_restart(directory).parent.mkdir(exist_ok=True)
        # Distinguishable on-disk recovery checkpoint; scoring is mocked below.
        np.savez(mod.physical_restart(directory), carbon_C_wood=np.asarray([number]))
        # Put the total in one slot so the exact 0.3 boundary is representable
        # after averaging, rather than relying on repeated decimal summation.
        annual = np.zeros(20)
        annual[0] = mean * 20
        values[directory] = annual
        return directory

    def checked(directory):
        calls.append(directory)
        return values[directory], [directory / "annual.nc"]

    monkeypatch.setattr(mod, "checked_annual_nbp", checked)

    def run(number, cap=8):
        return mod.main(["--root", str(tmp_path), "--cycle", str(number),
                         "--max-cycle", str(cap)])

    return tmp_path, add, run, calls


def test_cap_fails_without_reset_and_records_best_free_cycle(loop, capsys):
    root, add, run, _ = loop
    add(2, 0.25)
    add(3, -0.2)
    assert run(3, cap=3) == 1
    assert "maximum cycle 3" in capsys.readouterr().err
    row = mod.read_records(root / "spinup_convergence.csv")[3]
    assert row["status"] == "cap" and row["best_cycle"] == "3"
    assert float(row["best_nbp_mean_PgC_yr"]) == pytest.approx(-0.2)
    assert row["best_restart"] == str(mod.physical_restart(root / "cycle3"))
    assert "Best-so-far free cycle: 3" in (root / "spinup_convergence.md").read_text()
    assert not (root / "cycle3/reset_after_cycle3.npz").exists()


def test_acceptance_needs_two_consecutive_free_cycles(loop):
    root, add, run, _ = loop
    add(2, 0.02)
    add(3, 0.015, kind="reset")
    assert run(3) == 3  # reset input: small mean cannot accept
    add(4, 0.01)
    assert run(4) == 3  # first free cycle: predecessor was reset
    add(5, 0.005)
    assert run(5) == 0  # second consecutive free cycle
    rows = mod.read_records(root / "spinup_convergence.csv")
    assert np.isnan(float(rows[3]["drift_PgC_yr_century"]))
    assert np.isnan(float(rows[4]["drift_PgC_yr_century"]))
    assert float(rows[5]["drift_PgC_yr_century"]) == pytest.approx(-0.025)
    assert rows[5]["accepted"] == "True"
    assert all(float(row["analytic_reset_PgC"]) == 0.0 for row in rows.values())


@pytest.mark.parametrize("mean", [0.2, -0.2, 0.299, -0.299])
def test_below_reset_gate_continues_from_physical_restart(loop, monkeypatch, mean):
    from scripts.data import spinup_slow_pool_reset

    root, add, run, _ = loop
    add(2, mean)
    directory = add(3, mean, kind="reset")
    def forbidden(_):
        pytest.fail("below-gate cycle called reset")
    monkeypatch.setattr(spinup_slow_pool_reset, "main", forbidden)
    assert run(3) == 3
    assert (directory / "next_restart.txt").read_text().strip() == str(mod.physical_restart(directory))
    row = mod.read_records(root / "spinup_convergence.csv")[3]
    assert row["analytic_reset_PgC"] == "0.0"


@pytest.mark.parametrize("mean", [0.3, -0.3, 0.4])
def test_at_reset_gate_calls_reset_and_books_exact_ledger(loop, monkeypatch, mean):
    import json
    from scripts.data import spinup_slow_pool_reset

    root, add, run, _ = loop
    add(2, 0.5)
    directory = add(3, mean, kind="reset")
    calls = []

    def reset(argv):
        calls.append(argv)
        output = argv[argv.index("--output") + 1]
        meta = {"carbon_slow_pool_reset": {"ledger": {"analytic_reset_PgC": -12.3456789}}}
        np.savez(output, metadata_json=np.asarray(json.dumps(meta)))
        return 0

    monkeypatch.setattr(spinup_slow_pool_reset, "main", reset)
    assert run(3) == 3
    assert len(calls) == 1
    assert calls[0][1] == str(mod.physical_restart(directory))
    row = mod.read_records(root / "spinup_convergence.csv")[3]
    assert float(row["analytic_reset_PgC"]) == -12.3456789
    assert float(row["nbp_mean_PgC_yr"]) == pytest.approx(mean)
    assert row["best_restart"] == "NONE"  # reset-input cycles are ineligible
    assert (directory / "next_restart.txt").read_text().strip() == str(
        directory / "reset_after_cycle3.npz")


@pytest.fixture
def reset_writer(monkeypatch):
    """Record real output metadata without invoking JAX or a physical reset."""
    import json
    from scripts.data import spinup_slow_pool_reset

    calls = []
    def reset(argv):
        calls.append(argv)
        output = argv[argv.index("--output") + 1]
        # Zero signed total must still count as a reset, not a free start.
        meta = {"carbon_slow_pool_reset": {"ledger": {"analytic_reset_PgC": 0.0}}}
        np.savez(output, metadata_json=np.asarray(json.dumps(meta)))
        return 0
    monkeypatch.setattr(spinup_slow_pool_reset, "main", reset)
    return calls


def test_nonimprovement_guard_stops_after_two_reset_outcomes(loop, reset_writer):
    root, add, run, _ = loop
    add(2, 0.35)
    add(3, -0.4, kind="reset")
    assert run(3) == 3  # first non-improvement
    add(4, 0.45, kind="reset")
    assert run(4) == 1
    row = mod.read_records(root / "spinup_convergence.csv")[4]
    assert row["status"] == "non-improvement"
    assert row["reset_nonimprovements"] == "2"
    assert len(reset_writer) == 1
    assert not (root / "cycle4/next_restart.txt").exists()


def test_free_cycle_breaks_reset_nonimprovement_streak(loop, reset_writer):
    root, add, run, _ = loop
    add(2, 0.35)
    add(3, -0.4, kind="reset")
    assert run(3) == 3
    assert mod.read_records(root / "spinup_convergence.csv")[3]["reset_nonimprovements"] == "1"
    add(4, 0.4)
    assert run(4) == 3
    assert mod.read_records(root / "spinup_convergence.csv")[4]["reset_nonimprovements"] == "0"
    add(5, -0.45, kind="reset")
    assert run(5) == 3
    row = mod.read_records(root / "spinup_convergence.csv")[5]
    assert row["status"] == "continue"
    assert row["reset_nonimprovements"] == "1"


def test_equal_reset_outcomes_count_as_nonimprovements_and_retry_is_idempotent(loop, reset_writer):
    root, add, run, _ = loop
    add(2, 0.4)
    add(3, -0.4, kind="reset")
    assert run(3) == 3
    assert run(3) == 3  # must not increment its own existing counter
    add(4, 0.4, kind="reset")
    assert run(4) == 1
    rows = mod.read_records(root / "spinup_convergence.csv")
    assert rows[3]["reset_nonimprovements"] == "1"
    assert rows[4]["reset_nonimprovements"] == "2"


def test_improvement_clears_reset_nonimprovement_count(loop, reset_writer):
    root, add, run, _ = loop
    add(2, 0.35)
    add(3, 0.4, kind="reset")
    assert run(3) == 3
    add(4, -0.38, kind="reset")
    assert run(4) == 3
    assert mod.read_records(root / "spinup_convergence.csv")[4]["reset_nonimprovements"] == "0"


def test_cap_before_any_free_cycle_explicitly_reports_none(loop):
    root, add, run, _ = loop
    add(2, 0.25)
    add(3, 0.2, kind="reset")
    assert run(3, cap=3) == 1
    assert mod.read_records(root / "spinup_convergence.csv")[3]["best_restart"] == "NONE"
    assert "Best-so-far free cycle: NONE" in (root / "spinup_convergence.md").read_text()


def test_reset_refusal_records_failure_and_retains_best_free_checkpoint(loop, monkeypatch):
    from scripts.data import spinup_slow_pool_reset

    root, add, run, _ = loop
    add(2, 0.22)
    add(3, 0.2)
    assert run(3) == 3
    add(4, 0.4)
    monkeypatch.setattr(spinup_slow_pool_reset, "main", lambda _: 2)
    assert run(4) == 1
    row = mod.read_records(root / "spinup_convergence.csv")[4]
    assert row["status"] == "failure" and "reset refused" in row["error"]
    assert row["best_cycle"] == "3"
    assert float(row["best_nbp_mean_PgC_yr"]) == pytest.approx(0.2)
    assert not (root / "cycle4/next_restart.txt").exists()


def test_bad_cycle_cannot_displace_best_even_with_smaller_unchecked_mean(loop, monkeypatch):
    root, add, run, _ = loop
    add(2, 0.22)
    add(3, 0.2)
    assert run(3) == 3
    add(4, 0.0)
    def bad(_):
        raise ValueError("planted closure failure")
    monkeypatch.setattr(mod, "checked_annual_nbp", bad)
    assert run(4) == 1
    row = mod.read_records(root / "spinup_convergence.csv")[4]
    assert row["best_cycle"] == "3"
    assert row["status"] == "failure"
    assert "planted closure failure" in (root / "spinup_convergence.md").read_text()


def test_cycle3_pickup_reads_cycle2_but_never_cycle1_seed(loop):
    _, add, run, calls = loop
    add(2, 0.2, kind="reset")
    add(3, 0.15, kind="reset")
    assert run(3) == 3
    assert [p.name for p in calls] == ["cycle3", "cycle2"]


def test_bad_restart_clock_cannot_pass(cycle):
    path = cycle / "seg1911/restart_1912_d000h00.npz"
    with np.load(path) as source:
        data = dict(source)
    data["t_end_s"] = np.asarray(364 * 86400)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="do not bound"):
        mod.checked_annual_nbp(cycle)


@pytest.mark.parametrize("restart_kind", ["reset", "physical"])
@pytest.mark.parametrize("status,submissions,fail_at", [
    (0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 5, 0), (3, 3, 3), (3, 5, 5),
])
def test_controller_only_submits_after_continue(tmp_path, status, submissions, restart_kind, fail_at):
    import os
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[2]
    repo = tmp_path / "repo"
    scripts = repo / "scripts/cluster/gcb2026"
    scripts.mkdir(parents=True)
    default = "/work/bb1596/b381103/diffESM/venv_gcb2026/bin/python"
    for name in ("trendy_spinup_cycle.sh", "trendy_spinup_loop.sbatch"):
        text = (root / "scripts/cluster/gcb2026" / name).read_text()
        assert default in text
        (scripts / name).write_text(text.replace(default, str(tmp_path / "bin/py")))
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "cycle3").mkdir()
    next_restart = (runs / "cycle3/reset_after_cycle3.npz" if restart_kind == "reset"
                    else mod.physical_restart(runs / "cycle3"))
    (runs / "cycle3/next_restart.txt").write_text(str(next_restart) + "\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    py = bin_dir / "py"
    py.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$CHECK_LOG"\nif [[ "$*" == *trendy_spinup_acceptance.py* ]]; then\n'
                  '  exit "$CHECK_STATUS"\nfi\ncat >/dev/null\n')
    sbatch = bin_dir / "sbatch"
    log = tmp_path / "submissions"
    sbatch.write_text('#!/bin/bash\nprintf "%s\\n" "$* CYCLE=$CYCLE RESTART=$RESTART JAX_PLATFORMS=${JAX_PLATFORMS-unset} PY=${PY-unset}" >> "$SUBMISSION_LOG"\n'
                      'count=$(wc -l < "$SUBMISSION_LOG")\n'
                      'if (( count == FAIL_SUBMISSION )); then exit 9; fi\n'
                      'echo "$count"\n')
    for script in (py, sbatch):
        script.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
               REPO=str(repo), SPINUP_ROOT=str(runs), CYCLE="3", MAX_CYCLE="5",
               SLURM_JOB_ID="123",
               LOOP_SBATCH_ARGS="--partition=shared --time=00:30:00",
               CHECK_STATUS=str(status), SUBMISSION_LOG=str(log),
               CHECK_LOG=str(tmp_path / "checks"), FAIL_SUBMISSION=str(fail_at))
    env.pop("PY", None)
    result = subprocess.run(["bash", str(scripts / "trendy_spinup_loop.sbatch")],
                            env=env, text=True, capture_output=True)
    assert result.returncode == (9 if fail_at else status if status in (1, 2) else 0), result.stderr
    lines = log.read_text().splitlines() if log.exists() else []
    assert len(lines) == submissions
    checks = (tmp_path / "checks").read_text()
    if fail_at or status in (1, 2):
        assert "--failure" in checks
    if fail_at:
        assert (runs / "cycle4").is_dir()  # persistent partial-submission guard
    if submissions and not fail_at:
        assert "--dependency=afterany:1:2:3:4" in lines[-1]        # waits for all, also after a failure, to record it
        assert all("--kill-on-invalid-dep=yes" in line for line in lines[1:4])
        assert all(line.endswith(f"PY={py}") for line in lines), "the jobs use the interpreter of the controller"
        assert f"RESTART={next_restart}" in lines[0]
        assert "--dependency=afterok:1" in lines[1]
        assert "CYCLE=4" in lines[-1]
        assert all("JAX_PLATFORMS=unset" in line for line in lines)
        assert (runs / "cycle4/segment_job_ids").read_text().strip() == "1:2:3:4"
        again = subprocess.run(["bash", str(scripts / "trendy_spinup_loop.sbatch")],
                               env=env, text=True, capture_output=True)
        assert again.returncode != 0
        assert len(log.read_text().splitlines()) == 5


def test_the_first_cycle_starts_from_a_restart_with_carbon(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    import yaml

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "sbatch").write_text('#!/bin/bash\necho "$*" >> "$LOG"\nwc -l < "$LOG"\n')
    (tmp_path / "sbatch").chmod(0o755)

    def submit(name, **pools):
        np.savez(tmp_path / f"{name}.npz", T_soil=np.ones(3), **pools)
        env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", PY=sys.executable, LOG=str(tmp_path / f"{name}.log"),
                   CYCLE_DIR=str(tmp_path / name), RESTART=str(tmp_path / f"{name}.npz"), JOBS_FILE=str(tmp_path / f"{name}.job"))
        return subprocess.run(["bash", str(root / "scripts/cluster/gcb2026/trendy_spinup_cycle.sh")], env=env, text=True, capture_output=True)

    refused = submit("soil")
    assert refused.returncode != 0 and "no carbon pools" in refused.stderr
    assert not (tmp_path / "soil.log").exists(), "nothing submitted"
    assert submit("carbon", carbon_C_wood=np.ones(3)).returncode == 0
    assert (tmp_path / "carbon.job").read_text().strip() == "1:2:3:4"
    configs = [yaml.safe_load((tmp_path / f"carbon/seg{y}/config.yaml").read_text()) for y in (1901, 1906, 1911, 1916)]
    assert [c["restart"]["from"] for c in configs] == [str(tmp_path / "carbon.npz")] + [
        str(tmp_path / f"carbon/seg{y}/restart_{y + 5}_d000h00.npz") for y in (1901, 1906, 1911)]
    assert [(c["forcing"]["year_start"], c["forcing"]["year_end"], c["time"]["n_steps"]) for c in configs] == [
        (y, y + 4, 43800) for y in (1901, 1906, 1911, 1916)]


def test_shell_failure_reporting_retains_scored_metrics_and_best_pointer(loop):
    root, add, run, _ = loop
    add(2, 0.22)
    add(3, 0.2)
    assert run(3) == 3
    assert mod.main(["--root", str(root), "--cycle", "3", "--max-cycle", "8",
                     "--failure", "planted partial submission failure"]) == 1
    row = mod.read_records(root / "spinup_convergence.csv")[3]
    assert row["status"] == "failure" and row["next_restart"] == ""
    assert row["best_cycle"] == "3"
    assert float(row["nbp_mean_PgC_yr"]) == pytest.approx(0.2)
    assert "planted partial submission failure" in (root / "spinup_convergence.md").read_text()


def test_nonfinite_metrics_fail_with_recovery_output(loop, monkeypatch):
    root, add, run, _ = loop
    add(3, 0.0)
    monkeypatch.setattr(mod, "checked_annual_nbp", lambda _: (np.full(20, np.nan), []))
    assert run(3) == 1
    row = mod.read_records(root / "spinup_convergence.csv")[3]
    assert row["accepted"] == "False" and row["best_restart"] == "NONE"
    assert "20 finite" in row["error"]


def test_best_free_checkpoint_updates_when_mean_improves(loop):
    root, add, run, _ = loop
    add(2, 0.29)
    add(3, -0.25)
    assert run(3) == 3
    add(4, 0.2)
    assert run(4, cap=4) == 1
    row = mod.read_records(root / "spinup_convergence.csv")[4]
    assert row["best_cycle"] == "4"
    assert float(row["best_nbp_mean_PgC_yr"]) == pytest.approx(0.2)


def test_missing_cap_and_annual_trend_are_rejected_by_cli(tmp_path):
    with pytest.raises(SystemExit) as exc:
        mod.main(["--root", str(tmp_path), "--cycle", "3"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        mod.main(["--root", str(tmp_path), "--cycle", "3", "--max-cycle", "8",
                  "--drift-method", "annual-trend"])
    assert exc.value.code == 2
