"""CLI + helper tests for run_coupled checkpoint/resume (dynamic-3D-ocean
ckpt v2 job-chaining): the --resume / --checkpoint-days / --max-wallclock-hours
flags and the _find_latest_checkpoint chain helper.

Pure (no JAX / no config build) so they run in unit CI; the full
run-checkpoint-restart-equivalence is the integration smoke
scripts/tmp/_ocean3d_ckpt_smoke.sbatch."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "_run_coupled_mod", REPO / "scripts" / "run" / "run_coupled.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_resume_flag_defaults_off():
    """Default run is fresh-start: --resume off, no checkpoint cadence, no
    wallclock budget (byte-identical to the pre-feature behaviour)."""
    args = mod.build_parser().parse_args([])
    assert args.resume is False
    assert args.checkpoint_days == 0
    assert args.max_wallclock_hours == 0.0


def test_resume_flags_roundtrip():
    """The chaining flags round-trip through the parser."""
    args = mod.build_parser().parse_args(
        ["--resume", "--checkpoint-days", "10", "--max-wallclock-hours", "11.5"])
    assert args.resume is True
    assert args.checkpoint_days == 10
    assert args.max_wallclock_hours == 11.5


def test_bulk_thermo_convention_flag_flows_to_config():
    """--bulk-thermo-convention (#762) round-trips through the parser: default
    "legoesm" (constant L_v / dry c_pd, byte-identical), "aerobulk" =
    NEMO/AeroBulk parity.  main() wires args.bulk_thermo_convention into
    ExperimentConfig.surface_thermo_convention, SimpleOceanConfig.
    thermo_convention, and CouplerConfig.thermo_convention (air-sea only)."""
    args = mod.build_parser().parse_args([])
    assert args.bulk_thermo_convention == "legoesm"
    args = mod.build_parser().parse_args(
        ["--surface-bulk-scheme", "coare3",
         "--bulk-thermo-convention", "aerobulk"])
    assert args.bulk_thermo_convention == "aerobulk"


def test_surface_stability_scheme_flag_round_trip():
    """--surface-stability-scheme round-trips; default dyer1974 is the
    byte-identical historical stable branch; unknown names are rejected at
    argparse (dispatch hardening); 'most' stays deliberately absent from
    --surface-bulk-scheme (the atmosphere surface layer treats it as
    constant, so offering it would split the interface)."""
    import pytest

    assert (mod.build_parser().parse_args([]).surface_stability_scheme
            == "dyer1974")
    args = mod.build_parser().parse_args(
        ["--surface-stability-scheme", "gryanik2020"])
    assert args.surface_stability_scheme == "gryanik2020"
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(
            ["--surface-stability-scheme", "dyer1975"])
    with pytest.raises(SystemExit):
        mod.build_parser().parse_args(["--surface-bulk-scheme", "most"])


def test_find_latest_checkpoint_picks_highest_day(tmp_path):
    """_find_latest_checkpoint returns the highest-day checkpoint (numeric, not
    lexicographic) and ignores non-matching files."""
    for day in (10, 30, 20, 5):
        (tmp_path / f"checkpoint_day_{day:04d}.npz").write_bytes(b"x")
    # Decoys that must be ignored.
    (tmp_path / "coupled_day_0030.npz").write_bytes(b"x")
    (tmp_path / "checkpoint_day_final.npz").write_bytes(b"x")
    path, day = mod._find_latest_checkpoint(str(tmp_path))
    assert day == 30
    assert path.endswith("checkpoint_day_0030.npz")


def test_find_latest_checkpoint_empty(tmp_path):
    """No checkpoint present => (None, None) so --resume starts fresh."""
    path, day = mod._find_latest_checkpoint(str(tmp_path))
    assert path is None and day is None


def _lane_cfg(column_lane=False, discretization="mpas", grid_type="mpas"):
    from types import SimpleNamespace as NS
    return NS(dycore=NS(column_lane=column_lane, discretization=discretization),
              grid=NS(grid_type=grid_type))


def test_atm_lane_counts_days_this_job_mirrors_dispatch():
    """Only the lanes ModelDriver.run sends to _run_column count days per job."""
    assert mod._atm_lane_counts_days_this_job(_lane_cfg())
    assert mod._atm_lane_counts_days_this_job(
        _lane_cfg(column_lane=True, discretization="fv3_duo",
                  grid_type="cubed_sphere"))
    assert not mod._atm_lane_counts_days_this_job(
        _lane_cfg(discretization="fv3_duo", grid_type="mpas"))
    assert not mod._atm_lane_counts_days_this_job(
        _lane_cfg(discretization="fv3", grid_type="cubed_sphere"))
    assert not mod._atm_lane_counts_days_this_job(
        _lane_cfg(discretization="fv", grid_type="latlon"))


def test_resume_days_is_absolute_target_on_mpas():
    """--days 730 resumed from day 540 (dt 225 s) advances 190 days on the
    MPAS loop, not 730 more (the year-1 overshoot), and is passed through
    unchanged on a total-days lane."""
    dt, day = 225.0, 540.0
    step = int(day * 86400.0 / dt)
    assert mod._resume_days_this_job(730, day, dt, True) == 190.0
    assert mod._resume_days_this_job(730, day, dt, False) == 730


def test_resume_at_target_runs_zero_steps_and_past_target_raises():
    """At the target the MPAS loop gets zero days (it still finalizes); a
    total-days lane keeps the target (its range is empty there)."""
    import pytest

    dt = 225.0
    assert mod._resume_days_this_job(730, 730.0, dt, True) == 0
    assert mod._resume_days_this_job(730, 730.0, dt, False) == 730
    # a stale launcher passing days REMAINING (180) from day 360 fails loudly
    with pytest.raises(ValueError, match="ABSOLUTE target"):
        mod._resume_days_this_job(180, 360.0, dt, True)


def _fake_driver(step, day, dt=225.0):
    from types import SimpleNamespace as NS
    from typing import NamedTuple
    from unittest.mock import MagicMock

    class _Cfg(NamedTuple):
        days: float
        dycore: object
        grid: object

    drv = MagicMock()
    drv._atm.load_checkpoint.return_value = (step, day)
    drv._atm.config = _Cfg(
        days=999, dycore=NS(dt=dt, column_lane=False, discretization="mpas"),
        grid=NS(grid_type="mpas"))
    return drv


def test_resume_from_checkpoint_sets_days_this_job_on_mpas(tmp_path):
    """The resume path main() runs hands the MPAS loop the days LEFT to the
    absolute target, and loads the coupled state at the elapsed day."""
    from types import SimpleNamespace as NS
    dt, day = 225.0, 540.0
    step = int(day * 86400.0 / dt)
    drv = _fake_driver(step, day, dt)
    args = NS(days=730, output=str(tmp_path))
    got = mod._resume_from_checkpoint(drv, args, "checkpoint_day_0540.npz", 0.0)
    assert got == (step, day)
    assert drv._atm.config.days == 190.0
    drv.load_coupled_checkpoint.assert_called_once_with(
        540.0, checkpoint_dir=str(tmp_path), required=True, atm_step=step)



def _resume_main(monkeypatch, tmp_path, days, ckpt_day, *extra):
    """run_coupled.main --resume with setup/loads stubbed; returns the
    atmosphere config days the run was handed."""
    import pytest
    from scripts.run import run_coupled
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    from legoesm.driver.model_driver import ModelDriver
    seen = []
    (tmp_path / f"checkpoint_day_{ckpt_day:04d}.npz").write_bytes(b"x")
    import legoesm.driver.restart as restart
    monkeypatch.setattr(restart, "collective_version_drift_gate",
                        lambda *a, **k: None)
    monkeypatch.setattr(CoupledESMDriver, "setup", lambda self: None)
    monkeypatch.setattr(
        ModelDriver, "load_checkpoint",
        lambda self, p: (int(ckpt_day * 86400.0 / self.config.dycore.dt),
                         float(ckpt_day)))
    monkeypatch.setattr(CoupledESMDriver, "load_coupled_checkpoint",
                        lambda self, *a, **k: None)
    monkeypatch.setattr(restart, "write_run_manifest_on_root",
                        lambda *a, **k: None)

    class _Ran(Exception):
        pass

    def run(self, *a, **k):
        seen.append(self._atm.config.days)
        raise _Ran()
    monkeypatch.setattr(CoupledESMDriver, "run", run)
    with pytest.raises(_Ran):
        run_coupled.main(["--output", str(tmp_path), "--days", str(days),
                          "--resume", *extra])
    return seen[0]


def test_main_resume_at_target_runs_zero_days_on_mpas(tmp_path, monkeypatch):
    days = _resume_main(monkeypatch, tmp_path, 30, 30, "--grid", "voronoi")
    assert days == 0


def test_main_resume_hands_mpas_loop_days_left(tmp_path, monkeypatch):
    days = _resume_main(monkeypatch, tmp_path, 30, 20, "--grid", "voronoi")
    assert days is not None and abs(days - 10.0) < 1e-9


def test_main_resume_past_target_raises(tmp_path, monkeypatch):
    import pytest
    with pytest.raises(ValueError, match="ABSOLUTE target"):
        _resume_main(monkeypatch, tmp_path, 10, 20, "--grid", "voronoi")


def test_resume_days_this_job_gives_the_exact_step_count():
    """The MPAS loop takes int(days * 86400 / dt) steps; the days handed to it
    must give exactly the steps left for every dt/step, including those where
    the naive steps*dt/86400 round trip truncates one short (counted, so the
    sweep cannot pass vacuously)."""
    naive_short = 0
    for dt in (7.0, 13.0, 37.5, 225.0, 450.0, 700.0, 1920.0):
        target = 3
        total = int(target * 86400.0 / dt)
        for step in range(0, total, max(1, total // 400)):
            left = total - step
            naive_short += int(left * dt / 86400.0 * 86400.0 / dt) < left
            days = mod._resume_days_this_job(target, step * dt / 86400.0,
                                             dt, True)
            assert int(days * 86400.0 / dt) == left, (dt, step)
    assert naive_short > 0


def test_resume_days_follow_the_checkpoint_day_when_dt_changes():
    """A day-5 checkpoint written at dt 225 s (step 1920) resumed at dt 450 s
    toward day 10 has 5 days left: its step index would say day 10 (done)."""
    days = mod._resume_days_this_job(10, 5.0, 450.0, True)
    assert int(days * 86400.0 / 450.0) == 960
