"""AMIP file-level tests for the optional ICON convection diagnostic channel."""
from __future__ import annotations

import datetime
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = "88614562a126b7cbb79bae71c574fa102694bc42"
DT = 120.0
START = 31.0 - 2.5 * DT / 86400.0
RUN_DAYS = 4.0 * DT / 86400.0
LPI = {"lpi", "mlpi", "koi"}
NAMES = LPI | {"lfd", "cape"}
METADATA = {
    "lpi": ("J kg-1", "ICON Lightning Potential Index"),
    "mlpi": ("J kg-1", "ICON Modified Lightning Potential Index"),
    "koi": ("K", "ICON Equivalent Potential Temperature Index (KOI)"),
    "lfd": ("day-1 km-2", "Lightning Flash Density"),
    "cape": ("J kg-1", "ICON Convection-Scheme CAPE"),
}
ROUTES = (
    ("mpas", 1),
    ("duo", 1),
    ("duo-face", 2),
    ("duo-window", 24),
    ("latlon-column", 1),
    ("gaussian-column", 1),
    ("latlon-scan", 1),
    ("latlon-step", 1),
)


def _config(route, flag, *, days=RUN_DAYS, checkpoint=False):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig

    column = route.startswith("duo") or route.endswith("-column")
    windows = {}
    if route.startswith("duo"):
        grid, disc, resolution, nlev = "cubed_sphere", "fv3_duo", 12, 5
        if route == "duo-window":
            resolution = 24
            windows = {"fv3_duo_windows": 2, "fv3_duo_window_pad": 4}
    elif route == "gaussian-column":
        grid, disc, resolution, nlev = "gaussian", "spectral", 10, 8
    elif route.startswith("latlon"):
        grid, disc, resolution, nlev = "latlon", "latlon_cgrid", 12, 8
    else:
        assert route in ("mpas", "mpas-mpi")
        grid, disc, resolution, nlev = "mpas", "mpas", 1, 8
    phase = DT / 86400.0
    native_latlon = grid == "latlon" and not column
    return ExperimentConfig(
        grid=GridConfig(grid_type=grid, resolution=resolution, nlev=nlev,
                        vertical_coord="sigma" if grid == "gaussian" else "hybrid"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization=disc,
                           dt=DT, column_lane=column, **windows),
        output=OutputConfig(
            cmip_output=True, cmip_resolution_deg=45.0, diag_days=phase,
            checkpoint_days=phase if checkpoint else 0,
        ),
        days=days, start_day=START, dataset="analytical", precision="fp64",
        radiation="gray", convection="bechtold",
        turbulence="louis" if native_latlon else "none",
        microphysics="morrison", gravity_wave_drag="none",
        morrison_warm_rain_incloud=False, morrison_warm_rain_scheme="kk2000",
        bechtold_use_ifs_ascent=True, bechtold_ifs_variant="icon",
        bechtold_icon_lpi=flag in ("lpi", "both"),
        bechtold_icon_lfd=flag in ("lfd", "both"),
        distributed=route.endswith("-mpi"),
    )


def _freeze_writer(patch):
    """Fix CFWriter metadata in the test process, including its DRS date."""
    from legoesm.io import cmor_output

    class FixedDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2001, 2, 3, tzinfo=tz)

    patch.setattr(cmor_output, "datetime",
                  SimpleNamespace(datetime=FixedDateTime, timezone=datetime.timezone))
    patch.setattr(cmor_output, "_generate_tracking_id",
                  lambda: "hdl:21.14100/00000000-0000-4000-8000-000000000001")


def _replay_lightning(patch, values):
    """Replay actual L32 seam diagnostics at the shared physics return boundary."""
    from legoesm.atmosphere.physics.convection import _icon_faithful
    import jax.numpy as jnp

    def fixture_seam(T, q, p_full, p_half, u, v, dt, config, *args, **kwargs):
        del q, p_full, p_half, u, v, dt, args, kwargs
        from legoesm.atmosphere.physics.convection.output import ConvectionOutput

        zero = jnp.zeros_like(T)
        fields = {name: jnp.full_like(T[:, 0], values[name])
                  for name in _enabled(config.icon_lpi, config.icon_lfd)}
        cape = fields.pop("cape", jnp.zeros_like(T[:, 0]))
        return ConvectionOutput(
            zero, zero, zero, cape, jnp.zeros_like(cape, dtype=bool), **fields), zero

    patch.setattr(_icon_faithful, "icon_faithful_convection", fixture_seam)


def _enabled(lpi, lfd):
    return (LPI if lpi else set()) | ({"lfd"} if lfd else set()) | (
        {"cape"} if lpi or lfd else set()
    )


def _run_driver(route, flag, output, values=None, *, days=RUN_DAYS,
                checkpoint=False, restart=None, diag_steps=1):
    from legoesm.driver.model_driver import ModelDriver

    config = _config(route, flag, days=days, checkpoint=checkpoint)
    config = config._replace(output=config.output._replace(diag_days=diag_steps * DT / 86400.0))
    with pytest.MonkeyPatch.context() as patch:
        _freeze_writer(patch)
        if values is not None:
            _replay_lightning(patch, values)
        driver = ModelDriver(config, output_dir=output)
        driver.setup()
        if route == "duo-face":
            assert driver.model.step_out_shardings is not None
            assert driver.model.window_layout is None
        if route == "duo-window":
            assert driver.model.window_layout.nb == 24
        kwargs = {}
        if restart is not None:
            from legoesm.driver.diagnostics import convective_accumulator_path

            step, day = driver.load_checkpoint(restart)
            driver.diagnostics.load_cmor_accumulators(
                restart.parent / f"cmor_accum_day_{round(day):04d}.npz")
            driver.diagnostics.load_cmor_accumulators(
                convective_accumulator_path(restart.parent, step, day), convective_only=True)
            kwargs.update(start_step=step, start_day=day)
        assert driver.run(compiled=not route.startswith("latlon-step"), **kwargs) == "COMPLETED"
    return driver


def _capture_route(route, repo, output, devices, args, *, command_prefix=()):
    # Child processes independently import their target checkout and start their
    # own JAX runtime, including device count for the two FV3-duo SPMD layouts.
    path = [repo / "src", *sorted((repo / "packages").iterdir()), repo]
    flags = f"--xla_cpu_max_isa=SSE4_2 --xla_force_host_platform_device_count={devices}"
    # The file smoke replays already-evaluated L32 values. Keep algebraic
    # simplification enabled for the dycores whose CPU compiles hit #3016.
    if args[0] != "all" or not route.startswith(("duo", "gaussian")):
        flags += " --xla_disable_hlo_passes=algsimp"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, path)),
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1",
               PYTHONFAULTHANDLER="1", XLA_FLAGS=flags)
    if args[0] == "all" and route.startswith("latlon-step"):
        # The per-step file smoke also avoids the affected MLIR emitter.
        # The base comparison always keeps the specified bitwise settings.
        env["XLA_FLAGS"] += " --xla_cpu_use_fusion_emitters=false"
    result = subprocess.run(
        [*command_prefix, sys.executable, str(Path(__file__).resolve()),
         route, str(output), *args],
        cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=1800, check=False)
    if repo != ROOT and result.returncode == -signal.SIGSEGV:
        pytest.skip(f"{route}: detached base segfaulted under the bitwise XLA settings (#3016)")
    assert result.returncode == 0, result.stdout
    return result.stdout


@pytest.fixture(scope="module")
def base_checkout(tmp_path_factory):
    # A disposable local clone gives the detached worktree writable metadata
    # even when the parent repository's common Git directory is read-only.
    scratch = tmp_path_factory.mktemp("icon_amip_base")
    git_dir = scratch / "git"
    worktree = scratch / "base"
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT, text=True).strip()
    subprocess.run(["git", "clone", "--shared", "--bare", "--local", common, git_dir],
                   check=True, capture_output=True)
    subprocess.run(["git", f"--git-dir={git_dir}", "worktree", "add",
                    "--detach", worktree, BASE], check=True, capture_output=True)
    try:
        yield worktree
    finally:
        subprocess.run(["git", f"--git-dir={git_dir}", "worktree", "remove", worktree],
                       check=True, capture_output=True)
        shutil.rmtree(git_dir)


@pytest.fixture(scope="module")
def seam_values(tmp_path_factory):
    from functools import partial

    import jax
    from tests.atmosphere.test_icon_tb_wiring import ICON, _fixture, _run_seam

    out, _ = jax.jit(partial(_run_seam, config=ICON._replace(
        icon_lpi=True, icon_lfd=True)))(_fixture("L32"))
    values = {name: float(np.max(getattr(out, name))) for name in NAMES}
    assert all(np.isfinite(value) for value in values.values())
    assert values["lpi"] > 0 and values["lfd"] > 0
    path = tmp_path_factory.mktemp("icon_amip_seam") / "lightning.npz"
    np.savez(path, **values)
    return path


def _netcdf_files(output):
    return {p.relative_to(output): p for p in output.rglob("*.nc")}


def _verify_fields(output, flag, values):
    from netCDF4 import Dataset

    expected = _enabled(flag in ("lpi", "both"), flag in ("lfd", "both"))
    actual = set()
    for file_path in _netcdf_files(output).values():
        with Dataset(file_path) as ds:
            if ds.table_id not in ("Convday", "Convmon"):
                assert NAMES.isdisjoint(ds.variables)
                continue
            name = ds.variable_id
            assert (ds.table_id, name) not in actual
            actual.add((ds.table_id, name))
            var = ds[name]
            assert (var.units, var.long_name) == METADATA[name]
            assert var.cell_methods == "time: mean"
            assert var.dtype == np.float32
            assert ds.frequency == ("day" if ds.table_id == "Convday" else "mon")
            bounds = [[30., 31.]] if ds.table_id == "Convday" else [[0., 31.]]
            np.testing.assert_array_equal(ds["time_bnds"][:], bounds)
            np.testing.assert_array_equal(ds["time"][:], np.mean(bounds, axis=1))
            if name == "cape":
                assert var.standard_name == "atmosphere_convective_available_potential_energy_wrt_surface"
            else:
                assert "standard_name" not in var.ncattrs()
            if name == "lfd":
                assert "flashes" in var.comment
            values_on_disk = var[:]
            assert not np.ma.getmaskarray(values_on_disk).any()
            np.testing.assert_array_equal(values_on_disk,
                                          np.full(var.shape, values[name], dtype=np.float32))
    assert actual == {(table, name) for table in ("Convday", "Convmon") for name in expected}


@pytest.mark.parametrize("route,devices", ROUTES, ids=[r for r, _ in ROUTES])
def test_flags_off_cmor_files_match_base_bytes(tmp_path, base_checkout, route, devices):
    base = tmp_path / "base"
    candidate = tmp_path / "candidate"
    _capture_route(route, base_checkout, base, devices, ("off",))
    _capture_route(route, ROOT, candidate, devices, ("off",))
    original, updated = _netcdf_files(base), _netcdf_files(candidate)
    assert {"Amon", "day"}.issubset({file.parent.name for file in original})
    assert original.keys() == updated.keys()
    for name in original:
        assert original[name].read_bytes() == updated[name].read_bytes(), name
    _verify_fields(candidate, "off", {})


@pytest.mark.parametrize("route,devices", ROUTES, ids=[r for r, _ in ROUTES])
def test_enabled_fields_reach_daily_and_monthly_files(tmp_path, seam_values, route, devices):
    _capture_route(route, ROOT, tmp_path, devices, ("all", str(seam_values)))
    with np.load(seam_values) as values:
        for flag in ("lpi", "lfd", "both"):
            _verify_fields(tmp_path / flag, flag, values)


@pytest.mark.parametrize("route", ["mpas-mpi", "latlon-scan-mpi", "latlon-step-mpi"])
def test_enabled_fields_reach_mpi_files(tmp_path, route, request):
    if importlib.util.find_spec("mpi4jax") is None:
        pytest.skip("mpi4jax unavailable")
    mpiexec = shutil.which("mpirun") or str(Path(sys.executable).with_name("mpirun"))
    if not Path(mpiexec).is_file():
        pytest.skip("Open MPI launcher unavailable")
    launch = (mpiexec, "-n", "2")
    try:
        probe = subprocess.run([*launch, "true"], capture_output=True, text=True,
                               timeout=15, check=False)
    except subprocess.TimeoutExpired:
        pytest.skip("MPI launcher did not start two ranks within 15 seconds")
    if probe.returncode:
        lines = (probe.stderr or probe.stdout).splitlines()
        reason = lines[0] if lines else f"launcher exited {probe.returncode}"
        pytest.skip(f"MPI launcher unavailable: {reason}")
    seam_values = request.getfixturevalue("seam_values")
    _capture_route(route, ROOT, tmp_path, 1, ("all", str(seam_values)),
                   command_prefix=launch)
    with np.load(seam_values) as values:
        for flag in ("lpi", "lfd", "both"):
            _verify_fields(tmp_path / flag, flag, values)


@pytest.mark.parametrize("flag", ["lpi", "lfd", "both"])
def test_native_latband_spmd_refuses_lightning(flag, tmp_path):
    from legoesm.driver.model_driver import ModelDriver

    cfg = _config("latlon-scan", flag)._replace(enable_latlon_spmd=True)
    with pytest.raises(ValueError, match="lightning flags.*lat-band SPMD"):
        cfg.validate_strict()
    with pytest.raises(ValueError, match="lightning flags.*lat-band SPMD"):
        ModelDriver(cfg, output_dir=tmp_path).run()


def test_adaptive_cfl_cannot_rewind_convective_calendar(tmp_path, monkeypatch):
    from legoesm.core import cfl

    monkeypatch.setattr(cfl, "cfl_number_from_state", lambda *args, **kwargs: 1.01)
    with pytest.raises(RuntimeError, match="timestep halving would rewind"):
        _run_driver("latlon-scan", "both", tmp_path, dict.fromkeys(NAMES, 1.0))


def test_column_calendar_accumulator_counts_held_steps():
    import jax.numpy as jnp

    from legoesm.core.field import Field
    from legoesm.core.state import (
        MPAS_SFC_DIAG_BASE_KEYS, MPAS_SFC_DIAG_CONVECTIVE_KEYS, MPAS_SFC_DIAG_EXTRA_KEYS,
    )
    from legoesm.driver.diagnostics import ConvectiveDiagnosticWindow
    from legoesm.driver.model_driver import _MPASSfcFluxAccum

    legacy = (None,) * (len(MPAS_SFC_DIAG_BASE_KEYS) + len(MPAS_SFC_DIAG_EXTRA_KEYS))

    def sfc(cape):
        return legacy + tuple(
            Field(jnp.array([cape])) if name == "cape" else None
            for name in MPAS_SFC_DIAG_CONVECTIVE_KEYS
        )

    window = ConvectiveDiagnosticWindow(("cape",))
    accum = _MPASSfcFluxAccum(dt_s=DT, convective_window=window)
    evaluated = sfc(6.0)
    for step, value in enumerate((evaluated, evaluated, sfc(0.0))):
        accum.add(value, start_day=30.0, step=step)
    weight, sums = window.bins[30]
    assert weight == 3 * DT
    np.testing.assert_array_equal(sums["cape"] / weight, [4.0])


def test_weighted_calendar_means_resume_partial_window(tmp_path):
    import jax
    import jax.numpy as jnp
    from netCDF4 import Dataset

    from legoesm.driver.diagnostics import ConvectiveDiagnosticWindow, DiagnosticCollector

    def collector(output_dir):
        return DiagnosticCollector(
            nlev=1, sigma_full=np.ones(1), dsigma=np.ones(1),
            output_dir=output_dir, cmip_resolution_deg=90.0, cmip_output=True,
            convective_diagnostics=("cape",))

    def transfer(window, target):
        for day, (duration, sums) in window.bins.items():
            assert sums["cape"].dtype == (np.float64 if jax.config.x64_enabled else np.float32)
            target.feed_convective_diagnostics(day, duration, sums)
        window.bins.clear()

    first = collector(tmp_path / "first")
    first.feed_convective_diagnostics(29, 120.0, {"cape": np.full((2, 4), 2400.0)})
    window = ConvectiveDiagnosticWindow(("cape",))
    start = 31 - 180.25 / 86400.0
    window.add_sample({"cape": jnp.full((2, 4), 8.)}, start, 0, DT)
    transfer(window, first)
    sidecar = tmp_path / "cmor.npz"
    first.save_cmor_accumulators(sidecar, convective_only=True)
    with np.load(sidecar) as saved:
        assert "convective_daily.__manifest__" in saved
        assert "convective_monthly.__manifest__" in saved

    resumed = collector(tmp_path / "resumed")
    assert resumed.load_cmor_accumulators(sidecar, convective_only=True)
    assert resumed.restored_convective_diagnostics
    # A valid zero, spanning midnight, supplies 60.25 s to January and
    # 59.75 s to February. Including this interval changes both means.
    window.add_sample({"cape": jnp.zeros((2, 4))}, start, 1, DT)
    transfer(window, resumed)
    resumed.finalize_cmip_files(np.nextafter(31., 0.))

    files = {p.name.split("_")[1]: p for p in _netcdf_files(tmp_path / "resumed").values()}
    with Dataset(files["Convday"]) as daily:
        np.testing.assert_array_equal(daily["time_bnds"][:], [[29., 30.], [30., 31.]])
        expected = np.array([20., 960.0 / 180.25], dtype=np.float32)
        np.testing.assert_array_equal(daily["cape"][:, 0, 0], expected)
        # This comparison would fire for a cadence snapshot or ignored zero.
        assert not np.isclose(daily["cape"][1, 0, 0], 8.)
    with Dataset(files["Convmon"]) as monthly:
        np.testing.assert_array_equal(monthly["time_bnds"][:], [[0., 31.]])
        np.testing.assert_array_equal(monthly["cape"][:, 0, 0],
                                      np.array([3360.0 / 300.25], dtype=np.float32))


@pytest.mark.parametrize("route", ["mpas", "latlon-scan"])
def test_amip_checkpoint_resumes_lightning_window(tmp_path, seam_values, route):
    log = _capture_route(route, ROOT, tmp_path, 1, ("restart", str(seam_values)))
    assert "checkpoint has no previous window sums. Starting the first window fresh." in log
    with np.load(seam_values) as values:
        _verify_fields(tmp_path / "resumed", "both",
                       {name: values[name] / 2.5 for name in NAMES})
        _verify_fields(tmp_path / "old_resumed", "both", dict.fromkeys(NAMES, 0.0))


def _run_restart_cases(route, output, payload):
    with np.load(payload) as bank:
        values = dict(bank)
    first_step = DT / 86400.0
    zero = dict.fromkeys(NAMES, 0.0)
    resume_days = RUN_DAYS - first_step if route == "mpas" else RUN_DAYS
    for flag, first, second in (("both", "first", "resumed"),
                                ("off", "old", "old_resumed")):
        _run_driver(route, flag, output / first, values, days=first_step,
                    checkpoint=True, diag_steps=4)
        [restart] = list((output / first).glob("checkpoint_day_*.npz"))
        convective_sidecars = list((output / first).glob("cmor_convective_step_*.npz"))
        assert len(convective_sidecars) == (1 if flag == "both" else 0)
        if convective_sidecars:
            with np.load(convective_sidecars[0]) as saved:
                assert "convective_daily.__manifest__" in saved
        _run_driver(route, "both", output / second, zero, days=resume_days,
                    restart=restart, diag_steps=4)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    route, out, mode, *payload = sys.argv[1:]
    output = Path(out)
    if mode == "all":
        with np.load(payload[0]) as bank:
            values = dict(bank)
        for flag in ("lpi", "lfd", "both"):
            _run_driver(route, flag, output / flag, values)
    elif mode == "restart":
        _run_restart_cases(route, output, payload[0])
    else:
        assert mode == "off" and not payload
        _run_driver(route, "off", output)
