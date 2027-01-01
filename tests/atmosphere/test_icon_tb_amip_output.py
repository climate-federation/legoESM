"""AMIP file-level tests for the optional ICON convection diagnostic channel."""
from __future__ import annotations

import datetime
import importlib.util
import json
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
# The last commit that changed output files on purpose: energy and momentum closures of
# the MPAS, cube and spectral cores (at most 1.5e-3 K and 3e-3 m/s in four steps), and
# main's lat-lon halo across the poles.
BASE = "4091ea517c5c2aa678941b34a95b68232d145d2e"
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
# Native lat-lon band MPI cannot run ICON TB
# (packages/coupler/legoesm/driver/model_driver.py:8693).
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


def _replay_lightning(patch, values, *, heating=0.0):
    """Replay actual L32 seam diagnostics at the shared physics return boundary."""
    from legoesm.atmosphere.physics.convection import _icon_faithful
    import jax.numpy as jnp

    def fixture_seam(T, q, p_full, p_half, u, v, dt, config, *args, **kwargs):
        del q, p_full, p_half, u, v, dt, args, kwargs
        from legoesm.atmosphere.physics.convection.output import ConvectionOutput

        zero = jnp.zeros_like(T)
        sample = values(T) if callable(values) else values
        fields = {name: jnp.broadcast_to(jnp.asarray(sample[name], T.dtype), T[:, 0].shape)
                  for name in _enabled(config.icon_lpi, config.icon_lfd)}
        cape = fields.pop("cape", jnp.zeros_like(T[:, 0]))
        return ConvectionOutput(
            zero + heating, zero, zero, cape, jnp.zeros_like(cape, dtype=bool), **fields), zero

    patch.setattr(_icon_faithful, "icon_faithful_convection", fixture_seam)


def _enabled(lpi, lfd):
    return (LPI if lpi else set()) | ({"lfd"} if lfd else set()) | (
        {"cape"} if lpi or lfd else set()
    )


def _run_driver(route, flag, output, values=None, *, days=RUN_DAYS,
                checkpoint=False, restart=None, diag_steps=1, config=None,
                setup=None, spatial_replay=False):
    from legoesm.driver.model_driver import ModelDriver

    if config is None:
        config = _config(route, flag, days=days, checkpoint=checkpoint)
    config = config._replace(output=config.output._replace(diag_days=diag_steps * DT / 86400.0))
    with pytest.MonkeyPatch.context() as patch:
        _freeze_writer(patch)
        driver = ModelDriver(config, output_dir=output)
        driver.setup()
        if setup is not None:
            setup(driver)
        if spatial_replay:
            values = _spatial_replay(driver)
        if values is not None:
            _replay_lightning(patch, values)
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


def _compiler_flags(route, devices, mode):
    flags = f"--xla_cpu_max_isa=SSE4_2 --xla_force_host_platform_device_count={devices}"
    if not route.startswith(("duo", "gaussian")):
        flags += " --xla_disable_hlo_passes=algsimp"
    if mode != "off" and route.startswith("latlon-step"):
        flags += " --xla_cpu_use_fusion_emitters=false"
    if route == "duo-window":
        # XLA's concurrent schedule for CPUs runs two of the step's exchanges at once.
        # JAX 0.10 gives all exchanges one channel id, so they meet in one rendezvous
        # and XLA aborts ("Unexpected number of participants").
        flags += " --xla_cpu_enable_concurrency_optimized_scheduler=false"
    return flags


def _capture_route(route, repo, output, devices, args, *, flags=None):
    # Child processes independently import their target checkout and start their
    # own JAX runtime, including device count for the two FV3-duo SPMD layouts.
    path = [repo / "src", *sorted((repo / "packages").iterdir()), repo]
    flags = flags if flags is not None else _compiler_flags(route, devices, args[0])
    # These children always run independently, including the serial reference
    # spawned by rank 0 of the MPI test.
    local_env = {name: value for name, value in os.environ.items()
                 if not name.startswith(("OMPI_", "PMI", "SLURM_", "MV2_"))}
    env = dict(local_env, PYTHONPATH=os.pathsep.join(map(str, path)),
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1",
               PYTHONFAULTHANDLER="1", XLA_FLAGS=flags)
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve()),
         route, str(output), *args],
        cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=1800, check=False)


def _run_child(route, repo, output, devices, args, *, flags=None):
    result = _capture_route(route, repo, output, devices, args, flags=flags)
    assert result.returncode == 0, result.stdout
    return result.stdout


@pytest.fixture(scope="module")
def base_checkout(tmp_path_factory):
    from tests._code_at_commit import tree_at

    # The whole tree: the children also read its decks, scripts and test helpers.
    return tree_at(BASE, tmp_path_factory.mktemp("icon_amip_base"), (".",))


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
    flags = _compiler_flags(route, devices, "off")
    result = _capture_route(route, base_checkout, base, devices, ("off",), flags=flags)
    if route == "latlon-step" and result.returncode == -signal.SIGSEGV:
        # #3016. Retry both sides with algebraic simplification enabled.
        shutil.rmtree(base, ignore_errors=True)
        flags = flags.replace(" --xla_disable_hlo_passes=algsimp", "")
        result = _capture_route(route, base_checkout, base, devices, ("off",), flags=flags)
        if result.returncode == -signal.SIGSEGV:
            shutil.rmtree(base, ignore_errors=True)
            flags += " --xla_cpu_use_fusion_emitters=false"
            result = _capture_route(route, base_checkout, base, devices, ("off",), flags=flags)
    assert result.returncode == 0, result.stdout
    print(f"{route} base and candidate XLA_FLAGS={flags}")
    _run_child(route, ROOT, candidate, devices, ("off",), flags=flags)
    original, updated = _netcdf_files(base), _netcdf_files(candidate)
    assert {"Amon", "day"}.issubset({file.parent.name for file in original})
    assert original.keys() == updated.keys()
    for name in original:
        assert original[name].read_bytes() == updated[name].read_bytes(), name
    assert (base / "structures.json").read_bytes() == (candidate / "structures.json").read_bytes()
    _verify_fields(candidate, "off", {})


@pytest.mark.parametrize("route,devices", ROUTES, ids=[r for r, _ in ROUTES])
def test_enabled_fields_reach_daily_and_monthly_files(tmp_path, seam_values, route, devices):
    _run_child(route, ROOT, tmp_path, devices, ("all", str(seam_values)))
    with np.load(seam_values) as values:
        for flag in ("lpi", "lfd", "both"):
            _verify_fields(tmp_path / flag, flag, values)


@pytest.mark.parametrize("route", ["mpas", "latlon-scan"])
def test_real_icon_lightning_reaches_daily_files(tmp_path, route):
    _run_child(route, ROOT, tmp_path, 1, ("real",))


def _seed_lightning_columns(driver):
    import jax.numpy as jnp

    from tests.atmosphere.test_icon_tb_wiring import _fixture

    bank = _fixture("L32")
    state = driver.state
    # Tile a mix of the L32 bank's active and inactive profiles onto the
    # smallest runnable MPAS mesh and a coarse native C grid.
    columns = jnp.resize(jnp.array([0, 2, 3, 9, 10, 13, 14]), state.p_s.data.shape)
    driver.state = state._replace(
        T=state.T.replace(data=bank["pten"][columns]),
        p_s=state.p_s.replace(data=bank["paph"][columns, -1]),
    )
    for name, key in (("q_v", "pqen"), ("q_c", "plen"), ("q_i", "pien")):
        driver.tracers[name] = bank[key][columns]
    if state.v is not None:
        driver.state = driver.state._replace(
            u=state.u.replace(data=bank["puen"][columns]),
            v=state.v.replace(data=bank["pven"][columns]),
        )
    # A prescribed warm surface supplies the fluxes through the real scheme.
    sst = bank["pten"][columns, -1] + 2.0
    driver.get_sst_sic = lambda day: (sst, jnp.zeros_like(sst))


def _run_real_lightning(route, output):
    import jax

    from legoesm.atmosphere.physics.convection import _icon_faithful as seam
    from tests.atmosphere.test_icon_tb_wiring import ICON

    kernel = seam.icon_cumastrn
    physics = seam.icon_faithful_convection
    for flag in ("lpi", "lfd", "both"):
        types = []
        samples = []
        names = _enabled(flag in ("lpi", "both"), flag in ("lfd", "both"))

        def observe_type(*args, **kwargs):
            result = kernel(*args, **kwargs)
            jax.debug.callback(types.append, result["ktype"], ordered=True)
            return result

        def save_sample(fields):
            samples.append((np.asarray(types), {name: np.asarray(value)
                                                for name, value in fields.items()}))
            types.clear()

        def observe_fields(*args, **kwargs):
            out, mass_flux = physics(*args, **kwargs)
            fields = {name: getattr(out, name) for name in names}
            jax.debug.callback(save_sample, fields, ordered=True)
            return out, mass_flux

        config = _config(route, flag)._replace(bechtold_dx_m=ICON.dx_m)
        config = config._replace(grid=config.grid._replace(
            nlev=32, vertical_coord="cam_l32", resolution=1 if route == "mpas" else 6))
        with pytest.MonkeyPatch.context() as patch:
            # The observers return both real physics results unchanged.
            patch.setattr(seam, "icon_cumastrn", observe_type)
            patch.setattr(seam, "icon_faithful_convection", observe_fields)
            driver = _run_driver(route, flag, output / flag, config=config,
                                 setup=_seed_lightning_columns)
            jax.effects_barrier()

        assert not types and len(samples) == 4
        assert any(np.any(ktype != 1) for ktype, _ in samples)
        for ktype, fields in samples:
            for name, field in fields.items():
                assert field.shape == ktype.shape
                assert np.isfinite(field).all()
                if name in ("lpi", "lfd"):
                    np.testing.assert_array_equal(field[ktype != 1], 0)
        for name in names & {"lpi", "lfd"}:
            assert any(np.any(fields[name][ktype == 1] > 0)
                       for ktype, fields in samples[:3])

        files = _convective_files(output / flag)
        assert {name for table, name in files if table == "Convday"} == names
        durations = [DT, DT, DT / 2]  # January ends halfway through step three.
        for name in names:
            native = [fields[name].reshape(driver.grid.grid_shape_2d)
                      for _, fields in samples[:3]]
            mean = np.average(native, weights=durations, axis=0)
            expected = driver.diagnostics._regrid_to_latlon_2d(mean)
            actual, _, _, bounds = files["Convday", name]
            np.testing.assert_array_equal(bounds, [[30., 31.]])
            if name in ("lpi", "lfd"):
                assert np.any(actual > 0)
            np.testing.assert_array_equal(actual[0], expected.astype(np.float32),
                                          err_msg=f"{route} {flag} {name}")


def _spatial_replay(driver):
    layout = driver._voronoi_layout
    if layout is None:
        pattern = 1.0 + np.arange(driver.grid.grid_lat.size)
    else:
        part = layout.partition
        pattern = 1.0 + np.asarray(part.local_cells)
        # An owned cell accidentally overwritten by a halo copy must fail.
        pattern[part.n_owned_cells:] += part.nCells_global
    return {name: (i + 1) * pattern for i, name in enumerate(sorted(NAMES))}


def _convective_files(output):
    from netCDF4 import Dataset

    fields = {}
    for file_path in _netcdf_files(output).values():
        with Dataset(file_path) as ds:
            if ds.table_id not in ("Convday", "Convmon"):
                continue
            key = (ds.table_id, ds.variable_id)
            assert key not in fields
            var = ds[ds.variable_id][:]
            assert var.dtype == np.float32 and not np.ma.getmaskarray(var).any()
            assert np.isfinite(var).all()
            fields[key] = (var, *(np.asarray(ds[coord][:])
                                  for coord in ("lat", "lon", "time_bnds")))
    return fields


@pytest.fixture
def two_rank_mpi():
    if importlib.util.find_spec("mpi4jax") is None:
        pytest.skip("mpi4jax unavailable")
    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    if comm.size != 2:
        pytest.skip("launch this test on two MPI ranks")
    return comm


@pytest.mark.parametrize("route", ["mpas-mpi"])
def test_enabled_fields_reach_mpi_files(tmp_path, route, two_rank_mpi):
    comm = two_rank_mpi
    output = Path(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    serial_route = route.removesuffix("-mpi")
    error = None
    if comm.rank == 0:
        try:
            _run_child(serial_route, ROOT, output / "serial", 1, ("spatial-replay",),
                       flags=os.environ.get("XLA_FLAGS", ""))
        except Exception as exc:
            error = str(exc)
    error = comm.bcast(error, root=0)
    assert error is None, error
    for flag in ("lpi", "lfd", "both"):
        driver = _run_driver(route, flag, output / "mpi" / flag, spatial_replay=True)
        assert driver._mpi_rank == comm.rank
        part = driver._voronoi_layout.partition
        assert len(part.local_cells) > part.n_owned_cells
    comm.Barrier()
    if comm.rank == 0:
        for flag in ("lpi", "lfd", "both"):
            serial = _convective_files(output / "serial" / flag)
            mpi = _convective_files(output / "mpi" / flag)
            names = _enabled(flag in ("lpi", "both"), flag in ("lfd", "both"))
            assert serial.keys() == mpi.keys() == {
                (table, name) for table in ("Convday", "Convmon") for name in names}
            for key, (values, *coords) in serial.items():
                assert np.ptp(values) > 0
                for actual, expected in zip(mpi[key], (values, *coords)):
                    np.testing.assert_array_equal(actual, expected, err_msg=str(key))


def test_native_latlon_band_mpi_refuses_lightning(tmp_path, two_rank_mpi):
    from legoesm.driver.model_driver import ModelDriver

    comm = two_rank_mpi
    output = Path(comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0))
    cfg = _config("latlon-scan-mpi", "both")
    driver = ModelDriver(cfg, output_dir=output)
    driver.setup()
    assert driver._is_latlon_mpi()
    assert driver._mpi_rank == comm.rank
    assert set(driver.diagnostics.convective_diagnostic_names) == NAMES
    with pytest.raises(SystemExit) as exc:
        driver.run()
    assert str(exc.value) == (
        "lat-lon C-grid hydrostatic runs carry their face winds between "
        "steps, and this lane cannot: lat-lon band MPI: the band scatter/gather "
        "is written for cell-centre (n_lat) arrays.  Running it would "
        "re-project the winds every step, which removes most of the "
        "eddy kinetic energy within a day.  Run single-process "
        "(one device, or the lat-band enable_latlon_spmd lanes)."
    )


@pytest.mark.parametrize("flag", ["lpi", "lfd", "both"])
def test_native_latband_spmd_refuses_lightning(flag, tmp_path):
    from legoesm.driver.model_driver import ModelDriver

    cfg = _config("latlon-scan", flag)._replace(enable_latlon_spmd=True)
    with pytest.raises(ValueError, match="lightning flags.*lat-band SPMD"):
        cfg.validate_strict()
    with pytest.raises(ValueError, match="lightning flags.*lat-band SPMD"):
        ModelDriver(cfg, output_dir=tmp_path).run()


@pytest.mark.parametrize("route", ["latlon-scan", "latlon-step"])
def test_adaptive_cfl_cannot_rewind_convective_calendar(tmp_path, monkeypatch, route):
    from legoesm.core import cfl

    monkeypatch.setattr(cfl, "cfl_number_from_state", lambda *args, **kwargs: 1.01)
    with pytest.raises(RuntimeError, match="timestep halving would rewind"):
        _run_driver(route, "both", tmp_path, dict.fromkeys(NAMES, 1.0))


def test_column_calendar_accumulator_counts_held_steps(tmp_path):
    _run_child("mpas", ROOT, tmp_path, 1, ("held-replay",))


def _run_held_replay(output):
    import jax
    import jax.numpy as jnp

    evaluations = []

    def sample(T):
        # The first physics solve warms the initially isothermal fixture.
        # The second solve sees warmer air and produces a nonzero sample.
        warm = jnp.mean(T[:, -1]) > 301.0
        jax.debug.callback(evaluations.append, warm, ordered=True)
        return dict.fromkeys(NAMES, jnp.where(warm, 7.0, 0.0))

    config = _config("mpas", "both")._replace(
        start_day=31.0 - 3.5 * DT / 86400.0, physics_update_steps=2, rad_update_steps=2)
    with pytest.MonkeyPatch.context() as patch:
        _replay_lightning(patch, sample, heating=0.025)
        _run_driver("mpas", "both", output, config=config, diag_steps=2)
        jax.effects_barrier()
    assert evaluations == [False, True]
    # Steps 0 and 1 contribute zeros. Step 2 and the first half of held
    # step 3 contribute 7. The second half belongs to February.
    _verify_fields(output, "both", dict.fromkeys(NAMES, 3.0))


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
    first.feed_convective_diagnostics(14, 120.0, {"cape": np.full((2, 4), 2400.0)})
    first.feed_convective_diagnostics(15, 60.0, {"cape": np.full((2, 4), 360.0)})
    sidecar = tmp_path / "cmor.npz"
    first.save_cmor_accumulators(sidecar, convective_only=True)
    with np.load(sidecar) as saved:
        daily = json.loads(saved["convective_daily.__manifest__"].item())
        monthly = json.loads(saved["convective_monthly.__manifest__"].item())
        assert [entry[:4] for entry in daily["data"]] == [
            [0, 15, "cape", 120.], [0, 16, "cape", 60.]]
        [(year, month, name, coverage, key)] = monthly["data_2d"]
        assert (year, month, name, coverage) == (0, 1, "cape", 180.)
        np.testing.assert_array_equal(saved[f"convective_monthly.{key}"], 2760.)

    resumed = collector(tmp_path / "resumed")
    assert resumed.load_cmor_accumulators(sidecar, convective_only=True)
    assert resumed.restored_convective_diagnostics
    resumed.feed_convective_diagnostics(15, 90.0, {"cape": np.full((2, 4), 180.0)})
    window = ConvectiveDiagnosticWindow(("cape",))
    start = 31 - 180.25 / 86400.0
    window.add_sample({"cape": jnp.full((2, 4), 8.)}, start, 0, DT)
    # A valid zero, spanning midnight, supplies 60.25 s to January and
    # 59.75 s to February. Including this interval changes both means.
    window.add_sample({"cape": jnp.zeros((2, 4))}, start, 1, DT)
    transfer(window, resumed)
    resumed.feed_convective_diagnostics(31, 180.0, {"cape": np.full((2, 4), 2160.0)})
    resumed.finalize_cmip_files(np.nextafter(59., 0.))

    files = {p.name.split("_")[1]: p for p in _netcdf_files(tmp_path / "resumed").values()}
    with Dataset(files["Convday"]) as daily:
        np.testing.assert_array_equal(daily["time_bnds"][:],
                                      [[14., 15.], [15., 16.], [30., 31.], [31., 32.]])
        expected = np.array([20., 3.6, 960.0 / 180.25, 2160.0 / 239.75], dtype=np.float32)
        np.testing.assert_array_equal(daily["cape"][:, 0, 0], expected)
    with Dataset(files["Convmon"]) as monthly:
        np.testing.assert_array_equal(monthly["time_bnds"][:], [[0., 31.], [31., 59.]])
        np.testing.assert_array_equal(monthly["cape"][:, 0, 0],
                                      np.array([3900.0 / 450.25, 2160.0 / 239.75],
                                               dtype=np.float32))


@pytest.mark.parametrize("route", ["mpas", "latlon-scan"])
def test_amip_checkpoint_resumes_lightning_window(tmp_path, seam_values, route):
    log = _run_child(route, ROOT, tmp_path, 1, ("restart", str(seam_values)))
    warnings = [line for line in log.splitlines() if line.startswith("WARNING:")]
    assert sum("checkpoint has no previous window sums. "
               "The first window has partial coverage." in line for line in warnings) == 1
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
                for section, entries, period in (
                        ("daily", "data", 31), ("monthly", "data_2d", 1)):
                    prefix = f"convective_{section}."
                    manifest = json.loads(saved[f"{prefix}__manifest__"].item())
                    assert {row[2] for row in manifest[entries]} == NAMES
                    for year, index, name, seconds, key, *_ in manifest[entries]:
                        assert (year, index, seconds) == (0, period, DT)
                        np.testing.assert_array_equal(
                            saved[f"{prefix}{key}"].astype(np.float32),
                            np.float32(values[name] * DT))
        _run_driver(route, "both", output / second, zero, days=resume_days,
                    restart=restart, diag_steps=4)


def _run_flags_off(route, output):
    from jax.tree_util import tree_structure

    from legoesm.driver import compiled_segments
    from legoesm.driver.physics_pipeline import PhysicsPipeline

    config = _config(route, "off")
    if route in ("mpas", "latlon-scan"):
        from tests.atmosphere.test_icon_tb_wiring import _load_icon_deck

        deck = _load_icon_deck("amip_icon_tb.yaml")
        config = config._replace(**{
            key: getattr(deck, key) for key in deck._fields if key.startswith("bechtold_")
        })
        assert not config.bechtold_icon_lpi and not config.bechtold_icon_lfd

    structures = {}
    with pytest.MonkeyPatch.context() as patch:
        if route == "latlon-scan":
            def observe_pack(pack):
                def wrapped(*args, **kwargs):
                    packed = pack(*args, **kwargs)
                    structure = str(tree_structure(packed))
                    # The pinned main tree predates the inactive snow-number slot.
                    if (pack.__name__ == "pack_carry"
                            and "icon_turb_state" in compiled_segments.SegmentCarry._fields):
                        assert type(packed) is compiled_segments.SegmentCarry
                        slots = ("icon_turb_state", "qc_sgs", "N_s")
                        slots = slots if "N_s" in packed._fields else slots[:2]
                        assert packed._fields[-len(slots):] == slots
                        assert all(x is None for x in packed[-len(slots):])
                        suffix = ", None" * len(slots) + "]))"
                        assert structure.endswith(suffix)
                        structure = structure.removesuffix(suffix) + "]))"
                    structures.setdefault(pack.__name__, []).append(structure)
                    return packed
                return wrapped

            physics = PhysicsPipeline.physics_step_no_rad

            def observe_physics(self, *args, **kwargs):
                out = physics(self, *args, **kwargs)
                assert getattr(out, "convective_diagnostics", None) is None
                structures["no_convective_physics_output"] = True
                return out

            patch.setattr(compiled_segments, "pack_carry",
                          observe_pack(compiled_segments.pack_carry))
            patch.setattr(compiled_segments, "pack_forcing",
                          observe_pack(compiled_segments.pack_forcing))
            patch.setattr(PhysicsPipeline, "physics_step_no_rad", observe_physics)
        driver = _run_driver(route, "off", output, config=config)
    if route == "mpas":
        from legoesm.core.state import MPAS_SFC_DIAG_BASE_KEYS, MPAS_SFC_DIAG_EXTRA_KEYS

        # Slots beyond the shared list; the list itself grows with other features (929ca60f1f).
        structures["_sfc_diag"] = len(driver.model._sfc_diag) - len(
            MPAS_SFC_DIAG_BASE_KEYS + MPAS_SFC_DIAG_EXTRA_KEYS)
    if route == "latlon-scan":
        assert set(structures) == {"pack_carry", "pack_forcing", "no_convective_physics_output"}
    (output / "structures.json").write_text(json.dumps(structures, sort_keys=True))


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
    elif mode == "real":
        _run_real_lightning(route, output)
    elif mode == "spatial-replay":
        for flag in ("lpi", "lfd", "both"):
            _run_driver(route, flag, output / flag, spatial_replay=True)
    elif mode == "held-replay":
        _run_held_replay(output)
    else:
        assert mode == "off" and not payload
        _run_flags_off(route, output)
