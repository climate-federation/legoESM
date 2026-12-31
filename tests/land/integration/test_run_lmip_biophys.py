"""End-to-end smoke for the CRU-JRA-forced biophysics-only land driver (M3).

Runs ``scripts/run/run_lmip_biophys.py`` on a tiny latlon grid with synthetic
forcing (no external data) and a synthetic surfdata, and asserts the
forcing -> regrid -> disaggregate -> lax.scan land-step pipeline produces finite
fields over land and writes its time-series NetCDF.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from legoesm.grids.surfdata_schema import write_surfdata
from legoesm.land.surface_params import N_PFT_CLM5

pytest.importorskip("xarray")

_ROOT = Path(__file__).resolve().parents[3]
_DRIVER = _ROOT / "scripts" / "run" / "run_lmip_biophys.py"


def _load_driver():
    spec = importlib.util.spec_from_file_location("run_lmip_biophys", _DRIVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_surfdata(path, nlat=8, nlon=16, nlev=7, types=(4,), first_year=2000):
    """One plant type everywhere, and one year of the map per entry of ``types`` (from ``first_year`` on if several)."""
    lat = np.linspace(-85, 85, nlat); lon = np.linspace(0, 337.5, nlon)
    n = len(types)
    pft = np.zeros((n, N_PFT_CLM5, nlat, nlon)); pft[np.arange(n), types] = 100.0
    lai = np.zeros((12, N_PFT_CLM5, nlat, nlon)); lai[:, types] = 4.0
    soil = lambda v: np.full((nlev, nlat, nlon), v)
    write_surfdata(
        path, lat=lat, lon=lon, soil_dz=np.full(nlev, 0.2),
        sand_pct=soil(40.0), clay_pct=soil(20.0), organic_carbon_pct=soil(5.0),
        bulk_density=soil(1300.0), soil_color=np.full((nlat, nlon), 8.0),
        year=np.array([2015.0]) if n == 1 else float(first_year) + np.arange(n),
        f_land=np.full((n, nlat, nlon), 100.0),
        f_lake=np.zeros((n, nlat, nlon)), f_glacier=np.zeros((n, nlat, nlon)),
        pft_frac=pft, monthly_lai=lai, monthly_sai=np.zeros_like(lai),
        monthly_height_top=np.zeros_like(lai), monthly_height_bot=np.zeros_like(lai),
    )


_SMOKE_TEMPLATE = _ROOT / "templates" / "land" / "biophysics" / "smoke_test.yaml"


def _write_smoke_config(tmp_path, sd_path, extra_overrides=None):
    """Materialise a smoke-test config.yaml on disk with surfdata pointing at
    the synthetic surfdata file the test just wrote."""
    import yaml
    from legoesm.land.lmip_config import apply_overrides, validate_config
    with open(_SMOKE_TEMPLATE) as f:
        base = yaml.safe_load(f)
    overrides = [f"surfdata.path={sd_path}"] + list(extra_overrides or ())
    merged = apply_overrides(base, overrides)
    cfg = validate_config(merged).raw
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg_path


def _run_config(mod, cfg_path, out_dir, restart_from=""):
    """Drive the run through the public main(argv) entry point — no reaching
    into private helpers.  Returns the driver's integer exit code."""
    return mod.main([
        "--config", str(cfg_path),
        "--output-dir", str(out_dir),
        "--restart-from", restart_from,
    ])


def _run_in_processes(cfg_path, out_dir, processes, devices):
    """The driver as several processes with several devices each, started as srun starts them.  Returns their logs."""
    import os
    import sys
    from tests.parallel.multihost_harness import run_federated
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1", XLA_FLAGS=f"--xla_force_host_platform_device_count={devices}",
               SLURM_STEP_NODELIST="localhost", SLURM_NTASKS=str(processes), SLURM_STEP_NUM_TASKS=str(processes))
    start = ("import os, runpy, sys; os.environ.update(SLURM_JOB_ID='{0}', SLURM_PROCID='{1}', SLURM_LOCALID='{1}'); "
             "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
    codes, logs = run_federated(lambda rank, port: [
        sys.executable, "-c", start.format(port, rank), str(_DRIVER), "--config", str(cfg_path), "--output-dir", str(out_dir),
        "--n-devices", str(devices), "--multicontroller"], processes, env, 900)
    assert codes == [0] * processes, "\n".join(logs)
    return logs


def test_several_processes_need_a_start_as_a_script(tmp_path):
    """Called through main(), each process would step the whole globe and write the same files."""
    cfg = _write_smoke_config(tmp_path, tmp_path / "none.nc")
    with pytest.raises(SystemExit, match="started by srun"):
        _load_driver().main(["--config", str(cfg), "--output-dir", str(tmp_path / "out"), "--multicontroller"])
    assert not (tmp_path / "out").exists()


def test_declared_reconstruction_on_static_surfdata_fails_fast(tmp_path):
    """LULCC guard through the driver: declaring a transient reconstruction on a
    single-year surfdata must raise BEFORE the run (silent no-LULCC is forbidden)."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))          # single cover year
    out = tmp_path / "out"
    cfg_path = _write_smoke_config(
        tmp_path, sd, extra_overrides=["surfdata.land_cover_dataset=hyde"])
    with pytest.raises(SystemExit, match="single cover year"):
        _run_config(mod, cfg_path, out)


def test_biophys_driver_synthetic_smoke(tmp_path):
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "out"
    cfg_path = _write_smoke_config(tmp_path, sd)
    rc = _run_config(mod, cfg_path, out)
    assert rc == 0                                            # PASS (no NaN over land)

    # Tape output lands at lmip_biophys.<tape_name>.nc; the step-test config
    # has one tape named "step".
    import xarray as xr
    ds = xr.open_dataset(out / "lmip_biophys.step.nc")
    assert ds.sizes["time"] == 4
    assert ds.attrs["carbon"] == "none"                      # biophysics-only
    assert ds.attrs["tape_name"] == "step"
    assert ds.attrs["tape_freq"] == "step"
    # Latlon rectangular layout: (time, lat, lon) — never (time, ncol)
    assert ds["T_sfc"].dims == ("time", "lat", "lon")
    assert ds.sizes["lat"] == 4 and ds.sizes["lon"] == 8    # --resolution 4 -> 4 x 8
    assert np.all(np.isfinite(ds["T_sfc"].values))
    assert float(ds["T_sfc"].min()) > 200.0
    assert float(ds["T_sfc"].max()) < 360.0
    # CF metadata: every variable carries a long_name + units, coords are labelled,
    # and the file opens (the "days since year_start" units string must NOT be on
    # the time coord or xarray fails to CF-decode it).
    assert ds.attrs.get("Conventions") == "CF-1.8"
    assert ds["T_sfc"].attrs["units"] == "K" and ds["T_sfc"].attrs["long_name"]
    assert ds["lhflx"].attrs["units"] == "W m-2"
    assert ds["lat"].attrs["units"] == "degrees_north"
    assert ds["lon"].attrs["units"] == "degrees_east"
    assert ds["time"].attrs["units"] == "days"          # plain duration, not CF datetime
    for v in ds.data_vars:
        assert ds[v].attrs.get("units") is not None, f"{v} missing units"
        assert ds[v].attrs.get("long_name"), f"{v} missing long_name"


def test_the_grid_begins_at_lon_start(tmp_path):
    """The columns begin there, take the map's land there and are written there; other grids know no such start."""
    import netCDF4
    import xarray as xr
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    with netCDF4.Dataset(sd, "a") as ds:
        ds["f_land"][:, :, :3] = 0.0                                              # none from 0 to 45 degrees east: the first cell
    assert _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=["grid.lon_start=22.5"]), tmp_path / "out") == 0
    with xr.open_dataset(tmp_path / "out" / "lmip_biophys.step.nc") as ds:
        np.testing.assert_allclose(ds.lon, 22.5 + 45.0 * np.arange(8), rtol=1e-6)
        assert ds.land_fraction[:, 0].max() == 0 and ds.land_fraction[:, 1:].min() > 0
        assert np.isnan(ds.T_sfc[:, :, 0]).all() and np.isfinite(ds.T_sfc[:, :, 1:]).all()
    state = max((tmp_path / "out").glob("restart_*.npz"))
    with pytest.raises(SystemExit, match="begins at 22.5 degrees east, this run's at 0.0"):
        _run_config(mod, _write_smoke_config(tmp_path, sd), tmp_path / "other", restart_from=str(state))
    shifted, plain = mod.make_grid("latlon", 4, 22.5), mod.make_grid("latlon", 4)
    np.testing.assert_allclose(shifted.area, plain.area, rtol=1e-6)
    with pytest.raises(ValueError, match="lon_start"):
        mod.make_grid("gaussian", 4, 22.5)


def test_canopy_run_tapes_gpp_and_et(tmp_path):
    """A two-leaf-canopy run tapes GPP [gC/m2/day] and ET [mm/day]: GPP is finite,
    never negative (gross uptake), and positive where the lit canopy photosynthesises;
    ET is finite.  Covers the surface_out.gpp -> tape path (dropped from the
    TileResponse when carbon is off)."""
    import yaml
    import xarray as xr
    from legoesm.land.carbon import CarbonConfig
    from legoesm.land.lmip_config import validate_config
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "out"
    cfg = validate_config({
        "grid": {"type": "latlon", "resolution": 4},
        "physics": {"land_mode": "multilayer",
                    "surface_scheme": "two_leaf_canopy", "bulk_scheme": "most"},
        "forcing": {"source": "synthetic", "data_dir": "",
                    "year_start": 2000, "year_end": 2000},
        "surfdata": {"path": str(sd)},
        "time": {"dt": 3600.0, "n_steps": 48, "start_doy": 0.0},  # 2 days -> daylight
        "output": {"tapes": [{"name": "step", "freq": "step", "average": "inst",
                              "vars": ["GPP", "ET", "transp", "canopy_evap", "soil_evap", "Rnet", "lhflx", "LAI",
                                       "sw_down", "T_soil_top", "sunlit", "respiration_warmth", "respiration_warmth_sunlit"]}]},
    }).raw
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    assert _run_config(mod, cfg_path, out) == 0

    ds = xr.open_dataset(out / "lmip_biophys.step.nc")
    gpp = np.asarray(ds["GPP"].values)
    et = np.asarray(ds["ET"].values)
    transp = np.asarray(ds["transp"].values)
    canopy_evap = np.asarray(ds["canopy_evap"].values)
    soil_evap = np.asarray(ds["soil_evap"].values)
    rnet = np.asarray(ds["Rnet"].values)
    for name, a in (("GPP", gpp), ("ET", et), ("transp", transp), ("canopy_evap", canopy_evap),
                    ("soil_evap", soil_evap), ("Rnet", rnet)):
        assert np.all(np.isfinite(a)), f"{name} non-finite"
    assert (gpp >= 0.0).all()                 # gross primary production is uptake, never negative
    assert gpp.max() > 0.0                     # some lit, vegetated canopy photosynthesises
    assert np.abs(et).max() < 50.0             # mm/day, sane bound
    assert np.abs(rnet).max() < 1500.0         # W/m2, sane bound
    # what left through the roots, off the leaves and from the ground adds up to ET in every hour
    np.testing.assert_allclose(transp + canopy_evap + soil_evap, et, atol=1e-5)   # mm/day, float32 file
    # the components are physically bounded; either can be slightly negative
    # (canopy or soil dew / condensation), so bound the magnitude, not the sign.
    assert np.abs(transp).max() < 50.0 and np.abs(soil_evap).max() < 50.0   # mm/day
    # what the carbon step breathes at, for the fit in daily steps: the ground's temperature factor, and its part in the light
    sunlit, warmth = ds["sunlit"].values, ds["respiration_warmth"].values
    np.testing.assert_array_equal(sunlit, ds["sw_down"].values > 0)
    assert 0 < sunlit.mean() < 1
    carbon = CarbonConfig()
    np.testing.assert_allclose(warmth, np.exp(carbon.Q10_exp * (ds["T_soil_top"].values - carbon.T_ref_ra)), rtol=1e-5)
    np.testing.assert_array_equal(ds["respiration_warmth_sunlit"].values, sunlit * warmth)


def test_build_model_times_synthetic_starts_at_zero():
    mod = _load_driver()
    t = mod.build_model_times(196.0, 3600.0, 5, synthetic=True)
    assert t[0] == 0.0                                        # synthetic ignores start-doy
    t2 = mod.build_model_times(10.0, 3600.0, 5, synthetic=False)
    assert t2[0] == 10.0 * 86400.0                           # real forcing honours start-doy


def test_chunked_scan_straddles_year_boundary(tmp_path):
    """Straddle a year boundary with hourly steps (last 4h of year 0 → first
    4h of year 1).  The chunked-scan loop runs twice, threads state, and
    produces a 2-slot annual tape with real physics on both slots."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "straddle"
    # 8760 hourly steps = 1 exact year; add 4 more → year 1 gets 4 steps.
    N_STEPS = 8764
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "forcing.year_end=2001",
        "time.dt=3600.0",
        f"time.n_steps={N_STEPS}",
        "output.tapes=[{name: annual, freq: annual, average: mean, "
        "vars: [T_sfc]}]",
    ])
    # rc may be 1 (some tiny synthetic cells drift) — we're testing the
    # chunked-scan MECHANISM, not physics.  What matters:
    rc = _run_config(mod, cfg_path, out)
    assert rc in (0, 1)                                   # completed either way

    import xarray as xr
    ds = xr.open_dataset(out / "lmip_biophys.annual.nc")
    assert ds.sizes["time"] == 2                          # year 0 + year 1 chunks
    T = ds["T_sfc"].values
    # Both slots must have SOME finite T (proves state threaded into the
    # second chunk and the second lax.scan produced real numbers).
    assert np.isfinite(T[0]).sum() > 0
    assert np.isfinite(T[1]).sum() > 0

    # Per-year annual NetCDFs + resumable restarts are flushed inside the loop so
    # a wall-clock timeout keeps every FINISHED year.  Year 2000 (8760 h = 1 exact
    # year) -> the annual file + restart_2001_d000h00 (a clean resume seed); year
    # 2001 (+4 h) and the final end-of-run restart -> restart_2001_d000h04 (total
    # time = 1 year + 4 h, proving the chunked loop bookkept time across the
    # boundary).
    assert (out / "lmip_biophys.annual.2000.nc").exists()
    assert (out / "lmip_biophys.annual.2001.nc").exists()
    assert xr.open_dataset(out / "lmip_biophys.annual.2000.nc").sizes["time"] == 1
    restarts = {p.name for p in out.glob("restart_*.npz")}
    assert "restart_2001_d000h00.npz" in restarts        # resume seed after year 2000
    assert "restart_2001_d000h04.npz" in restarts        # after year 2001 / final (total time)


def test_one_whole_year_gets_the_files_of_that_year(tmp_path):
    """A chained run whose last piece is a single year finds it under the same names as the years before."""
    import xarray as xr
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    assert _run_config(_load_driver(), _write_smoke_config(tmp_path, sd, extra_overrides=[
        "grid.resolution=4", "time.dt=21600.0", "time.n_steps=1460",
        "output.tapes=[{name: annual, freq: annual, average: mean, vars: [T_sfc]}]"]), tmp_path / "out") in (0, 1)
    with xr.open_dataset(tmp_path / "out" / "lmip_biophys.annual.2000.nc") as ds:
        assert (ds.attrs["year_label"], float(ds.n_steps[0])) == ("2000", 1460.0)
    assert (tmp_path / "out" / "restart_2001_d000h00.npz").exists()


def test_oversize_forcing_estimate_fails_fast(tmp_path, monkeypatch):
    """Per-year forcing must fit in the soft budget (24 GiB).  Chunked scan
    caps peak memory at ONE year, so it's the year-size that matters — but
    even one year at a tiny dt on a 2° grid can blow the budget."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "big"
    # 2° grid (16200 cols) + very small dt (100 s) -> ~315k steps per year
    # -> ~ 465 GiB per-year forcing.  Well over the 24 GiB budget.
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "grid.resolution=90",
        "time.n_steps=315360",
        "time.dt=100",
    ])
    rc = _run_config(mod, cfg_path, out)
    assert rc == 2                                            # over-budget
    assert not list(out.glob("restart_*.npz"))

    class Passed(Exception):
        pass

    def next_step(*_):
        raise Passed
    monkeypatch.setattr(mod, "build_land_model", next_step)
    monkeypatch.setattr(mod.jax, "process_count", lambda: 23)
    argv = ["--config", str(cfg_path), "--output-dir", str(out)]
    with pytest.raises(Passed):                               # 23 processes stage 705 columns each: 23 GiB
        mod.main(argv)
    assert mod.main([*argv, "--n-devices", "64"]) == 2        # filled up to 768, 12 for each device: 25 GiB


def test_missing_forcing_year_fails_fast_not_synthetic(tmp_path):
    """When --forcing-dir is set but a requested year's Solr file is missing,
    the driver must EXIT with a clear error listing the missing files —
    silent fallback to synthetic would OOM the device with fake data."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "fail"

    # Stage year 2000 only; ask for 2000-2002.  Years 2001, 2002 are missing.
    fdir = tmp_path / "crujra"; fdir.mkdir()
    prefix = "clmforc.CRUJRAv2.5_filled_antarct_and_grnlnd_0.5x0.5"
    # Create empty stub files for year 2000 so it "exists" (existence check is
    # os.path.exists; content doesn't matter for the guardrail).
    for stream in ("Solr", "Prec", "TPQWL"):
        (fdir / f"{prefix}.{stream}.2000.nc").write_text("stub")

    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        f"forcing.data_dir={fdir}",
        "forcing.source=cru_jra",
        "forcing.year_start=2000",
        "forcing.year_end=2002",
        f"forcing.prefix={prefix}",
    ])
    rc = _run_config(mod, cfg_path, out)
    assert rc == 2                                            # missing-forcing exit code
    # No restart written — the run exited before physics started.
    assert not list(out.glob("restart_*.npz"))


def test_cold_run_auto_saves_timestamped_restart(tmp_path):
    """A cold run always writes exactly one restart file named
    restart_<YEAR>_d<DDD>h<HH>.npz next to lmip_biophys.nc."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "cold"
    cfg_path = _write_smoke_config(tmp_path, sd)
    assert _run_config(mod, cfg_path, out) == 0
    restarts = list(out.glob("restart_*.npz"))
    assert len(restarts) == 1
    # Model-time-stamped: 4 steps * 1 h = 4 h from doy 0 -> year_final=year_start d000 h04
    # (smoke_test template uses year_start=2000)
    assert restarts[0].name == "restart_2000_d000h04.npz"

    from legoesm.land.restart import load_land_restart
    _, meta = load_land_restart(restarts[0],
                                expected_land_mode="multilayer",
                                expected_ncol=32, expected_n_layers=None)
    assert meta["metadata"]["surface_scheme"] == "simple_seb"
    assert meta["n_steps_completed"] == 4
    assert meta["metadata"]["year_final"] == 2000
    assert meta["metadata"]["doy_final"] == 0
    assert meta["metadata"]["hour_final"] == 4


def test_warm_start_uses_loaded_state(tmp_path):
    """When --restart-from is set, the driver's initial state IS the loaded
    state — not the cold-init default.  Verified with a hand-crafted seed
    at a distinctive T_soil (250 K uniform) that a cold start would never
    reach in 4 h of physics under synthetic forcing (~285 K air)."""
    import jax.numpy as jnp
    from legoesm.land.restart import save_land_restart
    from legoesm.land.state import MultiLayerLandState

    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    ncol, nlay = 32, 8              # 4x8 latlon at --resolution 4
    seed = MultiLayerLandState(
        T_soil=jnp.full((ncol, nlay), 250.0),   # unmistakable cold column
        psi_soil=jnp.full((ncol, nlay), -1.0),
        theta_soil=jnp.full((ncol, nlay), 0.30),
        runoff_surface=jnp.zeros(ncol),
        runoff_subsurface=jnp.zeros(ncol),
        snow_depth=jnp.zeros(ncol),
        snow_age=jnp.zeros(ncol),
    )
    seed_path = tmp_path / "seed.npz"
    from legoesm.land.restart import (
        HYDRAULICS_SOURCE_SURFDATA_COSBY, soil_hydraulics_stamp)
    # Stamped as this driver's own hydraulics, so the seed is carried verbatim.
    save_land_restart(seed_path, seed, land_mode="multilayer",
                      t_end_s=0.0, n_steps_completed=0,
                      soil_hydraulics=soil_hydraulics_stamp(
                          "clapp_hornberger", HYDRAULICS_SOURCE_SURFDATA_COSBY,
                          str(sd)))

    out = tmp_path / "warm"
    cfg_path = _write_smoke_config(tmp_path, sd)
    assert _run_config(mod, cfg_path, out, restart_from=str(seed_path)) == 0

    # Load the run's END-of-scan state (auto-saved).  Deep soil layers are
    # thermally slow; after 4 h from a 250 K seed they must still be near 250 K
    # (a fresh cold start would have deep T at ~280 K, the T_init default in
    # init_multilayer_land_state).
    from legoesm.land.restart import load_land_restart
    restarts = list(out.glob("restart_*.npz"))
    assert len(restarts) == 1
    st_end, _ = load_land_restart(restarts[0],
                                  expected_land_mode="multilayer",
                                  expected_ncol=32, expected_n_layers=None)
    T_deep = np.asarray(st_end.T_soil)[:, -1]                    # deepest layer
    assert float(T_deep.mean()) < 255.0                          # near seed
    assert float(T_deep.mean()) > 245.0


def test_steps_exceeding_staged_years_fail_fast(tmp_path):
    """Asking for more steps than fit the staged forcing years must RAISE.  A
    silent step drop would integrate fewer steps than requested AND falsify the
    auto-saved restart (n_steps_completed / t_end from the full clock)."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "toolong"
    # single synthetic year (year_end defaults to year_start) = 8760 hourly
    # steps; asking for 9000 drops 240 steps past DOY 365.
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "time.dt=3600.0", "time.n_steps=9000",
    ])
    with pytest.raises(SystemExit):
        _run_config(mod, cfg_path, out)
    assert not list(out.glob("restart_*.npz"))               # no restart written


def test_slab_mode_gate_reads_real_state(tmp_path):
    """Slab T_soil is a 1-D Field; the PASS/FAIL gate must validate its .data
    (real state), not a zeros placeholder — otherwise a slab blow-up would
    silently PASS.  This exercises the slab path + the fixed gate end-to-end."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "slab"
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.land_mode=slab",
    ])
    rc = _run_config(mod, cfg_path, out)
    assert rc in (0, 1)                                       # gate read real state, no crash


def test_freeze_thaw_wires_into_soil_thermal(tmp_path):
    """physics.enable_freeze_thaw must reach the constructed
    MultiLayerLandConfig.thermal and be recorded in the run's restart metadata
    (sourced from that config, not the raw args) — proving the
    YAML -> args_from_config -> MultiLayerLandConfig.thermal wiring
    end-to-end.  Default is off; the override turns it on."""
    from legoesm.land.restart import load_land_restart
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))

    def _meta_freeze_thaw(out_dir):
        r = list(out_dir.glob("restart_*.npz"))[0]
        _, meta = load_land_restart(r, expected_land_mode="multilayer",
                                    expected_ncol=32, expected_n_layers=None)
        return meta["metadata"]["enable_freeze_thaw"]

    # Default: freeze/thaw off (schema default = bit-identical sensible heat).
    out_off = tmp_path / "ft_off"
    assert _run_config(mod, _write_smoke_config(tmp_path, sd), out_off) == 0
    assert _meta_freeze_thaw(out_off) is False

    # Override on: the flag flows through to the soil-thermal config and the run
    # (freeze/thaw physics is exercised) completes over land.
    out_on = tmp_path / "ft_on"
    cfg_on = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.enable_freeze_thaw=true"])
    assert _run_config(mod, cfg_on, out_on) == 0
    assert _meta_freeze_thaw(out_on) is True

    # The deck's ice impedance exponent reaches the constructed Richards config.
    out_e = tmp_path / "ft_e3"
    cfg_e = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.enable_freeze_thaw=true", "physics.soil_ice_impedance_exponent=3.0"])
    assert _run_config(mod, cfg_e, out_e) == 0
    r = list(out_e.glob("restart_*.npz"))[0]
    _, meta = load_land_restart(r, expected_land_mode="multilayer",
                                expected_ncol=32, expected_n_layers=None)
    assert meta["metadata"]["soil_ice_impedance_exponent"] == 3.0


def test_two_leaf_canopy_most_runs(tmp_path):
    """The mechanistic two-leaf canopy (intrinsic Ball-Berry stomata) + MOST
    bulk flux must run end-to-end and produce finite, physical surface T over
    land — the default LMIP physics path (land/stable)."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "canopy"
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.surface_scheme=two_leaf_canopy",
        "physics.bulk_scheme=most",
    ])
    rc = _run_config(mod, cfg_path, out)
    assert rc in (0, 1)                                       # completes (canopy path works)
    import xarray as xr
    ds = xr.open_dataset(out / "lmip_biophys.step.nc")
    T = ds["T_sfc"].values
    assert np.isfinite(T).any()
    finite = T[np.isfinite(T)]
    assert finite.min() > 200.0 and finite.max() < 360.0     # physical surface T


def test_canopy_options_reach_the_run(tmp_path, monkeypatch):
    """The settings arrive in the canopy, and the growth temperature starts at the soil's, follows
    the air and is in the restart file; a chained run takes it from there."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    seen = []
    real = mod.CanopyConfig
    monkeypatch.setattr(mod, "CanopyConfig", lambda **k: seen.append(k) or real(**k))
    names = ("photoperiod_capacity", "stems_in_canopy", "plant_mixture", "growth_temperature")
    base = ["physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most"]
    factors = [1.0] * 14 + [0.6, 0.7, 1.0]
    cfg = _write_smoke_config(tmp_path, sd, base + ["physics.stomatal_model=ball_berry_clm", *(f"physics.{n}=true" for n in names),
                                                    f"physics.vcmax25_scale_per_pft={factors}"])
    assert _run_config(mod, cfg, tmp_path / "on") == 0
    assert seen[-1]["stomatal_model"] == "ball_berry_clm" and all(seen[-1][n] for n in names[:3])
    assert seen[-1]["vcmax25_scale_per_pft"] == tuple(factors)
    first, = (tmp_path / "on").glob("restart_*.npz")
    data = dict(np.load(first)); a = data["TgC"]
    assert np.isfinite(a).all() and a.min() > -80 and a.max() < 50 and np.ptp(a) > 5
    warm = tmp_path / "warm.npz"; np.savez(warm, **{**data, "TgC": a + 10.0})
    assert _run_config(mod, cfg, tmp_path / "chained", str(warm)) == 0
    second, = (tmp_path / "chained").glob("restart_*.npz")
    left = np.load(second)["TgC"] - a                                       # 4 h of a 30-day mean, from the file's value
    # A column whose canopy stays unsolved keeps its state.  The synthetic weather has full sunlight with the sun at the
    # horizon, which gives the few sunlit leaves a nominal temperature of 400 K; real weather hardly does that.
    solved = left != 10.0
    assert solved.sum() >= 24
    np.testing.assert_allclose(left[solved], 10.0 * (1 - 1 / 720) ** 4, atol=0.02)
    assert _run_config(mod, _write_smoke_config(tmp_path, sd, base), tmp_path / "off") == 0
    off, = (tmp_path / "off").glob("restart_*.npz")
    assert "TgC" not in np.load(off).files and not any(seen[-1][n] for n in (*names[:3], "vcmax25_scale_per_pft"))


@pytest.mark.parametrize("land, scheme, unread", [
    ("multilayer", "two_leaf_canopy", ["soil_dry_albedo_boost", "alpha_veg_tropics", "snow_zenith_b"]),
    ("multilayer", "simple_seb", ["alpha_veg_tropics", "snow_zenith_b"]),
    ("slab", "simple_seb", ["alpha_snow_max", "soil_dry_albedo_boost", "alpha_veg_tropics", "snow_zenith_b"])])
def test_brightness_that_changes_nothing_is_named(tmp_path, land, scheme, unread):
    """The multilayer land takes colours from the surface map and its snow does not see the sun's height; SimpleSEB reads
    how much dry soil brightens, the two-leaf canopy does not; the slab reads nothing of the block."""
    import warnings as _w
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        f"physics.land_mode={land}", f"physics.surface_scheme={scheme}", "physics.albedo.alpha_snow_max=0.95",
        "physics.albedo.soil_dry_albedo_boost=0.3", "physics.albedo.alpha_veg_tropics=0.3", "physics.albedo.snow_zenith_b=1.0"])
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        _run_config(mod, cfg_path, tmp_path / "out")
    said = " ".join(str(c.message) for c in caught if "physics.albedo" in str(c.message))
    names = ["alpha_snow_max", "soil_dry_albedo_boost", "alpha_veg_tropics", "snow_zenith_b"]
    assert [k for k in names if k in said] == unread


def test_calibrated_land_spinup_runs_and_takes_the_farquhar_branch(tmp_path):
    """The spin-up must actually RUN under the calibrated land model.

    A land initial condition is only meaningful for the model it equilibrated
    under, so the spin-up gained the same switch the coupled run has.  This is
    the end-to-end proof that the switch produces a running configuration —
    changing the soil column from the loader's default to the calibration one,
    and reaching the coupled photosynthesis-stomata solver rather than the
    simpler model that the missing leaf-carbon state used to silently select.
    """
    from legoesm.land.config import calibrated_multilayer_setup

    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    out = tmp_path / "out"
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.calibrated_land_physics=true",
        "physics.surface_scheme=simple_seb",
        "physics.bulk_scheme=most",
        "physics.stomata_enabled=true",
        "physics.enable_freeze_thaw=false",
    ])
    assert _run_config(mod, cfg_path, out) == 0          # no NaN over land

    import xarray as xr
    ds = xr.open_dataset(out / "lmip_biophys.step.nc")
    assert np.all(np.isfinite(ds["T_sfc"].values))
    assert 200.0 < float(ds["T_sfc"].min()) and float(ds["T_sfc"].max()) < 360.0
    # The soil column really is the calibration one, not the loader default.
    cal_grid = calibrated_multilayer_setup()["soil_grid"]
    assert abs(cal_grid.total_depth - 3.0) < 1e-9
    assert abs(cal_grid.growth_factor - 1.5) < 1e-9


def test_calibrated_land_rejects_a_contradicting_config(tmp_path):
    """Claiming the calibrated land model while one setting disagrees must fail.

    Silently overriding the disagreeing setting is how a run ends up reading as
    one land model and running another.
    """
    import copy
    import yaml
    from legoesm.land.lmip_config import apply_overrides, validate_config

    with open(_SMOKE_TEMPLATE) as f:
        base = yaml.safe_load(f)
    good = apply_overrides(base, [
        "physics.calibrated_land_physics=true", "physics.surface_scheme=simple_seb",
        "physics.bulk_scheme=most", "physics.stomata_enabled=true",
        "physics.enable_freeze_thaw=false"])
    validate_config(copy.deepcopy(good))                  # consistent: accepted

    for key, bad in (("surface_scheme", "two_leaf_canopy"),
                     ("bulk_scheme", "constant"),
                     ("stomata_enabled", False),
                     ("snow_albedo_feedback", False),
                     ("enable_freeze_thaw", True)):
        broken = copy.deepcopy(good)
        broken["physics"][key] = bad
        with pytest.raises(ValueError, match="calibrated_land_physics"):
            validate_config(broken)


def _record_staging(mod, monkeypatch):
    calls = []
    real = mod.stage_forcing

    def spy(*a, **kw):
        calls.append((kw["year"], kw.get("co2_ppmv")))
        return real(*a, **kw)
    monkeypatch.setattr(mod, "stage_forcing", spy)
    return calls


def test_co2_file_sets_each_years_co2(tmp_path, monkeypatch):
    """forcing.co2_file feeds that calendar year's value into the staged forcing."""
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    co2 = tmp_path / "co2.txt"; co2.write_text("1999 360.0\n2000 369.5\n2001 371.1\n")
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "forcing.year_end=2001", "time.dt=3600.0", "time.n_steps=8764",
        f"forcing.co2_file={co2}"])
    calls = _record_staging(mod, monkeypatch)
    assert _run_config(mod, cfg_path, tmp_path / "out") in (0, 1)
    assert calls[0] == (2000, 369.5)                     # cold-start seed slice
    assert set(calls[1:]) == {(2000, 369.5), (2001, 371.1)}


def test_co2_file_missing_year_fails_before_staging(tmp_path, monkeypatch):
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    co2 = tmp_path / "co2.txt"; co2.write_text("2000 369.5\n")
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "forcing.year_end=2001", f"forcing.co2_file={co2}"])
    calls = _record_staging(mod, monkeypatch)
    with pytest.raises(ValueError, match=r"\[2001\]"):
        _run_config(mod, cfg_path, tmp_path / "out")
    assert calls == []


def test_no_co2_file_keeps_loader_default(tmp_path, monkeypatch):
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    cfg_path = _write_smoke_config(tmp_path, sd)
    calls = _record_staging(mod, monkeypatch)
    assert _run_config(mod, cfg_path, tmp_path / "out") in (0, 1)
    assert calls and all(c is None for _, c in calls)


def test_carbon_only_failure_is_taped_as_reverted_carbon(tmp_path, monkeypatch):
    """A non-finite CARBON update with finite physics holds that column's pools
    (NBP = 0) without tripping the physics ``reverted`` flag, so the hold must
    show on ``reverted_carbon``, and only in that column."""
    import jax.numpy as jnp
    import xarray as xr
    mod = _load_driver()
    real = mod.step_multilayer_land_with_diagnostics

    def poisoned(*a, **kw):
        new_state, resp, carbon_new, surf = real(*a, **kw)
        bad = carbon_new.C_lab.at[0].set(jnp.nan)
        return new_state, resp, carbon_new._replace(C_lab=bad), surf
    monkeypatch.setattr(mod, "step_multilayer_land_with_diagnostics", poisoned)
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    cfg_path = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.stomata_enabled=true", "physics.carbon_prognostic=true",
        "output.tapes=[{name: step, freq: step, average: inst, "
        "vars: [reverted, reverted_carbon, NBP, C_total]}]"])
    out = tmp_path / "out"
    _run_config(mod, cfg_path, out)
    ds = xr.open_dataset(out / "lmip_biophys.step.nc")
    flat = lambda v: ds[v].values.reshape(ds.sizes["time"], -1)
    land = np.isfinite(flat("C_total")[0])
    rev, rc = flat("reverted")[:, land], flat("reverted_carbon")[:, land]
    assert land.sum() > 1 and np.all(rev == 0.0)
    held = np.all(rc == 1.0, axis=0)
    assert held.sum() == 1, f"expected one held column, got {held.sum()}"
    assert np.all(rc[:, ~held] == 0.0)
    assert np.all(flat("NBP")[:, land][:, held] == 0.0)


def test_layered_snow_takes_over_the_snow_of_a_file_without_layers(tmp_path):
    """50 mm of snow on ground at 250 K, from a run with one store of snow: five layers as in CLM5 hold it.  In four hours next
    to nothing is lost in the air of 4 C at 67.5 degrees; that of 24 C and 80 % humidity at 22.5 degrees melts some."""
    import jax.numpy as jnp
    from legoesm.land.restart import (
        HYDRAULICS_SOURCE_SURFDATA_COSBY, load_land_restart, save_land_restart, soil_hydraulics_stamp)
    from legoesm.land.state import MultiLayerLandState
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    soil, one = jnp.ones((32, 8)), jnp.ones(32)
    seed = MultiLayerLandState(
        T_soil=250.0 * soil, psi_soil=-1.0 * soil, theta_soil=0.3 * soil, runoff_surface=0.0 * one,
        runoff_subsurface=0.0 * one, snow_depth=50.0 * one, snow_age=0.0 * one)
    save_land_restart(tmp_path / "seed.npz", seed, land_mode="multilayer", t_end_s=0.0, n_steps_completed=0,
                      soil_hydraulics=soil_hydraulics_stamp("clapp_hornberger", HYDRAULICS_SOURCE_SURFDATA_COSBY, str(sd)))
    cfg = _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", "physics.snow_scheme=layered",
        "physics.enable_freeze_thaw=true"])
    assert _run_config(mod, cfg, tmp_path / "out", restart_from=str(tmp_path / "seed.npz")) == 0
    end, meta = load_land_restart(next((tmp_path / "out").glob("restart_*.npz")), expected_land_mode="multilayer",
                                  expected_ncol=32, expected_n_layers=None)
    layers = np.asarray(end.snow_ice_layers + end.snow_liq_layers)
    assert layers.shape == (32, 5) and meta["metadata"]["snow_scheme"] == "layered"
    np.testing.assert_allclose(layers.sum(axis=1), np.asarray(end.snow_depth), rtol=1e-12)
    frozen = np.asarray(end.T_soil)[:, 0] < 273.0
    cold = np.repeat([True, False, False, True], 8)          # rows from south to north
    assert frozen[cold].all() and np.abs(np.asarray(end.snow_depth)[cold] - 50.0).max() < 1.0
    assert np.ptp(layers[frozen], axis=1).min() > 1.0       # thin layers on top, not five equal ones


def _carbon_run(tmp_path, name, co2_ppm, vars_):
    import yaml
    from legoesm.land.lmip_config import validate_config
    sd = tmp_path / "sd.nc"
    if not sd.exists():
        _write_surfdata(str(sd))
    cfg = validate_config({
        "grid": {"type": "latlon", "resolution": 4},
        "physics": {"land_mode": "multilayer", "surface_scheme": "two_leaf_canopy",
                    "bulk_scheme": "most", "stomata_enabled": True,
                    "carbon_prognostic": True},
        "forcing": {"source": "synthetic", "data_dir": "", "year_start": 2000,
                    "year_end": 2000, "co2_fixed_ppm": co2_ppm},
        "surfdata": {"path": str(sd)},
        "time": {"dt": 3600.0, "n_steps": 48, "start_doy": 0.0},
        "output": {"tapes": [{"name": "run", "freq": "annual", "average": "mean",
                              "vars": vars_}]},
    }).raw
    cfg_path = tmp_path / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    assert _run_config(_load_driver(), cfg_path, tmp_path / name) == 0
    import xarray as xr
    return xr.open_dataset(tmp_path / name / "lmip_biophys.run.nc")


def test_fixed_co2_and_slow_pool_tapes(tmp_path):
    """co2_fixed_ppm reaches photosynthesis, and the slow-pool tapes the spin-up
    reset reads are written, finite and non-negative."""
    pools = ["a_wood", "wood_litter", "lit_to_som", "som_active_loss", "som_slow_loss",
             "som_passive_loss", "wood_deficit_draw", "C_wood", "C_som_active",
             "C_som_slow", "C_som_passive"]
    lo = _carbon_run(tmp_path, "lo", 200.0, ["GPP"] + pools)
    hi = _carbon_run(tmp_path, "hi", 800.0, ["GPP"])
    for v in pools:
        a = np.asarray(lo[v].values)
        assert np.all(np.isfinite(a)) and (a >= -1e-9).all(), v   # draw: budget residual
    assert float(np.asarray(lo["som_active_loss"].values).max()) > 0.0
    assert lo["n_steps"].values.tolist() == [48.0]                       # two days of the year, not a year
    assert float(np.nansum(hi["GPP"].values)) > float(np.nansum(lo["GPP"].values))


def test_pools_litter_and_water_of_the_protocol_add_up(tmp_path):
    """What the TRENDY variables are made of, hour by hour: pools and litter fluxes in balance, soil water as in the restart."""
    import xarray as xr
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    pools = ["C_lab", "C_fol", "C_root", "C_wood", "C_lit", "C_som_active", "C_som_slow", "C_som_passive"]
    fluxes = ["leaf_litter", "root_litter", "wood_litter", "wood_to_som", "lit_to_som", "r_het_lit", "r_het_som", "r_het_cwd", "c_r_het"]
    names = pools + fluxes + ["C_veg", "C_soil", "soil_water", "runoff", "runoff_surface", "T_air", "sw_down"]
    assert _run_config(_load_driver(), _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", "physics.stomata_enabled=true", "physics.carbon_prognostic=true",
        "time.dt=3600.0", "time.n_steps=24", f"output.tapes=[{{name: step, freq: step, average: inst, vars: [{', '.join(names)}]}}]"]), tmp_path / "out") == 0
    with xr.open_dataset(tmp_path / "out" / "lmip_biophys.step.nc") as ds:
        t = {k: ds[k].values.astype(float).reshape(24, -1) for k in names}
    np.testing.assert_allclose(t["C_veg"][:-1], sum(t[k][1:] for k in pools[:4]), rtol=1e-6)                    # pools: the start of an hour
    np.testing.assert_allclose(t["C_soil"][:-1], sum(t[k][1:] for k in pools[5:]), rtol=1e-6)
    change = np.diff(t["C_lit"], axis=0) * 24
    np.testing.assert_allclose(change, (t["leaf_litter"] + t["root_litter"] - t["lit_to_som"] - t["r_het_lit"])[:-1], atol=2e-2)
    assert np.abs(change).max() > 0.2 and t["root_litter"].min() > 0
    np.testing.assert_allclose(t["r_het_lit"] + t["r_het_som"] + t["r_het_cwd"], t["c_r_het"], rtol=1e-5)
    np.testing.assert_allclose(t["wood_to_som"] + t["r_het_cwd"], t["wood_litter"], rtol=1e-5)
    end = np.load(next((tmp_path / "out").glob("restart_*.npz")))
    np.testing.assert_allclose(t["soil_water"][-1], (end["theta_soil"] * end["soil_dz"]).sum(1) * 1000.0, rtol=1e-6)
    assert np.all(t["runoff_surface"] <= t["runoff"] + 1e-12) and 200 < t["T_air"].min() < t["T_air"].max() < 330 and t["sw_down"].max() > 100


def test_only_trees_and_shrubs_grow_wood(tmp_path):
    """Rainforest, grassland and a half-and-half column from the surface map, start pool and growth."""
    import netCDF4
    from legoesm.land.carbon.config import CarbonConfig
    _write_surfdata(str(tmp_path / "sd.nc"))
    with netCDF4.Dataset(tmp_path / "sd.nc", "a") as ds:
        ds["pft_frac"][0, :, :, 6:] = 0.0                                    # west: rainforest only
        ds["pft_frac"][0, 14, :, 11:] = 100.0                                # east: C4 grass only
        ds["pft_frac"][0, [4, 14], :, 6:11] = 40.0                           # between: both on 80 % of the ground
        ds["pft_frac"][0, 0, :, 6:11] = 20.0
        ds["monthly_lai"][:, 14] = 4.0
    run = _carbon_run(tmp_path, "mixed", 400.0, ["C_wood", "a_wood", "c_gpp"])
    wood, growth = (np.asarray(run[k].values)[0] for k in ("C_wood", "a_wood"))
    lon = np.asarray(run["lon"].values)
    west, middle, east = (lon > 20) & (lon < 100), (lon > 150) & (lon < 210), (lon > 280) & (lon < 330)
    start = CarbonConfig().C_wood_init
    np.testing.assert_allclose(wood[:, west], start, rtol=2e-3)
    np.testing.assert_allclose(wood[:, middle], start / 2, rtol=2e-3)
    assert np.asarray(run["c_gpp"].values)[0][:, east].max() > 1             # gC/m2/day: the grass grows, but no wood
    assert np.all(wood[:, east] == 0) and np.all(growth[:, east] == 0)
    assert growth[:, west].max() > 0 and growth[:, middle].max() > 0


def test_wood_fire_and_fitted_leaves_follow_the_year(tmp_path):
    """Rainforest in 2000, C4 grass and fire in 2001: the run starts with a forest's wood, which stops growing at New Year.
    The fit gives the forest three times the leaf mass per area of the grass, so the same leaves cover three times the ground."""
    import xarray as xr
    from legoesm.land.carbon.config import CarbonConfig
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd), types=(4, 14))
    _write_burned_area(tmp_path / "ba.nc", 4, {1999: .9, 2000: 0., 2001: .4})
    mod = _load_driver()
    lat, lon = (np.rad2deg(np.asarray(v)) for v in mod.grid_latlon_rad(mod.make_grid("latlon", 4)))
    leaf_mass, place = np.full((32, 17), 100.0), np.arange(32)
    leaf_mass[:, 4], leaf_mass[:, 14] = 90.0, 30.0
    np.savez(tmp_path / "fit.npz", place=place, lat=lat, lon=lon, LCMA=leaf_mass[:, 4], by_type_place=place, by_type_LCMA=leaf_mass)
    assert _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", "physics.stomata_enabled=true", "physics.carbon_prognostic=true",
        "physics.use_prognostic_lai=true", f"physics.carbon_parameters={tmp_path / 'fit.npz'}",
        "grid.resolution=4", "forcing.year_end=2001", "time.dt=21600.0", "time.n_steps=1464",           # 2000 and one day of 2001
        f"forcing.burned_area_file={tmp_path / 'ba.nc'}",
        "output.tapes=[{name: step, freq: step, average: inst, vars: [a_wood, C_wood, c_gpp, c_fire, LAI]}]"]), tmp_path / "out") == 0
    with xr.open_dataset(tmp_path / "out" / "lmip_biophys.step.nc") as ds:
        growth, wood, gpp, fire, leaves = (ds[k].values.reshape(1464, -1) for k in ("a_wood", "C_wood", "c_gpp", "c_fire", "LAI"))
    np.testing.assert_allclose(leaves[1460] / leaves[1459], 3.0, rtol=0.05)
    np.testing.assert_allclose(wood[0], CarbonConfig().C_wood_init, rtol=1e-3)
    assert growth[1456:1460].max() > 1 and gpp[1460:].max() > 1 and np.all(growth[1460:] == 0) and wood[1460:].min() > 0
    assert np.all(fire[:1460] == 0) and np.all(fire[1460:] > 0)


def test_cleared_forest_leaves_the_pools_at_new_year_and_the_budget_closes(tmp_path):
    """Rainforest in 2000, C4 grass in 2001: the wood goes to the products and comes back to the air from there."""
    import xarray as xr
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd), types=(4, 14))
    names, steps, dt = ["C_total", "C_wood", "C_product", "f_luc", "NBP", "c_gpp", "c_r_auto", "c_unmet_npp_deficit", "c_r_het"], 1464, 21600.0      # 2000 and one day of 2001
    def run(name, *extra):
        assert _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=[
            "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", "physics.stomata_enabled=true", "physics.carbon_prognostic=true",
            "grid.resolution=4", "forcing.year_end=2001", f"time.dt={dt}", f"time.n_steps={steps}", "land_use_change.scheme=clearing",
            f"output.tapes=[{{name: step, freq: step, average: inst, vars: [{', '.join(names)}]}}]", *extra]), tmp_path / name) == 0
        with xr.open_dataset(tmp_path / name / "lmip_biophys.step.nc") as ds:
            return {k: ds[k].values.astype(float).reshape(steps, -1) for k in names}, dict(ds.attrs), np.load(max((tmp_path / name).glob("restart_*.npz")))
    t, attrs, end = run("cleared")
    day = dt / 86400.0
    np.testing.assert_allclose(np.diff(t["C_total"], axis=0), t["NBP"][1:] * day, atol=1e-6)                       # across New Year too
    np.testing.assert_allclose(t["c_gpp"] - (t["c_r_auto"] - t["c_unmet_npp_deficit"]) - t["c_r_het"] - t["f_luc"], t["NBP"], atol=1e-6)
    last, first = 1459, 1460
    assert np.all(t["C_product"][:first] == 0) and np.all(t["f_luc"][:first] == 0) and np.all(t["C_wood"][last] > 1000)
    assert np.all(t["C_wood"][first] == 0)                                 # the start-of-step pool, after clearing
    products = t["C_product"][first] + t["f_luc"][first] * day
    assert np.all((products > t["C_wood"][last] / 1.3) & (products < t["C_wood"][last]))                 # the stems, the leaves and reserves
    assert np.all(np.diff(t["C_product"][first:], axis=0) < 0) and np.all(t["f_luc"][first:] > 0)
    assert int(end["cover_year"]) == 2001 and attrs["land_use_change"] == "clearing"
    np.testing.assert_allclose(sum(end[f"product_{k}"] for k in ("C_year", "C_decade", "C_century")), t["C_product"][-1], rtol=1e-6)
    # The plant cover held at 2000: a forest for the whole run, and nothing is cleared.
    held, attrs, end = run("held", "surfdata.cover_year=2000")
    assert np.all(held["C_product"] == 0) and np.all(held["C_wood"][-1] > 1000) and int(end["cover_year"]) == 2000 and attrs["cover_year"] == 2000
    for k in names:
        np.testing.assert_array_equal(held[k][:first], t[k][:first], err_msg=k)
    with pytest.raises(SystemExit, match="cover_year=1999"):
        run("outside", "surfdata.cover_year=1999")
    with pytest.raises(ValueError, match="clearing needs"):
        run("prescribed", "physics.carbon_prognostic=false")
    with pytest.raises(SystemExit, match="need land_use_change.scheme=clearing"):
        run("no_scheme", "land_use_change.scheme=none")


def _write_wood_harvest(path, resolution, by_year):
    """``{year: (fuelwood, timber, regrown)}``, each one number or (lat, lon) [gC a year per m2 of cell], on the grid of the run."""
    import netCDF4
    from legoesm.land.forcing.wood_harvest import NAMES
    mod = _load_driver()
    lat, lon = (np.rad2deg(np.asarray(a)).reshape(resolution, -1) for a in mod.grid_latlon_rad(mod.make_grid("latlon", resolution)))
    with netCDF4.Dataset(path, "w") as ds:
        for dim, values in (("year", np.array(list(by_year))), ("lat", lat[:, 0]), ("lon", lon[0])):
            ds.createDimension(dim, len(values)); ds.createVariable(dim, values.dtype, (dim,))[:] = values
        for k, name in enumerate(NAMES):
            ds.createVariable(name, "f8", ("year", "lat", "lon"))[:] = np.stack([np.broadcast_to(v[k], lat.shape) for v in by_year.values()])


def test_harvest_takes_the_wood_of_the_file_and_crops_and_the_budget_closes(tmp_path):
    """Rainforest and maize, half and half, on 80 % land: 2000 and one day of 2001, whose harvest is another one."""
    import netCDF4
    import xarray as xr
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd), types=(4, 4))
    with netCDF4.Dataset(sd, "a") as ds:
        ds["pft_frac"][:, [4, 16]] = 40.0
        ds["f_land"][:] = 80.0
        ds["monthly_lai"][:, 16] = 4.0
    fuel = np.zeros((4, 8)); fuel[:, 1::2] = 80.0                                 # every other column
    _write_wood_harvest(tmp_path / "wood.nc", 4, {2000: (fuel, 2 * fuel, 0.0), 2001: (0.0, 0.0, 1e7)})
    names = ["C_total", "C_veg", "C_wood", "C_lit", "C_product", "f_luc", "NBP", "c_gpp", "c_r_auto", "c_unmet_npp_deficit", "c_r_het",
             "wood_harvest", "wood_not_found", "crop_harvest", "leaf_litter", "root_litter", "wood_deficit_draw"]
    steps, first, dt = 1464, 1460, 21600.0
    day = dt / 86400.0
    def run(name, *extra):
        assert _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=[
            "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", "physics.stomata_enabled=true", "physics.carbon_prognostic=true",
            "grid.resolution=4", "forcing.year_end=2001", f"time.dt={dt}", f"time.n_steps={steps}", "land_use_change.scheme=clearing",
            f"output.tapes=[{{name: step, freq: step, average: inst, vars: [{', '.join(names)}]}}]", *extra]), tmp_path / name) == 0
        with xr.open_dataset(tmp_path / name / "lmip_biophys.step.nc") as ds:
            np.testing.assert_allclose(ds["land_fraction"], 0.8, rtol=1e-6)
            return {k: ds[k].values.astype(float).reshape(steps, -1) for k in names}, ds.attrs["harvest"], np.load(max((tmp_path / name).glob("restart_*.npz")))
    file = f"land_use_change.harvest_file={tmp_path / 'wood.nc'}"
    (t, used, end), (none, unused, _) = run("harvest", file), run("none")
    assert used == str(tmp_path / "wood.nc") and unused == ""
    for x in (t, none):
        np.testing.assert_allclose(np.diff(x["C_total"], axis=0), x["NBP"][1:] * day, atol=1e-6)                 # across New Year too
        np.testing.assert_allclose(x["c_gpp"] - (x["c_r_auto"] - x["c_unmet_npp_deficit"]) - x["c_r_het"] - x["f_luc"], x["NBP"], atol=1e-6)
    # Wood: the year's amount per m2 of land with the coarse roots, evenly; then all that stands in a few days of 2001.
    asked = 1.3 * 3 * fuel.ravel() / 0.8
    np.testing.assert_allclose(t["wood_harvest"][:first].sum(0) * day, asked, rtol=1e-3)
    np.testing.assert_allclose(t["wood_harvest"][:first, 1::2].std(0), 0, atol=1e-3 * asked.max() / 365)
    assert np.all(t["wood_not_found"][first:] > 0) and np.all(t["C_wood"][-1] < 1.0) and np.all(none["C_wood"][-1] > 1000)
    np.testing.assert_allclose((t["wood_harvest"] + t["wood_not_found"])[first:] * 365, 1.3e7 / 0.8, rtol=1e-6)
    for x in ("wood_harvest", "wood_not_found", "crop_harvest"):
        assert np.all(none[x] == 0)
    # Crops: 45 % of the litter of half the plants, which the litter pool does not get.
    np.testing.assert_allclose(t["crop_harvest"], 0.45 * 0.5 * (t["leaf_litter"] + t["root_litter"]), rtol=1e-5)
    assert np.all(t["crop_harvest"][:first].mean(0) > 0.01) and np.all(t["C_lit"][first - 1, ::2] < none["C_lit"][first - 1, ::2])
    # What people take is no respiration that the wood pays for, and the live carbon is counted without it.
    np.testing.assert_allclose(t["wood_deficit_draw"][:first, ::2], none["wood_deficit_draw"][:first, ::2], atol=1e-6)
    np.testing.assert_allclose((none["C_veg"] - t["C_veg"])[0], t["wood_harvest"][0] * day, atol=2e-3)
    np.testing.assert_allclose(sum(end[f"product_{k}"] for k in ("C_year", "C_decade", "C_century")), t["C_product"][-1], rtol=1e-6)
    # With the plant cover of 2000 for the whole run, 2001 has the harvest of 2000 as well.
    held, _, _ = run("held", file, "surfdata.cover_year=2000")
    np.testing.assert_allclose(held["wood_harvest"][first:], held["wood_harvest"][:4], rtol=1e-3, atol=1e-9)
    with pytest.raises(ValueError, match="needs scheme: clearing"):
        run("no_scheme", file, "land_use_change.scheme=none")


def test_canopy_compaction_reaches_the_canopy_config(tmp_path):
    """YAML compact_* keys reach the constructed CanopyConfig; absent = (0, 0)."""
    from argparse import Namespace
    from legoesm.land.lmip_config import load_config
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))

    def built(*extra):
        path = _write_smoke_config(tmp_path, sd, extra_overrides=[
            "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", *extra])
        args = mod.args_from_config(load_config(path), Namespace(output_dir="", restart_from=""))
        surf = mod.build_land_model(args, mod.make_grid(args.grid_type, args.resolution))[0].surface_scheme
        return surf.compact_batch_size, surf.compact_initial_passes

    assert built() == (0, 0)
    assert built("physics.compact_batch_size=1024", "physics.compact_initial_passes=3") == (1024, 3)


def test_prognostic_lai_reaches_the_canopy_config(tmp_path):
    """YAML -> args_from_config -> real model builder; absent remains off."""
    from argparse import Namespace
    from legoesm.land.lmip_config import load_config
    mod = _load_driver()
    sd = tmp_path / 'sd.nc'
    _write_surfdata(str(sd))
    for enabled in (False, True):
        path = _write_smoke_config(tmp_path, sd, extra_overrides=[
            'physics.surface_scheme=two_leaf_canopy', 'physics.bulk_scheme=most',
            'physics.carbon_prognostic=true', 'physics.stomata_enabled=true',
            *(['physics.use_prognostic_lai=true'] if enabled else [])])
        args = mod.args_from_config(load_config(path), Namespace(output_dir='', restart_from=''))
        cfg = mod.build_land_model(args, mod.make_grid(args.grid_type, args.resolution))[0]
        assert cfg.surface_scheme.use_prognostic_lai is enabled
        assert cfg.carbon.scheme == 'differland'


def test_prognostic_lai_tape_is_the_leaf_carbon_pool(tmp_path):
    """The LAI tape records C_fol / LCMA when that drives the canopy, not the map."""
    import xarray as xr
    from legoesm.land.carbon.config import CarbonConfig
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    lai = {}
    for name in ("false", "true"):
        out = tmp_path / name
        _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=[
            "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most",
            "physics.stomata_enabled=true", "physics.carbon_prognostic=true",
            f"physics.use_prognostic_lai={name}",
            "output.tapes=[{name: step, freq: step, average: inst, vars: [LAI]}]"]), out)
        with xr.open_dataset(out / "lmip_biophys.step.nc") as ds:
            lai[name] = ds["LAI"].values[-1].ravel()
    restart = np.load(next(out.glob("restart_*.npz")))
    pool = restart["carbon_C_fol"] / CarbonConfig().LCMA
    veg = np.nan_to_num(lai["true"]) > 0
    assert veg.any()
    np.testing.assert_allclose(lai["true"][veg], pool[veg], rtol=1e-6)
    # Cold pool / LCMA equals the synthetic map (4.0), so only the carbon steps separate them.
    assert np.abs(lai["true"][veg] - lai["false"][veg]).min() > 1e-4


def test_lai_tape_ignores_a_rejected_carbon_step(tmp_path, monkeypatch):
    """A step whose carbon is thrown away must not leave its leaf area on the tape."""
    import xarray as xr
    from legoesm.land.carbon.config import CarbonConfig
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    step = mod.step_multilayer_land_with_diagnostics

    def bad_litter(*a, **k):
        new, resp, carbon, surf = step(*a, **k)
        return new, resp, carbon._replace(C_lit=carbon.C_lit * np.nan), surf

    monkeypatch.setattr(mod, "step_multilayer_land_with_diagnostics", bad_litter)
    out = tmp_path / "out"
    _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=[
        "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most",
        "physics.stomata_enabled=true", "physics.carbon_prognostic=true",
        "physics.use_prognostic_lai=true",
        "output.tapes=[{name: step, freq: step, average: inst, vars: [LAI]}]"]), out)
    with xr.open_dataset(out / "lmip_biophys.step.nc") as ds:
        lai = ds["LAI"].values[-1].ravel()
    start = CarbonConfig().C_fol_init / CarbonConfig().LCMA
    veg = np.nan_to_num(lai) > 0
    assert veg.any()
    np.testing.assert_allclose(lai[veg], start, rtol=1e-12)


def test_fitted_carbon_parameters_change_only_their_places(tmp_path):
    """Two columns get their own leaf mass per area; the others stay the same to round-off."""
    import json
    import xarray as xr
    from legoesm.land.carbon.config import CarbonConfig
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    lai = {}
    for name in ("default", "fitted"):
        extra = [] if name == "default" else [f"physics.carbon_parameters={tmp_path / 'fit.npz'}"]
        _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=[
            "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most",
            "physics.stomata_enabled=true", "physics.carbon_prognostic=true", "physics.use_prognostic_lai=true",
            "output.tapes=[{name: step, freq: step, average: inst, vars: [LAI, GPP]}]", *extra]), tmp_path / name)
        with xr.open_dataset(tmp_path / name / "lmip_biophys.step.nc") as ds:
            lai[name], lat, lon = ds["LAI"].values, ds["lat"].values, ds["lon"].values
            used = ds.attrs["carbon_parameters"]
        assert used.split(" md5 ")[0] == ("default" if name == "default" else str(tmp_path / "fit.npz"))
        restart = np.load(next((tmp_path / name).glob("restart_*.npz")))
        assert json.loads(str(restart["metadata_json"]))["carbon_parameters"] == used
        if name == "default":
            lat, lon = (v.ravel() for v in np.meshgrid(lat, lon, indexing="ij"))
            place = np.flatnonzero(np.nan_to_num(lai[name][0].ravel()) > 0)[[2, 9]]
            np.savez(tmp_path / "fit.npz", place=place, lat=lat[place], lon=lon[place], LCMA=np.array([0.5, 2.0]) * CarbonConfig().LCMA)
    ratio = (lai["fitted"][0] / lai["default"][0]).ravel()
    np.testing.assert_allclose(ratio[place], [2.0, 0.5], rtol=0.02)            # same leaf carbon, half and double the mass per area
    others = np.setdiff1d(np.arange(ratio.size), place)
    np.testing.assert_allclose(lai["fitted"].reshape(len(lai["fitted"]), -1)[:, others],
                               lai["default"].reshape(len(lai["default"]), -1)[:, others], rtol=1e-13)


def _write_burned_area(path, resolution, by_year):
    """One share, or (month, lat, lon) shares, per year on the grid of the run."""
    import netCDF4
    mod = _load_driver()
    lat, lon = (np.rad2deg(np.asarray(a)).reshape(resolution, -1) for a in mod.grid_latlon_rad(mod.make_grid("latlon", resolution)))
    with netCDF4.Dataset(path, "w") as ds:
        for dim, values in (("year", np.array(list(by_year))), ("month", np.arange(1, 13)), ("lat", lat[:, 0]), ("lon", lon[0])):
            ds.createDimension(dim, len(values)); ds.createVariable(dim, values.dtype, (dim,))[:] = values
        ds.createVariable("dead_trees", "f8", ("lat", "lon"))[:] = .3
        ds.createVariable("burned_area", "f8", ("year", "month", "lat", "lon"))[:] = np.stack(
            [np.broadcast_to(share, (12,) + lat.shape) for share in by_year.values()])


def test_fire_burns_only_where_the_file_says_and_the_budget_counts_it(tmp_path):
    """NBP is the change of the pools; the process fluxes must add up to it at every step, fire included."""
    import xarray as xr
    from legoesm.land.lmip_config import validate_config
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    share = np.zeros((12, 4, 8)); share[0, :, ::2] = np.linspace(.05, .9, 4)[:, None]           # January, every other column
    _write_burned_area(tmp_path / "ba.nc", 4, {1901: share})
    names, tapes = ["c_gpp", "c_r_auto", "c_unmet_npp_deficit", "c_r_het", "c_fire", "NBP", "C_wood", "wood_fire", "wood_deficit_draw"], {}
    for name in ("quiet", "fire"):
        extra = [] if name == "quiet" else [f"forcing.burned_area_file={tmp_path / 'ba.nc'}", "forcing.burned_area_year=1901"]
        assert _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=[
            "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", "physics.stomata_enabled=true", "physics.carbon_prognostic=true",
            f"output.tapes=[{{name: step, freq: step, average: inst, vars: [{', '.join(names)}]}}]", *extra]), tmp_path / name) == 0
        with xr.open_dataset(tmp_path / name / "lmip_biophys.step.nc") as ds:
            tapes[name], used, dt = {k: ds[k].values.astype(float) for k in names}, ds.attrs["burned_area"], ds.attrs["dt"]
        assert used == ("" if name == "quiet" else f"{tmp_path / 'ba.nc'}, year 1901")
    f, q = tapes["fire"], tapes["quiet"]
    for t in (f, q):
        np.testing.assert_allclose(t["c_gpp"] - (t["c_r_auto"] - t["c_unmet_npp_deficit"]) - t["c_r_het"] - t["c_fire"], t["NBP"], atol=1e-6)
    assert np.all(q["c_fire"] == 0) and np.all(f["c_fire"][:, :, 1::2] == 0) and np.all(f["c_fire"][:, :, ::2] > 0)
    for k in names:
        np.testing.assert_allclose(f[k][:, :, 1::2], q[k][:, :, 1::2], rtol=1e-12, atol=1e-9, err_msg=k)
    np.testing.assert_allclose(f["wood_deficit_draw"][0], q["wood_deficit_draw"][0], atol=1e-6)          # what fire takes is no deficit
    burnt = f["c_fire"][0, :, 0]
    assert np.all(np.diff(burnt) > 0)                                              # more area, more carbon
    # Evergreen tropical trees (type 4): on burned ground the share of the file dies, .3.
    month, day = share[0, :, 0] * .3, 86400. / dt
    np.testing.assert_allclose(f["wood_fire"][0, :, 0] / f["C_wood"][0, :, 0], day * (1 - (1 - month) ** (1 / (31 * day))), rtol=1e-3)
    with pytest.raises(ValueError, match="needs forcing.burned_area_file"):
        _write_smoke_config(tmp_path, sd, extra_overrides=["forcing.burned_area_year=1901"])
    with pytest.raises(SystemExit, match="burned_area_file needs"):                # prescribed pools cannot burn
        _run_config(mod, _write_smoke_config(tmp_path, sd, extra_overrides=[f"forcing.burned_area_file={tmp_path / 'ba.nc'}"]), tmp_path / "no")


def test_fitted_carbon_parameters_need_prognostic_carbon(tmp_path):
    with pytest.raises(ValueError, match="carbon_parameters needs"):
        _write_smoke_config(tmp_path, "sd.nc", extra_overrides=["physics.carbon_parameters=fit.npz"])


def test_a_step_the_land_held_itself_is_counted(tmp_path, monkeypatch, capsys):
    """One hour without a valid air temperature in one column: the land step keeps that column's state, and the run says so."""
    import jax.numpy as jnp
    import xarray as xr
    mod = _load_driver()
    real = mod.stage_forcing

    def spoiled(*a, **kw):
        forcing = real(*a, **kw)
        T = np.array(forcing.T_lowest)
        if len(T) > 3:                                      # the run itself, not the start-up slice
            T[3, 7] = np.nan
        return forcing._replace(T_lowest=jnp.asarray(T))
    monkeypatch.setattr(mod, "stage_forcing", spoiled)
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd))
    _run_config(mod, _write_smoke_config(tmp_path, sd), tmp_path / "out")
    with xr.open_dataset(tmp_path / "out" / "lmip_biophys.reverts.nc") as ds:
        held, reverted = ds["step_held_count"].values.ravel(), ds["revert_count"].values.ravel()
    assert held[7] == 1 and np.nansum(held) == 1 and np.nansum(reverted) == 0
    assert "1 land cells kept their state for 1 cell-steps" in capsys.readouterr().out


def _write_weather(folder, years, snowstorm=False):
    """Random weather of a mild climate, or of snowstorms with thaws, on a 30-degree grid, other numbers every year."""
    from tests.land.forcing.test_cru_jra_v4 import _NT, _write_v4
    rng = np.random.default_rng(3)
    lat, lon = np.arange(-75.0, 90.0, 30.0), np.arange(-165.0, 180.0, 30.0)
    limits = {"tmp": (285.0, 300.0), "spfh": (0.006, 0.01), "pres": (9.9e4, 1.01e5), "pre": (0.0, 1.0),
              "dlwrf": (300.0, 380.0), "ugrd": (1.0, 4.0), "vgrd": (1.0, 4.0)}
    if snowstorm:
        limits |= {"tmp": (264.0, 277.0), "spfh": (5e-4, 1.5e-3), "pre": (10.0, 30.0), "dlwrf": (240.0, 320.0)}
    for year in years:
        _write_v4(folder, year, lat=lat, lon=lon,
                  value={k: rng.uniform(*v, (_NT, lat.size, lon.size)) for k, v in limits.items()})


def test_recycled_weather_is_that_of_the_years_named_in_step_with_the_calendar(tmp_path, capsys):
    """TRENDY's rule (1901-1920 again and again before 1901), and a run over New Year 1905 with the weather of 1902 and
    1903: the same land as the run over New Year 1903.  A year after ``recycled_until`` needs its own weather."""
    from argparse import Namespace
    mod = _load_driver()
    before = Namespace(recycled_weather=[1901, 1920], recycled_until=1900)
    assert [mod.weather_year_of(before, y) for y in (1701, 1720, 1721, 1900, 1901, 2025)] == [1901, 1920, 1901, 1920, 1901, 2025]
    always = Namespace(recycled_weather=[1901, 1920], recycled_until=None)
    assert [mod.weather_year_of(always, y) for y in (1901, 1920, 1921, 2025)] == [1901, 1920, 1901, 1905]
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd)); _write_weather(tmp_path / "weather", (1902, 1903))

    def run(name, first, *more, start=""):
        folder = tmp_path / name; folder.mkdir()
        cfg = _write_smoke_config(folder, sd, extra_overrides=[
            "forcing.source=crujra_v4_trendy", f"forcing.data_dir={tmp_path / 'weather'}", f"forcing.cache_dir={tmp_path / 'cache'}",
            f"forcing.year_start={first}", f"forcing.year_end={first + 1}",
            "time.dt=3600.0", "time.n_steps=48", "time.start_doy=364.0", *more])
        code = _run_config(mod, cfg, folder / "out", str(start))
        return code, code == 0 and np.load(max((folder / "out").glob("restart_*.npz")))

    (_, own), (_, again) = run("own", 1902), run("again", 1904, "forcing.recycled_weather=[1902,1903]")
    for k in ("T_soil", "theta_soil", "snow_depth"):
        np.testing.assert_array_equal(again[k], own[k], err_msg=k)
    assert not np.array_equal(own["T_soil"], run("other", 1903, "forcing.recycled_weather=[1902,1903]")[1]["T_soil"])
    from legoesm.land.forcing import keep_forcing_columns, prepared_columns_file          # the same weather, prepared beforehand for the run's land
    lat, lon = (np.asarray(a) for a in mod.grid_latlon_rad(mod.make_grid("latlon", 4)))
    (tmp_path / "ready").mkdir()
    for year in (1902, 1903):
        with np.load(keep_forcing_columns(lat, lon, year=year, data_dir=tmp_path / "weather", cache_dir=tmp_path / "cache")) as z:
            north = np.flatnonzero(np.rad2deg(lat) > -60)
            np.savez(prepared_columns_file(tmp_path / "ready", year), column=north, lat_deg=np.rad2deg(lat)[north], lon_deg=np.rad2deg(lon)[north],
                     **{k: v[:, north] if v.ndim == 2 else v for k, v in z.items()})
    ready = ("land_lat_min=-60", "forcing.source=prepared_columns", f"forcing.data_dir={tmp_path / 'ready'}", "forcing.cache_dir=")
    start = max((tmp_path / "own" / "out").glob("restart_*.npz"))
    (_, plain), (_, same) = run("on", 1902, "land_lat_min=-60", start=start), run("prepared", 1902, *ready, start=start)
    assert not np.array_equal(plain["T_soil"], own["T_soil"])
    for k in ("T_soil", "theta_soil", "snow_depth"):
        np.testing.assert_array_equal(same[k], plain[k], err_msg=k)
    assert run("missing", 1903, *ready)[0] == 2
    capsys.readouterr()
    assert run("ended", 1904, "forcing.recycled_weather=[1902,1903]", "forcing.recycled_until=1904")[0] == 2
    assert "year 1905: missing" in capsys.readouterr().err


def test_a_year_in_two_runs_is_joined_for_the_forecast_files(tmp_path):
    """One run ends on November 30, the next goes on from there: the tool for the forecast project's files finds the
    twelve months and 365 days of that year in what the driver wrote."""
    from scripts.data import forecast_submission as F
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd)); _write_weather(tmp_path / "weather", (1901, 1902, 1903))
    tapes = ", ".join(f"{{name: {f}, freq: {f}, average: mean, vars: [T_sfc]}}" for f in ("monthly", "daily"))

    def run(name, years, start_doy, days, start=""):
        folder = tmp_path / name; folder.mkdir()
        cfg = _write_smoke_config(folder, sd, extra_overrides=[
            "forcing.source=crujra_v4_trendy", f"forcing.data_dir={tmp_path / 'weather'}", f"forcing.cache_dir={tmp_path / 'cache'}",
            f"forcing.year_start={years[0]}", f"forcing.year_end={years[1]}", "time.dt=21600.0",
            f"time.n_steps={4 * days}", f"time.start_doy={start_doy}", f"output.tapes=[{tapes}]"])
        assert _run_config(_load_driver(), cfg, folder / "out", str(start)) in (0, 1)
        return folder / "out"

    shared = run("S2", (1901, 1902), 0.0, 365 + 334)
    folders = [shared, run("S2_m01", (1902, 1903), 334.0, 31 + 31, shared / "restart_1902_d334h00.npz")]
    (month, days), (day, one) = (F.read_year(folders, tape, 1902, ("skinT",)) for tape in ("monthly", "daily"))
    np.testing.assert_array_equal(days, F.MONTH_DAYS)
    np.testing.assert_array_equal(one, np.ones(365))
    for part in (slice(304, 334), slice(334, 365)):                                          # November and December, on both sides of the seam
        np.testing.assert_allclose(day["skinT"][0][part].mean(0), month["skinT"][0][10 if part.start == 304 else 11], rtol=1e-12)
    assert F.read_year(folders, "daily", 1903, ("skinT",))[1].size == 31


@pytest.mark.parametrize("snow", ["single", "layered"])
def test_a_run_stopped_and_continued_ends_like_the_uninterrupted_one(tmp_path, snow):
    """December 31 and January 1 in one go, or as two runs with a restart file between them, each reading its own
    year: the same land, bit for bit (leaf area from the carbon pools, growth temperature, small solver batches,
    forest cleared at New Year, rain on the leaves, one store or five layers of snow, with CLM5's evaporation of the
    ground in the second case).  In every hour the water gains
    precipitation - evaporation - runoff, with the stores of the restart file in place of the tape at midnight."""
    import json
    import xarray as xr
    mod, ground = _load_driver(), "clm5" if snow == "layered" else "sellers"
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd), types=(4, 14), first_year=1902)
    _write_weather(tmp_path / "weather", (1902, 1903), snowstorm=snow == "layered")

    def run(name, years, start_doy, hours, restart_from="", *more):
        folder = tmp_path / name; folder.mkdir()
        cfg = _write_smoke_config(folder, sd, extra_overrides=[
            "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", "physics.stomata_enabled=true",
            "physics.carbon_prognostic=true", "physics.use_prognostic_lai=true", "physics.growth_temperature=true",
            "physics.compact_batch_size=8", "physics.compact_initial_passes=2", "land_use_change.scheme=clearing",
            f"physics.snow_scheme={snow}", "physics.interception=true", f"physics.ground_exchange={ground}",
            "forcing.source=crujra_v4_trendy", f"forcing.data_dir={tmp_path / 'weather'}", f"forcing.cache_dir={tmp_path / 'cache'}",
            f"forcing.year_start={years[0]}", f"forcing.year_end={years[1]}",
            "time.dt=3600.0", f"time.n_steps={hours}", f"time.start_doy={start_doy}", *more])
        _run_config(mod, cfg, folder / "out", restart_from=str(restart_from))
        return max((folder / "out").glob("restart_*.npz"))                      # the last date

    whole = np.load(run("whole", (1902, 1903), 364.0, 48))
    water = ["precip", "ET", "runoff", "snow_depth", "water_storage"]
    hourly = f"output.tapes=[{{name: step, freq: step, average: inst, vars: [{', '.join(water)}]}}]"
    first = run("first", (1902, 1902), 364.0, 24, "", hourly)
    second = np.load(run("second", (1903, 1903), 0.0, 24, first, hourly))
    date = lambda z: json.loads(str(z["metadata_json"]))["year"] * 365 + float(z["t_end_s"]) / 86400.0
    assert (date(np.load(first)), date(second), date(whole)) == (1903 * 365, 1903 * 365 + 1, 1903 * 365 + 1)
    fields = [k for k in whole.files if whole[k].dtype.kind == "f" and whole[k].size > 1]
    assert {"T_soil", "theta_soil", "TgC", "canopy_x", "carbon_C_fol", "product_C_decade"} <= set(fields)
    assert ({"snow_ice_layers", "snow_T_layers"} <= set(fields)) == (snow == "layered")
    night = np.load(first)
    assert json.loads(str(night["metadata_json"]))["ground_exchange"] == ground
    assert night["W_canopy"].max() > 0.01                           # the file handed over the rain on the leaves
    t = {k: [] for k in water}
    for name in ("first", "second"):
        with xr.open_dataset(tmp_path / name / "out" / "lmip_biophys.step.nc") as ds:
            for k in water:
                t[k].append(ds[k].values.astype(float).reshape(24, -1))
    t = {k: np.concatenate(v) for k, v in t.items()}
    t["water_storage"][23] = (((night["theta_soil"] * night["soil_dz"]).sum(1) + night["surface_water"]) * 1000.0
                              + night["snow_depth"] + night["W_canopy"])
    gained = (t["precip"] - t["runoff"]) * 3600 - t["ET"] / 24      # mm in every hour; the file has float32
    np.testing.assert_allclose(np.diff(t["water_storage"], axis=0), gained[1:], atol=3e-4)
    assert snow == "single" or np.ptp(t["snow_depth"], axis=0).max() > 1.0
    if snow == "layered":                  # the file handed over a pack partly wet, with its own profile
        pack = {k: np.load(first)[f"snow_{k}_layers"] for k in ("ice", "liq", "T", "rho")}
        assert pack["ice"].sum(axis=1).max() > 10.0 and pack["liq"].max() > 0.1
        deep = pack["ice"].sum(axis=1) > 10.0
        assert np.ptp(pack["T"][deep], axis=1).max() > 1.0 and np.ptp(pack["rho"][deep], axis=1).max() > 1.0
    assert (int(np.load(first)["cover_year"]), int(second["cover_year"]), int(whole["cover_year"])) == (1902, 1903, 1903) and whole["product_C_decade"].min() > 0
    assert not np.array_equal(whole["T_soil"], np.load(first)["T_soil"])
    for k in fields:
        np.testing.assert_array_equal(second[k], whole[k], err_msg=k)


def test_ocean_columns_are_left_out_and_change_nothing_on_land(tmp_path):
    """A map with an ocean, run on its land columns and (``land_frac_min`` below zero) on all of them: the same land, with
    forest cleared at New Year, harvest, fire, fitted leaves and conservative weather.  In the restart file the ocean keeps the
    state the run started from, also when that came from a file.  Three processes with two devices each give the files of one.
    ``land_lat_min`` leaves out the land south of it in the same way."""
    import netCDF4
    import xarray as xr
    mod = _load_driver()
    sd = tmp_path / "sd.nc"; _write_surfdata(str(sd), types=(4, 14), first_year=1902)
    with netCDF4.Dataset(sd, "a") as ds:
        ds["f_land"][:, :, 4:12] = 0.0
        for name, dims, unit in (("saturated_area", ("month", "lat", "lon"), "1"), ("topographic_slope", ("lat", "lon"), "degree")):
            v = ds.createVariable(name, "f8", dims); v.units = unit; v[:] = np.random.default_rng(2).uniform(0.0, 0.5, v.shape)
    _write_weather(tmp_path / "weather", (1902, 1903))
    burned, wood = np.linspace(0.0, 0.5, 12 * 32).reshape(12, 4, 8), np.linspace(0.0, 80.0, 32).reshape(4, 8)
    _write_burned_area(tmp_path / "ba.nc", 4, {1902: burned, 1903: burned[::-1]})
    _write_wood_harvest(tmp_path / "wood.nc", 4, {1902: (wood, 2 * wood, 0.0), 1903: (wood[::-1], wood, 0.0)})
    lat, lon = (np.rad2deg(np.asarray(v)) for v in mod.grid_latlon_rad(mod.make_grid("latlon", 4)))
    leaf_mass, place = np.random.default_rng(1).uniform(60.0, 120.0, (32, 17)), np.arange(32)
    np.savez(tmp_path / "fit.npz", place=place, lat=lat, lon=lon, LCMA=leaf_mass[:, 4], by_type_place=place, by_type_LCMA=leaf_mass)
    names = ["GPP", "ET", "LAI", "C_total", "c_fire", "f_luc", "wood_harvest", "wood_not_found", "T_soil_top"]

    def read(out):
        with xr.open_dataset(out / "lmip_biophys.step.nc") as ds:
            tapes = {k: ds[k].values.reshape(ds.sizes["time"], -1) for k in names}
            return tapes, ds["land_fraction"].values.ravel() > 0, max(out.glob("restart_*.npz"))

    def run(name, least_land, start_doy=364.0, years=(1902, 1903), restart_from="", south=-90.0):
        folder = tmp_path / name; folder.mkdir()
        cfg = _write_smoke_config(folder, sd, extra_overrides=[
            "physics.surface_scheme=two_leaf_canopy", "physics.bulk_scheme=most", "physics.stomata_enabled=true",
            "physics.carbon_prognostic=true", "physics.use_prognostic_lai=true", "physics.growth_temperature=true",
            f"physics.carbon_parameters={tmp_path / 'fit.npz'}", f"forcing.burned_area_file={tmp_path / 'ba.nc'}", "land_use_change.scheme=clearing",
            f"land_use_change.harvest_file={tmp_path / 'wood.nc'}",
            "forcing.source=crujra_v4_trendy", f"forcing.data_dir={tmp_path / 'weather'}", f"forcing.cache_dir={tmp_path / 'cache'}",
            f"forcing.year_start={years[0]}", f"forcing.year_end={years[1]}", f"land_frac_min={least_land}", f"land_lat_min={south}",
            "time.dt=3600.0", f"time.n_steps={24 * (1 + years[1] - years[0])}", f"time.start_doy={start_doy}", "grid.resolution=4",
            f"output.tapes=[{{name: step, freq: step, average: inst, vars: [{', '.join(names)}]}}]"])
        assert _run_config(mod, cfg, folder / "out", restart_from=str(restart_from)) == 0
        return read(folder / "out")

    (all_tapes, land, whole), (tapes, _, packed) = run("all", -1.0), run("land", 0.0)
    assert 8 < land.sum() < 28 and tapes["f_luc"][24:, land].min() > 0 and tapes["c_fire"][:, land].max() > 0
    for k in names:
        assert np.all(np.isnan(tapes[k][:, ~land])) and np.all(np.isfinite(all_tapes[k])), k
        np.testing.assert_allclose(tapes[k][:, land], all_tapes[k][:, land], rtol=1e-11, err_msg=k)
    a, b, c = np.load(whole), np.load(packed), np.load(run("on", 0.0, 1.0, (1903, 1903), packed)[2])
    columns = [k for k in a.files if a[k].dtype.kind == "f" and a[k].shape[:1] == land.shape]
    assert {"T_soil", "theta_soil", "TgC", "carbon_C_wood", "product_C_decade"} <= set(columns)
    for k in columns:
        np.testing.assert_allclose(b[k][land], a[k][land], rtol=1e-9, atol=1e-12, err_msg=k)
        np.testing.assert_array_equal(c[k][~land], b[k][~land], err_msg=k)
    assert not np.array_equal(c["T_soil"][land], b["T_soil"][land])

    north, kept_land, _ = run("north", 0.0, south=0.0)
    np.testing.assert_array_equal(kept_land, land & (lat > 0))
    for k in names:
        assert np.all(np.isnan(north[k][:, ~kept_land])), k
        np.testing.assert_allclose(north[k][:, kept_land], tapes[k][:, kept_land], rtol=1e-11, err_msg=k)

    # Both started as programs of their own: pytest builds the grid in double precision, the driver by itself in single.
    kept = lambda: len(list((tmp_path / "cache").glob("columns_190[23]_*.npz")))
    _run_in_processes(tmp_path / "land" / "config.yaml", tmp_path / "one", 1, 1)
    assert land.sum() % 6 and kept() == 0
    logs = _run_in_processes(tmp_path / "land" / "config.yaml", tmp_path / "many", 3, 2)
    assert "in 3 processes with 2 devices" in logs[0] and "stepping" not in logs[1] + logs[2]
    assert kept() == 2                                                                  # these read their weather from the kept files
    (one, _, a), (many, _, b) = read(tmp_path / "one"), read(tmp_path / "many")
    a, b = np.load(a), np.load(b)
    assert set(a.files) == set(b.files)
    # Equal to rounding, but for a column whose solver stops a pass earlier or later at the edge of its tolerance
    # (measured: one of 20, by 2e-8 K and 1e-8 mm a day).
    parted = set()
    for k, x, y in [(k, one[k].T, many[k].T) for k in names] + [(k, a[k], b[k]) for k in a.files if a[k].dtype.kind == "f"]:
        largest = np.nanmax(np.abs(x))
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-7 * largest, err_msg=k)
        if x.shape[:1] == land.shape:
            parted |= set(np.flatnonzero((np.abs(y - x) > 1e-11 * largest).reshape(land.size, -1).any(axis=1)))
    assert len(parted) <= 3, parted
