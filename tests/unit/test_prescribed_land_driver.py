"""Prescribed land on the MPAS run loop (ModelDriver._run_column): what the
atmosphere is handed each step, against the file, and that ocean cells and the
feature-off run are untouched."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

jax.config.update("jax_enable_x64", True)

from legoesm.driver.config import (  # noqa: E402
    DycoreConfig, ExperimentConfig, GridConfig,
)
from legoesm.driver.model_driver import ModelDriver  # noqa: E402
from legoesm.core.time_utils import (  # noqa: E402
    NOLEAP_DAYS_PER_MONTH, NOLEAP_MONTH_STARTS,
)
from legoesm.thermo import latent_heat_vaporization, prescribed_land_frozen_fraction  # noqa: E402

_MID = np.asarray(NOLEAP_MONTH_STARTS[:12]) + 0.5 * np.asarray(NOLEAP_DAYS_PER_MONTH)
# far from any ocean anchor, so a fallback to the ocean value is visible
_TS, _SH, _LH, _ALB = 330.0, -25.0, 60.0, 0.55


def _write_file(tmp_path):
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    shape = (_MID.size, lat.size, lon.size)
    up = {"units": "W m-2", "positive": "up"}
    ds = xr.Dataset(
        {"land_fraction": (("lat", "lon"), np.full((lat.size, lon.size), 0.4), {"units": "1"}),
         "ts": (("time", "lat", "lon"), np.full(shape, _TS), {"units": "K"}),
         "hfss": (("time", "lat", "lon"), np.full(shape, _SH), up),
         "hfls": (("time", "lat", "lon"), np.full(shape, _LH), up),
         "albedo": (("time", "lat", "lon"), np.full(shape, _ALB), {"units": "1"})},
        coords={"time": _MID, "lat": lat, "lon": lon})
    p = tmp_path / "presc.nc"
    ds.to_netcdf(p)
    return str(p)


def _run(tmp_path, monkeypatch, name, **kw):
    """3 steps of the MPAS loop; returns (driver, [forcing dict per step])."""
    elevation = kw.pop("_elevation_m", 0.)
    sst_sic = kw.pop("_sst_sic", None)
    def _half_land(self):
        n = self.grid.nCells
        from legoesm import constants
        self._phis_data = jnp.full(n, elevation * constants.g)
        f = np.zeros(n)
        f[: n // 3] = 1.0
        f[n // 3: n // 2] = 0.5
        self._f_land = jnp.asarray(f)

    monkeypatch.setattr(ModelDriver, "_create_topography", _half_land)
    if kw.get("land_prescribed_channels", "off") != "off":
        kw.setdefault("land_prescribed_z0_m", 0.1)
        kw.setdefault("land_beta", 0.6)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=5),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        dataset="analytical", radiation=kw.pop("radiation", "gray"), turbulence="louis",
        topography="synthetic.nc", days=1800.0 / 86400.0,
        use_multilayer_land=False, **kw)
    # Observe the actual Louis kernel call, not the driver's diagnostic copy.
    from functools import wraps
    from legoesm.atmosphere.physics.turbulence import integration
    kernel = integration.louis_turbulence
    received = []
    @wraps(kernel)
    def spy_kernel(*args, surface_flux=None, **kwargs):
        output = kernel(*args, surface_flux=surface_flux, **kwargs)
        if surface_flux is not None:
            evap = args[12].surface.prescribed_evap_kg_m2_s
            from legoesm import constants
            dw = jnp.sum(output.dq_v_dt * jnp.diff(args[5], axis=-1), axis=-1) / constants.g
            def record(sh, lh, ev, water):
                received.append(tuple(np.asarray(x) for x in (sh,lh,ev,water)))
            jax.debug.callback(record, surface_flux[2], surface_flux[3], evap, dw)
        return output
    monkeypatch.setattr(integration, "louis_turbulence", spy_kernel)
    driver = ModelDriver(cfg, output_dir=tmp_path / name)
    driver.setup()
    if sst_sic is not None:
        driver.get_sst_sic = lambda day: sst_sic
    seen = []
    net_received, ice_skin = [], []
    radiation_received = []
    step0 = driver.model.step

    def _spy(state, dt, *a, forcing=None, **k):
        seen.append({key: np.asarray(v) for key, v in (forcing or {}).items()
                     if hasattr(v, "shape")})
        skin = getattr(driver, "_ice_T_skin", None)
        ice_skin.append(cfg.T_ice if skin is None else np.asarray(skin).reshape(-1))
        result = step0(state, dt, *a, forcing=forcing, **k)
        sd = driver.model._sfc_diag
        radiation_received.append(tuple(np.asarray(sd[i].data) for i in (8,9)))
        net_received.append(tuple(np.asarray(sd[i].data) for i in (0, 1)))
        return result

    monkeypatch.setattr(driver.model, "step", _spy)
    assert driver.run() == "COMPLETED"
    jax.effects_barrier()
    driver._test_kernel_received = received
    driver._test_radiation_received = radiation_received
    driver._test_net_received, driver._test_ice_skin = net_received, ice_skin
    monkeypatch.undo()
    return driver, seen


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("presc")
    try:
        on = _run(tmp, mp, "on", land_prescribed_channels="ts_fluxes",
                  land_prescribed_flux_file=_write_file(tmp),
                  land_prescribed_ice_sheet_bulk_sensible=False)
        off = _run(tmp, mp, "off")
    finally:
        mp.undo()
    return on, off


def test_atmosphere_receives_the_file_over_land_only(runs):
    (drv, seen_on), (_, seen_off) = runs
    assert len(seen_on) == len(seen_off) == 3
    f = np.asarray(drv._f_land).reshape(-1)
    land, ocean = f == 1.0, f == 0.0
    # the run loop is fp32: 1e-6 relative
    L = float(latent_heat_vaporization(jnp.asarray(_TS)))
    for on, off in zip(seen_on, seen_off):
        # skin temperature: the file's over the land fraction, ocean untouched
        np.testing.assert_allclose(on["T_sfc"][land], _TS, rtol=1e-6)
        np.testing.assert_array_equal(on["T_sfc"][ocean], off["T_sfc"][ocean])
        mixed = f == 0.5
        np.testing.assert_allclose(
            on["T_sfc"][mixed], (0.5 * off["T_sfc"][mixed] ** 4 + 0.5 * _TS ** 4) ** 0.25,
            rtol=1e-6)
        # fluxes: the file's values, positive up, unscaled; water = hfls/L_v
        np.testing.assert_allclose(on["shflx_land"], drv._land_presc.hfss[0], rtol=1e-6)
        np.testing.assert_allclose(on["lhflx_land"], drv._land_presc.hfls[0], rtol=1e-6)
        np.testing.assert_allclose(on["evap_land"] * L, on["lhflx_land"], rtol=1e-6)
        np.testing.assert_allclose(on["evap_land_frozen"], on["evap_land"] * float(
            prescribed_land_frozen_fraction(jnp.asarray(_TS))), rtol=1e-6, atol=1e-12)
        assert "shflx_land_bulk_weight" not in on
        for k in ("shflx_land", "lhflx_land", "evap_land", "evap_land_frozen"):
            assert k not in off, k
        assert "sfc_albedo" in on and "sfc_albedo" in off
        np.testing.assert_allclose(on["sfc_albedo"][land], _ALB, rtol=1e-6)
        np.testing.assert_array_equal(on["sfc_albedo"][ocean],
                                      off["sfc_albedo"][ocean])


def test_published_skin_is_the_file_value(runs):
    (drv, _), _ = runs
    got = np.asarray(drv._land_T_skin_last)
    np.testing.assert_allclose(got, _TS, rtol=0, atol=1e-9)


def test_off_run_has_no_prescribed_state(runs):
    _, (drv_off, _) = runs
    assert drv_off._land_presc is None
    assert getattr(drv_off, "_land_T_skin_last", None) is None


def test_explicit_ice_sheet_option_marks_only_ice_sheets(
        tmp_path, monkeypatch):
    """Auto under 'ts_fluxes': the run hands the turbulence the glacier mask
    of the surface data (static, every step) with the snow roughness; the
    marked cells are Antarctica, Greenland and (at most) other polar ice caps."""
    from tests._land_surfdata import require_surfdata
    drv, seen = _run(tmp_path, monkeypatch, "sheet",
                     land_prescribed_channels="ts_fluxes",
                     land_prescribed_flux_file=_write_file(tmp_path),
                     land_prescribed_ice_sheet_bulk_sensible=True,
                     surfdata_path=require_surfdata())
    lat = np.rad2deg(np.asarray(drv.grid.latCell))
    lon = np.rad2deg(np.asarray(drv.grid.lonCell)) % 360.0
    w0 = seen[0]["shflx_land_bulk_weight"]
    assert set(np.unique(w0)) <= {0.0, 1.0}
    marked = w0 == 1.0
    assert (marked & (lat < -60.0)).sum() > 0                 # Antarctica
    greenland = (lat > 58.0) & (lon > 285.0) & (lon < 350.0)
    assert (marked & greenland).sum() > 0
    polar = (lat < -60.0) | (lat > 58.0)
    assert not (marked & ~polar).any(), lat[marked & ~polar]
    for f in seen:
        np.testing.assert_array_equal(f["shflx_land_bulk_weight"], w0)
        np.testing.assert_allclose(f["shflx_land_bulk_z0"], 0.0024)


def test_refresh_follows_each_steps_own_day_across_midnight(tmp_path, monkeypatch):
    """A run crossing 1 January 24:00 hands step k the file's value at
    floor(day_k) -- the same rule a restart's seed uses -- with the
    December->January wrap of a time-varying file."""
    from legoesm.forcing.prescribed_land import prescribed_land_at_day
    path = _write_file(tmp_path)
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds["ts"] = ds["ts"] + 10.0 * np.arange(12)[:, None, None]   # Jan 330 ... Dec 440
    p2 = str(tmp_path / "presc_t.nc")
    ds.to_netcdf(p2)
    dt_day = 600.0 / 86400.0
    drv, seen = _run(tmp_path, monkeypatch, "midnight",
                     land_prescribed_channels="ts",
                     land_prescribed_flux_file=p2,
                     start_day=1.0 - dt_day, rad_update_steps=3)
    f = np.asarray(drv._f_land).reshape(-1)
    land = f == 1.0
    want = [float(prescribed_land_at_day(drv._land_presc, d)[0][0]) for d in (0.0, 1.0, 1.0)]
    assert want[0] != want[1]
    for k, fk in enumerate(seen):
        np.testing.assert_allclose(fk["T_sfc"][land], want[k], rtol=1e-6, err_msg=str(k))   # fp32 lane
    # Only the first step solves radiation. Its land emission must remain
    # the external exchange throughout the two held steps after midnight.
    from legoesm import constants
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    sw,lw = drv._test_radiation_received[0]
    eps = RadiationConfig(scheme="gray").gray.sfc_emissivity
    expected = f*(sw*(1-_ALB) + eps*(lw-constants.sigma_sb*seen[0]["T_sfc_land"]**4))
    np.testing.assert_allclose(np.asarray(drv._prescribed_land_budget)[4]/1800.,
                               expected, rtol=1e-6, atol=1e-10)


def test_restart_at_midnight_sees_the_unbroken_runs_channels(tmp_path, monkeypatch):
    """Restart identity of the prescribed channels: a run started at day 1.0
    (the seed a restart uses: floor of its first step's day) hands its first
    step the same skin temperature as the unbroken run's step at day 1.0.
    The campaign rule (refresh AFTER the step, from that step's day) gave the
    unbroken run day-0 values there and the restart day-1 values."""
    path = _write_file(tmp_path)
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds["ts"] = ds["ts"] + 10.0 * np.arange(12)[:, None, None]
    p2 = str(tmp_path / "presc_r.nc")
    ds.to_netcdf(p2)
    dt_day = 600.0 / 86400.0
    kw = dict(land_prescribed_channels="ts", land_prescribed_flux_file=p2)
    drv, unbroken = _run(tmp_path, monkeypatch, "unbroken",
                         start_day=1.0 - dt_day, **kw)
    _, restart = _run(tmp_path, monkeypatch, "restart", start_day=1.0, **kw)
    land = np.asarray(drv._f_land).reshape(-1) == 1.0
    np.testing.assert_array_equal(restart[0]["T_sfc"][land],
                                  unbroken[1]["T_sfc"][land])
    assert not np.array_equal(unbroken[0]["T_sfc"][land],
                              unbroken[1]["T_sfc"][land])


def test_roughness_switch_controls_reader_and_step_handoff(tmp_path, monkeypatch):
    path = _write_file(tmp_path)
    ds = xr.load_dataset(path, decode_times=False)
    ds["z0m"] = (ds["ts"].dims, np.full(ds["ts"].shape, 0.12), {"units": "m"})
    path = str(tmp_path / "roughness.nc")
    ds.to_netcdf(path)
    kw = dict(land_prescribed_channels="ts_fluxes", land_prescribed_flux_file=path,
              land_prescribed_ice_sheet_bulk_sensible=False)
    off, seen_off = _run(tmp_path, monkeypatch, "roughness_off", **kw)
    on, seen_on = _run(tmp_path, monkeypatch, "roughness_on",
                        land_prescribed_z0m_from_file=True, **kw)
    assert off._land_presc.z0m is None
    assert on._land_presc.z0m is not None
    for step in seen_off:
        assert "z0m_land_presc" not in step
    for step in seen_on:
        np.testing.assert_allclose(step["z0m_land_presc"], 0.12, rtol=1e-6)


def test_actual_turbulence_receives_remapped_file_and_external_budget(runs):
    (drv, seen), _ = runs
    from legoesm.core.state import MPAS_SFC_DIAG_BASE_KEYS, MPAS_SFC_DIAG_EXTRA_KEYS
    keys = MPAS_SFC_DIAG_BASE_KEYS + MPAS_SFC_DIAG_EXTRA_KEYS
    f = np.asarray(drv._f_land)
    assert len(drv._test_kernel_received) == len(seen) == 3
    for kernel, sent in zip(drv._test_kernel_received, seen):
        land = f == 1
        for got, name in zip(kernel[:3], ("shflx_land", "lhflx_land", "evap_land")):
            np.testing.assert_allclose(got[land], sent[name][land], rtol=1e-6)
    for key, forcing_key in (("shflx_land", "shflx_land"),
                             ("lhflx_land", "lhflx_land"), ("evap_land", "evap_land")):
        got = np.asarray(drv.model._sfc_diag[keys.index(key)].data)
        np.testing.assert_allclose(got[f > 0], seen[-1][forcing_key][f > 0], rtol=1e-6)
    b = np.asarray(drv._prescribed_land_budget)
    np.testing.assert_allclose(b[0], 1800.0 * f * seen[0]["evap_land"], rtol=1e-6)
    np.testing.assert_allclose(b[5] + b[0] - b[1], 0, atol=1e-6)
    np.testing.assert_allclose(b[6] + b[2] + b[3] - b[4], 0, atol=0.1)
    files = list(drv.output_dir.glob("external_prescribed_land_budget*.npz"))
    assert files
    with np.load(files[0]) as saved:
        assert saved["start_step"] == 0
        assert saved["n_steps"] == 3
        assert saved["run_status"] == "COMPLETED"


def test_elevated_coast_uses_unlapsed_nonland_anchor(tmp_path, monkeypatch):
    drv, seen = _run(tmp_path, monkeypatch, "coast", land_prescribed_channels="ts_fluxes",
                     land_prescribed_flux_file=_write_file(tmp_path),
                     land_lapse_K_per_km=6.5, _elevation_m=2000.)
    f = np.asarray(drv._f_land)
    coastal = (f > 0) & (f < 1)
    for forcing in seen:
        sea = forcing["T_sfc_nonland"]
        expected = ((1-f)*sea**4 + f*_TS**4)**.25
        np.testing.assert_allclose(forcing["T_sfc"][coastal], expected[coastal], rtol=1e-6)


def test_driver_fp64_water_budget_from_received_kernel(tmp_path, monkeypatch):
    path = _write_file(tmp_path)
    with xr.open_dataset(path, decode_times=False) as ds:
        data = ds.drop_vars("albedo").load()
    data["ts"].values[:] = 240.0
    data.to_netcdf(path)
    from legoesm.core.precision import get_policy, set_policy
    policy = get_policy()
    try:
        drv, sent = _run(tmp_path, monkeypatch, "fp64_budget", precision="fp64",
            land_prescribed_channels="ts_fluxes", land_prescribed_flux_file=path)
    finally:
        set_policy(policy)
    from legoesm.thermo import prescribed_land_latent_heat
    L = float(prescribed_land_latent_heat(jnp.asarray(240.0)))
    assert len(drv._test_kernel_received) == 3
    land = np.asarray(drv._f_land) == 1
    water_residual = 0.0
    for kernel, forcing in zip(drv._test_kernel_received, sent):
        np.testing.assert_allclose(kernel[2][land] * L, forcing["lhflx_land"][land], rtol=1e-12)
        np.testing.assert_allclose(kernel[3], kernel[2], rtol=1e-9, atol=1e-15)
        water_residual = max(water_residual, float(np.max(np.abs(kernel[3]-kernel[2]))))
    from legoesm import constants
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    albedo = np.asarray(drv.physics.albedo_land).reshape(-1)
    f = np.asarray(drv._f_land)
    eps = RadiationConfig(scheme="gray").gray.sfc_emissivity
    radiation_integral = sum(600. * f * (sw*(1-albedo)
        + eps*(lw-constants.sigma_sb*forcing["T_sfc_land"]**4))
        for (sw,lw),forcing in zip(drv._test_radiation_received,sent))
    b = np.asarray(drv._prescribed_land_budget)
    np.testing.assert_allclose(b[4]/1800.,radiation_integral/1800.,atol=1e-10,rtol=1e-12)
    coast = (f > 0) & (f < 1)
    sw = drv._test_radiation_received[-1][0]
    assert np.max(np.abs(sw[coast]*(albedo[coast]-sent[-1]["sfc_albedo"][coast]))) > 0
    np.testing.assert_allclose(b[5]+b[0]-b[1],0,atol=1e-12)
    # Accumulated J/m2 -> interval-mean W/m2; retain the fp64 flux bar.
    energy_rate_residual = (b[6]+b[2]+b[3]-b[4]) / (3*600.)
    np.testing.assert_allclose(energy_rate_residual,0,atol=1e-12)
    print("DRIVER_FP64_WATER_RESIDUAL_KG_M2_S", water_residual)
    print("DRIVER_FP64_ENERGY_RESIDUAL_W_M2", float(np.max(np.abs(energy_rate_residual))))



def test_radiation_gets_the_area_sum_of_land_ice_and_water_emission(tmp_path, monkeypatch):
    """Per-column radiation with prescribed land: the surface emission is the
    area sum over land, sea ice and open water, each at its own emissivity and
    temperature, and the external reservoir is charged the land's part."""
    from legoesm import constants
    from legoesm.core.precision import get_policy, set_policy
    e_w, e_i, e_l = 0.98, 0.90, 0.80
    n = 642
    sst = jnp.linspace(272.0, 303.0, n)
    sic = jnp.resize(jnp.array([0.0, 1.0, 0.0, 0.6]), n)
    policy = get_policy()
    try:
        drv, sent = _run(tmp_path, monkeypatch, "rad", radiation="rrtmgp",
                         precision="fp64", _sst_sic=(sst, sic),
                         land_prescribed_channels="ts_fluxes",
                         land_prescribed_flux_file=_write_file(tmp_path),
                         sfc_emissivity=e_w, emissivity_ice=e_i, emissivity_land=e_l)
    finally:
        set_policy(policy)
    f, sst, sic = np.asarray(drv._f_land), np.asarray(sst), np.asarray(sic)
    assert f.size == n and len(sent) == 3
    sb = constants.sigma_sb
    eps = f * e_l + (1 - f) * (sic * e_i + (1 - sic) * e_w)
    ledger = land_net = 0.0
    for forcing, (sw, lw), (sw_net, lw_net), t_ice in zip(
            sent, drv._test_radiation_received, drv._test_net_received,
            drv._test_ice_skin):
        land = f * e_l * sb * _TS ** 4
        want = land + sb * (1 - f) * (
            sic * e_i * t_ice ** 4 + (1 - sic) * e_w * sst ** 4)
        np.testing.assert_allclose(forcing["sfc_emissivity"], eps, rtol=1e-12)
        np.testing.assert_allclose(
            eps * sb * forcing["T_sfc_rad"] ** 4, want, rtol=1e-12)
        # what the solver actually emitted: absorbed downwelling minus net
        emitted = eps * lw - lw_net
        gap = emitted / want - 1.0
        print("SOLVER_EMISSION_RELATIVE_GAP", np.abs(gap).max())
        assert np.abs(gap).max() < 1e-3
        # the solver runs in float32
        absorbed = 1 - np.asarray(forcing["sfc_albedo"])
        np.testing.assert_allclose(sw_net, absorbed * sw, rtol=2e-6, atol=1e-4)
        sw_land = np.where(f == 1, sw_net, np.asarray(sw, float) * (1 - _ALB))
        ledger = ledger + 600.0 * (f * (sw_land + e_l * lw)
                                   - emitted * land / want)
        land_net = land_net + 600.0 * (sw_net + lw_net)
    booked = np.asarray(drv._prescribed_land_budget)[4]
    np.testing.assert_allclose(booked, ledger, rtol=1e-12, atol=1e-7)
    # an all-land cell: the reservoir gets exactly the solver's net radiation
    closure = np.abs(booked - land_net)[f == 1].max() / 1800.0
    print("LAND_RADIATION_CLOSURE_W_M2", closure)
    assert closure < 1e-10


def test_ecrad_ifs_is_refused_with_prescribed_land():
    from legoesm.driver.config import prescribed_land_errors
    cfg = ExperimentConfig(land_prescribed_channels="ts_fluxes", radiation="ecrad_ifs")
    assert any("ecrad_ifs" in e for e in prescribed_land_errors(cfg))
    assert not any("ecrad_ifs" in e for e in prescribed_land_errors(
        cfg._replace(radiation="rrtmgp")))
