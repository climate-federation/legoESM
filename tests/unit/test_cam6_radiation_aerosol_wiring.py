"""CAM prescribed aerosol as the radiation solver's aerosol: switches, CLI, and the file -> solver-input glue."""
import hashlib
import inspect
import os
from pathlib import Path

import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as clim
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import cam6_bulk_aerosol_optics as bao

INP = Path(os.environ.get("LEGOESM_CESM_INPUTDATA", "/work/bb1596/b309178/diffESM/legoesm_ap/data/cesm_inputdata"))
PROPS = INP / "atm/cam/physprops"
P = "cam6_radiation_aerosol_"


def test_switches_default_off_and_refuse_half_set_configurations():
    from legoesm.driver.config import ExperimentConfig
    d = ExperimentConfig._field_defaults
    assert d[P + "bulk_file"] is None and d[P + "strat_file"] is None and d[P + "delta_scale"] is True
    from legoesm.driver.config import GridConfig
    on = dict(grid=GridConfig(grid_type="mpas"), radiation="rrtmg", **{P + "bulk_file": "/b.nc", P + "physprops_dir": "/p", P + "delta_scale": False})
    ExperimentConfig(**on).validate_strict()
    for bad, msg in (
            ({P + "physprops_dir": None}, "needs cam6_radiation_aerosol_physprops_dir"),
            ({P + "delta_scale": None}, "delta_scale set"),
            ({"radiation": "gray"}, "needs radiation rrtmg/rrtmgp"),
            ({P + "strat_file": "/s.nc"}, "strat_cyclic and cam6_radiation_aerosol_strat_use_chemtrop"),
            ({P + "strat_cut_width_pa": -1.0}, "finite float >= 0"),
            ({P + "bulk_file": None}, "silently inert")):
        with pytest.raises(ValueError, match=msg):
            ExperimentConfig(**{**on, **bad}).validate_strict()
    for inert in ({P + "rh_cap_width": 0.0}, {P + "strat_use_chemtrop": True}):
        with pytest.raises(ValueError, match="silently inert"):
            ExperimentConfig(**inert).validate_strict()
    own = dict(grid=GridConfig(grid_type="mpas"), radiation="rrtmgp", **{P + "optics_file": "/o.npz"})
    ExperimentConfig(**own).validate_strict()
    ExperimentConfig(**own, **{P + "delta_scale": False}).validate_strict()
    for bad, msg in (({P + "bulk_file": "/b.nc", P + "physprops_dir": "/p"}, "set one or the other"),
                     ({P + "physprops_dir": "/p"}, "silently inert"), ({P + "rh_cap_width": 0.0}, "silently inert"),
                     ({P + "delta_scale": None}, "delta_scale set"), ({"radiation": "gray"}, "needs radiation")):
        with pytest.raises(ValueError, match=msg):
            ExperimentConfig(**{**own, **bad}).validate_strict()


def test_prescribed_optics_reach_the_solver_per_band(tmp_path):
    """Hand-made file: every band its own values.  Layer optics = value per Pa x layer thickness, delta-scaled once,
    shortwave bands in the solver's order (RRTMG's last band first), linear in time."""
    from legoesm.atmosphere.physics.microphysics.cam6_cirrus_aerosol import cirrus_aerosol_forcing
    ncol, nlevf = 3, 4
    b = np.arange(1, 15)
    per = {**{f"AERT{i:02d}": 1.0e-6 * i for i in b}, **{f"AERW{i:02d}": 0.9e-6 * i for i in b},
           **{f"AERG{i:02d}": 0.6e-6 * i for i in b}, **{f"AERF{i:02d}": 0.4e-6 * i for i in b},
           **{f"AERL{i:02d}": 0.1e-6 * i for i in range(1, 17)}}
    assert set(per) == set(bao.OPTICS_FIELDS)
    month = (1.0 + np.arange(12.0))[:, None, None] * np.ones((12, nlevf, ncol))
    np.savez(tmp_path / "o.npz", PS=np.full((12, ncol), 1.0e5), hyam=np.zeros(nlevf), hybm=np.linspace(0.1, 0.9, nlevf),
             P0=np.array(1.0e5), date=np.array(clim.CAM_CLIM_DATES), **{k: (v * month).astype(np.float32) for k, v in per.items()})
    setup = bao.load_prescribed_optics(tmp_path / "o.npz", True)
    t = 0.75 * setup.file.record_times[3] + 0.25 * setup.file.record_times[4]
    _, aer = cirrus_aerosol_forcing(tmp_path / "o.npz", setup.file, t, fields=bao.OPTICS_FIELDS, suffix="")
    ph = jnp.asarray(np.array([1.0e4, 3.0e4, 7.0e4, 1.0e5]) * np.ones((ncol, 1)))
    pf = 0.5 * (ph[:, 1:] + ph[:, :-1])
    T, q = jnp.full_like(pf, 280.0), jnp.full_like(pf, 5.0e-3)
    (tau, w, g), lw = bao.cam6_radiation_aerosol_inputs(setup, {"cam6_aerosol_optics": aer}, T, pf, ph, q, None)
    x = 4.25 * np.diff(np.asarray(ph), axis=1)[..., None] * 1.0e-6 * np.roll(b, 1)              # extinction, unscaled
    f = 0.4 / 0.9
    np.testing.assert_allclose(tau, x * (1.0 - 0.9 * f), rtol=1e-6)
    np.testing.assert_allclose(w, 0.9 * (1.0 - f) / (1.0 - 0.9 * f), rtol=1e-6)
    np.testing.assert_allclose(g, (0.6 / 0.9 - f) / (1.0 - f), rtol=1e-6)
    np.testing.assert_allclose(lw, 4.25 * np.diff(np.asarray(ph), axis=1)[..., None] * 0.1e-6 * np.arange(1, 17), rtol=1e-6)
    (raw, *_), _ = bao.cam6_radiation_aerosol_inputs(setup._replace(delta_scale=False), {"cam6_aerosol_optics": aer}, T, pf, ph, q, None)
    np.testing.assert_allclose(raw, x, rtol=1e-6)
    z = dict(np.load(tmp_path / "o.npz"))
    np.savez(tmp_path / "bad.npz", **{k: v for k, v in z.items() if k != "AERF07"})
    with pytest.raises(ValueError, match="AERF07"):
        bao.load_prescribed_optics(tmp_path / "bad.npz", True)


def test_cli_round_trip():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    parser = build_arg_parser()
    c = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--radiation", "rrtmg",
        "--cam6-radiation-aerosol-bulk-file", "/b.nc", "--cam6-radiation-aerosol-strat-file", "/s.nc",
        "--no-cam6-radiation-aerosol-strat-cyclic", "--cam6-radiation-aerosol-strat-use-chemtrop",
        "--cam6-radiation-aerosol-strat-cut-width-pa", "0", "--cam6-radiation-aerosol-physprops-dir", "/p",
        "--cam6-radiation-aerosol-delta-scale", "--cam6-radiation-aerosol-rh-cap-width", "0.02",
        "--cam6-radiation-aerosol-optics-file", "/o.npz"]), parser))
    got = {k[len(P):]: getattr(c, k) for k in c._fields if k.startswith(P)}
    assert got == dict(bulk_file="/b.nc", strat_file="/s.nc", strat_cyclic=False, strat_use_chemtrop=True,
                       strat_cut_width_pa=0.0, physprops_dir="/p", delta_scale=True, rh_cap_width=0.02,
                       optics_file="/o.npz")
    c = build_config_from_args(_postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser))
    assert all(getattr(c, k) == c._field_defaults[k] for k in c._fields if k.startswith(P))


def test_driver_and_radiation_step_carry_the_aerosol():
    from legoesm.atmosphere.physics import combined
    from legoesm.atmosphere.physics.radiation import integration
    from legoesm.driver.model_driver import ModelDriver
    run_column = inspect.getsource(ModelDriver._run_column)
    for s in ("open_cam6_radiation_aerosol(", "cam6_radiation_aerosol=_cam6_rad_aer",
              '_forcing["cam6_bulk_aerosol"] = bulk_aerosol_forcing(',
              '_forcing["cam6_strat_aerosol"] = strat_aerosol_forcing(', "or _cam6_rad_aer is not None"):
        assert s in run_column, s
    assert "cam6_radiation_aerosol_inputs(" in inspect.getsource(integration._make_hydrostatic_radiation)
    assert "cam6_radiation_aerosol=cam6_radiation_aerosol" in inspect.getsource(combined._make_hydrostatic_combined)
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    with pytest.raises(ValueError, match="wired for scheme 'rrtmgp'"):
        integration.make_radiation_physics(RadiationConfig(scheme="gray"), "mpas", cam6_radiation_aerosol=object())


def _bulk_file(tmp_path, monkeypatch, value):
    """A bulk file whose fields are constant in time and space: species k holds value[k]."""
    path = tmp_path / clim.BULK_FILE
    with netCDF4.Dataset(path, "w") as d:
        for n, s in (("time", 12), ("lev", 2), ("lat", 3), ("lon", 4)):
            d.createDimension(n, s)
        d.createVariable("lat", "f8", ("lat",))[:] = [-90.0, 0.0, 90.0]
        d.createVariable("lon", "f8", ("lon",))[:] = [0.0, 90.0, 180.0, 270.0]
        d.createVariable("hyam", "f8", ("lev",))[:] = [0.1, 0.0]
        d.createVariable("hybm", "f8", ("lev",))[:] = [0.0, 0.9]
        d.createVariable("P0", "f8", ())[...] = 1.0e5
        d.createVariable("date", "i4", ("time",))[:] = [20000015 + 100 * m for m in range(1, 13)]
        d.createVariable("datesec", "i4", ("time",))[:] = 0
        d.createVariable("PS", "f8", ("time", "lat", "lon"))[:] = 1.0e5
        for name, v in clim.BULK_SPECIFIER:
            d.createVariable(v, "f8", ("time", "lev", "lat", "lon"))[:] = value.get(name, 0.0)
    monkeypatch.setitem(clim.BULK_SHA256, clim.BULK_FILE, hashlib.sha256(path.read_bytes()).hexdigest())
    return path


@pytest.mark.skipif(not PROPS.is_dir(), reason="CESM inputdata physprops not available")
@pytest.mark.parametrize("delta", [False, True])
@pytest.mark.usefixtures("float64")
def test_glue_known_answer_for_one_dry_species(tmp_path, monkeypatch, delta):
    """dust1 alone (no humidity growth): depth = mixing ratio x dry mass x table extinction, per band, rotated to
    the solver order; water vapour only enters through the dry mass."""
    q0 = 2.0e-9
    path = _bulk_file(tmp_path, monkeypatch, {"dust1": q0})
    lat, lon = np.deg2rad([10.0, -40.0]), np.deg2rad([20.0, 200.0])
    setup = bao.open_cam6_radiation_aerosol(PROPS, lat, lon, bulk_path=path, strat_path=None, strat_cyclic=None,
                                            strat_config=None, delta_scale=delta)
    assert setup.names == tuple(n for n, _ in bao.BULK_PROPERTY_FILES)
    _, aer = clim.bulk_aerosol_forcing(setup.bulk_file, 100.0)
    p_half = jnp.asarray(np.tile([2.0e4, 5.0e4, 8.0e4, 1.0e5], (2, 1)))
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    T, q = jnp.full((2, 3), 280.0), jnp.asarray(np.tile([1e-4, 2e-3, 8e-3], (2, 1)))
    (tau, ssa, g), lw = bao.cam6_radiation_aerosol_inputs(setup, {"cam6_bulk_aerosol": aer}, T, p_full, p_half, q,
                                                          jnp.asarray(lat))
    sp = setup.species[setup.names.index("dust1")]
    m = q0 * (np.asarray(p_half[:, 1:] - p_half[:, :-1]) * (1.0 - np.asarray(q)) / constants.g)[..., None]
    ext, w0, g0 = (np.roll(np.asarray(a), 1) for a in (sp.sw_ext, sp.sw_ssa, sp.sw_asm))  # RRTMG -> solver band order
    f = g0 * g0 if delta else 0.0
    np.testing.assert_allclose(tau, m * ext * (1.0 - w0 * f), rtol=1e-12)
    np.testing.assert_allclose(ssa, np.broadcast_to(w0 * (1.0 - f) / (1.0 - w0 * f), tau.shape), rtol=1e-12)
    np.testing.assert_allclose(g, np.broadcast_to((g0 - f) / (1.0 - f), tau.shape), rtol=1e-12)
    np.testing.assert_allclose(lw, m * np.asarray(sp.lw_abs), rtol=1e-12)
    assert tau.shape == (2, 3, 14) and lw.shape == (2, 3, 16)


def test_setup_refuses_nothing_selected_and_strat_without_its_config():
    with pytest.raises(ValueError, match="needs the bulk file"):
        bao.open_cam6_radiation_aerosol("/p", [0.0], [0.0], bulk_path=None, strat_path=None, strat_cyclic=None,
                                        strat_config=None, delta_scale=False)
    with pytest.raises(ValueError, match="needs its Cam6StratAerosolConfig"):
        bao.open_cam6_radiation_aerosol("/p", [0.0], [0.0], bulk_path=None, strat_path="/s.nc", strat_cyclic=False,
                                        strat_config=None, delta_scale=False)


def test_longwave_per_band_depth_equal_bands_is_the_single_value_answer_and_bands_matter():
    """The solver takes the longwave aerosol absorption per solver band; equal bands reproduce the
    band-independent solve, and a depth in one band alone gives a different, smaller change."""
    from tests.unit.test_volcanic_sw_optics import _columns, _solver
    (solver, _cfg), kw = _solver(), _columns()
    lw = jnp.full(kw["T"].shape, 0.02)
    n = solver.optics_lib.gas_optics_lw.bnd_lims_wn.shape[0]
    ref = solver.solve_columns(**kw, aerosol_absorption_optical_depth_lw=lw)
    none = solver.solve_columns(**kw)
    band = solver.solve_columns(**kw, aerosol_absorption_optical_depth_lw=jnp.broadcast_to(lw[..., None], lw.shape + (n,)))
    one = solver.solve_columns(**kw, aerosol_absorption_optical_depth_lw=lw[..., None] * (jnp.arange(n) == n // 2))
    d = lambda a, b: float(jnp.max(jnp.abs(a.lw_flux_down - b.lw_flux_down)))  # noqa: E731
    assert d(ref, none) > 0.1
    assert d(band, ref) < 1e-3 * d(ref, none)
    assert 0.0 < d(one, none) < d(ref, none)
    grey_field = solver.solve_columns(**kw, aerosol_absorption_optical_depth_lw=lw,
                                      lw_optical_field_only=True)[0]
    band_field = solver.solve_columns(**kw,
        aerosol_absorption_optical_depth_lw=jnp.broadcast_to(lw[..., None], lw.shape + (n,)),
        lw_optical_field_only=True)[0]
    np.testing.assert_array_equal(grey_field, band_field)
    empty_field = solver.solve_columns(**kw, lw_optical_field_only=True)[0]
    # Add before comparing: subtracting a 0.02 increment from gas depths up
    # to 1e5 loses the small increment to fp64 cancellation.
    np.testing.assert_array_equal(band_field, empty_field + jnp.broadcast_to(lw, band_field.shape))
    with pytest.raises(ValueError, match="bands, the solver"):
        solver.solve_columns(**kw, aerosol_absorption_optical_depth_lw=jnp.zeros(lw.shape + (n + 1,)))


def test_radiation_step_hands_the_solver_scattering_moments():
    from legoesm.atmosphere.physics.radiation import integration
    src = inspect.getsource(integration._make_hydrostatic_radiation)
    assert "_aer_volc_ext = jnp.stack(" in src and "[_cra_t, _cra_t * _cra_w, _cra_t * _cra_w * _cra_g], axis=2)" in src


def test_prescaled_bulk_solver_override_avoids_double_scaling():
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    from tests.unit.test_aerosol_delta_scaling import _columns
    kw = _columns()
    tau = jnp.full(kw['T'].shape + (14,), 0.02)
    t, w, g = bao.aerosol_layer_optics(tau, tau * 0.93, tau * 0.93 * 0.7, tau * 0.93 * 0.7**2)
    kw['aerosol_optical_depth'] = None
    kw['aerosol_volcanic_moments_sw'] = jnp.stack([t, t*w, t*w*g], axis=2)
    on = RRTMGP.from_legoesm_config(RRTMGPConfig(aerosol_delta_scaling=True))
    off = RRTMGP.from_legoesm_config(RRTMGPConfig(aerosol_delta_scaling=False))
    ref = off.solve_columns(**kw)
    got = on.solve_columns(**kw, aerosol_delta_scaling=False)
    np.testing.assert_array_equal(got.sw_flux_up, ref.sw_flux_up)
    assert float(jnp.max(jnp.abs(on.solve_columns(**kw).sw_flux_up - ref.sw_flux_up))) > 0.1


@pytest.mark.usefixtures("float64")
def test_bulk_moments_conserve_absorption_before_solver():
    """Independent absorption/transport budgets; not flux-divergence identities."""
    tau = jnp.asarray([0.03, 0.2, 0.7])
    w = jnp.asarray([0.3, 0.8, 0.99])
    g = jnp.asarray([0.2, 0.6, 0.85])
    td, wd, gd = bao.aerosol_layer_optics(tau, tau*w, tau*w*g, tau*w*g*g)
    absorption = td * (1-wd) - (tau-tau*w)
    transport = td * (1-wd*gd) - (tau-tau*w*g)
    assert np.max(np.abs(absorption)) < 1e-15
    assert np.max(np.abs(transport)) < 1e-15
    assert np.all(np.asarray(td) < np.asarray(tau))
    print('bulk absorption residual:', np.asarray(absorption), 'transport residual:', np.asarray(transport))


@pytest.mark.usefixtures("float64")
def test_column_factory_replaces_external_aerosol_and_bypasses_second_scaling(monkeypatch):
    from types import SimpleNamespace
    from legoesm.atmosphere.physics.radiation import integration
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    from tests.unit.test_physics_combined import _make_state
    state, grid, sigma = _make_state(n=2, nlev=4)
    calls = []
    def inputs(setup, forcing, T, *rest):
        tau = jnp.full(T.shape + (14,), 0.03)
        return (tau, jnp.full_like(tau, 0.9), jnp.full_like(tau, 0.4)), jnp.full(T.shape + (16,), 0.01)
    def backend(**kw):
        calls.append(kw)
        flux = jnp.ones((kw['T'].shape[0], kw['T'].shape[1]+1))
        return SimpleNamespace(heating_rate=jnp.zeros_like(kw['T']), sw_flux_down=flux,
            sw_flux_up=flux, lw_flux_down=flux, lw_flux_up=flux, toa_insolation=flux[:, 0],
            sw_flux_up_toa_clr=flux[:, 0], lw_flux_up_toa_clr=flux[:, 0],
            sw_absorbed_above_top=None, lw_absorbed_above_top=None,
            sw_flux_down_sfc_bands=None)
    monkeypatch.setattr(bao, 'cam6_radiation_aerosol_inputs', inputs)
    monkeypatch.setattr(integration, '_call_radiation_backend', backend)
    fn = integration.make_radiation_physics(RadiationConfig(scheme='rrtmgp', clear_sky_diag=True),
        'hydrostatic', cam6_radiation_aerosol=object())
    fn(state, grid, sigma, forcing={'aerosol_od': jnp.full((24, 4), 0.5)})
    assert calls
    for kw in calls:
        assert kw['aerosol_od'] is None
        assert kw['aerosol_delta_scaling'] is False
        np.testing.assert_allclose(kw['aerosol_sw_volc'][..., 0, :], 0.03, rtol=1e-12)
        np.testing.assert_allclose(kw['aerosol_lw_od'], 0.01, rtol=1e-12)


def test_model_driver_opens_selected_bulk_optics(monkeypatch, tmp_path):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
    from legoesm.driver.model_driver import ModelDriver
    class Seen(Exception):
        pass
    seen = []
    def opened(*args, **kwargs):
        seen.append((args, kwargs))
        raise Seen
    monkeypatch.setattr(bao, 'open_cam6_radiation_aerosol', opened)
    cfg = ExperimentConfig(grid=GridConfig(grid_type='mpas', resolution=3, nlev=20),
        dycore=DycoreConfig(discretization='mpas', dt=300.0),
        output=OutputConfig(output_dir='', diag_days=0), dataset='analytical',
        days=1, radiation='rrtmgp', convection='none', turbulence='none', precision='fp64',
        cam6_radiation_aerosol_bulk_file='/selected.nc',
        cam6_radiation_aerosol_physprops_dir='/selected_props',
        cam6_radiation_aerosol_delta_scale=True)
    drv = ModelDriver(cfg, output_dir=str(tmp_path))
    drv.setup()
    with pytest.raises(Seen):
        drv._run_column()
    assert len(seen) == 1
    args, kw = seen[0]
    assert args[0] == '/selected_props'
    assert kw['bulk_path'] == '/selected.nc' and kw['strat_path'] is None
    assert kw['delta_scale'] is True
    assert kw['optics_config'].rh_cap_width == cfg.cam6_radiation_aerosol_rh_cap_width


def test_backend_forwards_prescaled_aerosol_override():
    from types import SimpleNamespace
    from legoesm.atmosphere.physics.radiation import integration
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
    from tests.unit.test_aerosol_delta_scaling import _columns
    class Seen(Exception):
        pass
    seen = []
    def solve(**kw):
        seen.append(kw)
        raise Seen
    kw = _columns()
    mu = kw.pop('cos_zenith')
    aerosol = kw.pop('aerosol_optical_depth')
    cfg = RadiationConfig(scheme='rrtmgp', rrtmgp=RRTMGPConfig(aerosol_delta_scaling=True))
    with pytest.raises(Seen):
        integration._call_radiation_backend(cfg, **kw, lat=jnp.zeros((2,)),
            insolation=mu*cfg.rrtmgp.S_0, cos_sza=mu, aerosol_od=aerosol,
            aerosol_delta_scaling=False, rrtmgp_solver=SimpleNamespace(solve_columns=solve))
    assert len(seen) == 1 and seen[0]['aerosol_delta_scaling'] is False
