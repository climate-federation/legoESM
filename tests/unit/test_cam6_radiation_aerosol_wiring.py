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
    assert d[P + "bulk_file"] is None and d[P + "strat_file"] is None and d[P + "delta_scale"] is None
    from legoesm.driver.config import GridConfig
    mpas = GridConfig(grid_type="mpas", resolution=3, nlev=5)
    on = dict(radiation="rrtmg", grid=mpas, **{P + "bulk_file": "/b.nc", P + "physprops_dir": "/p", P + "delta_scale": False})
    ExperimentConfig(**on).validate_strict()
    for bad, msg in (
            ({P + "physprops_dir": None}, "needs cam6_radiation_aerosol_physprops_dir"),
            ({P + "delta_scale": None}, "delta_scale set"),
            ({"radiation": "gray"}, "needs radiation rrtmg/rrtmgp"),
            ({"grid": GridConfig()}, "read only on the MPAS column lane"),
            ({P + "strat_file": "/s.nc"}, "strat_cyclic and cam6_radiation_aerosol_strat_use_chemtrop"),
            ({P + "strat_cut_width_pa": -1.0}, "finite float >= 0"),
            ({P + "bulk_file": None}, "silently inert")):
        with pytest.raises(ValueError, match=msg):
            ExperimentConfig(**{**on, **bad}).validate_strict()
    for inert in ({P + "rh_cap_width": 0.0}, {P + "strat_use_chemtrop": True}):
        with pytest.raises(ValueError, match="silently inert"):
            ExperimentConfig(**inert).validate_strict()


def test_cli_round_trip():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    parser = build_arg_parser()
    c = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--radiation", "rrtmg",
        "--cam6-radiation-aerosol-bulk-file", "/b.nc", "--cam6-radiation-aerosol-strat-file", "/s.nc",
        "--no-cam6-radiation-aerosol-strat-cyclic", "--cam6-radiation-aerosol-strat-use-chemtrop",
        "--cam6-radiation-aerosol-strat-cut-width-pa", "0", "--cam6-radiation-aerosol-physprops-dir", "/p",
        "--cam6-radiation-aerosol-delta-scale", "--cam6-radiation-aerosol-rh-cap-width", "0.02"]), parser))
    got = {k[len(P):]: getattr(c, k) for k in c._fields if k.startswith(P)}
    assert got == dict(bulk_file="/b.nc", strat_file="/s.nc", strat_cyclic=False, strat_use_chemtrop=True,
                       strat_cut_width_pa=0.0, physprops_dir="/p", delta_scale=True, rh_cap_width=0.02)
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
    with pytest.raises(ValueError, match="bands, the solver"):
        solver.solve_columns(**kw, aerosol_absorption_optical_depth_lw=jnp.zeros(lw.shape + (n + 1,)))


def test_radiation_step_hands_the_solver_scattering_moments():
    from legoesm.atmosphere.physics.radiation import integration
    src = inspect.getsource(integration._make_hydrostatic_radiation)
    assert "_aer_volc_ext = jnp.stack(" in src and "[_cra_t, _cra_t * _cra_w, _cra_t * _cra_w * _cra_g], axis=2)" in src
