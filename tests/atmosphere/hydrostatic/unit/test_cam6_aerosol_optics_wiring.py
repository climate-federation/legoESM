"""Wiring of the CAM6 modal aerosol optics: per-band LW solver input, radiation
backend, ExperimentConfig / run_amip switch.  Optics numerics are tested
against the CAM oracle in test_cam6_aerosol_optics.py."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

_DATA = Path("/work/bb1596/b309178/diffESM/legoesm_ap/data/cam6_optics")
needs_data = pytest.mark.skipif(not _DATA.is_dir(), reason="CAM6 aerosol data folder not present")


def _columns(ncol=2, nlev=10):
    T = jnp.broadcast_to(jnp.linspace(210.0, 290.0, nlev)[None, :], (ncol, nlev))
    p_half = jnp.broadcast_to(jnp.geomspace(5.0e2, 1.0e5, nlev + 1)[None, :], (ncol, nlev + 1))
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    return dict(T=T, p_full=p_full, p_half=p_half, sfc_temperature=jnp.full((ncol,), 295.0),
                q_v=jnp.full((ncol, nlev), 2.0e-3), cos_zenith=jnp.array([0.6, 0.3])[:ncol])


def _solver():
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    return RRTMGP.from_legoesm_config(RRTMGPConfig())


def test_lw_bands_equal_to_grey_reproduce_grey_lw():
    """Every LW band carrying the grey LW absorption == the grey LW input."""
    s = _solver()
    kw = _columns()
    tau = jnp.zeros((2, 10)).at[:, 6:9].set(0.05)
    a = s.solve_columns(**kw, aerosol_absorption_optical_depth_lw=tau)
    b = s.solve_columns(**kw, aerosol_absorption_optical_depth_lw_bands=jnp.repeat(tau[..., None], 16, -1))
    for f in ("lw_flux_up", "lw_flux_down", "lw_heating_rate"):
        np.testing.assert_allclose(getattr(a, f), getattr(b, f), rtol=1e-12, atol=1e-12)


def test_lw_bands_none_is_byte_identical_and_band_is_selective():
    """None == absent (bit for bit); OD in one band lowers OLR, by a band-dependent amount
    (non-vacuity of the per-g-point band pick)."""
    s = _solver()
    kw = _columns()
    base = s.solve_columns(**kw)
    none = s.solve_columns(**kw, aerosol_absorption_optical_depth_lw_bands=None)
    np.testing.assert_array_equal(np.asarray(base.lw_flux_up), np.asarray(none.lw_flux_up))
    olr0 = np.asarray(base.lw_flux_up)[:, 0]

    def olr_with(band):
        tb = jnp.zeros((2, 10, 16)).at[:, 6:9, band].set(0.3)
        return np.asarray(s.solve_columns(**kw, aerosol_absorption_optical_depth_lw_bands=tb).lw_flux_up)[:, 0]
    window, co2 = olr0 - olr_with(6), olr0 - olr_with(2)     # 980-1080 vs 500-630 cm-1
    assert np.all(window > 0.0) and np.all(co2 > 0.0) and np.all(np.abs(window - co2) > 1.0)


def test_lw_bands_wrong_count_raises():
    with pytest.raises(ValueError, match="bands"):
        _solver().solve_columns(**_columns(), aerosol_absorption_optical_depth_lw_bands=jnp.zeros((2, 10, 14)))


def _cam6_forcing(ncol, scale=1.0):
    """Synthetic held-record forcing entry: uniform PPE-like profiles on 32 levels."""
    from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import (
        PPE_NUMBER_FIELDS, PPE_SPECIES_FIELDS)
    num = dict(zip(PPE_NUMBER_FIELDS, (4e8, 1e9, 2e5, 6e8)))
    rec = {v: jnp.full((2, 32, ncol), num[v] * scale) for v in PPE_NUMBER_FIELDS}
    rec.update({v: jnp.full((2, 32, ncol), 5e-10 * scale) for v in PPE_SPECIES_FIELDS})
    return {"rec": rec, "PS": jnp.full((2, ncol), 1.0e5), "fact1": jnp.asarray(0.5)}


def _backend(cfg, cam6=None, aod=None, target=None, solver=None):
    from legoesm.atmosphere.physics.radiation.integration import _call_radiation_backend
    kw = _columns()
    return _call_radiation_backend(
        radiation_config=cfg, T=kw["T"], p_full=kw["p_full"], p_half=kw["p_half"],
        sfc_temperature=kw["sfc_temperature"], lat=jnp.zeros(2), q_v=kw["q_v"],
        insolation=jnp.array([800.0, 400.0]), cos_sza=kw["cos_zenith"], rrtmgp_solver=solver,
        aerosol_od=aod, cam6_aerosol_forcing=cam6, cam6_aod_vis_target=target)


@needs_data
def test_backend_feeds_the_optics_to_the_solver():
    """The backend's CAM6 path == solve_columns with the optics passed by hand; and it
    changes the shortwave (non-vacuity)."""
    from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import aerosol_at_model_levels
    from legoesm.atmosphere.physics.radiation import cam6_aerosol_optics as cao
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
    s = _solver()
    acfg = cao.Cam6AerosolOpticsConfig(data_dir=str(_DATA))
    cfg = RadiationConfig(scheme="rrtmgp", rrtmgp=RRTMGPConfig(), cloud_scheme="none", cam6_aerosol=acfg)
    f = _cam6_forcing(2)
    got = _backend(cfg, cam6=f, solver=s)
    kw = _columns()
    tab = cao.load_cam6_aerosol_optics_tables(str(_DATA))
    num, mmr = aerosol_at_model_levels(f, tab, kw["p_full"])
    o = cao.cam6_aerosol_optics(tab, acfg, num, mmr, kw["T"], kw["p_full"], kw["p_half"], kw["q_v"],
                                jnp.zeros((2, 10)))
    want = s.solve_columns(**kw, aerosol_volcanic_moments_sw=o.moments_sw,
                           aerosol_absorption_optical_depth_lw_bands=o.abs_lw)
    np.testing.assert_allclose(np.asarray(got.sw_flux_up), np.asarray(want.sw_flux_up), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(got.lw_flux_up), np.asarray(want.lw_flux_up), rtol=1e-12)
    off = _backend(cfg._replace(cam6_aerosol=None), solver=s)
    assert float(jnp.min(got.sw_flux_up[:, 0] - off.sw_flux_up[:, 0])) > 0.0
    assert float(jnp.max(jnp.abs(got.lw_flux_up[:, 0] - off.lw_flux_up[:, 0]))) > 0.0


@needs_data
def test_backend_refusals():
    from legoesm.atmosphere.physics.radiation import cam6_aerosol_optics as cao
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
    acfg = cao.Cam6AerosolOpticsConfig(data_dir=str(_DATA))
    cfg = RadiationConfig(scheme="rrtmgp", rrtmgp=RRTMGPConfig(), cloud_scheme="none", cam6_aerosol=acfg)
    with pytest.raises(ValueError, match="no CAM6 aerosol"):
        _backend(cfg)
    with pytest.raises(ValueError, match="double counting"):
        _backend(cfg, cam6=_cam6_forcing(2), aod=jnp.zeros((2, 10)))
    with pytest.raises(ValueError, match="rrtmgp solver only"):
        _backend(cfg._replace(scheme="gray"), cam6=_cam6_forcing(2))
    with pytest.raises(ValueError, match="rescale_to_macv2sp_vis"):
        _backend(cfg._replace(cam6_aerosol=acfg._replace(rescale_to_macv2sp_vis=True)), cam6=_cam6_forcing(2))


def test_experiment_config_cli_round_trip_and_validation():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.model_driver import _cam6_aerosol_optics_config
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    d = ExperimentConfig._field_defaults
    assert d["tropospheric_aerosol_optics"] == "macv2sp_grey" and d["cam6_aerosol_rescale_macv2sp"] is False
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--microphysics", "morrison", "--morrison-prognostic-droplet-number",
            "--cam6-aerosol-dir", "/x"]
    c = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--tropospheric-aerosol-optics", "cam6_modal", "--cam6-aerosol-rescale-macv2sp"]), parser))
    assert c.tropospheric_aerosol_optics == "cam6_modal" and c.cam6_aerosol_rescale_macv2sp is True
    rc = _cam6_aerosol_optics_config(c)
    assert rc.data_dir == "/x" and rc.rescale_to_macv2sp_vis is True and rc.rh_sharpness == 200.0
    c0 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    assert c0.tropospheric_aerosol_optics == "macv2sp_grey" and _cam6_aerosol_optics_config(c0) is None
    from legoesm.driver.config import GridConfig
    ok = dict(radiation="rrtmgp", grid=GridConfig(grid_type="mpas"), microphysics="morrison",
              morrison_prognostic_droplet_number=True, cam6_aerosol_dir="/x",
              tropospheric_aerosol_optics="cam6_modal")

    def errs(**kw):
        try:
            ExperimentConfig(**{**ok, **kw}).validate_strict()
        except ValueError as e:
            return str(e)
        return ""
    assert "tropospheric_aerosol_optics" not in errs()
    # "rrtmg" (the production decks' alias of the RRTMGP builder) is accepted too.
    assert "tropospheric_aerosol_optics" not in errs(radiation="rrtmg")
    assert "choose 'macv2sp_grey' or 'cam6_modal'" in errs(tropospheric_aerosol_optics="cam6")
    assert "needs morrison_prognostic_droplet_number" in errs(morrison_prognostic_droplet_number=False)
    assert "MPAS lane only" in errs(radiation="gray")
    assert "silently inert" in errs(tropospheric_aerosol_optics="macv2sp_grey", cam6_aerosol_rescale_macv2sp=True)
    with pytest.raises(ValueError, match="choose"):
        _cam6_aerosol_optics_config(c._replace(tropospheric_aerosol_optics="bogus"))


# ------------------------------------------- CAM6 modal aerosol + delta-scaling
def _ds_setup(scale=1.0):
    """CAM6 optics config, solvers off/on, synthetic forcing and the hand-passed optics."""
    from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import aerosol_at_model_levels
    from legoesm.atmosphere.physics.radiation import cam6_aerosol_optics as cao
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    acfg = cao.Cam6AerosolOpticsConfig(data_dir=str(_DATA))
    cfg = RadiationConfig(scheme="rrtmgp", rrtmgp=RRTMGPConfig(), cloud_scheme="none", cam6_aerosol=acfg)
    off = RRTMGP.from_legoesm_config(RRTMGPConfig())
    on = RRTMGP.from_legoesm_config(RRTMGPConfig(aerosol_delta_scaling=True))
    f = _cam6_forcing(2, scale)
    kw = _columns()
    tab = cao.load_cam6_aerosol_optics_tables(str(_DATA))
    num, mmr = aerosol_at_model_levels(f, tab, kw["p_full"])
    o = cao.cam6_aerosol_optics(tab, acfg, num, mmr, kw["T"], kw["p_full"], kw["p_half"], kw["q_v"],
                                jnp.zeros((2, 10)))
    return cfg, off, on, f, kw, o


def _delta_m(m):
    """Reference delta-M (f = g**2) on SW moments (tau, tau*w, tau*w*g), written out
    independently: every moment loses tau*w*g**2 = m2**2 / m1 (RRTMG spcvmc clear-sky
    formula applied to the aerosol)."""
    m0, m1, m2 = m[:, :, 0], m[:, :, 1], m[:, :, 2]
    s = m2 ** 2 / jnp.where(m1 > 0, m1, 1.0)
    return jnp.stack([m0 - s, m1 - s, m2 - s], axis=2)


@needs_data
def test_backend_cam6_delta_scaled_matches_reference_formula():
    """CAM6 per-band aerosol with aerosol_delta_scaling: backend == unscaled solver fed
    the hand delta-M-scaled CAM6 moments (alone, and summed with a volcanic component
    before scaling); LW untouched; and the scaling changes the SW (fails if ignored)."""
    from legoesm.atmosphere.physics.radiation.integration import _call_radiation_backend
    cfg, off, on, f, kw, o = _ds_setup()
    assert float(jnp.max(o.moments_sw[:, :, 2])) > 0.0          # real forward scattering
    got = _backend(cfg, cam6=f, solver=on)
    plain = _backend(cfg, cam6=f, solver=off)
    want = off.solve_columns(**kw, aerosol_volcanic_moments_sw=_delta_m(o.moments_sw),
                             aerosol_absorption_optical_depth_lw_bands=o.abs_lw)
    for fld in ("sw_flux_up", "sw_flux_down", "sw_heating_rate"):
        np.testing.assert_allclose(np.asarray(getattr(got, fld)), np.asarray(getattr(want, fld)),
                                   rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(np.asarray(got.lw_flux_up), np.asarray(plain.lw_flux_up), rtol=1e-12)
    assert float(jnp.min(plain.sw_flux_up[:, 0] - got.sw_flux_up[:, 0])) > 0.01

    t = jnp.zeros((2, 10, 14)).at[:, 1:4, :].set(0.05)
    volc = jnp.stack([t, t * 0.99, t * 0.99 * 0.72], axis=2)
    got_v = _call_radiation_backend(
        radiation_config=cfg, T=kw["T"], p_full=kw["p_full"], p_half=kw["p_half"],
        sfc_temperature=kw["sfc_temperature"], lat=jnp.zeros(2), q_v=kw["q_v"],
        insolation=jnp.array([800.0, 400.0]), cos_sza=kw["cos_zenith"], rrtmgp_solver=on,
        aerosol_sw_volc=volc, cam6_aerosol_forcing=f)
    want_v = off.solve_columns(**kw, aerosol_volcanic_moments_sw=_delta_m(o.moments_sw + volc),
                               aerosol_absorption_optical_depth_lw_bands=o.abs_lw)
    np.testing.assert_allclose(np.asarray(got_v.sw_flux_up), np.asarray(want_v.sw_flux_up),
                               rtol=1e-12, atol=1e-10)


@needs_data
def test_backend_cam6_delta_scaled_gradient_finite():
    """d(TOA SW up)/d(aerosol amount) through the CAM6 optics and the delta-scaling:
    finite, positive, and equal to a finite difference."""
    from legoesm.atmosphere.physics.radiation.integration import _call_radiation_backend
    cfg, off, on, _, kw, _ = _ds_setup()

    def toa_up(x):
        r = _call_radiation_backend(
            radiation_config=cfg, T=kw["T"], p_full=kw["p_full"], p_half=kw["p_half"],
            sfc_temperature=kw["sfc_temperature"], lat=jnp.zeros(2), q_v=kw["q_v"],
            insolation=jnp.array([800.0, 400.0]), cos_sza=kw["cos_zenith"], rrtmgp_solver=on,
            cam6_aerosol_forcing=_cam6_forcing(2, x[0]))
        return jnp.sum(r.sw_flux_up[:, 0])

    x0 = jnp.array([1.0])
    g = jax.grad(toa_up)(x0)
    assert np.all(np.isfinite(g)) and float(g[0]) > 0.0
    check_grads(toa_up, (x0,), order=1, modes=["rev"], eps=1e-4, atol=1e-4, rtol=1e-4)
