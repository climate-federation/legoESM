"""Radiation radii under the prognostic droplet number (cam6_rad_prognostic_nc).

CAM6 takes the radiation droplet radius REL and shape MU from the grid-mean
NUMLIQ in cloud, ncic = NUMLIQ / max(mincld, ast) (micro_mg_cam.F90:2539;
cesm-jax micro_mg_cam.py), and the ice radius effi in cloud over the same
fraction.  Without the switch the cam6_clubb scheme took the older M2005/Martin
radius from the grid-mean tracer, gave no droplet shape, and the CAM6 liquid
optics refused to run.  Diagnostic for the radiation only: no model mass,
water, energy or momentum changes.  The REL routine is pinned by its oracle.
"""
from __future__ import annotations

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.clouds.cloud_fraction import compute_cloud_properties
from legoesm.atmosphere.physics.radiation import integration as rad_int
from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
from tests.unit import _cam6_rad_columns as cc

jax.config.update("jax_enable_x64", True)

MICRO = dict(mg2_ice_dcs_m=500e-6, mg2_ice_slope_log_width=0.01)
_AMIP = pathlib.Path(__file__).resolve().parents[2] / "config" / "amip"


def _props(cfg, c, n_cloud, **kw):
    return compute_cloud_properties(
        c["T"], c["p_full"], c["q_v"], c["p_half"][:, 1:] - c["p_half"][:, :-1],
        cfg, q_cloud=c["q_c"], q_ice=c["q_i"], n_ice=c["n_i"], n_cloud=n_cloud,
        cloud_fraction_override=c["alst"], lat=c["lat"],
        conv_mass_flux_up=c["conv_mass_flux_up"], conv_icwmr=c["conv_icwmr"],
        p_half=c["p_half"], clubb_config=cc.CLUBB, **MICRO, **kw)


def _stratiform(props):
    """Cells whose sizes are MG2's: below this cover they are deep convection's fixed ones."""
    on = np.asarray(props.ast) > 1.02e-4
    assert on.any() and not on.all()
    return on


def test_convective_cloud_has_cams_fixed_sizes():
    """Below a stratiform cover of 1e-4 CAM sets mu = 5.3, lambda = 6.3/25 um and an ice
    diameter of 50 um (micro_mg_cam.F90:2640-2643), whatever trace of stratiform water is left:
    the optics' lambda is (mu + 3)/(2 r), their ice diameter 2 r 500/917.  CAM's history
    writes 50 there for dei_cloud, "ice radiative effective diameter in cloud", in micrometers."""
    c = cc.columns(6)
    trace = c["q_i"] == 0.0                         # crystals of 1 um, which MG2 would hand the optics
    c = dict(c, q_i=jnp.where(trace, 1e-15, c["q_i"]), n_i=jnp.where(trace, 1e3, c["n_i"]))
    p = _props(cc.cloud_config(cam6_rad_prognostic_nc=True, cam6_rad_gate_log_width=0.0), c, c["n_c_tracer"])
    ast, r, mu, ri = (np.asarray(x) for x in (p.ast, p.r_eff_liq, p.liq_mu, p.r_eff_ice))
    conv = ast < 1.0e-4
    assert conv.sum() > 20 and not conv.all()
    np.testing.assert_allclose(mu[conv], 5.3, rtol=1e-12)
    np.testing.assert_allclose(((mu + 3.0) / (2.0 * r))[conv], 6.3 / 25.0e-6, rtol=1e-12)
    np.testing.assert_allclose((2.0 * ri * 500.0 / 917.0)[conv], 50.0e-6, rtol=1e-12)
    assert np.all(np.abs(r[~conv] - r[conv][0]) > 1e-9)


def _band(x, width=0.01):
    """Columns 6 without ice, every layer's liquid cover 1e-4 exp(x width)."""
    c = cc.columns(6)
    return dict(c, q_i=jnp.zeros_like(c["q_i"]), n_i=jnp.zeros_like(c["n_i"]), q_c=jnp.full_like(c["q_c"], 1e-8),
                alst=jnp.full_like(c["alst"], 1e-4) * jnp.exp(width * x))


def test_the_threshold_itself_belongs_to_the_stratiform_cloud():
    """CAM's test is ast < 1e-4."""
    at, above, below = (_props(cc.cloud_config(cam6_rad_prognostic_nc=True, cam6_rad_gate_log_width=0.0), c, c["n_c_tracer"])
                        for c in (_band(0.0), _band(1e-10), _band(-1e-10)))
    assert float(at.ast.min()) == float(at.ast.max()) == 1.0e-4
    np.testing.assert_allclose(np.asarray(at.liq_mu), np.asarray(above.liq_mu), rtol=1e-9)
    np.testing.assert_allclose(np.asarray(below.liq_mu), 5.3, rtol=1e-12)
    assert np.all(np.abs(np.asarray(at.liq_mu) / 5.3 - 1.0) > 1e-3)


@pytest.mark.parametrize("x, weight", [(0.25, 0.103515625), (0.5, 0.5), (0.75, 0.896484375), (1.5, 1.0)])
def test_smooth_step_between_the_sizes(x, weight):
    """RULE 5, KNOWN DIFFERENCE at the default width 0.01: within 1 % above the threshold CAM
    already has MG2's sizes, ours the recorded share of them (a quintic ramp in ln ast)."""
    c = _band(x)
    hard, ours = (_props(cc.cloud_config(cam6_rad_prognostic_nc=True, cam6_rad_gate_log_width=w), c, c["n_c_tracer"])
                  for w in (0.0, 0.01))
    for k, conv in (("r_eff_liq", 0.5 * 8.3 * 25.0e-6 / 6.3), ("liq_mu", 5.3), ("r_eff_ice", 0.5 * 50.0e-6 * 917.0 / 500.0)):
        h = np.asarray(getattr(hard, k))
        assert np.all(np.abs(h / conv - 1.0) > 1e-3), k
        np.testing.assert_allclose(np.asarray(getattr(ours, k)) - h, (1.0 - weight) * (conv - h), rtol=1e-6,
                                   atol=1e-12 * conv, err_msg=k)


def test_gradient_crosses_the_step():
    cfg = cc.cloud_config(cam6_rad_prognostic_nc=True)
    c = _band(0.5)

    def f(s, k):
        d = dict(c, alst=c["alst"] * jnp.exp(s))
        return jnp.sum(getattr(_props(cfg, d, d["n_c_tracer"]), k))
    for k in ("r_eff_liq", "liq_mu", "r_eff_ice"):
        g, h = float(jax.grad(f)(0.0, k)), 1e-6
        want = float((f(h, k) - f(-h, k)) / (2 * h))
        assert np.isfinite(g) and abs(g) > 0.0
        np.testing.assert_allclose(g, want, rtol=1e-4, err_msg=k)


def test_radii_are_cams_in_cloud_number_over_ast():
    c = cc.columns(6)
    a = _props(cc.cloud_config(cam6_rad_prognostic_nc=True), c, c["n_c_tracer"])
    # the tracer here is far above 1 m-3 in cloud, so the in-cloud path's constant
    # fallback (n <= 1) never acts and the two routes must agree
    assert float(jnp.min(c["n_c_tracer"])) > 1.0
    ref = _props(cc.cloud_config(), c, c["n_c_tracer"] / jnp.maximum(a.ast, 1e-4),
                 n_cloud_in_cloud=True)
    on = _stratiform(a)
    for k in ("r_eff_liq", "liq_mu", "r_eff_ice"):
        np.testing.assert_allclose(np.asarray(getattr(a, k))[on], np.asarray(getattr(ref, k))[on],
                                   rtol=1e-12, atol=0, err_msg=k)
    off = _props(cc.cloud_config(), c, c["n_c_tracer"])
    assert off.liq_mu is None and a.liq_mu is not None
    assert not np.allclose(np.asarray(off.r_eff_liq), np.asarray(a.r_eff_liq))


def test_vanishing_number_goes_to_cams_bounded_psd_not_a_constant():
    """CAM passes NUMLIQ to the bounded PSD as it is: a liquid cell with no droplets
    takes the largest-droplet bound, never the specified Nc_default (codex finding)."""
    c = cc.columns(6)
    on = cc.cloud_config(cam6_rad_prognostic_nc=True)
    liq = np.asarray(c["q_c"]) > 1e-6
    n0 = jnp.where(jnp.asarray(liq), 0.0, c["n_c_tracer"])
    a, b = _props(on, c, n0), _props(on, c, jnp.where(jnp.asarray(liq), 1e-6, c["n_c_tracer"]))
    r = np.asarray(a.r_eff_liq)
    liq &= _stratiform(a)
    assert np.all(np.isfinite(r)) and liq.any()
    np.testing.assert_allclose(r[liq], np.asarray(b.r_eff_liq)[liq], rtol=1e-12)
    # the grid number whose IN-CLOUD value is Nc_default: what the old constant
    # fallback (applied after the division) would have handed the PSD
    dflt = _props(on, c, jnp.where(jnp.asarray(liq),
                                   on.Nc_default * jnp.maximum(a.ast, 1e-4), c["n_c_tracer"]))
    assert not np.allclose(r[liq], np.asarray(dflt.r_eff_liq)[liq])
    g = jax.grad(lambda n: jnp.sum(_props(on, c, n).r_eff_liq))(n0)
    assert np.all(np.isfinite(np.asarray(g)))


def test_refused_outside_its_droplet_number():
    c = cc.columns(6)
    on = cc.cloud_config(cam6_rad_prognostic_nc=True)
    for kw in (dict(n_cloud_in_cloud=True), dict()):
        with pytest.raises(ValueError, match="cam6_rad_prognostic_nc"):
            _props(on, c, c["n_c_tracer"] if kw else None, **kw)
    with pytest.raises(ValueError, match="cam6_rad_prognostic_nc"):
        _props(cc.cloud_config(cam6_rad_prognostic_nc=True, cam6_rad_specified_nc=True), c,
               c["n_c_tracer"], n_cloud_specified=1e8)


class _Stop(Exception):
    pass


def _one_call(cloud_cfg):
    """One radiation backend call with the CAM6 liquid optics, up to the solver."""
    seen = {}

    class _Solver:
        def solve_columns(self, **kw):
            seen.update(kw)
            raise _Stop()

    c = cc.columns(6)
    rc = RadiationConfig(scheme="rrtmgp", cloud_scheme="cam6_clubb", cloud_config=cloud_cfg,
                         rrtmgp=RRTMGPConfig(include_clouds=True, liquid_optics="cam6_gammadist"),
                         use_clubb_cloud_fraction=True)
    with pytest.raises(_Stop):
        rad_int._call_radiation_backend(
            rc, T=c["T"], p_full=c["p_full"], p_half=c["p_half"], sfc_temperature=c["ts"],
            lat=c["lat"], q_v=c["q_v"], insolation=jnp.zeros(6), q_cloud=c["q_c"],
            q_ice=c["q_i"], n_ice=c["n_i"], n_cloud=c["n_c_tracer"],
            cloud_fraction_override=c["alst"], conv_mass_flux_up=c["conv_mass_flux_up"],
            conv_icwmr=c["conv_icwmr"], clubb_config=cc.CLUBB, rrtmgp_solver=_Solver(), **MICRO)
    return seen


def test_nonproduction_config_radiation_runs_with_the_prognostic_number():
    """An explicit non-production optics configuration with prognostic number reaches
    the solver with MG2's droplet shape; without the switch the call refuses."""
    from legoesm.driver.model_driver import _standalone_cloud_config
    from tests.unit.test_amip_production_prognostic_nc_deck import _cfg
    f = _cfg(_AMIP / "amip_production_prognostic_nc.yaml")._replace(
        # Machine inputs from config/amip/amip_production.sh; the YAML deck
        # deliberately leaves these to the launcher. No input is read here.
        topography="/work/bb1596/b309178/diffESM/legoesm_ap/data/bathymetry/etopo2022_60s_0p25deg.nc",
        ic_path="/scratch/b/b309178/era5_ic_1979-01-01_gproxy_L21.zarr",
        cloud_cam6_rad_prognostic_nc=True,
        rrtmgp_liquid_optics="cam6_gammadist", rrtmgp_cam6_liquid_file="unused-liquid.nc",
        rrtmgp_ice_optics="cam6_mitchell", rrtmgp_mitchell_ice_file="unused-ice.nc",
        rrtmgp_ice_lw_cap_width=0.25)
    f.validate_strict()
    assert f.morrison_prognostic_droplet_number and not f.nc_from_aerosol
    assert f.rrtmgp_liquid_optics == "cam6_gammadist"
    cloud = _standalone_cloud_config(f, "cam6_clubb")
    assert cloud.cam6_rad_prognostic_nc
    # deck files are not needed up to the solver; snow optics are off here
    cloud = cloud._replace(cam6_snow_in_rad=False)
    seen = _one_call(cloud)
    assert np.all(np.isfinite(np.asarray(seen["cloud_liq_mu"])))
    with pytest.raises(ValueError, match="droplet shape"):
        _one_call(cloud._replace(cam6_rad_prognostic_nc=False))


def test_deck_key_reaches_the_cloud_config_and_is_validated():
    from legoesm.driver.model_driver import _standalone_cloud_config
    from tests.unit.test_cam6_cloud_fraction import _exp_cfg
    cfg = _exp_cfg(microphysics="morrison", morrison_prognostic_droplet_number=True,
                   cloud_cam6_rad_prognostic_nc=True)
    errs = []
    try:
        cfg.validate_strict()
    except ValueError as e:
        errs.append(str(e))
    assert not any("cloud_cam6_rad_prognostic_nc" in e for e in errs), errs
    assert _standalone_cloud_config(cfg, "cam6_clubb").cam6_rad_prognostic_nc
    with pytest.raises(ValueError, match="cloud_cam6_rad_prognostic_nc"):
        _exp_cfg(microphysics="morrison", cloud_cam6_rad_prognostic_nc=True).validate_strict()


def test_cli_flag():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    p = build_arg_parser()
    c = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--cloud-cam6-rad-prognostic-nc"]), p))
    assert c.cloud_cam6_rad_prognostic_nc is True


def test_ice_radius_gate_is_cams_in_cloud_qsmall():
    """MG2 effi: PSD radius where IN-CLOUD ice >= qsmall = 1e-18, else 25 um
    (cesm-jax micro_mg3_0.py:528-532).  Grid-mean 1e-15 sits under SAM's 1e-14
    but its in-cloud value is far above 1e-18, so it must take the PSD radius;
    grid-mean 1e-23 stays below qsmall in cloud even at the mincld floor (1e-19)."""
    c = cc.columns(6)
    on = cc.cloud_config(cam6_rad_prognostic_nc=True)
    for qi, want_default in ((1e-15, False), (1e-23, True)):
        cq = dict(c, q_i=jnp.full_like(c["q_i"], qi))
        p = _props(on, cq, c["n_c_tracer"])
        r = np.asarray(p.r_eff_ice)[_stratiform(p)]
        assert np.all(np.isfinite(r))
        assert np.all(np.isclose(r, 25.0e-6, rtol=0, atol=1e-12)) == want_default, (qi, r.min(), r.max())


def test_ice_radius_uses_the_actual_thin_ice_not_a_mass_floor():
    """Ice admitted by the qsmall gate below the old 1e-15 mass floor gets the
    PSD radius of its own mass (codex P2).  The ice number (5e-7 /kg) keeps the
    slope inside MG2's bounds for both masses, so a mass floor would give equal
    radii while the actual masses give radii in the ratio 10^(1/3)."""
    c = cc.columns(6)
    on = cc.cloud_config(cam6_rad_prognostic_nc=True)
    ni = jnp.full_like(c["n_i"], 5e-7)
    p = [_props(on, dict(c, q_i=jnp.full_like(c["q_i"], qi), n_i=ni), c["n_c_tracer"]) for qi in (1e-16, 1e-17)]
    r = [np.asarray(x.r_eff_ice)[_stratiform(x)] for x in p]
    np.testing.assert_allclose(r[0] / r[1], 10.0 ** (1.0 / 3.0), rtol=0.05)
