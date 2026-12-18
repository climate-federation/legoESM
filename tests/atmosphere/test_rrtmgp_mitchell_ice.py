"""CAM6 Mitchell cloud-ice optics as a selectable RRTMGP option
(``ExperimentConfig.rrtmgp_ice_optics``).  "rrtmgp" (default, production) keeps
RRTMGP's own ice table; "cam6_mitchell" replaces the ice phase only."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.radiation.rrtmgp import rrtmgp as rrtmgp_mod
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import cloud_optics
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import mitchell_ice_optics as mio
from legoesm.driver.config import ExperimentConfig
from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment

jax.config.update("jax_enable_x64", True)

# Synthetic table: 3 diameters, constant rows so the expected optics are exact.
_D = np.array([5.0, 50.0, 500.0])
_TAB = mio.MitchellIceOptics(
    d_eff=jnp.asarray(_D),
    sw_ext=jnp.full((14, 3), 30.0), sw_ssa=jnp.full((14, 3), 0.9),
    sw_asm=jnp.full((14, 3), 0.8), lw_abs=jnp.full((16, 3), 20.0))


def _solver(monkeypatch, ice_optics):
    monkeypatch.setattr(mio, "load_mitchell_ice_optics", lambda path, dtype=None: _TAB)
    cfg = rrtmgp_config_from_experiment(ExperimentConfig(
        rrtmgp_ice_optics=ice_optics, rrtmgp_mitchell_ice_file="unused.nc"),
        include_clouds=True)
    rrtmgp_mod._legoesm_optics_cache.clear()
    return rrtmgp_mod.RRTMGP.from_legoesm_config(cfg)


def _ice_only(solver, ibnd, is_lw):
    z = jnp.zeros((2, 3))
    path_i = jnp.array([[0.0, 0.01, 0.02], [0.005, 0.0, 0.03]])   # kg/m2
    r_i = jnp.full((2, 3), 40e-6)
    return solver.optics_lib.cloud_properties_fn(ibnd, is_lw)(z + 10e-6, z, r_i, path_i), path_i


def test_selected_table_reaches_cloud_optics(monkeypatch):
    """Builder -> optics object -> cloud optics: ice tau = path * table value.
    Fails if any link of the wiring is removed (the RRTMGP table would answer)."""
    s = _solver(monkeypatch, "cam6_mitchell")
    assert s.optics_lib.mitchell_ice is _TAB
    sw, path = _ice_only(s, 3, False)
    np.testing.assert_allclose(sw["optical_depth"], 30.0 * path, rtol=1e-12)
    np.testing.assert_allclose(np.where(path > 0, sw["ssa"], 0.9), 0.9, rtol=1e-12)
    np.testing.assert_allclose(np.where(path > 0, sw["asymmetry_factor"], 0.8), 0.8, rtol=1e-12)
    lw, _ = _ice_only(s, 5, True)
    np.testing.assert_allclose(lw["optical_depth"], 20.0 * path, rtol=1e-12)


def test_default_keeps_rrtmgp_table(monkeypatch):
    s = _solver(monkeypatch, "rrtmgp")
    assert s.optics_lib.mitchell_ice is None
    sw, path = _ice_only(s, 3, False)
    assert not np.allclose(sw["optical_depth"], 30.0 * path)


def test_default_path_matches_frozen_pre_option_values():
    """Default (RRTMGP ice) cloud optics equal values frozen at pin 4342086877,
    before this option existed (to 1e-15 absolute: the frozen copy is rounded)."""
    import json
    from pathlib import Path
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics import lookup_cloud_optics as L
    ref = json.load(open(Path(__file__).parent / "fixtures" /
                         "rrtmgp_cloud_optics_default_4342086877.json"))["values"]
    pl = jnp.array([[0.0, 0.05, 0.1], [0.02, 0.0, 0.08]]); pi = jnp.array([[0.01, 0.0, 0.02], [0.005, 0.03, 0.0]])
    rl = jnp.array([[8e-6, 12e-6, 20e-6], [5e-6, 9e-6, 15e-6]])
    ri = jnp.array([[2e-6, 40e-6, 300e-6], [20e-6, 80e-6, 150e-6]])
    for f, lw in ((rrtmgp_mod._DEFAULT_SW_CLOUD, False), (rrtmgp_mod._DEFAULT_LW_CLOUD, True)):
        lk = L.from_data_file(f)
        for b in (0, 3, 9):
            o = cloud_optics.compute_optical_properties(lk, pl, pi, rl, ri, ibnd=b, absorption_only=lw)
            r = ref[("lw" if lw else "sw") + str(b)]
            for k, v in o.items():
                np.testing.assert_allclose(np.asarray(v), np.asarray(r[k]), rtol=0, atol=1e-15)


def _budget_gap(r, dp, sw):
    """Per-layer flux convergence minus heating*cp*dp/g [W/m2] (RRTMGP's own constants)."""
    from legoesm.atmosphere.physics.radiation.rrtmgp import constants as C
    dn, up, hr = ((r.sw_flux_down, r.sw_flux_up, r.sw_heating_rate) if sw
                  else (r.lw_flux_down, r.lw_flux_up, r.lw_heating_rate))
    net = np.asarray(dn - up)
    return (net[:, :-1] - net[:, 1:]) - np.asarray(hr) * dp * C.CP_D / C.G


def test_mitchell_solve_closes_the_layer_energy_budget(monkeypatch):
    """RULE 0: with Mitchell ice selected, every layer's heating equals its net
    flux convergence (SW and LW), the fluxes differ from the RRTMGP-ice solve
    (activation), and the closure check rejects a planted 1 W/m2 leak."""
    ncol, nlev = 2, 8
    p_half = jnp.broadcast_to(jnp.array([225.5, 503.0, 1.5e3, 5e3, 1.5e4, 3.5e4, 6e4, 8.5e4, 1e5]),
                              (ncol, nlev + 1))
    inp = dict(T=jnp.broadcast_to(jnp.array([255., 240., 225., 215., 220., 250., 275., 290.]), (ncol, nlev)),
               p_full=0.5 * (p_half[:, 1:] + p_half[:, :-1]), p_half=p_half,
               sfc_temperature=jnp.full((ncol,), 290.0), q_v=jnp.full((ncol, nlev), 3e-6),
               cos_zenith=jnp.full((ncol,), 0.6),
               cloud_path_liq=jnp.zeros((ncol, nlev)).at[:, 6].set(0.05),
               cloud_path_ice=jnp.zeros((ncol, nlev)).at[:, 4].set(0.02).at[:, 5].set(0.01),
               cloud_r_eff_liq=jnp.full((ncol, nlev), 10e-6), cloud_r_eff_ice=jnp.full((ncol, nlev), 30e-6))
    from legoesm.atmosphere.physics.radiation.rrtmgp import constants as C
    dp = np.asarray(p_half[:, 1:] - p_half[:, :-1])
    mit = _solver(monkeypatch, "cam6_mitchell").solve_columns(**inp)
    ref = _solver(monkeypatch, "rrtmgp").solve_columns(**inp)
    for sw in (True, False):
        gap = _budget_gap(mit, dp, sw)
        assert np.max(np.abs(gap)) < 1e-6, gap
        planted = mit._replace(**{("sw" if sw else "lw") + "_heating_rate":
                                  (mit.sw_heating_rate if sw else mit.lw_heating_rate)
                                  .at[:, 4].add(1.0 * C.G / (C.CP_D * dp[:, 4]))})  # planted 1 W/m2
        assert np.max(np.abs(_budget_gap(planted, dp, sw))) > 0.5
    assert not np.allclose(np.asarray(mit.sw_flux_up[:, 0]), np.asarray(ref.sw_flux_up[:, 0]), rtol=1e-6)
    assert not np.allclose(np.asarray(mit.lw_flux_up[:, 0]), np.asarray(ref.lw_flux_up[:, 0]), rtol=1e-6)


def test_gradient_through_mitchell_ice_is_finite_and_nonzero():
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics import lookup_cloud_optics as L
    lk = L.from_data_file(rrtmgp_mod._DEFAULT_SW_CLOUD)
    tab = _TAB._replace(sw_ext=jnp.asarray(np.tile([60.0, 30.0, 10.0], (14, 1))))
    z = jnp.zeros((1, 1))

    def f(r):
        return cloud_optics.compute_optical_properties(
            lk, z, z + 0.01, z + 1e-5, r, ibnd=2, mitchell_ice=tab)["optical_depth"].sum()
    g = jax.grad(f)(jnp.full((1, 1), 40e-6))
    assert np.isfinite(g).all() and float(jnp.abs(g).sum()) > 0


def test_validation_and_cli():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    with pytest.raises(ValueError, match="rrtmgp_ice_optics"):
        ExperimentConfig(rrtmgp_ice_optics="mitchel").validate_strict()
    with pytest.raises(ValueError, match="rrtmgp_mitchell_ice_file"):
        ExperimentConfig(rrtmgp_ice_optics="cam6_mitchell", radiation="rrtmg").validate_strict()
    with pytest.raises(ValueError, match="rrtmgp_ice_optics"):
        ExperimentConfig(rrtmgp_ice_optics="cam6_mitchell", rrtmgp_mitchell_ice_file="x",
                         radiation="gray").validate_strict()
    with pytest.raises(ValueError, match="unknown RRTMGP cloud ice optics"):
        rrtmgp_mod.RRTMGP._build_optics_and_vmr(
            rrtmgp_config_from_experiment(ExperimentConfig())._replace(ice_optics="x"))
    p = build_arg_parser()
    cfg = build_config_from_args(_postprocess_args(p.parse_args(["--dataset", "analytical"]), p))
    assert (cfg.rrtmgp_ice_optics, cfg.rrtmgp_mitchell_ice_file) == ("rrtmgp", "")
    cfg = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--rrtmgp-ice-optics", "cam6_mitchell",
         "--rrtmgp-mitchell-ice-file", "/x/iceoptics_c080917.nc"]), p))
    r = rrtmgp_config_from_experiment(cfg)
    assert (r.ice_optics, r.mitchell_ice_file) == ("cam6_mitchell", "/x/iceoptics_c080917.nc")
