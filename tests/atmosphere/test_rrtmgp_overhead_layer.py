"""CAM RRTMG-style transported layer above the model top
(``RRTMGPConfig.overhead_layer`` / ``ExperimentConfig.rrtmgp_overhead_layer``).

One layer from p_top to a 1 Pa lid (top-layer T/q_v, no cloud/aerosol,
overhead column-mean ozone ``o3_top_vmr``) is solved with the column; its
heating is discarded and face 0 of the returned fluxes is the lid.  Off is
byte-identical.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP

NCOL, NLEV = 2, 8
_REPO = Path(__file__).resolve().parents[2]


def _inputs():
    p_half = jnp.broadcast_to(jnp.array(
        [225.5, 503.0, 1.5e3, 5e3, 1.5e4, 3.5e4, 6e4, 8.5e4, 1e5]),
        (NCOL, NLEV + 1))
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    T = jnp.broadcast_to(
        jnp.array([255., 240., 225., 215., 220., 250., 275., 290.]),
        (NCOL, NLEV))
    o3 = jnp.broadcast_to(
        jnp.array([6e-6, 8e-6, 6e-6, 2e-6, 3e-7, 6e-8, 4e-8, 3e-8]),
        (NCOL, NLEV))
    return dict(T=T, p_full=p_full, p_half=p_half,
                sfc_temperature=jnp.full((NCOL,), 290.0),
                q_v=jnp.full((NCOL, NLEV), 3e-6), cos_zenith=jnp.full((NCOL,), 0.6),
                o3_vmr=o3)


@pytest.fixture(scope="module")
def solvers():
    return (RRTMGP.from_legoesm_config(RRTMGPConfig()),
            RRTMGP.from_legoesm_config(RRTMGPConfig(overhead_layer=True)))


def test_layer_absorbs_and_its_heating_is_not_applied(solvers):
    off, on = solvers
    inp = _inputs()
    o3_top = jnp.full((NCOL,), 3e-6)
    r0 = off.solve_columns(**inp)
    r1 = on.solve_columns(**inp, o3_top_vmr=o3_top)
    # Model-grid shapes; TOA incident (face 0 = lid) unchanged.
    assert r1.sw_heating_rate.shape == (NCOL, NLEV)
    assert r1.sw_flux_down.shape == (NCOL, NLEV + 1)
    np.testing.assert_allclose(r1.sw_flux_down[:, 0], r0.sw_flux_down[:, 0],
                               rtol=1e-12)
    # Overhead ozone shields k0: its SW heating drops.
    assert np.all(np.asarray(r1.sw_heating_rate[:, 0])
                  < np.asarray(r0.sw_heating_rate[:, 0]))
    # Heating discarded: model-layer SW heating integrates to LESS than
    # (TOA net - surface net) by the overhead absorption; off closes exactly.
    dp = np.asarray(inp["p_half"][:, 1:] - inp["p_half"][:, :-1])

    def _gap(r):
        net = np.asarray(r.sw_flux_down - r.sw_flux_up)
        from legoesm.atmosphere.physics.radiation.rrtmgp import constants as C
        col = np.sum(np.asarray(r.sw_heating_rate) * dp, axis=1) * C.CP_D / C.G
        return net[:, 0] - net[:, -1] - col

    gap0, gap1 = _gap(r0), _gap(r1)
    assert np.all(np.abs(gap0) < 0.05 * np.abs(gap1))
    assert np.all(gap1 > 0.0)


def test_switch_off_is_byte_identical(solvers):
    off, _ = solvers
    inp = _inputs()
    a = off.solve_columns(**inp)
    b = off.solve_columns(**inp, o3_top_vmr=jnp.full((NCOL,), 3e-6))
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert not RRTMGPConfig().overhead_layer


def test_flag_reaches_every_lane(monkeypatch):
    """Spy: every driver-built RRTMGPConfig carries the experiment flag, and
    the threaded overhead ozone reaches the solver call."""
    from legoesm.driver import model_driver, physics_pipeline
    from legoesm.driver.config import ExperimentConfig
    import legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp as rrtmgp_mod

    # Compiled cube / lat-lon (+ coupled) lane: functional spy.
    seen = {}

    def _spy(cls, cfg):
        seen["cfg"] = cfg
        raise RuntimeError("spy")

    monkeypatch.setattr(rrtmgp_mod.RRTMGP, "from_legoesm_config",
                        classmethod(_spy))
    with pytest.raises(RuntimeError, match="spy"):
        physics_pipeline._build_rrtmgp_radiation_fn(ExperimentConfig(
            radiation="rrtmgp", rrtmgp_overhead_layer=True))
    assert seen["cfg"].overhead_layer is True
    # MPAS / duo-column and spectral lanes take the same builder the spy above
    # went through: no driver construction may bypass it.
    driver_src = inspect.getsource(model_driver)
    assert not re.search(r"\bRRTMGPConfig\(", driver_src)
    assert driver_src.count("rrtmgp=rrtmgp_config_from_experiment(") == 2
    assert len(re.findall(r"\bRRTMGPConfig\(",
                          inspect.getsource(physics_pipeline))) == 1

    # integration (MPAS / spectral) forwards o3_top_vmr with the override.
    from legoesm.atmosphere.physics.radiation import integration
    src = inspect.getsource(integration)
    assert src.count("o3_top_vmr=_o3_top_ext,") == 3
    assert '_rad_kwargs["o3_top_vmr"] = o3_top_vmr' in src


def test_cli_and_cam6_decks():
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)
    from scripts.run.run_coupled import build_parser as coupled_parser
    p = build_arg_parser()
    off = build_config_from_args(_postprocess_args(
        p.parse_args(["--dataset", "analytical"]), p))
    on = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--rrtmgp-overhead-layer"]), p))
    assert (off.rrtmgp_overhead_layer, on.rrtmgp_overhead_layer) == (False, True)
    cam = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--rrtmgp-overhead-layer", "--cam6-ozone-above-top"]), p))
    assert (on.cam6_ozone_above_top, cam.cam6_ozone_above_top) == (False, True)
    assert coupled_parser().parse_args([]).rrtmgp_overhead_layer is False
    assert coupled_parser().parse_args(
        ["--rrtmgp-overhead-layer"]).rrtmgp_overhead_layer is True
    from scripts.run import run_coupled
    for more, want in (([], (True, False)), (["--cam6-ozone-above-top"], (True, True))):
        cfg = run_coupled._coupled_atm_config(coupled_parser().parse_args(["--rrtmgp-overhead-layer", *more]))
        assert (cfg.rrtmgp_overhead_layer, cfg.cam6_ozone_above_top) == want
    from legoesm.driver.run_config_yaml import read_yaml_with_includes
    for deck in ("amip_production.yaml", "amip_production_fv3duo_c24.yaml"):
        d = read_yaml_with_includes(_REPO / "config" / "amip" / deck)
        assert d["rrtmgp_overhead_layer"] is True, deck
    sh = (_REPO / "config" / "amip" / "amip_production.ginsburg.sh").read_text()
    assert "CMIP6_FORCING_FLAGS+=( --rrtmgp-overhead-layer )" in sh


def test_cam6_ozone_above_top_is_the_fortrans():
    """rrtmg_state.F90:216-233 statement by statement; for CAM6's 32 levels 0.39 of the top
    layer's ozone.  Its a + b is the mass mean of a value that falls linearly in ln p from the
    top interface to 0 at 50 Pa; the interface value itself is CAM's, chi_mid / (1 + beta)."""
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import cam6_ozone_above_top
    P_top, chi_mid = 50.0, 6.0e-6
    for P_int, P_mid in ((225.52, 364.35), (100.0, 150.0), (900.0, 1200.0)):
        alpha = np.log(P_int / P_top)
        beta = np.log(P_mid / P_int) / np.log(P_mid / P_top)
        a = ((1.0 + alpha) * np.exp(-alpha) - 1.0) / alpha
        b = 1.0 - np.exp(-alpha)
        want = chi_mid / (1.0 + beta) * (a + b)
        got = float(cam6_ozone_above_top(chi_mid, P_int, P_mid))
        np.testing.assert_allclose(got, want, rtol=1e-12)
        p = np.linspace(P_top, P_int, 200001)
        x = np.log(p / P_top) / alpha
        mass_mean = np.sum(0.5 * (x[1:] + x[:-1]) * np.diff(p)) / P_int
        np.testing.assert_allclose(got * (1.0 + beta) / chi_mid, mass_mean, rtol=1e-8)
        if P_int == 225.52:
            np.testing.assert_allclose(got / chi_mid, 0.3894, atol=1e-4)
    assert float(cam6_ozone_above_top(chi_mid, 40.0, 60.0)) == chi_mid       # a top above 0.5 hPa


def test_cam6_ozone_above_top_has_finite_derivatives_everywhere():
    """Also where the rule is off, with the middle of the layer exactly at 50 Pa, and just below it."""
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import cam6_ozone_above_top
    f = lambda top, mid: cam6_ozone_above_top(6.0, top, mid)  # noqa: E731
    for top, mid in ((40.0, 50.0), (50.0, 80.0), (50.0001, 80.0), (225.52, 364.35)):
        g = jax.grad(f, argnums=(0, 1))(top, mid)
        assert np.isfinite(np.asarray(g)).all() and np.isfinite(float(f(top, mid)))
    h = 1.0e-4
    np.testing.assert_allclose(jax.grad(f)(225.52, 364.35),
                               (f(225.52 + h, 364.35) - f(225.52 - h, 364.35)) / (2 * h), rtol=1e-7)
    # just below 50 Pa the ozone above goes to 0, without a loss of digits that matters
    assert 0.0 <= float(f(50.0001, 80.0)) < 1.0e-5


@pytest.mark.parametrize("on", [False, True])
def test_the_driver_hands_over_cam6s_ozone_above_the_top(on):
    from types import SimpleNamespace

    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import cam6_ozone_above_top
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.grids.vertical import make_cam6_l32_levels
    sigma = make_cam6_l32_levels()
    p_s = jnp.array([1.0e5, 6.0e4])
    fake = SimpleNamespace(
        sigma=sigma, config=SimpleNamespace(ozone_source="standard", cam6_ozone_above_top=on),
        _aerosol_active=False, _aerosol_lw_active=False, _ozone_ext_active=False, _aerosol_config=None,
        radiation_ghg_vmr=lambda day: None)
    o3, _, _ = ModelDriver._precompute_external_forcing(fake, 0.0, p_s, jnp.zeros(2))
    want = cam6_ozone_above_top(o3[:, 0], sigma.pressure_at_half(p_s)[:, 0], sigma.pressure_at_full(p_s)[:, 0])
    assert bool(np.allclose(fake._o3_top_vmr, want, rtol=1e-12, atol=0.0)) == on


def test_cam6_ozone_above_top_needs_the_layer():
    from legoesm.driver.config import ExperimentConfig
    ExperimentConfig(radiation="rrtmgp", rrtmgp_overhead_layer=True, cam6_ozone_above_top=True).validate_strict()
    with pytest.raises(ValueError, match="cam6_ozone_above_top"):
        ExperimentConfig(radiation="rrtmgp", cam6_ozone_above_top=True).validate_strict()


def test_edge_cases_cloudy_no_ozone_zero_top():
    """Liquid-only cloud (no r_eff: the solver's own fallbacks), no o3_vmr
    (standard profile; o3_top_vmr still used) and a 0 Pa top all solve and
    stay finite with the layer on."""
    on = RRTMGP.from_legoesm_config(
        RRTMGPConfig(overhead_layer=True, include_clouds=True))
    inp = _inputs()
    inp.pop("o3_vmr")
    lwp = jnp.zeros((NCOL, NLEV)).at[:, 5].set(0.05)
    a = on.solve_columns(**inp, cloud_path_liq=lwp)
    b = on.solve_columns(**inp, cloud_path_liq=lwp,
                         o3_top_vmr=jnp.full((NCOL,), 3e-5))
    assert np.all(np.asarray(b.sw_heating_rate[:, 0])
                  < np.asarray(a.sw_heating_rate[:, 0]))  # o3_top honoured
    z = dict(inp, p_half=inp["p_half"].at[:, 0].set(0.0))
    z["p_full"] = 0.5 * (z["p_half"][:, 1:] + z["p_half"][:, :-1])
    for r in (a, b, on.solve_columns(**z)):
        for leaf in jax.tree_util.tree_leaves(r):
            assert np.all(np.isfinite(np.asarray(leaf)))


def test_overhead_with_mcica_and_fused_clear_sky():
    """Merge of fu/halo with main's McICA + fused clear-sky TOA: with the
    layer on (a) McICA solves (its (ncol, nlev) cloud fraction is padded
    cloud-free for the overhead layer, not mis-shaped against the nlev+1
    paths) and (b) the fused clear-sky TOA flux comes from the LID, equal to
    the separate cloud-free solve's face 0 with the layer on, and differs
    from the layer-off value (so it is not read at the model top)."""
    on = RRTMGP.from_legoesm_config(
        RRTMGPConfig(overhead_layer=True, include_clouds=True))
    off = RRTMGP.from_legoesm_config(RRTMGPConfig(include_clouds=True))
    inp = _inputs()
    o3_top = jnp.full((NCOL,), 3e-6)
    cf = jnp.zeros((NCOL, NLEV)).at[:, 4:6].set(0.6)
    liq = jnp.zeros((NCOL, NLEV)).at[:, 4:6].set(0.08)   # in-cloud paths
    ice = jnp.zeros((NCOL, NLEV))
    fused = on.solve_columns(**inp, o3_top_vmr=o3_top, cloud_path_liq=liq,
                             cloud_path_ice=ice, mcica_cloud_fraction=cf, mcica_mask_width=0.0,
                             clear_sky=True)
    for leaf in jax.tree_util.tree_leaves(fused):
        assert np.all(np.isfinite(np.asarray(leaf)))
    assert fused.sw_heating_rate.shape == (NCOL, NLEV)
    clear_on = on.solve_columns(**inp, o3_top_vmr=o3_top)
    np.testing.assert_allclose(fused.sw_flux_up_toa_clr,
                               clear_on.sw_flux_up[:, 0], rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(fused.lw_flux_up_toa_clr,
                               clear_on.lw_flux_up[:, 0], rtol=1e-10, atol=1e-9)
    clear_off = off.solve_columns(**inp)
    assert not np.allclose(np.asarray(fused.lw_flux_up_toa_clr),
                           np.asarray(clear_off.lw_flux_up[:, 0]), rtol=1e-6)


def test_mcica_model_layer_mask_is_identical_with_overhead_on_or_off(
        monkeypatch):
    """GLM (fu/halo merge): prepending the cloud-free overhead row must not
    shift any McICA draw.  The generator is called on the MODEL layers with
    the same (ncol, nlev) cloud fraction and the same per-column shift with
    the layer on or off, so every g-point's model-layer subcolumn is
    bit-identical.  Control: drawing on nlev+1 layers (cloud-free top row)
    and dropping that row gives DIFFERENT model-layer masks (the stratified
    table and the per-layer offsets depend on nlev and the layer index)."""
    import legoesm.atmosphere.physics.clouds.subcolumns as sub
    orig = sub.generate_subcolumns
    calls = {}

    def spy(cf, n_sub, shift=None, *, width):
        mask = orig(cf, n_sub, shift=shift, width=width)
        calls.setdefault(spy.tag, []).append(
            (np.asarray(cf), None if shift is None else np.asarray(shift),
             np.asarray(mask)))
        return mask

    monkeypatch.setattr(sub, "generate_subcolumns", spy)
    inp = _inputs()
    cf = jnp.zeros((NCOL, NLEV)).at[:, 2:7].set(
        jnp.array([0.3, 0.6, 0.45, 0.8, 0.2]))
    liq = jnp.zeros((NCOL, NLEV)).at[:, 2:7].set(0.05)
    ice = jnp.zeros((NCOL, NLEV)).at[:, 2:4].set(0.01)
    for tag, ov in (("off", False), ("on", True)):
        spy.tag = tag
        RRTMGP.from_legoesm_config(
            RRTMGPConfig(overhead_layer=ov, include_clouds=True)).solve_columns(
            **inp, o3_top_vmr=jnp.full((NCOL,), 3e-6), cloud_path_liq=liq,
            cloud_path_ice=ice, mcica_cloud_fraction=cf, mcica_mask_width=0.0)
    assert len(calls["off"]) == len(calls["on"]) == 2          # LW + SW
    for (cf0, s0, m0), (cf1, s1, m1) in zip(calls["off"], calls["on"]):
        assert cf0.shape == cf1.shape == (NCOL, NLEV)
        np.testing.assert_array_equal(cf0, cf1)
        np.testing.assert_array_equal(s0, s1)
        np.testing.assert_array_equal(m0, m1)                   # bit-identical
        # control: the nlev+1 draw with the top row dropped is NOT the same
        cf_pad = jnp.concatenate([jnp.zeros((NCOL, 1)), jnp.asarray(cf0)], 1)
        m_pad = np.asarray(orig(cf_pad, m0.shape[0], shift=jnp.asarray(s0), width=0.0))
        assert not np.array_equal(m_pad[:, :, 1:], m0)


def test_absorbed_above_top_is_the_discarded_convergence(solvers):
    """The exported sink equals, per column and per band, (lid net - surface
    net) minus the applied model-layer heating -- the energy that entered the
    reported TOA but never the column -- and is exactly zero with the layer
    off.  Shown failing if the export reads the wrong faces."""
    from legoesm.atmosphere.physics.radiation.rrtmgp import constants as C
    off, on = solvers
    inp = _inputs()
    r0 = off.solve_columns(**inp)
    r1 = on.solve_columns(**inp, o3_top_vmr=jnp.full((NCOL,), 3e-6))
    dp = np.asarray(inp["p_half"][:, 1:] - inp["p_half"][:, :-1])

    def gap(up, dn, hr):
        net = np.asarray(dn - up)
        return net[:, 0] - net[:, -1] - (np.asarray(hr) * dp).sum(1) * C.CP_D / C.G
    g_sw = gap(r1.sw_flux_up, r1.sw_flux_down, r1.sw_heating_rate)
    g_lw = gap(r1.lw_flux_up, r1.lw_flux_down, r1.lw_heating_rate)
    np.testing.assert_allclose(np.asarray(r1.sw_absorbed_above_top), g_sw,
                               rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(np.asarray(r1.lw_absorbed_above_top), g_lw,
                               rtol=1e-10, atol=1e-9)
    assert np.all(np.asarray(r1.sw_absorbed_above_top) > 0.0)
    np.testing.assert_array_equal(np.asarray(r0.sw_absorbed_above_top), 0.0)
    np.testing.assert_array_equal(np.asarray(r0.lw_absorbed_above_top), 0.0)
