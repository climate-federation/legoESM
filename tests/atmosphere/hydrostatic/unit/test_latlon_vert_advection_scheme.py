"""Lat-lon ``vert_advection_scheme`` of the shared-core ``sb81_theta`` form.

The lat-lon plug-ins used to hard-code the upwind theta transport; the field
threads the conservative Simmons-Burridge form ("sb", hybrid only), as
``MPASPrimitiveEquationConfig.vert_advection_scheme`` does on the ico lane.
Budget: global-mean temperature per model level.  At linear order in a wave
amplitude over a horizontally uniform background, every vertical-transport
term is linear in the mass flux, whose global level mean is zero, so the
level means cancel at that order; the first-order upwind form instead drifts
them linearly in the amplitude (|F|-weighted mean).  Needs JAX_ENABLE_X64=1.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

_x64 = pytest.mark.skipif(not jax.config.jax_enable_x64,
                          reason="fp64 tolerances: needs JAX_ENABLE_X64=1")


def _gw31_level_mean_drift(scheme, monkeypatch, n_steps=300):
    """max_k |global-mean T_k(t) - T_k(0)| [K] of DCMIP 2012 3-1 on an 18x36
    small-planet grid with the sb81_theta form, ``n_steps`` of 1.6 s."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel,
        hydrostatic_to_cgrid)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import make_dcmip2012_gw31_levels
    from legoesm.atmosphere.idealized.dcmip2012 import gravity_wave_3_1 as gw

    # small bell (0.01 K): near the linear regime, where the conservative
    # form's level means cancel and the upwind |F| bias dominates
    monkeypatch.setattr(gw, "DELTA_THETA", 0.01)
    grid = create_latlon_grid(18, 36, radius=gw.small_planet_radius(),
                              omega=0.0)
    sigma = make_dcmip2012_gw31_levels()
    cfg = CGridLatLonPrimitiveEquationConfig(
        A_h=0.0, fix_mass=True, anchor_mass_to_initial=True,
        use_polar_filter=True, vertical_form="sb81_theta",
        vert_advection_scheme=scheme)
    dt = 1.6
    model = CGridLatLonPrimitiveEquationModel(grid, sigma, cfg, dt=dt)
    s = hydrostatic_to_cgrid(gw.gravity_wave_init_latlon(grid, sigma), grid)
    w = np.asarray(grid.area) / np.asarray(grid.area).sum()
    mean0 = np.einsum("ij,ijk->k", w, np.asarray(s.T))
    for _ in range(n_steps):
        s = model.step(s, dt)
    assert np.all(np.isfinite(np.asarray(s.T)))
    return float(np.abs(np.einsum("ij,ijk->k", w, np.asarray(s.T))
                        - mean0).max())


@_x64
def test_sb_holds_the_level_means_where_upwind_drifts(monkeypatch):
    """0.01 K bell, 480 s.  Measured (fp64 CPU): "sb" 9.6e-9 K (the finite-
    amplitude residual), "upwind" (the old hard-coded lat-lon transport)
    7.3e-6 K.  Fails if the field is not threaded (both arms run upwind)."""
    up = _gw31_level_mean_drift("upwind", monkeypatch)
    sb = _gw31_level_mean_drift("sb", monkeypatch)
    print(f"level-mean drift: upwind {up:.3e} K, sb {sb:.3e} K")
    assert sb < 1e-7
    assert up > 2e-6
    assert up > 100.0 * sb


def test_scheme_reaches_the_operators():
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig as Cfg)
    from legoesm.grids.latlon import create_latlon_grid
    grid = create_latlon_grid(8, 16)
    # user decision 2026-11-26: the default is no longer the upwind donor cell
    assert Cfg().vert_advection_scheme == "auto"
    for scheme in ("upwind", "sb"):
        ops = g.latlon_pe_operators(
            grid, Cfg(vertical_form="sb81_theta", vert_advection_scheme=scheme),
            {}, 600.0)
        assert ops.vert_scheme == scheme


@pytest.mark.parametrize("scheme, form, hybrid, match", [
    ("van_leer", "sb81_theta", True, "unknown"),
    ("ppm", "sb81_theta", True, "unknown"),
    ("sb", "legacy", False, "acts only"),
    ("sb", "as83", True, "acts only"),
    ("sb", "as83_logmean", True, "acts only"),
    ("sb", "sb81_theta", False, "acts only"),
])
def test_guard_refuses_inert_or_unknown(scheme, form, hybrid, match):
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    with pytest.raises(ValueError, match=match):
        g._check_latlon_vert_scheme(scheme, form, hybrid)


@pytest.mark.parametrize("scheme, form, hybrid", [
    ("upwind", "legacy", True), ("upwind", "legacy", False),
    ("upwind", "sb81_theta", False), ("upwind", "as83", True),
    ("sb", "sb81_theta", True), ("sb", "legacy", True), ("sb", "legacy", None),
    ("auto", "legacy", True), ("auto", "legacy", False), ("auto", "as83", True),
    ("auto", "sb81_theta", False),
])
def test_guard_accepts(scheme, form, hybrid):
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    g._check_latlon_vert_scheme(scheme, form, hybrid)


def test_tendency_entry_runs_the_guard():
    """The model's tendency entry refuses "sb" on the sigma lane (it would
    run the upwind transport silently)."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig as Cfg,
        CGridLatLonHydrostaticState)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    import jax.numpy as jnp
    grid = create_latlon_grid(8, 16)
    sigma = create_sigma_coordinate(10)
    st = CGridLatLonHydrostaticState(
        u=jnp.zeros((8, 17, 10)), v=jnp.zeros((9, 16, 10)),
        T=jnp.full((8, 16, 10), 250.0), p_s=jnp.full((8, 16), 1e5),
        phis=jnp.zeros((8, 16)))
    with pytest.raises(ValueError, match="acts only"):
        g.cgrid_latlon_pe_tendencies(
            st, grid, sigma, Cfg(vert_advection_scheme="sb"))


def test_operator_factory_refuses_inert_sb():
    """The factory path (no tendency entry) refuses "sb" on the forms that
    ignore it."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig as Cfg)
    from legoesm.grids.latlon import create_latlon_grid
    grid = create_latlon_grid(8, 16)
    for form in ("as83", "as83_logmean"):
        with pytest.raises(ValueError, match="acts only"):
            g.latlon_pe_operators(
                grid, Cfg(vertical_form=form, vert_advection_scheme="sb"),
                {}, 600.0)


def test_shared_core_refuses_sb_on_sigma():
    """sigma: the factory cannot see the coordinate; the shared core's
    vertical operator refuses "sb" itself."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig as Cfg)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_latlon_grid(8, 16)
    sigma = create_sigma_coordinate(5)
    ops = g.latlon_pe_operators(
        grid, Cfg(vertical_form="sb81_theta", vert_advection_scheme="sb"),
        {}, 600.0)
    vel = (jnp.zeros((8, 17, 5)), jnp.zeros((9, 16, 5)))
    with pytest.raises(ValueError, match="sb"):
        g.primitive_equation_tendencies(
            jnp.full((8, 16, 5), 250.0), vel, jnp.full((8, 16), 1e5),
            jnp.zeros((8, 16)), sigma, ops)


@_x64
def test_sb_changes_theta_transport_only():
    """Hybrid lat-lon: "sb" changes the vertical temperature term and leaves
    the vertical momentum advection (upwind on hybrid, as on the ico lane)
    bit-identical, on a sheared, divergent, horizontally varying state."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig as Cfg)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import make_dcmip2012_gw31_levels
    grid = create_latlon_grid(8, 16)
    sigma = make_dcmip2012_gw31_levels()
    rng = np.random.default_rng(0)
    k = jnp.arange(10.0)
    u = 10.0 + 2.0 * k + jnp.asarray(rng.normal(size=(8, 17, 10)))
    v = jnp.asarray(rng.normal(size=(9, 16, 10))).at[0].set(0.0).at[-1].set(0.0)
    T = 230.0 + 6.0 * k + jnp.asarray(rng.normal(size=(8, 16, 10)))
    ps = 1e5 + 300.0 * jnp.asarray(rng.normal(size=(8, 16)))
    out = {}
    for scheme in ("upwind", "sb"):
        ops = g.latlon_pe_operators(
            grid, Cfg(vertical_form="sb81_theta", vert_advection_scheme=scheme),
            {}, 600.0)
        *_, ctx = g.primitive_equation_tendencies(
            T, (u, v), ps, jnp.zeros((8, 16)), sigma, ops)
        out[scheme] = ctx["terms"]
    for a, b in zip(out["upwind"]["vert_mom"], out["sb"]["vert_mom"]):
        assert float(jnp.abs(a).max()) > 0.0
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for s in ("upwind", "sb"):
        assert np.all(np.isfinite(np.asarray(out[s]["vert_T"])))
    assert not np.allclose(np.asarray(out["upwind"]["vert_T"]),
                           np.asarray(out["sb"]["vert_T"]))


# --- user decision 2026-11-26: lat-lon hybrid runs default to centred SB T ---

def _sheared_state(nlev=10):
    """A sheared, divergent, horizontally varying hybrid state (8x16)."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonHydrostaticState)
    rng = np.random.default_rng(1)
    k = jnp.arange(float(nlev))
    return CGridLatLonHydrostaticState(
        u=10.0 + 2.0 * k + jnp.asarray(rng.normal(size=(8, 17, nlev))),
        v=jnp.asarray(rng.normal(size=(9, 16, nlev))).at[0].set(0.0).at[-1].set(0.0),
        T=230.0 + 6.0 * k + jnp.asarray(rng.normal(size=(8, 16, nlev))),
        p_s=1e5 + 300.0 * jnp.asarray(rng.normal(size=(8, 16))),
        phis=jnp.zeros((8, 16)))


@pytest.mark.parametrize("form", ["legacy", "sb81_theta"])
def test_default_is_centred_sb_on_hybrid(form):
    """Fails if the lat-lon hybrid default reverts to the upwind T transport:
    the default config's tendencies equal explicit "sb" bit for bit and differ
    from explicit "upwind" (the opt-out).  Momentum and p_s are unchanged by
    the scheme (only the T transport moves)."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig as Cfg)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import make_dcmip2012_gw31_levels
    grid = create_latlon_grid(8, 16)
    sigma = make_dcmip2012_gw31_levels()
    st = _sheared_state()
    out = {s: g.cgrid_latlon_pe_tendencies(
               st, grid, sigma, Cfg(vertical_form=form, vert_advection_scheme=s),
               dt=600.0)
           for s in ("auto", "sb", "upwind")}
    assert Cfg().vert_advection_scheme == "auto"
    assert g.resolve_latlon_vert_scheme("auto", form, True) == "sb"
    for o in out.values():
        assert all(np.all(np.isfinite(np.asarray(x))) for x in o[:4])
    for a, b in zip(out["auto"][:4], out["sb"][:4]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for i in (0, 1, 3):   # du, dv, dps: the T transport does not feed them
        np.testing.assert_array_equal(np.asarray(out["sb"][i]),
                                      np.asarray(out["upwind"][i]))
    assert not np.allclose(np.asarray(out["sb"][2]), np.asarray(out["upwind"][2]))


def test_default_stays_upwind_on_sigma():
    """Sigma (no centred sigma transport on lat-lon; the ico lane's sigma
    setting): "auto" is the upwind donor cell, bit for bit."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig as Cfg)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_latlon_grid(8, 16)
    sigma = create_sigma_coordinate(10)
    st = _sheared_state()
    for form in ("legacy", "sb81_theta"):
        a = g.cgrid_latlon_pe_tendencies(st, grid, sigma, Cfg(vertical_form=form),
                                         dt=600.0)
        b = g.cgrid_latlon_pe_tendencies(
            st, grid, sigma, Cfg(vertical_form=form, vert_advection_scheme="upwind"),
            dt=600.0)
        for x, y in zip(a[:4], b[:4]):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_factory_auto_resolves_in_the_shared_core():
    """A direct factory caller with the "auto" default gets the coordinate's
    scheme from the shared core (sb on hybrid), not an unknown-scheme error."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as g
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig as Cfg)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import make_dcmip2012_gw31_levels
    grid = create_latlon_grid(8, 16)
    sigma = make_dcmip2012_gw31_levels()
    st = _sheared_state()
    terms = {}
    for s in ("auto", "sb"):
        ops = g.latlon_pe_operators(grid, Cfg(vertical_form="sb81_theta",
                                              vert_advection_scheme=s), {}, 600.0)
        *_, ctx = g.primitive_equation_tendencies(
            st.T, (st.u, st.v), st.p_s, st.phis, sigma, ops)
        terms[s] = np.asarray(ctx["terms"]["vert_T"])
    np.testing.assert_array_equal(terms["auto"], terms["sb"])


@_x64
def test_legacy_sb_conserves_column_dp_weighted_vertical_transport():
    """Budget of the legacy-form T vertical transport (hybrid): the centred SB
    term plus T times the layer mass-flux convergence is a flux divergence, so
    its dp-weighted column sum vanishes to round-off (the property the upwind
    advective form lacks).  Checked on the shared helper the legacy body now
    calls, on a random column state."""
    import jax.numpy as jnp
    from legoesm.grids.vertical import (
        dp_from_hybrid, make_dcmip2012_gw31_levels, vertical_advection_hybrid,
        vertical_advection_hybrid_sb)
    coord = make_dcmip2012_gw31_levels()
    rng = np.random.default_rng(2)
    nlev = 10
    T = jnp.asarray(250.0 + 5.0 * rng.normal(size=(4, nlev)))
    ps = jnp.asarray(1e5 + 500.0 * rng.normal(size=(4,)))
    F = jnp.pad(jnp.asarray(rng.normal(size=(4, nlev - 1))), ((0, 0), (1, 1)))
    dp = dp_from_hybrid(coord, ps)
    resid = {}
    for name, op in (("sb", vertical_advection_hybrid_sb),
                     ("upwind", vertical_advection_hybrid)):
        adv = op(T, F, ps, coord)
        resid[name] = float(jnp.abs(jnp.sum(dp * adv - T * jnp.diff(F, axis=-1),
                                            axis=-1)).max())
    scale = float(jnp.abs(T * jnp.diff(F, axis=-1)).sum(axis=-1).max())
    assert resid["sb"] < 1e-12 * scale
    assert resid["upwind"] > 1e-3 * scale
