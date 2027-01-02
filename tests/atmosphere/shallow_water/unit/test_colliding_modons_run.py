"""Colliding-modons SW test case (issue #521) — short prognostic runs.

Complements ``test_colliding_modons_ic.py`` (centred + lat-lon IC fields) by
short non-rotating integrations (mass conservation, boundedness, modon evolution).

Sci test: the mass-conservation and wind-antisymmetry tolerances require
float64, so the module is skipped under the default float32 backend (run via
``JAX_ENABLE_X64=1``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

if not jax.config.read("jax_enable_x64"):
    pytest.skip(
        "colliding-modons prognostic test needs float64 (JAX_ENABLE_X64=1)",
        allow_module_level=True,
    )


from legoesm.atmosphere.idealized.colliding_modons import (
    _MODON_H0,
    _MODON_UMAX,
    _modon_winds_geo,
)


@pytest.fixture
def fp64_policy():
    """Pin the legoESM precision policy to fp64 for mass-conservation pins.

    ``JAX_ENABLE_X64`` alone does not change the model compute dtype — the
    step casts through the ACTIVE PrecisionPolicy, and the anchored mass
    fixer's per-step correction rounds to the state dtype, capping fp32
    relative conservation at ~1e-7 (the 1e-10 pins here need fp64).
    Restored after the test so no policy leaks across the session.
    """
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# ---------------------------------------------------------------------------
# Lat-lon wiring (#521 follow-up): non-rotating C-grid run.  The catalog
# gate (all four grids registered) lives in the NON-x64-gated
# tests/unit/test_matrix_modon_catalog.py so default fp32 CI runs it
# (codex 2026-07-03 Medium).
# ---------------------------------------------------------------------------


def test_latlon_coriolis_derives_from_grid_omega(fp64_policy):
    """``absolute_vorticity_coriolis`` must take the rotation rate from
    the GRID: an ``omega=0`` grid yields a Coriolis-free cross term.

    Regression pin for the codex 2026-07-03 HIGH: the planetary
    vorticity was hardcoded ``2*constants.Omega``, so the lat-lon
    colliding-modons path silently kept rotating despite the omega=0
    grid.  For uniform zonal flow (v = 0) the v-acceleration is
    ``-eta * u``: with omega=0 only the metric relative vorticity
    ``u*tan(lat)/R`` remains (~1.5% of f at 45 deg), while the rotating
    grid is f-dominated — a >20x separation the hardcoded version
    collapses to equality.
    """
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        absolute_vorticity_coriolis,
    )
    from legoesm.grids.latlon import create_latlon_grid

    n_lat, n_lon = 24, 48
    g0 = create_latlon_grid(n_lat, n_lon, omega=0.0)
    g_earth = create_latlon_grid(n_lat, n_lon)
    assert float(jnp.max(jnp.abs(g0.f))) == 0.0

    u = jnp.full((n_lat, n_lon + 1), 10.0)
    v = jnp.zeros((n_lat + 1, n_lon))
    _, cv0 = absolute_vorticity_coriolis(u, v, g0)
    _, cv_e = absolute_vorticity_coriolis(u, v, g_earth)

    m0 = float(jnp.max(jnp.abs(cv0)))
    m_e = float(jnp.max(jnp.abs(cv_e)))
    assert m_e > 0.0
    # Hardcoded-Omega regression collapses these to identical fields.
    assert not np.allclose(np.asarray(cv0), np.asarray(cv_e))
    # omega=0 leaves only the metric relative-vorticity contribution
    # (max ~ u*tan(lat_top)/R at the 86-deg top row = ~8% of the
    # f-dominated rotating value; the regression gives ratio 1.0).
    assert m0 < 0.15 * m_e


def test_latlon_nonrotating_run_stable_and_conserves_mass(fp64_policy):
    """Short prognostic latlon C-grid modons run: non-rotating grid (f=0),
    finite fields, area-weighted mass conserved, and the flow stays
    equator-centred (winds do not blow up)."""
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        CGridLatLonShallowWaterConfig,
        CGridLatLonShallowWaterModel,
        CGridLatLonShallowWaterState,
    )
    from legoesm.grids.latlon import create_latlon_grid

    from legoesm.atmosphere.idealized.colliding_modons import (
        _MODON_UMAX,
        _modon_winds_geo,
        colliding_modons_latlon,
    )

    grid = create_latlon_grid(24, 48, omega=0.0)
    cm = colliding_modons_latlon(grid)
    R = grid.radius
    lon_f = jnp.concatenate([grid.lon - 0.5 * grid.dlon,
                             (grid.lon - 0.5 * grid.dlon)[0:1] + 2 * jnp.pi])
    u_face, _ = _modon_winds_geo(lon_f[None, :], grid.lat[:, None], R)
    lat_f = jnp.linspace(-0.5 * jnp.pi, 0.5 * jnp.pi, grid.n_lat + 1)
    _, v_face = _modon_winds_geo(grid.lon[None, :], lat_f[:, None], R)
    state = CGridLatLonShallowWaterState(
        h=cm.h.data, u=u_face, v=v_face, h_s=jnp.zeros_like(cm.h.data))

    model = CGridLatLonShallowWaterModel(
        grid, CGridLatLonShallowWaterConfig(A_h=1e5,
                                            anchor_mass_to_initial=True),
        dt=120.0)
    # f64 accumulation for the mass pins (same rationale as the MPAS test:
    # policy/cache-dependent f32 geometry makes an f32 sum read as drift).
    def _mass(st):
        return float(jnp.sum(st.h.astype(jnp.float64)
                             * grid.area.astype(jnp.float64)))

    mass0 = _mass(state)
    s = state
    for _ in range(30):
        s = model.step(s, 120.0)
    assert bool(jnp.all(jnp.isfinite(s.h)))
    assert bool(jnp.all(jnp.isfinite(s.u)))
    mass1 = _mass(s)
    assert abs(mass1 - mass0) / mass0 < 1e-10
    # Winds bounded: no instability spike beyond ~2x the initial jet.
    assert float(jnp.max(jnp.abs(s.u))) < 2.0 * _MODON_UMAX


# ---------------------------------------------------------------------------
# MPAS + spectral wiring (#521 all-grid standard case): non-rotating runs
# ---------------------------------------------------------------------------

def test_mpas_nonrotating_run_stable_and_conserves_mass(fp64_policy):
    """Short prognostic MPAS modons run on an omega=0 Voronoi mesh:
    Coriolis identically zero, finite fields, mass conserved, winds
    bounded."""
    from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
        MPASShallowWaterConfig,
        MPASShallowWaterModel,
    )
    from legoesm.grids.voronoi import create_voronoi_mesh

    from legoesm.atmosphere.idealized.colliding_modons import (
        _MODON_UMAX,
        colliding_modons_mpas,
    )

    mesh = create_voronoi_mesh(3, omega=0.0)   # 642 cells: fast CI size
    assert float(jnp.max(jnp.abs(mesh.fVertex))) == 0.0
    assert float(jnp.max(jnp.abs(mesh.fEdge))) == 0.0

    state = colliding_modons_mpas(mesh)
    assert float(jnp.max(jnp.abs(state.u.data))) <= _MODON_UMAX + 1e-6

    model = MPASShallowWaterModel(
        mesh, MPASShallowWaterConfig(anchor_mass_to_initial=True))

    # Mass diagnostics MUST accumulate in f64: the mesh cache can serve
    # f32 geometry (built under the default policy), and an f32
    # sum(h*area) carries ~3e-8 relative rounding — which then reads as
    # fake "drift" against the f64 post-step sum.  The model itself
    # conserves to ~1e-16 (fixer accumulates in the f64 budget dtype).
    def _mass(st):
        return float(jnp.sum(st.h.data.astype(jnp.float64)
                             * mesh.areaCell.astype(jnp.float64)))

    mass0 = _mass(state)
    s = state
    step = jax.jit(lambda st: model.step(st, 300.0))
    for _ in range(30):
        s = step(s)
    jax.block_until_ready(s.h.data)

    assert bool(jnp.all(jnp.isfinite(s.h.data)))
    assert bool(jnp.all(jnp.isfinite(s.u.data)))
    mass1 = _mass(s)
    assert abs(mass1 - mass0) / mass0 < 1e-10
    assert float(jnp.max(jnp.abs(s.u.data))) < 2.0 * _MODON_UMAX
    assert float(jnp.min(s.h.data)) > 0.0


def test_spectral_nonrotating_run_stable_and_conserves_mass(fp64_policy):
    """Short prognostic spectral modons run on an omega=0 Gaussian grid:
    f = 0, finite spectral state, mean geopotential (mass) conserved,
    physical winds bounded."""
    from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
        SpectralShallowWaterModel,
        SpectralSWConfig,
    )
    from legoesm.grids.gaussian import (
        create_gaussian_grid,
        sh_synthesis,
        uv_from_vordiv,
    )

    from legoesm import constants
    from legoesm.atmosphere.idealized.colliding_modons import (
        _MODON_H0,
        _MODON_UMAX,
        colliding_modons_spectral,
    )

    grid = create_gaussian_grid(21, omega=0.0)
    assert float(jnp.max(jnp.abs(grid.f))) == 0.0

    model = SpectralShallowWaterModel(
        grid, SpectralSWConfig(spectral_filter_order=8))
    state = model.filter_initial_state(colliding_modons_spectral(grid))

    def _mean_h(st):
        phi = sh_synthesis(grid, st.phi_hat.data)
        w = grid.grid_area / jnp.sum(grid.grid_area)
        return float(jnp.sum(phi * w) / constants.g)

    h_bar0 = _mean_h(state)
    assert h_bar0 == pytest.approx(_MODON_H0, rel=1e-6)

    s = state
    step = jax.jit(lambda st: model.step(st, 300.0))
    for _ in range(30):
        s = step(s)
    jax.block_until_ready(s.phi_hat.data)

    assert bool(jnp.all(jnp.isfinite(s.phi_hat.data)))
    assert bool(jnp.all(jnp.isfinite(s.vor_hat.data)))
    assert abs(_mean_h(s) / h_bar0 - 1.0) < 1e-10
    u_cos, v_cos = uv_from_vordiv(grid, s.vor_hat.data, s.div_hat.data)
    cos2d = grid.cos_lat[:, None]
    ws = jnp.sqrt((u_cos / cos2d) ** 2 + (v_cos / cos2d) ** 2)
    assert float(jnp.max(ws)) < 2.0 * _MODON_UMAX
