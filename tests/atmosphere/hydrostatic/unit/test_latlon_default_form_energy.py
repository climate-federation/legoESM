"""The lat-lon C-grid PE core's DEFAULT vertical form conserves total energy.

User directive 2026-11-28: the undamped core must never lose or gain energy.
The default ``CGridLatLonPrimitiveEquationConfig.vertical_form`` is the
Arakawa-Suarez form, whose semi-discrete total energy

    E = sum_c A_c [ sum_k (c_pd T_k + K_k) dp_k / g + phis p_s / g ],

K the face-weighted (TRiSK) kinetic energy (the matrix's lat-lon energy), is
conserved to round-off on a hybrid coordinate (constant lid) for ANY state.
The legacy form leaks (measured, undamped 72x144, 2 d): the upwind vertical T
transport on sigma, the upwind vertical momentum transport, and over terrain
the advective horizontal T transport and the cell-averaged
kappa T v.grad(ln p) conversion.  Sigma runs the same form on the A = 0 hybrid
view; its lid p_top = sigma_top p_s moves, and the identity closes to
round-off with the lid work as an explicit boundary term
(``grids.vertical.as83_lid_energy_flux``).  Each budget test fails with the
default reverted to ``"legacy"``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64,
                                reason="energy identity needs JAX_ENABLE_X64=1")


@pytest.fixture(autouse=True)
def _fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _setup(case, coord_kind, seed=7):
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as pl
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate, standard_hybrid_levels
    grid = create_latlon_grid(24, 48)
    coord = create_sigma_coordinate(20) if coord_kind == "sigma" else standard_hybrid_levels(20)
    if case == "jw":
        from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_latlon
        s = baroclinic_wave_init_latlon(grid, coord)
    else:
        from legoesm.atmosphere.idealized.dcmip2008.mountain_rossby_5_0 import mountain_rossby_init_latlon
        s = mountain_rossby_init_latlon(grid, coord)
    s = pl.hydrostatic_to_cgrid(s, grid)
    r = np.random.RandomState(seed)
    u = s.u + jnp.asarray(r.randn(*s.u.shape))
    u = u.at[:, -1].set(u[:, 0])                       # periodic duplicate face
    v = (s.v + jnp.asarray(r.randn(*s.v.shape))).at[0].set(0.0).at[-1].set(0.0)
    s = s._replace(u=u, v=v, T=s.T + jnp.asarray(r.randn(*s.T.shape)),
                   p_s=s.p_s + 100.0 * jnp.asarray(r.randn(*s.p_s.shape)), tracers={})
    return pl, grid, coord, s


def _rates(case, coord_kind, cfg, dtype=jnp.float64):
    """(dE/dt [W], gross [W], lid work [W], local [W]) of the core's tendency
    at the noisy state, the state and tendency in ``dtype`` and the energy in
    fp64; ``local`` = sum |c_p dT/dt dp| / g over cells and levels (the scale
    the cancelling transports carry, i.e. the round-off reference)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies, latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.core.conservation import dycore_column_energy
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    pl, grid, coord, s = _setup(case, coord_kind)
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid, latlon_sw_grid_operators(grid))
    area = jnp.asarray(grid.area)

    def E(u, v, T, ps):
        ph = coord.pressure_at_half(ps)
        ke = latlon_trisk_kinetic_energy(u, v, l_u * d_u, l_v * d_v, area)
        return jnp.sum(area * dycore_column_energy(T, ke, ph[..., 1:] - ph[..., :-1],
                                                   s.phis, ps))

    from legoesm.grids.vertical import as83_lid_energy_flux
    s = jax.tree.map(lambda x: x.astype(dtype), s)
    du, dv, dT, dps, _ = cgrid_latlon_pe_tendencies(s, grid, coord, cfg, dt=600.0)
    f64 = lambda xs: tuple(jnp.asarray(x, jnp.float64) for x in xs)
    prim, tan = f64((s.u, s.v, s.T, s.p_s)), f64((du, dv, dT, dps))
    total = float(jax.jvp(E, prim, tan)[1])
    z = [jnp.zeros_like(x) for x in prim]
    # gross: the enthalpy and kinetic-energy work of the tendency, separately
    gross = (abs(float(jax.jvp(E, prim, (z[0], z[1], tan[2], z[3]))[1]))
             + abs(float(jax.jvp(E, prim, (tan[0], tan[1], z[2], z[3]))[1])))
    lid = float(jnp.sum(area * as83_lid_energy_flux(
        coord, prim[2], prim[3], jnp.asarray(s.phis, jnp.float64), tan[3])))
    from legoesm import constants
    ph = coord.pressure_at_half(prim[3])
    local = float(jnp.sum(area[..., None] * jnp.abs(
        constants.c_pd * tan[2] * (ph[..., 1:] - ph[..., :-1])))) / constants.g
    return total, gross, lid, local


def _default_cfg():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig)
    return CGridLatLonPrimitiveEquationConfig(fix_mass=False, zero_mean_ps_tendency=False)


def test_default_form_is_arakawa_suarez():
    """The model default ("auto") resolves to as83; an explicit legacy-form
    T transport keeps legacy (direct-API back-compat); explicit as83 with an
    explicit "upwind" is refused as inert."""
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as pl
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies, resolve_latlon_vertical_form)
    cfg = _default_cfg()
    assert cfg.vertical_form == "auto"
    assert resolve_latlon_vertical_form(cfg) == "as83"
    for sch in ("sb", "upwind"):
        assert resolve_latlon_vertical_form(cfg._replace(vert_advection_scheme=sch)) == "legacy"
    grid, coord, s = _small_state("hybrid")
    assert pl.CGridLatLonPrimitiveEquationModel(grid, coord, cfg).config.vertical_form == "as83"
    m = pl.CGridLatLonPrimitiveEquationModel(
        grid, coord, cfg._replace(vert_advection_scheme="upwind"))
    assert m.config.vertical_form == "legacy"
    with pytest.raises(ValueError, match="inert"):
        cgrid_latlon_pe_tendencies(s, grid, coord, cfg._replace(
            vertical_form="as83", vert_advection_scheme="upwind"))


@pytest.mark.parametrize("case", ["jw", "mountain"])
def test_default_form_conserves_energy_hybrid(case):
    """Constant lid: the default core's dE/dt is round-off of its gross work
    (legacy: 1e-3..1e-2 of it)."""
    total, gross, lid, _ = _rates(case, "hybrid", _default_cfg())
    leg, _, _, _ = _rates(case, "hybrid", _default_cfg()._replace(vertical_form="legacy"))
    print(f"\n{case} hybrid: default {total / gross:.3e}, legacy {leg / gross:.3e} of gross")
    assert lid == 0.0                       # fixed lid: B_top = 0 exactly
    assert abs(total) < 1e-12 * gross


@pytest.mark.parametrize("case", ["jw", "mountain"])
def test_default_form_sigma_budget_closes_with_lid_work(case):
    """Sigma (moving lid p_top = sigma_top p_s): dE/dt equals the lid work
    ``sum area * as83_lid_energy_flux`` to round-off of the gross work; the
    lid term itself is resolved (non-vacuity) and the legacy form misses the
    same budget by orders of magnitude more."""
    total, gross, lid, _ = _rates(case, "sigma", _default_cfg())
    leg, _, leg_lid, _ = _rates(case, "sigma", _default_cfg()._replace(vertical_form="legacy"))
    print(f"\n{case} sigma: dE/dt {total / gross:.3e}, lid {lid / gross:.3e}, "
          f"residual {(total - lid) / gross:.3e}; legacy residual "
          f"{(leg - leg_lid) / gross:.3e} of gross")
    assert abs(lid) > 1e3 * abs(total - lid)
    assert abs(total - lid) < 1e-12 * gross
    assert abs(leg - leg_lid) > 1e3 * abs(total - lid)


@pytest.mark.parametrize("coord_kind", ["hybrid", "sigma"])
def test_default_form_budget_closes_in_fp32(coord_kind):
    """fp32 state, grid, coordinate and tendency (energy accumulated in
    fp64): the budget residual is fp32 round-off of the cancelling local
    enthalpy transports (measured 1.9e-8 of them on hybrid, below eps32), and
    1e3+ below the legacy leak at the same precision."""
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp32())
    total, gross, lid, local = _rates("jw", coord_kind, _default_cfg(),
                                      dtype=jnp.float32)
    leg, _, leg_lid, _ = _rates("jw", coord_kind,
                                _default_cfg()._replace(vertical_form="legacy"),
                                dtype=jnp.float32)
    eps32 = float(np.finfo(np.float32).eps)
    print(f"\nfp32 jw {coord_kind}: residual {(total - lid) / local:.3e} of local, "
          f"legacy {(leg - leg_lid) / local:.3e} (eps32 {eps32:.1e})")
    assert abs(total - lid) < 10.0 * eps32 * local
    assert abs(leg - leg_lid) > 1e3 * abs(total - lid)


def test_sigma_runs_the_hybrid_view_bit_for_bit():
    """as83 on a SigmaCoordinate == as83 on sigma_as_hybrid of it."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import cgrid_latlon_pe_tendencies
    from legoesm.grids.vertical import sigma_as_hybrid
    pl, grid, coord, s = _setup("jw", "sigma")
    a = cgrid_latlon_pe_tendencies(s, grid, coord, _default_cfg(), dt=600.0)
    b = cgrid_latlon_pe_tendencies(s, grid, sigma_as_hybrid(coord), _default_cfg(), dt=600.0)
    for x, y in zip(a[:4], b[:4]):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_lid_energy_flux_zero_on_fixed_lid_and_sign():
    """``as83_lid_energy_flux``: exactly 0 where B_top = 0; on sigma it has
    the sign of Phi_T dp_s/dt (rising p_s lifts the lid's pressure: the
    overlying air works ON the column)."""
    from legoesm.grids.vertical import (as83_lid_energy_flux,
                                        create_sigma_coordinate,
                                        standard_hybrid_levels)
    T = jnp.full((2, 20), 250.0)
    ps = jnp.full((2,), 1.0e5)
    phis = jnp.zeros((2,))
    dps = jnp.asarray([1.0, -1.0])
    assert np.all(np.asarray(as83_lid_energy_flux(
        standard_hybrid_levels(20), T, ps, phis, dps)) == 0.0)
    f = np.asarray(as83_lid_energy_flux(create_sigma_coordinate(20), T, ps, phis, dps))
    assert f[0] > 0.0 > f[1] and f[0] == -f[1]


def _small_state(coord_kind):
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as pl
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate, standard_hybrid_levels
    grid = create_latlon_grid(8, 16)
    coord = create_sigma_coordinate(6) if coord_kind == "sigma" else standard_hybrid_levels(6)
    r = np.random.RandomState(3)
    nj, ni, nk = 8, 16, 6
    u = jnp.asarray(10.0 + 3.0 * r.randn(nj, ni + 1, nk))
    s = pl.CGridLatLonHydrostaticState(
        u=u.at[:, -1].set(u[:, 0]),
        v=jnp.asarray(3.0 * r.randn(nj + 1, ni, nk)).at[0].set(0.0).at[-1].set(0.0),
        T=jnp.asarray(220.0 + 10.0 * np.arange(nk) + r.randn(nj, ni, nk)),
        p_s=jnp.asarray(1.0e5 + 500.0 * r.randn(nj, ni)),
        phis=jnp.asarray(500.0 * np.abs(r.randn(nj, ni))), tracers={})
    return grid, coord, s


@pytest.mark.parametrize("coord_kind", ["hybrid", "sigma"])
def test_default_form_gradient_matches_finite_differences(coord_kind):
    """jax.grad through the default (AS83) tendency -- Exner, interface theta,
    geopotential, centred vertical theta / momentum transport, TRiSK KE,
    vertex-PV Coriolis -- is finite, non-zero and matches central finite
    differences to second order (``check_grads``)."""
    from jax.test_util import check_grads
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies)
    grid, coord, s = _small_state(coord_kind)
    cfg = _default_cfg()
    w = [jnp.asarray(np.random.RandomState(k).randn(*x.shape))
         for k, x in enumerate((s.u, s.v, s.T, s.p_s))]

    def loss(T, p_s):
        t = cgrid_latlon_pe_tendencies(s._replace(T=T, p_s=p_s), grid, coord, cfg)
        return sum(jnp.sum(wi * ti) for wi, ti in zip(w, t[:4]))

    gT, gps = jax.grad(loss, argnums=(0, 1))(s.T, s.p_s)
    assert np.all(np.isfinite(np.asarray(gT))) and np.all(np.isfinite(np.asarray(gps)))
    assert float(jnp.max(jnp.abs(gT))) > 0.0 and float(jnp.max(jnp.abs(gps))) > 0.0
    check_grads(loss, (s.T, s.p_s), order=2, modes=["rev"], eps=1e-3)


def test_default_form_sigma_keeps_the_sigma_tracer_lane():
    """On sigma the default form integrates the A = 0 hybrid view, but the
    tracers keep the SIGMA lane (codex 2026-11-29 HIGH): at the same state the
    tracer tendency equals the legacy form's sigma upwind transport to
    round-off (same face masses, div(dp v), sigma_dot = F / p_s).  (That
    lane's own tendency-level tracer mass budget is NOT closed -- measured
    5.4e-4 of its gross on this state, a pre-existing property shared by the
    legacy form, reported, not changed here.)"""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies)
    pl, grid, coord, s = _setup("jw", "sigma")
    r = np.random.RandomState(11)
    q = jnp.asarray(1e-3 * (1.0 + 0.5 * r.rand(*s.T.shape)))
    s = s._replace(tracers={"q_v": q})
    cfg = _default_cfg()
    a = cgrid_latlon_pe_tendencies(s, grid, coord, cfg, dt=600.0)
    b = cgrid_latlon_pe_tendencies(s, grid, coord, cfg._replace(vertical_form="legacy"),
                                   dt=600.0)
    dq_a, dq_b = np.asarray(a[4]["q_v"]), np.asarray(b[4]["q_v"])
    assert np.abs(dq_a).max() > 0.0
    np.testing.assert_allclose(dq_a, dq_b, rtol=0.0, atol=1e-12 * np.abs(dq_b).max())


def test_default_form_refuses_meridionally_periodic_topology():
    """The pole-walled AS83 plug-ins refuse a y-periodic / flat topology
    instead of silently using pole constants on an active seam."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies)
    from legoesm.grids.halo_latlon import meridional_periodicity
    grid, coord, s = _small_state("hybrid")
    with meridional_periodicity(True):
        with pytest.raises(ValueError, match="meridionally periodic"):
            cgrid_latlon_pe_tendencies(s, grid, coord, _default_cfg())


def _cc_energy(s, grid, coord):
    """Global energy the as83 dycore fixer targets (TRiSK face-weighted KE,
    the energy the core conserves)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.core.conservation import dycore_column_energy
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid, None)
    A_u, A_v = l_u * d_u, l_v * d_v
    ke = latlon_trisk_kinetic_energy(s.u, s.v, A_u, A_v, jnp.asarray(grid.area))
    ph = coord.pressure_at_half(s.p_s)
    e = dycore_column_energy(s.T, ke, ph[..., 1:] - ph[..., :-1], s.phis, s.p_s)
    return float(jnp.sum(e * jnp.asarray(grid.area)))


def test_energy_fixer_keeps_the_moving_lid_work():
    """With the dycore energy fixer on, a moving-lid (sigma) as83 step ends at
    E(pre) + W (W the window's lid work, ``as83_lid_window_work``), not at
    E(pre): the fixer no longer erases the physical lid exchange (codex
    2026-11-29 HIGH).  Fixed lid (hybrid): W = 0, E(post) = E(pre).  E is the
    energy the as83 core conserves (TRiSK KE): the fixer targets that one,
    not the cell-centre KE (codex 2026-11-29 HIGH, round 3)."""
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as pl
    from legoesm.grids.vertical import as83_lid_window_work
    for kind in ("sigma", "hybrid"):
        _, grid, coord, s = _setup("jw", kind)
        cfg = _default_cfg()._replace(energy_fixer=True)
        model = pl.CGridLatLonPrimitiveEquationModel(grid, coord, cfg, dt=600.0)
        s1, _ = model._step_cgrid(s, 600.0, target_mass=None, physics_fn=None)
        W = float(jnp.sum(jnp.asarray(grid.area) * as83_lid_window_work(
            coord, s.T, s.p_s, s1.T, s1.p_s, s.phis)))
        dE = _cc_energy(s1, grid, coord) - _cc_energy(s, grid, coord)
        E0 = abs(_cc_energy(s, grid, coord))
        print(f"\n{kind}: dE {dE:.6e} J, lid work {W:.6e} J")
        if kind == "hybrid":
            assert W == 0.0 and abs(dE) < 1e-13 * E0
        else:
            assert abs(W) > 1e-12 * E0                # resolved (5e-9 of E here)
            # the fixer's W uses the pre-fix T at the end of the window; the
            # fix itself changes T by a uniform dT, which moves Phi_T by
            # O(dT) only: allow that second-order slack
            assert abs(dE - W) < 1e-6 * abs(W)


def test_default_form_refuses_rich_geometry():
    """The AS83 plug-ins need 1-D regular lat-lon face metrics: a grid with a
    stored 2-D v-face metric is refused instead of silently using column-0
    weights."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies)
    import legoesm.grids.operators_latlon_cgrid as ops
    grid, coord, s = _small_state("hybrid")
    import unittest.mock as um
    with um.patch.object(ops, "reads_stored_vface_metric", lambda g: True):
        with pytest.raises(ValueError, match="stored 2-D metric"):
            cgrid_latlon_pe_tendencies(s, grid, coord, _default_cfg())
