"""Moisture enters the shared hydrostatic PE core's buoyancy (lat-lon + MPAS).

User rule: moisture always enters buoyancy.  CAM-EUL/CAM-FV (Collins et al.
2004, sec. 3.1): the hydrostatic geopotential, the PGF and the omega-alpha
conversion use ``T_v = T (1 + (R_v/R_d - 1) q_v)``; on the Arakawa-Suarez
form ``theta_v = T_v / pi``.

1. ``q_v = 0`` is BITWISE the dry path (every form).
2. A moist anomaly at equal T, at rest with uniform ``p_s``: the momentum
   tendency equals ``-grad(dPhi)`` with ``dPhi`` the geopotential of
   ``T_v - T`` (zero if the T_v term is reverted).
3. The AS83 default keeps its exact energy identity with moisture: the
   semi-discrete ``dE/dt`` (dry ``c_pd T`` enthalpy) is round-off of the gross
   work on a fixed lid, and closes with the moist lid work on sigma.  Fails
   if any one of the three moist conversion pairs is dropped.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.thermo import virtual_temperature

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64,
                                reason="energy identity needs JAX_ENABLE_X64=1")

FORMS = ("as83", "as83_logmean", "sb81_theta", "legacy")


@pytest.fixture(autouse=True)
def _fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _cfg(form):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig)
    return CGridLatLonPrimitiveEquationConfig(
        fix_mass=False, zero_mean_ps_tendency=False, vertical_form=form)


def _setup(coord_kind, seed=7):
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as pl
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate, standard_hybrid_levels
    from legoesm.atmosphere.idealized.dcmip2008.mountain_rossby_5_0 import mountain_rossby_init_latlon
    grid = create_latlon_grid(24, 48)
    coord = (create_sigma_coordinate(20) if coord_kind == "sigma"
             else standard_hybrid_levels(20))
    s = pl.hydrostatic_to_cgrid(mountain_rossby_init_latlon(grid, coord), grid)
    r = np.random.RandomState(seed)
    u = s.u + jnp.asarray(r.randn(*s.u.shape))
    u = u.at[:, -1].set(u[:, 0])
    v = (s.v + jnp.asarray(r.randn(*s.v.shape))).at[0].set(0.0).at[-1].set(0.0)
    s = s._replace(u=u, v=v, T=s.T + jnp.asarray(r.randn(*s.T.shape)),
                   p_s=s.p_s + 100.0 * jnp.asarray(r.randn(*s.p_s.shape)), tracers={})
    lev = jnp.linspace(0.0, 1.0, s.T.shape[-1]) ** 3
    q = (0.018 * jnp.cos(jnp.asarray(grid.lat2d)) ** 2)[..., None] * lev
    q = q * (1.0 + 0.2 * jnp.asarray(r.rand(*s.T.shape)))
    return grid, coord, s, q


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("coord_kind", ["hybrid", "sigma"])
def test_latlon_q0_bitwise_dry(form, coord_kind):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import cgrid_latlon_pe_tendencies
    grid, coord, s, q = _setup(coord_kind)
    a = cgrid_latlon_pe_tendencies(s, grid, coord, _cfg(form), dt=600.0)
    b = cgrid_latlon_pe_tendencies(s._replace(tracers={"q_v": 0.0 * q}),
                                   grid, coord, _cfg(form), dt=600.0)
    for x, y in zip(a[:4], b[:4]):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def _rates(coord_kind, form, q_scale=1.0):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies, latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.core.conservation import dycore_column_energy
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    from legoesm.grids.vertical import as83_lid_energy_flux
    grid, coord, s, q = _setup(coord_kind)
    s = s._replace(tracers={"q_v": q_scale * q})
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid, latlon_sw_grid_operators(grid))
    area = jnp.asarray(grid.area)

    def E(u, v, T, ps):
        ph = coord.pressure_at_half(ps)
        ke = latlon_trisk_kinetic_energy(u, v, l_u * d_u, l_v * d_v, area)
        return jnp.sum(area * dycore_column_energy(T, ke, ph[..., 1:] - ph[..., :-1],
                                                   s.phis, ps))

    du, dv, dT, dps, _ = cgrid_latlon_pe_tendencies(s, grid, coord, _cfg(form), dt=600.0)
    prim, tan = (s.u, s.v, s.T, s.p_s), (du, dv, dT, dps)
    total = float(jax.jvp(E, prim, tan)[1])
    z = [jnp.zeros_like(x) for x in prim]
    gross = (abs(float(jax.jvp(E, prim, (z[0], z[1], tan[2], z[3]))[1]))
             + abs(float(jax.jvp(E, prim, (tan[0], tan[1], z[2], z[3]))[1])))
    # moist lid: the top-interface geopotential of the T_v column
    Tv = virtual_temperature(s.T, q_scale * q)
    lid = float(jnp.sum(area * as83_lid_energy_flux(coord, Tv, s.p_s, s.phis, dps)))
    return total, gross, lid


@pytest.mark.parametrize("form", ["as83", "as83_logmean"])
def test_as83_moist_energy_identity_hybrid(form):
    total, gross, lid = _rates("hybrid", form)
    print(f"\nmoist {form} hybrid: dE/dt {total / gross:.3e} of gross")
    assert lid == 0.0
    assert abs(total) < 1e-12 * gross


def test_as83_moist_energy_identity_sigma_lid():
    total, gross, lid = _rates("sigma", "as83")
    print(f"\nmoist as83 sigma: residual {(total - lid) / gross:.3e} of gross")
    assert abs(lid) > 1e3 * abs(total - lid)
    assert abs(total - lid) < 1e-12 * gross


@pytest.mark.parametrize("form", ["sb81_theta", "legacy", "as83"])
def test_latlon_moist_geopotential_increment(form):
    """At rest, uniform p_s, T horizontally uniform: du/dt, dv/dt of the
    moist state = -grad(Phi(T_v) - Phi(T)) (sb81_theta, sigma: SB81 Phi)."""
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as pl
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import cgrid_latlon_pe_tendencies
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import compute_geopotential, create_sigma_coordinate
    from legoesm.grids.operators_latlon_cgrid import gradient_x_cgrid, gradient_y_cgrid
    grid = create_latlon_grid(24, 48)
    coord = create_sigma_coordinate(10)
    nj, ni, nk = 24, 48, 10
    T = jnp.broadcast_to(jnp.linspace(220.0, 290.0, nk), (nj, ni, nk))
    s = pl.CGridLatLonHydrostaticState(
        u=jnp.zeros((nj, ni + 1, nk)), v=jnp.zeros((nj + 1, ni, nk)), T=T,
        p_s=jnp.full((nj, ni), 1.0e5), phis=jnp.zeros((nj, ni)), tracers={})
    q = (0.015 * jnp.cos(jnp.asarray(grid.lat2d)) ** 2
         * (1.0 + 0.3 * jnp.sin(jnp.asarray(grid.lon2d))))[..., None] \
        * jnp.linspace(0.0, 1.0, nk) ** 2
    cfg = _cfg(form)
    dry = cgrid_latlon_pe_tendencies(s._replace(tracers={"q_v": 0.0 * q}), grid, coord, cfg)
    wet = cgrid_latlon_pe_tendencies(s._replace(tracers={"q_v": q}), grid, coord, cfg)
    ps = s.p_s
    if form == "as83":   # AS83 hydrostatics on the sigma (A = 0) view, theta_v
        from legoesm.grids.vertical import (as83_geopotential, as83_interface_theta,
                                            as83_layer_exner, sigma_as_hybrid)
        P, pi, _ = as83_layer_exner(sigma_as_hybrid(coord), ps)

        def phi(TT):
            th = TT / pi
            return as83_geopotential(th, as83_interface_theta(th, P, pi), P, pi, s.phis)
        dPhi = phi(virtual_temperature(T, q)) - phi(T)
    else:
        dPhi = (compute_geopotential(virtual_temperature(T, q), ps, coord, s.phis)
                - compute_geopotential(T, ps, coord, s.phis))
    assert float(jnp.max(dPhi)) > 10.0
    du_exp = -gradient_x_cgrid(dPhi, grid)
    dv_exp = -gradient_y_cgrid(dPhi, grid)
    du = wet[0] - dry[0]
    dv = wet[1] - dry[1]
    scale = float(jnp.max(jnp.abs(du_exp)))
    assert scale > 1e-8
    np.testing.assert_allclose(np.asarray(du), np.asarray(du_exp), atol=1e-9 * scale)
    # v: interior faces (pole faces are walls)
    np.testing.assert_allclose(np.asarray(dv[1:-1]), np.asarray(dv_exp[1:-1]),
                               atol=1e-9 * float(jnp.max(jnp.abs(dv_exp))))


# ---------------------------------------------------------------------------
# MPAS (legacy = production default, and the shared forms)
# ---------------------------------------------------------------------------

def _mpas_setup(coord_kind, nlev=12, seed=0):
    from legoesm.core.field import Field
    from legoesm.core.state import MPASHydrostaticState
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.grids.vertical import create_sigma_coordinate, standard_hybrid_levels
    mesh = create_voronoi_mesh(2, lloyd_iterations=5)
    coord = (create_sigma_coordinate(nlev) if coord_kind == "sigma"
             else standard_hybrid_levels(nlev))
    r = np.random.RandomState(seed)
    nC, nE = mesh.nCells, mesh.nEdges
    f = lambda a, n, d, un: Field(data=jnp.asarray(a), name=n, dims=d, units=un)
    s = MPASHydrostaticState(
        u=f(r.randn(nE, nlev) * 10.0, "u", ("nEdges", "nlev"), "m/s"),
        T=f(250.0 + 20.0 * r.rand(nC, nlev), "T", ("nCells", "nlev"), "K"),
        p_s=f(1.0e5 + 2000.0 * r.randn(nC), "p_s", ("nCells",), "Pa"),
        phis=f(3000.0 * r.rand(nC), "phis", ("nCells",), "m^2/s^2"), tracers=None)
    q = jnp.asarray(0.015 * r.rand(nC, nlev)) * jnp.linspace(0.0, 1.0, nlev) ** 2
    qf = lambda a: {"q_v": f(a, "q_v", ("nCells", "nlev"), "kg/kg")}
    return mesh, coord, s, q, qf


def _mpas_tend(s, mesh, coord, form):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_tendencies
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationConfig
    d = mpas_pe_tendencies(s, mesh, coord, MPASPrimitiveEquationConfig(), dt=600.0,
                           vertical_form=form)
    return d.du_dt.data, d.dT_dt.data, d.dp_s_dt.data


MPAS_FORMS = ("legacy", "sb81_theta", "as83")


@pytest.mark.parametrize("form", MPAS_FORMS)
@pytest.mark.parametrize("coord_kind", ["hybrid", "sigma"])
def test_mpas_q0_bitwise_dry(form, coord_kind):
    if form == "as83" and coord_kind == "sigma":
        pytest.skip("as83 needs a hybrid coordinate on MPAS")
    mesh, coord, s, q, qf = _mpas_setup(coord_kind)
    a = _mpas_tend(s, mesh, coord, form)
    b = _mpas_tend(s._replace(tracers=qf(0.0 * q)), mesh, coord, form)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("form", ["legacy", "sb81_theta"])
def test_mpas_moist_geopotential_increment(form):
    """Rest, uniform p_s, horizontally uniform T, sigma: du/dt moist - dry =
    -grad_edge(Phi(T_v) - Phi(T)); dT/dt unchanged at rest."""
    from legoesm.core.operators_voronoi import gradient_edge_3d
    from legoesm.grids.vertical import compute_geopotential
    mesh, coord, s, q, qf = _mpas_setup("sigma")
    nC, nE, nlev = mesh.nCells, mesh.nEdges, s.T.data.shape[-1]
    T = jnp.broadcast_to(jnp.linspace(220.0, 290.0, nlev), (nC, nlev))
    s = s._replace(u=s.u.replace(data=jnp.zeros((nE, nlev))), T=s.T.replace(data=T),
                   p_s=s.p_s.replace(data=jnp.full((nC,), 1.0e5)),
                   phis=s.phis.replace(data=jnp.zeros((nC,))))
    dry = _mpas_tend(s._replace(tracers=qf(0.0 * q)), mesh, coord, form)
    wet = _mpas_tend(s._replace(tracers=qf(q)), mesh, coord, form)
    ps = s.p_s.data
    dPhi = (compute_geopotential(virtual_temperature(T, q), ps, coord, s.phis.data)
            - compute_geopotential(T, ps, coord, s.phis.data))
    expect = -gradient_edge_3d(dPhi, mesh)
    scale = float(jnp.max(jnp.abs(expect)))
    assert scale > 1e-6
    np.testing.assert_allclose(np.asarray(wet[0] - dry[0]), np.asarray(expect),
                               atol=1e-9 * scale)
    np.testing.assert_allclose(np.asarray(wet[1]), np.asarray(dry[1]), atol=1e-14)


def test_mpas_as83_moist_energy_identity():
    from legoesm.core.conservation import dycore_column_energy
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
    mesh, coord, s, q, qf = _mpas_setup("hybrid")
    s = s._replace(tracers=qf(q))
    am = jnp.asarray(mesh.areaCell)
    du, dT, dps = _mpas_tend(s, mesh, coord, "as83")

    def E(u, T, ps):
        ph = coord.pressure_at_half(ps)
        return jnp.sum(am * dycore_column_energy(
            T, kinetic_energy_cell_3d(u, mesh), ph[..., 1:] - ph[..., :-1], s.phis.data, ps))
    prim = (s.u.data, s.T.data, s.p_s.data)
    total = float(jax.jvp(E, prim, (du, dT, dps))[1])
    z = [jnp.zeros_like(x) for x in prim]
    gross = (abs(float(jax.jvp(E, prim, (z[0], dT, z[2]))[1]))
             + abs(float(jax.jvp(E, prim, (du, z[1], z[2]))[1])))
    print(f"\nmoist MPAS as83: dE/dt {total / gross:.3e} of gross")
    assert abs(total) < 1e-10 * gross


def test_mpas_ppm_carries_the_moist_vertical_conversion():
    """The CAM-FV-style ppm T_v remap returns the DRY kappa T F/p at constant
    q_v (measured: wet - dry = 0); the core adds kappa (T_v - T) F/p, so at
    constant q_v its wet - dry dT equals the 'sb' lane's to round-off."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_tendencies
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationConfig
    from legoesm.grids.vertical import make_cam6_l32_levels
    mesh, _, s, q, qf = _mpas_setup("hybrid", nlev=32)
    coord = make_cam6_l32_levels()
    qc = 0.0 * q + 0.01

    def dT(scheme, qq):
        cfg = MPASPrimitiveEquationConfig(vert_advection_scheme=scheme)
        return mpas_pe_tendencies(s._replace(tracers=qf(qq)), mesh, coord, cfg, dt=600.0,
                                  vertical_form="legacy").dT_dt.data
    d_ppm = dT("ppm", qc) - dT("ppm", 0.0 * qc)
    d_sb = dT("sb", qc) - dT("sb", 0.0 * qc)
    scale = float(jnp.max(jnp.abs(d_sb)))
    assert scale > 0.0
    np.testing.assert_allclose(np.asarray(d_ppm), np.asarray(d_sb), atol=1e-9 * scale)


@pytest.mark.parametrize("species", ["q_c", "q_r", "q_i", "q_s", "q_g"])
def test_condensate_loads_the_geopotential(species):
    """Condensate (each CONDENSATE_TRACERS species) loads the column:
    T_rho = T (1 + 0.608 q_v - q_cond); at rest the momentum change is
    -grad(Phi(T_rho) - Phi(T)) (lat-lon sb81_theta, sigma); a negative,
    i.e. heavier, geopotential increment."""
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as pl
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import cgrid_latlon_pe_tendencies
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import compute_geopotential, create_sigma_coordinate
    from legoesm.grids.operators_latlon_cgrid import gradient_x_cgrid
    from legoesm.thermo import density_temperature
    grid = create_latlon_grid(24, 48)
    coord = create_sigma_coordinate(10)
    nj, ni, nk = 24, 48, 10
    T = jnp.broadcast_to(jnp.linspace(220.0, 290.0, nk), (nj, ni, nk))
    s = pl.CGridLatLonHydrostaticState(
        u=jnp.zeros((nj, ni + 1, nk)), v=jnp.zeros((nj + 1, ni, nk)), T=T,
        p_s=jnp.full((nj, ni), 1.0e5), phis=jnp.zeros((nj, ni)), tracers={})
    qc = (2e-3 * jnp.cos(jnp.asarray(grid.lat2d)) ** 2
          * (1.0 + 0.3 * jnp.sin(jnp.asarray(grid.lon2d))))[..., None] \
        * jnp.linspace(0.0, 1.0, nk) ** 2
    z = 0.0 * qc
    cfg = _cfg("sb81_theta")
    dry = cgrid_latlon_pe_tendencies(s._replace(tracers={"q_v": z, species: z}), grid, coord, cfg)
    wet = cgrid_latlon_pe_tendencies(s._replace(tracers={"q_v": z, species: qc}), grid, coord, cfg)
    dPhi = (compute_geopotential(density_temperature(T, z, qc), s.p_s, coord, s.phis)
            - compute_geopotential(T, s.p_s, coord, s.phis))
    assert float(jnp.max(dPhi)) <= 0.0 and float(jnp.min(dPhi)) < -1.0
    du_exp = -gradient_x_cgrid(dPhi, grid)
    scale = float(jnp.max(jnp.abs(du_exp)))
    np.testing.assert_allclose(np.asarray(wet[0] - dry[0]), np.asarray(du_exp),
                               atol=1e-9 * scale)


def test_condensate_without_vapour_key_still_loads():
    """A state carrying condensate but no q_v key is moist (q_v = 0)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import moist_density_temperature
    T = jnp.full((3, 4), 280.0)
    qc = jnp.full((3, 4), 1e-3)
    np.testing.assert_allclose(np.asarray(moist_density_temperature(T, {"q_c": qc})),
                               280.0 * (1.0 - 1e-3), rtol=1e-15)
    assert moist_density_temperature(T, {}) is T
    assert moist_density_temperature(T, {"o3": qc}) is T
