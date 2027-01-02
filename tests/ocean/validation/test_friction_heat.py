"""What friction takes from the flow warms the water, on every ocean core.

A weak sheared flow (1 mm/s) in uniform 0 degC water: density gradients, and so
exchanges with potential energy, are absent, and the water starts with no heat,
so the tiny warming is resolved to round-off.  One friction term is on at a
time, strong enough to remove a visible share of the flow in a few steps; the
kinetic plus surface energy it removes must be the heat the water gains.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
from legoesm.ocean.budgets import compute_boussinesq_total_energy
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

pytestmark = pytest.mark.skipif(not jax.config.x64_enabled, reason="round-off budgets")

FIXERS_OFF = dict(eos="linear", use_conservation_fixer=False, fix_volume=False,
                  fix_heat=False, fix_salt=False)
NO_FRICTION = dict(A_h=0.0, B_h=0.0, A_v=0.0, K_v=0.0, bottom_drag_r=0.0)
N_STEPS, DT = 4, 600.0


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _shear(z):
    """No depth mean on a level floor, so no surface wave starts."""
    return 1e-3 * jnp.cos(2.0 * jnp.pi * z.z_full_ref / z.H_max)


def _noise(shape):
    return 1.0 + 0.3 * jnp.asarray(np.random.default_rng(0).standard_normal(shape))


def _mpas(z, **kw):
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from scripts.matrix.conservation_probes import probe_mesh
    g = probe_mesh(3)
    m = MPASOceanModel(g, z, MPASOceanConfig(**{**FIXERS_OFF, **NO_FRICTION, **kw}))
    s = rest_state_mpas_ocean(g, z)
    u = (jnp.cos(g.latEdge) * jnp.cos(g.angleEdge) * _noise(g.latEdge.shape))[:, None] * _shear(z)
    return m, s._replace(u=s.u.replace(data=u)), g, "mpas", g.areaCell


def _latlon(z, omega=constants.Omega, **kw):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    g = create_latlon_grid(n_lat=36, radius=constants.R_earth, omega=omega)
    m = LatLonCGridOceanModel(g, z, LatLonCGridOceanConfig.from_flat(
        fix_eta_drift=False, **{**FIXERS_OFF, **NO_FRICTION, **kw}))
    s = rest_state_latlon_cgrid_ocean(g, z)
    cos_v = jnp.concatenate([jnp.zeros(1), 0.5 * (g.cos_lat[1:] + g.cos_lat[:-1]), jnp.zeros(1)])
    u = g.cos_lat[:, None] ** 2 * _noise((g.n_lat, g.n_lon))
    u = jnp.concatenate([u, u[:, :1]], axis=1)[..., None] * _shear(z)
    v = (cos_v[:, None] ** 2 * _noise((g.n_lat + 1, g.n_lon)))[..., None] * _shear(z)
    return m, s._replace(u=s.u.replace(data=u), v=s.v.replace(data=v)), g, "latlon", g.area


def _cube(z, **kw):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ocean.dynamics.ocean_model import OceanModel
    from legoesm.ocean.init import rest_state_ocean
    from legoesm.ocean.state import OceanConfig
    g = create_cubed_sphere(12, gnomonic="ed")
    kw = {**FIXERS_OFF, **NO_FRICTION, **kw}
    kw["hyperdiff_coeff"] = 10.0 * kw.pop("B_h")      # coarser cells
    kw.pop("implicit_vertical_mixing", None)      # always explicit here
    m = OceanModel(g, z, OceanConfig(**kw))
    s = rest_state_ocean(g, z)
    u = (jnp.cos(g.lat) * _noise(g.lat.shape))[..., None] * _shear(z)
    return m, s._replace(u=s.u.replace(data=u), v=s.v.replace(data=0.5 * u)), g, "cubed_sphere", g.area


CASES = {
    "lateral": dict(A_h=5e6),
    "biharmonic": dict(B_h=2e17),
    "vertical-implicit": dict(A_v=5.0),
    "vertical-explicit": dict(A_v=5.0, implicit_vertical_mixing=False),
    "bottom-drag": dict(bottom_drag_r=0.05),
    "together": dict(A_h=5e6, A_v=5.0, bottom_drag_r=0.05),
}
CEILING = dict(velocity_ceiling=1e-3)      # the cube only; cuts the peaks of _shear


def _run(core, kw, T0=0.0, n_steps=N_STEPS):
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s0, grid, kind, area = core(z, **kw)
    s0 = s0._replace(T=s0.T.replace(data=0.0 * s0.T.data + T0),
                     S=s0.S.replace(data=0.0 * s0.S.data + 35.0))
    c = model.config
    eos = make_eos_fn(c.eos, c.eos_linear)

    def lighter(T, S, p):      # by warming, 1e9 times: clear of a density's round-off
        start = jnp.full_like(T, T0)
        return float(c.rho_0) + 1e9 * jax.jvp(
            lambda t: eos(t, jnp.full_like(S, 35.0), p), (start,), (T - start,))[1]

    def mechanical(s):
        flow, water = (compute_boussinesq_total_energy(
            q, z, grid_type=kind, grid=grid, eos_fn=lighter, rho_0=float(c.rho_0),
            g_val=float(c.g), min_water_column_m=1.0)
            for q in (s, s._replace(eta=s.eta.replace(data=0.0 * s.eta.data))))
        # Warming lifts water, 1e-3 of the heat, at the resting sea level as the
        # model's pressure pair (docs).  fp32 transport rounds T by more than that.
        lift = 1e-9 * water.PE_interior if get_policy().storage == jnp.float64 else 0.0
        return flow.KE + flow.PE_surface + lift

    def heat(s):      # above T0, summed in double precision for fp32 states too
        T, eta, depth, wet, a = (np.asarray(q, np.float64) for q in (
            s.T.data, s.eta.data, s.H_bathy.data, s.land_mask.data, area))
        h = np.asarray(compute_layer_thickness(eta, depth, z, min_water_column_m=1.0))
        if getattr(s, "T_lo", None) is not None:      # what fp32 T could not hold
            T = T + np.asarray(s.T_lo.data, np.float64)
        q = np.sum(h * (T - T0), axis=-1)
        if getattr(s, "heat_residual", None) is not None:
            q = q + np.asarray(s.heat_residual.data, np.float64)
        return float(c.rho_0) * constants.c_sw * float(np.sum(q * wet * a))

    s = s0
    for _ in range(n_steps):
        s = model.step(s, DT)
    return mechanical(s0) - mechanical(s), heat(s) - heat(s0), mechanical(s0)


CORES, IDS = [_cube, _mpas, _latlon], ["cube", "mpas", "latlon"]


@pytest.mark.parametrize("n_steps", [1, 20])      # without and with an older increment
@pytest.mark.parametrize("friction", ["lateral", "vertical-implicit", "bottom-drag", "together"])
def test_ab2_friction_is_heat(friction, n_steps):
    """No rotation: AB2 extrapolates it, which changes the flow's energy by 2 % in
    20 steps without any friction (next test).  What is left, 7e-6 for the drag, is
    AB2's time error of the other forces: 4e-6 and 2e-6 at dt/2 and dt/4."""
    lost, gained, start = _run(_latlon, dict(
        omega=0.0, outer_integrator="ab2", frictional_heating=True, **CASES[friction]),
        n_steps=n_steps)
    assert lost > 5e-3 * start
    assert abs(gained - lost) < 2e-5 * lost, gained / lost - 1.0


def test_ab2_error_of_rotation_is_not_called_friction():
    lost, gained, start = _run(_latlon, dict(outer_integrator="ab2", frictional_heating=True))
    assert abs(lost) > 1e-4 * start and abs(gained) < 1e-2 * abs(lost), (lost / start, gained / start)


def test_ab2_heating_resumes_only_a_complete_history():
    m, s, *_ = _latlon(create_ocean_z_star(8, H_max=4000.0), outer_integrator="ab2",
                       frictional_heating=True, **CASES["lateral"])
    warm = m.step(s, DT)
    friction = ("u_friction_incr_prev", "v_friction_incr_prev")
    main = ("T_incr_prev", "S_incr_prev", "u_incr_prev", "v_incr_prev")
    for lost in (friction, main, *((q,) for q in friction + main)):
        bad = warm._replace(**dict.fromkeys(lost))
        for start in (m.step, m.seed_scan_carry):
            with pytest.raises(ValueError, match="restart written with the heating on"):
                start(bad, DT)
    off = _latlon(create_ocean_z_star(8, H_max=4000.0), outer_integrator="ab2",
                  **CASES["lateral"])[0]
    assert off.step(warm, DT).u_friction_incr_prev is None      # no stale history
    assert off.seed_scan_carry(warm, DT).v_friction_incr_prev is None


def test_ab2_heating_default_is_bitwise_off():
    z = create_ocean_z_star(8, H_max=4000.0)
    kw = dict(outer_integrator="ab2", **CASES["together"])
    with pytest.warns(UserWarning, match="outer_integrator='ab2'"):
        default, a, *_ = _latlon(z, **kw)
    off, b, *_ = _latlon(z, frictional_heating=False, **kw)
    for _ in range(20):
        a = default.step(a, DT)
        b = off.step(b, DT)
        assert a.u_friction_incr_prev is a.v_friction_incr_prev is None
        assert b.u_friction_incr_prev is b.v_friction_incr_prev is None
        assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
        for x, y in zip(jax.tree_util.tree_leaves(a),
                        jax.tree_util.tree_leaves(b)):
            x, y = np.asarray(x), np.asarray(y)
            assert x.dtype == y.dtype and x.shape == y.shape
            assert x.tobytes() == y.tobytes()


@pytest.mark.parametrize("kw,reason", [
    (dict(momentum_friction_additive=True), "additive friction"),
    (dict(ab2_scope="advective"), "ab2_scope='advective'"),
    (dict(outer_integrator="leapfrog", coriolis_scheme="explicit_ab2",
          vorticity_scheme="een_total"), "surface work from the before level"),
])
def test_multilevel_heating_rejects_unaccounted_friction(kw, reason):
    z = create_ocean_z_star(8, H_max=4000.0)
    with pytest.raises(ValueError, match=reason):
        _latlon(z, **{"outer_integrator": "ab2", "frictional_heating": True, **kw})


@pytest.mark.parametrize("core", CORES, ids=IDS)
def test_rotation_does_no_work(core):
    """Without friction the flow keeps its energy: the cube's forward-Euler
    rotation of the shear added 0.5 % in these 40 minutes."""
    lost, _, start = _run(core, {})
    assert abs(lost) < 1e-5 * start, lost / start


@pytest.mark.parametrize("core,friction", [
    (c, f) for c in CORES for f in CASES if (c, f) != (_cube, "vertical-implicit")]
    + [(_cube, "velocity-ceiling")],
    ids=lambda p: p if isinstance(p, str) else p.__name__[1:])
def test_kinetic_energy_lost_to_friction_is_heat_gained(core, friction):
    lost, gained, start = _run(core, CASES.get(friction, CEILING))
    assert lost > 2e-3 * start, "the friction term does too little to be tested"
    assert abs(gained - lost) < 1e-3 * lost, (gained / lost, lost / start)


def test_velocity_ceiling_moves_momentum_to_slower_layers():
    """One step with the ceiling against one without: the column keeps its momentum,
    of which a plain clip loses part, and nothing moves faster than the ceiling or,
    in columns too fast as a whole, than the depth mean."""
    from legoesm.ocean.dynamics.ocean_model import OceanModel
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s, grid, *_ = _cube(z)
    s = s._replace(u=s.u.replace(data=s.u.data + 4e-4 + 2e-3 * (jnp.abs(grid.lat) < 0.3)[..., None]))
    capped = OceanModel(grid, z, model.config._replace(**CEILING))
    a, b = model.step(s, DT), capped.step(s, DT)
    h = compute_layer_thickness(a.eta.data, a.H_bathy.data, z, min_water_column_m=1.0)
    limit = CEILING["velocity_ceiling"]
    assert float(jnp.max(jnp.abs(a.u.data))) > 1.3 * limit
    cut = jnp.sum(h * (a.u.data - jnp.clip(a.u.data, -limit, limit)), -1)
    assert float(jnp.max(jnp.abs(cut))) > 1e-3 * limit * 4000.0        # what a clip loses
    means = [jnp.sum(h * q, -1, keepdims=True) / jnp.sum(h, -1, keepdims=True)
             for q in (a.u.data, a.v.data)]
    assert float(jnp.max(jnp.abs(means[0]))) > limit > float(jnp.min(jnp.abs(means[0])))
    for q, r, mean in zip((a.u.data, a.v.data), (b.u.data, b.v.data), means):
        assert bool(jnp.all(jnp.abs(r) <= jnp.maximum(limit, jnp.abs(mean)) * (1.0 + 1e-12)))
        np.testing.assert_allclose(jnp.sum(h * r, -1), jnp.sum(h * q, -1),
                                   atol=1e-12 * limit * 4000.0)


@pytest.mark.parametrize("core,kw", [
    (_mpas, {}), (_latlon, {}), (_latlon, dict(adaptive_implicit_vertadv=True))],
    ids=["mpas", "latlon", "latlon-implicit"])
def test_vertical_transport_loses_kinetic_energy_as_heat(core, kw):
    """The upwind faces of -w du/dz are the only friction here (measured 5e-4 to
    7e-4).  With the transport taken as a flux next to it, u dw/dz counts as
    friction: 7e-3 in the implicit stage."""
    lost, gained, start = _run(core, kw, n_steps=1)
    assert lost > 5e-8 * start, "no vertical transport to test"
    assert abs(gained - lost) < 2e-3 * lost, (gained / lost, lost / start)


@pytest.mark.parametrize("shared_core", [True, False], ids=["shared-core", "own-path"])
@pytest.mark.parametrize("core", [_mpas, _latlon], ids=["mpas", "latlon"])
def test_friction_of_the_vertical_transport_has_no_column_sum(core, shared_core, monkeypatch):
    """It is a flux between layers; u dw/dz, which is transport, would leave a sum."""
    from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as L
    from legoesm.ocean.dynamics import ocean_pe_mpas as M
    if not shared_core:
        for module in (L, M):
            monkeypatch.setattr(module, "_outside_shared_core", lambda *a, **k: "this test")
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s, g, _, _ = core(z)
    h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
    if core is _mpas:
        f = M.mpas_ocean_baroclinic_tendencies(s, g, z, model.config).du_dt_friction.data
        h_f = 0.5 * (h[g.cellsOnEdge[0]] + h[g.cellsOnEdge[1]])
    else:
        f = L.latlon_cgrid_ocean_baroclinic_tendencies(
            s, model.grid, z, model.config).du_friction
        f = getattr(f, "data", f)[:, :-1]
        h_f = 0.5 * (h + jnp.roll(h, 1, axis=1))
    size = float(jnp.max(jnp.sum(jnp.abs(h_f * f), axis=-1)))
    assert size > 0.0, "no vertical transport to test"
    assert float(jnp.max(jnp.abs(jnp.sum(h_f * f, axis=-1)))) < 1e-12 * size


def test_face_kinetic_energy_keeps_the_face_areas():
    from legoesm.grids.latlon import create_latlon_grid, ensure_geometry
    from legoesm.ocean.dynamics.latlon_cgrid_operators import face_kinetic_energy_on_cells
    g = ensure_geometry(create_latlon_grid(n_lat=12))
    u, v = _noise((g.n_lat, g.n_lon + 1, 2)), _noise((g.n_lat + 1, g.n_lon, 2))
    u, v = u.at[:, -1].set(u[:, 0]), v.at[0].set(0.0).at[-1].set(0.0)
    faces = 0.5 * (jnp.sum(((g.dx_u * g.dy_u)[..., None] * u**2)[:, :-1])
                   + jnp.sum((g.dx_v * g.dy_v)[..., None] * v**2))
    cells = jnp.sum(face_kinetic_energy_on_cells(u, v, g) * g.area_T[..., None])
    np.testing.assert_allclose(cells, faces, rtol=1e-13)


@pytest.mark.parametrize("eos", ["linear", "wright"])
def test_energy_of_mixing_is_the_potential_energy_it_raises(eos):
    """Heat and salt exchanged between two layers (0.2 K, 0.02 psu): the energy
    the mixing is charged is the change of the diagnosed (Boussinesq) potential
    energy.  With the density change at half the layer centre's pressure the two
    differed by 2e-3 (background mixing: 1e-6 W/m^2); linearised before the
    exchange instead of halfway, by 2e-2."""
    from legoesm.ocean.frictional_heat import potential_energy_of_mixing
    from legoesm.ocean.vertical import layer_depth
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s, grid, kind, _ = _mpas(z)
    c, eos_fn = model.config, make_eos_fn(eos)
    s = s._replace(T=s.T.replace(data=s.T.data + 5.0 * jnp.cos(z.z_full_ref / 1500.0)),
                   eta=s.eta.replace(data=s.eta.data + 5.0 * s.land_mask.data))
    h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
    dT, dS = (jnp.zeros_like(h).at[:, 1].set(-q).at[:, 4].set(q) for q in (100.0, 10.0))

    def energy(a):
        return compute_boussinesq_total_energy(
            s._replace(T=s.T.replace(data=s.T.data + a * dT / h),
                       S=s.S.replace(data=s.S.data + a * dS / h)),
            z, grid_type=kind, grid=grid, eos_fn=eos_fn, rho_0=float(c.rho_0),
            g_val=float(c.g), min_water_column_m=1.0).PE_interior
    raised = energy(1.0) - energy(0.0)
    got = c.rho_0 * float(jnp.sum(grid.areaCell * s.land_mask.data * potential_energy_of_mixing(
        s.T.data, s.S.data, dT, dS, h, layer_depth(h, s.eta.data), eos_fn,
        c.rho_0, c.g)))
    assert raised > 0.0
    np.testing.assert_allclose(got, raised, rtol=1e-7 if eos == "linear" else 2e-6)


@pytest.mark.parametrize("core,solver,close", [
    (_mpas, "explicit_substep", 1e-5), (_mpas, "implicit_cn", 1e-5),
    (_latlon, "explicit_substep", 5e-4), (_latlon, "implicit_cn", 5e-4)],
    ids=["mpas-explicit", "mpas-implicit", "latlon-explicit", "latlon-implicit"])
def test_surface_wave_damping_is_heat(core, solver, close):
    """The free-surface solvers damp the waves they carry (time filter,
    off-centring), 2 to 7 % a day of this global wave: that is heat too.  The
    lat-lon remainder is its thinner-side face thickness changing in time."""
    def wave(z, **kw):
        model, s, grid, kind, area = core(z, **kw)
        lat, lon = ((grid.latCell, grid.lonCell) if kind == "mpas" else
                    jnp.meshgrid(grid.lat, grid.lon, indexing="ij"))
        rest = {n: getattr(s, n).replace(data=0.0 * getattr(s, n).data)
                for n in ("u", "v") if getattr(s, n, None) is not None}
        eta = 0.5 * jnp.cos(2 * lon) * jnp.cos(lat) ** 2 * s.land_mask.data
        return model, s._replace(eta=s.eta.replace(data=eta), **rest), grid, kind, area
    lost, gained, start = _run(wave, dict(barotropic_solver=solver), n_steps=24)
    assert lost > 3e-3 * start, "the solver damps too little to be tested"
    assert abs(gained - lost) < close * lost, (gained / lost, lost / start)


def _wind():
    from legoesm.ocean.physics.combined import OceanPhysicsConfig
    from legoesm.ocean.physics.lateral_mixing.config import LateralMixingConfig
    from legoesm.ocean.physics.surface_forcing.config import (
        PrescribedForcingConfig, SurfaceForcingConfig)
    from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig
    return OceanPhysicsConfig(
        vertical_mixing=VerticalMixingConfig(scheme="none"),
        lateral_mixing=LateralMixingConfig(scheme="none"),
        surface_forcing=SurfaceForcingConfig(
            scheme="prescribed", prescribed=PrescribedForcingConfig(
                wind_profile="cosine_latitude", tau_max=0.1)))


@pytest.mark.parametrize("core", CORES, ids=IDS)
def test_wind_work_is_no_friction_heat(core):
    """A wind changes the kinetic energy; none of that may warm the water.
    What is left is real numerical friction: the barotropic solver's loss (8e-4
    of the wind work on the cube) and 1e-5 of upwind momentum transport."""
    lost, gained, start = _run(core, dict(physics=_wind()))
    assert abs(lost) > 1e-2 * start, "the wind does too little to be tested"
    assert abs(gained) < 2e-3 * abs(lost), gained / lost


def test_mixing_and_wind_close_the_energy_budget_latlon():
    """The implicit mixing acts on the flow the wind has just pushed.  It
    leaves the depth mean alone, so after one step it has cost the flow the
    difference to a step without it, and that is the heat."""
    calm = _run(_latlon, dict(physics=_wind()), n_steps=1)
    mixed = _run(_latlon, dict(physics=_wind(), A_v=500.0), n_steps=1)
    lost, gained = mixed[0] - calm[0], mixed[1] - calm[1]
    assert lost > 1e-2 * calm[2], "the mixing does too little to be tested"
    assert abs(gained - lost) < 1e-3 * lost, gained / lost


def test_mixing_and_wind_close_the_energy_budget_mpas():
    """Here every force works at the step's mean velocity (its Coriolis force
    does no work there), so the wind's work depends on the mixing: energy
    lost + work of the wind = heat, including what the barotropic solver
    damps of the surface wave the wind starts."""
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
    from legoesm.ocean.frictional_heat import face_friction_loss, friction_heat_on_cells
    from legoesm.ocean.physics.mpas_physics import make_mpas_ocean_physics

    def unexplained(A_v):
        seen = []

        def core(z, **k):
            seen.append((z, *_mpas(z, **k)))
            return seen[0][1:]
        lost, gained, start = _run(core, dict(physics=_wind(), A_v=A_v), n_steps=1)
        z, model, s0, mesh, _, area = seen[0]
        s0 = s0._replace(T=s0.T.replace(data=0.0 * s0.T.data),
                         S=s0.S.replace(data=0.0 * s0.S.data + 35.0))
        h = compute_layer_thickness(s0.eta.data, s0.H_bathy.data, z, min_water_column_m=1.0)
        h = 0.5 * (h[mesh.cellsOnEdge[0]] + h[mesh.cellsOnEdge[1]])
        wet = jnp.prod(s0.land_mask.data[mesh.cellsOnEdge], axis=0)[:, None]
        wind = DT * make_mpas_ocean_physics(_wind())(s0, mesh, z).du_dt.data * wet
        work = -model.config.rho_0 * constants.c_sw * float(jnp.sum(area * friction_heat_on_cells(
            lambda u: kinetic_energy_cell_3d(u, mesh),
            face_friction_loss(s0.u.data, model.step(s0, DT).u.data, wind, h))))
        return lost + work - gained, work, gained, start

    calm, mixed = unexplained(0.0), unexplained(500.0)
    assert mixed[2] > 1e-2 * mixed[3] and abs(mixed[1] - calm[1]) > 1e-2 * abs(mixed[1])
    assert max(abs(calm[0]), abs(mixed[0])) < 1e-8 * abs(calm[1]), (mixed, calm)


@pytest.mark.parametrize("core", CORES[:2], ids=IDS[:2])
def test_single_precision_keeps_heat_too_small_for_the_stored_temperature(core):
    """2e-11 K per step on 10 degC water is far below fp32 resolution: ``T``
    cannot move, so the heat has to wait in ``T_lo``."""
    set_policy(PrecisionPolicy.fp32())
    lost, gained, start = _run(core, CASES["lateral"], T0=10.0)
    assert lost > 2e-3 * start
    assert gained == pytest.approx(lost, rel=0.05)


@pytest.mark.parametrize("core", ["_mpas", "_latlon"])
def test_heat_with_double_precision_switched_off(core):
    """A process without x64: nothing can fall back on fp64."""
    code = ("import jax; assert not jax.config.x64_enabled\n"
            "from legoesm.core.precision import PrecisionPolicy, set_policy\n"
            "from tests.ocean.validation import test_friction_heat as t\n"
            "set_policy(PrecisionPolicy.fp32())\n"
            f"print('LOST', *t._run(t.{core}, t.CASES['together']))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={
        **os.environ, "JAX_ENABLE_X64": "0",
        "PYTHONPATH": os.pathsep.join(["."] + [p for p in sys.path if p])})
    assert out.returncode == 0, out.stderr[-2000:]
    lost, gained, start = map(float, out.stdout.split("LOST")[1].split())
    assert lost > 2e-3 * start
    assert gained == pytest.approx(lost, rel=2e-3)      # 1e-3 lifts the water


def test_single_precision_column_adds_up_small_heats():
    """100 heats of 1/40 of what moves fp32 water at 10 degC."""
    from legoesm.ocean.frictional_heat import add_heat_to_column
    from legoesm.ocean.tracer_remainder import seeded, settle
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s0, *_ = _latlon(z)
    s0 = seeded(s0._replace(T=s0.T.replace(data=jnp.full(s0.T.data.shape, 10.0, jnp.float32))))
    heat = 1e-4 * np.asarray(s0.land_mask.data, np.float64)
    h = np.asarray(compute_layer_thickness(s0.eta.data, s0.H_bathy.data, z, min_water_column_m=1.0))
    s = add_heat_to_column(s0, heat, z, model.config, jnp.float32)
    assert np.array_equal(np.asarray(s.T.data), np.asarray(s0.T.data))
    for _ in range(99):
        s = settle(add_heat_to_column(s, heat, z, model.config, jnp.float32), jnp.float32)
    assert s.T.data.dtype == jnp.float32 and np.any(np.asarray(s.T.data) != 10.0)
    got = np.sum(h * (np.asarray(s.T.data, np.float64) - 10.0 + np.asarray(s.T_lo.data, np.float64)),
                 axis=-1) + np.asarray(s.heat_residual.data)
    np.testing.assert_allclose(got, 100.0 * heat, rtol=1e-9, atol=0.0)


@pytest.mark.parametrize("eos", ["veros_gsw", "unesco80", "wright", "nemo_teos10"])
def test_heat_of_mixing_is_finite_in_fresh_water(eos):
    """Salinity zero, in the water and stored in rock: ``S**1.5`` has a slope there."""
    from legoesm.ocean.frictional_heat import column_heat_capacity, potential_energy_of_mixing
    h, depth = jnp.array([[100.0, 100.0, 0.0]]), jnp.array([[50.0, 150.0, 250.0]])
    S, dT = jnp.array([[0.0, 1e-3, 0.0]]), jnp.array([[1.0, -1.0, 0.0]])

    def energy(T, S):
        args = depth, make_eos_fn(eos), constants.rho_ocean, constants.g
        lift = potential_energy_of_mixing(T, S, dT, 0.0 * dT, h, *args)
        return jnp.sum(lift) + 0.0 * jnp.sum(column_heat_capacity(T, S, h, *args))

    T = jnp.array([[20.0, 10.0, 0.0]])
    value, slopes = jax.value_and_grad(energy, (0, 1))(T, S)
    assert all(bool(jnp.all(jnp.isfinite(q))) for q in (value, *slopes))

    # Fresh water that takes up salt: the lift is the change of the density itself.
    dS, rho = jnp.array([[1e-3, -1e-3, 0.0]]), make_eos_fn(eos)
    p_mid = 0.5 * constants.rho_ocean * constants.g * depth
    got = potential_energy_of_mixing(
        T, S, 0.0 * dT, h * dS, h, depth, rho, constants.rho_ocean, constants.g)
    change = rho(T, S + dS, p_mid) - rho(T, S, p_mid)
    want = -constants.g / constants.rho_ocean * jnp.sum(h * depth * change, -1)
    np.testing.assert_allclose(got, want, rtol=1e-3)


def test_energy_of_mixing_is_exact_for_a_density_quadratic_in_pressure():
    """Against the integral by hand; the sea stands 7 m high, so the centre of the
    10 m top layer is above z = 0.  The last layer holds no water."""
    from legoesm.ocean.frictional_heat import potential_energy_of_mixing
    from legoesm.ocean.vertical import layer_depth
    rho_0, g, a, b, c = 1025.0, 9.8, -0.15, -3e-9, 4e-17
    h, eta = jnp.array([[10.0, 300.0, 2500.0, 0.0]]), jnp.array([7.0])
    moved = jnp.array([[-40.0, 15.0, 25.0, 0.0]])

    def lift(eta, h, moved):
        T = jnp.array([[20.0, 10.0, 2.0, 0.0]])
        return jnp.sum(potential_energy_of_mixing(
            T, 35.0 + 0.0 * T, moved, 0.0 * T, h, layer_depth(h, eta),
            lambda T, S, p: rho_0 + T * (a + b * p + c * p**2), rho_0, g))

    top = jnp.cumsum(h, axis=-1) - h - eta[:, None]
    layers, P = (top + h)[:, :3], rho_0 * g
    top = top[:, :3]
    below = [a * (layers**2 - top**2) / 2, b * P * (layers**3 - top**3) / 6,
             c * P**2 * (layers**4 - top**4) / 12]
    want = -g / rho_0 * jnp.sum(moved[:, :3] / h[:, :3] * sum(below))
    np.testing.assert_allclose(lift(eta, h, moved), want, rtol=1e-12)
    assert all(bool(jnp.all(jnp.isfinite(q))) for q in jax.grad(lift, (0, 1, 2))(eta, h, moved))


def test_a_step_that_cannot_account_for_friction_says_so():
    z = create_ocean_z_star(4, H_max=4000.0)
    with pytest.warns(UserWarning, match="not returned as heat: a surface stress inside"):
        _latlon(z, surface_stress_implicit=True)
    with pytest.raises(ValueError, match="cannot account for a surface stress inside"):
        _latlon(z, surface_stress_implicit=True, frictional_heating=True)[0].step(
            _latlon(z)[1], DT)
    with pytest.warns(UserWarning, match="different time steps for momentum"):
        _latlon(z, barotropic_solver="rigid_lid", dt_mom_ratio=2.0)
    with pytest.warns(UserWarning, match="mixing raises is only taken .* 'rk3'"):
        _latlon(z, tracer_time_integrator="rk3")
    with pytest.warns(UserWarning, match="eddies' transport releases is not returned"):
        _latlon(z, gm_redi=GMRediConfig(slope_scheme="nemo_iso_lap",
                                        gm_bolus_advection="through_fct"))
    with pytest.warns(UserWarning, match="does not give the flow the energy"):
        _latlon(z, pgf_quadrature="cell_integral")
    with warnings.catch_warnings():      # the default has nothing to declare
        warnings.simplefilter("error")
        _latlon(z)


@pytest.mark.parametrize("core", CORES, ids=IDS)
def test_heat_is_differentiable_in_the_flow(core):
    z = create_ocean_z_star(4, H_max=4000.0)
    model, s0, _, _, area = core(z, A_h=5e6)
    s0 = s0._replace(T=s0.T.replace(data=0.0 * s0.T.data))

    def warming(a):
        s = model.step(s0._replace(u=s0.u.replace(data=a * s0.u.data)), DT)
        return jnp.sum(jnp.sum(s.T.data, axis=-1) * area)

    slope, d = jax.grad(warming)(1.0), 1e-3
    assert slope > 0.0
    assert float(slope) == pytest.approx(
        float((warming(1.0 + d) - warming(1.0 - d)) / (2 * d)), rel=1e-5)


@pytest.mark.parametrize("core", CORES, ids=IDS)
def test_heat_of_the_pressure_exchange_is_differentiable_in_the_water(core, monkeypatch):
    """The heat one step books for the pressure no water gave, alone: the step less
    the same step without that term.  Sea-water density over an uneven floor, against
    the strength of the front; zero if the step does not book it."""
    z = create_ocean_z_star(4, H_max=4000.0)
    model, s, grid, kind, area = core(z, eos="wright")
    without = core(z, eos="wright")[0]
    module = sys.modules[type(model).__module__]
    excess = module.column_pressure_excess

    def no_excess(*args, return_anomalies=False):
        if not return_anomalies:
            return jnp.zeros_like(excess(*args))
        rho_prime, p_prime = excess(*args, return_anomalies=True)
        return rho_prime, p_prime + excess(*args)[..., None]

    lat, lon = ((grid.latCell, grid.lonCell) if kind == "mpas"
                else (grid.lat, grid.lon) if kind == "cubed_sphere"
                else jnp.meshgrid(grid.lat, grid.lon, indexing="ij"))
    H = 2500.0 + 1200.0 * jnp.sin(3.0 * lon) * jnp.cos(lat)
    front = (jnp.cos(lat) ** 2)[..., None] * jnp.exp(z.z_full_ref / 800.0)
    s = s._replace(H_bathy=s.H_bathy.replace(data=H))

    def booked(a):
        start = s._replace(T=s.T.replace(data=2.0 + a * front))
        x = model.step(start, DT)
        with monkeypatch.context() as m:
            m.setattr(module, "column_pressure_excess", no_excess)
            y = without.step(start, DT)
        h = compute_layer_thickness(x.eta.data, x.H_bathy.data, z, min_water_column_m=1.0)
        return jnp.sum((jnp.sum(h * (x.T.data - y.T.data), -1)
                        + x.heat_residual.data - y.heat_residual.data) * area) / jnp.sum(area)

    slope, d = jax.grad(booked)(20.0), 0.5
    assert abs(float(slope)) > 1e-9                    # measured 2e-8 to 3e-8 m
    assert float(slope) == pytest.approx(
        float((booked(20.0 + d) - booked(20.0 - d)) / (2 * d)), rel=1e-3)


def _stratified(z):
    return 15.0 * jnp.exp(z.z_full_ref / 800.0)


@pytest.mark.parametrize("core,kw,convects", [
    (_cube, {}, False), (_mpas, {}, False), (_latlon, {}, False),
    (_mpas, dict(implicit_vertical_mixing=False), False),
    (_latlon, dict(implicit_vertical_mixing=False), False),
    (_cube, {}, True), (_mpas, {}, True), (_latlon, {}, True)],
    ids=["cube", "mpas", "latlon", "mpas-explicit", "latlon-explicit",
         "cube-convection", "mpas-convection", "latlon-convection"])
def test_mixing_lifts_water_with_the_columns_heat(core, kw, convects):
    """Water at rest, stratified and mixed vertically: the potential energy it
    gains is the heat it loses.  Under a cold top layer convection drops water,
    and warms it.  The sea stands 5 m high: counted at the resting depth the two
    differed by 1e-3."""
    if convects:
        from legoesm.ocean.physics.combined import OceanPhysicsConfig
        from legoesm.ocean.physics.convection.config import OceanConvectionConfig
        from legoesm.ocean.physics.lateral_mixing.config import LateralMixingConfig
        from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig
        kw = dict(physics=OceanPhysicsConfig(
            convection=OceanConvectionConfig(scheme="enhanced_diffusion"),
            lateral_mixing=LateralMixingConfig(scheme="none"),
            vertical_mixing=VerticalMixingConfig(scheme="none")))
    else:
        kw = {**kw, "K_v": 1e-2}
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s0, grid, kind, area = core(z, **kw)
    c = model.config
    T = 0.0 * s0.T.data + _stratified(z)
    if convects:
        T = T.at[..., 0].add(-5.0)
    s0 = s0._replace(T=s0.T.replace(data=T), S=s0.S.replace(data=35.0 - 0.02 * T),
                     eta=s0.eta.replace(data=5.0 * s0.land_mask.data),
                     **{x: getattr(s0, x).replace(data=0.0 * getattr(s0, x).data)
                        for x in ("u", "v") if hasattr(s0, x)})

    def potential_and_heat(s):
        e = compute_boussinesq_total_energy(
            s, z, grid_type=kind, grid=grid, eos_fn=make_eos_fn(c.eos, c.eos_linear),
            rho_0=float(c.rho_0), g_val=float(c.g), min_water_column_m=1.0)
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
        q = jnp.sum(h * s.T.data, axis=-1) + s.heat_residual.data
        return e.PE_interior, c.rho_0 * constants.c_sw * jnp.sum(q * s.land_mask.data * area)

    s = s0
    for _ in range(N_STEPS):
        s = model.step(s, DT)
    lifted, warmed = (float(b - a) for a, b in zip(potential_and_heat(s0), potential_and_heat(s)))
    assert (-lifted if convects else lifted) > 1e17      # J
    print("mixing: heat lost / energy gained - 1 =", -warmed / lifted - 1.0)
    assert lifted == pytest.approx(-warmed, rel=1e-6)


@pytest.mark.parametrize("core,kw", [
    (_cube, {}), (_mpas, {}), (_latlon, {}), (_mpas, dict(tracer_advection="upwind")),
    (_latlon, dict(tracer_advection="upwind"))],
    ids=["cube", "mpas", "latlon", "mpas-upwind", "latlon-upwind"])
def test_water_blended_by_the_advection_scheme_pays_for_its_density(core, kw):
    """Warm salty beside cold fresh water, equally dense: a current carries them
    past each other and the limiter blends them into heavier water.  The potential
    energy that drops is the column's heat."""
    from legoesm.ocean.budgets import ocean_inventory
    from legoesm.ocean.vertical import rest_cell_depth
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s, grid, kind, _ = core(z, **{"eos": "wright", **kw})
    c = model.config
    eos = make_eos_fn(c.eos, c.eos_linear)
    p = 0.5 * c.rho_0 * c.g * rest_cell_depth(s.H_bathy.data, z)
    T = 10.0 + 4.0 * (_noise(s.T.data.shape[:-1]) - 1.0)[..., None] * jnp.ones(8)
    S, target = jnp.full_like(T, 35.0), eos(jnp.full_like(T, 10.0), jnp.full_like(T, 35.0), p)
    for _ in range(6):
        rho, slope = jax.jvp(lambda q: eos(T, q, p), (S,), (jnp.ones_like(S),))
        S = S - (rho - target) / slope
    s = s._replace(T=s.T.replace(data=T), S=s.S.replace(data=S), **{
        x: getattr(s, x).replace(data=100.0 * getattr(s, x).data)
        for x in ("u", "v") if hasattr(s, x)})

    def count(q):
        pe = compute_boussinesq_total_energy(
            q, z, grid_type=kind, grid=grid, eos_fn=eos, rho_0=float(c.rho_0), g_val=float(c.g))
        return pe.PE_interior, ocean_inventory(
            q, z, grid_type=kind, grid=grid, rho_0=float(c.rho_0), c_p=constants.c_sw,
            g_val=float(c.g), eos_fn=eos)[0]
    before = count(s)
    for _ in range(N_STEPS):
        s = model.step(s, DT)
    dropped, energy = (b - a for a, b in zip(before, count(s)))
    print("blending: potential energy", dropped, "J, total energy off by", energy / dropped)
    assert dropped < -1e15
    assert abs(energy) < 0.02 * abs(dropped)


@pytest.mark.parametrize("mixing", [dict(K_v=1e-2), dict(K_h=1e3)], ids=["vertical", "lateral"])
def test_spectral_mixing_lifts_water_with_the_columns_heat(mixing):
    """As above, in the spectral ocean's tendencies; lateral mixing lifts water
    along the sloping levels.  The sea stands 5 m high."""
    from legoesm.grids.gaussian import (
        sh_analysis, sh_analysis_3d, sh_synthesis, sh_synthesis_3d)
    from legoesm.ocean.dynamics import spectral_ocean_pe as sp
    g, z, c, s, _ = _spectral()
    T = 0.0 * sh_synthesis_3d(g, s.T_hat.data).real + _stratified(z)
    T = T * (1.0 + 0.2 * jnp.cos(2.0 * g.lat)[:, None, None])
    s = s._replace(T_hat=s.T_hat.replace(data=sh_analysis_3d(g, T)),
                   S_hat=s.S_hat.replace(data=sh_analysis_3d(g, 35.0 - 0.02 * T)),
                   eta_hat=s.eta_hat.replace(
                       data=s.eta_hat.data + sh_analysis(g, 5.0 + 0.0 * T[..., 0])))
    eos = make_eos_fn(c.eos, c.eos_linear)
    w = g.weights[:, None] / jnp.sum(g.weights) / g.n_lon
    depth = sh_synthesis_3d(g, s.H_bathy_hat.data[:, None]).real[..., 0]
    eta = sh_synthesis(g, s.eta_hat.data).real
    h = compute_layer_thickness(eta, depth, z)
    height = eta[..., None] + 0.5 * h - jnp.cumsum(h, axis=-1)

    def potential_and_heat(T_hat, S_hat):
        T, S = (sh_synthesis_3d(g, q).real for q in (T_hat, S_hat))
        return (c.g / c.rho_0 * jnp.sum(w[..., None] * h * height * eos(T, S, 0.0 * T)),
                constants.c_sw * jnp.sum(w[..., None] * h * T))

    def rate(config):
        t = sp.spectral_ocean_tendencies(s, g, z, config)
        return jax.jvp(potential_and_heat, (s.T_hat.data, s.S_hat.data),
                       tuple(getattr(t, x).data for x in ("T_hat", "S_hat")))[1]

    lifted, warmed = (float(a - b) for a, b in zip(rate(c._replace(**mixing)), rate(c)))
    print("spectral mixing: heat lost / energy gained - 1 =", -warmed / lifted - 1.0)
    assert abs(lifted) > 1e-10                               # W/kg m
    assert lifted == pytest.approx(-warmed, rel=1e-6, abs=0.0)


def _spectral():
    """Sheared flow and a sea-surface slope over a sloping floor."""
    from legoesm.grids.gaussian import (
        create_gaussian_grid, sh_analysis, sh_analysis_3d, sh_synthesis_3d, uv_from_vordiv_3d)
    from legoesm.ocean.dynamics import spectral_ocean_pe as sp
    from legoesm.ocean.state import SpectralOceanConfig
    g, z = create_gaussian_grid(21), create_ocean_z_star(8, H_max=4000.0)
    c = SpectralOceanConfig(eos="linear", A_h=0.0, A_v=0.0, K_v=0.0,
                            hyperdiff_coeff=0.0, eta_hyperdiff_coeff=0.0)
    lat, lon = g.lat2d, g.lon2d
    shear = 1e-6 * (0.3 + jnp.cos(jnp.pi * z.z_full_ref / z.H_max))
    s = sp.rest_state_spectral_ocean(g, z, land_lat_threshold=90.0)
    s = s._replace(
        H_bathy_hat=s.H_bathy_hat.replace(data=sh_analysis(
            g, 2000.0 * (1.0 + 0.4 * jnp.sin(2.0 * lat) * jnp.cos(lon)))),
        eta_hat=s.eta_hat.replace(data=sh_analysis(
            g, jnp.cos(4.0 * lon) * jnp.cos(lat) ** 4 * jnp.sin(lat))),
        vor_hat=s.vor_hat.replace(data=sh_analysis_3d(
            g, (jnp.sin(3.0 * lon) * jnp.cos(lat) ** 3)[..., None] * shear)),
        div_hat=s.div_hat.replace(data=sh_analysis_3d(
            g, (jnp.cos(2.0 * lon) * jnp.cos(lat) ** 2)[..., None] * 0.1 * shear)),
        T_hat=s.T_hat.replace(data=0.0 * s.T_hat.data))
    w = g.weights[:, None] / jnp.sum(g.weights) / g.n_lon
    eos = make_eos_fn(c.eos, c.eos_linear)

    def mechanical_and_heat(s):
        eta, depth = (sh_synthesis_3d(g, q.data[:, None]).real[..., 0]
                      for q in (s.eta_hat, s.H_bathy_hat))
        h = compute_layer_thickness(eta, depth, z)
        height = eta[..., None] - (jnp.cumsum(h, axis=-1) - 0.5 * h)
        h = h * w[..., None]
        u, v = (q.real / g.cos_lat[:, None, None]
                for q in uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data))
        T, S = (sh_synthesis_3d(g, q.data).real for q in (s.T_hat, s.S_hat))
        # surface and interior together: warmer water stands higher
        weight = c.g / c.rho_0 * (eos(T, S, 0.0 * T) * height)
        return (jnp.sum(h * (0.5 * (u ** 2 + v ** 2) + weight)), constants.c_sw * jnp.sum(h * T))

    return g, z, c, s, mechanical_and_heat


@pytest.mark.parametrize("friction", [
    dict(A_h=1e4), dict(hyperdiff_coeff=1e15), dict(A_v=0.1),
    dict(eta_hyperdiff_coeff=2.5e18)], ids=["lateral", "hyperviscosity", "vertical", "surface"])
def test_spectral_ocean_heats_by_what_friction_removes(friction):
    """In the tendencies: its friction is part of them.  The surface damping
    counts too."""
    from legoesm.ocean.dynamics import spectral_ocean_pe as sp
    g, z, c, s, mechanical_and_heat = _spectral()

    def rate(config):
        return jax.jvp(mechanical_and_heat, (s,),
                       (sp.spectral_ocean_tendencies(s, g, z, config),))[1]

    lost = rate(c)[0] - rate(c._replace(**friction))[0]
    gained = rate(c._replace(**friction))[1]
    assert lost > 0.0
    assert abs(gained - lost) < 1e-6 * lost, gained / lost
    assert abs(rate(c._replace(frictional_heating=False, **friction))[1]) < 1e-9 * lost


@pytest.mark.filterwarnings("ignore:SpectralOceanModel is unsupported")
def test_spectral_ocean_steps_heat_by_what_friction_removes():
    """Whole RK3 steps, all friction together: the energy lost beyond a
    frictionless run (which has the time stepper's own small loss)."""
    from legoesm.ocean.dynamics import spectral_ocean_pe as sp
    g, z, c, s0, mechanical_and_heat = _spectral()

    def change(**friction):
        model, s = sp.SpectralOceanModel(g, z, c._replace(**friction)), s0
        for _ in range(N_STEPS):
            s = model.step(s, DT)
        a, b = mechanical_and_heat(s0), mechanical_and_heat(s)
        return a[0] - b[0], b[1] - a[1]

    calm = change()
    lost, gained = (a - b for a, b in zip(
        change(A_h=1e5, A_v=0.5, hyperdiff_coeff=1e16, eta_hyperdiff_coeff=2.5e18), calm))
    print("spectral steps: heat/loss - 1 =", gained / lost - 1.0, "lost", lost, "calm", calm)
    assert lost > 0.0 and abs(gained - lost) < 1e-4 * lost, gained / lost
