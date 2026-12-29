"""CAM-style dycore total-energy fixer (review 2026-10-10 F15).

The KE the dycore damping removes (MPAS del2 sponge / del4 / div4, the duo's
d_con=0 damping) and any numerical dissipation used to leave the total energy
for good.  ``DycoreConfig.energy_fixer`` returns the dynamics window's energy
change as a uniform heating (``core.conservation.energy_fixer_dT``), the
analogue of CAM's ``check_energy_fix``.

Pinned here (x64): the global energy ``sum((c_pd*T + KE) dp/g + phis*p_s/g)``
is unchanged by a step with the fixer on (to round-off) and is NOT unchanged
with it off (non-vacuity), on the Voronoi (MPAS) lane, the cubed-sphere
(FV3-duo column) lane, the lat-lon C-grid lane and the cube C-D grid lane
(F15b); the fixer is differentiable; the driver factory hands the
``DycoreConfig`` switch to every wired core; and every lane that does not run
it refuses ``energy_fixer=True``.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.core.conservation import (  # noqa: E402
    dycore_column_energy,
    energy_fixer_dT,
)
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d  # noqa: E402


@pytest.fixture(autouse=True)
def _drop_compiled_graphs():
    yield
    jax.clear_caches()


def test_dT_restores_the_energy_exactly():
    """E(after + dT) == E(before) for arbitrary columns (dp independent of T)."""
    rng = np.random.default_rng(1)
    ncol, nlev = 40, 12
    area = jnp.asarray(rng.random(ncol) + 0.5)
    dp = jnp.asarray(rng.random((ncol, nlev)) * 4000.0 + 500.0)
    p_s = jnp.sum(dp, axis=-1) + 200.0
    phis = jnp.asarray(rng.random(ncol) * 2e4)

    def E(T, ke):
        return float(jnp.sum(dycore_column_energy(T, ke, dp, phis, p_s) * area))

    T0 = jnp.asarray(250.0 + 20.0 * rng.random((ncol, nlev)))
    ke0 = jnp.asarray(200.0 * rng.random((ncol, nlev)))
    T1, ke1 = T0 - 0.01, ke0 * 0.97            # a lossy "dynamics window"
    mass = float(jnp.sum(jnp.sum(dp, -1) / constants.g * area))
    dT = energy_fixer_dT(E(T0, ke0), E(T1, ke1), mass)
    assert float(dT) > 0.0                     # a loss is returned as warming
    np.testing.assert_allclose(E(T1 + dT, ke1), E(T0, ke0), rtol=1e-14)


# ---------------------------------------------------------------------------
# MPAS (Voronoi) lane
# ---------------------------------------------------------------------------

NLEV, DT = 8, 600.0


@pytest.fixture(scope="module")
def mpas():
    """fp64 state under the fp64 policy: the production deck's precision.  In
    fp32 storage the per-step increment (~1e-5 K) is resolved only to T's ulp
    (1.5e-5 K at 250 K), like every other small increment there."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_mpas
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    mesh = create_voronoi_mesh(subdivision_level=2, lloyd_iterations=5)
    sigma = create_sigma_coordinate(NLEV)
    s0 = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64)
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating) else x,
        baroclinic_wave_init_mpas(mesh, sigma, perturbed=True))
    assert s0.T.data.dtype == jnp.float64
    yield mesh, sigma, s0
    set_policy(prev)


def _mpas_model(mesh, sigma, fixer, fix_mass=False):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    # damping ON (the sink the fixer closes); no mass fixer, so the step's
    # only energy change is the dynamics window's
    cfg = MPASPrimitiveEquationConfig(
        nu_del2=2.0e5, nu_del4=1.0e19, nu_div4=1.0e19,
        sponge_del2_top_layers=2, sponge_del2_top_factor=8.0,
        fix_mass=fix_mass, energy_fixer=fixer)
    return MPASPrimitiveEquationModel(mesh, sigma, cfg)


def _mpas_energy(state, mesh, sigma):
    ph = sigma.pressure_at_half(state.p_s.data)
    e = dycore_column_energy(state.T.data,
                             kinetic_energy_cell_3d(state.u.data, mesh),
                             ph[..., 1:] - ph[..., :-1], state.phis.data,
                             state.p_s.data)
    return float(jnp.sum(e * mesh.areaCell))


def test_mpas_step_conserves_total_energy_with_the_fixer(mpas):
    mesh, sigma, s0 = mpas
    e0 = _mpas_energy(s0, mesh, sigma)
    off = _mpas_model(mesh, sigma, False).step(s0, DT)
    on = _mpas_model(mesh, sigma, True).step(s0, DT)
    rel_off = (_mpas_energy(off, mesh, sigma) - e0) / e0
    rel_on = (_mpas_energy(on, mesh, sigma) - e0) / e0
    assert on.T.data.dtype == jnp.float64, on.T.data.dtype
    # non-vacuous: the damped dynamics LOSES energy without the fixer...
    assert rel_off < -1e-10, rel_off
    # ...and the fixer returns it to round-off
    assert abs(rel_on) < 1e-13, rel_on
    # the fix is a uniform warming, nothing else moves
    dT = np.asarray(on.T.data - off.T.data)
    assert np.all(dT > 0.0) and np.ptp(dT) < 1e-12   # K: T round-off only
    np.testing.assert_array_equal(np.asarray(on.u.data), np.asarray(off.u.data))


@pytest.mark.parametrize("option", ["vert_advection_scheme", "wind_vertical_scheme",
                                    "theta_horizontal_scheme"])
def test_mpas_transport_options_close_with_the_fixer(mpas, option):
    """as83 with CAM-FV's parabolas for theta or for the wind, or with MPAS-A's
    third-order theta sideways (over uneven surface pressure): the face
    value is not the energy-conserving one, so without damping the two schemes
    end at different total energies (the wind's parabolas lose the energy of
    layer-to-layer noise); the fixer returns the parabola's change to round-off."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_mpas
    from legoesm.grids.vertical import make_cam6_l32_levels
    mesh, coord = mpas[0], make_cam6_l32_levels()
    s0 = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64)
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating) else x,
        baroclinic_wave_init_mpas(mesh, coord, perturbed=True))
    # vertical motion (a divergent wind) and a wind that zigzags from layer to layer
    lev = jnp.arange(32)
    s0 = s0._replace(u=s0.u.replace(data=s0.u.data + 2.0 * (-1.0) ** lev + 10.0 * jnp.sin(
        3.0 * mesh.lonEdge)[:, None] * jnp.cos(0.2 * lev)))
    if option == "theta_horizontal_scheme":   # layers that are no pressure surfaces
        s0 = s0._replace(p_s=s0.p_s.replace(data=s0.p_s.data * (
            1.0 + 0.1 * jnp.sin(2.0 * mesh.lonCell) * jnp.cos(mesh.latCell))))
    e0 = _mpas_energy(s0, mesh, coord)

    def rel(parabolas, fixer):
        s = s0
        model = MPASPrimitiveEquationModel(mesh, coord, MPASPrimitiveEquationConfig(
            vertical_form="as83", fix_mass=False, energy_fixer=True,
            **({option: "mpas3" if option == "theta_horizontal_scheme" else "ppm"}
               if parabolas else {})))
        # the model refuses two of the options without the fixer: take it out here
        model.config = model.config._replace(energy_fixer=fixer)
        for _ in range(4):
            s = model.step(s, DT)
        return (_mpas_energy(s, mesh, coord) - e0) / e0

    centred, parabola, fixed = rel(False, False), rel(True, False), rel(True, True)
    assert abs(parabola - centred) > 1e-10, (centred, parabola)
    if option == "wind_vertical_scheme":
        assert parabola < centred
    assert abs(fixed) < 1e-13, fixed


def test_mpas_mass_fixer_is_energy_neutral_with_the_fixer(mpas):
    """The dry-mass fixer runs after physics, OUTSIDE the energy window (F15
    V8): with the fixer on, the energy its p_s shift changes comes back as
    heat, so a step whose fixer moves real mass still closes E."""
    mesh, sigma, s0 = mpas
    model = _mpas_model(mesh, sigma, True, fix_mass=True)
    target = model.compute_mass(s0) * (1.0 + 1.0e-5)   # the fixer adds mass
    on = model.step_pure(s0, DT, target_mass=target)[0]
    e0 = _mpas_energy(s0, mesh, sigma)
    rel_on = (_mpas_energy(on, mesh, sigma) - e0) / e0
    assert abs(rel_on) < 1e-13, rel_on
    # NON-VACUITY: the fixer moved ~1 Pa of air, whose energy at fixed T is
    # ~1e-5 of E (a dynamics-window-only fixer leaves exactly that open)
    dps = float(jnp.mean(on.p_s.data - _mpas_model(mesh, sigma, True)
                         .step(s0, DT).p_s.data))
    assert dps > 0.5, dps


def test_mpas_fixer_is_differentiable(mpas):
    mesh, sigma, s0 = mpas
    model = _mpas_model(mesh, sigma, True)

    def loss(T):
        out = model._step_jit(s0._replace(T=s0.T.replace(data=T)), DT,
                              None, None, None, None)[0]
        return jnp.sum(out.T.data * mesh.areaCell[:, None])

    g = jax.grad(loss)(s0.T.data)
    assert np.all(np.isfinite(np.asarray(g)))


def test_voronoi_fixer_gradient_matches_finite_differences(mpas):
    """The fixer's dT is linear in the energy integrals; its reverse-mode
    gradient w.r.t. the post-dynamics T and u passes check_grads (fp64)."""
    from jax.test_util import check_grads
    from legoesm.core.conservation import voronoi_energy_fixer_dT
    mesh, sigma, s0 = mpas
    s1 = _mpas_model(mesh, sigma, False).step(s0, DT)

    def f(T, u):
        post = s1._replace(T=s1.T.replace(data=T), u=s1.u.replace(data=u))
        return voronoi_energy_fixer_dT(s0, post, mesh, sigma, mesh.areaCell)

    check_grads(f, (s1.T.data, s1.u.data), order=1, modes=["rev"],
                eps=1e-3, atol=1e-10, rtol=1e-6)


def test_voronoi_helper_matches_serial_weights_under_a_split_area(mpas):
    """The MPI form (owned-area weight + a cross-rank sum of the three local
    integrals) is the serial result: two disjoint halves summed == whole."""
    from legoesm.core.conservation import voronoi_energy_fixer_dT
    mesh, sigma, s0 = mpas
    s1 = _mpas_model(mesh, sigma, False).step(s0, DT)
    # Resolve the deficit above reduction noise in the two global energies.
    # Cool only one half so a missing partition changes the correction.
    half = jnp.arange(mesh.nCells) < mesh.nCells // 2
    s1 = s1._replace(T=s1.T.replace(data=s1.T.data - 2.0 * half[:, None]))
    whole = float(voronoi_energy_fixer_dT(s0, s1, mesh, sigma, mesh.areaCell))
    parts = []

    def capture(x):          # stands in for the allreduce: record the partials
        parts.append(x)
        return x
    for m in (half, ~half):
        voronoi_energy_fixer_dT(s0, s1, mesh, sigma,
                                jnp.where(m, mesh.areaCell, 0.0), sum_fn=capture)
    tot = parts[0] + parts[1]
    split = float(energy_fixer_dT(tot[0], tot[1], tot[2]))
    np.testing.assert_allclose(split, whole, rtol=1e-12)
    assert whole > 0.0


# ---------------------------------------------------------------------------
# FV3-duo column lane (cubed sphere, structured)
# ---------------------------------------------------------------------------

DUO_N, DUO_NG, DUO_KM, DUO_DT = 12, 3, 5, 120.0


@pytest.fixture(scope="module")
def duo():
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, FV3DuoDynamicsModel)
    from legoesm.grids.factory import create_fv3_duo_grid
    grid = create_fv3_duo_grid(DUO_N, DUO_NG)
    dyn = FV3DuoDynamicsModel(grid, FV3DuoConfig(km=DUO_KM, n_split=2))
    return dyn, dyn.dcmip16_initial_state(n_tracers=3)


def _duo_columns(field6):
    ci = slice(DUO_NG, DUO_NG + DUO_N)
    return jnp.reshape(jnp.asarray(field6)[:, ci, ci], (-1, DUO_KM))


def _duo_column_energy(st):
    """[J/m^2] on the state's own layer masses, which rain takes off the
    hybrid coordinate until the next remap."""
    ke = 0.5 * (st.u.data ** 2 + st.v.data ** 2)
    return dycore_column_energy(st.T.data, ke,
                                _duo_columns(st.native["state"]["delp"]),
                                st.phis.data, st.p_s.data)


def _duo_energy(col, st):
    return float(jnp.sum(_duo_column_energy(st)
                         * jnp.asarray(col.mesh.areaCell)))


def _zero_physics(state, mesh, coord, phys_state=None, forcing=None):
    from legoesm.core.state import HydrostaticTendencies
    z2 = jnp.zeros_like(state.p_s.data)
    f = lambda like, nm: like.replace(data=jnp.zeros_like(like.data), name=nm)  # noqa: E731
    return HydrostaticTendencies(
        du_dt=f(state.u, "du"), dT_dt=f(state.T, "dT"),
        dv_dt=None if state.v is None else f(state.v, "dv"),
        dp_s_dt=state.p_s.replace(data=z2, name="dps"),
        dphis_dt=state.phis.replace(data=z2, name="dphis"))


@pytest.mark.parametrize("physics", [None, _zero_physics])
def test_duo_column_step_conserves_total_energy_with_the_fixer(duo, physics):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    dyn, ic = duo
    rel = {}
    for fixer in (False, True):
        col = FV3DuoColumnModel(dyn, energy_fixer=fixer)
        s0 = col.from_bundle(ic)
        e0 = _duo_energy(col, s0)
        s1 = col.step(s0, DUO_DT, physics_fn=physics)
        rel[fixer] = (_duo_energy(col, s1) - e0) / e0
    assert abs(rel[False]) > 1e-10, rel        # non-vacuous
    assert abs(rel[True]) < 1e-13, rel


def _move_vapour(layer_rates, charge=0.0):
    """Physics that only moves water: ``{layer: kg/m^2/s}`` of vapour (a
    negative sum is rain out, a positive one evaporation in), and books
    ``charge`` [W/m^2] of heat in the lowest layer, as the coupler's charge
    for the heat of the water arrives (#3157)."""
    def physics(state, mesh, coord, phys_state=None, forcing=None):
        dp = coord.layer_thickness_dp(state.p_s.data)
        rate = jnp.zeros_like(dp)
        for k, r in layer_rates.items():
            rate = rate.at[..., k].set(r * constants.g / dp[..., k])
        q_v = state.tracers["q_v"]
        heat = jnp.zeros_like(dp).at[..., -1].set(
            charge * constants.g / (constants.c_pd * dp[..., -1]))
        return _zero_physics(state, mesh, coord)._replace(
            dT_dt=state.T.replace(data=heat, name="dT"),
            tracer_tendencies={"q_v": q_v.replace(data=rate, name="dq_v")})
    return physics


def _heat_above_freezing(T, ke, dp):
    """Column energy [J/m^2] counted from water and air at 0 degC, without
    the height energy, which the water has on both sides of the surface."""
    return jnp.sum((constants.c_pd * (T - constants.T_freeze) + ke) * dp,
                   axis=-1) / constants.g


_MM_PER_DAY = 1.0 / 86400.0                                      # [kg/m^2/s]


@pytest.mark.parametrize("water, charge", [
    ("falls inside", 0.0), ("leaves", 0.0), ("enters", 0.0), ("cycle", 0.0),
    ("leaves", -40.0), ("enters", 40.0), ("kessler", 0.0)])
def test_duo_column_energy_closes_when_physics_moves_water(duo, water, charge):
    """FV3's update moves water at unchanged temperature, so the energy of
    the layer it arrives in comes for nothing, and leaves for nothing with
    the rain.  Over the physics the energy of EVERY column, counted from
    0 degC, may change by the heat the physics booked and by nothing else.

    FV3's update alone fails in every case with 3 mm/day; a fixer that starts
    from the hybrid coordinate's masses closes only the water that stays
    inside the column, one step late."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoDynamicsModel)
    from legoesm.atmosphere.physics.microphysics.config import (
        MicrophysicsConfig)
    from legoesm.atmosphere.physics.microphysics.integration import (
        make_microphysics_physics)
    from legoesm.core.fv3_native_physics_coupling import moist_cp_warm_rain
    from legoesm.grids.fv3_native_gridstruct import (
        FV3_C_LIQ, FV3_CP_AIR, FV3_CP_VAPOR)
    dt, rate, low = 600.0, 3.0 * _MM_PER_DAY, DUO_KM - 1
    moves = {"falls inside": {1: -rate, 3: rate}, "leaves": {1: -rate},
             "enters": {low: rate}, "cycle": {1: -rate, low: rate}}.get(water)
    physics = (_move_vapour(moves, charge) if moves else make_microphysics_physics(
        MicrophysicsConfig(scheme="kessler"), "mpas", dt=dt))
    dyn = FV3DuoDynamicsModel(duo[0].grid, duo[0].config._replace(moist=True))
    ic = dyn.dcmip16_initial_state(n_tracers=3)
    aloft = jnp.zeros_like(ic["q"][0]).at[..., 1:3].set(1e-3)
    rain = aloft if water == "kessler" else 0.0 * aloft
    dynamics, col = (FV3DuoColumnModel(dyn, energy_fixer=True)
                     for _ in range(2))
    area = jnp.asarray(col.mesh.areaCell)

    def total(per_column):
        return float(jnp.sum(per_column * area))
    s0 = col.from_bundle({**ic, "q": [ic["q"][0] + aloft, rain, rain]})
    for step in range(1, 8):
        e0 = _duo_energy(col, s0)
        s1 = dynamics.step(dynamics.from_bundle(s0.native), dt)
        s2 = col.step(s0, dt, physics_fn=physics)
        m1, m2 = (_duo_columns(s.native["state"]["delp"]) for s in (s1, s2))
        q_v1 = s1.tracers["q_v"].data
        q_v, q_c, q_r = (s2.tracers[k].data for k in ("q_v", "q_c", "q_r"))
        cvm = moist_cp_warm_rain(q_v, q_c, q_r, cp_air=FV3_CP_AIR,
                                 cp_vapor=FV3_CP_VAPOR, c_liq=FV3_C_LIQ)
        # FV3 warms on the heat capacity of moist air: c_pd / cvm of the heat
        booked = constants.c_pd / cvm[:, -1] * charge * dt
        if water == "kessler":
            booked = (constants.c_pd / cvm * constants.L_v * (
                q_v1 - q_v * m2 / m1) * m1).sum(axis=-1) / constants.g
        e1, e2 = (_heat_above_freezing(
            s.T.data, 0.5 * (s.u.data ** 2 + s.v.data ** 2), m)
            for s, m in ((s1, m1), (s2, m2)))
        tol = 1e-13 * float(_duo_column_energy(s1).max())
        assert moves or float(jnp.abs(booked).max()) > 1e6 * tol, step
        # the dynamics close over the globe, the physics in every column
        assert abs(total(_duo_column_energy(s1)) / e0 - 1.0) < 1e-13, step
        np.testing.assert_allclose(e2 - e1, booked, rtol=0, atol=10 * tol,
                                   err_msg=str(step))
        np.testing.assert_allclose(s2.u.data, s1.u.data, atol=1e-11)
        np.testing.assert_allclose(s2.v.data, s1.v.data, atol=1e-11)
        if moves:       # by one dT per column, on the prescribed masses
            warming = s2.T.data - s1.T.data
            if not charge:
                np.testing.assert_allclose(warming, warming[:, :1].repeat(
                    DUO_KM, axis=1), rtol=0, atol=1e-11)
            moved = np.zeros(DUO_KM)
            moved[list(moves)] = [r * dt for r in moves.values()]
            np.testing.assert_allclose(
                (m2 - m1) / constants.g, np.broadcast_to(moved, m1.shape),
                rtol=0, atol=1e-11)
        else:           # the column loses the rain the scheme reports
            np.testing.assert_allclose(
                (m1 - m2).sum(axis=-1) / constants.g,
                col._sfc_diag[2].data * dt, rtol=0, atol=1e-10)
        s0 = s2


_PS_WATER = {"leaves": {3: -1.0}, "enters": {NLEV - 1: 1.0},
             "cycle": {3: -1.0, NLEV - 1: 1.0}, "falls inside": {2: -1.0, 6: 1.0}}


def _water_books(lane, mpas, moves, charge, fixer=True):
    """``(gain, p_s change, energy the water took along)`` per column over one
    step of a ``p_s`` lane: with the physics of ``moves`` [3 mm/day] against
    physics that does nothing."""
    runs = []
    for fn in (_zero_physics, _move_vapour(
            {k: 3.0 * r * _MM_PER_DAY for k, r in moves.items()}, charge)):
        if lane == "mpas":
            mesh, sigma, s0 = mpas
            s0 = s0._replace(tracers={"q_v": s0.T.replace(
                data=jnp.full_like(s0.T.data, 0.01), name="q_v")})
            s = _mpas_model(mesh, sigma, fixer, fix_mass=True).step(
                s0, DT, physics_fn=fn)
            runs.append((s.T.data, kinetic_energy_cell_3d(s.u.data, mesh),
                         s.p_s.data))
        else:
            from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
                latlon_trisk_kinetic_energy)
            from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
                latlon_face_ke_weights)
            grid, sigma, s0 = _latlon_setup()
            # smooth: grid-scale noise at the poles amplifies the round-off
            # between the two compiled steps
            s0 = s0._replace(
                u=jnp.full_like(s0.u, 10.0), v=0.0 * s0.v, phis=0.0 * s0.phis,
                p_s=jnp.full_like(s0.p_s, 1.0e5),
                T=jnp.broadcast_to(s0.T.mean(1, keepdims=True), s0.T.shape),
                tracers={"q_v": jnp.full_like(s0.T, 0.01)})
            s = _latlon_step(grid, sigma, s0, fixer, fn, fix_mass=True,
                             vertical_form=lane.split()[1])
            ke = (latlon_trisk_kinetic_energy(
                s.u, s.v, *latlon_face_ke_weights(grid), jnp.asarray(grid.area))
                if lane == "latlon as83" else 0.5 * (
                    (0.5 * (s.u[:, 1:] + s.u[:, :-1])) ** 2
                    + (0.5 * (s.v[1:] + s.v[:-1])) ** 2))
            runs.append((s.T, ke, s.p_s))
    dp = [sigma.layer_thickness_dp(r[2]) for r in runs]
    e = [_heat_above_freezing(T, ke, m) for (T, ke, _), m in zip(runs, dp)]
    return (np.asarray(e[1] - e[0]), np.asarray(runs[1][2] - runs[0][2]),
            np.asarray(_heat_above_freezing(*runs[1][:2], dp[1] - dp[0])))


@pytest.mark.parametrize("water", list(_PS_WATER))
@pytest.mark.parametrize("charge", [0.0, 40.0], ids=["uncoupled", "coupled"])
@pytest.mark.parametrize("lane", ["mpas", "latlon as83", "latlon legacy"])
def test_the_air_keeps_no_energy_of_the_water(mpas, fp64_policy, lane, charge,
                                              water):
    """Rain and evaporation change ``p_s`` at unchanged temperature.  Counted
    from 0 degC every column may gain only the heat that was booked: nothing
    where no partner is charged (prescribed sea surface, slab ocean, land),
    the coupler's charge where there is one."""
    gain, dp_s, _ = _water_books(lane, mpas, _PS_WATER[water], charge)
    kg = 3.0 * _MM_PER_DAY * DT * sum(_PS_WATER[water].values())
    np.testing.assert_allclose(dp_s, constants.g * kg, rtol=0, atol=1e-7)
    # round-off of the column's whole energy; the defect is c_pd (T - T_freeze)
    # of 0.02 kg, some 100 J/m^2
    np.testing.assert_allclose(gain, charge * DT, rtol=0, atol=2e-2)


@pytest.mark.parametrize("lane", ["mpas", "latlon as83", "latlon legacy"])
def test_without_the_energy_fixer_the_water_keeps_its_energy(
        mpas, fp64_policy, lane):
    """FV3's form: what the rain takes along is what the air is short of."""
    gain, _, carried = _water_books(lane, mpas, _PS_WATER["leaves"], 0.0,
                                    fixer=False)
    assert np.abs(carried).max() > 400.0
    np.testing.assert_allclose(gain, carried, rtol=0, atol=2e-2)


def test_water_mass_energy_dT_gradient_and_zero_point():
    """The closed form: exact derivative, and nothing for water at 0 degC."""
    from legoesm.core.conservation import water_mass_energy_dT
    rng = np.random.default_rng(4)
    dp0 = jnp.asarray(rng.uniform(5e3, 2e4, (3, 6)))
    dp1 = dp0 * (1.0 + jnp.asarray(rng.uniform(-1e-2, 1e-2, (3, 6))))
    T = jnp.asarray(rng.uniform(210.0, 300.0, (3, 6)))
    ke = jnp.asarray(rng.uniform(0.0, 400.0, (3, 6)))
    dT = water_mass_energy_dT(T, ke, dp0, dp1)
    assert dT.shape == (3, 1) and float(jnp.abs(dT).max()) > 1e-3
    np.testing.assert_allclose(
        _heat_above_freezing(T + dT, ke, dp1) - _heat_above_freezing(T, ke, dp0),
        _heat_above_freezing(T, ke, dp0) * 0.0, rtol=0, atol=1e-6)
    still = water_mass_energy_dT(jnp.full_like(T, constants.T_freeze), 0.0 * ke,
                                 dp0, dp1)
    np.testing.assert_array_equal(np.asarray(still), 0.0)
    from jax.test_util import check_grads
    check_grads(water_mass_energy_dT, (T, ke, dp0, dp1), order=2, modes=["rev"],
                rtol=1e-6)


def test_a_pressure_tendency_without_water_returns_nothing(mpas):
    """``dp_s_dt`` is not water: the rule must not read it as rain."""
    mesh, sigma, s0 = mpas
    s0 = s0._replace(tracers={"q_v": s0.T.replace(
        data=jnp.full_like(s0.T.data, 0.01), name="q_v")})
    model, T, p_s = _mpas_model(mesh, sigma, True), [], []
    for tr, dp_s in (({}, 0.0), ({}, 10.0), (None, 10.0)):
        def push(state, mesh, coord, phys_state=None, forcing=None):
            t = _zero_physics(state, mesh, coord)
            return t._replace(tracer_tendencies=tr, dp_s_dt=t.dp_s_dt.replace(
                data=t.dp_s_dt.data + dp_s / DT))
        s = model.step(s0, DT, physics_fn=push)
        T.append(np.asarray(s.T.data)); p_s.append(np.asarray(s.p_s.data))
    for p in p_s[1:]:
        np.testing.assert_allclose(p - p_s[0], 10.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(T[1], T[0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(T[2], T[0], rtol=0, atol=1e-11)


def test_mpas_step_is_differentiable_in_the_rain(mpas):
    mesh, sigma, s0 = mpas
    s0 = s0._replace(tracers={"q_v": s0.T.replace(
        data=jnp.full_like(s0.T.data, 0.01), name="q_v")})
    model = _mpas_model(mesh, sigma, True)

    def rain(state, mesh, coord, phys_state=None, forcing=None):
        return _move_vapour({3: forcing["rate"]})(state, mesh, coord)

    def warmth(rate):
        s = model.step_pure(s0, DT, rain, forcing={"rate": rate})[0]
        return jnp.sum(s.T.data * mesh.areaCell[:, None]) / jnp.sum(mesh.areaCell)
    r, h = -1e-3, 1e-4
    g = float(jax.grad(warmth)(r))
    fd = (float(warmth(r + h)) - float(warmth(r - h))) / (2 * h)
    assert abs(g) > 1e-3 and abs(g / fd - 1.0) < 1e-5, (g, fd)


# ---------------------------------------------------------------------------
# lanes that do not run it refuse it
# ---------------------------------------------------------------------------

def test_unwired_lanes_refuse_the_fixer():
    from legoesm.driver.component_factory import (
        energy_fixer_wired, refuse_unwired_energy_fixer)
    from legoesm.driver.config import DycoreConfig, ExperimentConfig
    assert DycoreConfig().energy_fixer is True          # RULE 3: default = fix
    on = ExperimentConfig()
    assert energy_fixer_wired(on, "mpas_primitive_equations")
    duo_col = on._replace(dycore=on.dycore._replace(
        discretization="fv3_duo", column_lane=True))
    assert energy_fixer_wired(duo_col, "fv3_duo_primitive_equations")
    for solver in ("latlon_cgrid_primitive_equations",       # F15b
                   "mpas_compressible_euler"):
        assert energy_fixer_wired(on, solver)
        refuse_unwired_energy_fixer(on, solver)
    for solver in ("spectral_primitive_equations",
                   "spectral_compressible_euler", "fv3_duo_primitive_equations"):
        with pytest.raises(ValueError, match="energy_fixer"):
            refuse_unwired_energy_fixer(on, solver)
        off = on._replace(dycore=on.dycore._replace(energy_fixer=False))
        refuse_unwired_energy_fixer(off, solver)        # explicit opt-out


# ---------------------------------------------------------------------------
# Structured lanes (F15b): lat-lon C-grid and cube C-D grid hydrostatic cores
# ---------------------------------------------------------------------------

@pytest.fixture
def fp64_policy():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(prev)


def _gridded_energy(T, u, v, p_s, phis, sigma, area):
    ph = sigma.pressure_at_half(p_s)
    e = dycore_column_energy(T, 0.5 * (u ** 2 + v ** 2),
                             ph[..., 1:] - ph[..., :-1], phis, p_s)
    return float(jnp.sum(e * area))


def _latlon_setup():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonHydrostaticState)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_latlon_grid(n_lat=16, radius=constants.R_earth,
                              omega=constants.Omega)
    sigma = create_sigma_coordinate(n_levels=NLEV, dtype=jnp.float64)
    n_lat, n_lon = grid.n_lat, grid.n_lon
    rng = np.random.default_rng(0)
    lat = np.asarray(grid.lat)
    T = (280.0 - 30.0 * np.sin(lat)[:, None, None] ** 2
         + np.linspace(20.0, -20.0, NLEV)[None, None, :])
    state = CGridLatLonHydrostaticState(
        u=jnp.asarray(10.0 * rng.standard_normal((n_lat, n_lon + 1, NLEV))),
        v=jnp.asarray(5.0 * rng.standard_normal((n_lat + 1, n_lon, NLEV))),
        T=jnp.asarray(np.broadcast_to(T, (n_lat, n_lon, NLEV))
                      + 0.1 * rng.standard_normal((n_lat, n_lon, NLEV))),
        p_s=jnp.asarray(1.0e5 + 500.0 * rng.standard_normal((n_lat, n_lon))),
        phis=jnp.asarray(2.0e3 * rng.random((n_lat, n_lon))), tracers={})
    return grid, sigma, state


def _latlon_energy(s, grid, sigma):
    """Total energy of a C-grid state in the norm the default (Arakawa-
    Suarez) core conserves and its fixer closes: the TRiSK face-weighted KE
    (since 2026-11-29; the cell-centre view is the legacy form's)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_trisk_kinetic_energy)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_face_ke_weights)
    A_u, A_v = latlon_face_ke_weights(grid)
    area = jnp.asarray(grid.area)
    ke = latlon_trisk_kinetic_energy(s.u, s.v, A_u, A_v, area)
    ph = sigma.pressure_at_half(s.p_s)
    e = dycore_column_energy(s.T, ke, ph[..., 1:] - ph[..., :-1], s.phis,
                             s.p_s)
    return float(jnp.sum(e * area))


def _lid_work(s0, s1, grid, sigma):
    """The window's lid work [J] the default core on a moving-lid sigma
    coordinate exchanges and the fixer keeps (E(post) = E(pre) + W):
    ``as83_lid_window_work`` on the window's end points."""
    from legoesm.grids.vertical import as83_lid_moves, as83_lid_window_work
    if not as83_lid_moves(sigma):
        return 0.0
    def a(x):
        return jnp.asarray(getattr(x, "data", x))
    return float(jnp.sum(jnp.asarray(grid.area) * as83_lid_window_work(
        sigma, a(s0.T), a(s0.p_s), a(s1.T), a(s1.p_s), a(s0.phis))))


def _spy_lid_work(monkeypatch, grid):
    """Record the global lid work [J] the dycore fixer keeps in each window
    (the window is the dynamics; a later mass fixer moves p_s, hence the
    lid, OUTSIDE it, so endpoint lid work of the whole step is not it)."""
    import jax
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as M
    rec = []
    orig = M.as83_lid_window_work

    def spy(*a, **k):
        w = orig(*a, **k)
        jax.debug.callback(lambda x: rec.append(float(x)),
                           jnp.sum(jnp.asarray(grid.area) * w))
        return w
    monkeypatch.setattr(M, "as83_lid_window_work", spy)
    return rec


def _latlon_step(grid, sigma, state, fixer, physics_fn=None, fix_mass=False,
                 target_mass=None, **form):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel)
    # viscosity ON (the sink the fixer closes); no mass fixer, so the step's
    # only energy change is the dynamics window's (plus the physics)
    cfg = CGridLatLonPrimitiveEquationConfig(A_h=1.0e5, fix_mass=fix_mass,
                                             energy_fixer=fixer, **form)
    model = CGridLatLonPrimitiveEquationModel(grid, sigma, cfg, dt=DT)
    return model._step_cgrid(state, DT, target_mass, physics_fn, None)[0]


def test_latlon_step_conserves_total_energy_with_the_fixer(fp64_policy):
    grid, sigma, s0 = _latlon_setup()
    e0 = _latlon_energy(s0, grid, sigma)
    off = _latlon_step(grid, sigma, s0, False)
    on = _latlon_step(grid, sigma, s0, True)
    rel_off = (_latlon_energy(off, grid, sigma) - e0
               - _lid_work(s0, off, grid, sigma)) / e0
    # W at the pre-warming end point (the fixer evaluates it before its dT)
    rel_on = (_latlon_energy(on, grid, sigma) - e0
              - _lid_work(s0, off, grid, sigma)) / e0
    assert on.T.dtype == jnp.float64, on.T.dtype
    assert abs(rel_off) > 1e-10, rel_off       # non-vacuous
    assert abs(rel_on) < 1e-13, rel_on
    dT = np.asarray(on.T - off.T)               # a uniform heating, nothing else
    assert np.ptp(dT) < 1e-12 and dT.flat[0] != 0.0
    np.testing.assert_array_equal(np.asarray(on.u), np.asarray(off.u))


def test_latlon_mass_fixer_is_energy_neutral_with_the_fixer(fp64_policy,
                                                            monkeypatch):
    """The lat-lon dry-mass fixer (safety rails, after physics) sits outside
    the energy window (F15 V8): with the fixer on, its energy returns as heat
    (TRiSK KE of the face state, the default core's norm), so E changes by
    the dycore window's lid work alone."""
    grid, sigma, s0 = _latlon_setup()
    target = float(jnp.sum(s0.p_s * grid.area)) * (1.0 + 1.0e-5)
    e0 = _latlon_energy(s0, grid, sigma)
    rec = _spy_lid_work(monkeypatch, grid)
    on = _latlon_step(grid, sigma, s0, True, fix_mass=True, target_mass=target)
    jax.effects_barrier()                 # the spy records via a callback
    assert len(rec) == 1
    W = rec[0]
    rel_on = (_latlon_energy(on, grid, sigma) - e0 - W) / e0
    assert abs(rel_on) < 1e-13, rel_on
    # NON-VACUITY: the fixer moved ~1 Pa of air (energy ~1e-5 of E)
    dps = float(jnp.mean(on.p_s - _latlon_step(grid, sigma, s0, True).p_s))
    assert dps > 0.5, dps


def test_segment_mass_fixer_energy_dT_restores_the_energy():
    """The segment lanes' helper: E(T + dT, p_s_post) == E(T, p_s_pre) on the
    model's own layer masses; ``None`` when the model runs no fixer."""
    from collections import namedtuple

    from legoesm.core.conservation import SigmaLayers
    from legoesm.driver.compiled_segments import mass_fixer_energy_dT
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    grid = create_cubed_sphere(4)
    sig = SigmaLayers(jnp.asarray([0.2, 0.3, 0.5]))
    rng = np.random.default_rng(5)
    c, s2 = (6, 4, 4, 3), (6, 4, 4)
    T = jnp.asarray(260.0 + 10.0 * rng.random(c))
    u, v = (jnp.asarray(10.0 * rng.standard_normal(c)) for _ in range(2))
    phis = jnp.asarray(2.0e3 * rng.random(s2))
    ps0 = jnp.asarray(1.0e5 + 300.0 * rng.standard_normal(s2))
    ps1 = ps0 + 3.0                              # the fixer's uniform shift
    cfg = namedtuple("Cfg", "energy_fixer")
    model = namedtuple("Model", "config sigma_coord")
    dT = mass_fixer_energy_dT(model(cfg(True), sig), T, u, v, phis, ps0, ps1,
                              grid)
    area = grid.area.astype(jnp.float64)
    e0 = _gridded_energy(T, u, v, ps0, phis, sig, area)
    np.testing.assert_allclose(
        _gridded_energy(T + dT, u, v, ps1, phis, sig, area), e0, rtol=1e-14)
    # NON-VACUITY: the shift alone changes E by ~3e-5 of it
    assert abs(_gridded_energy(T, u, v, ps1, phis, sig, area) - e0) / e0 > 1e-5
    assert mass_fixer_energy_dT(model(cfg(False), sig), T, u, v, phis, ps0,
                                ps1, grid) is None


def test_operator_split_lane_mass_fixer_is_energy_neutral(fp64_policy,
                                                          monkeypatch):
    """The lat-lon operator-split segment step (serial layout of the lat-band
    SPMD lane): its dry-mass fixer runs after the dycore's energy window; with
    the fixer on and no physics, the step closes E although the fixer moves
    real mass (anchor offset by 1e-5)."""
    import dataclasses

    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationModel)
    from legoesm.driver.sharded_operator_split_step import (
        make_sharded_operator_split_step)
    from tests.parallel.test_atm_latlon_operator_split_spmd import (
        _build_harness, _mock_step_unified_stateful)
    m0, statics, carry, forcing = _build_harness()
    model = CGridLatLonPrimitiveEquationModel(
        m0.grid, m0.sigma_coord, m0.config._replace(energy_fixer=True))

    def no_physics(*a, **k):
        out, held, tl = _mock_step_unified_stateful(*a, **k)
        z = jnp.zeros_like
        return out._replace(dT_dt=z(out.dT_dt), dq_v_dt=z(out.dq_v_dt),
                            precip=z(out.precip)), held, tl

    statics = dataclasses.replace(statics, step_unified=no_physics,
                                  do_sat_adjust=False, qv_smooth_coeff=0.0)
    carry = carry._replace(target_mass=carry.target_mass * (1.0 + 1.0e-5))
    step = make_sharded_operator_split_step(
        model, None, statics, fix_mass=True, rad_update_steps=1, start_day=0.0)
    rec = _spy_lid_work(monkeypatch, model.grid)
    out = step(carry, forcing)
    jax.effects_barrier()                 # the spy records via a callback
    sig, area = model.sigma_coord, model.grid.area

    def E(c):
        return _gridded_energy(c.T, c.u, c.v, c.p_s, c.phis, sig, area)

    # the default core on this moving-lid sigma keeps the window's lid work
    assert len(rec) == (1 if model.config.vertical_form.startswith("as83")
                        else 0)
    W = sum(rec)
    e0 = E(carry)
    assert abs(E(out) - e0 - W) / e0 < 1e-13, (E(out) - e0 - W) / e0
    # NON-VACUITY: the fixer added ~1 Pa of air (energy ~1e-5 of E)
    assert float(jnp.mean(out.p_s - carry.p_s)) > 0.5


def test_latlon_cell_centre_step_closes_the_driver_view(fp64_policy):
    """The driver's lanes hand the lat-lon core a CELL-CENTRE state (cell ->
    face -> cell each step): the closed window is that state, so the
    projection's own KE change is fixed too."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel,
        cgrid_to_hydrostatic)
    grid, sigma, c0 = _latlon_setup()
    s0 = cgrid_to_hydrostatic(c0, grid)

    def E(h):
        return _gridded_energy(h.T.data, h.u.data, h.v.data, h.p_s.data,
                               h.phis.data, sigma, grid.area)
    e0, rel, W = E(s0), {}, None
    for fixer in (False, True):
        model = CGridLatLonPrimitiveEquationModel(
            grid, sigma, CGridLatLonPrimitiveEquationConfig(
                A_h=1.0e5, fix_mass=False, energy_fixer=fixer), dt=DT)
        s1 = model.step(s0, DT)
        if W is None:       # fixer-off end point = the pre-warming window end
            W = _lid_work(s0, s1, grid, sigma)
        rel[fixer] = (E(s1) - e0 - W) / e0
    assert abs(rel[False]) > 1e-10, rel       # non-vacuous
    assert abs(rel[True]) < 1e-13, rel


def test_latlon_fixer_runs_before_the_physics(fp64_policy):
    """A known physics source (uniform +1e-4 K/s) stays in the budget: the
    fixer closes only the dynamics window, then the physics adds c_pd*M*dT."""
    from legoesm.core.state import HydrostaticTendencies
    grid, sigma, s0 = _latlon_setup()
    rate = 1.0e-4

    def heat(state, grid_, coord, phys_state=None):
        z = lambda f, nm: f.replace(data=jnp.zeros_like(f.data), name=nm)  # noqa: E731
        return HydrostaticTendencies(
            du_dt=z(state.u, "du"), dv_dt=z(state.v, "dv"),
            dT_dt=state.T.replace(data=jnp.full_like(state.T.data, rate),
                                  name="dT"),
            dp_s_dt=z(state.p_s, "dps"), dphis_dt=z(state.phis, "dphis"))
    e0 = _latlon_energy(s0, grid, sigma)
    on = _latlon_step(grid, sigma, s0, True, physics_fn=heat)
    ph = sigma.pressure_at_half(on.p_s)
    mass = float(jnp.sum(jnp.sum(ph[..., 1:] - ph[..., :-1], -1)
                         / constants.g * grid.area))
    source = constants.c_pd * rate * DT * mass
    W = _lid_work(s0, _latlon_step(grid, sigma, s0, False), grid, sigma)
    np.testing.assert_allclose(_latlon_energy(on, grid, sigma) - e0 - W,
                               source, rtol=1e-9)


def test_gridded_fixer_gradient_matches_finite_differences(fp64_policy):
    from jax.test_util import check_grads
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        cgrid_to_hydrostatic)
    from legoesm.core.conservation import gridded_energy_fixer_dT
    grid, sigma, s0 = _latlon_setup()
    s1 = _latlon_step(grid, sigma, s0, False)
    h0, h1 = cgrid_to_hydrostatic(s0, grid), cgrid_to_hydrostatic(s1, grid)
    pre = (h0.T.data, h0.u.data, h0.v.data, h0.p_s.data, h0.phis.data)

    def f(T, u):
        return gridded_energy_fixer_dT(
            pre, (T, u, h1.v.data, h1.p_s.data, h1.phis.data), grid, sigma)

    check_grads(f, (h1.T.data, h1.u.data), order=1, modes=["rev"],
                eps=1e-3, atol=1e-10, rtol=1e-6)


CUBE_N, CUBE_NLEV = 8, 5


@pytest.mark.parametrize("grid_type,disc,solver_cfg", [
    ("latlon", "latlon_cgrid", "CGridLatLonPrimitiveEquationConfig"),
])
def test_factory_hands_the_switch_to_the_core(grid_type, disc, solver_cfg):
    """The DEFAULT driver config builds the core with the fixer ON (RULE 3),
    and the explicit opt-out reaches it as OFF."""
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    from legoesm.grids.vertical import create_sigma_coordinate
    if grid_type == "latlon":
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(n_lat=16, radius=constants.R_earth,
                                  omega=constants.Omega)
    else:
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        grid = create_cubed_sphere(8)
    sigma = create_sigma_coordinate(5)
    for flag in (True, False):
        cfg = ExperimentConfig(
            grid=GridConfig(grid_type=grid_type, resolution=8, nlev=5),
            dycore=DycoreConfig(discretization=disc, dt=300.0,
                                energy_fixer=flag),
            days=1)
        model = create_atmosphere_dycore(cfg, grid, sigma)
        assert type(model.config).__name__ == solver_cfg
        assert model.config.energy_fixer is flag
    assert DycoreConfig().energy_fixer is True


def test_dry_mass_fix_energy_uses_trisk_ke_for_a_native_face_carry():
    """A +U/-U face mode has zero cell-centre wind but TRiSK KE; the dry-mass
    correction moves layer mass carrying it.  With the native face state
    under the Arakawa-Suarez core, ``native_face_trisk_ke`` makes the mass
    fixer's energy return close the TRiSK total energy (codex merge review
    MEDIUM); the cell-centre return leaves that KE change unreturned."""
    import types
    import jax
    import jax.numpy as jnp
    import numpy as np
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_trisk_kinetic_energy)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel,
        _face_to_cell_u, _face_to_cell_v, latlon_face_ke_weights)
    from legoesm.core.conservation import dycore_column_energy
    from legoesm.core.field import Field
    from legoesm.driver.compiled_segments import (
        mass_fixer_energy_dT, native_face_trisk_ke)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import standard_hybrid_levels
    grid = create_latlon_grid(12, 24)
    coord = standard_hybrid_levels(6)
    model = CGridLatLonPrimitiveEquationModel(
        grid, coord, CGridLatLonPrimitiveEquationConfig(energy_fixer=True))
    nj, ni, nl = 12, 24, 6
    u = 20.0 * (-1.0) ** np.arange(ni + 1)[None, :, None] * np.ones((nj, 1, nl))
    u[:, -1] = u[:, 0]
    v = np.zeros((nj + 1, ni, nl))
    u, v = jnp.asarray(u), jnp.asarray(v)
    T = jnp.full((nj, ni, nl), 260.0)
    phis = jnp.zeros((nj, ni))
    ps0 = jnp.full((nj, ni), 1.0e5)
    ps1 = ps0 * 1.001
    u_cc, v_cc = _face_to_cell_u(u), _face_to_cell_v(v)
    assert float(jnp.max(jnp.abs(u_cc))) < 1e-12        # invisible at centres
    dyn = types.SimpleNamespace(u_f=Field(u, name="u_f", dims=()),
                                v_f=Field(v, name="v_f", dims=()))
    ke = native_face_trisk_ke(model, dyn, grid)
    assert ke is not None
    A_u, A_v = latlon_face_ke_weights(grid)
    area = jnp.asarray(grid.area)
    K = latlon_trisk_kinetic_energy(u, v, A_u, A_v, area)

    def E(TT, ps):
        ph = coord.pressure_at_half(ps)
        return float(jnp.sum(area * dycore_column_energy(
            TT, K, ph[..., 1:] - ph[..., :-1], phis, ps)))
    E0 = E(T, ps0)
    dT = mass_fixer_energy_dT(model, T, u_cc, v_cc, phis, ps0, ps1, grid,
                              ke=ke)
    dT_cc = mass_fixer_energy_dT(model, T, u_cc, v_cc, phis, ps0, ps1, grid)
    gap = abs(E(T + dT_cc, ps1) - E0)
    assert gap > 1e-9 * abs(E0)                          # non-vacuity
    assert abs(E(T + dT, ps1) - E0) < 1e-6 * gap
    # legacy form: no override (cell-centre window unchanged)
    legacy = CGridLatLonPrimitiveEquationModel(
        grid, coord, CGridLatLonPrimitiveEquationConfig(
            energy_fixer=True, vertical_form="legacy"))
    assert native_face_trisk_ke(legacy, dyn, grid) is None


@pytest.mark.parametrize("state_dtype", ["float64", "float32"])
def test_cut_face_copy_energy_is_returned_exactly(state_dtype):
    """A band's own copy of a cut v face differs from the copy the carry
    keeps (deliberately mismatched here): ``_native_face_energy_return`` +
    ``mass_fixer_energy_dT`` at unchanged p_s (fix_mass off) return exactly
    the mass-weighted KE change, formed per column (codex merge review
    MEDIUM: not rounded against the total energy, also with an fp32 state)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_trisk_kinetic_energy)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel,
        latlon_face_ke_weights)
    from legoesm.driver.compiled_segments import mass_fixer_energy_dT
    from legoesm.driver.sharded_operator_split_step import (
        _native_face_energy_return)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import standard_hybrid_levels
    dt_ = jnp.dtype(state_dtype)
    grid = create_latlon_grid(12, 24)
    coord = standard_hybrid_levels(6)
    model = CGridLatLonPrimitiveEquationModel(
        grid, coord, CGridLatLonPrimitiveEquationConfig(energy_fixer=True))
    rng = np.random.default_rng(3)
    nj, ni, nl = 12, 24, 6
    u = jnp.asarray(10.0 * rng.standard_normal((nj, ni + 1, nl)), dt_)
    v = 10.0 * rng.standard_normal((nj + 1, ni, nl))
    v[0] = v[-1] = 0.0
    v_kept = v.copy()
    v_kept[6] = 0.9 * v[6]                        # the other band's copy
    v, v_kept = jnp.asarray(v, dt_), jnp.asarray(v_kept, dt_)
    T = jnp.full((nj, ni, nl), 260.0, dt_)
    p_s = jnp.asarray(1.0e5 + 500.0 * rng.standard_normal((nj, ni)), dt_)
    phis = jnp.zeros((nj, ni), dt_)
    ke, cut = _native_face_energy_return(model, grid, u, v, v_kept, p_s)
    dT = mass_fixer_energy_dT(model, T, None, None, phis, p_s, p_s, grid,
                              ke=ke, extra_deficit=cut)
    # expected: the global mass-weighted KE change in fp64, over c_pd * mass
    A_u, A_v = latlon_face_ke_weights(grid)
    area = np.asarray(grid.area, np.float64)
    f64 = lambda x: jnp.asarray(x, jnp.float64)
    dK = (latlon_trisk_kinetic_energy(f64(u), f64(v), A_u, A_v, area)
          - latlon_trisk_kinetic_energy(f64(u), f64(v_kept), A_u, A_v, area))
    ph = coord.pressure_at_half(f64(p_s))
    dp = np.asarray(ph[..., 1:] - ph[..., :-1])
    W = float(np.sum(area[..., None] * np.asarray(dK) * dp)) / constants.g
    mass = float(np.sum(area[..., None] * dp)) / constants.g
    want = W / (constants.c_pd * mass)
    assert abs(W) > 0.0
    np.testing.assert_allclose(float(jnp.mean(dT)), want,
                               rtol=1e-10 if state_dtype == "float64" else 1e-5)


@pytest.mark.parametrize("vertical_form", ["legacy", "as83"])
def test_own_base_sponge_step_closes_energy_and_mass(mpas, monkeypatch, vertical_form):
    """Own-base with background off returns the lost energy as heat (fp64)."""
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas as M
    mesh, sigma, s0 = mpas
    if vertical_form == "as83":
        from legoesm.grids.vertical import standard_hybrid_levels
        sigma = standard_hybrid_levels(NLEV)
    cfg = M.MPASPrimitiveEquationConfig(
        nu_del2=0.0, nu_del4=0.0, K_h=0.0,
        sponge_del2_base=2.0e5,
        sponge_del2_top_layers=2, sponge_del2_top_factor=8.0,
        fix_mass=False, energy_fixer=True, vertical_form=vertical_form)
    model = M.MPASPrimitiveEquationModel(mesh, sigma, cfg)
    on = model.step(s0, DT)
    e0 = _mpas_energy(s0, mesh, sigma)
    rel_on = (_mpas_energy(on, mesh, sigma) - e0) / e0
    assert abs(rel_on) < 1e-13, rel_on
    g = jax.grad(lambda T: jnp.sum(model.step_pure(
        s0._replace(T=s0.T.replace(data=T)), DT)[0].T.data))(s0.T.data)
    assert np.all(np.isfinite(np.asarray(g))) and np.any(np.asarray(g) != 0.0)
    # Isolate the same window with its heat return planted out. Different
    # model instance gives a fresh JIT trace of the patched helper.
    monkeypatch.setattr(M, "voronoi_energy_fixer_dT", lambda *a, **k: jnp.asarray(0.0))
    off = M.MPASPrimitiveEquationModel(mesh, sigma, cfg).step(s0, DT)
    rel_off = (_mpas_energy(off, mesh, sigma) - e0) / e0
    assert abs(rel_off) > 1e-10, rel_off
    dT = np.asarray(on.T.data - off.T.data)
    assert np.ptp(dT) < 1e-12 and dT.flat[0] != 0.0
    np.testing.assert_array_equal(on.u.data, off.u.data)
    m0 = float(model.compute_mass(s0))
    mass_residual = (float(model.compute_mass(on)) - m0) / m0
    assert abs(mass_residual) < 1e-13, mass_residual
    print(f"OWN_BASE_BUDGET form={vertical_form} E0_J={e0:.17g} "
          f"unheated_relative={rel_off:.17g} closed_relative={rel_on:.17g} "
          f"mass_relative={mass_residual:.17g} heat_K={dT.flat[0]:.17g}")
