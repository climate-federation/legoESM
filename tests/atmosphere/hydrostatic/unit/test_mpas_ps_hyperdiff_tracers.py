"""Tracer mass moves with the MPAS surface-pressure hyperdiffusion.

``nu_del4_ps`` moves air mass between cells (dB_k of the p_s change in each
layer) but used to leave q fixed, so tracer mass q*dp changed: on the 2-degree
AMIP it removed 0.0665 mm/day of water (2.4 % of evaporation).  With
``ps_hyperdiff_moves_tracers`` the tracer mass moves with the same edge flux.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

NU4 = 1.0e15


@pytest.fixture(autouse=True)
def fp64_policy():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    saved = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(saved)


def _state():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    from legoesm.atmosphere.idealized.held_suarez_topo import held_suarez_topo_init_mpas
    from legoesm.core.field import Field
    from legoesm.grids.vertical import make_hybrid_levels
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(3)
    coord = make_hybrid_levels(10, p_top_Pa=2000.0)
    cfg = MPASPrimitiveEquationConfig(fix_mass=False, nu_vert4_T=0.0, nu_del4_ps=NU4)
    state = held_suarez_topo_init_mpas(mesh, coord)
    model = MPASPrimitiveEquationModel(mesh, coord, cfg)
    for _ in range(3):
        state = model.step(state, 300.0)
    sh = state.T.data.shape
    lat = np.asarray(mesh.latCell)[:, None]
    k = np.arange(sh[1])[None, :]
    qv = jnp.asarray(1e-2 * np.exp(-(sh[1] - 1 - k) * 0.6) * (1.0 + 0.5 * np.cos(3 * lat)))
    mk = lambda a, nm: Field(data=a, name=nm, dims=("nCells", "nlev"), units="kg/kg")  # noqa: E731
    return mesh, coord, cfg, state._replace(tracers={"q_v": mk(qv, "q_v")})


def _rate(t, state, mesh, coord):
    from legoesm.grids.vertical import dp_from_hybrid
    q = state.tracers["q_v"].data
    dp = dp_from_hybrid(coord, state.p_s.data)
    dB = jnp.diff(coord.B_half)
    r = mesh.areaCell[:, None] * (dp * t.tracer_tendencies["q_v"].data
                                  + q * dB[None, :] * t.dp_s_dt.data[:, None])
    scale = float(jnp.sum(jnp.abs(mesh.areaCell[:, None] * dp * t.tracer_tendencies["q_v"].data)))
    return abs(float(jnp.sum(r))) / scale


@pytest.mark.parametrize("on", [True, False])
def test_global_tracer_mass_with_ps_hyperdiffusion(on):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import mpas_hydrostatic_tendencies
    mesh, coord, cfg, state = _state()
    t = mpas_hydrostatic_tendencies(
        state, mesh, coord, cfg._replace(ps_hyperdiff_moves_tracers=on), None, 0.0)
    rel = _rate(t, state, mesh, coord)
    if on:
        assert rel < 1e-12, rel
    else:
        assert rel > 1e-6, rel                 # control: the old form leaks


def test_multistep_global_water():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationModel
    from legoesm.grids.vertical import dp_from_hybrid
    drift = {}
    for on in (True, False):
        mesh, coord, cfg, state = _state()
        model = MPASPrimitiveEquationModel(mesh, coord, cfg._replace(ps_hyperdiff_moves_tracers=on))
        w = lambda s: float(jnp.sum(mesh.areaCell[:, None] * dp_from_hybrid(coord, s.p_s.data)  # noqa: E731
                                    * s.tracers["q_v"].data))
        w0 = w(state)
        for _ in range(20):
            state = model.step(state, 300.0)
        drift[on] = abs(w(state) - w0) / w0
    assert drift[True] < 1e-11, drift
    assert drift[False] > 100.0 * drift[True], drift


def test_uniform_tracer_stays_uniform():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import mpas_hydrostatic_tendencies
    mesh, coord, cfg, state = _state()
    f = state.tracers["q_v"]
    st = state._replace(tracers={"q_v": f.replace(data=jnp.full_like(f.data, 3e-3))})
    t = mpas_hydrostatic_tendencies(st, mesh, coord, cfg, None, 0.0)
    assert float(jnp.max(jnp.abs(t.tracer_tendencies["q_v"].data))) < 1e-17
    # control: the hyperdiffusion is active on this state
    assert float(jnp.max(jnp.abs(
        mpas_hydrostatic_tendencies(st, mesh, coord, cfg, None, 0.0).dp_s_dt.data
        - mpas_hydrostatic_tendencies(st, mesh, coord, cfg._replace(nu_del4_ps=0.0),
                                      None, 0.0).dp_s_dt.data))) > 0.0


def test_dry_dynamics_unchanged():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import mpas_hydrostatic_tendencies
    mesh, coord, cfg, state = _state()
    a = mpas_hydrostatic_tendencies(state, mesh, coord, cfg, None, 0.0)
    b = mpas_hydrostatic_tendencies(
        state, mesh, coord, cfg._replace(ps_hyperdiff_moves_tracers=False), None, 0.0)
    for x, y in ((a.dp_s_dt, b.dp_s_dt), (a.dT_dt, b.dT_dt), (a.du_dt, b.du_dt)):
        np.testing.assert_array_equal(np.asarray(x.data), np.asarray(y.data))
    assert float(jnp.max(jnp.abs(a.tracer_tendencies["q_v"].data
                                 - b.tracer_tendencies["q_v"].data))) > 0.0


def test_gradient_through_new_path():
    from jax.test_util import check_grads
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import mpas_hydrostatic_tendencies
    mesh, coord, cfg, state = _state()
    f0 = state.tracers["q_v"]

    def g(q):
        st = state._replace(tracers={"q_v": f0.replace(data=q)})
        return mpas_hydrostatic_tendencies(st, mesh, coord, cfg, None, 0.0).tracer_tendencies["q_v"].data

    def g_off(q):
        st = state._replace(tracers={"q_v": f0.replace(data=q)})
        return mpas_hydrostatic_tendencies(
            st, mesh, coord, cfg._replace(ps_hyperdiff_moves_tracers=False),
            None, 0.0).tracer_tendencies["q_v"].data
    v = jnp.asarray(np.random.default_rng(0).normal(size=f0.data.shape))  # a uniform tangent is (correctly) untouched
    d_on = jax.jvp(g, (f0.data,), (v,))[1]
    d_off = jax.jvp(g_off, (f0.data,), (v,))[1]
    assert bool(jnp.all(jnp.isfinite(d_on))) and float(jnp.max(jnp.abs(d_on - d_off))) > 0.0
    # The new term (on - off) is linear in q; the rest of the tracer tendency
    # carries the slope-limited vertical transport, whose kinks spoil finite
    # differences, so the gradient check targets the new term alone.
    check_grads(lambda q: g(q) - g_off(q), (f0.data,), order=1, modes=("fwd", "rev"))
