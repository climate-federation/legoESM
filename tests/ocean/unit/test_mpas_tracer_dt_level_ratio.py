"""Depth-dependent tracer time step on the MPAS ocean (MITgcm dTtracerLev).

MPASOceanConfig.tracer_dt_level_ratio gives level k the tracer step
dt * r_k.  Oracle: MITgcm (5105a790) TIMESTEP_TRACER (gT = T + deltaTLev(k)*gT),
GAD_IMPLICIT_R (row k of the implicit vertical solve scaled by deltaTLev(k)),
gad_advection (the vertical flux at the top face of level k uses deltaTLev(k)).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import legoesm.ocean.dynamics.ocean_model_mpas as omm
import numpy as np
import pytest
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.init_mpas import rest_state_mpas_ocean
from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.physics.lateral_mixing import mle_mpas
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
from legoesm.ocean.physics.lateral_mixing.mle import MLEConfig
from legoesm.ocean.physics.vertical_mixing.implicit_solver import (
    implicit_vertical_diffusion_ocean,
)
from legoesm.ocean.sponge import SpongeForcing
from legoesm.ocean.vertical import (
    create_ocean_z_star,
    flux_form_vertical_tracer_advection_tvd,
)

jax.config.update("jax_enable_x64", True)

NLEV = 5
R = (1.0, 1.0, 2.0, 5.0, 10.0)


@pytest.fixture(scope="module")
def mesh():
    return create_voronoi_mesh(subdivision_level=2)


@pytest.fixture(scope="module")
def z_coord():
    return create_ocean_z_star(n_levels=NLEV, H_max=500.0, dz_surface=20.0,
                               dz_deep=200.0)


def _state(mesh, z_coord, T_surf=20.0, T_deep=2.0):
    s = rest_state_mpas_ocean(mesh, z_coord, T_water_init_C=T_surf,
                              T_deep=T_deep, S_uniform=35.0, H_max=500.0,
                              land_lat_threshold=90.0)
    # the default storage policy is fp32; the production run is fp64
    return jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x, s)


def _model(mesh, z_coord, ratio, **kw):
    cfg = dict(A_h=1e3, n_barotropic_substeps=5, use_conservation_fixer=False)
    cfg.update(kw)
    return MPASOceanModel(mesh, z_coord,
                          MPASOceanConfig(tracer_dt_level_ratio=ratio, **cfg))


def test_implicit_solve_equals_mitgcm_row_scaled_matrix():
    """dz/r into the shared solver == the dense GAD_IMPLICIT_R system whose
    row k carries dt*r_k on BOTH of its interfaces."""
    rng = np.random.default_rng(0)
    n, dt = 6, 900.0
    r = np.array([1.0, 1.0, 3.0, 7.0, 12.0, 20.0])
    dz = rng.uniform(20.0, 400.0, n)
    dzh = rng.uniform(20.0, 400.0, n - 1)
    K = rng.uniform(1e-4, 1e-1, n - 1)
    T = rng.normal(10.0, 5.0, n)
    A = np.eye(n)
    for k in range(n):
        if k > 0:
            c = dt * r[k] * K[k - 1] / (dz[k] * dzh[k - 1])
            A[k, k - 1] -= c
            A[k, k] += c
        if k < n - 1:
            c = dt * r[k] * K[k] / (dz[k] * dzh[k])
            A[k, k + 1] -= c
            A[k, k] += c
    want = np.linalg.solve(A, T)
    got = implicit_vertical_diffusion_ocean(
        jnp.asarray(T), jnp.asarray(K), jnp.asarray(dz / r), jnp.asarray(dzh), dt)
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12, atol=0.0)


def test_model_implicit_diffusion_keeps_the_row_scaled_invariant(mesh, z_coord):
    """Stratified rest ocean, only the implicit vertical diffusion acts.  The
    row-scaled solve conserves sum_k dz_k T_k / r_k per column (MITgcm's
    accelerated system), not sum_k dz_k T_k.  Off: the heat that lifts the mixed
    water."""
    s0 = _state(mesh, z_coord)
    dz = np.asarray(z_coord.dz_ref)
    r = np.asarray(R)
    m = _model(mesh, z_coord, R, K_v=1e-2, frictional_heating=False)
    on = m.step(m.seed_accel_sink(s0), 3600.0)
    T0, T1 = np.asarray(s0.T.data), np.asarray(on.T.data)
    assert np.abs(T1 - T0)[:, 2:].max() > 1e-3       # the deep column did mix
    np.testing.assert_allclose((T1 * dz / r).sum(-1), (T0 * dz / r).sum(-1),
                               rtol=1e-13)
    assert np.abs((T1 * dz).sum(-1) - (T0 * dz).sum(-1)).max() > 1e-3


def test_vertical_tvd_interface_uses_level_below_dt():
    """Per-level dt: the interface above level k takes level k's step.  With
    dt = (100, 7000, 7000, 7000) every interface takes 7000; taking the level
    above would give the top interface 100."""
    T = jnp.array([[12.0, 9.0, 5.0, 2.0], [1.0, 4.0, 8.0, 9.0]])
    w = jnp.array([[0.0, 2e-3, 1.5e-3, 1e-3, 0.0], [0.0, -2e-3, -1.5e-3, -1e-3, 0.0]])
    h = jnp.array([[50.0, 60.0, 80.0, 100.0], [50.0, 60.0, 80.0, 100.0]])
    got = flux_form_vertical_tracer_advection_tvd(
        T, w, h, jnp.array([100.0, 7000.0, 7000.0, 7000.0]))
    want = flux_form_vertical_tracer_advection_tvd(T, w, h, 7000.0)
    other = flux_form_vertical_tracer_advection_tvd(T, w, h, 100.0)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert not np.array_equal(np.asarray(want)[:, 0], np.asarray(other)[:, 0])


@pytest.mark.parametrize("slot", ["tendencies", "gm", "mle"])
def test_explicit_tendency_advances_with_r_k(mesh, z_coord, monkeypatch, slot):
    """A frozen explicit tendency (the model's dT_dt, or the GM or MLE slot,
    patched to a constant) on a horizontally uniform rest state:
    increment_on / increment_off == r_k."""
    def const_tend(T, S, *a, **k):
        return jnp.full_like(T, 1e-6), jnp.zeros_like(S)
    # K_v=0: the ON increment differs by level, and vertical diffusion of
    # that difference would mix it (the implicit test covers the solve).  Off:
    # the heat that lifts the exchanged water
    kw = dict(K_v=0.0, frictional_heating=False)
    if slot == "gm":
        monkeypatch.setattr(omm, "gm_redi_tracer_tendency_mpas", const_tend)
        kw["gm_redi"] = GMRediConfig()
    if slot == "mle":
        monkeypatch.setattr(mle_mpas, "mle_tracer_tendency_mpas", const_tend)
        kw["mle"] = MLEConfig()
    s0 = _state(mesh, z_coord, 10.0, 10.0)
    dt = 3600.0
    incs = []
    for ratio in (None, R):
        m = _model(mesh, z_coord, ratio, **kw)
        if slot == "tendencies":
            base = m.tendencies

            def frozen(*a, _base=base, **k):
                t = _base(*a, **k)
                return t._replace(dT_dt=t.dT_dt.replace(
                    data=jnp.full_like(t.dT_dt.data, 1e-6)))
            m.tendencies = frozen
        incs.append(np.asarray(m.step(m.seed_accel_sink(s0), dt).T.data - s0.T.data))
    wet = np.asarray(s0.land_mask.data) > 0.5
    d_off, d_on = incs[0][wet], incs[1][wet]
    np.testing.assert_allclose(d_off, 1e-6 * dt, rtol=1e-9)
    np.testing.assert_allclose(d_on, d_off * np.asarray(R), rtol=1e-9)


def _moving_state_and_rain(mesh, z_coord):
    s0 = _state(mesh, z_coord, 10.0, 10.0)
    rng = np.random.default_rng(1)
    u = jnp.asarray(rng.normal(0.0, 0.05, s0.u.data.shape))
    s0 = s0._replace(u=s0.u.replace(data=u))
    lat = np.asarray(mesh.latCell)
    fw = FreshwaterForcing(precip=jnp.asarray(1e-3 * (1.0 + np.sin(lat))),
                           evap=jnp.zeros(mesh.nCells),
                           runoff=jnp.zeros(mesh.nCells),
                           ice_fw=jnp.zeros(mesh.nCells))
    return s0, fw


@pytest.mark.parametrize("closure", ["virtual_salt_flux", "real_freshwater"])
def test_uniform_tracer_under_rain_matches_unaccelerated(mesh, z_coord, closure):
    """Uniform T/S, moving water, uneven rain: transport moves nothing, so
    the only change is the z-star freshwater spread (and, for real
    freshwater, its surface dilution pair), which keeps dt.  The accelerated
    step must equal the unaccelerated one at every level."""
    s0, fw = _moving_state_and_rain(mesh, z_coord)
    # K_v=0: no vertical diffusion of the surface virtual-salt anomaly into
    # the accelerated levels (that part is checked by the matrix test)
    kw = dict(tracer_advection="tvd", K_v=0.0, freshwater_closure=closure)
    off = _model(mesh, z_coord, None, **kw).step(s0, 600.0, freshwater=fw)
    m = _model(mesh, z_coord, R, **kw)
    on = m.step(m.seed_accel_sink(s0), 600.0, freshwater=fw)
    # The z-star spread really reaches the accelerated levels: their
    # thickness changes.  (Under real_freshwater the deep layers keep T and S
    # by design, so a tracer change there is not the right witness.)
    from legoesm.ocean.vertical import compute_layer_thickness

    def _h(s):
        return np.asarray(compute_layer_thickness(
            s.eta.data, s.H_bathy.data, z_coord,
            min_water_column_m=m.config.min_water_column_m))
    assert np.abs(_h(off) - _h(s0))[:, 2:].max() > 1e-3          # 4.5e-3 measured
    assert np.abs(np.asarray(off.S.data - s0.S.data))[:, 0].max() > 1e-3  # rain acts (2.3e-3)
    np.testing.assert_allclose(np.asarray(on.T.data), np.asarray(off.T.data),
                               rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(on.S.data), np.asarray(off.S.data),
                               rtol=0.0, atol=1e-11)


def test_advective_increment_is_linear_in_r_minus_1(mesh, z_coord):
    """Advection only (upwind, no diffusion): the accelerated part of the
    step is (r_k - 1) x the transport increment, so doubling r - 1 doubles
    T_on - T_off, and that difference is not zero at depth."""
    s0, _ = _moving_state_and_rain(mesh, z_coord)
    lat = np.asarray(mesh.latCell)[:, None]
    T = np.asarray(_state(mesh, z_coord).T.data) + np.sin(3.0 * lat)
    s0 = s0._replace(T=s0.T.replace(data=jnp.asarray(T)))
    kw = dict(tracer_advection="upwind", K_v=0.0, A_h=0.0, frictional_heating=False)
    R2 = tuple(2.0 * r - 1.0 for r in R)
    T_off, T_r, T_2 = (np.asarray(m.step(m.seed_accel_sink(s0), 600.0).T.data)
                       for m in (_model(mesh, z_coord, ratio, **kw) for ratio in (None, R, R2)))
    assert np.abs(T_r - T_off)[:, 2:].max() > 1e-6
    np.testing.assert_allclose(T_2 - T_off, 2.0 * (T_r - T_off), rtol=0.0, atol=1e-12)
    # Signed: S is uniform and has no tendency, so S_off/S0 = (h_old - dt*D)/h_new
    # and the OFF transport part of T is T_off - T0*S_off/S0; ON adds (r-1) x it.
    T0, S0 = np.asarray(s0.T.data), np.asarray(s0.S.data)
    S_off = np.asarray(_model(mesh, z_coord, None, **kw).step(s0, 600.0).S.data)
    np.testing.assert_allclose(T_r - T_off, (np.asarray(R) - 1.0) * (T_off - T0 * S_off / S0),
                               rtol=0.0, atol=1e-12)


def test_model_hands_the_per_level_dt_to_the_vertical_tvd(mesh, z_coord, monkeypatch):
    seen = []
    orig = omm.flux_form_vertical_tracer_advection_tvd

    def spy(tr, w, h, dt, **k):
        seen.append(np.asarray(dt))
        return orig(tr, w, h, dt, **k)
    monkeypatch.setattr(omm, "flux_form_vertical_tracer_advection_tvd", spy)
    s0, _ = _moving_state_and_rain(mesh, z_coord)
    m = _model(mesh, z_coord, R, tracer_advection="tvd")
    m._step_impl(m.seed_accel_sink(s0), 600.0)
    assert len(seen) == 2                        # T and S
    for dt in seen:
        np.testing.assert_array_equal(dt, 600.0 * np.asarray(R))


def test_all_ones_is_bitwise_off(mesh, z_coord):
    s0, fw = _moving_state_and_rain(mesh, z_coord)
    s0 = s0._replace(T=s0.T.replace(data=_state(mesh, z_coord).T.data))
    kw = dict(tracer_advection="tvd")
    off = _model(mesh, z_coord, None, **kw).step(s0, 600.0, freshwater=fw)
    m1 = _model(mesh, z_coord, (1.0,) * NLEV, **kw)
    ones = m1.step(m1.seed_accel_sink(s0), 600.0, freshwater=fw)
    for a, b in ((off.T, ones.T), (off.S, ones.S), (off.u, ones.u), (off.eta, ones.eta)):
        np.testing.assert_array_equal(np.asarray(a.data), np.asarray(b.data))
    # All-ones: the (r-1) terms are exactly 0; the implicit term records only
    # the dt solve's own round-off (still part of the closed inventory).
    for tr, sink in (("T", ones.accel_heat), ("S", ones.accel_salt)):
        col = np.abs(np.asarray(getattr(s0, tr).data)).sum(-1).max() * 500.0
        assert np.abs(np.asarray(sink.data)).max() <= 1e-13 * col


def test_jit_matches_eager(mesh, z_coord):
    s0, fw = _moving_state_and_rain(mesh, z_coord)
    s0 = s0._replace(T=s0.T.replace(data=_state(mesh, z_coord).T.data))
    m = _model(mesh, z_coord, R, tracer_advection="tvd")
    s0 = m.seed_accel_sink(s0)
    eager = m._step_impl(s0, 600.0, freshwater=fw)
    jitted = m.step(s0, 600.0, freshwater=fw)
    np.testing.assert_allclose(np.asarray(jitted.T.data), np.asarray(eager.T.data),
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ratio, match", [
    ((1.0, 2.0), "one value per level"),
    ((2.0, 2.0, 2.0, 2.0, 2.0), r"\[0\] must be 1"),
    ((1.0, 0.5, 1.0, 1.0, 1.0), "finite and >= 1"),
    ((1.0, float("nan"), 1.0, 1.0, 1.0), "finite and >= 1"),
])
def test_bad_profiles_refused(mesh, z_coord, ratio, match):
    with pytest.raises(ValueError, match=match):
        _model(mesh, z_coord, ratio)


def test_conservation_fixer_refused(mesh, z_coord):
    cfg = MPASOceanConfig(use_conservation_fixer=True, tracer_dt_level_ratio=R)
    with pytest.raises(ValueError, match="not conservative"):
        MPASOceanModel(mesh, z_coord, cfg)


# --- RULE 0: the acceleration's own heat/salt goes to an explicit sink -------
# (accel_heat / accel_salt, per column, sum_k h * extra increment; vote b/b/a
# on #2807 after the #2751 precedent).

def _content(model, s, field):
    from legoesm.ocean.vertical import compute_layer_thickness
    h = np.asarray(compute_layer_thickness(
        s.eta.data, s.H_bathy.data, model.z_coord,
        min_water_column_m=model.config.min_water_column_m))
    wet = np.asarray(s.land_mask.data)[:, None] > 0.5
    area = np.asarray(model.mesh.areaCell)[:, None]
    return float(np.sum(np.where(wet, area * h * np.asarray(getattr(s, field).data), 0.0)))


def _sink(model, s, field):
    return float(np.sum(np.asarray(model.mesh.areaCell) * np.asarray(getattr(s, field).data)))


def _varied_state(mesh, z_coord, land_lat=None):
    if land_lat is None:
        s0, _ = _moving_state_and_rain(mesh, z_coord)
    else:   # polar land caps (coasts, land fill), built natively, water at rest
        s0 = rest_state_mpas_ocean(mesh, z_coord, T_water_init_C=20.0, T_deep=2.0,
                                   S_uniform=35.0, H_max=500.0,
                                   land_lat_threshold=land_lat)
        s0 = jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x, s0)
    lat = np.asarray(mesh.latCell)[:, None]
    T = np.asarray(_state(mesh, z_coord).T.data) + np.sin(3.0 * lat)
    S = np.asarray(s0.S.data) + 0.5 * np.cos(2.0 * lat)
    return s0._replace(T=s0.T.replace(data=jnp.asarray(T)),
                       S=s0.S.replace(data=jnp.asarray(S)))


@pytest.mark.parametrize("variant", ["base", "land", "sponge", "gm", "mle"])
def test_accel_sink_closes_heat_and_salt(mesh, z_coord, monkeypatch, variant):
    """One step from the same state, unaccelerated (OFF) and accelerated
    (ON): every term the two arms share cancels, so
    d(sum A h T)_ON - d(sum A accel_heat) = d(sum A h T)_OFF to round-off,
    same for salt.  "base"/"land": explicit horizontal diffusion, implicit
    vertical diffusion, TVD advection, no forcing, so OFF also conserves.
    "sponge": restoring in the explicit tendency at accelerated levels.
    "gm"/"mle": that slot frozen to a constant tendency (it acts at every
    level, so its accelerated extra is non-zero)."""
    s0 = _varied_state(mesh, z_coord, 60.0 if variant == "land" else None)
    if variant == "land":
        assert 0 < float(np.mean(np.asarray(s0.land_mask.data))) < 1
    # friction heat is a real source of heat, not part of the acceleration
    kw = dict(tracer_advection="tvd", K_v=1e-2, frictional_heating=False)
    step_kw = {}

    def const_tend(T, S, *a, **k):
        return jnp.full_like(T, 1e-6), jnp.full_like(S, 1e-7)
    if variant == "gm":
        monkeypatch.setattr(omm, "gm_redi_tracer_tendency_mpas", const_tend)
        kw["gm_redi"] = GMRediConfig()
    if variant == "mle":
        monkeypatch.setattr(mle_mpas, "mle_tracer_tendency_mpas", const_tend)
        kw["mle"] = MLEConfig()
    if variant == "sponge":
        lat = np.degrees(np.asarray(mesh.latCell))
        step_kw["sponge"] = SpongeForcing(
            gamma=jnp.asarray(np.where(np.abs(lat) > 45.0, 1.0 / 86400.0, 0.0)),
            T_ref=s0.T.data + 1.0, S_ref=s0.S.data + 0.1)
    off_m = _model(mesh, z_coord, None, **kw)
    on_m = _model(mesh, z_coord, R, **kw)
    off = off_m.step(s0, 3600.0, **step_kw)
    s_on = on_m.seed_accel_sink(s0)
    on = on_m.step(s_on, 3600.0, **step_kw)
    for tr, sink in (("T", "accel_heat"), ("S", "accel_salt")):
        q0 = _content(off_m, s0, tr)
        tol = 1e-13 * abs(q0)
        d_off = _content(off_m, off, tr) - q0
        d_on = _content(on_m, on, tr) - q0
        d_sink = _sink(on_m, on, sink) - _sink(on_m, s_on, sink)
        if variant in ("base", "land"):
            assert abs(d_off) <= tol                   # the dt step conserves
        else:
            assert abs(d_off) > 1e3 * tol              # the forcing really acts
        assert abs(d_on - d_off) > 1e3 * tol           # the acceleration does not
        assert abs(d_on - d_sink - d_off) <= tol       # ... and the sink holds it


def test_accel_sink_accumulates_and_is_off_when_ratio_off(mesh, z_coord):
    s0 = _varied_state(mesh, z_coord)
    # friction heat is a real source of heat, not part of the acceleration
    kw = dict(tracer_advection="tvd", K_v=1e-2, frictional_heating=False)
    off_m = _model(mesh, z_coord, None, **kw)
    assert off_m.seed_accel_sink(s0) is s0             # no carry without the ratio
    assert off_m.step(s0, 600.0).accel_heat is None
    on_m = _model(mesh, z_coord, R, **kw)
    s1 = on_m.step(on_m.seed_accel_sink(s0), 600.0)
    s2 = on_m.step(s1, 600.0)
    for tr, sink in (("T", "accel_heat"), ("S", "accel_salt")):
        q = [_content(on_m, s, tr) for s in (s0, s1, s2)]
        a = [_sink(on_m, s, sink) for s in (s1, s2)]
        assert abs(a[1] - a[0]) > 0.1 * abs(a[0]) > 0   # the second step adds to it
        np.testing.assert_allclose(a[1], q[2] - q[0], rtol=0, atol=1e-13 * abs(q[0]))


def test_ratio_without_seeded_sink_refuses(mesh, z_coord):
    s0 = _state(mesh, z_coord)
    with pytest.raises(ValueError, match="seed_accel_sink"):
        _model(mesh, z_coord, R)._step_impl(s0, 600.0)
