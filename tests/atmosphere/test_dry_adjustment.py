"""CAM6 dry adiabatic adjustment (``dry_adjustment.py``) against the CAM
reference (``oracle_fixtures/cam_dadadj.npz``, written by
``scripts/validate/oracle/cam_dadadj/make_fixture.py``), its budgets (RULE 0)
and its smooth default (RULE 5: hard limit, recorded per-case gap, gradient).

Regenerate the recorded gaps after a change to the smooth form or its width:
``JAX_ENABLE_X64=1 python tests/atmosphere/test_dry_adjustment.py --write-gap``.
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.dry_adjustment import (  # noqa: E402
    DryAdjustmentConfig, dry_adiabatic_adjustment, make_dry_adjustment_physics,
)

_FX = Path(__file__).resolve().parent / "oracle_fixtures"
REF, GAP = _FX / "cam_dadadj.npz", _FX / "cam_dadadj_default_gap.npz"
HARD = DryAdjustmentConfig(gate_width_K=0.0)
UNTOUCHED, MARGINAL = (0, 7, 8), (5, 6)


@pytest.fixture(scope="module")
def fx():
    return {k: jnp.asarray(v) for k, v in np.load(REF).items()}


def _run(f, cfg, T=None):
    return dry_adiabatic_adjustment(f["T"] if T is None else T, f["q_v"], f["p_full"], f["p_half"], cfg)


def measure_default_gap(f):
    T, q, _ = _run(f, DryAdjustmentConfig())
    return {"T": np.abs(np.asarray(T - f["T_ref"])).max(1), "q_v": np.abs(np.asarray(q - f["q_ref"])).max(1)}


def test_fixture_uses_this_models_kappa(fx):
    assert float(fx["kappa"]) == constants.kappa


def test_hard_limit_matches_cam(fx):
    T, q, bad = _run(fx, HARD)
    np.testing.assert_allclose(T, fx["T_ref"], rtol=1e-13, atol=0)
    np.testing.assert_allclose(q, fx["q_ref"], rtol=1e-13, atol=0)
    assert not bool(jnp.any(bad))
    moved = np.abs(np.asarray(fx["T_ref"] - fx["T"])).max(1)
    assert moved[[1, 2, 3, 4]].min() > 0.5 and np.all(moved[list(UNTOUCHED)] == 0.0)


def test_default_gaps_are_the_recorded_ones(fx):
    stored, got = dict(np.load(GAP)), measure_default_gap(fx)
    for k, g in got.items():
        np.testing.assert_allclose(g, stored[k], rtol=1e-6, atol=1e-12, err_msg=k)
    # the default is not the hard limit on the marginal columns, and is CAM elsewhere
    assert stored["T"][list(MARGINAL)].min() > 1e-4
    assert stored["T"][list(UNTOUCHED)].max() == 0.0


@pytest.mark.parametrize("cfg", [DryAdjustmentConfig(), HARD, DryAdjustmentConfig(gate_width_K=5.0)])
def test_enthalpy_and_vapour_budgets_close(fx, cfg):
    """RULE 0: in - out - d(storage) = 0 with no boundary flux, per column:
    sum(c_pd*T*dp/g) and sum(q_v*dp/g) are unchanged to round-off."""
    T, q, _ = _run(fx, cfg)
    dp = fx["p_half"][:, 1:] - fx["p_half"][:, :-1]
    for new, old, scale in ((T, fx["T"], constants.c_pd / constants.g), (q, fx["q_v"], 1.0 / constants.g)):
        before, after = jnp.sum(old * dp, 1) * scale, jnp.sum(new * dp, 1) * scale
        moved = jnp.sum(jnp.abs(new - old) * dp, 1) * scale
        assert float(moved[4]) > 0.0                                   # something was moved
        np.testing.assert_allclose(after, before, rtol=2e-15, atol=0)


def test_stable_columns_are_bitwise_unchanged_at_the_default(fx):
    T, q, bad = _run(fx, DryAdjustmentConfig())
    for c in UNTOUCHED:
        assert np.array_equal(np.asarray(T[c]), np.asarray(fx["T"][c]))
        assert np.array_equal(np.asarray(q[c]), np.asarray(fx["q_v"][c]))
    assert np.array_equal(np.asarray(T[:, 4:]), np.asarray(fx["T"][:, 4:]))   # below nlvdry + 1
    assert not bool(jnp.any(bad))


def test_not_converged_is_reported(fx):
    """Where CAM aborts: one sweep cannot settle three stacked unstable pairs."""
    import legoesm.atmosphere.physics.dry_adjustment as m
    old = m._NITER, m._ZEPS_K_PA
    m._NITER, m._ZEPS_K_PA = 1, (2.0e-5,)
    try:
        assert bool(_run(fx, HARD)[2][4])
    finally:
        m._NITER, m._ZEPS_K_PA = old
    assert not bool(_run(fx, HARD)[2][4])


def test_module_stops_the_run_where_cam_aborts(fx):
    """Vote C/C/C: a non-converged column's vapour goes NaN (the model's per-step
    non-finite check then stops the run, as CAM's endrun); others stay finite."""
    import legoesm.atmosphere.physics.dry_adjustment as m
    mesh, coord, state, pick = _mpas_state(fx)
    old = m._NITER, m._ZEPS_K_PA
    m._NITER, m._ZEPS_K_PA = 1, (2.0e-5,)
    try:
        t = make_dry_adjustment_physics(HARD._replace(enabled=True), 1800.0)(state, mesh, coord)
    finally:
        m._NITER, m._ZEPS_K_PA = old
    q = np.asarray(state.tracers["q_v"].data + 1800.0 * t.tracer_tendencies["q_v"].data)
    bad = np.asarray(_run(fx, HARD)[2])   # converged at full sweeps: all False
    assert not bad.any()
    nan_cols = np.isnan(q).any(axis=1)
    assert nan_cols[pick == 4].all() and not nan_cols[pick == 0].any()
    assert np.isfinite(np.asarray(t.dT_dt.data)).all()


def test_gradient_through_the_switch_at_the_default(fx):
    c, sub = MARGINAL[0], {k: (v[5:6] if getattr(v, "ndim", 0) == 2 else v) for k, v in fx.items()}

    def f(a):                                    # a shifts the lower layer of the marginal pair [K]
        T, q, _ = _run(sub, DryAdjustmentConfig(), T=sub["T"].at[0, 1].add(a))
        return T[0, 0] + 1.0e5 * q[0, 0]

    def f_off(a):
        return (sub["T"].at[0, 1].add(a))[0, 0] + 1.0e5 * sub["q_v"][0, 0]

    check_grads(f, (0.0,), order=2, modes=["fwd", "rev"], eps=1e-6, atol=1e-5, rtol=1e-5)
    g = float(jax.grad(f)(0.0))
    assert np.isfinite(g) and abs(g - float(jax.grad(f_off)(0.0))) > 1e-3   # the switch carries it
    assert c == 5


def test_width_validated(fx):
    for bad in (-1.0, float("nan"), 1.0e-30, True):
        with pytest.raises(ValueError, match="gate_width_K"):
            _run(fx, DryAdjustmentConfig(gate_width_K=bad))
    with pytest.raises(ValueError, match="n_layers"):
        _run(fx, DryAdjustmentConfig(n_layers=0))


def _mpas_state(fx):
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.grids.vertical import make_cam6_l32_levels
    from legoesm.grids.voronoi import create_voronoi_mesh, reconstruct_cell_velocity
    mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
    coord = make_cam6_l32_levels()
    state = held_suarez_init_mpas(mesh, coord, T_init=290.0, perturbation_amplitude=0.0)
    ncell = state.T.data.shape[0]
    pick = np.arange(ncell) % fx["T"].shape[0]
    u_cell, v_cell = reconstruct_cell_velocity(state.u.data, mesh)
    state = state._replace(
        u=state.u.replace(data=u_cell, name="u"), v=state.u.replace(data=v_cell, name="v"),
        T=state.T.replace(data=fx["T"][pick]), p_s=state.p_s.replace(data=fx["p_half"][pick, -1]),
        tracers={n: state.T.replace(data=v, name=n, units="kg/kg") for n, v in (
            ("q_v", fx["q_v"][pick]), ("q_c", jnp.zeros_like(fx["T"][pick])),
            ("q_r", jnp.zeros_like(fx["T"][pick])))})
    return mesh._replace(land_frac=jnp.ones(ncell)), coord, state, pick


def test_mpas_module_returns_the_adjustment_as_tendencies(fx, float32_policy):
    # float32_policy: the fixture pressures were written with the L32 table rounded to float32
    mesh, coord, state, pick = _mpas_state(fx)
    dt = 1800.0
    t = make_dry_adjustment_physics(HARD._replace(enabled=True), dt)(state, mesh, coord)
    np.testing.assert_allclose(state.T.data + dt * t.dT_dt.data, fx["T_ref"][pick], rtol=1e-12, atol=0)
    np.testing.assert_allclose(state.tracers["q_v"].data + dt * t.tracer_tendencies["q_v"].data,
                               fx["q_ref"][pick], rtol=1e-12, atol=0)
    assert float(jnp.abs(t.du_dt.data).max()) == 0.0 and float(jnp.abs(t.dp_s_dt.data).max()) == 0.0


@pytest.mark.parametrize("convection", ["none", "sbm"])
def test_combined_runs_it_first_and_later_physics_sees_the_adjusted_state(fx, convection, monkeypatch):
    """CAM tphysbc order: total tendency = adjustment + the rest of the physics
    evaluated on the adjusted state (not on the pre-physics state)."""
    from legoesm.atmosphere.physics import combined
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    mesh, coord, state, _ = _mpas_state(fx)
    dt = 1800.0
    forcing = {"T_sfc": state.T.data[:, -1] + 1.0}
    base = PhysicsConfig(radiation=RadiationConfig(scheme="none"), turbulence=TurbulenceConfig(scheme="tke"),
                         convection=ConvectionConfig(scheme=convection))
    on = base._replace(dry_adjustment=DryAdjustmentConfig(enabled=True))
    real = combined.make_convection_physics

    def probe(*a, **k):
        # convection that reads the adjusted top layers (the scheme itself does not)
        inner = real(*a, **k)

        @functools.wraps(inner)
        def fn(st, *x, **y):
            out = inner(st, *x, **y)
            t, *rest = out if type(out) is tuple else (out,)
            t = t._replace(dT_dt=t.dT_dt.replace(data=t.dT_dt.data + 1.0e-6 * st.T.data))
            return (t, *rest) if type(out) is tuple else t
        return fn

    monkeypatch.setattr(combined, "make_convection_physics", probe)

    def run(cfg, st):
        out = make_physics(cfg, model_type="mpas", dt=dt, cld_macmic_num_steps=2,
                           surface_bulk_coeffs=None)(st, mesh, coord, forcing=forcing)
        return out[0] if isinstance(out, tuple) else out

    adj = make_dry_adjustment_physics(on.dry_adjustment, dt)(state, mesh, coord)
    T_adj = state.T.data + dt * adj.dT_dt.data
    q_adj = state.tracers["q_v"].data + dt * adj.tracer_tendencies["q_v"].data
    st_adj = state._replace(T=state.T.replace(data=T_adj),
                            tracers={**state.tracers, "q_v": state.tracers["q_v"].replace(data=q_adj)})
    got, rest, plain = run(on, state), run(base, st_adj), run(base, state)
    assert float(jnp.abs(adj.dT_dt.data).max()) > 1e-4
    np.testing.assert_allclose(got.dT_dt.data, adj.dT_dt.data + rest.dT_dt.data, rtol=1e-10, atol=1e-16)
    # the rest of the physics did respond to the adjusted state
    assert float(jnp.abs(rest.dT_dt.data - plain.dT_dt.data).max()) > 1e-9
    for bad in (dict(model_type="hydrostatic", cld_macmic_num_steps=2), dict(model_type="mpas", cld_macmic_num_steps=1)):
        with pytest.raises(ValueError, match="cam_dry_adjustment"):
            make_physics(on, dt=dt, **bad)
    from legoesm.atmosphere.physics.five import FiveConfig
    with pytest.raises(ValueError, match="cam_dry_adjustment"):
        make_physics(on, dt=dt, model_type="mpas", cld_macmic_num_steps=2, five=FiveConfig(enabled=True))


def test_held_radiation_step_with_adjustment_and_methane_water_closes(fx, monkeypatch):
    """The three CAM6 pieces of a held-radiation step together: the adjustment
    runs on the un-heated state, the held heating keeps the radiation step's
    column power over a changed surface pressure, and the methane water source
    (evaluated after both) is the only column water change."""
    from legoesm.atmosphere.physics import combined
    from legoesm.atmosphere.physics.cam6_h2o_ch4ox import h2o_ch4ox_tendency
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.core.state import HydrostaticTendencies
    seen = []

    def idle_turbulence(*a, **k):                      # the sub-cycle needs a member
        def fn(st, *x, **y):
            seen.append(np.asarray(st.T.data))
            zero = lambda f: f.replace(data=jnp.zeros_like(f.data))              # noqa: E731
            return HydrostaticTendencies(
                du_dt=zero(st.u), dv_dt=zero(st.v), dT_dt=zero(st.T), dp_s_dt=zero(st.p_s),
                dphis_dt=zero(st.phis), tracer_tendencies={}), None
        return fn

    monkeypatch.setattr(combined, "make_turbulence_physics", idle_turbulence)
    mesh, coord, state, _ = _mpas_state(fx)
    dt, (ncol, nlev) = 1800.0, state.T.data.shape
    cfg = PhysicsConfig(
        radiation=RadiationConfig(scheme="gray", rrtmgp=RRTMGPConfig(held_heating_mass_rescale=True)),
        convection=ConvectionConfig(scheme="none"), turbulence=TurbulenceConfig(scheme="louis"),
        module_checkpoint=False,
        microphysics=MicrophysicsConfig(scheme="none"), gravity_wave_drag=GravityWaveDragConfig(scheme="none"),
        cam6_h2o_ch4ox=True, dry_adjustment=DryAdjustmentConfig(enabled=True))
    p_s = state.p_s.data
    held = jnp.asarray(np.random.default_rng(1).normal(0.0, 2e-5, (ncol, nlev)))
    ps = init_physics_state(ncol, nlev, cfg, dtype=p_s.dtype)._replace(rad_heating=held, rad_heating_p_s=p_s / 1.01)
    prod = 1.0e5                                       # molecules/cm3/s, uniform
    forcing = {"T_sfc": state.T.data[:, -1], "h2o_ch4ox_w": jnp.asarray(0.5), "h2o_ch4ox_plev": jnp.array([1.0, 2.0e5]),
               **{f"h2o_ch4ox_{k}": jnp.full((ncol, 2), prod) for k in ("lo", "hi")}}
    out, _ = make_physics(cfg, model_type="mpas", dt=dt, cld_macmic_num_steps=2, need_rad=False,
                          surface_bulk_coeffs=None)(state, mesh, coord, ps, forcing=forcing)
    adj = make_dry_adjustment_physics(cfg.dry_adjustment, dt)(state, mesh, coord)
    assert float(jnp.abs(adj.dT_dt.data).max()) > 1e-4
    np.testing.assert_allclose(seen[0], state.T.data + dt * adj.dT_dt.data, rtol=1e-14)   # adjusted, not yet heated
    dp, dp_rad = (np.asarray(coord.layer_thickness_dp(p)) for p in (p_s, p_s / 1.01))
    heat = np.asarray(held) * dp_rad / dp
    np.testing.assert_allclose(out.dT_dt.data, np.asarray(adj.dT_dt.data) + heat, rtol=1e-11, atol=1e-18)
    size = np.sum(np.abs(np.asarray(out.dT_dt.data)) * dp, 1)
    assert np.all(np.abs(np.sum(np.asarray(out.dT_dt.data) * dp - np.asarray(held) * dp_rad, 1)) < 1e-12 * size)
    T_seen = state.T.data + dt * (adj.dT_dt.data + heat)
    src = np.asarray(h2o_ch4ox_tendency(prod, T_seen, coord.pressure_at_full(p_s)))
    dq = np.asarray(out.tracer_tendencies["q_v"].data)
    np.testing.assert_allclose(dq, np.asarray(adj.tracer_tendencies["q_v"].data) + src, rtol=1e-10, atol=1e-26)
    assert np.all(np.abs(np.sum((dq - src) * dp, 1)) < 1e-12 * np.sum(np.abs(dq) * dp, 1))
    assert float(jnp.abs(out.dp_s_dt.data).max()) == 0.0


if __name__ == "__main__" and sys.argv[1:2] == ["--write-gap"]:
    np.savez(GAP, **measure_default_gap({k: jnp.asarray(v) for k, v in np.load(REF).items()}))
    print({k: v for k, v in np.load(GAP).items()})
