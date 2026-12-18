"""Opt-in routing of the survivor convective rain to surface precipitation.

The MPAS bridge hands the in-updraught rain that survives Bechtold's own
sub-cloud evaporation to the microphysics ``q_r`` tracer at its formation
levels, where the microphysics evaporates it a second time at grid-mean
humidity (dd_ctl day 110: 4.1 kg/m2/day below sigma 0.7, 93 % of the surface
rain rate).  ``ConvectionConfig.rain_to_surface`` routes that rain out of the
column as the ``precip`` field the combined-physics accumulator sums (IFS
cuflxn convention).

Every assertion here fails with the integration.py change reverted: the q_r
key reappears, ``precip`` is None, and the conservation identity breaks.
The bridge is CALLED (spy pattern from test_bechtold_mixing_gradients); the
kernel's returned ``dq_r_conv_dt`` is overridden with a fixed positive
profile so the rain source is known exactly.
"""
from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.convection import integration as ci  # noqa: E402
from legoesm.atmosphere.physics.convection.config import ConvectionConfig  # noqa: E402
from legoesm.core.field import Field  # noqa: E402
from legoesm.core.state import HydrostaticState  # noqa: E402
from legoesm.grids.vertical import create_sigma_coordinate  # noqa: E402

NCOL, NLEV = 6, 16
DT = 600.0
_DQ_R = np.maximum(
    np.random.default_rng(7).normal(2.0e-7, 1.0e-7, size=(NCOL, NLEV)), 1.0e-9)


def _run_bridge(flag: bool, with_qr: bool = True):
    sigma = create_sigma_coordinate(NLEV)
    p_s = jnp.full((NCOL,), 1.0e5)
    T = jnp.broadcast_to(jnp.linspace(298.0, 215.0, NLEV)[None, :], (NCOL, NLEV))
    q = jnp.broadcast_to(jnp.linspace(0.017, 1e-5, NLEV)[None, :], (NCOL, NLEV))
    tracers = {"q_v": Field(q), "q_c": Field(jnp.zeros((NCOL, NLEV)))}
    if with_qr:
        tracers["q_r"] = Field(jnp.zeros((NCOL, NLEV)))
    state = HydrostaticState(
        u=Field(jnp.zeros((NCOL, NLEV))), T=Field(T), p_s=Field(p_s),
        phis=Field(jnp.zeros((NCOL,))), v=Field(jnp.zeros((NCOL, NLEV))),
        tracers=tracers)
    grid = types.SimpleNamespace(grid_shape_2d=(NCOL,), land_frac=np.zeros(NCOL))
    real = ci.bechtold_convection

    def spy(*a, **k):
        out, m_u, stoch = real(*a, **k)
        return out._replace(dq_r_conv_dt=jnp.asarray(_DQ_R)), m_u, stoch

    ci.bechtold_convection = spy
    try:
        fn = ci.make_convection_physics(
            ConvectionConfig(scheme="bechtold", rain_to_surface=flag),
            model_type="mpas", dt=DT)
        tend, prog_out = fn(state, grid, sigma)
    finally:
        ci.bechtold_convection = real
    return tend, prog_out


def _dp():
    # The bridge integrates with the coordinate's OWN (float32) half pressures;
    # use the same values so the identities below hold to round-off.
    sigma = create_sigma_coordinate(NLEV)
    p_half = np.asarray(sigma.pressure_at_half(jnp.full((NCOL,), 1.0e5)), dtype=np.float64)
    return p_half[:, 1:] - p_half[:, :-1]


def _column(t, key):
    if key not in t.tracer_tendencies:
        return np.zeros(NCOL)
    return (np.asarray(t.tracer_tendencies[key].data).reshape(NCOL, NLEV) * _dp()).sum(-1) / constants.g


def test_flag_off_keeps_the_legacy_q_r_hand_off():
    t, _ = _run_bridge(False)
    assert "q_r" in t.tracer_tendencies
    assert getattr(t, "precip", None) is None


def test_flag_on_emits_the_rain_as_surface_precip_and_conserves_water():
    t_off, _ = _run_bridge(False)
    t_on, _ = _run_bridge(True)
    assert "q_r" not in t_on.tracer_tendencies
    np.testing.assert_array_equal(
        np.asarray(t_on.tracer_tendencies["q_c"].data),
        np.asarray(t_off.tracer_tendencies["q_c"].data))
    assert t_on.precip is not None and t_on.precip.units == "kg/m^2/s"
    precip = np.asarray(t_on.precip.data).reshape(NCOL)
    assert precip.dtype == np.asarray(t_on.dp_s_dt.data).dtype
    expect = (np.maximum(_DQ_R, 0.0) * _dp()).sum(-1) / constants.g
    np.testing.assert_allclose(precip, expect, rtol=1e-12)
    assert np.all(precip > 0.0)
    total_off = _column(t_off, "q_v") + _column(t_off, "q_c") + _column(t_off, "q_r")
    total_on = _column(t_on, "q_v") + _column(t_on, "q_c") + precip
    np.testing.assert_allclose(total_on, total_off, rtol=1e-12, atol=1e-18)


def test_surface_rain_carries_its_phase_partition_for_the_land():
    """F29: the surface precip a convection scheme emits carries its frozen
    part; Bechtold's heating is L_v-only (its snow is folded), so all of it
    is liquid -- a published ZERO, not a missing partition the land refuses."""
    t_on, _ = _run_bridge(True)
    precip = np.asarray(t_on.precip.data).reshape(NCOL)
    assert np.all(precip > 0.0)
    assert t_on.precip_frozen is not None
    np.testing.assert_array_equal(
        np.asarray(t_on.precip_frozen.data).reshape(NCOL), 0.0)


def test_flag_on_without_a_q_r_tracer_does_not_fold_the_rain_into_cloud():
    t_off, _ = _run_bridge(False, with_qr=False)
    t_on, _ = _run_bridge(True, with_qr=False)
    fold = (np.asarray(t_off.tracer_tendencies["q_c"].data)
            - np.asarray(t_on.tracer_tendencies["q_c"].data))
    np.testing.assert_allclose(fold, _DQ_R, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(t_on.precip.data).reshape(NCOL),
        (np.maximum(_DQ_R, 0.0) * _dp()).sum(-1) / constants.g, rtol=1e-12)


def test_conv_precip_carry_is_unchanged_by_the_switch():
    _, prog_off = _run_bridge(False)
    _, prog_on = _run_bridge(True)
    np.testing.assert_array_equal(np.asarray(prog_on["conv_precip"]),
                                  np.asarray(prog_off["conv_precip"]))
    assert np.all(np.asarray(prog_on["conv_precip"]) > 0.0)


def _convecting_state(coord, p_s_val):
    """A warm, moist, conditionally unstable column on the coordinate's OWN
    pressures (the fixture shape of tests/unit/test_bechtold._column)."""
    from legoesm.thermo import saturation_mixing_ratio

    p_s = jnp.full((NCOL,), p_s_val)
    p_full = np.asarray(coord.pressure_at_full(p_s), dtype=np.float64)
    z = -8500.0 * np.log(p_full / p_s_val)
    T = np.maximum(302.0 - 7.5e-3 * z, 200.0)
    q_sfc = 0.8 * float(saturation_mixing_ratio(jnp.asarray(302.0), jnp.asarray(p_s_val)))
    q = q_sfc * np.exp(-z / 3000.0)
    tracers = {"q_v": Field(jnp.asarray(q)), "q_c": Field(jnp.zeros_like(jnp.asarray(q))),
               "q_r": Field(jnp.zeros_like(jnp.asarray(q)))}
    return HydrostaticState(
        u=Field(jnp.zeros((NCOL, coord.n_levels))), T=Field(jnp.asarray(T)), p_s=Field(p_s),
        phis=Field(jnp.zeros((NCOL,))), v=Field(jnp.zeros((NCOL, coord.n_levels))),
        tracers=tracers), p_s


def _hybrid_coordinate(nlev):
    from legoesm.grids.vertical import create_hybrid_coordinate
    s = np.linspace(0.02, 1.0, nlev + 1)
    a = 0.4 * s * (1.0 - s)            # zero at the surface, pressure-like aloft
    return create_hybrid_coordinate(nlev, jnp.asarray(a), jnp.asarray(s - a))


@pytest.mark.parametrize("kind", ["sigma", "hybrid"])
def test_unmodified_kernel_closes_column_water_absolutely(kind):
    """Absolute closure on the REAL kernel (no dq_r override), on the
    coordinate's own layer masses: flag off  ∫(dq_v+dq_c+dq_r) dp/g = 0;
    flag on  ∫(dq_v+dq_c) dp/g + precip = 0.  The hybrid case uses
    p_s = 700 hPa so A*p_ref + B*p_s differs from (A+B)*p_s by 30 %: it
    fails when the bridge builds its pressures as sigma*p_s (codex P1)."""
    nlev = 30
    coord = create_sigma_coordinate(nlev) if kind == "sigma" else _hybrid_coordinate(nlev)
    p_s_val = 1.0e5 if kind == "sigma" else 7.0e4
    state, p_s = _convecting_state(coord, p_s_val)
    p_half = np.asarray(coord.pressure_at_half(p_s), dtype=np.float64)
    dp = p_half[:, 1:] - p_half[:, :-1]
    grid = types.SimpleNamespace(grid_shape_2d=(NCOL,), land_frac=np.zeros(NCOL))

    def col(t, key):
        if key not in t.tracer_tendencies:
            return np.zeros(NCOL)
        return (np.asarray(t.tracer_tendencies[key].data) * dp).sum(-1) / constants.g

    out = {}
    for flag in (False, True):
        fn = ci.make_convection_physics(
            ConvectionConfig(scheme="bechtold", rain_to_surface=flag),
            model_type="mpas", dt=DT)
        # Spin the plume up through the M_u carry (as the model does), on a
        # FROZEN state, so the last call has a developed rain source.
        prog = None
        for _ in range(8):
            ps_obj = None if prog is None else types.SimpleNamespace(
                conv_prog_profile=jnp.asarray(prog), conv_stoch_state=jnp.zeros((NCOL,)))
            out[flag], prog_out = fn(state, grid, coord, phys_state=ps_obj)
            prog = prog_out["conv_prog_profile"] if isinstance(prog_out, dict) else prog_out
    precip = np.asarray(out[True].precip.data).reshape(NCOL)
    assert precip.max() > 1e-7, "fixture must rain (kg/m2/s) or the test is vacuous"
    scale = np.abs(col(out[False], "q_v")).max()
    np.testing.assert_allclose(
        col(out[False], "q_v") + col(out[False], "q_c") + col(out[False], "q_r"),
        0.0, atol=1e-9 * scale)
    np.testing.assert_allclose(
        col(out[True], "q_v") + col(out[True], "q_c") + precip, 0.0, atol=1e-9 * scale)


@pytest.mark.parametrize("scheme", ["sbm", "dca", "kuo"])
@pytest.mark.parametrize("kind", ["sigma", "hybrid"])
def test_adjustment_scheme_drying_leaves_as_surface_precip(scheme, kind, monkeypatch):
    """#2855: an adjustment scheme's column drying is convective PRECIPITATION
    (PhysicsPipeline convention).  The MPAS bridge booked it into q_c, where
    with microphysics='none' nothing removed it (~18 kg/m2 of condensate by
    day 20 on the ico5 gray deck).  Budget, applied the way the MPAS step does
    (water carries its mass, p_s moves):
        dW_column + dt*precip = 0   and   dp_s/g = -dt*precip,
    with q_c untouched.  Reverted, ``precip`` is None and q_c gains the water.

    The kernel output is the real one with a PRESCRIBED drying (dq_v < 0 below
    mid-column, matched by the scheme's dq_c_conv_dt booking, one column
    net-moistening as Kuo can): the defect is the bridge's routing, and a
    prescribed drying makes the fixture convect by construction (no hand-made
    sounding reliably triggers sbm/dca's deep branch)."""
    from legoesm.core.conservation import apply_physics_water_mass

    from legoesm.grids.vertical import create_hybrid_coordinate

    nlev = 30
    if kind == "sigma":
        coord, p_s_val = create_sigma_coordinate(nlev, dtype=jnp.float64), 1.0e5
    else:  # the codex-P1 hybrid of the test above, built in float64
        s = np.linspace(0.02, 1.0, nlev + 1)
        a = 0.4 * s * (1.0 - s)
        coord = create_hybrid_coordinate(nlev, jnp.asarray(a), jnp.asarray(s - a),
                                         dtype=jnp.float64)
        p_s_val = 9.0e4
    p_s = jnp.full((NCOL,), p_s_val, dtype=jnp.float64)
    T = jnp.broadcast_to(jnp.linspace(215.0, 300.0, nlev)[None, :], (NCOL, nlev))
    q = jnp.broadcast_to(jnp.linspace(1e-5, 0.017, nlev)[None, :], (NCOL, nlev))
    # prescribed drying [kg/kg/s]: lower half of every column; last column
    # net-moistens (sign flipped) to exercise the unfloored closure.
    dq = jnp.where(jnp.arange(nlev)[None, :] >= nlev // 2, -2.0e-7, 0.0)
    dq = jnp.broadcast_to(dq, (NCOL, nlev)).at[-1].multiply(-1.0)
    name = {"sbm": "sbm_convection", "dca": "dca_convection",
            "kuo": "kuo_convection"}[scheme]
    real = getattr(ci, name)
    monkeypatch.setattr(ci, name, lambda *a, **k: real(*a, **k)._replace(
        dq_v_dt=dq, dq_c_conv_dt=-dq))
    zeros = jnp.zeros_like(q)
    state = HydrostaticState(
        u=Field(zeros), T=Field(T), p_s=Field(p_s), phis=Field(jnp.zeros((NCOL,))),
        v=Field(zeros),
        tracers={"q_v": Field(q), "q_c": Field(zeros), "q_r": Field(zeros)})
    grid = types.SimpleNamespace(grid_shape_2d=(NCOL,), land_frac=np.zeros(NCOL))
    fn = ci.make_convection_physics(ConvectionConfig(scheme=scheme),
                                    model_type="mpas", dt=DT)
    t, _ = fn(state, grid, coord)
    assert t.precip is not None, "adjustment-scheme drying must leave as precip"
    precip = np.asarray(t.precip.data).reshape(NCOL)
    assert precip[:-1].min() > 1e-6 and precip[-1] < -1e-6, precip
    np.testing.assert_array_equal(np.asarray(t.tracer_tendencies["q_c"].data), 0.0)

    water = ("q_v", "q_c", "q_r")
    tr_new, ps_new = apply_physics_water_mass(
        state.tracers, t.tracer_tendencies, p_s, coord, DT, water_names=water)

    def column_water(tr, ps):
        dp = coord.layer_thickness_dp(ps)
        return sum((np.asarray(tr[k].data) * np.asarray(dp)).sum(-1)
                   for k in water) / constants.g

    w0 = column_water(state.tracers, p_s)
    dw = column_water(tr_new, ps_new) - w0
    np.testing.assert_allclose(dw + DT * precip, 0.0, atol=1e-12 * w0.max())
    np.testing.assert_allclose(np.asarray(ps_new - p_s) / constants.g, -DT * precip,
                               atol=1e-12 * w0.max())
    np.testing.assert_array_equal(np.asarray(tr_new["q_c"].data), 0.0)


def test_adjustment_scheme_with_a_rain_split_is_refused(monkeypatch):
    """Planted violation: an adjustment scheme emitting dq_r_conv_dt would have
    its rain overwritten by the vapour-sink precip; the bridge must refuse."""
    sigma = create_sigma_coordinate(NLEV, dtype=jnp.float64)
    zeros = jnp.zeros((NCOL, NLEV))
    state = HydrostaticState(
        u=Field(zeros), T=Field(jnp.full((NCOL, NLEV), 280.0)),
        p_s=Field(jnp.full((NCOL,), 1.0e5)), phis=Field(jnp.zeros((NCOL,))),
        v=Field(zeros), tracers={"q_v": Field(zeros + 1e-3), "q_c": Field(zeros)})
    grid = types.SimpleNamespace(grid_shape_2d=(NCOL,), land_frac=np.zeros(NCOL))
    real = ci.sbm_convection
    monkeypatch.setattr(ci, "sbm_convection", lambda *a, **k: real(*a, **k)._replace(
        dq_r_conv_dt=jnp.ones((NCOL, NLEV))))
    fn = ci.make_convection_physics(ConvectionConfig(scheme="sbm"),
                                    model_type="mpas", dt=DT)
    with pytest.raises(ValueError, match="rain split"):
        fn(state, grid, sigma)
