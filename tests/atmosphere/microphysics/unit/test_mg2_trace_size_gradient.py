"""A trace of condensate must not steer the gradient of a whole layer.

The size slope ``(N/q)^(1/3)`` of a trace sets the fall speed of everything that
arrives from above, so ``d(out)/dq`` is right only for changes smaller than the
trace.  Gradient only: condensate below ``MG2_TRACE_GRADIENT_FLOOR`` is held at
the scheme's entry, which every grid's wrapper goes through, and so is the slope
in the MG2 fall speeds where the layer holds less than that after its own
sources and sinks.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics import _warm_rain as W  # noqa: E402
from legoesm.atmosphere.physics.microphysics import morrison as M  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402

DT, LEV, NLEV = 200.0, 6, 10
CFG = MorrisonConfig(warm_rain_scheme="kk2000", warm_rain_incloud=True,
                     sed_cfl_substeps=True, sed_cfl_substeps_max=64)
# slope [1/m] of particles that fall about one 200 m layer per step, bulk density
# [kg/m^3], temperature [K], vapour near saturation [kg/kg]
SPECIES = {"r": (2.0e4, constants.rho_water, 285.0, 1.2e-2),
           "s": (5.0e3, CFG.rho_snow, 260.0, 1.5e-3)}


def _number(k, trace):
    lam, density, _, _ = SPECIES[k]
    return lam ** 3 * trace / (np.pi * density)


def _step(hyd, T, q_v):
    one = jnp.ones((1, NLEV))
    p_half = 8.0e4 + constants.g * 200.0 * jnp.arange(NLEV + 1.0)[None, :]
    return M.morrison_microphysics(T * one, q_v * one, hyd, 8.0e4 * one, p_half, one,
                                   200.0 * one, DT, CFG, cloud_fraction=0.0 * one)


def _after(k, trace, number, q_v=None):
    """Rain or snow [kg/kg] after one step; ``trace`` sits below a shaft."""
    z = jnp.zeros((1, NLEV))
    q = z.at[0, 3:6].set(3.0e-5).at[0, LEV].set(trace)
    n = (z + _number(k, 3.0e-5)).at[0, LEV].set(number)
    hyd = HydrometeorState(*[z] * 9)._replace(**{f"q_{k}": q, f"N_{k}": n})
    _, _, T, near_saturation = SPECIES[k]
    return (q + DT * getattr(_step(hyd, T, q_v or near_saturation), f"dq_{k}_dt"))[0]


def _steepest(k, trace, number, q_v=None):
    f = lambda t: _after(k, t, number, q_v)  # noqa: E731
    forward = np.asarray(jax.jacfwd(f)(trace))
    np.testing.assert_allclose(np.asarray(jax.jacrev(f)(trace)), forward, rtol=1.0e-9, atol=1.0e-12)
    return float(np.abs(forward).max())


def _unfix(monkeypatch):
    """No trace is held; every other stop_gradient of the scheme stays."""
    monkeypatch.setattr(W, "MG2_TRACE_GRADIENT_FLOOR", 0.0)


@pytest.mark.parametrize("k", sorted(SPECIES))
@pytest.mark.parametrize("trace", (1.0e-10, 2.0e-8))
def test_a_trace_does_not_steer_the_shaft(k, trace, monkeypatch):
    number = _number(k, trace)
    assert _steepest(k, trace, number) < 5.0
    fixed = np.asarray(_after(k, trace, number))
    _unfix(monkeypatch)
    # the exact derivative is far steeper than the real response to 1e-6 kg/kg
    exact = _steepest(k, trace, number)
    real = float(jnp.max(jnp.abs(_after(k, trace + 1.0e-6, number) - fixed))) / 1.0e-6
    assert exact > 30.0 and exact > 5.0 * real, (exact, real)
    np.testing.assert_array_equal(fixed, np.asarray(_after(k, trace, number)))   # forward bitwise


@pytest.mark.parametrize("k,entry,q_v", (("r", 3.0e-7, 1.0e-2), ("s", 1.5e-7, 1.2e-3)))
def test_slope_hold_covers_what_shrinks_to_a_trace_within_the_step(k, entry, q_v, monkeypatch):
    """Above the floor on entry, so not held there; evaporation leaves a trace
    before it falls (rain 3e-12, snow 5e-8 kg/kg), and that trace's slope is held."""
    number, falling, gate = _number(k, entry), [], M.mg2_absent_gradient_gate
    with monkeypatch.context() as spy:
        spy.setattr(M, "mg2_absent_gradient_gate", lambda x, m: falling.append(
            float(m[0, LEV]) if x is not m else 0.0) or gate(x, m))
        _after(k, entry, number, q_v)
    assert any(W.MG2_QSMALL < m < W.MG2_TRACE_GRADIENT_FLOOR < entry for m in falling), falling
    assert _steepest(k, entry, number, q_v) < 1.0
    _unfix(monkeypatch)
    assert _steepest(k, entry, number, q_v) > 10.0


@pytest.mark.parametrize("compiled", (False, True), ids=("eager", "jit"))
@pytest.mark.parametrize("dtype", (jnp.float32, jnp.float64), ids=("fp32", "fp64"))
@pytest.mark.parametrize("flavor", ("mg", "sam"))
def test_forward_is_bitwise_and_the_reverse_gradient_finite(flavor, dtype, compiled, monkeypatch):
    """Traces next to substantial amounts of every species, in one mixed-phase column."""
    cfg = CFG if flavor == "mg" else MorrisonConfig(morrison_flavor="sam", warm_rain_scheme="kk2000")
    amounts = jnp.asarray(np.tile([2.0e-20, 1.0e-12, 3.0e-8, 2.0e-7, 3.0e-5], NLEV // 5)[None, :], dtype)
    one = jnp.ones((1, NLEV), dtype)
    p_half = jnp.asarray(8.0e4 + constants.g * 200.0 * np.arange(NLEV + 1.0)[None, :], dtype)

    def total(scale, T):
        hyd = HydrometeorState(*[scale * amounts] * 5, N_c=1.0e8 * one, N_r=1.0e3 * scale * one,
                               N_i=1.0e4 * scale * one, N_s=1.0e3 * scale * one)
        o = M.morrison_microphysics(T * one, 2.5e-3 * one, hyd, 8.0e4 * one, p_half, 0.1 * one,
                                    200.0 * one, DT, cfg, cloud_fraction=0.3 * one)
        assert o.dq_r_dt.dtype == dtype
        weight = jnp.arange(1.0, NLEV + 1.0, dtype=dtype)
        return sum(jnp.sum(weight * getattr(o, f"dq_{x}_dt")) for x in "vcris") + 1.0e-3 * jnp.sum(weight * o.dT_dt)

    f = lambda *a: jax.value_and_grad(total, argnums=(0, 1))(*a)  # noqa: E731
    run = lambda: (jax.jit(f) if compiled else f)(dtype(1.0), dtype(268.0))  # noqa: E731
    value, grads = run()
    assert all(np.isfinite(float(g)) and float(g) != 0.0 for g in grads), grads
    _unfix(monkeypatch)
    assert float(run()[0]) == float(value)


def test_scheme_entry_holds_every_trace_and_its_number(monkeypatch):
    """Called directly, as every grid's wrapper does: no wrapper gate involved."""
    z = jnp.zeros((1, NLEV))
    # numbers inside the size bounds: a clamped slope has no gradient to hold
    hyd = HydrometeorState(*[z + 1.0e-9] * 5, N_c=z + 1.0e8, N_r=z + _number("r", 1.0e-9),
                           N_i=z + 80.0, N_s=z + _number("s", 1.0e-9))

    def heat_and_water(h):
        o = _step(h, 260.0, 1.8e-3)
        return jnp.sum(o.dT_dt) + 1.0e3 * sum(
            jnp.sum(jnp.arange(1.0, NLEV + 1.0) * getattr(o, f"dq_{x}_dt")) for x in "rsi")

    g = jax.grad(heat_and_water)(hyd)
    assert all(float(jnp.max(jnp.abs(v))) == 0.0 for v in g if v is not None), g
    _unfix(monkeypatch)
    g = jax.grad(heat_and_water)(hyd)
    size = {k: float(jnp.max(jnp.abs(getattr(g, k))))
            for k in ("q_c", "q_r", "q_s", "q_i", "N_r", "N_s", "N_i")}   # N_c: not read in this mode
    assert min(size.values()) > 0.0, size


def test_a_trace_of_rain_leaves_single_precision_gradients_finite(monkeypatch):
    """In-precip rain just above qsmall gives rho q ~ 1e-20, whose inverse square
    overflows fp32: times the zero cotangent of the held slope that is NaN."""
    def warmth(T):
        z = jnp.zeros((1, NLEV), jnp.float32)
        one, q = z + 1, z.at[0, LEV].set(2.0e-20)
        n = z.at[0, LEV].set(_number("r", 2.0e-20))
        p_half = jnp.asarray(8.0e4 + constants.g * 200.0 * np.arange(NLEV + 1.0)[None, :], jnp.float32)
        o = M.morrison_microphysics(T * one, 1.2e-2 * one, HydrometeorState(*[z] * 9)._replace(q_r=q, N_r=n),
                                    8.0e4 * one, p_half, 0.1 * one, 200.0 * one, DT, CFG,
                                    cloud_fraction=0.0 * one)
        assert o.dq_r_dt.dtype == jnp.float32
        return jnp.sum(o.dq_r_dt * jnp.arange(1.0, NLEV + 1.0, dtype=jnp.float32))

    T = jnp.float32(285.0)
    value, g = jax.value_and_grad(warmth)(T)
    assert np.isfinite(float(g)), g
    monkeypatch.setattr(M, "stable_div", lambda x, y: x / y)
    plain, g = jax.value_and_grad(warmth)(T)
    assert not np.isfinite(float(g)) and float(plain) == float(value)   # forward bitwise


@pytest.mark.parametrize("q_i,slope", ((1.0e-9, 0.0), (1.0e-5, 1.0)))
def test_cirrus_activation_reads_the_ice_number_the_scheme_holds(q_i, slope, monkeypatch):
    """CAM6's cirrus target adds the ice already there and MG2 subtracts it again:
    with only one of the two held, a trace's number keeps half of a cancellation."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.microphysics import integration as mi
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    from tests.atmosphere.microphysics.unit.test_mg2_warm_rain_oracle import _production_morrison
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "unit"))
    from test_physics_macmic import _moist_setup

    real = mi.morrison_microphysics
    monkeypatch.setattr(mi, "cam6_cirrus_naai", lambda T, qv, p, ph, qc, qi, N_i, *a, **k: N_i)
    monkeypatch.setattr(mi, "morrison_microphysics",
                        lambda *a, **k: real(*a, **k)._replace(dN_i_dt=k["naai"]))
    cfg = _production_morrison()._replace(nc_from_aerosol=False, homogeneous_ice_nucleation=True,
                                          cirrus_nucleation="cam6_liu_penner")
    fn = mi.make_microphysics_physics(
        MicrophysicsConfig(scheme="morrison", morrison=cfg), "mpas", 600.0,
        cloud_config=CloudConfig(scheme="cam6_clubb"), clubb_config=CLUBBConfig(),
        relvar_from_clubb=True, cirrus_aerosol=object())
    mesh, sigma, state = _moist_setup()
    shape = state.T.data.shape
    field = lambda name, v: state.T.replace(data=jnp.full(shape, v), name=name)  # noqa: E731
    ps = SimpleNamespace(cloud_fraction=jnp.full(shape, 0.5), relvar=jnp.ones(shape))

    def number(n):
        tr = dict(state.tracers, q_i=field("q_i", q_i), N_i=field("N_i", 1.0e4 * n),
                  N_s=field("N_s", 3.0e4))
        return fn(state._replace(tracers=tr), mesh, sigma, phys_state=ps).tracer_tendencies["N_i"].data.mean()

    assert float(jax.grad(number)(1.0)) == pytest.approx(1.0e4 * slope)


@pytest.mark.parametrize("q_i,held", ((1.0e-9, True), (1.0e-5, False)))
def test_ice_fall_speed_follows_only_substantial_ice(q_i, held):
    one, dp = jnp.ones((1, 3)), 2000.0
    cfg = M.resolve_morrison_flavor(CFG)
    fall = lambda n: W.mg2_ice_sedimentation(  # noqa: E731
        q_i * one, n * one, one, 0.5 * one, 3.0e4 + dp * jnp.arange(4.0)[None, :], DT, 8,
        cfg, cfg.ice_snow_d_auto, presence_top=cfg.mg2_presence_ramp_top,
        slope_log_width=cfg.mg2_ice_slope_log_width)[0].sum()
    assert (float(jax.grad(fall)(q_i / 1.0e-11)) == 0.0) is held


@pytest.mark.parametrize("k", sorted(SPECIES))
def test_a_substantial_amount_keeps_its_exact_gradient(k, monkeypatch):
    amount = 1.0e-5
    jac = lambda: np.asarray(  # noqa: E731
        jax.jacfwd(lambda t: _after(k, t, _number(k, amount)))(amount))
    kept = jac()
    _unfix(monkeypatch)
    np.testing.assert_allclose(kept, jac(), rtol=1.0e-12)


def test_ice_cloud_fraction_ignores_the_trace_the_scheme_holds(monkeypatch):
    """A trace has aist = q_i / 1e-7.  With only the scheme's q_i held, d(aist)/dq_i
    = 1e7 stayed without the in-cloud ice q_i / aist that cancels it."""
    from types import SimpleNamespace

    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.microphysics.integration import (
        _incloud_liquid_cloud_fraction)

    one = jnp.ones((1, 1))

    def fraction(q_i):
        return _incloud_liquid_cloud_fraction(
            SimpleNamespace(cloud_fraction=0.0 * one), 1.0e-4 * one, 220.0 * one, 2.5e4 * one,
            jnp.array([[2.4e4, 2.6e4]]), q_i * one, jnp.zeros(1), CloudConfig(scheme="cam6_clubb"),
            SimpleNamespace(trop_cloud_top_press=0.0, trop_cloud_taper_lnp_width=0.1))[0][0, 0]

    trace, substantial = 1.0e-10, 3.0e-7
    held, kept = jax.grad(fraction)(trace), jax.grad(fraction)(substantial)
    value = fraction(trace)
    _unfix(monkeypatch)
    assert float(held) == 0.0 and float(jax.grad(fraction)(trace)) > 1.0e6
    assert float(kept) == float(jax.grad(fraction)(substantial))
    assert float(value) == float(fraction(trace)) > 0.0   # forward bitwise
