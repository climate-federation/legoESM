"""RULE 5 tests of the KF-Eta port's source-layer trigger, issue #2280.

D2: trigger 3 adds a temperature perturbation DTRH that depends on the relative
humidity at the LCL by three formulas, with a kink at 0.75 and a jump at 0.95
(``rh_trigger_width``).  Hard limit = the oracle (test_kain_fritsch_oracle.py runs
``KF_HARD``); per-case gaps at the default: ``oracle_fixtures/kf_eta_rule5_gaps.json``.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.convection import _kf_eta as kfe

from tests.atmosphere.test_kain_fritsch_oracle import _consts
from tests.atmosphere.test_kf_eta_counts import _DT, _DX, _FX, _water
from tests.atmosphere.test_kf_eta_rule5_local import _DEFAULT

_W, _P = _DEFAULT.rh_trigger_width, kfe.KF_ORACLE_PARAMS
_QMIX, _DQSSDT = 0.014, 9.0e-4  # kg/kg, kg/kg/K: about 16 K


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    yield
    jax.clear_caches()


def _oracle(rh):
    """module_cu_kfeta.F l.1004-1013, one humidity."""
    if rh >= 0.75 and rh <= 0.95:
        return 0.25 * (rh - 0.75) * _QMIX / _DQSSDT
    return (1.0 / rh - 1.0) * _QMIX / _DQSSDT if rh > 0.95 else 0.0


def _f(rh, w=_W):
    return kfe._dtrh(rh, _QMIX, _DQSSDT, _P, w)


def test_humidity_perturbation_is_the_oracle_at_width_zero_and_outside_the_bands():
    rh = np.concatenate([np.linspace(0.2, 1.2, 1001), [0.75, 0.95, np.nextafter(0.95, 1.0)]])
    want = np.array([_oracle(x) for x in rh])
    np.testing.assert_array_equal(_f(jnp.asarray(rh), 0.0), want)
    out = (rh <= 0.75) | (rh >= 0.75 + _W) & (np.abs(rh - 0.95) >= 0.5 * _W)
    np.testing.assert_allclose(np.asarray(_f(jnp.asarray(rh)))[out], want[out], rtol=1e-13, atol=1e-15)
    band = (rh > 0.75) & (rh < 0.75 + _W)
    got = np.asarray(_f(jnp.asarray(rh)))[band]
    assert band.sum() >= 8 and np.all(got >= 0.0) and np.all(got < want[band])


def test_humidity_perturbation_is_twice_differentiable_where_the_oracle_jumps():
    jump = _oracle(0.95 + 1e-9) - _oracle(0.95 - 1e-9)
    assert jump == pytest.approx((1.0 / 0.95 - 1.0 - 0.05) * _QMIX / _DQSSDT, rel=1e-4)
    g = jax.grad(_f)
    h = jax.grad(g)
    for x in (0.75, 0.75 + _W, 0.95 - 0.5 * _W, 0.95, 0.95 + 0.5 * _W):
        for f, size in ((_f, jump), (g, 0.25 * _QMIX / _DQSSDT), (h, 1.0 / _W * _QMIX / _DQSSDT)):
            assert abs(float(f(x + 1e-9) - f(x - 1e-9))) < 1e-4 * abs(size), (x, f)
    for x in (0.75 + 0.4 * _W, 0.95 - 0.2 * _W, 0.95 + 0.3 * _W):
        check_grads(_f, (x,), order=2, modes=("fwd", "rev"), eps=1e-6)
        assert abs(float(g(x))) > 0.0


def _column(s, smoothing, w0):
    """Audit column 0 with the vapour of the two levels around the LCL (4 and 5, above
    the source layer 1-3) times ``s``: the humidity at the LCL is proportional to s."""
    T = jnp.asarray(_FX["T"][:1, ::-1])
    q, p = (jnp.asarray(np.asarray(_FX[k])[:1, ::-1]) for k in ("q", "p_full"))
    return kfe.kf_eta_para(
        jnp.full_like(T, 10.0), jnp.zeros_like(T), T, q.at[0, 3:5].multiply(s), p,
        jnp.asarray(_FX["dz_bu"][:1]), jnp.full_like(T, w0), jnp.asarray(_FX["rhoe_L_bu"][:1]),
        dt=_DT, dx=_DX, constants=_consts(_FX, "L"), trigger=3, warm_rain=True, cudt=5.0,
        smoothing=smoothing)


def test_updraft_start_and_heating_are_smooth_where_the_humidity_ramp_sets_in():
    """With a vertical motion just above WRF's threshold the parcel starts below the
    3 m/s cap and feels DTRH.  Where the humidity at the LCL passes 0.75 the oracle's
    formula puts a kink into the starting speed and the heating; the default does not."""
    o = _column(1.0, _DEFAULT, 0.05)
    assert bool(o["fired"][0]) and [int(o[k][0]) for k in ("lc", "kpbl", "lcl")] == [1, 3, 5]
    zlcl = float(o["cbh_kft"][0]) / kfe._CBH_FT_PER_M + 0.5 * float(_FX["dz_bu"][0, 0])
    w0 = 0.02 * min(zlcl / 2.0e3, 1.0) + 3e-4                  # WKL = 3e-4 m/s
    before = _DEFAULT._replace(rh_trigger_width=0.0)
    old, new = (jax.jit(lambda s, sm=sm: _column(s, sm, w0)) for sm in (before, _DEFAULT))
    start = float(old(0.3)["wlcl"][0])
    assert 1.5 < start < 2.9
    lo, hi = 0.3, 1.2                                           # the onset of the ramp
    assert float(old(hi)["wlcl"][0]) > start
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(old(mid)["wlcl"][0]) == start else (lo, mid)
    h = 1e-4 * hi

    def slopes(run, k):
        y = [np.asarray(run(hi + d * h)[k][0]) for d in (-2, -1, 1, 2)]
        i = np.unravel_index(np.argmax(np.abs(y[3] - y[2])), y[3].shape) if y[3].ndim else ()
        return float((y[1] - y[0])[i]) / h, float((y[3] - y[2])[i]) / h

    for k in ("wlcl", "dtdt"):
        (a, b), (c, d) = slopes(old, k), slopes(new, k)
        print("SLOPES", k, "s", hi, "old", a, b, "new", c, d)
        assert abs(b - a) > 0.5 * abs(b) > 0.0
        assert abs(d - c) < 0.02 * abs(b - a)
    far = hi * (1.0 + 1.05 * _W / 0.75)                         # above the band: WRF's value
    np.testing.assert_allclose(new(far)["wlcl"], old(far)["wlcl"], rtol=1e-12)
    res, scale = _water(new(hi * (1.0 + 0.4 * _W / 0.75)), np.asarray(_FX["dz_bu"][:1] * _FX["rhoe_L_bu"][:1]))
    assert np.all(res <= 1e-13 * scale)


def test_rh_trigger_width_is_validated():
    with pytest.raises(ValueError, match="rh_trigger_width"):
        kfe.validate_kf_smoothing(_DEFAULT._replace(rh_trigger_width=0.11))
